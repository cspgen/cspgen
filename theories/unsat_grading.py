"""Receiver-facing UNSAT proof certificate grading, translation, and oracle extraction.

Provides:
  - UNSAT_CERT_SCHEMA_HINTS: receiver prompt schema hints for all 8 theories
  - supports_unsat_certificate: checks whether an UNSAT instance has a proof certificate
  - translate_unsat_certificate: pure non-mutating entity-name translation
  - verify_unsat_certificate: P5 never-raising certifying verification of receiver proofs
  - extract_oracle_unsat_certificate: canonical receiver-schema oracle certificate extraction
  - required_upstream_sat_units: MacroDAG positive-scale / entity-set ancestor query
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Sequence
from typing import Any, TypeGuard

import networkx as nx

from theories.base import load_theory
from theories.dimensions import Dimension
from theories.macro_dag import _edge_to_dim, _unit_id_from_slug
from theories.pair_exclusion.prefilter import (
    alcuin_deadlock_certificate,
    build_predation_graph,
    compute_tau_with_matching,
    is_alcuin_deadlocked,
    verify_alcuin_deadlock_certificate,
)
from theories.pair_exclusion.valid_state import (
    validate_semantics as validate_pair_exclusion_semantics,
)
from theories.temporal_clause_logic.valid_state import (
    MAX_HORIZON as MAX_TEMPORAL_HORIZON,
)
from theories.weighted_exclusion.certifying_verifier import (
    verify_candidate as verify_weighted_exclusion_candidate,
)

__all__ = [
    "ALCUIN_DEADLOCK_CERT_SCHEMA_HINT",
    "UNSAT_CERT_SCHEMA_HINTS",
    "extract_oracle_unsat_certificate",
    "required_upstream_sat_units",
    "supports_unsat_certificate",
    "translate_unsat_certificate",
    "unsat_cert_schema_hint",
    "verify_unsat_certificate",
]

UNSAT_CERT_SCHEMA_HINTS: dict[str, str] = {
    "bipartite_vertex_cover": '{"matching": [["<vertex_u>", "<vertex_v>"], ...]}',
    "step_precedence": (
        '{"cycle": [["<task_1>", "<task_2>"], ["<task_2>", "<task_3>"], ..., '
        '["<task_k>", "<task_1>"]]} (closed directed cycle of >=2 dependency edges)'
    ),
    "critical_path_scheduling": (
        '{"critical_path": ["<task_1>", "<task_2>", ...]} '
        '(or {"cycle": [["<task_1>", "<task_2>"], ..., ["<task_k>", "<task_1>"]]} '
        "if cyclic; closed directed cycle of >=2 dependency edges)"
    ),
    "parallel_workflow_cover": (
        '{"antichain": ["<task_1>", "<task_2>", ...]} '
        '(or {"cycle": [["<task_1>", "<task_2>"], ..., ["<task_k>", "<task_1>"]]} '
        "if cyclic; closed directed cycle of >=2 dependency edges)"
    ),
    "weighted_exclusion": (
        '{"edge_flows": [["<entity_u>", "<entity_v>", <positive_number>], ...]} '
        "(3-element [u, v, flow] triples on conflict edges; sum of incident flows at "
        "each vertex <= its weight and total flow > budget)"
    ),
    "binary_clause_logic": (
        '{"contradiction_var": "<prop>", "path_to_neg": ["<prop>", ..., "~<prop>"], '
        '"path_to_pos": ["~<prop>", ..., "<prop>"]}'
    ),
    "temporal_clause_logic": (
        '{"contradiction_var": "<prop>", "step": <int>, '
        '"path_to_neg": [{"var": "<prop>", "step": <int>, "negated": false}, ..., '
        '{"var": "<prop>", "step": <int>, "negated": true}], '
        '"path_to_pos": [{"var": "<prop>", "step": <int>, "negated": true}, ..., '
        '{"var": "<prop>", "step": <int>, "negated": false}]}'
    ),
    "pair_exclusion": (
        '{"matching": [["<obj_u>", "<obj_v>"], ...]} '
        "(Koenig matching with size > capacity when capacity < tau; "
        "null for Alcuin deadlocks with capacity >= tau)"
    ),
}

ALCUIN_DEADLOCK_CERT_SCHEMA_HINT: str = (
    '{"matching": [["<obj_u>", "<obj_v>"], ...]} '
    "(Koenig matching with size > capacity when capacity < tau) or "
    '{"algorithm": "csorba_bipartite_mincut", "tau": <int>, "threshold": <2*tau+1>, '
    '"unique_mvc": ["<obj>", ...], "pair_certificates": ['
    '{"y1": "<obj>", "y2": "<obj>", "flow_value": <int>, '
    '"flow_edges": [[["<role>", "<obj_or_null>"], ["<role>", "<obj_or_null>"], <int>], ...]}]} '
    "(dual max-flow certificate for Alcuin deadlocks when capacity == tau, "
    "with roles in {__S__, __T__, A, B, C, D} and null payload for __S__/__T__)"
)

_ALCUIN_TERMINAL_ROLES: frozenset[str] = frozenset({"__S__", "__T__"})
_ALCUIN_FLOW_NODE_ROLES: frozenset[str] = frozenset({"A", "B", "C", "D"})

_CERTIFYING_THEORIES: frozenset[str] = frozenset(
    {
        "bipartite_vertex_cover",
        "step_precedence",
        "critical_path_scheduling",
        "parallel_workflow_cover",
        "weighted_exclusion",
        "binary_clause_logic",
        "temporal_clause_logic",
    }
)
_SUPPORTED_THEORIES: frozenset[str] = _CERTIFYING_THEORIES | frozenset({"pair_exclusion"})
_NEG_PREFIXES: tuple[str, ...] = ("~", "!", "\u00ac")


def _require_known_theory(theory_name: str) -> None:
    if theory_name not in _SUPPORTED_THEORIES:
        raise ValueError(f"Unknown theory for UNSAT certificate handling: {theory_name!r}")


def unsat_cert_schema_hint(
    theory_name: str, *, alcuin_deadlock_cert: bool = False
) -> str:
    """Return receiver prompt schema hint for theory_name."""
    _require_known_theory(theory_name)
    if theory_name == "pair_exclusion" and alcuin_deadlock_cert:
        return ALCUIN_DEADLOCK_CERT_SCHEMA_HINT
    return UNSAT_CERT_SCHEMA_HINTS[theory_name]


def _is_strict_int(val: object) -> TypeGuard[int]:
    return not isinstance(val, bool) and isinstance(val, int)


def _is_finite_number(val: object) -> TypeGuard[int | float]:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(val)


def _strictly_exceeds(value: float, budget: float) -> bool:
    return value > budget and not math.isclose(value, budget, rel_tol=1e-9, abs_tol=1e-9)


def _within_capacity(flow_sum: float, cap: float) -> bool:
    return flow_sum <= cap or math.isclose(flow_sum, cap, rel_tol=1e-9, abs_tol=1e-12)


# ---------------------------------------------------------------------------
# 1. Certificate availability
# ---------------------------------------------------------------------------


def _is_standard_alcuin_boundary(spec: dict[str, Any]) -> bool:
    """Return True iff start/goal place every object on opposite banks (all L->R or R->L)."""
    if not isinstance(spec, dict):
        return False
    objects = spec.get("objects")
    start = spec.get("start")
    goal = spec.get("goal")
    if (
        not isinstance(objects, (list, tuple))
        or not objects
        or not isinstance(start, dict)
        or not isinstance(goal, dict)
    ):
        return False
    try:
        obj_set = set(objects)
        if set(start.keys()) != obj_set or set(goal.keys()) != obj_set:
            return False
        start_banks = set(start.values())
        goal_banks = set(goal.values())
    except TypeError:
        return False
    return (start_banks == {"L"} and goal_banks == {"R"}) or (
        start_banks == {"R"} and goal_banks == {"L"}
    )


def _pair_exclusion_predation_context(
    spec: dict[str, Any],
) -> tuple[int, int, list[tuple[Any, Any]], list[list[Any]]] | None:
    """Return (capacity, tau, predation_edges, matching), or None on invalid spec."""
    if not isinstance(spec, dict):
        return None
    cap = spec.get("capacity")
    if not _is_strict_int(cap) or cap < 0:
        return None
    try:
        validate_pair_exclusion_semantics(spec)
        pred_graph = build_predation_graph(spec)
        tau, matching = compute_tau_with_matching(pred_graph)
    except (KeyError, TypeError, ValueError):
        return None
    return cap, int(tau), list(pred_graph.edges()), [list(pair) for pair in matching]


def _is_alcuin_deadlock_applicable(
    spec: dict[str, Any],
    cap: int,
    tau: int,
) -> bool:
    """Return True when spec satisfies the preconditions for an Alcuin deadlock cert."""
    return (
        _is_strict_int(cap)
        and _is_strict_int(tau)
        and tau >= 1
        and cap == tau
        and _is_standard_alcuin_boundary(spec)
    )


def supports_unsat_certificate(
    theory_name: str,
    spec: dict[str, Any],
    *,
    alcuin_deadlock_cert: bool = False,
) -> bool:
    """Return True if an UNSAT instance of theory_name carries a verifiable certificate."""
    _require_known_theory(theory_name)
    if theory_name in _CERTIFYING_THEORIES:
        return True
    ctx = _pair_exclusion_predation_context(spec)
    if ctx is None or not _is_standard_alcuin_boundary(spec):
        return False
    cap, tau, pred_edges, _ = ctx
    if cap < tau:
        return True
    if alcuin_deadlock_cert and _is_alcuin_deadlock_applicable(spec, cap, tau):
        return is_alcuin_deadlocked(pred_edges, tau)
    return False


# ---------------------------------------------------------------------------
# 2. Pure non-mutating entity-name translation
# ---------------------------------------------------------------------------


def _translate_token(
    token: object,
    mapping: dict[str, str],
    *,
    strict_keys: bool,
) -> tuple[str | None, str | None]:
    if not isinstance(token, str):
        return None, "invalid_entity_token"
    if token in mapping:
        return mapping[token], None
    if strict_keys:
        return None, "unknown_themed_entity"
    return token, None


def _translate_token_list(
    items: object,
    mapping: dict[str, str],
    *,
    strict_keys: bool,
) -> tuple[list[str] | None, str | None]:
    if not isinstance(items, (list, tuple)):
        return None, "invalid_unsat_certificate_type"
    out: list[str] = []
    for tok in items:
        mapped, err = _translate_token(tok, mapping, strict_keys=strict_keys)
        if err is not None or mapped is None:
            return None, err
        out.append(mapped)
    return out, None


def _translate_pair_list(
    items: object,
    mapping: dict[str, str],
    *,
    strict_keys: bool,
) -> tuple[list[list[str]] | None, str | None]:
    if not isinstance(items, (list, tuple)):
        return None, "invalid_unsat_certificate_type"
    out: list[list[str]] = []
    for entry in items:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            return None, "invalid_unsat_certificate_type"
        u_map, err_u = _translate_token(entry[0], mapping, strict_keys=strict_keys)
        if err_u is not None or u_map is None:
            return None, err_u
        v_map, err_v = _translate_token(entry[1], mapping, strict_keys=strict_keys)
        if err_v is not None or v_map is None:
            return None, err_v
        out.append([u_map, v_map])
    return out, None


def _translate_partition_pair(
    pair: object,
    mapping: dict[str, str],
    *,
    strict_keys: bool,
) -> tuple[list[list[str]] | None, str | None]:
    if not isinstance(pair, (list, tuple)) or len(pair) != 2:
        return None, "invalid_unsat_certificate_type"
    left_map, err_l = _translate_token_list(pair[0], mapping, strict_keys=strict_keys)
    if err_l is not None or left_map is None:
        return None, err_l
    right_map, err_r = _translate_token_list(pair[1], mapping, strict_keys=strict_keys)
    if err_r is not None or right_map is None:
        return None, err_r
    return [left_map, right_map], None


def _translate_edge_flows(
    items: object,
    mapping: dict[str, str],
    *,
    strict_keys: bool,
) -> tuple[list[list[Any]] | None, str | None]:
    if not isinstance(items, (list, tuple)):
        return None, "invalid_unsat_certificate_type"
    out: list[list[Any]] = []
    for entry in items:
        if not isinstance(entry, (list, tuple)) or len(entry) != 3:
            return None, "invalid_unsat_certificate_type"
        u_map, err_u = _translate_token(entry[0], mapping, strict_keys=strict_keys)
        if err_u is not None or u_map is None:
            return None, err_u
        v_map, err_v = _translate_token(entry[1], mapping, strict_keys=strict_keys)
        if err_v is not None or v_map is None:
            return None, err_v
        out.append([u_map, v_map, entry[2]])
    return out, None


def _translate_flow_dict(
    flow_dict: object,
    mapping: dict[str, str],
    *,
    strict_keys: bool,
) -> tuple[dict[str, dict[str, Any]] | None, str | None]:
    if not isinstance(flow_dict, dict):
        return None, "invalid_unsat_certificate_type"
    out: dict[str, dict[str, Any]] = {}
    for src, inner in flow_dict.items():
        src_map, err_s = _translate_token(src, mapping, strict_keys=strict_keys)
        if err_s is not None or src_map is None:
            return None, err_s
        if src_map in out:
            return None, "duplicate_translated_entity"
        if not isinstance(inner, dict):
            return None, "invalid_unsat_certificate_type"
        mapped_inner: dict[str, Any] = {}
        for dst, val in inner.items():
            dst_map, err_d = _translate_token(dst, mapping, strict_keys=strict_keys)
            if err_d is not None or dst_map is None:
                return None, err_d
            if dst_map in mapped_inner:
                return None, "duplicate_translated_entity"
            mapped_inner[dst_map] = val
        out[src_map] = mapped_inner
    return out, None


def _translate_weighted_exclusion_cert(
    cert: dict[str, Any],
    mapping: dict[str, str],
    *,
    strict_keys: bool,
) -> tuple[dict[str, Any] | None, str | None]:
    out = dict(cert)
    if cert.get("edge_flows") is not None:
        mapped_ef, err = _translate_edge_flows(
            cert["edge_flows"], mapping, strict_keys=strict_keys
        )
        if err is not None or mapped_ef is None:
            return None, err
        out["edge_flows"] = mapped_ef
    if cert.get("matching") is not None:
        mapped_m, err = _translate_pair_list(
            cert["matching"], mapping, strict_keys=strict_keys
        )
        if err is not None or mapped_m is None:
            return None, err
        out["matching"] = mapped_m
    for part_key in ("cut_partition", "bipartition"):
        if cert.get(part_key) is not None:
            mapped_p, err = _translate_partition_pair(
                cert[part_key], mapping, strict_keys=strict_keys
            )
            if err is not None or mapped_p is None:
                return None, err
            out[part_key] = mapped_p
    if cert.get("flow_dict") is not None:
        mapped_fd, err = _translate_flow_dict(
            cert["flow_dict"], mapping, strict_keys=strict_keys
        )
        if err is not None or mapped_fd is None:
            return None, err
        out["flow_dict"] = mapped_fd
    return out, None


def _translate_binary_path_item(
    item: object,
    mapping: dict[str, str],
    *,
    strict_keys: bool,
) -> tuple[str | dict[str, Any] | None, str | None]:
    if isinstance(item, str):
        if not item:
            return None, "invalid_entity_token"
        if item[0] in _NEG_PREFIXES:
            prefix, var = item[0], item[1:]
        else:
            prefix, var = "", item
        if not var:
            return None, "invalid_entity_token"
        mapped_var, err = _translate_token(var, mapping, strict_keys=strict_keys)
        if err is not None or mapped_var is None:
            return None, err
        return prefix + mapped_var, None
    if isinstance(item, dict):
        raw_var = item.get("var")
        if not isinstance(raw_var, str) or not raw_var:
            return None, "invalid_entity_token"
        mapped_var, err = _translate_token(raw_var, mapping, strict_keys=strict_keys)
        if err is not None or mapped_var is None:
            return None, err
        out_item = dict(item)
        out_item["var"] = mapped_var
        return out_item, None
    return None, "invalid_entity_token"


def _translate_temporal_path_item(
    item: object,
    mapping: dict[str, str],
    *,
    strict_keys: bool,
) -> tuple[str | dict[str, Any] | None, str | None]:
    if isinstance(item, dict):
        raw_var = item.get("var")
        if not isinstance(raw_var, str) or not raw_var:
            return None, "invalid_entity_token"
        mapped_var, err = _translate_token(raw_var, mapping, strict_keys=strict_keys)
        if err is not None or mapped_var is None:
            return None, err
        out_item = dict(item)
        out_item["var"] = mapped_var
        return out_item, None
    if isinstance(item, str):
        if not item or "@" not in item:
            return None, "invalid_entity_token"
        lit_part, step_part = item.rsplit("@", 1)
        if not lit_part or not step_part:
            return None, "invalid_entity_token"
        if lit_part[0] in _NEG_PREFIXES:
            prefix, var = lit_part[0], lit_part[1:]
        else:
            prefix, var = "", lit_part
        if not var:
            return None, "invalid_entity_token"
        mapped_var, err = _translate_token(var, mapping, strict_keys=strict_keys)
        if err is not None or mapped_var is None:
            return None, err
        return f"{prefix}{mapped_var}@{step_part}", None
    return None, "invalid_entity_token"


def _translate_clause_logic_cert(
    cert: dict[str, Any],
    mapping: dict[str, str],
    *,
    strict_keys: bool,
    item_translator: Callable[..., tuple[str | dict[str, Any] | None, str | None]],
) -> tuple[dict[str, Any] | None, str | None]:
    out = dict(cert)
    if cert.get("contradiction_var") is not None:
        mapped_var, err = _translate_token(
            cert["contradiction_var"], mapping, strict_keys=strict_keys
        )
        if err is not None or mapped_var is None:
            return None, err
        out["contradiction_var"] = mapped_var
    for path_key in ("path_to_neg", "path_to_pos"):
        raw_path = cert.get(path_key)
        if raw_path is None:
            continue
        if not isinstance(raw_path, (list, tuple)):
            return None, "invalid_unsat_certificate_type"
        mapped_path: list[str | dict[str, Any]] = []
        for elem in raw_path:
            mapped_elem, err = item_translator(elem, mapping, strict_keys=strict_keys)
            if err is not None or mapped_elem is None:
                return None, err
            mapped_path.append(mapped_elem)
        out[path_key] = mapped_path
    return out, None


def _translate_list_and_cycle_fields(
    cert: dict[str, Any],
    list_keys: tuple[str, ...],
    mapping: dict[str, str],
    *,
    strict_keys: bool,
) -> tuple[dict[str, Any] | None, str | None]:
    out = dict(cert)
    for key in list_keys:
        if cert.get(key) is not None:
            mapped_list, err = _translate_token_list(
                cert[key], mapping, strict_keys=strict_keys
            )
            if err is not None or mapped_list is None:
                return None, err
            out[key] = mapped_list
    if cert.get("cycle") is not None:
        mapped_cycle, err = _translate_pair_list(
            cert["cycle"], mapping, strict_keys=strict_keys
        )
        if err is not None or mapped_cycle is None:
            return None, err
        out["cycle"] = mapped_cycle
    return out, None


def _translate_alcuin_flow_tag(
    tag: object,
    mapping: dict[str, str],
    *,
    strict_keys: bool,
) -> tuple[list[Any] | None, str | None]:
    if not isinstance(tag, (list, tuple)) or len(tag) != 2:
        return None, "invalid_unsat_certificate_type"
    role, payload = tag
    if not isinstance(role, str):
        return None, "invalid_unsat_certificate_type"
    if role in _ALCUIN_TERMINAL_ROLES:
        if payload is not None:
            return None, "invalid_unsat_certificate_type"
        return [role, None], None
    if role in _ALCUIN_FLOW_NODE_ROLES:
        mapped, err = _translate_token(payload, mapping, strict_keys=strict_keys)
        if err is not None or mapped is None:
            return None, err
        return [role, mapped], None
    return None, "invalid_unsat_certificate_type"


def _translate_alcuin_pair_certificates(
    pair_certs: object,
    mapping: dict[str, str],
    *,
    strict_keys: bool,
) -> tuple[list[dict[str, Any]] | None, str | None]:
    if not isinstance(pair_certs, (list, tuple)):
        return None, "invalid_unsat_certificate_type"
    out: list[dict[str, Any]] = []
    for entry in pair_certs:
        if not isinstance(entry, dict):
            return None, "invalid_unsat_certificate_type"
        mapped_entry = dict(entry)
        for key in ("y1", "y2"):
            if entry.get(key) is not None:
                mapped_tok, err = _translate_token(
                    entry[key], mapping, strict_keys=strict_keys
                )
                if err is not None or mapped_tok is None:
                    return None, err
                mapped_entry[key] = mapped_tok
        if entry.get("flow_edges") is not None:
            raw_edges = entry["flow_edges"]
            if not isinstance(raw_edges, (list, tuple)):
                return None, "invalid_unsat_certificate_type"
            mapped_edges: list[list[Any]] = []
            for edge_entry in raw_edges:
                if not isinstance(edge_entry, (list, tuple)) or len(edge_entry) != 3:
                    return None, "invalid_unsat_certificate_type"
                u_tag, err_u = _translate_alcuin_flow_tag(
                    edge_entry[0], mapping, strict_keys=strict_keys
                )
                if err_u is not None or u_tag is None:
                    return None, err_u
                v_tag, err_v = _translate_alcuin_flow_tag(
                    edge_entry[1], mapping, strict_keys=strict_keys
                )
                if err_v is not None or v_tag is None:
                    return None, err_v
                mapped_edges.append([u_tag, v_tag, edge_entry[2]])
            mapped_entry["flow_edges"] = mapped_edges
        out.append(mapped_entry)
    return out, None


def _translate_pair_exclusion_cert(
    cert: dict[str, Any],
    mapping: dict[str, str],
    *,
    strict_keys: bool,
) -> tuple[dict[str, Any] | None, str | None]:
    out = dict(cert)
    if cert.get("matching") is not None:
        mapped_m, err = _translate_pair_list(
            cert["matching"], mapping, strict_keys=strict_keys
        )
        if err is not None or mapped_m is None:
            return None, err
        out["matching"] = mapped_m
    if cert.get("unique_mvc") is not None:
        mapped_mvc, err = _translate_token_list(
            cert["unique_mvc"], mapping, strict_keys=strict_keys
        )
        if err is not None or mapped_mvc is None:
            return None, err
        out["unique_mvc"] = mapped_mvc
    if cert.get("pair_certificates") is not None:
        mapped_pairs, err = _translate_alcuin_pair_certificates(
            cert["pair_certificates"], mapping, strict_keys=strict_keys
        )
        if err is not None or mapped_pairs is None:
            return None, err
        out["pair_certificates"] = mapped_pairs
    return out, None


def translate_unsat_certificate(
    theory_name: str,
    cert: dict[str, Any],
    mapping: dict[str, str],
    *,
    strict_keys: bool,
) -> tuple[dict[str, Any] | None, str | None]:
    """Translate entity tokens in an UNSAT certificate without mutating cert."""
    _require_known_theory(theory_name)
    if not isinstance(cert, dict):
        return None, "invalid_unsat_certificate_type"
    if not mapping:
        return dict(cert), None

    if theory_name == "bipartite_vertex_cover":
        out = dict(cert)
        if cert.get("matching") is not None:
            mapped_m, err = _translate_pair_list(
                cert["matching"], mapping, strict_keys=strict_keys
            )
            if err is not None or mapped_m is None:
                return None, err
            out["matching"] = mapped_m
        return out, None

    if theory_name == "pair_exclusion":
        return _translate_pair_exclusion_cert(cert, mapping, strict_keys=strict_keys)

    if theory_name == "step_precedence":
        return _translate_list_and_cycle_fields(
            cert, (), mapping, strict_keys=strict_keys
        )

    if theory_name == "critical_path_scheduling":
        return _translate_list_and_cycle_fields(
            cert, ("critical_path",), mapping, strict_keys=strict_keys
        )

    if theory_name == "parallel_workflow_cover":
        return _translate_list_and_cycle_fields(
            cert, ("antichain", "members"), mapping, strict_keys=strict_keys
        )

    if theory_name == "weighted_exclusion":
        return _translate_weighted_exclusion_cert(cert, mapping, strict_keys=strict_keys)

    if theory_name == "binary_clause_logic":
        return _translate_clause_logic_cert(
            cert,
            mapping,
            strict_keys=strict_keys,
            item_translator=_translate_binary_path_item,
        )

    return _translate_clause_logic_cert(
        cert,
        mapping,
        strict_keys=strict_keys,
        item_translator=_translate_temporal_path_item,
    )


# ---------------------------------------------------------------------------
# 3. P5 never-raising certificate verification
# ---------------------------------------------------------------------------


def _verify_undirected_matching(
    matching: object,
    allowed_vertices: set[str],
    allowed_edges: set[frozenset[str]],
    min_exclusive_size: int,
) -> tuple[bool, str | None]:
    if matching is None:
        return False, "missing_matching"
    if not isinstance(matching, list):
        return False, "invalid_matching_type"

    seen: set[str] = set()
    for entry in matching:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            return False, "invalid_matching_edge"
        u, v = entry[0], entry[1]
        if not isinstance(u, str) or not isinstance(v, str):
            return False, "invalid_entity_token"
        if u not in allowed_vertices or v not in allowed_vertices:
            return False, "matching_unknown_vertex"
        if u == v or frozenset((u, v)) not in allowed_edges:
            return False, "matching_edge_not_in_graph"
        if u in seen or v in seen:
            return False, "matching_not_vertex_disjoint"
        seen.add(u)
        seen.add(v)

    if len(matching) <= min_exclusive_size:
        return False, "matching_too_small"
    return True, None


def _verify_directed_cycle(
    cycle: object,
    dep_pairs: set[tuple[str, str]],
) -> tuple[bool, str | None]:
    if not isinstance(cycle, list) or not cycle:
        return False, "invalid_cycle"
    for entry in cycle:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            return False, "invalid_cycle_edge"
        u, v = entry[0], entry[1]
        if not isinstance(u, str) or not isinstance(v, str):
            return False, "invalid_entity_token"
        if (u, v) not in dep_pairs:
            return False, "cycle_not_in_dependencies"

    m = len(cycle)
    for i in range(m):
        if cycle[i][1] != cycle[(i + 1) % m][0]:
            return False, "cycle_not_continuous"

    start_nodes = [edge[0] for edge in cycle]
    if len(start_nodes) != len(set(start_nodes)):
        return False, "cycle_not_simple"
    return True, None


def _verify_bipartite_vertex_cover(
    spec: dict[str, Any], cert: dict[str, Any]
) -> tuple[bool, str | None]:
    vertices = {str(v) for v in spec["vertices"]}
    edges = {frozenset((str(e[0]), str(e[1]))) for e in spec["edges"]}
    return _verify_undirected_matching(
        cert.get("matching"), vertices, edges, int(spec["k"])
    )


def _verify_pair_exclusion(
    spec: dict[str, Any],
    cert: dict[str, Any],
    *,
    alcuin_deadlock_cert: bool = False,
) -> tuple[bool, str | None]:
    if alcuin_deadlock_cert:
        has_matching = cert.get("matching") is not None
        has_alcuin_fields = any(
            cert.get(k) is not None
            for k in ("algorithm", "unique_mvc", "pair_certificates")
        )
        if has_matching and has_alcuin_fields:
            return False, "ambiguous_pair_exclusion_certificate"
        if has_alcuin_fields:
            ctx = _pair_exclusion_predation_context(spec)
            if ctx is None:
                return False, "invalid_alcuin_deadlock_spec"
            cap, tau, pred_edges, _ = ctx
            if not _is_alcuin_deadlock_applicable(spec, cap, tau):
                return False, "alcuin_deadlock_cert_not_applicable"
            if verify_alcuin_deadlock_certificate(pred_edges, tau, cert):
                return True, None
            return False, "invalid_alcuin_deadlock_certificate"
        if not has_matching:
            ctx = _pair_exclusion_predation_context(spec)
            if ctx is None:
                return False, "invalid_pair_exclusion_spec"
            if (
                _is_alcuin_deadlock_applicable(spec, ctx[0], ctx[1])
                and is_alcuin_deadlocked(ctx[2], ctx[1])
            ):
                return False, "missing_alcuin_deadlock_certificate"
            return False, "missing_matching"

    if not isinstance(spec, dict):
        return False, "invalid_pair_exclusion_spec"
    cap_raw = spec.get("capacity")
    if not _is_strict_int(cap_raw) or cap_raw < 0:
        return False, "invalid_pair_exclusion_spec"
    try:
        validate_pair_exclusion_semantics(spec)
        pred_graph = build_predation_graph(spec)
    except (KeyError, TypeError, ValueError):
        return False, "invalid_pair_exclusion_spec"
    if not _is_standard_alcuin_boundary(spec):
        return False, "invalid_pair_exclusion_spec"
    non_escort = {str(o) for o in pred_graph.nodes()}
    edges = {frozenset((str(u), str(v))) for u, v in pred_graph.edges()}
    return _verify_undirected_matching(
        cert.get("matching"), non_escort, edges, cap_raw
    )


def _verify_step_precedence(
    spec: dict[str, Any], cert: dict[str, Any]
) -> tuple[bool, str | None]:
    if "cycle" not in cert or cert["cycle"] is None:
        return False, "missing_cycle"
    dep_pairs = {(str(u), str(v)) for u, v in spec["dependencies"]}
    return _verify_directed_cycle(cert["cycle"], dep_pairs)


def _verify_critical_path_scheduling(
    spec: dict[str, Any], cert: dict[str, Any]
) -> tuple[bool, str | None]:
    dep_pairs = {(str(u), str(v)) for u, v in spec.get("dependencies", [])}
    if cert.get("cycle") is not None:
        return _verify_directed_cycle(cert["cycle"], dep_pairs)

    path = cert.get("critical_path")
    if not isinstance(path, list) or not path:
        return False, "missing_or_empty_critical_path"

    entity_set = {str(v) for v in spec["entities"]}
    for node in path:
        if not isinstance(node, str):
            return False, "invalid_entity_token"
        if node not in entity_set:
            return False, "critical_path_unknown_entity"
    if len(path) != len(set(path)):
        return False, "critical_path_not_simple"

    for i in range(len(path) - 1):
        if (path[i], path[i + 1]) not in dep_pairs:
            return False, "critical_path_edge_not_in_dependencies"

    durations = spec["durations"]
    total = sum(int(durations[v]) for v in path)
    if total <= int(spec["deadline"]):
        return False, "critical_path_within_deadline"

    if "critical_path_duration" in cert and cert["critical_path_duration"] is not None:
        cpd = cert["critical_path_duration"]
        if not _is_strict_int(cpd) or cpd != total:
            return False, "invalid_critical_path_duration"
    return True, None


def _is_dag_kahn(entities: Sequence[str], dep_pairs: set[tuple[str, str]]) -> tuple[bool, dict[str, list[str]]]:
    adj: dict[str, list[str]] = {v: [] for v in entities}
    in_degree: dict[str, int] = {v: 0 for v in entities}
    for u, v in dep_pairs:
        adj[u].append(v)
        in_degree[v] += 1
    queue = deque(v for v in entities if in_degree[v] == 0)
    visited = 0
    while queue:
        curr = queue.popleft()
        visited += 1
        for nxt in adj[curr]:
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                queue.append(nxt)
    return visited == len(entities), adj


def _reachable_nodes(start: str, adj: dict[str, list[str]]) -> set[str]:
    visited: set[str] = set()
    stack = list(adj.get(start, ()))
    while stack:
        node = stack.pop()
        if node not in visited:
            visited.add(node)
            stack.extend(adj.get(node, ()))
    return visited


def _validate_antichain_list(
    raw: object, entity_set: set[str]
) -> tuple[bool, str | None, list[str]]:
    if not isinstance(raw, list) or not raw:
        return False, "invalid_antichain", []
    for item in raw:
        if not isinstance(item, str):
            return False, "invalid_entity_token", []
        if item not in entity_set:
            return False, "antichain_unknown_entity", []
    if len(raw) != len(set(raw)):
        return False, "antichain_has_duplicates", []
    return True, None, raw


def _verify_parallel_workflow_cover(
    spec: dict[str, Any], cert: dict[str, Any]
) -> tuple[bool, str | None]:
    dep_pairs = {(str(u), str(v)) for u, v in spec.get("dependencies", [])}
    if cert.get("cycle") is not None:
        return _verify_directed_cycle(cert["cycle"], dep_pairs)

    raw_ac = cert.get("antichain")
    raw_mem = cert.get("members")
    if raw_ac is None and raw_mem is None:
        return False, "missing_antichain"

    entities = [str(v) for v in spec["entities"]]
    entity_set = set(entities)
    is_dag, adj = _is_dag_kahn(entities, dep_pairs)
    if not is_dag:
        return False, "cyclic_dependencies_without_cycle_cert"

    members: list[str] = []
    if raw_ac is not None:
        ok, err, members = _validate_antichain_list(raw_ac, entity_set)
        if not ok:
            return False, err
    if raw_mem is not None:
        ok, err, mem_list = _validate_antichain_list(raw_mem, entity_set)
        if not ok:
            return False, err
        if raw_ac is not None and set(members) != set(mem_list):
            return False, "antichain_members_mismatch"
        members = mem_list

    if len(members) <= int(spec["workers"]):
        return False, "antichain_not_larger_than_workers"

    member_set = set(members)
    for m in members:
        if _reachable_nodes(m, adj) & member_set:
            return False, "antichain_not_incomparable"
    return True, None


def _verify_weighted_exclusion_edge_flows(
    edge_flows: object,
    entity_set: set[str],
    conflict_set: set[frozenset[str]],
    weights: dict[str, int | float],
    budget: float,
) -> tuple[bool, str | None]:
    if not isinstance(edge_flows, list) or not edge_flows:
        return False, "invalid_edge_flows"

    seen_pairs: set[frozenset[str]] = set()
    incident: dict[str, float] = {e: 0.0 for e in entity_set}
    total_flow = 0.0

    for entry in edge_flows:
        if not isinstance(entry, (list, tuple)) or len(entry) != 3:
            return False, "invalid_edge_flow_entry"
        u, v, f_val = entry[0], entry[1], entry[2]
        if not isinstance(u, str) or not isinstance(v, str):
            return False, "invalid_entity_token"
        if u == v or u not in entity_set or v not in entity_set:
            return False, "edge_flow_unknown_entity"
        pair = frozenset((u, v))
        if pair not in conflict_set:
            return False, "edge_flow_not_in_conflicts"
        if pair in seen_pairs:
            return False, "duplicate_edge_flow"
        seen_pairs.add(pair)
        if not _is_finite_number(f_val) or f_val < 0:
            return False, "invalid_edge_flow_value"
        f_num = float(f_val)
        incident[u] += f_num
        incident[v] += f_num
        total_flow += f_num

    for ent in entity_set:
        if not _within_capacity(incident[ent], float(weights[ent])):
            return False, "edge_flow_exceeds_vertex_weight"
    if not _strictly_exceeds(total_flow, budget):
        return False, "edge_flow_does_not_exceed_budget"
    return True, None


def _verify_weighted_exclusion_matching(
    matching: object,
    entity_set: set[str],
    conflict_set: set[frozenset[str]],
    weights: dict[str, int | float],
    budget: float,
) -> tuple[bool, str | None]:
    if not isinstance(matching, list) or not matching:
        return False, "invalid_matching"
    seen: set[str] = set()
    total_weight = 0.0
    for entry in matching:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            return False, "invalid_matching_edge"
        u, v = entry[0], entry[1]
        if not isinstance(u, str) or not isinstance(v, str):
            return False, "invalid_entity_token"
        if u == v or u not in entity_set or v not in entity_set:
            return False, "matching_unknown_entity"
        if frozenset((u, v)) not in conflict_set:
            return False, "matching_edge_not_in_conflicts"
        if u in seen or v in seen:
            return False, "matching_not_vertex_disjoint"
        seen.add(u)
        seen.add(v)
        total_weight += min(float(weights[u]), float(weights[v]))

    if not _strictly_exceeds(total_weight, budget):
        return False, "matching_weight_does_not_exceed_budget"
    return True, None


def _verify_weighted_exclusion_flow_dict(
    flow_dict: object,
    entity_set: set[str],
    conflict_set: set[frozenset[str]],
    weights: dict[str, int | float],
    budget: float,
) -> tuple[bool, str | None]:
    if not isinstance(flow_dict, dict):
        return False, "invalid_flow_dict"
    incident: dict[str, float] = {e: 0.0 for e in entity_set}
    total_flow = 0.0
    for u, inner in flow_dict.items():
        if not isinstance(u, str) or not isinstance(inner, dict):
            return False, "invalid_flow_dict_entry"
        for v, f_val in inner.items():
            if not isinstance(v, str) or not _is_finite_number(f_val) or f_val < 0:
                return False, "invalid_flow_value"
            f_num = float(f_val)
            if f_num == 0.0:
                continue
            if u == v or u not in entity_set or v not in entity_set:
                return False, "flow_dict_unknown_entity"
            if frozenset((u, v)) not in conflict_set:
                return False, "flow_dict_edge_not_in_conflicts"
            incident[u] += f_num
            incident[v] += f_num
            total_flow += f_num

    for ent in entity_set:
        if not _within_capacity(incident[ent], float(weights[ent])):
            return False, "flow_exceeds_vertex_weight"
    if not _strictly_exceeds(total_flow, budget):
        return False, "flow_does_not_exceed_budget"
    return True, None


def _infer_bipartition_from_spec(
    spec: dict[str, Any], flow_dict: object
) -> list[list[str]] | None:
    graph = nx.Graph()
    graph.add_nodes_from(spec["entities"])
    graph.add_edges_from(spec["conflicts"])
    left_all: set[str] = set()
    right_all: set[str] = set()
    for comp in nx.connected_components(graph):
        sub = graph.subgraph(comp)
        try:
            color = nx.bipartite.color(sub)
        except nx.NetworkXError:
            return None
        side0 = {str(n) for n, c in color.items() if c == 0}
        side1 = {str(n) for n in comp} - side0
        if isinstance(flow_dict, dict):
            has_forward = any(
                isinstance(inner, dict)
                and any(
                    _is_finite_number(val) and val > 0 and dst in side1
                    for dst, val in inner.items()
                )
                for src, inner in flow_dict.items()
                if src in side0
            )
            has_reverse = any(
                isinstance(inner, dict)
                and any(
                    _is_finite_number(val) and val > 0 and dst in side0
                    for dst, val in inner.items()
                )
                for src, inner in flow_dict.items()
                if src in side1
            )
            if has_reverse and not has_forward:
                side0, side1 = side1, side0
        left_all.update(side0)
        right_all.update(side1)
    return [sorted(left_all, key=str), sorted(right_all, key=str)]


def _verify_weighted_exclusion_full_duality(
    spec: dict[str, Any], cert: dict[str, Any]
) -> tuple[bool, str | None]:
    candidate: dict[str, Any] = {
        "entities": spec["entities"],
        "conflicts": spec["conflicts"],
        "weights": spec["weights"],
        "budget": spec["budget"],
        "sat": False,
    }
    if "semantics" in spec:
        candidate["semantics"] = spec["semantics"]
    if cert.get("bipartition") is not None:
        candidate["bipartition"] = cert["bipartition"]
    elif spec.get("bipartition") is not None:
        candidate["bipartition"] = spec["bipartition"]
    else:
        inferred = _infer_bipartition_from_spec(spec, cert.get("flow_dict"))
        if inferred is None:
            return False, "non_bipartite_conflicts"
        candidate["bipartition"] = inferred

    for key in ("cut_partition", "flow_dict", "cut_weight"):
        if key in cert and cert[key] is not None:
            candidate[key] = cert[key]

    ok, reason = verify_weighted_exclusion_candidate(candidate)
    if not ok:
        return False, reason or "unsat_cert_rejected"
    return True, None


def _verify_weighted_exclusion(
    spec: dict[str, Any], cert: dict[str, Any]
) -> tuple[bool, str | None]:
    entity_set = {str(e) for e in spec["entities"]}
    conflict_set = {frozenset((str(u), str(v))) for u, v in spec["conflicts"]}
    weights = spec["weights"]
    budget = float(spec["budget"])

    if cert.get("edge_flows") is not None:
        return _verify_weighted_exclusion_edge_flows(
            cert["edge_flows"], entity_set, conflict_set, weights, budget
        )
    if cert.get("matching") is not None:
        return _verify_weighted_exclusion_matching(
            cert["matching"], entity_set, conflict_set, weights, budget
        )
    if cert.get("flow_dict") is not None:
        has_duality_fields = any(
            cert.get(k) is not None
            for k in ("cut_partition", "bipartition", "cut_weight")
        )
        if has_duality_fields:
            return _verify_weighted_exclusion_full_duality(spec, cert)
        return _verify_weighted_exclusion_flow_dict(
            cert["flow_dict"], entity_set, conflict_set, weights, budget
        )
    return False, "unsat_cert_rejected"


def _build_binary_implication_edges(
    clauses: Sequence[dict[str, Any]],
) -> set[tuple[tuple[str, bool], tuple[str, bool]]]:
    edges: set[tuple[tuple[str, bool], tuple[str, bool]]] = set()
    for clause in clauses:
        ctype = clause["type"]
        if ctype == "disjunction":
            l0, l1 = clause["literals"]
            n0 = (str(l0["var"]), bool(l0["negated"]))
            n1 = (str(l1["var"]), bool(l1["negated"]))
            edges.add(((n0[0], not n0[1]), n1))
            edges.add(((n1[0], not n1[1]), n0))
        elif ctype == "implication":
            ante, cons = clause["ante"], clause["cons"]
            na = (str(ante["var"]), bool(ante["negated"]))
            nc = (str(cons["var"]), bool(cons["negated"]))
            edges.add((na, nc))
            edges.add(((nc[0], not nc[1]), (na[0], not na[1])))
        elif ctype == "assertion":
            lit = clause["lit"]
            nl = (str(lit["var"]), bool(lit["negated"]))
            edges.add(((nl[0], not nl[1]), nl))
    return edges


def _parse_binary_lit_token(
    item: object, prop_set: set[str]
) -> tuple[tuple[str, bool] | None, str | None]:
    if isinstance(item, str):
        if not item:
            return None, "invalid_entity_token"
        if item[0] in _NEG_PREFIXES:
            negated, var = True, item[1:]
        else:
            negated, var = False, item
        if var not in prop_set:
            return None, "unknown_proposition"
        return (var, negated), None
    if isinstance(item, dict):
        dict_var = item.get("var")
        neg = item.get("negated")
        if not isinstance(dict_var, str) or not isinstance(neg, bool):
            return None, "invalid_literal_dict"
        if dict_var not in prop_set:
            return None, "unknown_proposition"
        return (dict_var, neg), None
    return None, "invalid_literal_token"


def _verify_implication_path(
    raw_path: object,
    start_node: Any,
    end_node: Any,
    edge_set: set[tuple[Any, Any]],
    parser: Callable[[object], tuple[Any | None, str | None]],
) -> tuple[bool, str | None]:
    if not isinstance(raw_path, list) or len(raw_path) < 2:
        return False, "invalid_implication_path"
    parsed: list[Any] = []
    for item in raw_path:
        node, err = parser(item)
        if err is not None or node is None:
            return False, err
        parsed.append(node)
    if parsed[0] != start_node or parsed[-1] != end_node:
        return False, "path_endpoints_mismatch"
    for i in range(len(parsed) - 1):
        if (parsed[i], parsed[i + 1]) not in edge_set:
            return False, "path_edge_not_in_implication_graph"
    return True, None


def _verify_binary_clause_logic(
    spec: dict[str, Any], cert: dict[str, Any]
) -> tuple[bool, str | None]:
    prop_set = {str(p) for p in spec["propositions"]}
    c_var = cert.get("contradiction_var")
    if not isinstance(c_var, str) or c_var not in prop_set:
        return False, "invalid_contradiction_var"

    edges = _build_binary_implication_edges(spec["clauses"])

    def _parse(item: object) -> tuple[tuple[str, bool] | None, str | None]:
        return _parse_binary_lit_token(item, prop_set)

    ok_neg, err_neg = _verify_implication_path(
        cert.get("path_to_neg"), (c_var, False), (c_var, True), edges, _parse
    )
    if not ok_neg:
        return False, err_neg
    return _verify_implication_path(
        cert.get("path_to_pos"), (c_var, True), (c_var, False), edges, _parse
    )


def _validate_temporal_horizon(horizon: object, context: str) -> int:
    """Validate that a temporal horizon is a non-bool int in 1..MAX_TEMPORAL_HORIZON."""
    if not _is_strict_int(horizon) or horizon < 1 or horizon > MAX_TEMPORAL_HORIZON:
        raise ValueError(
            f"{context}: 'horizon' must be an int in 1..{MAX_TEMPORAL_HORIZON} "
            f"(bool excluded), got {horizon!r}"
        )
    return horizon


def _build_temporal_implication_edges(
    clauses: Sequence[dict[str, Any]], horizon: int
) -> set[tuple[tuple[str, int, bool], tuple[str, int, bool]]]:
    horizon = _validate_temporal_horizon(horizon, "_build_temporal_implication_edges")
    edges: set[tuple[tuple[str, int, bool], tuple[str, int, bool]]] = set()
    for clause in clauses:
        ctype = clause["type"]
        if ctype == "implication":
            ante, cons = clause["ante"], clause["cons"]
            steps = (ante["step"],) if "step" in ante else range(horizon + 1)
            for t in steps:
                t_c = cons["step"] if "step" in cons else t
                u = (str(ante["var"]), int(t), bool(ante["negated"]))
                v = (str(cons["var"]), int(t_c), bool(cons["negated"]))
                edges.add((u, v))
                edges.add(((v[0], v[1], not v[2]), (u[0], u[1], not u[2])))
        elif ctype == "disjunction":
            l0, l1 = clause["literals"]
            steps = (l0["step"],) if "step" in l0 else range(horizon + 1)
            for t in steps:
                t1 = l1["step"] if "step" in l1 else t
                u = (str(l0["var"]), int(t), bool(l0["negated"]))
                v = (str(l1["var"]), int(t1), bool(l1["negated"]))
                edges.add(((u[0], u[1], not u[2]), v))
                edges.add(((v[0], v[1], not v[2]), u))
        elif ctype == "assertion":
            lit = clause["lit"]
            steps = (lit["step"],) if "step" in lit else range(horizon + 1)
            for t in steps:
                u = (str(lit["var"]), int(t), bool(lit["negated"]))
                edges.add(((u[0], u[1], not u[2]), u))
    return edges


def _parse_temporal_lit_token(
    item: object, prop_set: set[str], horizon: int
) -> tuple[tuple[str, int, bool] | None, str | None]:
    if isinstance(item, dict):
        var = item.get("var")
        step = item.get("step")
        neg = item.get("negated")
        if (
            not isinstance(var, str)
            or not _is_strict_int(step)
            or step < 0
            or step > horizon
            or not isinstance(neg, bool)
        ):
            return None, "invalid_temporal_literal_dict"
        if var not in prop_set:
            return None, "unknown_proposition"
        return (var, step, neg), None
    if isinstance(item, str):
        if not item or "@" not in item:
            return None, "invalid_temporal_literal_token"
        lit_part, step_part = item.rsplit("@", 1)
        if not lit_part or not step_part.isascii() or not step_part.isdigit():
            return None, "invalid_temporal_literal_token"
        step_val = int(step_part)
        if step_val < 0 or step_val > horizon:
            return None, "temporal_step_out_of_range"
        if lit_part[0] in _NEG_PREFIXES:
            negated, var = True, lit_part[1:]
        else:
            negated, var = False, lit_part
        if var not in prop_set:
            return None, "unknown_proposition"
        return (var, step_val, negated), None
    return None, "invalid_temporal_literal_token"


def _verify_temporal_clause_logic(
    spec: dict[str, Any], cert: dict[str, Any]
) -> tuple[bool, str | None]:
    prop_set = {str(p) for p in spec["propositions"]}
    horizon = _validate_temporal_horizon(
        spec["horizon"], "_verify_temporal_clause_logic"
    )
    c_var = cert.get("contradiction_var")
    if not isinstance(c_var, str) or c_var not in prop_set:
        return False, "invalid_contradiction_var"

    step = cert.get("step")
    if not _is_strict_int(step) or step < 0 or step > horizon:
        return False, "invalid_contradiction_step"

    edges = _build_temporal_implication_edges(spec["clauses"], horizon)

    def _parse(item: object) -> tuple[tuple[str, int, bool] | None, str | None]:
        return _parse_temporal_lit_token(item, prop_set, horizon)

    ok_neg, err_neg = _verify_implication_path(
        cert.get("path_to_neg"), (c_var, step, False), (c_var, step, True), edges, _parse
    )
    if not ok_neg:
        return False, err_neg
    return _verify_implication_path(
        cert.get("path_to_pos"), (c_var, step, True), (c_var, step, False), edges, _parse
    )


_VERIFIERS: dict[
    str, Callable[[dict[str, Any], dict[str, Any]], tuple[bool, str | None]]
] = {
    "bipartite_vertex_cover": _verify_bipartite_vertex_cover,
    "step_precedence": _verify_step_precedence,
    "critical_path_scheduling": _verify_critical_path_scheduling,
    "parallel_workflow_cover": _verify_parallel_workflow_cover,
    "weighted_exclusion": _verify_weighted_exclusion,
    "binary_clause_logic": _verify_binary_clause_logic,
    "temporal_clause_logic": _verify_temporal_clause_logic,
    "pair_exclusion": _verify_pair_exclusion,
}


def verify_unsat_certificate(
    theory_name: str,
    spec: dict[str, Any],
    cert: object,
    *,
    alcuin_deadlock_cert: bool = False,
) -> tuple[bool, str | None]:
    """Verify a receiver-supplied UNSAT certificate against spec without raising on malformed cert."""
    _require_known_theory(theory_name)
    if not isinstance(cert, dict):
        return False, "invalid_unsat_certificate_type"
    if theory_name == "pair_exclusion":
        return _verify_pair_exclusion(
            spec, cert, alcuin_deadlock_cert=alcuin_deadlock_cert
        )
    return _VERIFIERS[theory_name](spec, cert)


# ---------------------------------------------------------------------------
# 4. Oracle certificate extraction
# ---------------------------------------------------------------------------


def _extract_weighted_exclusion_edge_flows(flow_dict: dict[str, Any]) -> dict[str, Any]:
    edge_flows: list[list[Any]] = []
    for u in sorted(flow_dict, key=str):
        inner = flow_dict[u]
        if not isinstance(inner, dict):
            continue
        for v in sorted(inner, key=str):
            f_val = float(inner[v])
            if f_val > 0.0:
                edge_flows.append([str(u), str(v), f_val])
    return {"edge_flows": edge_flows}


def _extract_binary_clause_logic_cert(
    spec: dict[str, Any], cert: dict[str, Any]
) -> dict[str, Any]:
    H = nx.DiGraph()
    for p in spec["propositions"]:
        H.add_node((str(p), False))
        H.add_node((str(p), True))
    for u, v in _build_binary_implication_edges(spec["clauses"]):
        H.add_edge(u, v)

    c_var = str(cert["var"])
    path_neg = nx.shortest_path(H, (c_var, False), (c_var, True))
    path_pos = nx.shortest_path(H, (c_var, True), (c_var, False))

    def _fmt(node: tuple[str, bool]) -> str:
        return ("~" + node[0]) if node[1] else node[0]

    return {
        "contradiction_var": c_var,
        "path_to_neg": [_fmt(n) for n in path_neg],
        "path_to_pos": [_fmt(n) for n in path_pos],
    }


def _extract_temporal_clause_logic_cert(
    spec: dict[str, Any], cert: dict[str, Any]
) -> dict[str, Any]:
    horizon = _validate_temporal_horizon(
        spec["horizon"], "_extract_temporal_clause_logic_cert"
    )
    G_T = nx.DiGraph()
    for p in spec["propositions"]:
        for t in range(horizon + 1):
            G_T.add_node((str(p), t, False))
            G_T.add_node((str(p), t, True))
    for u, v in _build_temporal_implication_edges(spec["clauses"], horizon):
        G_T.add_edge(u, v)

    c_var = str(cert["var"])
    step = int(cert["step"])
    path_neg = nx.shortest_path(G_T, (c_var, step, False), (c_var, step, True))
    path_pos = nx.shortest_path(G_T, (c_var, step, True), (c_var, step, False))

    return {
        "contradiction_var": c_var,
        "step": step,
        "path_to_neg": [
            {"var": v, "step": t, "negated": neg} for v, t, neg in path_neg
        ],
        "path_to_pos": [
            {"var": v, "step": t, "negated": neg} for v, t, neg in path_pos
        ],
    }


def extract_oracle_unsat_certificate(
    theory_name: str,
    spec: dict[str, Any],
    *,
    formal_record: dict[str, Any] | None = None,
    alcuin_deadlock_cert: bool = False,
) -> dict[str, Any] | None:
    """Extract a receiver-schema UNSAT certificate from formal_record or solver."""
    _require_known_theory(theory_name)
    if theory_name == "pair_exclusion":
        ctx = _pair_exclusion_predation_context(spec)
        if ctx is None or not _is_standard_alcuin_boundary(spec):
            return None
        cap, tau, pred_edges, matching = ctx
        if cap < tau:
            return {"matching": matching}
        if alcuin_deadlock_cert and _is_alcuin_deadlock_applicable(spec, cap, tau):
            return alcuin_deadlock_certificate(pred_edges, tau)
        return None

    raw_cert: object = (
        formal_record.get("unsat_certificate")
        if isinstance(formal_record, dict)
        else None
    )
    if not isinstance(raw_cert, dict):
        solve_res = load_theory(theory_name).solve(spec)
        if solve_res.sat or not isinstance(solve_res.formal_record, dict):
            return None
        raw_cert = solve_res.formal_record.get("unsat_certificate")
        if not isinstance(raw_cert, dict):
            return None

    if theory_name == "bipartite_vertex_cover":
        return {"matching": [list(pair) for pair in raw_cert["matching"]]}
    if theory_name == "step_precedence":
        return {"cycle": [list(edge) for edge in raw_cert["cycle"]]}
    if theory_name == "critical_path_scheduling":
        if raw_cert.get("type") == "cycle":
            return {"cycle": [list(edge) for edge in raw_cert["cycle"]]}
        return {"critical_path": list(raw_cert["critical_path"])}
    if theory_name == "parallel_workflow_cover":
        if raw_cert.get("type") == "cycle":
            return {"cycle": [list(edge) for edge in raw_cert["cycle"]]}
        return {"antichain": list(raw_cert["members"])}
    if theory_name == "weighted_exclusion":
        return _extract_weighted_exclusion_edge_flows(raw_cert["flow_dict"])
    if theory_name == "binary_clause_logic":
        return _extract_binary_clause_logic_cert(spec, raw_cert)
    return _extract_temporal_clause_logic_cert(spec, raw_cert)


# ---------------------------------------------------------------------------
# 5. MacroDAG positive-scale upstream dependency resolution
# ---------------------------------------------------------------------------


def required_upstream_sat_units(
    dag_spec: dict[str, Any],
    unsat_unit_id: str,
    unit_order: Sequence[str] | None = None,
) -> list[str]:
    """Return upstream unit IDs required to stay SAT for unsat_unit_id's failure."""
    G_pos: nx.DiGraph = nx.DiGraph()
    for uid in dag_spec.get("unit_specs", {}):
        G_pos.add_node(uid)
    if unit_order is not None:
        for uid in unit_order:
            G_pos.add_node(uid)
    G_pos.add_node(unsat_unit_id)

    for edge in dag_spec.get("edges", []):
        src_uid = _unit_id_from_slug(edge["from"])
        dst_uid = _unit_id_from_slug(edge["to"])
        G_pos.add_node(src_uid)
        G_pos.add_node(dst_uid)
        scale = edge.get("scale", 1)
        is_positive_scale = _is_finite_number(scale) and scale > 0
        if _edge_to_dim(edge) == Dimension.ENTITY_SET or is_positive_scale:
            G_pos.add_edge(src_uid, dst_uid)

    ancestors = nx.ancestors(G_pos, unsat_unit_id)
    if unit_order is not None:
        return [uid for uid in unit_order if uid in ancestors]
    return [uid for uid in nx.topological_sort(G_pos) if uid in ancestors]
