"""Canonicalization, isomorphism-invariant WL fingerprinting, and dedup index.

Provides deterministic problem-only canonicalization, Weisfeiler-Lehman graph
hashing (with and without scalar bounds), and an index for deduplicating
generated specs against held-out catalogs and previously registered specs.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import networkx as nx

from cspgen._paths import data_root
from theories.base import load_theory
from theories.macro_dag import _port_from_slug, _unit_id_from_slug
from theories.temporal_clause_logic.valid_state import (
    MAX_HORIZON as MAX_TEMPORAL_HORIZON,
)

_MACRO_DAG_FORMATS = ("macro_dag", "macro_dag_v1")


@dataclass(frozen=True)
class SpecFingerprint:
    kind: str  # "single_theory" or "macro_dag"
    theory: str  # theory name or "macro_dag"
    dedup_hash: str  # 64-char hex SHA-256 (isomorphism-invariant, includes scalar bound / edge scale+offset)
    structure_hash: str  # 64-char hex SHA-256 (isomorphism-invariant, excludes scalar bound)
    exact_hash: str  # 64-char hex SHA-256 (normalized JSON of problem-defining fields)
    unit_hashes: dict[str, str]  # {} for single_theory; {unit_id: unit_fp.dedup_hash} for macro_dag


def _canon_float(value: int | float | str) -> str:
    """Format a finite numeric scalar to fixed 9-decimal canonical string."""
    if isinstance(value, bool):
        raise ValueError(f"Expected finite int or float (not bool), got {value!r}")
    if isinstance(value, str):
        try:
            fval = float(value)
        except ValueError as err:
            raise ValueError(f"Expected finite int or float, got {value!r}") from err
    elif isinstance(value, (int, float)):
        fval = float(value)
    else:
        raise ValueError(f"Expected finite int or float (not bool), got {value!r}")
    if not math.isfinite(fval):
        raise ValueError(f"Expected finite value, got {value!r}")
    rounded = round(fval, 9)
    if rounded == 0.0:
        rounded = 0.0
    return f"{rounded:.9f}"


def _sha256_json(payload: Any) -> str:
    """Return 64-char hex SHA-256 digest of canonical ASCII JSON serialization."""
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def _sorted_undirected_pairs(pairs: list[Any] | tuple[Any, ...]) -> list[list[str]]:
    """Return sorted unique undirected [min(u, v), max(u, v)] string pairs."""
    unique: set[tuple[str, str]] = set()
    for pair in pairs:
        u = str(pair[0])
        v = str(pair[1])
        unique.add((u, v) if u <= v else (v, u))
    return [[u, v] for u, v in sorted(unique)]


def _sorted_directed_pairs(pairs: list[Any] | tuple[Any, ...]) -> list[list[str]]:
    """Return sorted unique directed [str(u), str(v)] pairs."""
    unique = {(str(pair[0]), str(pair[1])) for pair in pairs}
    return [[u, v] for u, v in sorted(unique)]


def _canonicalize_binary_clause(
    clause: dict[str, Any] | list[Any],
) -> tuple[tuple[str, bool], ...]:
    """Convert a binary_clause_logic clause into a sorted deduplicated 2-CNF tuple."""
    if isinstance(clause, list):
        return tuple(sorted({(str(item[0]), bool(item[1])) for item in clause}))
    ctype = clause.get("type")
    if ctype == "assertion":
        lit = clause["lit"]
        lits = {(str(lit["var"]), bool(lit["negated"]))}
    elif ctype == "disjunction":
        lits = {(str(item["var"]), bool(item["negated"])) for item in clause["literals"]}
    elif ctype == "implication":
        ante = clause["ante"]
        cons = clause["cons"]
        lits = {
            (str(ante["var"]), not bool(ante["negated"])),
            (str(cons["var"]), bool(cons["negated"])),
        }
    else:
        raise ValueError(f"Unknown binary_clause_logic clause type: {ctype!r}")
    return tuple(sorted(lits))


def _validate_temporal_horizon(horizon: object, context: str) -> int:
    """Validate that a temporal horizon is a non-bool int in 1..MAX_TEMPORAL_HORIZON."""
    if (
        isinstance(horizon, bool)
        or not isinstance(horizon, int)
        or horizon < 1
        or horizon > MAX_TEMPORAL_HORIZON
    ):
        raise ValueError(
            f"{context}: 'horizon' must be an int in 1..{MAX_TEMPORAL_HORIZON} "
            f"(bool excluded), got {horizon!r}"
        )
    return horizon


def _canonicalize_temporal_clause(
    clause: dict[str, Any] | list[Any],
    horizon: int,
) -> list[tuple[tuple[str, int, bool], ...]]:
    """Expand and convert a temporal_clause_logic clause into canonical 2-CNF tuples."""
    horizon = _validate_temporal_horizon(horizon, "_canonicalize_temporal_clause")
    if isinstance(clause, list):
        return [
            tuple(sorted({(str(item[0]), int(item[1]), bool(item[2])) for item in clause}))
        ]
    ctype = clause.get("type")
    if ctype == "assertion":
        lit = clause["lit"]
        steps = (int(lit["step"]),) if "step" in lit else range(horizon + 1)
        return [((str(lit["var"]), t, bool(lit["negated"])),) for t in steps]
    if ctype == "disjunction":
        lit0, lit1 = clause["literals"]
        steps = (int(lit0["step"]),) if "step" in lit0 else range(horizon + 1)
        out: list[tuple[tuple[str, int, bool], ...]] = []
        for t in steps:
            t1 = int(lit1["step"]) if "step" in lit1 else t
            lits = {
                (str(lit0["var"]), t, bool(lit0["negated"])),
                (str(lit1["var"]), t1, bool(lit1["negated"])),
            }
            out.append(tuple(sorted(lits)))
        return out
    if ctype == "implication":
        ante = clause["ante"]
        cons = clause["cons"]
        steps = (int(ante["step"]),) if "step" in ante else range(horizon + 1)
        out_imp: list[tuple[tuple[str, int, bool], ...]] = []
        for t in steps:
            tc = int(cons["step"]) if "step" in cons else t
            lits = {
                (str(ante["var"]), t, not bool(ante["negated"])),
                (str(cons["var"]), tc, bool(cons["negated"])),
            }
            out_imp.append(tuple(sorted(lits)))
        return out_imp
    raise ValueError(f"Unknown temporal_clause_logic clause type: {ctype!r}")


def _canon_bipartite_vertex_cover(spec: dict[str, Any]) -> dict[str, Any]:
    return {
        "theory": "bipartite_vertex_cover",
        "vertices": sorted(str(v) for v in spec["vertices"]),
        "edges": _sorted_undirected_pairs(spec["edges"]),
        "k": int(spec["k"]),
    }


def _canon_weighted_exclusion(spec: dict[str, Any]) -> dict[str, Any]:
    entities = sorted(str(e) for e in spec["entities"])
    raw_weights = spec["weights"]
    return {
        "theory": "weighted_exclusion",
        "entities": entities,
        "weights": {e: _canon_float(raw_weights[e]) for e in entities},
        "conflicts": _sorted_undirected_pairs(spec["conflicts"]),
        "budget": _canon_float(spec["budget"]),
    }


def _canon_pair_exclusion(spec: dict[str, Any]) -> dict[str, Any]:
    objects = sorted(str(o) for o in spec["objects"])
    raw_start = spec["start"]
    raw_goal = spec["goal"]
    return {
        "theory": "pair_exclusion",
        "objects": objects,
        "escort": str(spec["escort"]),
        "start": {o: str(raw_start[o]) for o in objects},
        "goal": {o: str(raw_goal[o]) for o in objects},
        "predation": _sorted_undirected_pairs(spec["predation"]),
        "capacity": int(spec["capacity"]),
    }


def _canon_critical_path_scheduling(spec: dict[str, Any]) -> dict[str, Any]:
    entities = sorted(str(e) for e in spec["entities"])
    raw_durations = spec["durations"]
    return {
        "theory": "critical_path_scheduling",
        "entities": entities,
        "durations": {e: int(raw_durations[e]) for e in entities},
        "dependencies": _sorted_directed_pairs(spec["dependencies"]),
        "deadline": int(spec["deadline"]),
    }


def _canon_parallel_workflow_cover(spec: dict[str, Any]) -> dict[str, Any]:
    return {
        "theory": "parallel_workflow_cover",
        "entities": sorted(str(e) for e in spec["entities"]),
        "dependencies": _sorted_directed_pairs(spec["dependencies"]),
        "workers": int(spec["workers"]),
    }


def _canon_step_precedence(spec: dict[str, Any]) -> dict[str, Any]:
    return {
        "theory": "step_precedence",
        "entities": sorted(str(e) for e in spec["entities"]),
        "dependencies": _sorted_directed_pairs(spec["dependencies"]),
    }


def _canon_binary_clause_logic(spec: dict[str, Any]) -> dict[str, Any]:
    propositions = sorted(str(p) for p in spec["propositions"])
    canon_clauses = sorted({_canonicalize_binary_clause(c) for c in spec["clauses"]})
    return {
        "theory": "binary_clause_logic",
        "propositions": propositions,
        "clauses": [[[var, neg] for var, neg in clause] for clause in canon_clauses],
    }


def _canon_temporal_clause_logic(spec: dict[str, Any]) -> dict[str, Any]:
    propositions = sorted(str(p) for p in spec["propositions"])
    horizon = _validate_temporal_horizon(
        spec["horizon"], "_canon_temporal_clause_logic"
    )
    clause_set: set[tuple[tuple[str, int, bool], ...]] = set()
    for clause in spec["clauses"]:
        for expanded in _canonicalize_temporal_clause(clause, horizon):
            clause_set.add(expanded)
    canon_clauses = sorted(clause_set)
    return {
        "theory": "temporal_clause_logic",
        "propositions": propositions,
        "horizon": horizon,
        "clauses": [
            [[var, step, neg] for var, step, neg in clause]
            for clause in canon_clauses
        ],
    }


_SINGLE_THEORY_CANONICALIZERS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "bipartite_vertex_cover": _canon_bipartite_vertex_cover,
    "weighted_exclusion": _canon_weighted_exclusion,
    "pair_exclusion": _canon_pair_exclusion,
    "critical_path_scheduling": _canon_critical_path_scheduling,
    "parallel_workflow_cover": _canon_parallel_workflow_cover,
    "step_precedence": _canon_step_precedence,
    "binary_clause_logic": _canon_binary_clause_logic,
    "temporal_clause_logic": _canon_temporal_clause_logic,
}


def _canon_macro_dag(spec: dict[str, Any]) -> dict[str, Any]:
    raw_edges = spec.get("edges", [])
    canon_edges: list[dict[str, Any]] = []
    for edge in raw_edges:
        canon_edges.append(
            {
                "from": str(edge["from"]),
                "to": str(edge["to"]),
                "scale": int(edge.get("scale", 1)),
                "offset": int(edge.get("offset", 0)),
                "causal_primitive": str(edge.get("causal_primitive") or ""),
                "from_record_key": str(edge.get("from_record_key") or ""),
            }
        )
    canon_edges.sort(
        key=lambda e: (
            e["from"],
            e["to"],
            e["scale"],
            e["offset"],
            e["causal_primitive"],
            e["from_record_key"],
        )
    )
    raw_units = spec["unit_specs"]
    unit_specs = {uid: canonicalize_spec(raw_units[uid]) for uid in sorted(raw_units)}
    out: dict[str, Any] = {
        "format": "macro_dag",
        "edges": canon_edges,
        "unit_specs": unit_specs,
    }
    raw_super = spec.get("supergraph_unit_specs")
    if isinstance(raw_super, dict) and len(raw_super) > 0:
        out["supergraph_unit_specs"] = {
            uid: canonicalize_spec(raw_super[uid]) for uid in sorted(raw_super)
        }
    return out


def canonicalize_spec(spec: dict[str, Any]) -> dict[str, Any]:
    """Strip metadata/certificates and return canonical problem-defining fields."""
    if not isinstance(spec, dict):
        raise ValueError(f"Expected spec dict, got {type(spec).__name__}")
    if spec.get("format") in _MACRO_DAG_FORMATS:
        return _canon_macro_dag(spec)
    theory = spec.get("theory")
    if not isinstance(theory, str) or theory not in _SINGLE_THEORY_CANONICALIZERS:
        raise ValueError(f"Unknown theory: {theory!r}")
    return _SINGLE_THEORY_CANONICALIZERS[theory](spec)


def _directed_incidence_wl(
    nodes: list[str] | set[str],
    node_labels: dict[str, str],
    directed_edges: list[tuple[str, str, str]],
) -> str:
    """Compute WL hash of a directed multigraph via its undirected incidence graph."""
    G = nx.Graph()
    for u in sorted(nodes):
        G.add_node(("v", u), lbl=f"v:{node_labels.get(u, '')}")
    for idx, (u, v, elbl) in enumerate(directed_edges):
        enode = ("e", idx)
        G.add_node(enode, lbl=f"e:{elbl}")
        G.add_edge(("v", u), enode, role="src")
        G.add_edge(("v", v), enode, role="dst")
    return str(
        nx.weisfeiler_lehman_graph_hash(
            G, node_attr="lbl", edge_attr="role", iterations=4, digest_size=16
        )
    )


def _wl_bipartite_vertex_cover(
    canon: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    vertices: list[str] = canon["vertices"]
    edges: list[list[str]] = canon["edges"]
    G = nx.Graph()
    for u in vertices:
        G.add_node(u, lbl="v")
    for u, v in edges:
        G.add_edge(u, v)
    wl = str(
        nx.weisfeiler_lehman_graph_hash(G, node_attr="lbl", iterations=4, digest_size=16)
    )
    structure_payload = {
        "theory": "bipartite_vertex_cover",
        "n": len(vertices),
        "m": len(edges),
        "deg_seq": sorted(dict(G.degree()).values()),
        "wl": wl,
    }
    dedup_payload = {**structure_payload, "k": canon["k"]}
    return structure_payload, dedup_payload


def _wl_weighted_exclusion(
    canon: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    entities: list[str] = canon["entities"]
    weights: dict[str, str] = canon["weights"]
    conflicts: list[list[str]] = canon["conflicts"]
    G = nx.Graph()
    for u in entities:
        G.add_node(u, lbl=f"w:{weights[u]}")
    for u, v in conflicts:
        G.add_edge(u, v)
    wl = str(
        nx.weisfeiler_lehman_graph_hash(G, node_attr="lbl", iterations=4, digest_size=16)
    )
    structure_payload = {
        "theory": "weighted_exclusion",
        "n": len(entities),
        "m": len(conflicts),
        "weights": sorted(weights[u] for u in entities),
        "wl": wl,
    }
    dedup_payload = {**structure_payload, "budget": canon["budget"]}
    return structure_payload, dedup_payload


def _wl_pair_exclusion(canon: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    objects: list[str] = canon["objects"]
    escort: str = canon["escort"]
    start: dict[str, str] = canon["start"]
    goal: dict[str, str] = canon["goal"]
    predation: list[list[str]] = canon["predation"]
    G = nx.Graph()
    for o in objects:
        lbl = f"escort:{int(o == escort)}|s:{start.get(o, 'L')}|g:{goal.get(o, 'R')}"
        G.add_node(o, lbl=lbl)
    for u, v in predation:
        G.add_edge(u, v)
    wl = str(
        nx.weisfeiler_lehman_graph_hash(G, node_attr="lbl", iterations=4, digest_size=16)
    )
    structure_payload = {
        "theory": "pair_exclusion",
        "n": len(objects),
        "m": len(predation),
        "deg_seq": sorted(dict(G.degree()).values()),
        "wl": wl,
    }
    dedup_payload = {**structure_payload, "capacity": canon["capacity"]}
    return structure_payload, dedup_payload


def _wl_critical_path_scheduling(
    canon: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    entities: list[str] = canon["entities"]
    durations: dict[str, int] = canon["durations"]
    deps: list[list[str]] = canon["dependencies"]
    node_labels = {e: f"dur:{durations[e]}" for e in entities}
    directed_edges = [(u, v, "") for u, v in deps]
    wl = _directed_incidence_wl(entities, node_labels, directed_edges)
    structure_payload = {
        "theory": "critical_path_scheduling",
        "n": len(entities),
        "m": len(deps),
        "durations": sorted(durations[e] for e in entities),
        "wl": wl,
    }
    dedup_payload = {**structure_payload, "deadline": canon["deadline"]}
    return structure_payload, dedup_payload


def _wl_parallel_workflow_cover(
    canon: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    entities: list[str] = canon["entities"]
    deps: list[list[str]] = canon["dependencies"]
    node_labels = {e: "" for e in entities}
    directed_edges = [(u, v, "") for u, v in deps]
    wl = _directed_incidence_wl(entities, node_labels, directed_edges)
    structure_payload = {
        "theory": "parallel_workflow_cover",
        "n": len(entities),
        "m": len(deps),
        "wl": wl,
    }
    dedup_payload = {**structure_payload, "workers": canon["workers"]}
    return structure_payload, dedup_payload


def _wl_step_precedence(canon: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    entities: list[str] = canon["entities"]
    deps: list[list[str]] = canon["dependencies"]
    node_labels = {e: "" for e in entities}
    directed_edges = [(u, v, "") for u, v in deps]
    wl = _directed_incidence_wl(entities, node_labels, directed_edges)
    structure_payload = {
        "theory": "step_precedence",
        "n": len(entities),
        "m": len(deps),
        "wl": wl,
    }
    return structure_payload, structure_payload


def _wl_binary_clause_logic(
    canon: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    propositions: list[str] = canon["propositions"]
    clauses: list[list[list[Any]]] = canon["clauses"]
    G = nx.Graph()
    for p in propositions:
        G.add_node(("var", p), lbl="var")
        for neg in (False, True):
            G.add_node(("lit", p, neg), lbl="lit:neg" if neg else "lit:pos")
            G.add_edge(("var", p), ("lit", p, neg), role="var")
    for idx, lits in enumerate(clauses):
        cnode = ("c", idx)
        G.add_node(cnode, lbl=f"c:{len(lits)}")
        for p, neg in lits:
            G.add_edge(cnode, ("lit", p, neg), role="in")
    wl = str(
        nx.weisfeiler_lehman_graph_hash(
            G, node_attr="lbl", edge_attr="role", iterations=4, digest_size=16
        )
    )
    structure_payload = {
        "theory": "binary_clause_logic",
        "n": len(propositions),
        "m": len(clauses),
        "wl": wl,
    }
    return structure_payload, structure_payload


def _wl_temporal_clause_logic(
    canon: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    propositions: list[str] = canon["propositions"]
    horizon = _validate_temporal_horizon(
        canon["horizon"], "_wl_temporal_clause_logic"
    )
    clauses: list[list[list[Any]]] = canon["clauses"]
    G = nx.Graph()
    for p in propositions:
        G.add_node(("var", p), lbl="var")
        for step in range(horizon + 1):
            for neg in (False, True):
                lbl = f"lit:{step}:{'neg' if neg else 'pos'}"
                G.add_node(("lit", p, step, neg), lbl=lbl)
                G.add_edge(("var", p), ("lit", p, step, neg), role=f"t:{step}")
    for idx, lits in enumerate(clauses):
        cnode = ("c", idx)
        G.add_node(cnode, lbl=f"c:{len(lits)}")
        for p, step, neg in lits:
            G.add_edge(cnode, ("lit", p, step, neg), role="in")
    wl = str(
        nx.weisfeiler_lehman_graph_hash(
            G, node_attr="lbl", edge_attr="role", iterations=4, digest_size=16
        )
    )
    structure_payload = {
        "theory": "temporal_clause_logic",
        "n": len(propositions),
        "horizon": horizon,
        "m": len(clauses),
        "wl": wl,
    }
    return structure_payload, structure_payload


_SINGLE_THEORY_PAYLOAD_BUILDERS: dict[
    str, Callable[[dict[str, Any]], tuple[dict[str, Any], dict[str, Any]]]
] = {
    "bipartite_vertex_cover": _wl_bipartite_vertex_cover,
    "weighted_exclusion": _wl_weighted_exclusion,
    "pair_exclusion": _wl_pair_exclusion,
    "critical_path_scheduling": _wl_critical_path_scheduling,
    "parallel_workflow_cover": _wl_parallel_workflow_cover,
    "step_precedence": _wl_step_precedence,
    "binary_clause_logic": _wl_binary_clause_logic,
    "temporal_clause_logic": _wl_temporal_clause_logic,
}


def _fingerprint_from_canon(canon: dict[str, Any]) -> SpecFingerprint:
    exact_hash = _sha256_json(canon)
    if canon.get("format") == "macro_dag":
        return _fingerprint_macro_dag(canon, exact_hash)
    theory = str(canon["theory"])
    structure_payload, dedup_payload = _SINGLE_THEORY_PAYLOAD_BUILDERS[theory](canon)
    return SpecFingerprint(
        kind="single_theory",
        theory=theory,
        dedup_hash=_sha256_json(dedup_payload),
        structure_hash=_sha256_json(structure_payload),
        exact_hash=exact_hash,
        unit_hashes={},
    )


def _fingerprint_macro_dag(canon: dict[str, Any], exact_hash: str) -> SpecFingerprint:
    unit_specs: dict[str, dict[str, Any]] = canon["unit_specs"]
    super_specs: dict[str, dict[str, Any]] = canon.get("supergraph_unit_specs", {})
    edges: list[dict[str, Any]] = canon["edges"]

    unit_fps: dict[str, SpecFingerprint] = {
        uid: _fingerprint_from_canon(unit_specs[uid]) for uid in sorted(unit_specs)
    }
    super_fps: dict[str, SpecFingerprint] = {
        uid: _fingerprint_from_canon(super_specs[uid])
        for uid in sorted(unit_specs)
        if uid in super_specs
    }

    directed_edges: list[tuple[str, str, str]] = []
    for edge in edges:
        src_slug = str(edge["from"])
        dst_slug = str(edge["to"])
        src_uid = _unit_id_from_slug(src_slug)
        dst_uid = _unit_id_from_slug(dst_slug)
        src_port = _port_from_slug(src_slug) or ""
        dst_port = _port_from_slug(dst_slug) or ""
        elbl = (
            f"{src_port}->{dst_port}"
            f"|s:{int(edge.get('scale', 1))}"
            f"|o:{int(edge.get('offset', 0))}"
            f"|cp:{edge.get('causal_primitive') or ''}"
            f"|frk:{edge.get('from_record_key') or ''}"
        )
        directed_edges.append((src_uid, dst_uid, elbl))
    directed_edges.sort()

    dedup_node_labels: dict[str, str] = {}
    struct_node_labels: dict[str, str] = {}
    for uid in sorted(unit_specs):
        unit_theory = str(unit_specs[uid]["theory"])
        unit_fp = unit_fps[uid]
        super_fp = super_fps.get(uid)
        sdh = super_fp.dedup_hash if super_fp is not None else ""
        ssh = super_fp.structure_hash if super_fp is not None else ""
        dedup_node_labels[uid] = f"u:{unit_theory}|dh:{unit_fp.dedup_hash}|sdh:{sdh}"
        struct_node_labels[uid] = (
            f"u:{unit_theory}|sh:{unit_fp.structure_hash}|ssh:{ssh}"
        )

    unit_ids = sorted(unit_specs)
    dedup_wl = _directed_incidence_wl(unit_ids, dedup_node_labels, directed_edges)
    struct_wl = _directed_incidence_wl(unit_ids, struct_node_labels, directed_edges)
    unit_theories = sorted(str(unit_specs[uid]["theory"]) for uid in unit_specs)

    structure_payload = {
        "format": "macro_dag",
        "unit_count": len(unit_specs),
        "edge_count": len(edges),
        "unit_theories": unit_theories,
        "wl": struct_wl,
    }
    dedup_payload = {
        "format": "macro_dag",
        "unit_count": len(unit_specs),
        "edge_count": len(edges),
        "unit_theories": unit_theories,
        "wl": dedup_wl,
    }
    return SpecFingerprint(
        kind="macro_dag",
        theory="macro_dag",
        dedup_hash=_sha256_json(dedup_payload),
        structure_hash=_sha256_json(structure_payload),
        exact_hash=exact_hash,
        unit_hashes={uid: unit_fps[uid].dedup_hash for uid in sorted(unit_fps)},
    )


def fingerprint_spec(spec: dict[str, Any]) -> SpecFingerprint:
    """Compute exact and isomorphism-invariant WL fingerprints for a spec."""
    canon = canonicalize_spec(spec)
    return _fingerprint_from_canon(canon)


@dataclass
class DedupIndex:
    """Index of held-out and previously generated spec fingerprints."""

    held_out_dedup_hashes: set[str] = field(default_factory=set)
    held_out_structure_hashes: set[str] = field(default_factory=set)
    held_out_exact_hashes: set[str] = field(default_factory=set)
    held_out_sources: dict[str, str] = field(default_factory=dict)
    seen_dedup_hashes: set[str] = field(default_factory=set)
    seen_exact_hashes: set[str] = field(default_factory=set)

    @property
    def held_out_count(self) -> int:
        return len(self.held_out_dedup_hashes)

    @property
    def seen_count(self) -> int:
        return len(self.seen_dedup_hashes)

    def add_held_out(self, spec: dict[str, Any], source: str = "") -> SpecFingerprint:
        fp = fingerprint_spec(spec)
        self.held_out_dedup_hashes.add(fp.dedup_hash)
        self.held_out_structure_hashes.add(fp.structure_hash)
        self.held_out_exact_hashes.add(fp.exact_hash)
        if source:
            self.held_out_sources.setdefault(fp.dedup_hash, source)
            self.held_out_sources.setdefault(fp.structure_hash, source)
            self.held_out_sources.setdefault(fp.exact_hash, source)
        return fp

    def _index_pair_exclusion_twin(
        self,
        entry: dict[str, Any],
        source: str,
        pair_exclusion_theory: Any,
    ) -> int:
        sat_flag = entry.get("sat")
        is_sat = (
            bool(sat_flag)
            if isinstance(sat_flag, bool)
            else pair_exclusion_theory.solve(entry).sat
        )
        if not is_sat:
            return 0
        try:
            twin = pair_exclusion_theory.make_twin(entry)
        except ValueError:
            return 0
        self.add_held_out(twin, source=source)
        return 1

    def load_catalog_file(
        self,
        path: Path,
        *,
        theory_override: str | None = None,
    ) -> int:
        raw = json.loads(path.read_text(encoding="utf-8"))
        entries = raw if isinstance(raw, list) else [raw]
        added = 0
        pair_exclusion_theory: Any = None
        for idx, raw_entry in enumerate(entries):
            if not isinstance(raw_entry, dict):
                continue
            entry = raw_entry
            if theory_override is not None and "theory" not in entry:
                entry = {**entry, "theory": theory_override}
            entry_source = f"{path}#{idx}" if isinstance(raw, list) else str(path)
            self.add_held_out(entry, source=entry_source)
            added += 1

            twin = entry.get("unsat_twin")
            if isinstance(twin, dict):
                twin_theory = twin.get("theory") or entry.get("theory") or theory_override
                twin_spec = (
                    twin
                    if "theory" in twin or twin_theory is None
                    else {**twin, "theory": twin_theory}
                )
                self.add_held_out(twin_spec, source=f"{entry_source}:unsat_twin")
                added += 1
            elif entry.get("theory") == "pair_exclusion":
                if pair_exclusion_theory is None:
                    pair_exclusion_theory = load_theory("pair_exclusion")
                added += self._index_pair_exclusion_twin(
                    entry,
                    f"{entry_source}:synthesized_unsat_twin",
                    pair_exclusion_theory,
                )
        return added

    def load_macro_dag_file(self, path: Path) -> int:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Expected dict in MacroDAG file {path}")
        self.add_held_out(data, source=str(path))
        return 1

    @classmethod
    def from_repo_held_out(
        cls,
        repo_root: Path | None = None,
        *,
        include_specs_pair_exclusion: bool = True,
    ) -> DedupIndex:
        root = repo_root if repo_root is not None else data_root()
        index = cls()
        for catalog_path in sorted((root / "catalogs").glob("*/canonical.json")):
            index.load_catalog_file(catalog_path, theory_override=catalog_path.parent.name)
        specs_dir = root / "specs" / "pair_exclusion"
        if include_specs_pair_exclusion and specs_dir.is_dir():
            for spec_path in sorted(specs_dir.glob("*.json")):
                index.load_catalog_file(spec_path, theory_override="pair_exclusion")
        macro_dir = root / "generated" / "macro_dag"
        if macro_dir.is_dir():
            for macro_path in sorted(macro_dir.glob("*.json")):
                index.load_macro_dag_file(macro_path)
        return index

    @staticmethod
    def _coerce_fp(spec_or_fp: dict[str, Any] | SpecFingerprint) -> SpecFingerprint:
        if isinstance(spec_or_fp, SpecFingerprint):
            return spec_or_fp
        return fingerprint_spec(spec_or_fp)

    def is_held_out(
        self,
        spec_or_fp: dict[str, Any] | SpecFingerprint,
        *,
        check_structure: bool = True,
    ) -> bool:
        fp = self._coerce_fp(spec_or_fp)
        if fp.dedup_hash in self.held_out_dedup_hashes:
            return True
        if fp.exact_hash in self.held_out_exact_hashes:
            return True
        return check_structure and fp.structure_hash in self.held_out_structure_hashes

    def is_duplicate(
        self,
        spec_or_fp: dict[str, Any] | SpecFingerprint,
        *,
        check_held_out_structure: bool = True,
    ) -> bool:
        fp = self._coerce_fp(spec_or_fp)
        if self.is_held_out(fp, check_structure=check_held_out_structure):
            return True
        if fp.dedup_hash in self.seen_dedup_hashes:
            return True
        return fp.exact_hash in self.seen_exact_hashes

    def register(
        self,
        spec_or_fp: dict[str, Any] | SpecFingerprint,
        *,
        check_held_out_structure: bool = True,
    ) -> tuple[bool, SpecFingerprint]:
        fp = self._coerce_fp(spec_or_fp)
        if self.is_duplicate(fp, check_held_out_structure=check_held_out_structure):
            return False, fp
        self.seen_dedup_hashes.add(fp.dedup_hash)
        self.seen_exact_hashes.add(fp.exact_hash)
        return True, fp

    def register_pair(
        self,
        sat_spec: dict[str, Any],
        unsat_spec: dict[str, Any],
        *,
        check_held_out_structure: bool = True,
    ) -> tuple[bool, SpecFingerprint, SpecFingerprint]:
        sat_fp = fingerprint_spec(sat_spec)
        unsat_fp = fingerprint_spec(unsat_spec)
        if (
            self.is_duplicate(sat_fp, check_held_out_structure=check_held_out_structure)
            or self.is_duplicate(
                unsat_fp, check_held_out_structure=check_held_out_structure
            )
            or sat_fp.dedup_hash == unsat_fp.dedup_hash
        ):
            return False, sat_fp, unsat_fp
        self.seen_dedup_hashes.add(sat_fp.dedup_hash)
        self.seen_exact_hashes.add(sat_fp.exact_hash)
        self.seen_dedup_hashes.add(unsat_fp.dedup_hash)
        self.seen_exact_hashes.add(unsat_fp.exact_hash)
        return True, sat_fp, unsat_fp
