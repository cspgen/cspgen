"""Standalone zero-LLM RLVR prompt formatting, grading, and reward scoring.

Provides deterministic, stateless, thread/process-safe grading and reward
computation for single-theory and MacroDAG receiver completions without
importing `litellm`, `dotenv`, or LLM extractor modules at import time.
"""

from __future__ import annotations

import json
import math
import threading
from dataclasses import dataclass, field
from typing import Any

import networkx as nx

from theories.base import SolveResult, load_theory
from theories.macro_dag import _unit_id_from_slug
from theories.macro_dag_certified import CertifiedMacroDAGSpec
from theories.unsat_grading import (
    extract_oracle_unsat_certificate,
    required_upstream_sat_units,
    supports_unsat_certificate,
    translate_unsat_certificate,
    unsat_cert_schema_hint,
    verify_unsat_certificate,
)

DEFAULT_SYSTEM_PROMPT = "You are a formal problem solver. Output ONLY valid JSON."
REASONING_JSON_SYSTEM_PROMPT = (
    "You are a formal problem solver. Reason step by step before answering, "
    "then output ONLY the final valid JSON object inside a ```json ... ``` "
    "code block with no trailing text after the block."
)
VALID_PROMPT_STYLES: frozenset[str] = frozenset({"json_only", "reasoning_json"})
PROMPT_STYLE_SYSTEM_PROMPTS: dict[str, str] = {
    "json_only": DEFAULT_SYSTEM_PROMPT,
    "reasoning_json": REASONING_JSON_SYSTEM_PROMPT,
}


def _validate_prompt_style(prompt_style: str) -> str:
    if prompt_style not in VALID_PROMPT_STYLES:
        raise ValueError(
            f"prompt_style must be one of {sorted(VALID_PROMPT_STYLES)}, got {prompt_style!r}"
        )
    return prompt_style


def _json_instruction_line(keys_phrase: str, prompt_style: str) -> str:
    style = _validate_prompt_style(prompt_style)
    if style == "reasoning_json":
        return (
            "Reason step by step, then output ONLY the final valid JSON object "
            f"inside a ```json ... ``` code block with keys {keys_phrase}:"
        )
    return f"Return ONLY a single JSON object with keys {keys_phrase}:"

_WITNESS_SCHEMA_HINTS: dict[str, str] = {
    "pair_exclusion": (
        'JSON object step-indexed bank map {"0": {"<obj>": "L"|"R", ...}, ..., "<T>": {...}}'
    ),
    "step_precedence": 'JSON object {"order": ["<task_1>", "<task_2>", ...]} (not a bare list)',
    "critical_path_scheduling": (
        'JSON object {"order": ["<task>", ...], "critical_path": ["<task>", ...], '
        '"critical_path_length": <int>}'
    ),
    "bipartite_vertex_cover": 'JSON object {"cover": ["<vertex>", ...]} (not a bare list)',
    "weighted_exclusion": 'JSON object {"cover": ["<entity>", ...]} (not a bare list)',
    "parallel_workflow_cover": (
        'JSON object {"chain_cover": [["<task>", ...], ...]} (not a bare list)'
    ),
    "binary_clause_logic": 'JSON object {"model": {"<prop>": true|false, ...}}',
    "temporal_clause_logic": 'JSON object {"model": {"<prop>": [true|false, ...], ...}}',
}

_SOLVE_LOCK = threading.Lock()


@dataclass
class EvalItem:
    """Single-theory or MacroDAG evaluation problem rendered into prose."""

    item_id: str
    kind: str  # "single_theory" | "macro_dag"
    theory: str
    level: int
    prose: str
    spec: dict[str, Any]
    expected_sat: bool
    unit_theories: dict[str, str] = field(default_factory=dict)
    unit_order: list[str] = field(default_factory=list)
    theme: str | None = None
    name_map: dict[str, str] = field(default_factory=dict)
    unit_name_maps: dict[str, dict[str, str]] = field(default_factory=dict)
    motif: str | None = None


@dataclass
class GradeResult:
    """Deterministic replay-validation verdict for a receiver response."""

    passed: bool
    reason: str | None
    predicted_sat: bool | None
    unit_results: dict[str, bool] = field(default_factory=dict)
    diagnostic_trace: dict[str, Any] | None = None
    unsat_cert_status: str | None = None


@dataclass
class RewardResult:
    """Structured RLVR reward and component breakdown for a receiver completion."""

    reward: float
    passed: bool
    format_ok: bool
    sat_ok: bool
    witness_ok: bool
    unsat_cert_status: str | None = None
    reason: str | None = None
    unit_pass_fraction: float | None = None
    components: dict[str, float] = field(default_factory=dict)


def _solve_theory(theory_name: str, spec: dict[str, Any]) -> SolveResult:
    """Run theory.solve(spec) under a lock to guard Z3's global C++ context."""
    theory = load_theory(theory_name)
    with _SOLVE_LOCK:
        return theory.solve(spec)


class _JsonRecursionError(ValueError):
    """Raised when JSON nesting depth exceeds Python's recursion limit."""


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant not allowed: {token!r}")


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON object key: {key!r}")
        result[key] = value
    return result


def _strict_json_loads(text: str) -> Any:
    try:
        return json.loads(
            text,
            parse_constant=_reject_json_constant,
            object_pairs_hook=_reject_duplicate_json_keys,
        )
    except RecursionError as exc:
        raise _JsonRecursionError(
            "JSON nesting depth exceeded recursion limit"
        ) from exc


def _extract_final_fenced_block(raw: str) -> str | None:
    """Return the body of the final closed Markdown fenced block, or None if absent."""
    if "```" not in raw:
        return None
    n = len(raw)
    pos = 0
    last_block: str | None = None
    last_end = 0
    while True:
        open_idx = raw.find("```", pos)
        if open_idx == -1:
            break
        body_start = open_idx + 3
        while body_start < n:
            ch = raw[body_start]
            if ch.isascii() and (ch.isalnum() or ch in "_-"):
                body_start += 1
            else:
                break
        while body_start < n and raw[body_start] in " \t":
            body_start += 1
        if body_start < n and raw[body_start] == "\r":
            body_start += 1
        if body_start < n and raw[body_start] == "\n":
            body_start += 1
        close_idx = raw.find("```", body_start)
        if close_idx == -1:
            raise ValueError("Unclosed Markdown fenced code block")
        last_block = raw[body_start:close_idx]
        last_end = close_idx + 3
        pos = last_end
    if last_block is None:
        raise ValueError("Unclosed Markdown fenced code block")
    if raw[last_end:].strip():
        raise ValueError("Trailing non-whitespace text after final fenced code block")
    return last_block


def _find_trailing_json_object_start(stripped: str) -> int:
    """Scan backward from a trailing '}' to find the matching '{', or -1."""
    depth = 0
    in_string = False
    for i in range(len(stripped) - 1, -1, -1):
        ch = stripped[i]
        if in_string:
            if ch == '"':
                bs = 0
                j = i - 1
                while j >= 0 and stripped[j] == "\\":
                    bs += 1
                    j -= 1
                if bs % 2 == 0:
                    in_string = False
        else:
            if ch == '"':
                in_string = True
            elif ch == "}":
                depth += 1
            elif ch == "{":
                depth -= 1
                if depth == 0:
                    return i
    return -1


def _is_valid_stage3_prefix(prefix: str) -> bool:
    """Return True if an unfenced prefix cleanly precedes a standalone JSON object."""
    prefix_r = prefix.rstrip()
    if not prefix_r:
        return True
    if prefix_r[-1] in '}]"([{':
        return False
    if prefix_r.endswith(",") and prefix_r[:-1].rstrip().endswith(("}", "]")):
        return False
    in_dq = False
    brace_depth = 0
    bracket_depth = 0
    i = 0
    n = len(prefix)
    while i < n:
        ch = prefix[i]
        if in_dq:
            if ch == "\\":
                i += 2
                continue
            if ch == '"':
                in_dq = False
        else:
            if ch == '"':
                in_dq = True
            elif ch == "{":
                brace_depth += 1
            elif ch == "}":
                brace_depth = max(0, brace_depth - 1)
            elif ch == "[":
                bracket_depth += 1
            elif ch == "]":
                bracket_depth = max(0, bracket_depth - 1)
        i += 1
    return not in_dq and brace_depth == 0 and bracket_depth == 0


def _parse_json_object(raw: str) -> dict[str, Any]:
    """Parse a strict JSON object from raw text using 3 hardened stages."""
    if not isinstance(raw, str):
        raise ValueError("Receiver response must be a string")
    stripped = raw.strip()
    if not stripped:
        raise ValueError("Empty receiver response")

    # 1. Direct full-string JSON object
    try:
        data = _strict_json_loads(stripped)
    except _JsonRecursionError:
        raise
    except (json.JSONDecodeError, ValueError):
        pass
    else:
        if isinstance(data, dict):
            return data
        raise ValueError("Receiver response JSON is not an object")

    # 2. Markdown fenced code blocks (O(N) scan; final block only, no fallback)
    fenced_block = _extract_final_fenced_block(raw)
    if fenced_block is not None:
        data = _strict_json_loads(fenced_block.strip())
        if not isinstance(data, dict):
            raise ValueError("Final fenced code block does not contain a JSON object")
        return data

    # 3. Unfenced reasoning prefix + single trailing balanced JSON object
    if not stripped.endswith("}"):
        raise ValueError("No valid JSON object found at end of receiver response")
    start = _find_trailing_json_object_start(stripped)
    if start < 0 or not _is_valid_stage3_prefix(stripped[:start]):
        raise ValueError("No valid JSON object found in receiver response")
    data = _strict_json_loads(stripped[start:])
    if not isinstance(data, dict):
        raise ValueError("No valid JSON object found in receiver response")
    return data


def _validate_macro_dag_spec_local(spec: dict[str, Any]) -> CertifiedMacroDAGSpec:
    """Validate a MacroDAG spec dict using CertifiedMacroDAGSpec without prose imports."""
    validated = CertifiedMacroDAGSpec.model_validate(spec)
    if not validated.unit_specs:
        raise ValueError("MacroDAG spec must define at least one unit in 'unit_specs'")
    unit_keys = set(validated.unit_specs.keys())
    record_keys = set(validated.formal_records.keys())
    if unit_keys != record_keys:
        raise ValueError(
            "MacroDAG spec unit_specs and formal_records key sets must match: "
            f"missing_records={sorted(unit_keys - record_keys)}, "
            f"extra_records={sorted(record_keys - unit_keys)}"
        )
    return validated


def _topological_unit_order_local(validated: CertifiedMacroDAGSpec) -> list[str]:
    """Return deterministic lexicographical topological unit ordering for any N-unit DAG."""
    graph: nx.DiGraph = nx.DiGraph()
    unit_ids = set(validated.unit_specs.keys())
    for uid in sorted(unit_ids):
        graph.add_node(uid)

    for edge in validated.edges:
        src_uid = _unit_id_from_slug(edge.from_slug)
        dst_uid = _unit_id_from_slug(edge.to_slug)
        if src_uid not in unit_ids:
            raise ValueError(
                f"Edge 'from' unit {src_uid!r} not found in unit_specs keys: {sorted(unit_ids)}"
            )
        if dst_uid not in unit_ids:
            raise ValueError(
                f"Edge 'to' unit {dst_uid!r} not found in unit_specs keys: {sorted(unit_ids)}"
            )
        if src_uid == dst_uid:
            raise ValueError(f"Self-loop MacroDAG edge on unit {src_uid!r} is invalid")
        graph.add_edge(src_uid, dst_uid)

    if not nx.is_directed_acyclic_graph(graph):
        raise ValueError("MacroDAG edges contain a directed cycle")

    return list(nx.lexicographical_topological_sort(graph))


def classify_macro_dag_motif(spec: dict[str, Any]) -> str:
    """Classify a MacroDAG spec deterministically into its topology motif."""
    graph: nx.DiGraph = nx.DiGraph()
    for uid in spec.get("unit_specs", {}):
        graph.add_node(uid)
    for edge in spec.get("edges", []):
        if (
            isinstance(edge, dict)
            and isinstance(edge.get("from"), str)
            and isinstance(edge.get("to"), str)
        ):
            graph.add_edge(
                _unit_id_from_slug(edge["from"]),
                _unit_id_from_slug(edge["to"]),
            )
    n = graph.number_of_nodes()
    if n == 0:
        return "other"
    if nx.number_weakly_connected_components(graph) >= 2:
        return "parallel_chains"
    max_in = max(graph.in_degree(u) for u in graph.nodes())
    max_out = max(graph.out_degree(u) for u in graph.nodes())
    if max_in <= 1 and max_out <= 1:
        return "linear_2" if n == 2 else "chain_deep"
    if max_in <= 1 and max_out >= 2:
        return "fan_out"
    if max_in >= 2 and max_out <= 1:
        return "fan_in"
    if any(graph.in_degree(u) >= 2 and graph.out_degree(u) >= 2 for u in graph.nodes()):
        return "hourglass"
    if nx.transitive_reduction(graph).number_of_edges() < graph.number_of_edges():
        return "skip"
    sources = [u for u in graph.nodes() if graph.in_degree(u) == 0]
    sinks = [u for u in graph.nodes() if graph.out_degree(u) == 0]
    if len(sources) == 1 and len(sinks) == 1:
        return "diamond"
    if len(sources) == 2 and len(sinks) == 2:
        return "n_shape"
    return "other"


def _macro_dag_edge_labels(spec: dict[str, Any]) -> list[str]:
    edges = spec.get("edges")
    if not isinstance(edges, list):
        return []
    pairs = [
        (str(edge.get("from", "")), str(edge.get("to", "")))
        for edge in edges
        if isinstance(edge, dict)
    ]
    return [f"{src} -> {dst}" for src, dst in sorted(pairs)]


def _build_single_theory_prompt(
    item: EvalItem,
    *,
    require_unsat_cert: bool,
    prompt_style: str = "json_only",
    alcuin_deadlock_cert: bool = False,
) -> str:
    hint = _WITNESS_SCHEMA_HINTS.get(item.theory, "{...}")
    if not require_unsat_cert:
        instr = _json_instruction_line('"sat" and "witness"', prompt_style)
        return (
            "Solve the problem described below.\n"
            f"{instr}\n"
            "{\n"
            '  "sat": true or false,\n'
            f'  "witness": {hint} if sat is true, else null\n'
            "}\n"
            'When "sat" is true, "witness" MUST be a JSON object matching the exact schema above, '
            "NOT a bare JSON list.\n\n"
            f"Problem:\n{item.prose}"
        )
    unsat_hint = unsat_cert_schema_hint(
        item.theory, alcuin_deadlock_cert=alcuin_deadlock_cert
    )
    instr = _json_instruction_line('"sat", "witness", and "unsat_certificate"', prompt_style)
    return (
        "Solve the problem described below.\n"
        f"{instr}\n"
        "{\n"
        '  "sat": true or false,\n'
        f'  "witness": {hint} if sat is true, else null,\n'
        f'  "unsat_certificate": {unsat_hint} if sat is false, else null\n'
        "}\n"
        'When "sat" is true, "witness" MUST be a JSON object matching the exact schema above, '
        "NOT a bare JSON list.\n\n"
        f"Problem:\n{item.prose}"
    )


def _build_macro_dag_prompt(
    item: EvalItem,
    *,
    diagnostic_trace: bool,
    require_unsat_cert: bool,
    prompt_style: str = "json_only",
    alcuin_deadlock_cert: bool = False,
) -> str:
    unit_lines = [
        f"- {uid} ({item.unit_theories[uid]}): "
        f"{_WITNESS_SCHEMA_HINTS.get(item.unit_theories[uid], '{...}')}"
        for uid in item.unit_order
    ]
    unit_witness_header = (
        "Expected witness schema per unit "
        "(each unit witness MUST be a JSON object matching its schema, NOT a bare JSON list):\n"
    )
    if not require_unsat_cert:
        if not diagnostic_trace:
            instr = _json_instruction_line('"sat" and "unit_witnesses"', prompt_style)
            return (
                "Solve the coupled multi-phase problem described below.\n"
                f"{instr}\n"
                "{\n"
                '  "sat": true or false,\n'
                '  "unit_witnesses": {"<unit_id>": <witness>, ...} if sat is true, else null\n'
                "}\n\n"
                + unit_witness_header
                + "\n".join(unit_lines)
                + f"\n\nProblem:\n{item.prose}"
            )
        edge_labels = _macro_dag_edge_labels(item.spec)
        edge_lines = [f"- {label}: <numeric bridge value>" for label in edge_labels]
        instr = _json_instruction_line(
            '"sat", "unit_witnesses", "bridge_values", and "unit_sat"',
            prompt_style,
        )
        return (
            "Solve the coupled multi-phase problem described below.\n"
            f"{instr}\n"
            "{\n"
            '  "sat": true or false,\n'
            '  "unit_witnesses": {"<unit_id>": <witness>, ...} if sat is true, else null,\n'
            '  "bridge_values": {"<from> -> <to>": <number>, ...},\n'
            '  "unit_sat": {"<unit_id>": true or false, ...}\n'
            "}\n\n"
            + unit_witness_header
            + "\n".join(unit_lines)
            + "\n\nExpected bridge_values keys:\n"
            + ("\n".join(edge_lines) if edge_lines else "- (none)")
            + f"\n\nProblem:\n{item.prose}"
        )

    unit_unsat_lines = [
        f"- {uid} ({item.unit_theories[uid]}): "
        f"{unsat_cert_schema_hint(item.unit_theories[uid], alcuin_deadlock_cert=alcuin_deadlock_cert)}"
        for uid in item.unit_order
    ]
    if not diagnostic_trace:
        instr = _json_instruction_line(
            '"sat", "unit_witnesses", "unsat_unit", and "unsat_certificate"',
            prompt_style,
        )
        return (
            "Solve the coupled multi-phase problem described below.\n"
            f"{instr}\n"
            "{\n"
            '  "sat": true or false,\n'
            '  "unit_witnesses": {"<unit_id>": <witness>, ...} '
            "(all units if sat is true; required upstream SAT units if sat is false, else null),\n"
            '  "unsat_unit": "<unit_id>" if sat is false, else null,\n'
            '  "unsat_certificate": <unsat_certificate_for_unsat_unit> if sat is false, else null\n'
            "}\n\n"
            + unit_witness_header
            + "\n".join(unit_lines)
            + "\n\nExpected unsat_certificate schema per unit:\n"
            + "\n".join(unit_unsat_lines)
            + f"\n\nProblem:\n{item.prose}"
        )

    edge_labels = _macro_dag_edge_labels(item.spec)
    edge_lines = [f"- {label}: <numeric bridge value>" for label in edge_labels]
    instr = _json_instruction_line(
        '"sat", "unit_witnesses", "unsat_unit", "unsat_certificate", '
        '"bridge_values", and "unit_sat"',
        prompt_style,
    )
    return (
        "Solve the coupled multi-phase problem described below.\n"
        f"{instr}\n"
        "{\n"
        '  "sat": true or false,\n'
        '  "unit_witnesses": {"<unit_id>": <witness>, ...} '
        "(all units if sat is true; required upstream SAT units if sat is false, else null),\n"
        '  "unsat_unit": "<unit_id>" if sat is false, else null,\n'
        '  "unsat_certificate": <unsat_certificate_for_unsat_unit> if sat is false, else null,\n'
        '  "bridge_values": {"<from> -> <to>": <number>, ...},\n'
        '  "unit_sat": {"<unit_id>": true or false, ...}\n'
        "}\n\n"
        + unit_witness_header
        + "\n".join(unit_lines)
        + "\n\nExpected unsat_certificate schema per unit:\n"
        + "\n".join(unit_unsat_lines)
        + "\n\nExpected bridge_values keys:\n"
        + ("\n".join(edge_lines) if edge_lines else "- (none)")
        + f"\n\nProblem:\n{item.prose}"
    )


def build_receiver_prompt(
    item: EvalItem,
    *,
    diagnostic_trace: bool = False,
    require_unsat_cert: bool = False,
    prompt_style: str = "json_only",
    alcuin_deadlock_cert: bool = False,
) -> str:
    """Build a zero-hint receiver evaluation prompt requesting a formal SAT/witness JSON."""
    _validate_prompt_style(prompt_style)
    if item.kind == "single_theory":
        return _build_single_theory_prompt(
            item,
            require_unsat_cert=require_unsat_cert,
            prompt_style=prompt_style,
            alcuin_deadlock_cert=alcuin_deadlock_cert,
        )
    return _build_macro_dag_prompt(
        item,
        diagnostic_trace=diagnostic_trace,
        require_unsat_cert=require_unsat_cert,
        prompt_style=prompt_style,
        alcuin_deadlock_cert=alcuin_deadlock_cert,
    )


_ORDER_ALIAS_THEORIES: frozenset[str] = frozenset(
    {
        "step_precedence",
        "critical_path_scheduling",
        "parallel_workflow_cover",
    }
)
_MODEL_ALIAS_THEORIES: frozenset[str] = frozenset(
    {
        "binary_clause_logic",
        "temporal_clause_logic",
    }
)


def _normalize_alias_key(
    witness: dict[Any, Any],
    *,
    receiver_key: str,
    internal_key: str,
) -> tuple[dict[Any, Any] | None, str | None]:
    has_receiver = receiver_key in witness
    has_internal = internal_key in witness
    if has_receiver and has_internal:
        return None, f"conflicting_key:{receiver_key}"
    if has_receiver:
        normalized = dict(witness)
        normalized[internal_key] = normalized.pop(receiver_key)
        return normalized, None
    return witness, None


def _normalize_witness(
    theory_name: str,
    witness: object,
) -> tuple[dict[Any, Any] | None, str | None]:
    if not isinstance(witness, dict):
        return None, "invalid_witness_type"
    if theory_name == "pair_exclusion":
        normalized: dict[int, Any] = {}
        for key, val in witness.items():
            if type(key) is int:
                normalized[key] = val
            elif isinstance(key, str) and key.isascii() and key.isdigit():
                normalized[int(key)] = val
            else:
                return None, "invalid_step_key"
        return normalized, None
    if theory_name in _ORDER_ALIAS_THEORIES:
        norm, err = _normalize_alias_key(
            witness, receiver_key="order", internal_key="Order"
        )
        if err is not None or norm is None:
            return None, err
        if theory_name == "step_precedence" and "Order" not in norm:
            return None, "missing_key:order"
        return norm, None
    if theory_name in _MODEL_ALIAS_THEORIES:
        return _normalize_alias_key(
            witness, receiver_key="model", internal_key="Model"
        )
    return witness, None


def _invert_name_map(name_map: dict[str, str]) -> dict[str, str]:
    inv = {v: k for k, v in name_map.items()}
    if len(inv) != len(name_map):
        raise ValueError("Theme name_map must be a 1-to-1 bijection")
    return inv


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
    if not isinstance(items, list):
        return None, "invalid_witness_list"
    out: list[str] = []
    for tok in items:
        mapped, err = _translate_token(tok, mapping, strict_keys=strict_keys)
        if err is not None or mapped is None:
            return None, err
        out.append(mapped)
    return out, None


def _translate_dict_keys(
    d: object,
    mapping: dict[str, str],
    *,
    strict_keys: bool,
) -> tuple[dict[str, Any] | None, str | None]:
    if not isinstance(d, dict):
        return None, "invalid_witness_dict"
    out: dict[str, Any] = {}
    for key, val in d.items():
        mapped, err = _translate_token(key, mapping, strict_keys=strict_keys)
        if err is not None or mapped is None:
            return None, err
        if mapped in out:
            return None, "duplicate_translated_entity"
        out[mapped] = val
    return out, None


def _translate_list_fields(
    witness: dict[Any, Any],
    keys: tuple[str, ...],
    mapping: dict[str, str],
    *,
    strict_keys: bool,
) -> tuple[dict[Any, Any] | None, str | None]:
    out = dict(witness)
    for key in keys:
        if key not in witness:
            continue
        if key == "critical_path" and witness[key] is None:
            continue
        translated, err = _translate_token_list(
            witness[key], mapping, strict_keys=strict_keys
        )
        if err is not None or translated is None:
            return None, err
        out[key] = translated
    return out, None


def _translate_parallel_witness(
    witness: dict[Any, Any],
    mapping: dict[str, str],
    *,
    strict_keys: bool,
) -> tuple[dict[Any, Any] | None, str | None]:
    out = dict(witness)
    if "chain_cover" in witness:
        chains = witness["chain_cover"]
        if not isinstance(chains, list):
            return None, "invalid_witness_list"
        translated_chains: list[list[str]] = []
        for chain in chains:
            mapped_chain, err = _translate_token_list(
                chain, mapping, strict_keys=strict_keys
            )
            if err is not None or mapped_chain is None:
                return None, err
            translated_chains.append(mapped_chain)
        out["chain_cover"] = translated_chains
    if "Order" in witness:
        mapped_order, err = _translate_token_list(
            witness["Order"], mapping, strict_keys=strict_keys
        )
        if err is not None or mapped_order is None:
            return None, err
        out["Order"] = mapped_order
    return out, None


def _translate_witness(
    theory_name: str,
    witness: dict[Any, Any],
    mapping: dict[str, str],
    *,
    strict_keys: bool,
) -> tuple[dict[Any, Any] | None, str | None]:
    """Translate witness entity identifiers using mapping without mutating the input."""
    if not mapping:
        return witness, None
    if theory_name == "pair_exclusion":
        out: dict[Any, Any] = {}
        for step, bank_map in witness.items():
            translated_bank, err = _translate_dict_keys(
                bank_map, mapping, strict_keys=strict_keys
            )
            if err is not None or translated_bank is None:
                return None, err
            out[step] = translated_bank
        return out, None
    if theory_name == "step_precedence":
        return _translate_list_fields(
            witness, ("Order",), mapping, strict_keys=strict_keys
        )
    if theory_name == "critical_path_scheduling":
        return _translate_list_fields(
            witness, ("Order", "critical_path"), mapping, strict_keys=strict_keys
        )
    if theory_name in ("bipartite_vertex_cover", "weighted_exclusion"):
        return _translate_list_fields(
            witness, ("cover",), mapping, strict_keys=strict_keys
        )
    if theory_name == "parallel_workflow_cover":
        return _translate_parallel_witness(witness, mapping, strict_keys=strict_keys)
    if theory_name in ("binary_clause_logic", "temporal_clause_logic"):
        out = dict(witness)
        if "Model" in witness:
            translated_model, err = _translate_dict_keys(
                witness["Model"], mapping, strict_keys=strict_keys
            )
            if err is not None or translated_model is None:
                return None, err
            out["Model"] = translated_model
        return out, None
    raise ValueError(f"Unsupported theory for witness translation: {theory_name!r}")


def _grade_unit_witness(
    theory_name: str,
    unit_spec: dict[str, Any],
    raw_witness: object,
    *,
    name_map: dict[str, str] | None = None,
) -> tuple[bool, str | None]:
    norm_witness, norm_err = _normalize_witness(theory_name, raw_witness)
    if norm_err is not None or norm_witness is None:
        return False, norm_err or "invalid_witness_type"
    if name_map:
        inv_map = _invert_name_map(name_map)
        translated, trans_err = _translate_witness(
            theory_name, norm_witness, inv_map, strict_keys=True
        )
        if trans_err is not None or translated is None:
            return False, trans_err or "invalid_themed_witness"
        norm_witness = translated
    theory = load_theory(theory_name)
    try:
        valid = theory.validate_witness(unit_spec, norm_witness)
    except (TypeError, KeyError, ValueError):
        return False, "witness_rejected"
    if not valid:
        return False, "witness_rejected"
    return True, None


def _grade_unit_unsat_cert(
    theory_name: str,
    unit_spec: dict[str, Any],
    raw_cert: object,
    *,
    name_map: dict[str, str] | None = None,
    alcuin_deadlock_cert: bool = False,
) -> tuple[bool, str | None, str]:
    """Validate, optionally de-theme, and verify an UNSAT certificate."""
    supported = supports_unsat_certificate(
        theory_name, unit_spec, alcuin_deadlock_cert=alcuin_deadlock_cert
    )
    if raw_cert is None:
        if not supported:
            return True, None, "out_of_scope"
        return False, "missing_unsat_certificate", "failed"
    if not isinstance(raw_cert, dict):
        return False, "invalid_unsat_certificate_type", "failed"
    cert = raw_cert
    if name_map:
        inv_map = _invert_name_map(name_map)
        translated, trans_err = translate_unsat_certificate(
            theory_name, cert, inv_map, strict_keys=True
        )
        if trans_err is not None or translated is None:
            return False, trans_err or "invalid_unsat_certificate_type", "failed"
        cert = translated
    ok, err = verify_unsat_certificate(
        theory_name,
        unit_spec,
        cert,
        alcuin_deadlock_cert=alcuin_deadlock_cert,
    )
    if not ok:
        return False, err or "unsat_cert_rejected", "failed"
    return True, None, "verified"


def _grade_single_theory_parsed(
    item: EvalItem,
    parsed: dict[str, Any],
    *,
    require_unsat_cert: bool = False,
    alcuin_deadlock_cert: bool = False,
) -> GradeResult:
    pred_sat = parsed.get("sat")
    if type(pred_sat) is not bool:
        return GradeResult(passed=False, reason="invalid_sat_flag", predicted_sat=None)
    if pred_sat != item.expected_sat:
        return GradeResult(passed=False, reason="sat_mismatch", predicted_sat=pred_sat)
    if not item.expected_sat:
        if parsed.get("witness") is not None:
            return GradeResult(
                passed=False,
                reason="unexpected_witness",
                predicted_sat=False,
                unsat_cert_status="failed" if require_unsat_cert else None,
            )
        if not require_unsat_cert:
            if parsed.get("unsat_certificate") is not None:
                return GradeResult(
                    passed=False,
                    reason="unexpected_unsat_certificate",
                    predicted_sat=False,
                )
            return GradeResult(passed=True, reason=None, predicted_sat=False)
        ok, err, status = _grade_unit_unsat_cert(
            item.theory,
            item.spec,
            parsed.get("unsat_certificate"),
            name_map=item.name_map,
            alcuin_deadlock_cert=alcuin_deadlock_cert,
        )
        return GradeResult(
            passed=ok,
            reason=err,
            predicted_sat=False,
            unsat_cert_status=status,
        )

    if parsed.get("unsat_certificate") is not None:
        return GradeResult(
            passed=False,
            reason="unexpected_unsat_certificate",
            predicted_sat=True,
        )
    ok, err = _grade_unit_witness(
        item.theory, item.spec, parsed.get("witness"), name_map=item.name_map
    )
    return GradeResult(passed=ok, reason=err, predicted_sat=True)


def grade_single_theory_response(
    item: EvalItem,
    raw_text: str,
    *,
    require_unsat_cert: bool = False,
    alcuin_deadlock_cert: bool = False,
) -> GradeResult:
    """Grade a single-theory receiver response using Core Suite validate_witness()."""
    try:
        parsed = _parse_json_object(raw_text)
    except ValueError:
        return GradeResult(passed=False, reason="parse_error", predicted_sat=None)
    return _grade_single_theory_parsed(
        item,
        parsed,
        require_unsat_cert=require_unsat_cert,
        alcuin_deadlock_cert=alcuin_deadlock_cert,
    )


def _expected_unit_sat_map(item: EvalItem) -> dict[str, bool]:
    unit_specs = item.spec["unit_specs"]
    return {
        uid: bool(_solve_theory(item.unit_theories[uid], unit_specs[uid]).sat)
        for uid in item.unit_order
    }


def _is_matching_number(reported: object, expected: int | float) -> bool:
    if isinstance(reported, bool) or not isinstance(reported, (int, float)):
        return False
    val = float(reported)
    if not math.isfinite(val):
        return False
    return math.isclose(val, float(expected), rel_tol=0.0, abs_tol=1e-9)


def _upstream_unit_ids(item: EvalItem) -> set[str]:
    upstream: set[str] = set()
    valid_units = set(item.unit_order)
    for edge in item.spec.get("edges", []):
        if isinstance(edge, dict) and isinstance(edge.get("from"), str):
            raw_from = edge["from"]
            uid = raw_from if raw_from in valid_units else raw_from.rsplit(".", 1)[0]
            if uid in valid_units:
                upstream.add(uid)
    return upstream


def _classify_trace_attribution(
    item: EvalItem,
    grade: GradeResult,
    reported_bridges: object,
    reported_unit_sat: object,
    bridge_matches: dict[str, bool],
    unit_sat_matches: dict[str, bool],
) -> str:
    if grade.passed:
        return "ok"
    if grade.reason in ("parse_error", "invalid_sat_flag"):
        return "format_error"
    if not isinstance(reported_bridges, dict) or not isinstance(
        reported_unit_sat, dict
    ):
        return "trace_incomplete"
    upstream_ids = _upstream_unit_ids(item)
    for uid in upstream_ids:
        if grade.unit_results.get(uid) is False or unit_sat_matches.get(uid) is False:
            return "phase_1_error"
    if any(not matched for matched in bridge_matches.values()):
        return "bridge_arithmetic_error"
    return "phase_2_error"


def _is_matching_bridge_value(
    reported: object, expected: int | float | list[str]
) -> bool:
    if isinstance(expected, list):
        return (
            isinstance(reported, list)
            and all(isinstance(x, str) for x in reported)
            and list(reported) == expected
        )
    return _is_matching_number(reported, expected)


def _analyze_diagnostic_trace(
    item: EvalItem,
    parsed: dict[str, Any] | None,
    grade: GradeResult,
) -> dict[str, Any]:
    from prose.macro_dag_render import resolve_macro_dag_bridge_values

    expected_bridges = resolve_macro_dag_bridge_values(item.spec)
    expected_unit_sat = _expected_unit_sat_map(item)
    reported_bridges = (
        parsed.get("bridge_values") if isinstance(parsed, dict) else None
    )
    reported_unit_sat = parsed.get("unit_sat") if isinstance(parsed, dict) else None

    bridge_matches = {
        key: (
            isinstance(reported_bridges, dict)
            and _is_matching_bridge_value(reported_bridges.get(key), expected_val)
        )
        for key, expected_val in expected_bridges.items()
    }
    unit_sat_matches = {
        uid: (
            isinstance(reported_unit_sat, dict)
            and type(reported_unit_sat.get(uid)) is bool
            and reported_unit_sat.get(uid) == expected_val
        )
        for uid, expected_val in expected_unit_sat.items()
    }
    all_bridges_correct = all(bridge_matches.values()) if bridge_matches else True
    attribution = _classify_trace_attribution(
        item, grade, reported_bridges, reported_unit_sat, bridge_matches, unit_sat_matches
    )
    return {
        "expected_bridge_values": expected_bridges,
        "reported_bridge_values": (
            reported_bridges if isinstance(reported_bridges, dict) else None
        ),
        "bridge_matches": bridge_matches,
        "all_bridges_correct": all_bridges_correct,
        "expected_unit_sat": expected_unit_sat,
        "reported_unit_sat": (
            reported_unit_sat if isinstance(reported_unit_sat, dict) else None
        ),
        "unit_sat_matches": unit_sat_matches,
        "attribution": attribution,
    }


def _grade_macro_dag_unsat_upstream(
    item: EvalItem,
    parsed: dict[str, Any],
    expected_unsat_uid: str,
    unit_results: dict[str, bool],
    cert_status: str,
) -> GradeResult:
    required_upstream = required_upstream_sat_units(
        item.spec, expected_unsat_uid, item.unit_order
    )
    raw_unit_witnesses = parsed.get("unit_witnesses")
    if required_upstream and not isinstance(raw_unit_witnesses, dict):
        for uid in required_upstream:
            unit_results[uid] = False
        return GradeResult(
            passed=False,
            reason="missing_upstream_unit_witnesses",
            predicted_sat=False,
            unit_results=unit_results,
            unsat_cert_status="failed",
        )
    if raw_unit_witnesses is not None and not isinstance(raw_unit_witnesses, dict):
        return GradeResult(
            passed=False,
            reason="invalid_unit_witnesses_type",
            predicted_sat=False,
            unit_results=unit_results,
            unsat_cert_status="failed",
        )

    witness_map: dict[str, Any] = (
        raw_unit_witnesses if isinstance(raw_unit_witnesses, dict) else {}
    )
    unit_specs = item.spec["unit_specs"]
    for uid in required_upstream:
        ok, err = _grade_unit_witness(
            item.unit_theories[uid],
            unit_specs[uid],
            witness_map.get(uid),
            name_map=item.unit_name_maps.get(uid),
        )
        unit_results[uid] = ok
        if not ok:
            return GradeResult(
                passed=False,
                reason=f"upstream_unit_failed:{uid}:{err}",
                predicted_sat=False,
                unit_results=unit_results,
                unsat_cert_status="failed",
            )

    if isinstance(raw_unit_witnesses, dict):
        if raw_unit_witnesses.get(expected_unsat_uid) is not None:
            unit_results[expected_unsat_uid] = False
            return GradeResult(
                passed=False,
                reason=f"unexpected_unsat_unit_witness:{expected_unsat_uid}",
                predicted_sat=False,
                unit_results=unit_results,
                unsat_cert_status="failed",
            )
        required_set = set(required_upstream)
        for uid in item.unit_order:
            if uid == expected_unsat_uid or uid in required_set:
                continue
            extra_witness = raw_unit_witnesses.get(uid)
            if extra_witness is None:
                continue
            ok, err = _grade_unit_witness(
                item.unit_theories[uid],
                unit_specs[uid],
                extra_witness,
                name_map=item.unit_name_maps.get(uid),
            )
            unit_results[uid] = ok
            if not ok:
                return GradeResult(
                    passed=False,
                    reason=f"upstream_unit_failed:{uid}:{err}",
                    predicted_sat=False,
                    unit_results=unit_results,
                    unsat_cert_status="failed",
                )

    for uid in item.unit_order:
        unit_results.setdefault(uid, True)
    return GradeResult(
        passed=True,
        reason=None,
        predicted_sat=False,
        unit_results=unit_results,
        unsat_cert_status=cert_status,
    )


def _grade_macro_dag_unsat(
    item: EvalItem,
    parsed: dict[str, Any],
    *,
    alcuin_deadlock_cert: bool = False,
) -> GradeResult:
    expected_unit_sat = _expected_unit_sat_map(item)
    unsat_units = [u for u in item.unit_order if not expected_unit_sat[u]]
    if len(unsat_units) != 1:
        return GradeResult(
            passed=False,
            reason="macro_dag_non_isolated_unsat_core",
            predicted_sat=False,
            unsat_cert_status="failed",
        )
    expected_unsat_uid = unsat_units[0]
    reported_unsat_uid = parsed.get("unsat_unit")
    if not isinstance(reported_unsat_uid, str) or not reported_unsat_uid:
        return GradeResult(
            passed=False,
            reason="missing_unsat_unit",
            predicted_sat=False,
            unsat_cert_status="failed",
        )
    if reported_unsat_uid != expected_unsat_uid:
        return GradeResult(
            passed=False,
            reason="wrong_unsat_unit",
            predicted_sat=False,
            unsat_cert_status="failed",
        )

    unit_results: dict[str, bool] = {}
    cert_ok, cert_err, cert_status = _grade_unit_unsat_cert(
        item.unit_theories[expected_unsat_uid],
        item.spec["unit_specs"][expected_unsat_uid],
        parsed.get("unsat_certificate"),
        name_map=item.unit_name_maps.get(expected_unsat_uid),
        alcuin_deadlock_cert=alcuin_deadlock_cert,
    )
    unit_results[expected_unsat_uid] = cert_ok
    if not cert_ok:
        return GradeResult(
            passed=False,
            reason=f"unit_unsat_cert_failed:{expected_unsat_uid}:{cert_err}",
            predicted_sat=False,
            unit_results=unit_results,
            unsat_cert_status="failed",
        )

    return _grade_macro_dag_unsat_upstream(
        item, parsed, expected_unsat_uid, unit_results, cert_status
    )


def _grade_macro_dag_sat_units(item: EvalItem, parsed: dict[str, Any]) -> GradeResult:
    if parsed.get("unsat_unit") is not None:
        return GradeResult(
            passed=False,
            reason="unexpected_unsat_unit",
            predicted_sat=True,
            unit_results={uid: False for uid in item.unit_order},
        )
    if parsed.get("unsat_certificate") is not None:
        return GradeResult(
            passed=False,
            reason="unexpected_unsat_certificate",
            predicted_sat=True,
            unit_results={uid: False for uid in item.unit_order},
        )
    unit_witnesses = parsed.get("unit_witnesses")
    if not isinstance(unit_witnesses, dict):
        return GradeResult(
            passed=False,
            reason="missing_unit_witnesses",
            predicted_sat=True,
            unit_results={uid: False for uid in item.unit_order},
        )

    unit_results: dict[str, bool] = {}
    first_error: str | None = None
    unit_specs = item.spec["unit_specs"]
    for uid in item.unit_order:
        ok, err = _grade_unit_witness(
            item.unit_theories[uid],
            unit_specs[uid],
            unit_witnesses.get(uid),
            name_map=item.unit_name_maps.get(uid),
        )
        unit_results[uid] = ok
        if not ok and first_error is None:
            first_error = f"unit_failed:{uid}:{err}"

    return GradeResult(
        passed=all(unit_results.values()),
        reason=first_error,
        predicted_sat=True,
        unit_results=unit_results,
    )


def _grade_macro_dag_parsed(
    item: EvalItem,
    parsed: dict[str, Any],
    *,
    diagnostic_trace: bool = False,
    require_unsat_cert: bool = False,
    alcuin_deadlock_cert: bool = False,
) -> GradeResult:
    pred_sat = parsed.get("sat")
    if type(pred_sat) is not bool:
        result = GradeResult(passed=False, reason="invalid_sat_flag", predicted_sat=None)
    elif pred_sat != item.expected_sat:
        result = GradeResult(passed=False, reason="sat_mismatch", predicted_sat=pred_sat)
    elif not item.expected_sat:
        if not require_unsat_cert:
            if parsed.get("unit_witnesses") is not None:
                result = GradeResult(
                    passed=False,
                    reason="unexpected_unit_witnesses",
                    predicted_sat=False,
                    unit_results={uid: False for uid in item.unit_order},
                )
            elif parsed.get("unsat_unit") is not None:
                result = GradeResult(
                    passed=False,
                    reason="unexpected_unsat_unit",
                    predicted_sat=False,
                    unit_results={uid: False for uid in item.unit_order},
                )
            elif parsed.get("unsat_certificate") is not None:
                result = GradeResult(
                    passed=False,
                    reason="unexpected_unsat_certificate",
                    predicted_sat=False,
                    unit_results={uid: False for uid in item.unit_order},
                )
            else:
                result = GradeResult(
                    passed=True,
                    reason=None,
                    predicted_sat=False,
                    unit_results={uid: True for uid in item.unit_order},
                )
        else:
            result = _grade_macro_dag_unsat(
                item, parsed, alcuin_deadlock_cert=alcuin_deadlock_cert
            )
    else:
        result = _grade_macro_dag_sat_units(item, parsed)

    if diagnostic_trace:
        result.diagnostic_trace = _analyze_diagnostic_trace(item, parsed, result)
    return result


def grade_macro_dag_response(
    item: EvalItem,
    raw_text: str,
    *,
    diagnostic_trace: bool = False,
    require_unsat_cert: bool = False,
    alcuin_deadlock_cert: bool = False,
) -> GradeResult:
    """Grade a MacroDAG receiver response across every unit using Core Suite replay validators."""
    try:
        parsed = _parse_json_object(raw_text)
    except ValueError:
        result = GradeResult(passed=False, reason="parse_error", predicted_sat=None)
        if diagnostic_trace:
            result.diagnostic_trace = _analyze_diagnostic_trace(item, None, result)
        return result
    return _grade_macro_dag_parsed(
        item,
        parsed,
        diagnostic_trace=diagnostic_trace,
        require_unsat_cert=require_unsat_cert,
        alcuin_deadlock_cert=alcuin_deadlock_cert,
    )


def grade_response(
    item: EvalItem,
    raw_text: str,
    *,
    diagnostic_trace: bool = False,
    require_unsat_cert: bool = False,
    alcuin_deadlock_cert: bool = False,
) -> GradeResult:
    """Dispatch deterministic grading for single-theory or MacroDAG receiver outputs."""
    if item.kind == "macro_dag":
        return grade_macro_dag_response(
            item,
            raw_text,
            diagnostic_trace=diagnostic_trace,
            require_unsat_cert=require_unsat_cert,
            alcuin_deadlock_cert=alcuin_deadlock_cert,
        )
    return grade_single_theory_response(
        item,
        raw_text,
        require_unsat_cert=require_unsat_cert,
        alcuin_deadlock_cert=alcuin_deadlock_cert,
    )


def _serialize_model_for_json(
    theory_name: str, model: dict[Any, Any]
) -> dict[str, Any]:
    rename_map: dict[str, str] = {}
    if theory_name in _ORDER_ALIAS_THEORIES:
        rename_map["Order"] = "order"
    elif theory_name in _MODEL_ALIAS_THEORIES:
        rename_map["Model"] = "model"
    return {rename_map.get(str(k), str(k)): v for k, v in model.items()}


def _solve_and_translate_unit_witness(item: EvalItem, uid: str) -> dict[str, Any]:
    theory_name = item.unit_theories[uid]
    unit_spec = item.spec["unit_specs"][uid]
    res = _solve_theory(theory_name, unit_spec)
    if not res.sat or res.model is None:
        raise ValueError(
            f"Oracle solve failed on MacroDAG unit {uid!r} in {item.item_id!r}"
        )
    model = res.model
    unit_map = item.unit_name_maps.get(uid, {})
    if unit_map:
        translated, err = _translate_witness(
            theory_name, model, unit_map, strict_keys=False
        )
        if err is not None or translated is None:
            raise ValueError(
                f"Oracle witness translation failed on unit {uid!r} in {item.item_id!r}: {err}"
            )
        model = translated
    return _serialize_model_for_json(theory_name, model)


def _build_single_theory_oracle(
    item: EvalItem,
    *,
    require_unsat_cert: bool,
    alcuin_deadlock_cert: bool = False,
) -> str:
    if not item.expected_sat:
        if not require_unsat_cert:
            return json.dumps({"sat": False, "witness": None}, ensure_ascii=True)
        with _SOLVE_LOCK:
            cert = extract_oracle_unsat_certificate(
                item.theory,
                item.spec,
                alcuin_deadlock_cert=alcuin_deadlock_cert,
            )
        if item.name_map and cert is not None:
            translated_cert, err = translate_unsat_certificate(
                item.theory, cert, item.name_map, strict_keys=False
            )
            if err is not None or translated_cert is None:
                raise ValueError(
                    f"Oracle UNSAT certificate translation failed on {item.item_id!r}: {err}"
                )
            cert = translated_cert
        return json.dumps(
            {"sat": False, "witness": None, "unsat_certificate": cert},
            ensure_ascii=True,
        )

    res = _solve_theory(item.theory, item.spec)
    if not res.sat or res.model is None:
        raise ValueError(f"Oracle solve failed on SAT item {item.item_id!r}")
    model = res.model
    if item.name_map:
        translated, err = _translate_witness(
            item.theory, model, item.name_map, strict_keys=False
        )
        if err is not None or translated is None:
            raise ValueError(
                f"Oracle witness translation failed on {item.item_id!r}: {err}"
            )
        model = translated
    payload: dict[str, Any] = {
        "sat": True,
        "witness": _serialize_model_for_json(item.theory, model),
    }
    if require_unsat_cert:
        payload["unsat_certificate"] = None
    return json.dumps(payload, ensure_ascii=True)


def _build_macro_dag_oracle(
    item: EvalItem,
    *,
    diagnostic_trace: bool,
    require_unsat_cert: bool,
    alcuin_deadlock_cert: bool = False,
) -> str:
    if diagnostic_trace:
        from prose.macro_dag_render import resolve_macro_dag_bridge_values

    if not item.expected_sat:
        if not require_unsat_cert:
            payload: dict[str, Any] = {"sat": False, "unit_witnesses": None}
            if diagnostic_trace:
                payload["bridge_values"] = resolve_macro_dag_bridge_values(item.spec)
                payload["unit_sat"] = _expected_unit_sat_map(item)
            return json.dumps(payload, ensure_ascii=True)

        expected_unit_sat = _expected_unit_sat_map(item)
        unsat_units = [u for u in item.unit_order if not expected_unit_sat[u]]
        if len(unsat_units) != 1:
            raise ValueError(
                f"Oracle UNSAT MacroDAG {item.item_id!r} lacks an isolated UNSAT unit: {unsat_units}"
            )
        unsat_uid = unsat_units[0]
        raw_formal_records = item.spec.get("formal_records")
        formal_record = (
            raw_formal_records.get(unsat_uid)
            if isinstance(raw_formal_records, dict)
            else None
        )
        with _SOLVE_LOCK:
            cert = extract_oracle_unsat_certificate(
                item.unit_theories[unsat_uid],
                item.spec["unit_specs"][unsat_uid],
                formal_record=formal_record,
                alcuin_deadlock_cert=alcuin_deadlock_cert,
            )
        unit_map = item.unit_name_maps.get(unsat_uid, {})
        if unit_map and cert is not None:
            translated_cert, err = translate_unsat_certificate(
                item.unit_theories[unsat_uid], cert, unit_map, strict_keys=False
            )
            if err is not None or translated_cert is None:
                raise ValueError(
                    f"Oracle UNSAT certificate translation failed on unit {unsat_uid!r} in {item.item_id!r}: {err}"
                )
            cert = translated_cert
        upstream_witnesses: dict[str, Any] = {
            uid: _solve_and_translate_unit_witness(item, uid)
            for uid in required_upstream_sat_units(item.spec, unsat_uid, item.unit_order)
        }
        payload = {
            "sat": False,
            "unit_witnesses": upstream_witnesses,
            "unsat_unit": unsat_uid,
            "unsat_certificate": cert,
        }
        if diagnostic_trace:
            payload["bridge_values"] = resolve_macro_dag_bridge_values(item.spec)
            payload["unit_sat"] = expected_unit_sat
        return json.dumps(payload, ensure_ascii=True)

    unit_witnesses: dict[str, Any] = {
        uid: _solve_and_translate_unit_witness(item, uid) for uid in item.unit_order
    }
    payload = {"sat": True, "unit_witnesses": unit_witnesses}
    if require_unsat_cert:
        payload["unsat_unit"] = None
        payload["unsat_certificate"] = None
    if diagnostic_trace:
        payload["bridge_values"] = resolve_macro_dag_bridge_values(item.spec)
        payload["unit_sat"] = _expected_unit_sat_map(item)
    return json.dumps(payload, ensure_ascii=True)


def build_oracle_response(
    item: EvalItem,
    *,
    diagnostic_trace: bool = False,
    require_unsat_cert: bool = False,
    alcuin_deadlock_cert: bool = False,
) -> str:
    """Produce a ground-truth receiver JSON response using Core Suite solvers."""
    if item.kind == "single_theory":
        return _build_single_theory_oracle(
            item,
            require_unsat_cert=require_unsat_cert,
            alcuin_deadlock_cert=alcuin_deadlock_cert,
        )
    return _build_macro_dag_oracle(
        item,
        diagnostic_trace=diagnostic_trace,
        require_unsat_cert=require_unsat_cert,
        alcuin_deadlock_cert=alcuin_deadlock_cert,
    )


def _resolve_render_preset(level: int, theme: str | None) -> Any:
    """Lazy-resolve canonical ProseParameters preset for L0-L2 rendering."""
    from prose.prose_params import (
        L0_PRESET,
        L0_THEMED_PRESET,
        L1_PRESET,
        L2_PRESET,
    )

    level_to_preset = {0: L0_PRESET, 1: L1_PRESET, 2: L2_PRESET}
    if level not in level_to_preset:
        raise ValueError(
            f"Raw spec cannot render level={level}; supply pre-rendered prose or level 0..2."
        )
    if level == 0 and theme:
        return L0_THEMED_PRESET
    return level_to_preset[level]


def _coerce_single_theory_eval_item(
    record: dict[str, Any],
    *,
    item_id: str,
    level: int,
    theme: str | None,
    prose: str,
    spec: dict[str, Any],
    need_prose: bool,
) -> EvalItem:
    raw_theory = record.get("theory") or spec.get("theory")
    if not isinstance(raw_theory, str) or not raw_theory:
        raise ValueError("Single-theory record must specify 'theory'")
    theory_name = raw_theory
    normalized_spec = spec if "theory" in spec else {**spec, "theory": theory_name}

    raw_sat = record.get("sat")
    if type(raw_sat) is not bool:
        raw_sat = record.get("expected_sat")
    if type(raw_sat) is not bool:
        raw_sat = spec.get("sat")
    expected_sat = (
        raw_sat
        if type(raw_sat) is bool
        else bool(_solve_theory(theory_name, normalized_spec).sat)
    )

    raw_name_map = record.get("name_map")
    name_map: dict[str, str] = {}
    theme_data: dict[str, Any] | None = None
    if isinstance(raw_name_map, dict) and (raw_name_map or not theme):
        name_map = {str(k): str(v) for k, v in raw_name_map.items()}
    elif theme:
        from prose.certify_prose import load_theme_data

        theme_data = load_theme_data(
            theory_name, theme, normalized_spec, strict=True
        )
        name_map = dict(theme_data.get("name_map", {}))

    if need_prose and not prose:
        from prose.template_render import render_deterministic

        preset = _resolve_render_preset(level, theme)
        if theme and theme_data is None:
            from prose.certify_prose import load_theme_data

            theme_data = load_theme_data(
                theory_name, theme, normalized_spec, strict=True
            )
        prose = render_deterministic(
            normalized_spec, preset, theory_name, theme_data=theme_data
        )

    return EvalItem(
        item_id=item_id,
        kind="single_theory",
        theory=theory_name,
        level=level,
        prose=prose,
        spec=spec,
        expected_sat=expected_sat,
        theme=theme,
        name_map=name_map,
    )


def _coerce_macro_dag_eval_item(
    record: dict[str, Any],
    *,
    item_id: str,
    level: int,
    theme: str | None,
    bridge_mode: str,
    prose: str,
    spec: dict[str, Any],
    need_prose: bool,
) -> EvalItem:
    validated = _validate_macro_dag_spec_local(spec)
    raw_order = record.get("unit_order")
    expected_unit_ids = set(validated.unit_specs.keys())
    if isinstance(raw_order, list) and raw_order:
        order = [str(u) for u in raw_order]
        if len(order) != len(set(order)) or set(order) != expected_unit_ids:
            raise ValueError(
                "Record 'unit_order' must be a permutation of spec 'unit_specs' keys"
            )
    else:
        order = _topological_unit_order_local(validated)
    unit_theories = {
        uid: str(validated.unit_specs[uid]["theory"]) for uid in order
    }

    raw_sat = record.get("sat")
    if type(raw_sat) is not bool:
        raw_sat = record.get("expected_sat")
    if type(raw_sat) is not bool:
        raw_sat = spec.get("sat")
    expected_sat = raw_sat if type(raw_sat) is bool else validated.sat

    raw_unit_maps = record.get("unit_name_maps")
    unit_name_maps: dict[str, dict[str, str]] = {}
    unit_themes: dict[str, dict[str, Any]] | None = None
    if isinstance(raw_unit_maps, dict) and (raw_unit_maps or not theme):
        unit_name_maps = {
            str(uid): {str(k): str(v) for k, v in m.items()}
            for uid, m in raw_unit_maps.items()
            if isinstance(m, dict)
        }
    elif theme:
        from prose.macro_dag_render import build_macro_dag_unit_themes

        unit_themes = build_macro_dag_unit_themes(spec, theme, strict=True)
        unit_name_maps = {
            uid: dict(td.get("name_map", {})) for uid, td in unit_themes.items()
        }

    if need_prose and not prose:
        from prose.macro_dag_render import build_macro_dag_unit_themes, render_macro_dag

        preset = _resolve_render_preset(level, theme)
        if theme and unit_themes is None:
            unit_themes = build_macro_dag_unit_themes(spec, theme, strict=True)
        prose = render_macro_dag(
            spec,
            preset,
            unit_themes=unit_themes,
            hide_bridge_values=(bridge_mode == "latent"),
        )

    raw_motif = record.get("motif")
    motif = (
        raw_motif
        if isinstance(raw_motif, str) and raw_motif
        else classify_macro_dag_motif(spec)
    )

    return EvalItem(
        item_id=item_id,
        kind="macro_dag",
        theory="macro_dag",
        level=level,
        prose=prose,
        spec=spec,
        expected_sat=expected_sat,
        unit_theories=unit_theories,
        unit_order=order,
        theme=theme,
        unit_name_maps=unit_name_maps,
        motif=motif,
    )


def _record_to_eval_item(
    record: dict[str, Any] | EvalItem,
    *,
    need_prose: bool = False,
) -> EvalItem:
    """Coerce a training dataset record or ground-truth dict into an EvalItem without mutating it."""
    if isinstance(record, EvalItem):
        return record
    if not isinstance(record, dict):
        raise TypeError(f"Expected dict or EvalItem, got {type(record).__name__}")

    spec = record.get("spec")
    if not isinstance(spec, dict):
        raise ValueError("Record missing valid 'spec' dictionary")

    raw_id = record.get("item_id") or record.get("record_id") or "item"
    item_id = str(raw_id)

    raw_level = record.get("level", 0)
    if isinstance(raw_level, bool) or not isinstance(raw_level, int):
        raise ValueError(f"Record has invalid 'level': {raw_level!r}")
    level = raw_level

    raw_theme = record.get("theme")
    theme = raw_theme if isinstance(raw_theme, str) and raw_theme else None

    raw_bridge = record.get("bridge_mode")
    bridge_mode = (
        raw_bridge if isinstance(raw_bridge, str) and raw_bridge else "explicit"
    )
    if bridge_mode not in ("explicit", "latent"):
        raise ValueError(
            f"bridge_mode must be 'explicit' or 'latent', got {bridge_mode!r}"
        )

    raw_prose = record.get("prose")
    prose = raw_prose if isinstance(raw_prose, str) and raw_prose.strip() else ""

    is_macro_dag = (
        record.get("kind") == "macro_dag"
        or spec.get("format") in ("macro_dag", "macro_dag_v1")
        or record.get("theory") == "macro_dag"
    )
    if is_macro_dag:
        return _coerce_macro_dag_eval_item(
            record,
            item_id=item_id,
            level=level,
            theme=theme,
            bridge_mode=bridge_mode,
            prose=prose,
            spec=spec,
            need_prose=need_prose,
        )
    return _coerce_single_theory_eval_item(
        record,
        item_id=item_id,
        level=level,
        theme=theme,
        prose=prose,
        spec=spec,
        need_prose=need_prose,
    )


def _record_involves_pair_exclusion(record: dict[str, Any]) -> bool:
    if record.get("theory") == "pair_exclusion":
        return True
    unit_theories = record.get("unit_theories")
    if isinstance(unit_theories, dict) and "pair_exclusion" in unit_theories.values():
        return True
    spec = record.get("spec")
    if isinstance(spec, dict):
        unit_specs = spec.get("unit_specs")
        if isinstance(unit_specs, dict) and any(
            isinstance(u, dict) and u.get("theory") == "pair_exclusion"
            for u in unit_specs.values()
        ):
            return True
    return False


def _is_cached_prompt_compatible(
    record: dict[str, Any],
    cached_prompt: str,
    *,
    require_unsat_cert: bool,
    diagnostic_trace: bool,
    prompt_style: str = "json_only",
    alcuin_deadlock_cert: bool = False,
) -> bool:
    _validate_prompt_style(prompt_style)
    rec_style = record.get("prompt_style")
    if isinstance(rec_style, str) and rec_style != prompt_style:
        return False
    if prompt_style == "reasoning_json" and "Return ONLY a single JSON object" in cached_prompt:
        return False
    if prompt_style == "json_only" and "Reason step by step," in cached_prompt:
        return False

    rec_req = record.get("require_unsat_cert")
    if type(rec_req) is bool and rec_req != require_unsat_cert:
        return False
    rec_alcuin = record.get("alcuin_deadlock_cert")
    if type(rec_alcuin) is bool and rec_alcuin != alcuin_deadlock_cert:
        return False
    rec_diag = record.get("diagnostic_trace")
    if type(rec_diag) is bool and rec_diag != diagnostic_trace:
        return False

    has_unsat_marker = '"unsat_certificate"' in cached_prompt
    if has_unsat_marker != require_unsat_cert:
        return False
    if require_unsat_cert and _record_involves_pair_exclusion(record):
        if ("csorba_bipartite_mincut" in cached_prompt) != alcuin_deadlock_cert:
            return False

    spec = record.get("spec")
    is_macro_dag = (
        record.get("kind") == "macro_dag"
        or record.get("theory") == "macro_dag"
        or (
            isinstance(spec, dict)
            and spec.get("format") in ("macro_dag", "macro_dag_v1")
        )
        or '"unit_witnesses"' in cached_prompt
    )
    if is_macro_dag:
        has_bridge = '"bridge_values"' in cached_prompt
        has_unit_sat = '"unit_sat"' in cached_prompt
        if diagnostic_trace and not (has_bridge and has_unit_sat):
            return False
        if not diagnostic_trace and (has_bridge or has_unit_sat):
            return False
    return True


def format_training_prompt(
    record: dict[str, Any] | EvalItem,
    *,
    require_unsat_cert: bool = True,
    diagnostic_trace: bool = False,
    prompt_style: str = "json_only",
    alcuin_deadlock_cert: bool = False,
) -> str:
    """Format a receiver training prompt from a record or EvalItem."""
    _validate_prompt_style(prompt_style)
    if isinstance(record, dict):
        cached_prompt = record.get("prompt")
        if (
            isinstance(cached_prompt, str)
            and cached_prompt.strip()
            and _is_cached_prompt_compatible(
                record,
                cached_prompt,
                require_unsat_cert=require_unsat_cert,
                diagnostic_trace=diagnostic_trace,
                prompt_style=prompt_style,
                alcuin_deadlock_cert=alcuin_deadlock_cert,
            )
        ):
            return cached_prompt

    item = _record_to_eval_item(record, need_prose=True)
    return build_receiver_prompt(
        item,
        diagnostic_trace=diagnostic_trace,
        require_unsat_cert=require_unsat_cert,
        prompt_style=prompt_style,
        alcuin_deadlock_cert=alcuin_deadlock_cert,
    )


def _check_format_ok(
    item: EvalItem,
    parsed: dict[str, Any] | None,
    *,
    require_unsat_cert: bool,
) -> bool:
    if parsed is None or type(parsed.get("sat")) is not bool:
        return False
    if item.kind == "single_theory":
        if "witness" not in parsed:
            return False
        if require_unsat_cert and parsed["sat"] is False:
            return "unsat_certificate" in parsed
        return True
    if "unit_witnesses" not in parsed:
        return False
    if require_unsat_cert and parsed["sat"] is False:
        return "unsat_unit" in parsed and "unsat_certificate" in parsed
    return True


_ANTI_GAMING_REASONS: frozenset[str] = frozenset(
    {
        "macro_dag_non_isolated_unsat_core",
        "missing_unsat_unit",
        "wrong_unsat_unit",
    }
)


def _compute_macro_dag_unsat_fraction(
    item: EvalItem,
    parsed: dict[str, Any] | None,
    grade: GradeResult,
    *,
    alcuin_deadlock_cert: bool = False,
) -> float:
    reason = grade.reason or ""
    if reason in _ANTI_GAMING_REASONS or reason.startswith("unit_unsat_cert_failed:"):
        return 0.0
    if parsed is None:
        return 0.0

    expected_unsat_uid = str(parsed.get("unsat_unit", ""))
    if not expected_unsat_uid or expected_unsat_uid not in item.unit_theories:
        return 0.0

    required_upstream = required_upstream_sat_units(
        item.spec, expected_unsat_uid, item.unit_order
    )
    raw_unit_witnesses = parsed.get("unit_witnesses")
    witness_map: dict[str, Any] = (
        raw_unit_witnesses if isinstance(raw_unit_witnesses, dict) else {}
    )
    unit_specs = item.spec["unit_specs"]

    passed_upstream = 0
    if isinstance(raw_unit_witnesses, dict):
        for uid in required_upstream:
            ok, _ = _grade_unit_witness(
                item.unit_theories[uid],
                unit_specs[uid],
                witness_map.get(uid),
                name_map=item.unit_name_maps.get(uid),
            )
            if ok:
                passed_upstream += 1

    cert_verified = supports_unsat_certificate(
        item.unit_theories[expected_unsat_uid],
        unit_specs[expected_unsat_uid],
        alcuin_deadlock_cert=alcuin_deadlock_cert,
    )
    n_req = len(required_upstream)
    if cert_verified:
        raw_frac = (1 + passed_upstream) / (1 + n_req)
        return min(raw_frac, n_req / (1 + n_req))

    if n_req == 0:
        return 0.0
    raw_frac = passed_upstream / n_req
    return min(raw_frac, (n_req - 1) / n_req)


def _compute_proof_credit(
    item: EvalItem,
    parsed: dict[str, Any] | None,
    grade: GradeResult,
    *,
    passed: bool,
    sat_ok: bool,
    require_unsat_cert: bool,
    alcuin_deadlock_cert: bool = False,
) -> tuple[float, float | None]:
    is_macro = item.kind == "macro_dag"
    if passed:
        return 1.0, (1.0 if is_macro else None)
    if not sat_ok:
        return 0.0, (0.0 if is_macro else None)
    if not is_macro:
        return 0.0, None
    if item.expected_sat:
        n_units = len(item.unit_order)
        if n_units == 0:
            return 0.0, 0.0
        passed_units = sum(
            1 for uid in item.unit_order if grade.unit_results.get(uid) is True
        )
        frac = passed_units / n_units
        return frac, frac
    if not require_unsat_cert:
        return 0.0, 0.0
    frac = _compute_macro_dag_unsat_fraction(
        item, parsed, grade, alcuin_deadlock_cert=alcuin_deadlock_cert
    )
    return frac, frac


def score_completion(
    record: dict[str, Any] | EvalItem,
    completion_text: str,
    *,
    require_unsat_cert: bool = True,
    shaped: bool = False,
    alcuin_deadlock_cert: bool = False,
) -> RewardResult:
    """Grade a receiver completion and return deterministic binary or shaped RLVR reward."""
    item = _record_to_eval_item(record, need_prose=False)
    parsed: dict[str, Any] | None
    try:
        parsed = _parse_json_object(completion_text)
    except ValueError:
        parsed = None
        grade = GradeResult(passed=False, reason="parse_error", predicted_sat=None)
    else:
        if item.kind == "macro_dag":
            grade = _grade_macro_dag_parsed(
                item,
                parsed,
                require_unsat_cert=require_unsat_cert,
                alcuin_deadlock_cert=alcuin_deadlock_cert,
            )
        else:
            grade = _grade_single_theory_parsed(
                item,
                parsed,
                require_unsat_cert=require_unsat_cert,
                alcuin_deadlock_cert=alcuin_deadlock_cert,
            )

    format_ok = _check_format_ok(
        item, parsed, require_unsat_cert=require_unsat_cert
    )
    sat_ok = bool(format_ok and grade.predicted_sat == item.expected_sat)
    passed = bool(grade.passed and format_ok)
    witness_ok = passed
    reason = (
        grade.reason
        if grade.reason is not None
        else (None if format_ok else "missing_schema_keys")
    )

    proof_credit, unit_pass_fraction = _compute_proof_credit(
        item,
        parsed,
        grade,
        passed=passed,
        sat_ok=sat_ok,
        require_unsat_cert=require_unsat_cert,
        alcuin_deadlock_cert=alcuin_deadlock_cert,
    )

    components: dict[str, float] = {
        "format": 0.10 if format_ok else 0.0,
        "sat": 0.20 if sat_ok else 0.0,
        "proof": round(0.70 * proof_credit, 6),
    }

    if shaped:
        if passed:
            reward = 1.0
        else:
            reward = min(
                0.999999,
                round(components["format"] + components["sat"] + components["proof"], 6),
            )
    else:
        reward = 1.0 if passed else 0.0

    return RewardResult(
        reward=reward,
        passed=passed,
        format_ok=format_ok,
        sat_ok=sat_ok,
        witness_ok=witness_ok,
        unsat_cert_status=grade.unsat_cert_status,
        reason=reason,
        unit_pass_fraction=unit_pass_fraction,
        components=components,
    )


def _build_ground_truth_payload(item: EvalItem) -> dict[str, Any]:
    ground_truth: dict[str, Any] = {
        "item_id": item.item_id,
        "kind": item.kind,
        "theory": item.theory,
        "level": item.level,
        "expected_sat": item.expected_sat,
        "spec": item.spec,
        "theme": item.theme,
    }
    if item.kind == "macro_dag":
        ground_truth["unit_theories"] = dict(item.unit_theories)
        ground_truth["unit_order"] = list(item.unit_order)
        ground_truth["unit_name_maps"] = {
            uid: dict(mapping) for uid, mapping in item.unit_name_maps.items()
        }
        if item.motif is not None:
            ground_truth["motif"] = item.motif
    else:
        ground_truth["name_map"] = dict(item.name_map)
    return ground_truth


def to_rlvr_example(
    record: dict[str, Any] | EvalItem,
    *,
    require_unsat_cert: bool = True,
    system_prompt: str | None = None,
    prompt_style: str = "json_only",
    alcuin_deadlock_cert: bool = False,
) -> dict[str, Any]:
    """Convert a record or EvalItem into a JSON-serializable RLVR trainer example."""
    _validate_prompt_style(prompt_style)
    resolved_system_prompt = (
        PROMPT_STYLE_SYSTEM_PROMPTS[prompt_style]
        if system_prompt is None
        else system_prompt
    )
    item = _record_to_eval_item(record, need_prose=True)
    prompt_text = build_receiver_prompt(
        item,
        diagnostic_trace=False,
        require_unsat_cert=require_unsat_cert,
        prompt_style=prompt_style,
        alcuin_deadlock_cert=alcuin_deadlock_cert,
    )
    oracle_response = build_oracle_response(
        item,
        diagnostic_trace=False,
        require_unsat_cert=require_unsat_cert,
        alcuin_deadlock_cert=alcuin_deadlock_cert,
    )
    return {
        "item_id": item.item_id,
        "prompt": [
            {"role": "system", "content": resolved_system_prompt},
            {"role": "user", "content": prompt_text},
        ],
        "ground_truth": _build_ground_truth_payload(item),
        "oracle_response": oracle_response,
        "metadata": {
            "kind": item.kind,
            "theory": item.theory,
            "level": item.level,
            "expected_sat": item.expected_sat,
            "theme": item.theme,
            "motif": item.motif,
            "require_unsat_cert": require_unsat_cert,
            "alcuin_deadlock_cert": alcuin_deadlock_cert,
        },
    }


def to_sft_chat_example(
    record: dict[str, Any] | EvalItem,
    *,
    require_unsat_cert: bool = True,
    system_prompt: str | None = None,
    prompt_style: str = "json_only",
    alcuin_deadlock_cert: bool = False,
) -> dict[str, Any]:
    """Convert a record or EvalItem into a JSON-serializable SFT chat training example."""
    _validate_prompt_style(prompt_style)
    resolved_system_prompt = (
        PROMPT_STYLE_SYSTEM_PROMPTS[prompt_style]
        if system_prompt is None
        else system_prompt
    )
    item = _record_to_eval_item(record, need_prose=True)
    prompt_text = build_receiver_prompt(
        item,
        diagnostic_trace=False,
        require_unsat_cert=require_unsat_cert,
        prompt_style=prompt_style,
        alcuin_deadlock_cert=alcuin_deadlock_cert,
    )
    oracle_response = build_oracle_response(
        item,
        diagnostic_trace=False,
        require_unsat_cert=require_unsat_cert,
        alcuin_deadlock_cert=alcuin_deadlock_cert,
    )
    return {
        "item_id": item.item_id,
        "messages": [
            {"role": "system", "content": resolved_system_prompt},
            {"role": "user", "content": prompt_text},
            {"role": "assistant", "content": oracle_response},
        ],
        "metadata": {
            "kind": item.kind,
            "theory": item.theory,
            "level": item.level,
            "expected_sat": item.expected_sat,
            "theme": item.theme,
            "motif": item.motif,
            "require_unsat_cert": require_unsat_cert,
            "alcuin_deadlock_cert": alcuin_deadlock_cert,
        },
    }
