"""
MacroDAG synthesizer: reads a skeleton JSON, synthesizes a linked SAT+UNSAT twin
pair, writes both to generated/macro_dag/.

Usage:
    PYTHONPATH=. python3 scripts/macro_dag/synthesize_dag.py configs/macro_dag/linear_min_t12_t22a.json
    PYTHONPATH=. python3 scripts/macro_dag/synthesize_dag.py configs/macro_dag/linear_min_t12_t22a.json --name linear_min_t12_t22a
    PYTHONPATH=. python3 scripts/macro_dag/synthesize_dag.py configs/macro_dag/linear_min_t12_t22a.json --seed 42

Synthesis procedure (9 steps):
  1. Synthesise terminal sink units (out-degree=0) with synthesizer_params from skeleton,
     or use fixed_spec directly for fixed-spec sinks.
  2. Build a MacroDAG stub: sinks get certified specs, sources/intermediates get {} placeholders.
  3. Call dag.backward_targets() to compute required source output values.
  4. Synthesise source units (in-degree=0) with computed targets merged in.
     Fixed-spec sources use fixed_spec directly; backward calibration is skipped.
  4b. Synthesise intermediate units (in-degree > 0, out-degree > 0) via fixed_spec or backward-calibrated synthesis.
  5. Assemble full unit_specs from sinks, sources, and intermediates.
  6. Re-build MacroDAG with real unit_specs; call dag.run() to certify.
  7. Materialize downstream unit_specs: inject runtime values, strip cert fields.
  8. Write SAT spec file to generated/macro_dag/{name}_sat.json.
  9. Generate UNSAT twin: fixed-spec sinks use fixed_spec_unsat; synthesized sinks reused
     unchanged (TC4); re-synthesize sources at lower targets; re-run, write.

Supported theories in skeleton:
  T1.1  (bipartite_vertex_cover)     - source, intermediate, sink, or fixed unit
  T1.2  (pair_exclusion)             - source, synthesized sink, fixed intermediate (fixed_spec only under slack=0), or fixed sink
  T1.2b (weighted_exclusion)         - sink unit, source unit, or fixed source/sink unit
  T2.1  (step_precedence)            - source unit (linear chain, N_ord=1)
  T2.2a (critical_path_scheduling)   - sink unit or source unit
  T2.2b (parallel_workflow_cover)    - sink unit, source unit, or fixed source unit
  T3.1  (binary_clause_logic)        - source unit (backward-calibrated True_count), standalone sink, or fixed unit (fixed_spec/fixed_spec_unsat)
  T3.2  (temporal_clause_logic)      - source unit (backward-calibrated True_count), standalone sink, or fixed unit (fixed_spec/fixed_spec_unsat)

Fixed-spec units (any topology: source, intermediate, or sink):
  Instead of synthesizer_params, provide fixed_spec + fixed_spec_unsat in the skeleton.
  The spec is used directly without synthesis; backward calibration is skipped for sources.
  Intermediate nodes support both fixed_spec and backward-calibrated synthesizer_params.
  For fixed-spec sinks, fixed_spec_unsat is used for the UNSAT twin.
"""

import argparse
import copy
import itertools
import json
import math
import random
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import networkx as nx

from cspgen._cli_envelope import emit_json, emit_synthesis_error, parse_args_json_aware
from cspgen._paths import output_root, resolve_data_file
from generators.binary_clause_logic.backward_synthesizer import (
    _make_balanced_twin as _make_binary_clause_logic_balanced_twin,
)
from generators.binary_clause_logic.backward_synthesizer import (
    synthesize as synthesize_binary_clause_logic,
)
from generators.binary_clause_logic.backward_synthesizer import (
    synthesize_pair as synthesize_binary_clause_logic_pair,
)
from generators.bipartite_vertex_cover.backward_synthesizer import (
    synthesize as synthesize_bipartite_vertex_cover,
)
from generators.critical_path_scheduling.backward_synthesizer import (
    synthesize as synthesize_critical_path_scheduling,
)
from generators.pair_exclusion.backward_synthesizer import (
    synthesize as synthesize_pair_exclusion,
)
from generators.parallel_workflow_cover.backward_synthesizer import (
    synthesize as synthesize_parallel_workflow_cover,
)
from generators.step_precedence.backward_synthesizer import (
    synthesize as synthesize_step_precedence,
)
from generators.temporal_clause_logic.backward_synthesizer import (
    _MAX_EFF_CLAUSES as _TEMPORAL_CLAUSE_LOGIC_MAX_EFF_CLAUSES,
)
from generators.temporal_clause_logic.backward_synthesizer import (
    _MAX_HORIZON as _TEMPORAL_CLAUSE_LOGIC_MAX_HORIZON,
)
from generators.temporal_clause_logic.backward_synthesizer import (
    _MIN_N as _TEMPORAL_CLAUSE_LOGIC_MIN_N,
)
from generators.temporal_clause_logic.backward_synthesizer import (
    _has_cross_step_scc as _temporal_clause_logic_has_cross_step_scc,
)
from generators.temporal_clause_logic.backward_synthesizer import (
    _make_balanced_twin as _make_temporal_clause_logic_balanced_twin,
)
from generators.temporal_clause_logic.backward_synthesizer import (
    _max_feasible_slots as _temporal_clause_logic_max_slots,
)
from generators.temporal_clause_logic.backward_synthesizer import (
    synthesize as synthesize_temporal_clause_logic,
)
from generators.temporal_clause_logic.backward_synthesizer import (
    synthesize_pair as synthesize_temporal_clause_logic_pair,
)
from generators.weighted_exclusion.backward_synthesizer import (
    synthesize as synthesize_weighted_exclusion,
)
from theories.base import load_theory
from theories.dimensions import Dimension
from theories.interlock import InjectContract, inject, validate_inline_edge_list
from theories.interlock_registry import INTERLOCK_REGISTRY
from theories.macro_dag import (
    MacroDAG,
    _bare_type_from_unit_id,
    _edge_to_dim,
    _port_from_slug,
    _solve_for_x,
    _unit_id_from_slug,
)
from theories.macro_dag_witness import assert_unique_entity_set_witnesses
from verifiers.gates import run_gates

# ---------------------------------------------------------------------------
# Theory mappings
# ---------------------------------------------------------------------------

_BARE_TYPE_TO_THEORY: dict[str, str] = {
    "T1.1": "bipartite_vertex_cover",
    "T1.2": "pair_exclusion",
    "T1.2b": "weighted_exclusion",
    "T2.1": "step_precedence",
    "T2.2a": "critical_path_scheduling",
    "T2.2b": "parallel_workflow_cover",
    "T3.1": "binary_clause_logic",
    "T3.2": "temporal_clause_logic",
}

# Fields embedded in a certified spec by backward_synthesizer._certify() that
# belong in formal_records, not in the stored unit_spec.
_CERTIFIED_FIELDS_BY_THEORY: dict[str, set[str]] = {
    "bipartite_vertex_cover": {
        "tau",
        "Vertex_cover",
        "Max_matching",
        "sat_certificate",
        "unsat_certificate",
        "sat",
        "n",
        "solver_agreement",
    },
    "pair_exclusion": {
        "sat",
        "tau",
        "L_min",
        "N_paths",
        "sat_certificate",
        "unsat_certificate",
        "witness",
        "puzzle_grade",
        "n",
        "N",
        "regime",
        "alcuin",
        "solvable_at_tau",
        "solver_agreement",
        "optimality_certificate",
    },
    "critical_path_scheduling": {
        "sat",
        "critical_path_length",
        "critical_path",
        "Order",
        "sat_certificate",
        "unsat_certificate",
    },
    "step_precedence": {
        "sat",
        "longest_path_hops",
        "N_ord",
        "Order",
        "sat_certificate",
        "unsat_certificate",
    },
    "parallel_workflow_cover": {
        "sat",
        "Antichain_size",
        "Antichain_members",
        "Chain_cover",
        "Order",
        "sat_certificate",
        "unsat_certificate",
    },
    "binary_clause_logic": {
        "Model",
        "true_count",
        "uniqueness_by",
        "contradiction_var",
        "contradiction_scc",
        "unsat_reason",
        "sat_certificate",
        "unsat_certificate",
    },
    "weighted_exclusion": {
        "cut_weight",
        "Cut_weight",
        "cover",
        "bipartition",
        "cut_partition",
        "flow_dict",
        "sat_certificate",
        "unsat_certificate",
        "sat",
        "n",
        "solver_agreement",
    },
    "temporal_clause_logic": {
        "Model",
        "true_count",
        "uniqueness_by",
        "contradiction_var",
        "contradiction_step",
        "contradiction_scc",
        "unsat_reason",
        "sat_certificate",
        "unsat_certificate",
        "sat",
        "n",
        "solver_agreement",
        "twin_path",
        "name",
    },
}

# Required synthesizer_params keys per theory (sources may omit calibrated targets).
_REQUIRED_SYNTHESIZER_PARAMS: dict[str, set[str]] = {
    "binary_clause_logic": set(),
    "bipartite_vertex_cover": set(),
    "pair_exclusion": {"target_tau", "n_objects"},
    "critical_path_scheduling": {
        "target_n",
        "target_critical_path_min",
        "target_critical_path_max",
    },
    "step_precedence": set(),
    "parallel_workflow_cover": set(),
    "temporal_clause_logic": set(),
    "weighted_exclusion": set(),
}

# Clause-logic theories (T3.1/T3.2): no scalar/ENTITY_SET input ports; True_count output.
_CLAUSE_LOGIC_THEORIES: frozenset[str] = frozenset({
    "binary_clause_logic",
    "temporal_clause_logic",
})

# Theories with scalar bounds supporting slack, deficit, and Gate 4 cliffs.
_SCALAR_THEORIES: frozenset[str] = frozenset({
    "bipartite_vertex_cover",
    "critical_path_scheduling",
    "pair_exclusion",
    "parallel_workflow_cover",
    "weighted_exclusion",
})

# Theories that use fixed_spec/fixed_spec_unsat instead of synthesizer_params.
_FIXED_SPEC_THEORIES: frozenset[str] = frozenset({
    "binary_clause_logic",
    "bipartite_vertex_cover",
    "critical_path_scheduling",
    "pair_exclusion",
    "parallel_workflow_cover",
    "step_precedence",
    "temporal_clause_logic",
    "weighted_exclusion",
})


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def _determine_unit_topology(skeleton: dict) -> tuple[set, set]:
    """Return (sink_unit_ids, source_unit_ids) based on in/out degree.

    Sinks:   out-degree = 0 (no outgoing inject edges)
    Sources: in-degree  = 0 (no incoming inject edges)
    """
    units = set(skeleton["units"].keys())
    out_degree: dict[str, int] = {u: 0 for u in units}
    in_degree: dict[str, int] = {u: 0 for u in units}

    for edge in skeleton["edges"]:
        from_unit = _unit_id_from_slug(edge["from"])
        to_unit = _unit_id_from_slug(edge["to"])
        out_degree[from_unit] = out_degree.get(from_unit, 0) + 1
        in_degree[to_unit] = in_degree.get(to_unit, 0) + 1

    sinks = {u for u in units if out_degree[u] == 0}
    sources = {u for u in units if in_degree[u] == 0}
    return sinks, sources


def _build_adjacency(edges: list[dict]) -> dict[str, list[str]]:
    """Build forward unit-level adjacency list from skeleton edges."""
    adj: dict[str, list[str]] = {}
    for edge in edges:
        src = _unit_id_from_slug(edge["from"])
        dst = _unit_id_from_slug(edge["to"])
        adj.setdefault(src, []).append(dst)
    return adj


def _reachable_from(edges: list[dict], start_unit: str) -> set[str]:
    """Return all unit IDs reachable from start_unit (inclusive)."""
    adj = _build_adjacency(edges)
    visited = {start_unit}
    stack = [start_unit]
    while stack:
        cur = stack.pop()
        for nxt in adj.get(cur, []):
            if nxt not in visited:
                visited.add(nxt)
                stack.append(nxt)
    return visited


def _ancestors_of(edges: list[dict], target_unit: str) -> set[str]:
    """Return all unit IDs that can reach target_unit (inclusive)."""
    rev: dict[str, list[str]] = {}
    for edge in edges:
        src = _unit_id_from_slug(edge["from"])
        dst = _unit_id_from_slug(edge["to"])
        rev.setdefault(dst, []).append(src)
    visited = {target_unit}
    stack = [target_unit]
    while stack:
        cur = stack.pop()
        for prev in rev.get(cur, []):
            if prev not in visited:
                visited.add(prev)
                stack.append(prev)
    return visited


def _get_source_edge_scale(
    skeleton: dict,
    unit_id: str,
    *,
    target_unit: str | None = None,
) -> int:
    """Return the scale of outgoing edge(s) from a source unit.

    When target_unit is provided, inspects outgoing edges that can reach target_unit
    (falling back to all outgoing edges if none reach target_unit). Raises ValueError
    if relevant outgoing edges mix positive and negative scale signs.
    """
    edges = skeleton["edges"]
    outgoing = [e for e in edges if _unit_id_from_slug(e["from"]) == unit_id]
    if not outgoing:
        return 1

    relevant = outgoing
    if target_unit is not None:
        filtered = [
            e
            for e in outgoing
            if target_unit in _reachable_from(edges, _unit_id_from_slug(e["to"]))
        ]
        if filtered:
            relevant = filtered

    signs = {1 if e.get("scale", 1) > 0 else -1 for e in relevant}
    if len(signs) > 1:
        raise ValueError(
            f"contradictory source-level sign constraints on unit {unit_id!r}: "
            "outgoing edges mix positive and negative scales"
        )
    return relevant[0].get("scale", 1)


def _get_theory_from_unit_id(unit_id: str) -> str:
    """Map unit ID to theory name.

    Examples:
      "u1:T1.2"  -> "pair_exclusion"
      "u2:T2.2a" -> "critical_path_scheduling"
    """
    bare_type = _bare_type_from_unit_id(unit_id)
    theory = _BARE_TYPE_TO_THEORY.get(bare_type)
    if theory is None:
        raise ValueError(
            f"Unknown bare type {bare_type!r} in unit ID {unit_id!r}. "
            f"Supported types: {sorted(_BARE_TYPE_TO_THEORY)}"
        )
    return theory


def _validate_skeleton_edges(edges: list[dict], units: set[str]) -> None:
    """Validate skeleton edge endpoints against declared unit IDs."""
    for edge in edges:
        if "from" not in edge:
            raise ValueError(f"edge missing 'from': {edge!r}")
        if "to" not in edge:
            raise ValueError(f"edge missing 'to': {edge!r}")
        from_unit = _unit_id_from_slug(edge["from"])
        to_unit = _unit_id_from_slug(edge["to"])
        if from_unit not in units:
            raise ValueError(
                f"edge 'from' references unit {from_unit!r} not in skeleton['units']"
            )
        if to_unit not in units:
            raise ValueError(
                f"edge 'to' references unit {to_unit!r} not in skeleton['units']"
            )
    validate_inline_edge_list(edges)


def _validate_skeleton_units(
    units_map: dict[str, Any],
    sink_unit_ids: set[str] | None = None,
) -> None:
    """Validate each unit entry in skeleton['units']."""
    for unit_id, unit_info in units_map.items():
        if not isinstance(unit_info, dict):
            raise ValueError(
                f"unit {unit_id!r} config must be a dict, got {type(unit_info).__name__}"
            )
        theory = _get_theory_from_unit_id(unit_id)
        if "fixed_spec" in unit_info or "fixed_spec_unsat" in unit_info:
            if theory not in _FIXED_SPEC_THEORIES:
                raise ValueError(
                    f"unit {unit_id!r}: 'fixed_spec' is only supported for theories "
                    f"{sorted(_FIXED_SPEC_THEORIES)}, got theory {theory!r}"
                )
            if "fixed_spec" not in unit_info:
                raise ValueError(
                    f"unit {unit_id!r}: 'fixed_spec_unsat' requires a 'fixed_spec' key"
                )
            if not isinstance(unit_info["fixed_spec"], dict):
                raise ValueError(
                    f"unit {unit_id!r}: 'fixed_spec' must be a dict, got "
                    f"{type(unit_info['fixed_spec']).__name__}"
                )
            if "fixed_spec_unsat" not in unit_info:
                # Schema requires fixed_spec_unsat for all fixed_spec units for uniformity,
                # even though passive intermediate units are reused unchanged in Step 9
                # to preserve UNSAT isolation at terminal sinks (TC4).
                raise ValueError(
                    f"unit {unit_id!r}: 'fixed_spec' requires a 'fixed_spec_unsat' key "
                    "for UNSAT twin generation"
                )
            if not isinstance(unit_info["fixed_spec_unsat"], dict):
                raise ValueError(
                    f"unit {unit_id!r}: 'fixed_spec_unsat' must be a dict, got "
                    f"{type(unit_info['fixed_spec_unsat']).__name__}"
                )
            continue
        if "synthesizer_params" not in unit_info:
            raise ValueError(f"unit {unit_id!r} missing 'synthesizer_params'")
        if not isinstance(unit_info["synthesizer_params"], dict):
            raise ValueError(
                f"unit {unit_id!r}: 'synthesizer_params' must be a dict, got "
                f"{type(unit_info['synthesizer_params']).__name__}"
            )
        if (
            theory == "critical_path_scheduling"
            and sink_unit_ids is not None
            and unit_id not in sink_unit_ids
        ):
            required = {"target_n"}
        else:
            required = _REQUIRED_SYNTHESIZER_PARAMS.get(theory, set())
        present = set(unit_info["synthesizer_params"].keys())
        missing = required - present
        if missing:
            raise ValueError(
                f"unit {unit_id!r} (theory={theory!r}) missing required "
                f"synthesizer_params keys: {sorted(missing)}"
            )


def _validate_no_non_passive_intermediates(skeleton: dict) -> None:
    """Reject weighted_exclusion and non-fixed_spec pair_exclusion intermediates."""
    sink_unit_ids, source_unit_ids = _determine_unit_topology(skeleton)
    for unit_id, unit_cfg in skeleton["units"].items():
        if not isinstance(unit_cfg, dict):
            raise ValueError(
                f"unit {unit_id!r} config must be a dict, got {type(unit_cfg).__name__}"
            )
        if unit_id in sink_unit_ids or unit_id in source_unit_ids:
            continue
        theory = _get_theory_from_unit_id(unit_id)
        if theory == "weighted_exclusion":
            raise ValueError(
                f"unit {unit_id!r}: weighted_exclusion sets Cut_weight=None on UNSAT "
                "and cannot act as a passive intermediate unit in Step 9"
            )
        if theory == "pair_exclusion" and not isinstance(
            unit_cfg.get("fixed_spec"), dict
        ):
            raise ValueError(
                f"unit {unit_id!r}: non-passive T1.2 intermediate (pair_exclusion) "
                "cannot be synthesized for backward calibration because "
                "Min_solution_steps depends functionally on capacity and lacks a "
                "closed-form inverse; provide fixed_spec/fixed_spec_unsat or use a "
                "passive intermediate theory"
            )


def _validate_clause_logic_topology(
    skeleton: dict,
    sink_unit_ids: set[str],
    source_unit_ids: set[str],
) -> None:
    """Enforce that T3.1/T3.2 units never receive incoming edges or break TC4/link invariants."""
    for unit_id in sorted(skeleton["units"]):
        theory = _get_theory_from_unit_id(unit_id)
        if theory in _CLAUSE_LOGIC_THEORIES and unit_id not in source_unit_ids:
            raise ValueError(
                f"unit {unit_id!r} (theory={theory!r}) cannot receive incoming edges; "
                f"{theory} has no scalar or ENTITY_SET input ports and can only appear "
                "as a source or standalone sink unit"
            )
    unsat_target_unit = skeleton.get("unsat_target_unit")
    if isinstance(unsat_target_unit, str) and unsat_target_unit in skeleton["units"]:
        target_theory = _get_theory_from_unit_id(unsat_target_unit)
        if (
            target_theory in _CLAUSE_LOGIC_THEORIES
            and unsat_target_unit not in sink_unit_ids
        ):
            raise ValueError(
                f"unsat_target_unit {unsat_target_unit!r} (theory={target_theory!r}) "
                f"has outgoing edges; {target_theory} outputs None on UNSAT and cannot "
                "be unsat_target_unit when feeding downstream units"
            )
    standalone_clause_sinks = sorted(
        uid
        for uid in sink_unit_ids
        if _get_theory_from_unit_id(uid) in _CLAUSE_LOGIC_THEORIES
    )
    if (
        standalone_clause_sinks
        and len(sink_unit_ids) > 1
        and unsat_target_unit is None
    ):
        raise ValueError(
            "multi-sink skeleton containing standalone clause-logic sink(s) "
            f"{standalone_clause_sinks} requires explicit 'unsat_target_unit' "
            "for TC4 single-UNSAT-core isolation"
        )


def _validate_skeleton(skeleton: dict) -> None:
    """Validate required keys, topology metadata, and unit params of the skeleton dict."""
    if "edges" not in skeleton:
        raise ValueError("skeleton missing required key 'edges'")
    if "units" not in skeleton:
        raise ValueError("skeleton missing required key 'units'")

    units = set(skeleton["units"].keys())
    _validate_skeleton_edges(skeleton["edges"], units)
    sink_unit_ids, source_unit_ids = _determine_unit_topology(skeleton)
    _validate_no_non_passive_intermediates(skeleton)
    _validate_skeleton_units(skeleton["units"], sink_unit_ids=sink_unit_ids)

    unsat_target_unit = skeleton.get("unsat_target_unit")
    if unsat_target_unit is not None and (
        not isinstance(unsat_target_unit, str) or unsat_target_unit not in units
    ):
        raise ValueError(
            f"skeleton 'unsat_target_unit' {unsat_target_unit!r} must name a unit in skeleton['units']"
        )

    _validate_clause_logic_topology(skeleton, sink_unit_ids, source_unit_ids)

    unsat_pattern = skeleton.get("unsat_pattern")
    if unsat_pattern is not None and unsat_pattern not in {"sink_local", "upstream_induced"}:
        raise ValueError(
            f"skeleton 'unsat_pattern' must be 'sink_local' or 'upstream_induced', got {unsat_pattern!r}"
        )

    if unsat_pattern == "sink_local":
        if unsat_target_unit is None and len(sink_unit_ids) != 1:
            raise ValueError(
                "unsat_pattern='sink_local' requires 'unsat_target_unit' when there is not exactly one sink"
            )
        if unsat_target_unit is not None and unsat_target_unit not in sink_unit_ids:
            raise ValueError(
                f"unsat_pattern='sink_local' requires unsat_target_unit {unsat_target_unit!r} to be a sink (out-degree=0)"
            )


def _resolve_from_record_key(edge: dict) -> str:
    """Resolve the formal_record key for the 'from' port of an inject edge.

    Resolution order (mirrors MacroDAG.run()):
      1. Explicit 'from_record_key' field in the edge dict.
      2. INTERLOCK_REGISTRY ports_out[port_name]["formal_record_key"].
      3. The port name itself as a fallback.
    """
    from_unit = _unit_id_from_slug(edge["from"])
    from_port_name = _port_from_slug(edge["from"])
    bare_type = _bare_type_from_unit_id(from_unit)

    explicit = edge.get("from_record_key", "")
    if explicit:
        return explicit

    if from_port_name is not None:
        registry_frk = (
            INTERLOCK_REGISTRY.get(bare_type, {})
            .get("ports_out", {})
            .get(from_port_name, {})
            .get("formal_record_key", "")
        )
        if registry_frk:
            return registry_frk

    return from_port_name or ""


def _strip_certified_fields(spec: dict, theory: str) -> dict:
    """Remove cert fields that belong in formal_records, not in unit_specs.

    Returns a new dict; does not mutate the input.
    """
    fields_to_strip = _CERTIFIED_FIELDS_BY_THEORY.get(theory, set())
    return {k: v for k, v in spec.items() if k not in fields_to_strip}


def _is_entity_set_edge(edge: dict) -> bool:
    """Return True iff edge targets an ENTITY_SET input port."""
    return _edge_to_dim(edge) == Dimension.ENTITY_SET


def _build_edge_contract(edge: dict) -> InjectContract | None:
    """Build an InjectContract for an edge, or None if port/record key is absent."""
    if _port_from_slug(edge["to"]) is None:
        return None
    from_record_key = _resolve_from_record_key(edge)
    if not from_record_key:
        return None
    return InjectContract(
        from_port=edge["from"],
        to_port=edge["to"],
        scale=edge.get("scale", 1),
        offset=edge.get("offset", 0),
        causal_primitive=edge.get("causal_primitive", ""),
        from_record_key=from_record_key,
        to_dim=_edge_to_dim(edge),
    )


def _materialize_unit_specs(
    unit_specs: dict,
    edges: list,
    formal_records: dict,
) -> dict:
    """Deep-copy unit_specs, inject runtime values, strip synthesizer certificates.

    Applies each inject edge via inject() (scaling numeric ports and performing
    induced-subgraph projection for ENTITY_SET ports), then strips cert fields.
    Returns a new dict; does not mutate unit_specs.
    """
    materialized = copy.deepcopy(unit_specs)

    for edge in edges:
        contract = _build_edge_contract(edge)
        if contract is None:
            continue
        from_unit = _unit_id_from_slug(edge["from"])
        to_unit = _unit_id_from_slug(edge["to"])
        materialized[to_unit] = inject(
            formal_records[from_unit], contract, materialized[to_unit]
        )

    # Strip synthesizer cert fields from all unit specs (no input mutation).
    result: dict = {}
    for unit_id, spec in materialized.items():
        theory = _get_theory_from_unit_id(unit_id)
        result[unit_id] = _strip_certified_fields(spec, theory)

    return result


def _prepare_synthesizer_params(params: dict) -> dict:
    """Normalize JSON-deserialized params for Python synthesizer calls.

    JSON lists become Python tuples where required (e.g. duration_range).
    Returns a shallow copy; does not mutate the input.
    """
    prepared = dict(params)
    if "duration_range" in prepared and isinstance(prepared["duration_range"], list):
        prepared["duration_range"] = tuple(prepared["duration_range"])
    return prepared


def _synthesize_unit(unit_id: str, params: dict, seed: int | None = None) -> dict:
    """Call the appropriate synthesizer for a unit.

    Raises RuntimeError if synthesize() returns None (budget exhausted).
    """
    theory = _get_theory_from_unit_id(unit_id)
    call_params = _prepare_synthesizer_params(params)
    if seed is not None:
        call_params = {**call_params, "seed": seed}

    if theory == "binary_clause_logic":
        spec: dict | None = synthesize_binary_clause_logic(**call_params)
    elif theory == "bipartite_vertex_cover":
        spec = synthesize_bipartite_vertex_cover(**call_params)
    elif theory == "pair_exclusion":
        spec = synthesize_pair_exclusion(**call_params)
    elif theory == "critical_path_scheduling":
        spec = synthesize_critical_path_scheduling(**call_params)
    elif theory == "step_precedence":
        spec = synthesize_step_precedence(**call_params)
    elif theory == "parallel_workflow_cover":
        spec = synthesize_parallel_workflow_cover(**call_params)
    elif theory == "temporal_clause_logic":
        spec = synthesize_temporal_clause_logic(**call_params)
    elif theory == "weighted_exclusion":
        spec = synthesize_weighted_exclusion(**call_params)
    else:
        raise NotImplementedError(
            f"No synthesizer registered for theory {theory!r} (unit {unit_id!r}). "
            "Add a synthesize() import and dispatch branch for this theory."
        )

    if spec is None:
        raise RuntimeError(
            f"synthesize() for unit {unit_id!r} (theory={theory!r}) exhausted budget. "
            f"Params: {call_params!r}. "
            "Increase 'budget' in synthesizer_params or relax target constraints."
        )

    return spec


def _compute_edit_distance(spec_a: dict, spec_b: dict) -> int:
    """Count symmetric edge difference between two predation graphs."""
    edges_a = frozenset(tuple(p) for p in spec_a.get("predation", []))
    edges_b = frozenset(tuple(p) for p in spec_b.get("predation", []))
    return len(edges_a.symmetric_difference(edges_b))


def _minimize_twin_edit(
    sat_unit_spec: dict,
    target_lmin: int,
    max_depth: int = 2,
    edit_budget: int = 1000,
) -> tuple[dict | None, int]:
    """Local search for a predation graph at minimum edit distance from G_sat.

    Enumerates edge insertions and removals of increasing depth (1, then 2)
    and returns the first candidate where _bfs_solve gives L_min == target_lmin.

    Returns (modified_spec, delta) if found within max_depth and edit_budget,
    or (None, -1) if exhausted with no match.
    """
    from theories.pair_exclusion.solver import _bfs_solve

    escort = sat_unit_spec["escort"]
    objects = sat_unit_spec["objects"]
    cargo = [o for o in objects if o != escort]

    current_edges: frozenset = frozenset(tuple(p) for p in sat_unit_spec["predation"])
    all_possible: frozenset = frozenset(
        (a, b) for a in cargo for b in cargo if a != b
    )
    addable = sorted(all_possible - current_edges)
    removable = sorted(current_edges)

    calls = 0

    for depth in range(1, max_depth + 1):
        for n_add in range(depth + 1):
            n_remove = depth - n_add
            if n_remove > len(removable) or n_add > len(addable):
                continue
            for removes in itertools.combinations(removable, n_remove):
                for adds in itertools.combinations(addable, n_add):
                    if calls >= edit_budget:
                        return None, -1
                    candidate = (current_edges - set(removes)) | set(adds)
                    spec_candidate = {
                        **sat_unit_spec,
                        "predation": [list(p) for p in candidate],
                    }
                    result = _bfs_solve(spec_candidate)
                    calls += 1
                    if result.get("L_min") == target_lmin:
                        cand_graph: nx.Graph[str] = nx.Graph()
                        cand_graph.add_nodes_from(cargo)
                        cand_graph.add_edges_from(candidate)
                        if not nx.is_bipartite(cand_graph):
                            continue
                        modified = dict(sat_unit_spec)
                        modified["predation"] = [list(p) for p in candidate]
                        return modified, depth

    return None, -1


# ---------------------------------------------------------------------------
# Synthesis stage helpers
# ---------------------------------------------------------------------------


def _with_scalar_synth_kwargs(
    theory: str,
    params: dict,
    *,
    slack: int = 0,
    deficit: int = 1,
    check_nontriviality: bool = False,
) -> dict:
    """Attach slack, deficit, and check_nontriviality kwargs for scalar theories only."""
    updated = dict(params)
    if theory not in _SCALAR_THEORIES:
        return updated
    if slack == 0 and deficit == 1 and not check_nontriviality:
        return updated
    if theory == "weighted_exclusion":
        updated["slack"] = float(slack)
        updated["deficit"] = float(deficit)
        updated["check_nontriviality"] = check_nontriviality
        return updated
    updated["slack"] = int(slack)
    updated["deficit"] = int(deficit)
    updated["check_nontriviality"] = check_nontriviality
    return updated


def _verify_clause_logic_unsat_sink_pair(
    unit_id: str,
    theory: str,
    sat_spec: dict,
    unsat_spec: dict,
) -> None:
    """Verify balanced clause-count parity, TC1 prefilter, run_gates, and T3.2 cross-step SCC."""
    sat_clean = _strip_certified_fields(sat_spec, theory)
    unsat_clean = _strip_certified_fields(unsat_spec, theory)
    if len(unsat_clean["clauses"]) != len(sat_clean["clauses"]):
        raise RuntimeError(
            f"UNSAT sink {unit_id!r} ({theory}) violated balanced clause-count parity: "
            f"{len(unsat_clean['clauses'])} != {len(sat_clean['clauses'])}"
        )
    th = load_theory(theory)
    if not th.prefilter(unsat_clean):
        raise RuntimeError(
            f"UNSAT sink {unit_id!r} ({theory}) failed TC1 prefilter (trivial unit contradiction)"
        )
    result_sat = th.solve(sat_clean)
    result_unsat = th.solve(unsat_clean)
    if not result_sat.sat:
        raise RuntimeError(f"SAT sink {unit_id!r} ({theory}) solved as UNSAT")
    if result_unsat.sat:
        raise RuntimeError(f"UNSAT sink {unit_id!r} ({theory}) solved as SAT")
    gate_result = run_gates(sat_clean, result_sat, result_unsat)
    if not gate_result.passed:
        raise RuntimeError(
            f"UNSAT sink {unit_id!r} ({theory}) failed run_gates gate {gate_result.gate}: "
            f"{gate_result.signal}"
        )
    if theory == "temporal_clause_logic" and not _temporal_clause_logic_has_cross_step_scc(
        result_unsat
    ):
        raise RuntimeError(
            f"UNSAT sink {unit_id!r} ({theory}) lacks a cross-step contradiction SCC"
        )


def _synthesize_clause_logic_sink_pair(
    unit_id: str,
    theory: str,
    params: dict,
    seed: int | None,
) -> tuple[dict, dict]:
    """Synthesize a jointly certified balanced (SAT, UNSAT) pair for a standalone T3.1/T3.2 sink."""
    call_params = _prepare_synthesizer_params(params)
    if seed is not None:
        call_params = {**call_params, "seed": seed}
    if theory == "binary_clause_logic":
        sat_spec, unsat_spec = synthesize_binary_clause_logic_pair(
            **call_params, balanced_twin=True
        )
    elif theory == "temporal_clause_logic":
        sat_spec, unsat_spec = synthesize_temporal_clause_logic_pair(
            **call_params, balanced_twin=True
        )
    else:
        raise ValueError(f"unsupported clause-logic theory {theory!r}")
    _verify_clause_logic_unsat_sink_pair(unit_id, theory, sat_spec, unsat_spec)
    return sat_spec, unsat_spec


def _synthesize_sinks(
    skeleton: dict,
    sink_unit_ids: set[str],
    next_seed: Callable[[], int | None],
    *,
    sink_slack: dict[str, int] | None = None,
    sink_deficit: dict[str, int] | None = None,
    unsat_pattern: str | None = None,
    check_nontriviality: bool = False,
    paired_unsat_sinks: dict[str, dict] | None = None,
) -> dict[str, dict]:
    """Synthesize terminal sink units (out-degree = 0) or copy fixed_spec sinks."""
    sink_specs: dict[str, dict] = {}
    for unit_id in sorted(sink_unit_ids):
        unit_info = skeleton["units"][unit_id]
        if "fixed_spec" in unit_info:
            sink_specs[unit_id] = copy.deepcopy(unit_info["fixed_spec"])
            continue
        theory = _get_theory_from_unit_id(unit_id)
        if theory in _CLAUSE_LOGIC_THEORIES:
            sat_spec, unsat_spec = _synthesize_clause_logic_sink_pair(
                unit_id, theory, unit_info["synthesizer_params"], seed=next_seed()
            )
            sink_specs[unit_id] = sat_spec
            if paired_unsat_sinks is not None:
                paired_unsat_sinks[unit_id] = unsat_spec
            continue
        s_val = (sink_slack or {}).get(unit_id, 0)
        d_val = (
            (sink_deficit or {}).get(unit_id, 1)
            if unsat_pattern != "sink_local"
            else 1
        )
        params = _with_scalar_synth_kwargs(
            theory,
            unit_info["synthesizer_params"],
            slack=s_val,
            deficit=d_val,
            check_nontriviality=check_nontriviality,
        )
        sink_specs[unit_id] = _synthesize_unit(
            unit_id, params, seed=next_seed()
        )
    return sink_specs


def _align_pair_exclusion_sat_target(
    unit_id: str,
    edge_scale: int,
    x_raw: int,
    *,
    unsat_pattern: str | None = None,
    bound_interval: tuple[int | None, int | None] | None = None,
) -> int:
    """Align backward target to nearest valid odd integer L_min for pair_exclusion."""
    if x_raw % 2 == 0:
        x_sat = x_raw + 1 if edge_scale > 0 else x_raw - 1
    else:
        x_sat = x_raw
    if bound_interval is not None:
        lo, hi = bound_interval
        if lo is not None and x_sat < lo:
            raise ValueError(
                f"source unit {unit_id!r}: odd-aligned target {x_sat} violates lower bound {lo}"
            )
        if hi is not None and x_sat > hi:
            raise ValueError(
                f"source unit {unit_id!r}: odd-aligned target {x_sat} violates upper bound {hi}"
            )
    if edge_scale > 0 and unsat_pattern != "sink_local":
        if x_sat < 5:
            raise ValueError(
                f"source unit {unit_id!r}: target L_min={x_sat} < 5. "
                "The UNSAT twin needs target_L_min >= 3 (minimum feasible L_min). "
                "Increase downstream threshold in the skeleton."
            )
    elif x_sat < 3:
        raise ValueError(
            f"source unit {unit_id!r}: target L_min={x_sat} < 3 "
            f"(scale={edge_scale}). The SAT twin needs target_L_min >= 3."
        )
    return x_sat


def _calibrate_pair_exclusion_source(
    unit_id: str,
    edge_scale: int,
    x_star: int,
    params: dict,
    *,
    unsat_pattern: str | None = None,
    bound_interval: tuple[int | None, int | None] | None = None,
) -> dict:
    """Calibrate target_L_min for a pair_exclusion source unit (returns new dict)."""
    x_sat = _align_pair_exclusion_sat_target(
        unit_id,
        edge_scale,
        x_star,
        unsat_pattern=unsat_pattern,
        bound_interval=bound_interval,
    )
    calibrated = dict(params)
    calibrated["target_L_min"] = x_sat
    return calibrated


def _require_min_source_target(
    skeleton: dict,
    unit_id: str,
    x_star: int,
    min_pos_scale: int,
    min_neg_scale: int,
) -> None:
    """Validate x_star lower bound for cover-based source units."""
    edge_scale = _get_source_edge_scale(
        skeleton, unit_id, target_unit=skeleton.get("unsat_target_unit")
    )
    min_x = min_pos_scale if edge_scale > 0 else min_neg_scale
    if x_star < min_x:
        raise ValueError(
            f"source unit {unit_id!r}: backward_targets() returned x_star={x_star} < {min_x} "
            f"(scale={edge_scale}). Increase downstream target threshold."
        )


def _validate_clause_logic_explicit_target(
    unit_id: str,
    theory: str,
    x_star: int,
    params: dict,
) -> None:
    """Validate optional explicit target_true_count in source synthesizer_params."""
    explicit_tc = params.get("target_true_count")
    if explicit_tc is None:
        return
    if isinstance(explicit_tc, bool) or not isinstance(explicit_tc, int):
        raise ValueError(
            f"source unit {unit_id!r}: target_true_count must be an integer (not bool), "
            f"got {explicit_tc!r}"
        )
    min_domain = 1 if theory == "temporal_clause_logic" else 0
    if explicit_tc < min_domain:
        raise ValueError(
            f"source unit {unit_id!r}: target_true_count must be >= {min_domain} "
            f"for {theory}, got {explicit_tc}"
        )
    if explicit_tc != x_star:
        raise ValueError(
            f"source unit {unit_id!r}: explicit target_true_count={explicit_tc} "
            f"conflicts with backward-calibrated target {x_star}"
        )


def _validate_binary_clause_logic_source_bounds(
    unit_id: str,
    x_star: int,
    params: dict,
    *,
    needs_unsat_drop: bool,
    needs_unsat_raise: bool,
    edge_scale: int,
) -> None:
    """Validate binary_clause_logic calibrated target against n and UNSAT headroom."""
    min_x = 1 if needs_unsat_drop else 0
    if x_star < min_x:
        raise ValueError(
            f"source unit {unit_id!r}: backward_targets() returned x_star={x_star} < {min_x} "
            f"(scale={edge_scale}) for binary_clause_logic."
        )
    configured_n = params.get("n")
    if configured_n is None:
        return
    if isinstance(configured_n, bool) or not isinstance(configured_n, int) or configured_n < 2:
        raise ValueError(
            f"source unit {unit_id!r}: n must be an integer >= 2, got {configured_n!r}"
        )
    if x_star > configured_n:
        raise ValueError(
            f"source unit {unit_id!r}: target_true_count={x_star} exceeds configured n={configured_n}"
        )
    if needs_unsat_raise and x_star + 1 > configured_n:
        raise ValueError(
            f"source unit {unit_id!r}: negative-scale UNSAT requires target_true_count >= "
            f"{x_star + 1}, which exceeds configured n={configured_n}"
        )


def _validate_temporal_clause_logic_source_bounds(
    unit_id: str,
    x_star: int,
    params: dict,
    *,
    needs_unsat_drop: bool,
    needs_unsat_raise: bool,
    edge_scale: int,
) -> None:
    """Validate temporal_clause_logic calibrated target against n, horizon, and UNSAT headroom."""
    min_x = 2 if needs_unsat_drop else 1
    if x_star < min_x:
        raise ValueError(
            f"source unit {unit_id!r}: backward_targets() returned x_star={x_star} < {min_x} "
            f"(scale={edge_scale}) for temporal_clause_logic."
        )
    configured_n = params.get("n")
    if configured_n is not None:
        if (
            isinstance(configured_n, bool)
            or not isinstance(configured_n, int)
            or configured_n < _TEMPORAL_CLAUSE_LOGIC_MIN_N
        ):
            raise ValueError(
                f"source unit {unit_id!r}: n must be an integer >= "
                f"{_TEMPORAL_CLAUSE_LOGIC_MIN_N} (not bool), got {configured_n!r}"
            )
    configured_horizon = params.get("horizon")
    if configured_horizon is not None:
        if (
            isinstance(configured_horizon, bool)
            or not isinstance(configured_horizon, int)
            or configured_horizon < 1
            or configured_horizon > _TEMPORAL_CLAUSE_LOGIC_MAX_HORIZON
        ):
            raise ValueError(
                f"source unit {unit_id!r}: horizon must be an integer in "
                f"1..{_TEMPORAL_CLAUSE_LOGIC_MAX_HORIZON} (not bool), got {configured_horizon!r}"
            )
    if (
        configured_n is not None
        and configured_horizon is not None
        and configured_n * (configured_horizon + 1) > _TEMPORAL_CLAUSE_LOGIC_MAX_EFF_CLAUSES
    ):
        raise ValueError(
            f"source unit {unit_id!r}: infeasible temporal_clause_logic parameters "
            f"n * (horizon + 1) = {configured_n * (configured_horizon + 1)} "
            f"> {_TEMPORAL_CLAUSE_LOGIC_MAX_EFF_CLAUSES}"
        )
    if (
        configured_n is not None
        and configured_horizon is None
        and configured_n * 2 > _TEMPORAL_CLAUSE_LOGIC_MAX_EFF_CLAUSES
    ):
        raise ValueError(
            f"source unit {unit_id!r}: infeasible temporal_clause_logic parameters "
            f"n * 2 = {configured_n * 2} > {_TEMPORAL_CLAUSE_LOGIC_MAX_EFF_CLAUSES}"
        )
    max_true_count = _temporal_clause_logic_max_slots(configured_n, configured_horizon) - 1
    if x_star > max_true_count:
        raise ValueError(
            f"source unit {unit_id!r}: target_true_count={x_star} exceeds max non-static "
            f"true slots {max_true_count} for n={configured_n!r}, horizon={configured_horizon!r}"
        )
    if needs_unsat_raise and x_star + 1 > max_true_count:
        raise ValueError(
            f"source unit {unit_id!r}: negative-scale UNSAT requires target_true_count >= "
            f"{x_star + 1}, which exceeds max non-static true slots {max_true_count} "
            f"for n={configured_n!r}, horizon={configured_horizon!r}"
        )


def _calibrate_clause_logic_source(
    skeleton: dict,
    unit_id: str,
    theory: str,
    x_star: int,
    params: dict,
    *,
    bound_interval: tuple[int | None, int | None] | None = None,
) -> dict:
    """Calibrate target_true_count for a binary_clause_logic or temporal_clause_logic source."""
    if isinstance(x_star, bool) or not isinstance(x_star, int):
        raise ValueError(
            f"source unit {unit_id!r}: x_star must be an integer (not bool), got {x_star!r}"
        )
    if bound_interval is not None:
        lo, hi = bound_interval
        if lo is not None and x_star < lo:
            raise ValueError(
                f"source unit {unit_id!r}: target_true_count={x_star} violates lower bound {lo}"
            )
        if hi is not None and x_star > hi:
            raise ValueError(
                f"source unit {unit_id!r}: target_true_count={x_star} violates upper bound {hi}"
            )
    _validate_clause_logic_explicit_target(unit_id, theory, x_star, params)

    edge_scale = _get_source_edge_scale(
        skeleton, unit_id, target_unit=skeleton.get("unsat_target_unit")
    )
    unsat_pattern = skeleton.get("unsat_pattern")
    needs_unsat_drop = edge_scale > 0 and unsat_pattern != "sink_local"
    needs_unsat_raise = edge_scale < 0 and unsat_pattern != "sink_local"

    if theory == "binary_clause_logic":
        _validate_binary_clause_logic_source_bounds(
            unit_id,
            x_star,
            params,
            needs_unsat_drop=needs_unsat_drop,
            needs_unsat_raise=needs_unsat_raise,
            edge_scale=edge_scale,
        )
    elif theory == "temporal_clause_logic":
        _validate_temporal_clause_logic_source_bounds(
            unit_id,
            x_star,
            params,
            needs_unsat_drop=needs_unsat_drop,
            needs_unsat_raise=needs_unsat_raise,
            edge_scale=edge_scale,
        )
    else:
        raise ValueError(f"unsupported clause-logic theory {theory!r}")

    calibrated = dict(params)
    calibrated["target_true_count"] = x_star
    return calibrated


def _calibrate_source_params(
    skeleton: dict,
    unit_id: str,
    theory: str,
    x_star: int,
    params: dict,
    *,
    bound_interval: tuple[int | None, int | None] | None = None,
) -> dict:
    """Calibrate synthesizer_params for a source unit given backward target x_star."""
    calibrated = dict(params)
    target_unit = skeleton.get("unsat_target_unit")
    if theory == "pair_exclusion":
        edge_scale = _get_source_edge_scale(skeleton, unit_id, target_unit=target_unit)
        return _calibrate_pair_exclusion_source(
            unit_id,
            edge_scale,
            x_star,
            params,
            unsat_pattern=skeleton.get("unsat_pattern"),
            bound_interval=bound_interval,
        )
    if theory == "critical_path_scheduling":
        if x_star < 2:
            raise ValueError(
                f"source unit {unit_id!r}: backward_targets() returned x_star={x_star} < 2 "
                "for critical_path_scheduling."
            )
        calibrated["target_critical_path_min"] = x_star
        calibrated["target_critical_path_max"] = x_star
        return calibrated
    if theory == "step_precedence":
        if x_star < 1:
            raise ValueError(
                f"source unit {unit_id!r}: backward_targets() returned x_star={x_star} < 1. "
                "Requires at least one hop. Increase target_critical_path_min in the sink."
            )
        calibrated["target_n"] = x_star + 1
        calibrated["target_N_ord"] = 1
        return calibrated
    if theory == "parallel_workflow_cover":
        edge_scale = _get_source_edge_scale(skeleton, unit_id, target_unit=target_unit)
        min_x = 3 if edge_scale > 0 else 2
        if x_star < min_x:
            raise ValueError(
                f"source unit {unit_id!r}: backward_targets() returned x_star={x_star} < {min_x}. "
                "Increase target threshold in the downstream sink's synthesizer_params."
            )
        calibrated["n"] = x_star
        calibrated["target_antichain_size"] = x_star
        return calibrated
    if theory == "bipartite_vertex_cover":
        _require_min_source_target(skeleton, unit_id, x_star, 2, 1)
        calibrated["target_tau"] = x_star
        return calibrated
    if theory == "weighted_exclusion":
        _require_min_source_target(skeleton, unit_id, x_star, 2, 1)
        calibrated["target_cut_weight"] = float(x_star)
        return calibrated
    if theory in _CLAUSE_LOGIC_THEORIES:
        return _calibrate_clause_logic_source(
            skeleton,
            unit_id,
            theory,
            x_star,
            params,
            bound_interval=bound_interval,
        )
    raise NotImplementedError(
        f"No target injection rule for source theory {theory!r} (unit {unit_id!r}). "
        "Add a calibration branch for this theory."
    )


def _verify_clause_logic_source_target(
    unit_id: str,
    theory: str,
    spec: dict,
    expected_true_count: int,
    bound_interval: tuple[int | None, int | None] | None = None,
) -> None:
    """Verify synthesized clause-logic source realizes expected true_count and bounds."""
    realized = spec.get("true_count")
    if isinstance(realized, bool) or not isinstance(realized, int) or realized != expected_true_count:
        raise RuntimeError(
            f"source unit {unit_id!r} ({theory}): synthesized true_count={realized!r} "
            f"does not match calibrated target {expected_true_count}"
        )
    if bound_interval is not None:
        lo, hi = bound_interval
        if (lo is not None and realized < lo) or (hi is not None and realized > hi):
            raise RuntimeError(
                f"source unit {unit_id!r} ({theory}): synthesized true_count={realized} "
                f"violates downstream bound interval {bound_interval}"
            )


def _synthesize_sources(
    skeleton: dict,
    source_unit_ids: set[str],
    targets: dict[str, int],
    next_seed: Callable[[], int | None],
    *,
    pre_specs: dict[str, dict] | None = None,
    bounds: dict[str, tuple[int | None, int | None]] | None = None,
    check_nontriviality: bool = False,
) -> tuple[dict[str, dict], dict[str, int]]:
    """Synthesize source units (in-degree = 0) with backward-computed targets."""
    source_specs: dict[str, dict] = {}
    source_targets: dict[str, int] = {}

    for unit_id in sorted(source_unit_ids):
        if pre_specs is not None and unit_id in pre_specs:
            source_specs[unit_id] = copy.deepcopy(pre_specs[unit_id])
            if unit_id in targets:
                source_targets[unit_id] = targets[unit_id]
            continue
        unit_info = skeleton["units"][unit_id]
        if "fixed_spec" in unit_info:
            source_specs[unit_id] = copy.deepcopy(unit_info["fixed_spec"])
            continue

        theory = _get_theory_from_unit_id(unit_id)
        if unit_id not in targets:
            raise RuntimeError(
                f"backward_targets() returned no target for source unit {unit_id!r}. "
                "Ensure every sink unit implements target_threshold() for its inject in_port."
            )
        x_star = targets[unit_id]
        unit_bounds = (bounds or {}).get(unit_id)
        calibrated = _calibrate_source_params(
            skeleton,
            unit_id,
            theory,
            x_star,
            unit_info["synthesizer_params"],
            bound_interval=unit_bounds,
        )
        x_sat = int(calibrated["target_L_min"]) if theory == "pair_exclusion" else x_star
        source_targets[unit_id] = x_sat
        call_params = _with_scalar_synth_kwargs(
            theory, calibrated, check_nontriviality=check_nontriviality
        )
        spec = _synthesize_unit(unit_id, call_params, seed=next_seed())
        if theory in _CLAUSE_LOGIC_THEORIES:
            _verify_clause_logic_source_target(
                unit_id, theory, spec, x_sat, bound_interval=unit_bounds
            )
        source_specs[unit_id] = spec

    return source_specs, source_targets


def _calibrate_intermediate_params(
    unit_id: str,
    theory: str,
    x_star: int,
    params: dict,
    *,
    deficit: int = 1,
    check_nontriviality: bool = False,
) -> dict:
    """Calibrate synthesizer_params for an intermediate unit given backward target x_star."""
    calibrated = dict(params)
    if theory == "bipartite_vertex_cover":
        if x_star < 1:
            raise ValueError(
                f"intermediate unit {unit_id!r}: backward_targets() returned x_star={x_star} < 1 "
                "for bipartite_vertex_cover."
            )
        calibrated["target_tau"] = x_star
        return _with_scalar_synth_kwargs(
            theory, calibrated, deficit=deficit, check_nontriviality=check_nontriviality
        )
    if theory == "parallel_workflow_cover":
        if x_star < 2:
            raise ValueError(
                f"intermediate unit {unit_id!r}: backward_targets() returned x_star={x_star} < 2 "
                "for parallel_workflow_cover."
            )
        calibrated["n"] = x_star
        calibrated["target_antichain_size"] = x_star
        return _with_scalar_synth_kwargs(
            theory, calibrated, deficit=deficit, check_nontriviality=check_nontriviality
        )
    if theory == "critical_path_scheduling":
        if x_star < 2:
            raise ValueError(
                f"intermediate unit {unit_id!r}: backward_targets() returned x_star={x_star} < 2 "
                "for critical_path_scheduling."
            )
        calibrated["target_critical_path_min"] = x_star
        calibrated["target_critical_path_max"] = x_star
        return _with_scalar_synth_kwargs(
            theory, calibrated, deficit=deficit, check_nontriviality=check_nontriviality
        )
    if theory == "step_precedence":
        if x_star < 1:
            raise ValueError(
                f"intermediate unit {unit_id!r}: backward_targets() returned x_star={x_star} < 1 "
                "for step_precedence."
            )
        calibrated["target_n"] = x_star + 1
        calibrated["target_N_ord"] = 1
        return calibrated
    if theory == "weighted_exclusion":
        raise NotImplementedError(
            f"No target injection rule for intermediate theory {theory!r} (unit {unit_id!r}). "
            "weighted_exclusion sets Cut_weight=None on UNSAT and cannot act as a "
            "passive intermediate unit in Step 9."
        )
    raise NotImplementedError(
        f"No target injection rule for intermediate theory {theory!r} (unit {unit_id!r}); "
        "this theory cannot be calibrated as a synthesized passive intermediate unit."
    )


def _synthesize_intermediates(
    skeleton: dict,
    intermediate_unit_ids: set[str],
    targets: dict[str, int],
    next_seed: Callable[[], int | None],
    *,
    pre_specs: dict[str, dict] | None = None,
    sink_deficit: dict[str, int] | None = None,
    unsat_pattern: str | None = None,
    check_nontriviality: bool = False,
) -> dict[str, dict]:
    """Synthesize intermediate units (in-degree > 0, out-degree > 0)."""
    intermediate_specs: dict[str, dict] = {}

    for unit_id in sorted(intermediate_unit_ids):
        if pre_specs is not None and unit_id in pre_specs:
            intermediate_specs[unit_id] = copy.deepcopy(pre_specs[unit_id])
            continue
        unit_info = skeleton["units"][unit_id]
        if "fixed_spec" in unit_info:
            # Passive intermediates reuse fixed_spec unchanged in Step 9 (even though
            # fixed_spec_unsat is schema-required) so UNSAT remains isolated at sinks (TC4).
            intermediate_specs[unit_id] = copy.deepcopy(unit_info["fixed_spec"])
            continue

        theory = _get_theory_from_unit_id(unit_id)
        if unit_id not in targets:
            raise RuntimeError(
                f"backward_targets() returned no target for intermediate unit {unit_id!r}. "
                "Ensure every downstream unit implements target_threshold() for its inject in_port."
            )
        d_val = (
            (sink_deficit or {}).get(unit_id, 1)
            if unsat_pattern != "sink_local"
            else 1
        )
        calibrated = _calibrate_intermediate_params(
            unit_id,
            theory,
            targets[unit_id],
            unit_info["synthesizer_params"],
            deficit=d_val,
            check_nontriviality=check_nontriviality,
        )
        intermediate_specs[unit_id] = _synthesize_unit(
            unit_id, calibrated, seed=next_seed()
        )

    return intermediate_specs


def _solve_unsat_x(
    k_star: int | float,
    deficit: int,
    scale: int,
    offset: int,
) -> int:
    """Return extreme integer x so scale*x + offset <= k_star - deficit (< k_star)."""
    k_unsat = k_star - deficit
    x = _solve_for_x(k_unsat, scale, offset)
    if scale > 0:
        while scale * x + offset >= k_star or scale * x + offset > k_unsat:
            x -= 1
        return x
    while scale * x + offset >= k_star or scale * x + offset > k_unsat:
        x += 1
    return x


def _solve_upstream_x(
    req: int,
    scale: int,
    offset: int,
    *,
    want_upper: bool = True,
) -> tuple[int, bool]:
    """Invert an upstream hop preserving UNSAT inequality direction.

    When want_upper is True, finds extreme integer x with scale*x + offset <= req.
    When want_upper is False, finds extreme integer x with scale*x + offset >= req.
    Returns (x, next_want_upper) for the next upstream unit.
    """
    x = _solve_for_x(req, scale, offset)
    if want_upper:
        if scale > 0:
            while scale * x + offset > req:
                x -= 1
            return x, True
        while scale * x + offset > req:
            x += 1
        return x, False
    return x, scale < 0


def _extract_unit_threshold(
    unit_id: str,
    unit_spec: dict,
    in_port: str,
) -> int | float | None:
    """Query exact structural threshold k_star for a unit's incoming scalar port."""
    bare_type = _bare_type_from_unit_id(unit_id)
    theory_cls = INTERLOCK_REGISTRY[bare_type]["class"]
    solver = theory_cls()
    solver.solve(copy.deepcopy(unit_spec))
    try:
        return solver.target_threshold(in_port)
    except (NotImplementedError, ValueError):
        return None


def _collect_unit_thresholds(
    skeleton: dict,
    materialized_unit_specs: dict[str, dict],
) -> dict[str, int | float]:
    """Collect structural threshold k_star for every scalar-receiving unit."""
    thresholds: dict[str, int | float] = {}
    for edge in skeleton["edges"]:
        if _is_entity_set_edge(edge):
            continue
        dst_uid = _unit_id_from_slug(edge["to"])
        in_port = _port_from_slug(edge["to"])
        if in_port is None or dst_uid in thresholds:
            continue
        k_star = _extract_unit_threshold(
            dst_uid, materialized_unit_specs[dst_uid], in_port
        )
        if k_star is not None:
            thresholds[dst_uid] = k_star
    return thresholds


def _find_scalar_path(
    edges: list[dict],
    src_unit: str,
    target_unit: str,
) -> list[dict] | None:
    """Return shortest scalar edge path from src_unit to target_unit, or None."""
    scalar_adj: dict[str, list[dict]] = {}
    for edge in edges:
        if not _is_entity_set_edge(edge):
            scalar_adj.setdefault(_unit_id_from_slug(edge["from"]), []).append(edge)
    queue: list[tuple[str, list[dict]]] = [(src_unit, [])]
    visited = {src_unit}
    while queue:
        cur, path = queue.pop(0)
        if cur == target_unit:
            return path
        for edge in scalar_adj.get(cur, []):
            nxt = _unit_id_from_slug(edge["to"])
            if nxt not in visited:
                visited.add(nxt)
                queue.append((nxt, [*path, edge]))
    return None


def _validate_unsat_source_feasibility(
    unit_id: str,
    theory: str,
    x_unsat: int,
) -> None:
    """Ensure calibrated UNSAT source target meets theory minimum feasibility."""
    min_feasible = {
        "pair_exclusion": 3,
        "critical_path_scheduling": 2,
        "parallel_workflow_cover": 2,
        "bipartite_vertex_cover": 1,
        "weighted_exclusion": 1,
        "step_precedence": 1,
        "binary_clause_logic": 0,
        "temporal_clause_logic": 1,
    }.get(theory, 1)
    if x_unsat < min_feasible:
        raise ValueError(
            f"UNSAT calibration for {theory} source {unit_id!r} produced "
            f"infeasible target {x_unsat} < {min_feasible}"
        )


def _compute_unsat_source_target(
    skeleton: dict,
    unit_id: str,
    theory: str,
    x_sat: int,
    target_uid: str | None,
    unit_thresholds: dict[str, int | float],
    sink_deficit: dict[str, int],
) -> int:
    """Compute sink-calibrated x_unsat for an upstream_induced source unit."""
    edges = skeleton["edges"]
    if target_uid is None or target_uid not in unit_thresholds:
        edge_scale = _get_source_edge_scale(skeleton, unit_id, target_unit=target_uid)
        if theory == "pair_exclusion":
            return x_sat - 2 if edge_scale > 0 else x_sat + 2
        if theory == "step_precedence":
            return x_sat - 1 if edge_scale > 0 else x_sat + 1
        return x_sat - 1 if edge_scale > 0 else x_sat + 1

    path = _find_scalar_path(edges, unit_id, target_uid)
    if not path:
        raise ValueError(
            f"No scalar path from active source {unit_id!r} to target {target_uid!r}"
        )

    last_edge = path[-1]
    last_scale = last_edge.get("scale", 1)
    deficit_t = sink_deficit.get(target_uid, 1)
    req = _solve_unsat_x(
        unit_thresholds[target_uid],
        deficit_t,
        last_scale,
        last_edge.get("offset", 0),
    )
    want_upper = last_scale > 0
    for edge in reversed(path[:-1]):
        req, want_upper = _solve_upstream_x(
            req,
            edge.get("scale", 1),
            edge.get("offset", 0),
            want_upper=want_upper,
        )

    if theory == "pair_exclusion" and req % 2 == 0:
        req = req - 1 if want_upper else req + 1
    _validate_unsat_source_feasibility(unit_id, theory, req)
    return req


def _verify_fanout_sibling_safety(
    skeleton: dict,
    unit_id: str,
    x_unsat: int,
    target_uid: str | None,
    unit_thresholds: dict[str, int | float],
) -> None:
    """Enforce TC4 sibling margin: every non-target sibling w keeps y_w^UNSAT >= k_w^*."""
    for edge in skeleton["edges"]:
        if _is_entity_set_edge(edge):
            continue
        if _unit_id_from_slug(edge["from"]) != unit_id:
            continue
        dst_uid = _unit_id_from_slug(edge["to"])
        if dst_uid == target_uid:
            continue
        k_w = unit_thresholds.get(dst_uid)
        if k_w is None:
            continue
        y_w = edge.get("scale", 1) * x_unsat + edge.get("offset", 0)
        if y_w < k_w:
            raise ValueError(
                f"TC4 fan-out sibling safety violation: source {unit_id!r} "
                f"x_unsat={x_unsat} injects {y_w} < threshold {k_w} into sibling {dst_uid!r}"
            )


def _synthesize_unsat_pair_exclusion_source(
    unit_id: str,
    x_unsat: int,
    sat_source_spec: dict,
    params: dict,
    next_seed: Callable[[], int | None],
    *,
    check_nontriviality: bool = False,
) -> tuple[dict, int]:
    """Synthesize UNSAT-inducing pair_exclusion source unit and return (spec, edit_distance)."""
    call_params = _with_scalar_synth_kwargs(
        "pair_exclusion", params, check_nontriviality=check_nontriviality
    )
    call_params["target_L_min"] = x_unsat

    # TC5 [minimal-unsat-edit]: try local search from G_sat before
    # falling back to independent synthesis.
    min_spec, delta = _minimize_twin_edit(sat_source_spec, x_unsat)
    if min_spec is not None:
        if not check_nontriviality:
            return min_spec, delta
        pair_exclusion_theory = load_theory("pair_exclusion")
        try:
            u_triv = pair_exclusion_theory.trivial_sat_bound(min_spec)
        except ValueError:
            u_triv = None
        if u_triv is not None and min_spec["capacity"] < u_triv:
            return min_spec, delta

    spec = _synthesize_unit(unit_id, call_params, seed=next_seed())
    return spec, _compute_edit_distance(sat_source_spec, spec)


def _synthesize_unsat_cover_source(
    unit_id: str,
    theory: str,
    edge_scale: int,
    x_star: int,
    params: dict,
    next_seed: Callable[[], int | None],
    *,
    x_unsat: int | None = None,
    check_nontriviality: bool = False,
) -> tuple[dict, int | None]:
    """Synthesize UNSAT-inducing bipartite_vertex_cover or weighted_exclusion source unit."""
    target_unsat = (
        x_unsat if x_unsat is not None else (x_star - 1 if edge_scale > 0 else x_star + 1)
    )
    is_tightening = x_star > target_unsat
    self_slack = max(0, x_star - target_unsat) if (is_tightening and check_nontriviality) else 0
    call_params = _with_scalar_synth_kwargs(
        theory,
        params,
        slack=self_slack,
        check_nontriviality=check_nontriviality,
    )
    if theory == "bipartite_vertex_cover":
        call_params["target_tau"] = target_unsat
        spec = _synthesize_unit(unit_id, call_params, seed=next_seed())
        if is_tightening:
            # Anti-shortcut: keep source k equal to x_star (matching SAT twin).
            spec["k"] = x_star
        return spec, None
    if theory == "weighted_exclusion":
        call_params["target_cut_weight"] = float(target_unsat)
        spec = _synthesize_unit(unit_id, call_params, seed=next_seed())
        if is_tightening:
            # Anti-shortcut: keep source budget equal to x_star (matching SAT twin).
            spec["budget"] = float(x_star)
        return spec, None
    raise ValueError(f"unsupported cover theory {theory!r}")


def _synthesize_unsat_source_unit(
    skeleton: dict,
    unit_id: str,
    theory: str,
    x_sat: int,
    x_unsat: int,
    sat_source_spec: dict,
    params: dict,
    next_seed: Callable[[], int | None],
    *,
    target_unit: str | None = None,
    check_nontriviality: bool = False,
) -> tuple[dict, int | None]:
    """Synthesize a single source unit for the UNSAT twin."""
    edge_scale = _get_source_edge_scale(skeleton, unit_id, target_unit=target_unit)
    if theory == "pair_exclusion":
        return _synthesize_unsat_pair_exclusion_source(
            unit_id,
            x_unsat,
            sat_source_spec,
            params,
            next_seed,
            check_nontriviality=check_nontriviality,
        )
    if theory == "step_precedence":
        call_params = dict(params)
        call_params["target_n"] = x_unsat + 1
        call_params["target_N_ord"] = 1
        return _synthesize_unit(unit_id, call_params, seed=next_seed()), None

    is_tightening = x_sat > x_unsat
    self_slack = max(0, x_sat - x_unsat) if (is_tightening and check_nontriviality) else 0
    call_params = _with_scalar_synth_kwargs(
        theory,
        params,
        slack=self_slack,
        check_nontriviality=check_nontriviality,
    )
    if theory == "critical_path_scheduling":
        call_params["target_critical_path_min"] = x_unsat
        call_params["target_critical_path_max"] = x_unsat
        spec = _synthesize_unit(unit_id, call_params, seed=next_seed())
        if is_tightening:
            # Anti-shortcut: keep source deadline equal to x_sat so source stays SAT.
            spec["deadline"] = x_sat
        return spec, None
    if theory == "parallel_workflow_cover":
        call_params["n"] = x_unsat
        call_params["target_antichain_size"] = x_unsat
        spec = _synthesize_unit(unit_id, call_params, seed=next_seed())
        if is_tightening:
            # Anti-shortcut: keep workers equal to x_sat (matching SAT twin).
            spec["workers"] = x_sat
        return spec, None
    if theory in ("bipartite_vertex_cover", "weighted_exclusion"):
        return _synthesize_unsat_cover_source(
            unit_id,
            theory,
            edge_scale,
            x_sat,
            params,
            next_seed,
            x_unsat=x_unsat,
            check_nontriviality=check_nontriviality,
        )
    if theory in _CLAUSE_LOGIC_THEORIES:
        _validate_unsat_source_feasibility(unit_id, theory, x_unsat)
        call_params = dict(params)
        call_params["target_true_count"] = x_unsat
        spec = _synthesize_unit(unit_id, call_params, seed=next_seed())
        _verify_clause_logic_source_target(unit_id, theory, spec, x_unsat)
        return spec, None
    raise NotImplementedError(
        f"No UNSAT target rule for theory {theory!r} (unit {unit_id!r})"
    )


def _select_active_unsat_sources(
    skeleton: dict,
    source_unit_ids: set[str],
) -> set[str]:
    """Identify source units to re-synthesize for upstream_induced UNSAT."""
    unsat_target_unit = skeleton.get("unsat_target_unit")
    if unsat_target_unit is None:
        return set(source_unit_ids)
    ancestors = _ancestors_of(skeleton["edges"], unsat_target_unit)
    cand_sources = {u for u in source_unit_ids if u in ancestors}
    if not cand_sources:
        target_info = skeleton["units"].get(unsat_target_unit, {})
        target_theory = _get_theory_from_unit_id(unsat_target_unit)
        is_standalone_clause_logic = target_theory in _CLAUSE_LOGIC_THEORIES
        is_standalone_fixed = isinstance(target_info, dict) and "fixed_spec" in target_info
        if (
            skeleton.get("unsat_pattern") != "upstream_induced"
            and ancestors == {unsat_target_unit}
            and (is_standalone_clause_logic or is_standalone_fixed)
        ):
            return set()
        raise ValueError(
            f"unsat_target_unit {unsat_target_unit!r} has no ancestor source unit"
        )
    scalar_ancestors = {
        u
        for u in cand_sources
        if any(
            not _is_entity_set_edge(e)
            for e in skeleton["edges"]
            if _unit_id_from_slug(e["from"]) == u
        )
    }
    return scalar_ancestors if scalar_ancestors else cand_sources


def _synthesize_unsat_sources(
    skeleton: dict,
    source_unit_ids: set[str],
    source_specs: dict[str, dict],
    source_targets: dict[str, int],
    next_seed: Callable[[], int | None],
    *,
    unit_thresholds: dict[str, int | float] | None = None,
    sink_deficit: dict[str, int] | None = None,
    target_uid: str | None = None,
    use_sink_calibration: bool = False,
    check_nontriviality: bool = False,
) -> tuple[dict[str, dict], dict[str, int]]:
    """Synthesize source units for the UNSAT twin respecting TC4 isolation."""
    unsat_pattern = skeleton.get("unsat_pattern")
    unsat_target_unit = skeleton.get("unsat_target_unit")

    if unsat_pattern == "sink_local":
        return {
            uid: copy.deepcopy(source_specs[uid])
            for uid in sorted(source_unit_ids)
        }, {}

    active_sources = _select_active_unsat_sources(skeleton, source_unit_ids)
    eff_target = target_uid or unsat_target_unit
    unsat_source_specs: dict[str, dict] = {}
    unsat_edit_distances: dict[str, int] = {}

    for unit_id in sorted(source_unit_ids):
        if unit_id not in active_sources:
            unsat_source_specs[unit_id] = copy.deepcopy(source_specs[unit_id])
            continue
        unit_info = skeleton["units"][unit_id]
        if "fixed_spec" in unit_info:
            unsat_source_specs[unit_id] = copy.deepcopy(unit_info["fixed_spec_unsat"])
            continue

        theory = _get_theory_from_unit_id(unit_id)
        x_sat = source_targets[unit_id]
        if use_sink_calibration:
            x_unsat = _compute_unsat_source_target(
                skeleton,
                unit_id,
                theory,
                x_sat,
                eff_target,
                unit_thresholds or {},
                sink_deficit or {},
            )
            _verify_fanout_sibling_safety(
                skeleton, unit_id, x_unsat, eff_target, unit_thresholds or {}
            )
        else:
            edge_scale = _get_source_edge_scale(
                skeleton, unit_id, target_unit=unsat_target_unit
            )
            if theory == "pair_exclusion":
                x_unsat = x_sat - 2 if edge_scale > 0 else x_sat + 2
            else:
                x_unsat = x_sat - 1 if edge_scale > 0 else x_sat + 1

        spec, delta = _synthesize_unsat_source_unit(
            skeleton=skeleton,
            unit_id=unit_id,
            theory=theory,
            x_sat=x_sat,
            x_unsat=x_unsat,
            sat_source_spec=source_specs[unit_id],
            params=unit_info["synthesizer_params"],
            next_seed=next_seed,
            target_unit=eff_target,
            check_nontriviality=check_nontriviality,
        )
        unsat_source_specs[unit_id] = spec
        if delta is not None:
            unsat_edit_distances[unit_id] = delta

    return unsat_source_specs, unsat_edit_distances


def _make_clause_logic_unsat_sink(
    unit_id: str,
    theory: str,
    sat_spec: dict,
    *,
    seed: int | None = None,
) -> dict:
    """Construct and verify a balanced UNSAT twin for a standalone clause-logic sink unit."""
    clean_sat = _strip_certified_fields(sat_spec, theory)
    rng = random.Random(seed)
    if theory == "binary_clause_logic":
        unsat_spec = _make_binary_clause_logic_balanced_twin(clean_sat, rng)
    elif theory == "temporal_clause_logic":
        unsat_spec = _make_temporal_clause_logic_balanced_twin(clean_sat, rng)
    else:
        raise ValueError(f"unsupported clause-logic theory {theory!r}")
    _verify_clause_logic_unsat_sink_pair(unit_id, theory, clean_sat, unsat_spec)
    return unsat_spec


def _synthesize_unsat_sink_unit(
    skeleton: dict,
    unit_id: str,
    materialized_unit_specs: dict[str, dict],
    next_seed: Callable[[], int | None],
    *,
    deficit: int = 1,
    check_nontriviality: bool = False,
    paired_unsat_sinks: dict[str, dict] | None = None,
) -> dict:
    """Re-synthesize a target sink at injected_value + deficit for sink_local UNSAT."""
    unit_info = skeleton["units"][unit_id]
    if "fixed_spec" in unit_info:
        return copy.deepcopy(unit_info["fixed_spec_unsat"])

    theory = _get_theory_from_unit_id(unit_id)
    if theory in _CLAUSE_LOGIC_THEORIES:
        if paired_unsat_sinks is not None and unit_id in paired_unsat_sinks:
            return copy.deepcopy(paired_unsat_sinks[unit_id])
        return _make_clause_logic_unsat_sink(
            unit_id, theory, materialized_unit_specs[unit_id], seed=next_seed()
        )

    injected_ports = [
        _port_from_slug(edge["to"])
        for edge in skeleton["edges"]
        if not _is_entity_set_edge(edge) and _unit_id_from_slug(edge["to"]) == unit_id
    ]
    in_port = next(
        (p for p in injected_ports if p is not None and p in materialized_unit_specs[unit_id]),
        None,
    )
    if in_port is None:
        raise ValueError(
            f"sink_local target {unit_id!r} has no materialized scalar incoming port"
        )
    raw_inj = materialized_unit_specs[unit_id][in_port]
    y_inj = math.ceil(raw_inj) if isinstance(raw_inj, float) else int(raw_inj)
    raised = y_inj + deficit

    params = _with_scalar_synth_kwargs(
        theory,
        unit_info["synthesizer_params"],
        deficit=deficit,
        check_nontriviality=check_nontriviality,
    )
    if theory in ("bipartite_vertex_cover", "pair_exclusion"):
        params["target_tau"] = raised
    elif theory == "weighted_exclusion":
        params["target_cut_weight"] = float(raised)
    elif theory == "parallel_workflow_cover":
        params["n"] = raised
        params["target_antichain_size"] = raised
    elif theory == "critical_path_scheduling":
        params["target_critical_path_min"] = raised
        params["target_critical_path_max"] = raised
    else:
        raise NotImplementedError(
            f"sink_local UNSAT not supported for theory {theory!r} (unit {unit_id!r})"
        )
    unsat_spec = _synthesize_unit(unit_id, params, seed=next_seed())
    if check_nontriviality:
        th = load_theory(theory)
        if th.has_scalar_bound():
            l_triv = th.trivial_unsat_bound({**unsat_spec, in_port: raw_inj})
            if raw_inj < l_triv:
                raise ValueError(
                    f"sink_local UNSAT {unit_id!r} injected bound {raw_inj} < L_triv={l_triv}"
                )
    return unsat_spec


def _select_unsat_sinks(
    skeleton: dict,
    sink_unit_ids: set[str],
    sink_specs: dict[str, dict],
    materialized_unit_specs: dict[str, dict] | None = None,
    next_seed: Callable[[], int | None] | None = None,
    *,
    sink_deficit: dict[str, int] | None = None,
    check_nontriviality: bool = False,
    paired_unsat_sinks: dict[str, dict] | None = None,
) -> dict[str, dict]:
    """Select sink specs for UNSAT twin preserving TC4 single-core isolation."""
    unsat_pattern = skeleton.get("unsat_pattern")
    unsat_target_unit = skeleton.get("unsat_target_unit")

    if unsat_pattern == "upstream_induced":
        return {uid: copy.deepcopy(sink_specs[uid]) for uid in sorted(sink_unit_ids)}

    if unsat_pattern == "sink_local":
        target = unsat_target_unit or next(iter(sorted(sink_unit_ids)))
        if materialized_unit_specs is None or next_seed is None:
            raise ValueError(
                "sink_local UNSAT selection requires materialized_unit_specs and next_seed"
            )
        unsat_sink_specs: dict[str, dict] = {}
        for uid in sorted(sink_unit_ids):
            if uid == target:
                unsat_sink_specs[uid] = _synthesize_unsat_sink_unit(
                    skeleton,
                    uid,
                    materialized_unit_specs,
                    next_seed,
                    deficit=(sink_deficit or {}).get(uid, 1),
                    check_nontriviality=check_nontriviality,
                    paired_unsat_sinks=paired_unsat_sinks,
                )
            else:
                unsat_sink_specs[uid] = copy.deepcopy(sink_specs[uid])
        return unsat_sink_specs

    unsat_sink_specs = {}
    for unit_id in sorted(sink_unit_ids):
        unit_info = skeleton["units"][unit_id]
        is_target = unsat_target_unit is None or unit_id == unsat_target_unit
        theory = _get_theory_from_unit_id(unit_id)
        if is_target and "fixed_spec" in unit_info:
            unsat_sink_specs[unit_id] = copy.deepcopy(unit_info["fixed_spec_unsat"])
        elif is_target and theory in _CLAUSE_LOGIC_THEORIES:
            if paired_unsat_sinks is not None and unit_id in paired_unsat_sinks:
                unsat_sink_specs[unit_id] = copy.deepcopy(paired_unsat_sinks[unit_id])
            else:
                seed_val = next_seed() if next_seed is not None else None
                unsat_sink_specs[unit_id] = _make_clause_logic_unsat_sink(
                    unit_id, theory, sink_specs[unit_id], seed=seed_val
                )
        else:
            unsat_sink_specs[unit_id] = copy.deepcopy(sink_specs[unit_id])
    return unsat_sink_specs


def _unit_sat_map(formal_records: dict[str, dict]) -> dict[str, bool]:
    """Extract per-unit SAT boolean from formal_records across all Core Suite theories."""
    result: dict[str, bool] = {}
    for uid, rec in formal_records.items():
        if "sat" in rec:
            result[uid] = bool(rec["sat"])
        elif "is_dag" in rec:
            result[uid] = bool(rec["is_dag"])
        else:
            result[uid] = rec.get("unsat_certificate") is None
    return result


def _select_targets_from_bounds(
    skeleton: dict,
    bounds: dict[str, tuple[int | None, int | None]],
    source_unit_ids: set[str],
) -> dict[str, int]:
    """Select integer calibration targets from (lower, upper) backward bounds."""
    unsat_target_unit = skeleton.get("unsat_target_unit")
    unsat_pattern = skeleton.get("unsat_pattern")
    targets: dict[str, int] = {}
    for uid, (lo, hi) in bounds.items():
        if (
            lo is not None
            and hi is not None
            and unsat_target_unit is not None
            and unsat_pattern != "sink_local"
            and uid in source_unit_ids
        ):
            branch_scale = _get_source_edge_scale(
                skeleton, uid, target_unit=unsat_target_unit
            )
            targets[uid] = hi if branch_scale < 0 else lo
        elif lo is not None:
            targets[uid] = lo
        elif hi is not None:
            targets[uid] = hi
    return targets


def _verify_unsat_core_isolation(
    skeleton: dict,
    source_unit_ids: set[str],
    unsat_formal_records: dict[str, dict],
) -> None:
    """Enforce non-empty UNSAT core, TC4 single-target match, and upstream-induced source SAT."""
    unsat_map = _unit_sat_map(unsat_formal_records)
    unsat_units = {u for u, ok in unsat_map.items() if not ok}
    if not unsat_units:
        raise RuntimeError("UNSAT twin produced zero UNSAT units")
    unsat_target_unit = skeleton.get("unsat_target_unit")
    if unsat_target_unit is not None and unsat_units != {unsat_target_unit}:
        raise RuntimeError(
            f"TC4 violation: expected UNSAT core {{{unsat_target_unit!r}}}, got {sorted(unsat_units)}"
        )
    if unsat_target_unit is None and len(unsat_units) != 1:
        raise RuntimeError(
            f"TC4 violation: expected single UNSAT core, got {sorted(unsat_units)}"
        )
    if skeleton.get("unsat_pattern") == "upstream_induced":
        unsat_sources = [u for u in sorted(source_unit_ids) if not unsat_map[u]]
        if unsat_sources:
            raise RuntimeError(
                f"Upstream-induced UNSAT violation: upstream source(s) {unsat_sources} became UNSAT"
            )


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def _solve_pre_pass_units(
    edges: list[dict],
    incoming: dict[str, list[dict]],
    pre_specs: dict[str, dict],
    unit_ids: list[str],
) -> dict[str, dict]:
    """Solve pre-pass units in topological order, injecting resolved upstream records."""
    dag_order = MacroDAG.from_edge_list(edges, {uid: {} for uid in unit_ids})
    pre_records: dict[str, dict] = {}
    for uid in nx.topological_sort(dag_order._graph):
        if uid not in pre_specs:
            continue
        spec = copy.deepcopy(pre_specs[uid])
        for edge in incoming[uid]:
            src = _unit_id_from_slug(edge["from"])
            if src not in pre_records:
                continue
            contract = _build_edge_contract(edge)
            if contract is not None:
                spec = inject(pre_records[src], contract, spec)
        theory_cls = INTERLOCK_REGISTRY[_bare_type_from_unit_id(uid)]["class"]
        result = theory_cls().solve(spec)
        if result.formal_record is None:
            raise RuntimeError(f"pre-pass unit {uid!r} returned no formal_record")
        pre_records[uid] = result.formal_record
    return pre_records


def _project_stub_specs(
    units: dict[str, dict],
    incoming: dict[str, list[dict]],
    sink_unit_ids: set[str],
    sink_specs: dict[str, dict],
    pre_specs: dict[str, dict],
    pre_records: dict[str, dict],
) -> dict[str, dict]:
    """Build stub specs with incoming ENTITY_SET subsets projected before backward sweep."""
    projected: dict[str, dict] = {}
    for uid in units:
        base = (
            copy.deepcopy(sink_specs[uid])
            if uid in sink_unit_ids
            else copy.deepcopy(pre_specs.get(uid, {}))
        )
        if base:
            for edge in incoming[uid]:
                if not _is_entity_set_edge(edge):
                    continue
                src = _unit_id_from_slug(edge["from"])
                if src not in pre_records:
                    continue
                contract = _build_edge_contract(edge)
                if contract is not None:
                    base = inject(pre_records[src], contract, base)
        projected[uid] = base
    return projected


def _resolve_entity_set_pre_pass(
    skeleton: dict,
    edges: list[dict],
    sink_unit_ids: set[str],
    sink_specs: dict[str, dict],
    next_seed: Callable[[], int | None],
    *,
    check_nontriviality: bool = False,
) -> tuple[dict[str, dict], dict[str, dict]]:
    """Pre-solve non-sink ENTITY_SET suppliers and return (pre_specs, projected_stub_specs)."""
    if not any(_is_entity_set_edge(e) for e in edges):
        stub = {
            uid: (sink_specs[uid] if uid in sink_unit_ids else {})
            for uid in skeleton["units"]
        }
        return {}, stub

    outgoing: dict[str, list[dict]] = {uid: [] for uid in skeleton["units"]}
    incoming: dict[str, list[dict]] = {uid: [] for uid in skeleton["units"]}
    for edge in edges:
        outgoing[_unit_id_from_slug(edge["from"])].append(edge)
        incoming[_unit_id_from_slug(edge["to"])].append(edge)

    pre_specs: dict[str, dict] = {}
    for uid, unit_info in skeleton["units"].items():
        if uid in sink_unit_ids:
            continue
        if "fixed_spec" in unit_info:
            pre_specs[uid] = copy.deepcopy(unit_info["fixed_spec"])
        elif outgoing[uid] and all(_is_entity_set_edge(e) for e in outgoing[uid]):
            call_params = _with_scalar_synth_kwargs(
                _get_theory_from_unit_id(uid),
                unit_info["synthesizer_params"],
                check_nontriviality=check_nontriviality,
            )
            pre_specs[uid] = _synthesize_unit(
                uid, call_params, seed=next_seed()
            )

    pre_records = _solve_pre_pass_units(
        edges, incoming, pre_specs, list(skeleton["units"].keys())
    )
    projected_stub = _project_stub_specs(
        skeleton["units"], incoming, sink_unit_ids, sink_specs, pre_specs, pre_records
    )
    return pre_specs, projected_stub


def _collect_supergraph_unit_specs(
    full_unit_specs: dict[str, dict],
    edges: list[dict],
) -> dict[str, dict]:
    """Return stripped pre-projection specs for units targeted by ENTITY_SET edges."""
    target_ids = {
        _unit_id_from_slug(edge["to"])
        for edge in edges
        if _is_entity_set_edge(edge)
    }
    return {
        uid: _strip_certified_fields(
            copy.deepcopy(full_unit_specs[uid]), _get_theory_from_unit_id(uid)
        )
        for uid in sorted(target_ids)
        if uid in full_unit_specs
    }


def _parse_int_range(raw: str, flag_name: str) -> tuple[int, int]:
    """Parse a 'MIN,MAX' CLI range string into a validated integer pair."""
    parts = [part.strip() for part in raw.split(",")]
    if len(parts) != 2 or not parts[0] or not parts[1]:
        raise ValueError(f"{flag_name} must be 'MIN,MAX', got {raw!r}")
    try:
        lo = int(parts[0])
        hi = int(parts[1])
    except ValueError as exc:
        raise ValueError(f"{flag_name} must contain integer bounds, got {raw!r}") from exc
    if lo > hi:
        raise ValueError(f"{flag_name} requires MIN <= MAX, got {lo} > {hi}")
    return lo, hi


def _validate_range_arg(
    val: tuple[int, int] | None,
    flag_name: str,
    *,
    min_bound: int,
) -> tuple[int, int] | None:
    """Validate an optional (min, max) integer range tuple."""
    if val is None:
        return None
    if not isinstance(val, tuple) or len(val) != 2:
        raise ValueError(f"{flag_name} must be a 2-tuple (MIN, MAX), got {val!r}")
    lo, hi = val
    if isinstance(lo, bool) or not isinstance(lo, int):
        raise TypeError(f"{flag_name}[0] must be int, got {type(lo).__name__}")
    if isinstance(hi, bool) or not isinstance(hi, int):
        raise TypeError(f"{flag_name}[1] must be int, got {type(hi).__name__}")
    if lo > hi:
        raise ValueError(f"{flag_name} requires MIN <= MAX, got {lo} > {hi}")
    if lo < min_bound:
        raise ValueError(f"{flag_name} minimum must be >= {min_bound}, got {lo}")
    return lo, hi


def _resolve_output_dir(
    output_dir: str | Path | None,
    mode: str,
) -> Path:
    """Resolve output directory based on explicit override or synthesis mode."""
    if output_dir is None:
        subdir = "macro_dag_training" if mode == "training" else "macro_dag"
        return output_root() / "generated" / subdir
    if isinstance(output_dir, Path):
        return output_dir
    if isinstance(output_dir, str) and output_dir.strip():
        return Path(output_dir)
    raise ValueError(
        f"output_dir must be a non-empty str or Path, got {output_dir!r}"
    )


def _resolve_curriculum_config(
    skeleton: dict,
    sink_unit_ids: set[str],
    *,
    mode: str,
    slack: int | None,
    deficit: int | None,
    slack_range: tuple[int, int] | None,
    deficit_range: tuple[int, int] | None,
    seed: int | None,
) -> tuple[bool, dict[str, int], dict[str, int], str | None]:
    """Validate mode/slack/deficit args and resolve per-sink training curriculum."""
    if mode not in ("benchmark", "training"):
        raise ValueError(f"mode must be 'benchmark' or 'training', got {mode!r}")
    if slack is not None and (isinstance(slack, bool) or not isinstance(slack, int)):
        raise TypeError(f"slack must be int or None, got {type(slack).__name__}")
    if deficit is not None and (isinstance(deficit, bool) or not isinstance(deficit, int)):
        raise TypeError(f"deficit must be int or None, got {type(deficit).__name__}")
    if slack is not None and slack_range is not None:
        raise ValueError("slack and slack_range are mutually exclusive")
    if deficit is not None and deficit_range is not None:
        raise ValueError("deficit and deficit_range are mutually exclusive")
    checked_slack_range = _validate_range_arg(slack_range, "slack_range", min_bound=0)
    checked_deficit_range = _validate_range_arg(
        deficit_range, "deficit_range", min_bound=1
    )

    if mode == "benchmark":
        if slack not in (None, 0) or checked_slack_range is not None:
            raise ValueError("non-zero slack requires mode='training'")
        if deficit not in (None, 1) or checked_deficit_range is not None:
            raise ValueError("deficit != 1 requires mode='training'")
        return False, {}, {}, skeleton.get("unsat_target_unit")

    if slack is not None and slack < 0:
        raise ValueError(f"slack must be >= 0, got {slack}")
    if deficit is not None and deficit < 1:
        raise ValueError(f"deficit must be >= 1, got {deficit}")

    scalar_sinks = sorted(
        uid
        for uid in sink_unit_ids
        if _get_theory_from_unit_id(uid) in _SCALAR_THEORIES
        and any(
            not _is_entity_set_edge(e) and _unit_id_from_slug(e["to"]) == uid
            for e in skeleton["edges"]
        )
    )
    curriculum_rng = random.Random(None if seed is None else seed ^ 0x5EED_C0DE)

    if slack is not None:
        sink_slack = {uid: slack for uid in scalar_sinks}
    elif checked_slack_range is not None:
        lo_s, hi_s = checked_slack_range
        sink_slack = {uid: curriculum_rng.randint(lo_s, hi_s) for uid in scalar_sinks}
    else:
        sink_slack = {uid: 0 for uid in scalar_sinks}

    target_uid = skeleton.get("unsat_target_unit")
    if target_uid is None:
        target_uid = scalar_sinks[0] if len(scalar_sinks) == 1 else sorted(sink_unit_ids)[0]

    if deficit is not None:
        target_deficit = deficit
    elif checked_deficit_range is not None:
        lo_d, hi_d = checked_deficit_range
        target_deficit = curriculum_rng.randint(lo_d, hi_d)
    else:
        target_deficit = 1

    return True, sink_slack, {target_uid: target_deficit}, target_uid


def _validate_no_non_passive_t12_training(
    skeleton: dict,
    sink_unit_ids: set[str],
    source_unit_ids: set[str],
    sink_slack: dict[str, int],
) -> None:
    """Reject positive training slack downstream of scalar-emitting T1.2 intermediates."""
    positive_sinks = {uid for uid, val in sink_slack.items() if val > 0}
    if not positive_sinks:
        return
    edges = skeleton["edges"]
    for uid in sorted(skeleton["units"]):
        if uid in sink_unit_ids or uid in source_unit_ids:
            continue
        if _get_theory_from_unit_id(uid) != "pair_exclusion":
            continue
        emits_scalar = any(
            not _is_entity_set_edge(e) and _unit_id_from_slug(e["from"]) == uid
            for e in edges
        )
        if emits_scalar and (_reachable_from(edges, uid) & positive_sinks):
            raise ValueError(
                f"Training mode with positive sink slack rejects non-passive "
                f"T1.2 intermediate {uid!r}"
            )


def _pin_sink_threshold_params(
    theory: str,
    params: dict,
    k_star: int | float,
) -> dict:
    """Pin target threshold parameters when re-synthesizing a sink for Gate 4 headroom."""
    pinned = dict(params)
    k_int = int(round(k_star)) if isinstance(k_star, float) else int(k_star)
    if theory in ("bipartite_vertex_cover", "pair_exclusion"):
        pinned["target_tau"] = k_int
    elif theory == "weighted_exclusion":
        pinned["target_cut_weight"] = float(k_star)
    elif theory == "parallel_workflow_cover":
        pinned["target_antichain_size"] = k_int
        pinned["n"] = max(int(pinned.get("n", 0)), k_int)
    elif theory == "critical_path_scheduling":
        pinned["target_critical_path_min"] = k_int
        pinned["target_critical_path_max"] = k_int
    return pinned


def _ensure_sink_nontrivial_headroom(
    skeleton: dict,
    sink_unit_ids: set[str],
    sink_specs: dict[str, dict],
    source_specs: dict[str, dict],
    intermediate_specs: dict[str, dict],
    materialized_unit_specs: dict[str, dict],
    formal_records: dict[str, dict],
    *,
    sink_deficit: dict[str, int],
    unsat_pattern: str | None,
    next_seed: Callable[[], int | None],
) -> tuple[dict[str, dict], dict[str, dict], dict[str, dict], dict[str, dict]]:
    """Re-synthesize any non-fixed scalar sink whose injected SAT bound hits U_triv."""
    edges = skeleton["edges"]
    entity_set_targets = {
        _unit_id_from_slug(e["to"]) for e in edges if _is_entity_set_edge(e)
    }
    scalar_in_port: dict[str, str] = {}
    for edge in edges:
        if not _is_entity_set_edge(edge):
            dst = _unit_id_from_slug(edge["to"])
            port = _port_from_slug(edge["to"])
            if port is not None and dst not in scalar_in_port:
                scalar_in_port[dst] = port

    upgraded = False
    new_sinks = dict(sink_specs)
    for uid in sorted(sink_unit_ids):
        unit_info = skeleton["units"][uid]
        if "fixed_spec" in unit_info or uid in entity_set_targets:
            continue
        in_port = scalar_in_port.get(uid)
        if in_port is None:
            continue
        theory_name = _get_theory_from_unit_id(uid)
        th = load_theory(theory_name)
        if not th.has_scalar_bound():
            continue
        mat_spec = materialized_unit_specs[uid]
        bound = th.scalar_bound(mat_spec)
        if bound < th.trivial_sat_bound(mat_spec):
            continue
        k_star = _extract_unit_threshold(uid, mat_spec, in_port)
        if k_star is None:
            continue
        needed_slack = max(0, int(math.ceil(bound - k_star)))
        d_val = sink_deficit.get(uid, 1) if unsat_pattern != "sink_local" else 1
        pinned = _pin_sink_threshold_params(
            theory_name, unit_info["synthesizer_params"], k_star
        )
        params = _with_scalar_synth_kwargs(
            theory_name,
            pinned,
            slack=needed_slack,
            deficit=d_val,
            check_nontriviality=True,
        )
        new_sinks[uid] = _synthesize_unit(uid, params, seed=next_seed())
        upgraded = True

    if not upgraded:
        return sink_specs, {
            **sink_specs,
            **source_specs,
            **intermediate_specs,
        }, formal_records, materialized_unit_specs

    full_unit_specs: dict[str, dict] = {
        **new_sinks,
        **source_specs,
        **intermediate_specs,
    }
    new_records = MacroDAG.from_edge_list(edges, full_unit_specs).run()
    sat_map = _unit_sat_map(new_records)
    if not all(sat_map.values()):
        failed_sat = [u for u, ok in sorted(sat_map.items()) if not ok]
        raise RuntimeError(f"SAT twin synthesis failed on unit(s): {failed_sat}")
    new_mat = _materialize_unit_specs(full_unit_specs, edges, new_records)
    return new_sinks, full_unit_specs, new_records, new_mat


def _verify_training_slack_and_deficit(
    sink_slack: dict[str, int],
    sink_deficit: dict[str, int],
    unit_thresholds: dict[str, int | float],
    sat_materialized: dict[str, dict],
    unsat_materialized: dict[str, dict],
    *,
    unsat_pattern: str | None,
) -> None:
    """Confirm realized SAT slack and UNSAT deficit meet requested curriculum targets."""
    for uid, req_slack in sink_slack.items():
        if req_slack <= 0 or uid not in unit_thresholds:
            continue
        th = load_theory(_get_theory_from_unit_id(uid))
        if not th.has_scalar_bound():
            continue
        bound = th.scalar_bound(sat_materialized[uid])
        if bound < unit_thresholds[uid] + req_slack:
            raise ValueError(
                f"Training slack {req_slack} on sink {uid!r} not achieved "
                f"(bound={bound}, threshold={unit_thresholds[uid]})"
            )
    if unsat_pattern == "sink_local":
        return
    for uid, req_def in sink_deficit.items():
        if req_def <= 1 or uid not in unit_thresholds:
            continue
        th = load_theory(_get_theory_from_unit_id(uid))
        if not th.has_scalar_bound():
            continue
        bound_unsat = th.scalar_bound(unsat_materialized[uid])
        if bound_unsat > unit_thresholds[uid] - req_def:
            raise ValueError(
                f"Training deficit {req_def} on unit {uid!r} not achieved "
                f"(unsat_bound={bound_unsat}, threshold={unit_thresholds[uid]})"
            )


def _verify_dag_nontriviality(
    unit_specs: dict[str, dict],
    formal_records: dict[str, dict],
) -> None:
    """Verify Gate 4a/4b cliffs across all scalar-bounded units in a synthesized DAG."""
    sat_map = _unit_sat_map(formal_records)
    for uid in sorted(unit_specs):
        spec = unit_specs[uid]
        theory_name = str(spec["theory"])
        th = load_theory(theory_name)
        if not th.has_scalar_bound():
            continue
        bound = th.scalar_bound(spec)
        if sat_map[uid]:
            u_triv = th.trivial_sat_bound(spec)
            if not (bound < u_triv):
                raise RuntimeError(
                    f"Gate 4a failed on {uid!r}: scalar_bound={bound} >= U_triv={u_triv}"
                )
        else:
            l_triv = th.trivial_unsat_bound(spec)
            if bound < l_triv:
                raise RuntimeError(
                    f"Gate 4b failed on {uid!r}: scalar_bound={bound} < L_triv={l_triv}"
                )


def _build_dag_spec_doc(
    *,
    sat: bool,
    twin_path: str,
    edges: list[dict],
    unit_specs: dict[str, dict],
    formal_records: dict[str, dict],
    supergraph_specs: dict[str, dict],
    curriculum_metadata: dict | None,
) -> dict:
    """Build output MacroDAG JSON dictionary, omitting optional metadata in benchmark mode."""
    doc: dict = {
        "format": "macro_dag",
        "sat": sat,
        "twin_path": twin_path,
        "edges": edges,
        "unit_specs": unit_specs,
        "formal_records": formal_records,
    }
    if supergraph_specs:
        doc["supergraph_unit_specs"] = supergraph_specs
    if curriculum_metadata is not None:
        doc["curriculum_metadata"] = curriculum_metadata
    return doc


def synthesize_dag(
    skeleton_path: str,
    name: str,
    seed: int | None = None,
    output_dir: str | Path | None = None,
    *,
    mode: str = "benchmark",
    slack: int | None = None,
    deficit: int | None = None,
    slack_range: tuple[int, int] | None = None,
    deficit_range: tuple[int, int] | None = None,
    check_nontriviality: bool = False,
) -> tuple[str, str]:
    """Synthesize a SAT+UNSAT MacroDAG twin pair from a skeleton JSON file.

    Returns (sat_path, unsat_path) as absolute path strings.
    """
    if not isinstance(check_nontriviality, bool):
        raise TypeError(
            f"check_nontriviality must be bool, got {type(check_nontriviality).__name__}"
        )
    out_dir = _resolve_output_dir(output_dir, mode)

    skeleton = json.loads(resolve_data_file(skeleton_path).read_text())
    _validate_skeleton(skeleton)

    edges = skeleton["edges"]
    # Fixed ENTITY_SET consumers use authored vertex IDs. Preserve the unique
    # cover's canonical prefix only for these linked suppliers; standalone
    # synthesis keeps partition-neutral randomized IDs.
    for edge in edges:
        if not _is_entity_set_edge(edge):
            continue
        source = _unit_id_from_slug(edge["from"])
        target = _unit_id_from_slug(edge["to"])
        if (_get_theory_from_unit_id(source) == "bipartite_vertex_cover"
                and "fixed_spec" in skeleton["units"][target]):
            params = skeleton["units"][source].get("synthesizer_params", {})
            if params.get("unique_cover"):
                params["preserve_cover_ids"] = True
    sink_unit_ids, raw_source_unit_ids = _determine_unit_topology(skeleton)
    # Isolated units (in-degree=0, out-degree=0) are synthesized once as terminal sinks.
    source_unit_ids = raw_source_unit_ids - sink_unit_ids
    is_training, sink_slack, sink_deficit, target_uid = _resolve_curriculum_config(
        skeleton,
        sink_unit_ids,
        mode=mode,
        slack=slack,
        deficit=deficit,
        slack_range=slack_range,
        deficit_range=deficit_range,
        seed=seed,
    )
    if is_training:
        _validate_no_non_passive_t12_training(
            skeleton, sink_unit_ids, source_unit_ids, sink_slack
        )

    # Derive child seeds so each synthesizer call is independently seeded.
    rng = random.Random(seed)

    def _next_seed() -> int | None:
        if seed is None:
            return None
        return rng.randint(0, 2**32)

    unsat_pattern = skeleton.get("unsat_pattern")
    paired_unsat_sinks: dict[str, dict] = {}
    # Step 1: Synthesise terminal sink units (out-degree = 0)
    sink_specs = _synthesize_sinks(
        skeleton,
        sink_unit_ids,
        _next_seed,
        sink_slack=sink_slack if is_training else None,
        sink_deficit=sink_deficit if is_training else None,
        unsat_pattern=unsat_pattern,
        check_nontriviality=check_nontriviality,
        paired_unsat_sinks=paired_unsat_sinks,
    )

    # Step 2: Pre-resolve ENTITY_SET suppliers (if any) & build projected MacroDAG stub
    pre_specs, stub_unit_specs = _resolve_entity_set_pre_pass(
        skeleton,
        edges,
        sink_unit_ids,
        sink_specs,
        _next_seed,
        check_nontriviality=check_nontriviality,
    )
    dag_stub = MacroDAG.from_edge_list(edges, stub_unit_specs)

    # Step 3: Compute required out-port targets for sources and intermediates
    bounds = dag_stub.backward_bounds(
        include_intermediates=True,
        sink_slack=sink_slack if is_training else None,
    )
    targets = _select_targets_from_bounds(skeleton, bounds, source_unit_ids)

    # Step 4: Synthesise source units (in-degree = 0)
    source_specs, source_targets = _synthesize_sources(
        skeleton,
        source_unit_ids,
        targets,
        _next_seed,
        pre_specs=pre_specs,
        bounds=bounds,
        check_nontriviality=check_nontriviality,
    )

    # Step 4b & 5: Synthesise intermediate units and assemble full unit_specs
    intermediate_unit_ids = {
        uid
        for uid in skeleton["units"]
        if uid not in sink_unit_ids and uid not in source_unit_ids
    }
    intermediate_specs = _synthesize_intermediates(
        skeleton,
        intermediate_unit_ids,
        targets,
        _next_seed,
        pre_specs=pre_specs,
        sink_deficit=sink_deficit if is_training else None,
        unsat_pattern=unsat_pattern,
        check_nontriviality=check_nontriviality,
    )
    full_unit_specs: dict[str, dict] = {
        **sink_specs,
        **source_specs,
        **intermediate_specs,
    }

    # Step 6: Re-build MacroDAG with real unit_specs; run to certify
    dag = MacroDAG.from_edge_list(edges, full_unit_specs)
    formal_records = dag.run()
    sat_map = _unit_sat_map(formal_records)
    if not all(sat_map.values()):
        failed_sat = [u for u, ok in sorted(sat_map.items()) if not ok]
        raise RuntimeError(f"SAT twin synthesis failed on unit(s): {failed_sat}")

    # Step 7: Materialize downstream unit_specs (do not mutate full_unit_specs)
    materialized_unit_specs = _materialize_unit_specs(
        full_unit_specs, edges, formal_records
    )
    if check_nontriviality:
        sink_specs, full_unit_specs, formal_records, materialized_unit_specs = (
            _ensure_sink_nontrivial_headroom(
                skeleton,
                sink_unit_ids,
                sink_specs,
                source_specs,
                intermediate_specs,
                materialized_unit_specs,
                formal_records,
                sink_deficit=sink_deficit,
                unsat_pattern=unsat_pattern,
                next_seed=_next_seed,
            )
        )
    assert_unique_entity_set_witnesses(
        edges, materialized_unit_specs, context=f"{name}_sat"
    )

    curriculum_metadata: dict | None = None
    if is_training:
        curriculum_metadata = {
            "mode": "training",
            "sink_slack": {uid: sink_slack[uid] for uid in sorted(sink_slack)},
            "sink_deficit": {uid: sink_deficit[uid] for uid in sorted(sink_deficit)},
        }

    # Step 8: Prepare SAT spec file
    out_dir.mkdir(parents=True, exist_ok=True)
    supergraph_specs = _collect_supergraph_unit_specs(full_unit_specs, edges)
    sat_spec = _build_dag_spec_doc(
        sat=True,
        twin_path=f"{name}_unsat.json",
        edges=edges,
        unit_specs=materialized_unit_specs,
        formal_records=formal_records,
        supergraph_specs=supergraph_specs,
        curriculum_metadata=curriculum_metadata,
    )
    sat_path = out_dir / f"{name}_sat.json"

    # Step 9: Generate UNSAT twin
    use_sink_cal = is_training or check_nontriviality
    unit_thresholds = (
        _collect_unit_thresholds(skeleton, materialized_unit_specs)
        if use_sink_cal
        else {}
    )
    unsat_source_specs, unsat_edit_distances = _synthesize_unsat_sources(
        skeleton,
        source_unit_ids,
        source_specs,
        source_targets,
        _next_seed,
        unit_thresholds=unit_thresholds,
        sink_deficit=sink_deficit if is_training else None,
        target_uid=target_uid,
        use_sink_calibration=use_sink_cal,
        check_nontriviality=check_nontriviality,
    )
    unsat_sink_specs = _select_unsat_sinks(
        skeleton,
        sink_unit_ids,
        sink_specs,
        materialized_unit_specs=materialized_unit_specs,
        next_seed=_next_seed,
        sink_deficit=sink_deficit if is_training else None,
        check_nontriviality=check_nontriviality,
        paired_unsat_sinks=paired_unsat_sinks,
    )
    unsat_full_specs: dict[str, dict] = {
        **unsat_sink_specs,
        **unsat_source_specs,
        **intermediate_specs,
    }

    dag_unsat = MacroDAG.from_edge_list(edges, unsat_full_specs)
    unsat_formal_records = dag_unsat.run()
    _verify_unsat_core_isolation(skeleton, source_unit_ids, unsat_formal_records)

    # Record TC5 edit_distance in formal_records (informational, not a gate).
    for unit_id, delta in unsat_edit_distances.items():
        if unit_id in unsat_formal_records:
            unsat_formal_records[unit_id]["edit_distance"] = delta

    unsat_materialized = _materialize_unit_specs(
        unsat_full_specs, edges, unsat_formal_records
    )
    assert_unique_entity_set_witnesses(
        edges, unsat_materialized, context=f"{name}_unsat"
    )
    if is_training:
        _verify_training_slack_and_deficit(
            sink_slack,
            sink_deficit,
            unit_thresholds,
            materialized_unit_specs,
            unsat_materialized,
            unsat_pattern=unsat_pattern,
        )
    if check_nontriviality:
        _verify_dag_nontriviality(materialized_unit_specs, formal_records)
        _verify_dag_nontriviality(unsat_materialized, unsat_formal_records)

    unsat_supergraph_specs = _collect_supergraph_unit_specs(unsat_full_specs, edges)
    unsat_spec = _build_dag_spec_doc(
        sat=False,
        twin_path=f"{name}_sat.json",
        edges=edges,
        unit_specs=unsat_materialized,
        formal_records=unsat_formal_records,
        supergraph_specs=unsat_supergraph_specs,
        curriculum_metadata=curriculum_metadata,
    )
    unsat_path = out_dir / f"{name}_unsat.json"
    sat_path.write_text(json.dumps(sat_spec, indent=2, ensure_ascii=True), encoding="utf-8")
    unsat_path.write_text(json.dumps(unsat_spec, indent=2, ensure_ascii=True), encoding="utf-8")

    return str(sat_path), str(unsat_path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for MacroDAG twin synthesis."""
    parser = argparse.ArgumentParser(
        description=(
            "Synthesize a linked SAT+UNSAT MacroDAG twin pair from a skeleton JSON file. "
            "Run with PYTHONPATH=. from the project root."
        )
    )
    parser.add_argument(
        "skeleton_path",
        help="Path to the skeleton JSON file (e.g. configs/macro_dag/linear_min_t12_t22a.json).",
    )
    parser.add_argument(
        "--name",
        default=None,
        help=(
            "Output filename stem (default: skeleton filename stem). "
            "Writes {name}_sat.json and {name}_unsat.json."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="RNG seed for reproducibility. Derives independent sub-seeds per synthesizer call.",
    )
    parser.add_argument(
        "--mode",
        choices=("benchmark", "training"),
        default="benchmark",
        help="Synthesis mode: 'benchmark' (default, slack=0, deficit=1) or 'training'.",
    )
    parser.add_argument(
        "--slack",
        type=int,
        default=None,
        help="Fixed non-negative SAT sink slack (training mode only).",
    )
    parser.add_argument(
        "--deficit",
        type=int,
        default=None,
        help="Fixed positive UNSAT sink deficit (training mode only).",
    )
    parser.add_argument(
        "--slack-range",
        default=None,
        metavar="MIN,MAX",
        help="Inclusive SAT sink slack range MIN,MAX sampled per sink (training mode only).",
    )
    parser.add_argument(
        "--deficit-range",
        default=None,
        metavar="MIN,MAX",
        help="Inclusive UNSAT sink deficit range MIN,MAX sampled for target (training mode only).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory override (default: generated/macro_dag or generated/macro_dag_training).",
    )
    parser.add_argument(
        "--check-nontriviality",
        action="store_true",
        default=False,
        help="Enforce Gate 4 scalar non-triviality cliffs across all scalar-bounded units.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Emit structured JSON result or error envelope to stdout.",
    )
    return parser


def _parse_cli_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for MacroDAG twin synthesis."""
    return build_parser().parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for MacroDAG twin synthesis."""
    args, json_mode, code = parse_args_json_aware(build_parser(), argv)
    if args is None:
        return code

    name = args.name or Path(args.skeleton_path).stem
    try:
        slack_range_val = (
            _parse_int_range(args.slack_range, "--slack-range")
            if args.slack_range is not None
            else None
        )
        deficit_range_val = (
            _parse_int_range(args.deficit_range, "--deficit-range")
            if args.deficit_range is not None
            else None
        )
        sat_out, unsat_out = synthesize_dag(
            skeleton_path=args.skeleton_path,
            name=name,
            seed=args.seed,
            output_dir=args.output_dir,
            mode=args.mode,
            slack=args.slack,
            deficit=args.deficit,
            slack_range=slack_range_val,
            deficit_range=deficit_range_val,
            check_nontriviality=args.check_nontriviality,
        )
    except Exception as exc:
        if json_mode:
            return emit_synthesis_error(exc)
        raise

    if json_mode:
        emit_json({"ok": True, "sat": sat_out, "unsat": unsat_out})
    else:
        print(json.dumps({"sat": sat_out, "unsat": unsat_out}, indent=2))
        print(f"\n  SAT  -> {sat_out}", file=sys.stderr)
        print(f"  UNSAT-> {unsat_out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
