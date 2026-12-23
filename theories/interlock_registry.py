"""
Macro-DAG interlock registry: maps slug fragment -> {class, ports_in, ports_out}.

This is the programmatic counterpart to the Macro-DAG port schema in
docs/guides/macro_dag_guide.md. The orchestrator resolves each T{axis}.{level}
slug against this registry to validate interlock edges at compile time.

Naming note: the design spec calls this THEORY_REGISTRY. That name is already
taken by theories/registry.py (verifier dispatch table, keyed by snake_case
theory name -> verifier callable). This dict is named INTERLOCK_REGISTRY to
avoid collision. The orchestrator build must consistently use this name.

Structure per entry:
  "slug" -> {
      "class":     TheoryBase subclass (the solver class, not an instance)
      "ports_in":  dict[str, {"type": type, "dim": Dimension | None}]
      "ports_out": dict[str, {"type": type, "dim": Dimension | None}]
  }

Port keys follow the Macro-DAG casing rule: in-ports are snake_case (start
with lowercase); out-ports are PascalCase / UpperSnakeCase (start with
uppercase). Port names are the source of truth for inject edge routing.

dim is None for structured/complex ports (entity lists, edge lists, dicts)
that are not candidates for scalar inject edges. validate_inline_edge_list()
skips the dimension check when either port has dim=None (backwards-compatible
during the transition period). See docs/guides/macro_dag_guide.md.

Registry consistency invariant: port names must match the live solver's
required_fields() and out_port_keys(). tests/orchestration/test_interlock_registry.py
enforces this automatically. Type and dimension annotations are registry-declared
(the class has no mechanism to return them); this is the only intentional gap.
"""
from typing import Any

from theories.binary_clause_logic.solver import BinaryClauseLogicTheory
from theories.bipartite_vertex_cover.solver import BipartiteVertexCoverTheory
from theories.critical_path_scheduling.solver import CriticalPathTheory
from theories.dimensions import Dimension
from theories.pair_exclusion.solver import PairExclusionTheory
from theories.parallel_workflow_cover.solver import ParallelWorkflowCoverTheory
from theories.step_precedence.solver import StepPrecedenceTheory
from theories.temporal_clause_logic.solver import TemporalClauseLogicTheory
from theories.weighted_exclusion.solver import WeightedExclusionTheory

INTERLOCK_REGISTRY: dict[str, dict[str, Any]] = {
    "T1.1": {
        "class": BipartiteVertexCoverTheory,
        "ports_in": {
            "vertices": {"type": list,  "dim": None},
            "edges":    {"type": list,  "dim": None},
            "k":        {"type": int,   "dim": Dimension.SPATIAL_CAPACITY},
        },
        "ports_out": {
            "Vertex_cover_size": {"type": int,  "dim": Dimension.CARDINALITY,  "formal_record_key": "tau"},
            "Vertex_cover":      {"type": list, "dim": Dimension.ENTITY_SET},
            "Max_matching":      {"type": list, "dim": None},
        },
    },
    "T1.2": {
        "class": PairExclusionTheory,
        "ports_in": {
            "capacity":  {"type": int,  "dim": Dimension.SPATIAL_CAPACITY},
            "escort":    {"type": str,  "dim": None},
            "goal":      {"type": dict, "dim": Dimension.STATE_ASSIGNMENT},
            "objects":   {"type": list, "dim": Dimension.ENTITY_SET},
            "predation": {"type": list, "dim": None},
            "start":     {"type": dict, "dim": Dimension.STATE_ASSIGNMENT},
        },
        "ports_out": {
            "Min_solution_steps": {"type": int, "dim": Dimension.STEP_COUNT,     "formal_record_key": "L_min"},
            "Shortest_path_count": {"type": int, "dim": Dimension.MULTIPLICITY,  "formal_record_key": "N_paths"},
        },
    },
    "T1.2b": {
        "class": WeightedExclusionTheory,
        "ports_in": {
            "entities":  {"type": list,  "dim": None},
            "conflicts": {"type": list,  "dim": None},
            "weights":   {"type": dict,  "dim": None},
            "budget":    {"type": float, "dim": Dimension.SPATIAL_CAPACITY},
        },
        "ports_out": {
            # Omit formal_record_key: cut_weight is non-null on UNSAT,
            # whereas Cut_weight is None on UNSAT (preserving UpstreamUnsatError).
            "Cut_weight": {"type": float, "dim": Dimension.CARDINALITY},
        },
    },
    "T2.1": {
        "class": StepPrecedenceTheory,
        "ports_in": {
            "dependencies": {"type": list, "dim": None},
            "entities":     {"type": list, "dim": Dimension.ENTITY_SET},
        },
        "ports_out": {
            # formal_record_key: solver stores this under "longest_path_hops" (snake_case),
            # not "Longest_path_hops" (port name). MacroDAG.run() consults formal_record_key for inject resolution.
            "Longest_path_hops": {"type": int,  "dim": Dimension.STEP_COUNT,    "formal_record_key": "longest_path_hops"},
            "Ordering_count":    {"type": int,  "dim": Dimension.MULTIPLICITY,  "formal_record_key": "N_ord"},
            "Order": {"type": list, "dim": Dimension.ORDERED_SEQUENCE},
        },
    },
    "T2.2a": {
        "class": CriticalPathTheory,
        "ports_in": {
            "deadline":     {"type": int,  "dim": Dimension.TEMPORAL_BUDGET},
            "dependencies": {"type": list, "dim": None},
            "durations":    {"type": dict, "dim": None},
            "entities":     {"type": list, "dim": Dimension.ENTITY_SET},
        },
        "ports_out": {
            # formal_record_key: solver stores under "critical_path" (snake_case), not "Critical_path".
            "Critical_path":        {"type": list, "dim": Dimension.ORDERED_SEQUENCE, "formal_record_key": "critical_path"},
            # formal_record_key: solver stores under "critical_path_length" (all lowercase), not "Critical_path_length".
            "Critical_path_length": {"type": int,  "dim": Dimension.TEMPORAL_BUDGET, "formal_record_key": "critical_path_length"},
            "Order":                {"type": list, "dim": Dimension.ORDERED_SEQUENCE},
        },
    },
    "T2.2b": {
        "class": ParallelWorkflowCoverTheory,
        "ports_in": {
            "dependencies": {"type": list, "dim": None},
            "entities":     {"type": list, "dim": Dimension.ENTITY_SET},
            "workers":      {"type": int,  "dim": Dimension.SPATIAL_CAPACITY},
        },
        "ports_out": {
            "Antichain_members": {"type": list, "dim": Dimension.ENTITY_SET},
            "Antichain_size":    {"type": int,  "dim": Dimension.CARDINALITY},
            "Chain_cover":       {"type": list, "dim": None},
            "Order":             {"type": list, "dim": Dimension.ORDERED_SEQUENCE},
        },
    },
    "T3.1": {
        "class": BinaryClauseLogicTheory,
        "ports_in": {
            "propositions": {"type": list, "dim": None},
            "clauses":      {"type": list, "dim": None},
        },
        "ports_out": {
            "Model":      {"type": dict, "dim": None},
            "True_count": {"type": int,  "dim": Dimension.CARDINALITY, "formal_record_key": "true_count"},
        },
    },
    "T3.2": {
        "class": TemporalClauseLogicTheory,
        "ports_in": {
            "propositions": {"type": list, "dim": None},
            "clauses":      {"type": list, "dim": None},
            "horizon":      {"type": int,  "dim": None},
        },
        "ports_out": {
            "Model":      {"type": dict, "dim": None},
            "True_count": {"type": int,  "dim": Dimension.CARDINALITY, "formal_record_key": "true_count"},
        },
    },
}
