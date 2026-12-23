"""
Tests for INTERLOCK_REGISTRY (Macro-DAG slot registry).

Pins:
  - Exact set of implemented slug keys matches expectation.
  - Each entry carries class, ports_in, ports_out.
  - ports_in and ports_out are non-empty dicts (Step 6: promoted from frozenset
    to dict[str, {"type": type, "dim": Dimension | None}]).
  - Port naming casing invariant: in-ports are lowercase, out-ports are uppercase.
  - Specific port membership for each theory (spot-checks, not exhaustive).
  - Registry consistency invariant: port names match live theory_cls.required_fields()
    and out_port_keys() - no staleness between registry and solver.
  - Dimension annotations: each port dict carries "type" and "dim" keys.
  - Dimension spot-checks for active and latent interlock edges.
  - DIMENSION_COMPATIBILITY contains the active T1.2 -> T2.2a inject pair.
"""
import pytest

from theories.binary_clause_logic.solver import BinaryClauseLogicTheory
from theories.bipartite_vertex_cover.solver import BipartiteVertexCoverTheory
from theories.critical_path_scheduling.solver import CriticalPathTheory
from theories.dimensions import DIMENSION_COMPATIBILITY, Dimension
from theories.interlock_registry import INTERLOCK_REGISTRY
from theories.pair_exclusion.solver import PairExclusionTheory
from theories.parallel_workflow_cover.solver import ParallelWorkflowCoverTheory
from theories.step_precedence.solver import StepPrecedenceTheory
from theories.temporal_clause_logic.solver import TemporalClauseLogicTheory
from theories.weighted_exclusion.solver import WeightedExclusionTheory

_EXPECTED_SLUGS = {"T1.1", "T1.2", "T1.2b", "T2.1", "T2.2a", "T2.2b", "T3.1", "T3.2"}


def test_registry_contains_exact_implemented_slugs():
    assert set(INTERLOCK_REGISTRY) == _EXPECTED_SLUGS


@pytest.mark.parametrize("slug", sorted(INTERLOCK_REGISTRY.keys()))
def test_entry_has_required_keys(slug):
    entry = INTERLOCK_REGISTRY[slug]
    assert "class" in entry
    assert "ports_in" in entry
    assert "ports_out" in entry


@pytest.mark.parametrize("slug", sorted(INTERLOCK_REGISTRY.keys()))
def test_ports_are_non_empty_dicts(slug):
    entry = INTERLOCK_REGISTRY[slug]
    assert isinstance(entry["ports_in"], dict)
    assert isinstance(entry["ports_out"], dict)
    assert len(entry["ports_in"]) > 0
    assert len(entry["ports_out"]) > 0


@pytest.mark.parametrize("slug,cls", [
    ("T1.1",  BipartiteVertexCoverTheory),
    ("T1.2",  PairExclusionTheory),
    ("T1.2b", WeightedExclusionTheory),
    ("T2.1",  StepPrecedenceTheory),
    ("T2.2a", CriticalPathTheory),
    ("T2.2b", ParallelWorkflowCoverTheory),
    ("T3.1",  BinaryClauseLogicTheory),
    ("T3.2",  TemporalClauseLogicTheory),
])
def test_class_matches_solver(slug, cls):
    assert INTERLOCK_REGISTRY[slug]["class"] is cls


@pytest.mark.parametrize("slug", sorted(INTERLOCK_REGISTRY.keys()))
def test_port_naming_casing_invariant(slug):
    """
    Macro-DAG casing rule:
      - in-ports: snake_case (starts with lowercase [a-z])
      - out-ports: PascalCase / UpperSnakeCase (starts with uppercase [A-Z])
    """
    entry = INTERLOCK_REGISTRY[slug]
    for port in entry["ports_in"]:
        assert port[0].isalpha() and port[0].islower(), f"In-port '{port}' on {slug} must start with lowercase letter"
    for port in entry["ports_out"]:
        assert port[0].isalpha() and port[0].isupper(), f"Out-port '{port}' on {slug} must start with uppercase letter"


# -- Spot-check port membership (derived from class - no staleness ------------


def test_t12_ports_in_contains_capacity():
    assert "capacity" in INTERLOCK_REGISTRY["T1.2"]["ports_in"]


def test_t12_ports_out_contains_min_solution_steps():
    assert "Min_solution_steps" in INTERLOCK_REGISTRY["T1.2"]["ports_out"]


def test_t21_ports_in_contains_entities_and_dependencies():
    ports_in = INTERLOCK_REGISTRY["T2.1"]["ports_in"]
    assert "entities" in ports_in
    assert "dependencies" in ports_in


def test_t21_ports_out_contains_order_and_ordering_count():
    ports_out = INTERLOCK_REGISTRY["T2.1"]["ports_out"]
    assert "Order" in ports_out
    assert "Ordering_count" in ports_out


def test_t21_ports_out_contains_longest_path_hops():
    assert "Longest_path_hops" in INTERLOCK_REGISTRY["T2.1"]["ports_out"]


def test_t22a_ports_in_contains_deadline():
    assert "deadline" in INTERLOCK_REGISTRY["T2.2a"]["ports_in"]


def test_t22a_ports_out_contains_critical_path_length():
    assert "Critical_path_length" in INTERLOCK_REGISTRY["T2.2a"]["ports_out"]


# -- Registry invariant: port names match live solver methods --------------


@pytest.mark.parametrize("slug", sorted(INTERLOCK_REGISTRY.keys()))
def test_ports_match_live_solver_methods(slug):
    entry = INTERLOCK_REGISTRY[slug]
    inst = entry["class"]()
    assert frozenset(entry["ports_in"].keys()) == inst.required_fields()
    assert frozenset(entry["ports_out"].keys()) == inst.out_port_keys()


def test_t22b_ports_in_contains_workers():
    assert "workers" in INTERLOCK_REGISTRY["T2.2b"]["ports_in"]


def test_t22b_ports_out_contains_antichain_size():
    assert "Antichain_size" in INTERLOCK_REGISTRY["T2.2b"]["ports_out"]


def test_t31_ports_in_contains_propositions_and_clauses():
    ports_in = INTERLOCK_REGISTRY["T3.1"]["ports_in"]
    assert "propositions" in ports_in
    assert "clauses" in ports_in


def test_t31_ports_out_contains_model():
    assert "Model" in INTERLOCK_REGISTRY["T3.1"]["ports_out"]


def test_t31_ports_out_contains_true_count():
    assert "True_count" in INTERLOCK_REGISTRY["T3.1"]["ports_out"]


def test_t32_ports_in_contains_propositions_clauses_and_horizon():
    ports_in = INTERLOCK_REGISTRY["T3.2"]["ports_in"]
    assert "propositions" in ports_in
    assert "clauses" in ports_in
    assert "horizon" in ports_in


def test_t32_ports_out_contains_model_and_true_count():
    assert set(INTERLOCK_REGISTRY["T3.2"]["ports_out"]) == {"Model", "True_count"}


def test_t32_true_count_port_metadata():
    meta = INTERLOCK_REGISTRY["T3.2"]["ports_out"]["True_count"]
    assert meta["type"] is int
    assert meta["dim"] is Dimension.CARDINALITY
    assert meta["formal_record_key"] == "true_count"


def test_t32_model_and_horizon_dims_are_none():
    ports_out = INTERLOCK_REGISTRY["T3.2"]["ports_out"]
    ports_in = INTERLOCK_REGISTRY["T3.2"]["ports_in"]
    assert ports_out["Model"]["type"] is dict
    assert ports_out["Model"]["dim"] is None
    assert "formal_record_key" not in ports_out["Model"]
    assert ports_in["horizon"]["type"] is int
    assert ports_in["horizon"]["dim"] is None


# -- Port dict schema: each entry carries "type" and "dim" keys ---------------


@pytest.mark.parametrize("slug", sorted(INTERLOCK_REGISTRY.keys()))
def test_each_port_dict_has_type_and_dim_keys(slug):
    entry = INTERLOCK_REGISTRY[slug]
    for side in ("ports_in", "ports_out"):
        for port, meta in entry[side].items():
            assert "type" in meta, f"{slug}.{side}['{port}'] missing 'type'"
            assert "dim" in meta,  f"{slug}.{side}['{port}'] missing 'dim'"
            assert isinstance(meta["type"], type), (
                f"{slug}.{side}['{port}']['type'] = {meta['type']!r} is not a type"
            )


@pytest.mark.parametrize("slug", sorted(INTERLOCK_REGISTRY.keys()))
def test_dim_values_are_dimension_or_none(slug):
    entry = INTERLOCK_REGISTRY[slug]
    for side in ("ports_in", "ports_out"):
        for port, meta in entry[side].items():
            dim = meta["dim"]
            assert dim is None or isinstance(dim, Dimension), (
                f"{slug}.{side}['{port}'].dim = {dim!r} is not a Dimension or None"
            )


# -- Dimension spot-checks for active and latent interlock edges --------------


def test_t12_min_solution_steps_dim_is_step_count():
    assert INTERLOCK_REGISTRY["T1.2"]["ports_out"]["Min_solution_steps"]["dim"] is Dimension.STEP_COUNT


def test_t12_capacity_dim_is_spatial_capacity():
    assert INTERLOCK_REGISTRY["T1.2"]["ports_in"]["capacity"]["dim"] is Dimension.SPATIAL_CAPACITY


def test_t22a_deadline_dim_is_temporal_budget():
    assert INTERLOCK_REGISTRY["T2.2a"]["ports_in"]["deadline"]["dim"] is Dimension.TEMPORAL_BUDGET


def test_t22a_critical_path_length_dim_is_temporal_budget():
    assert INTERLOCK_REGISTRY["T2.2a"]["ports_out"]["Critical_path_length"]["dim"] is Dimension.TEMPORAL_BUDGET


def test_t22b_antichain_size_dim_is_cardinality():
    assert INTERLOCK_REGISTRY["T2.2b"]["ports_out"]["Antichain_size"]["dim"] is Dimension.CARDINALITY


def test_t22b_workers_dim_is_spatial_capacity():
    assert INTERLOCK_REGISTRY["T2.2b"]["ports_in"]["workers"]["dim"] is Dimension.SPATIAL_CAPACITY


def test_t21_entities_dim_is_entity_set():
    assert INTERLOCK_REGISTRY["T2.1"]["ports_in"]["entities"]["dim"] is Dimension.ENTITY_SET


def test_t21_longest_path_hops_dim_is_step_count():
    assert INTERLOCK_REGISTRY["T2.1"]["ports_out"]["Longest_path_hops"]["dim"] is Dimension.STEP_COUNT


def test_t21_order_dim_is_ordered_sequence():
    assert INTERLOCK_REGISTRY["T2.1"]["ports_out"]["Order"]["dim"] is Dimension.ORDERED_SEQUENCE


def test_t21_ordering_count_dim_is_multiplicity():
    assert INTERLOCK_REGISTRY["T2.1"]["ports_out"]["Ordering_count"]["dim"] is Dimension.MULTIPLICITY


def test_t12b_cut_weight_port_metadata():
    meta = INTERLOCK_REGISTRY["T1.2b"]["ports_out"]["Cut_weight"]
    assert meta["type"] is float
    assert meta["dim"] is Dimension.CARDINALITY
    assert "formal_record_key" not in meta


def test_t12b_budget_port_metadata():
    meta = INTERLOCK_REGISTRY["T1.2b"]["ports_in"]["budget"]
    assert meta["type"] is float
    assert meta["dim"] is Dimension.SPATIAL_CAPACITY


# -- DIMENSION_COMPATIBILITY covers the active T1.2 -> T2.2a inject edge ------


def test_dimension_compatibility_exact_size():
    """7 identity pairs + 3 cross-dimensional pairs = 10 total."""
    assert len(DIMENSION_COMPATIBILITY) == 10


def test_dimension_compatibility_contains_active_interlock_pair():
    """STEP_COUNT -> TEMPORAL_BUDGET: Min_solution_steps (T1.2) -> deadline (T2.2a)."""
    assert (Dimension.STEP_COUNT, Dimension.TEMPORAL_BUDGET) in DIMENSION_COMPATIBILITY


def test_dimension_compatibility_contains_cardinality_to_spatial():
    """CARDINALITY -> SPATIAL_CAPACITY: Antichain_size (T2.2b) -> capacity (T1.1, latent)."""
    assert (Dimension.CARDINALITY, Dimension.SPATIAL_CAPACITY) in DIMENSION_COMPATIBILITY


def test_dimension_compatibility_contains_ordered_sequence_to_entity_set():
    """ORDERED_SEQUENCE -> ENTITY_SET: completion order (T2.1.Order) -> task set (T2.1 entities)."""
    assert (Dimension.ORDERED_SEQUENCE, Dimension.ENTITY_SET) in DIMENSION_COMPATIBILITY


def test_dimension_compatibility_contains_identity_pairs_for_dimensioned_ports():
    """Seven dims excluding MULTIPLICITY (which has no permitted source role) each have an identity pair."""
    dimensioned_dims = [
        Dimension.STEP_COUNT, Dimension.TEMPORAL_BUDGET, Dimension.SPATIAL_CAPACITY,
        Dimension.CARDINALITY, Dimension.ENTITY_SET, Dimension.ORDERED_SEQUENCE,
        Dimension.STATE_ASSIGNMENT,
    ]
    for dim in dimensioned_dims:
        assert (dim, dim) in DIMENSION_COMPATIBILITY, f"Identity pair ({dim}, {dim}) missing"


def test_dimension_compatibility_multiplicity_is_not_a_source():
    """MULTIPLICITY has no valid role as either a source or a destination.

    Solution multiplicity (Shortest_path_count) carries no downstream causal role - it neither
    drives another unit nor is injected into as a parameter.
    """
    sources = {pair[0] for pair in DIMENSION_COMPATIBILITY}
    destinations = {pair[1] for pair in DIMENSION_COMPATIBILITY}
    assert Dimension.MULTIPLICITY not in sources
    assert Dimension.MULTIPLICITY not in destinations


# -- Registry linting: int out-port formal_record_key coverage -------------------

_EXPECTED_INT_PORT_KEYS: list[tuple[str, str, str]] = [
    # (slug, port_name, effective_formal_record_key)
    # Divergent: port_name differs from solver key; formal_record_key must be explicit.
    ("T1.1",  "Vertex_cover_size",       "tau"),
    ("T1.2",  "Min_solution_steps",    "L_min"),
    ("T1.2",  "Shortest_path_count",   "N_paths"),
    ("T2.1",  "Longest_path_hops",     "longest_path_hops"),
    ("T2.1",  "Ordering_count",        "N_ord"),
    ("T2.2a", "Critical_path_length",  "critical_path_length"),
    # Non-divergent: fallback (port_name) is the correct key; no explicit declaration needed.
    ("T2.2b", "Antichain_size",        "Antichain_size"),
    # Divergent: True_count (PascalCase port) maps to true_count (snake_case formal_record_key).
    ("T3.1",  "True_count",            "true_count"),
    ("T3.2",  "True_count",            "true_count"),
]


@pytest.mark.parametrize("slug,port,expected_frk", _EXPECTED_INT_PORT_KEYS)
def test_int_out_port_effective_key_is_pinned(slug: str, port: str, expected_frk: str) -> None:
    """Registry lint: pins the effective formal_record_key for every int out-port.

    Divergent ports (port_name != key) must declare formal_record_key explicitly;
    non-divergent ports must not (fallback == port_name is sufficient).
    Adding a new int port without updating this table fails the companion sweep test,
    forcing a deliberate decision on whether formal_record_key is required.
    """
    meta = INTERLOCK_REGISTRY[slug]["ports_out"][port]
    assert meta.get("type") is int, f"{slug}.{port} is no longer an int port"
    effective = meta.get("formal_record_key", port)
    assert effective == expected_frk, (
        f"{slug}.{port}: effective formal_record_key={effective!r}, expected {expected_frk!r}"
    )


def test_all_int_out_ports_are_in_pinned_table() -> None:
    """Registry lint: every int out-port in the live registry appears in the pin table.

    Catches new int ports added to the registry without a corresponding pin entry.
    When this fails: add the new port to _EXPECTED_INT_PORT_KEYS and decide whether
    formal_record_key must be declared (divergent port_name) or the fallback suffices.
    """
    pinned = {(slug, port) for slug, port, _ in _EXPECTED_INT_PORT_KEYS}
    for slug, entry in INTERLOCK_REGISTRY.items():
        for port_name, meta in entry["ports_out"].items():
            if meta.get("type") is int:
                assert (slug, port_name) in pinned, (
                    f"New int out-port {slug}.{port_name} is not in _EXPECTED_INT_PORT_KEYS. "
                    f"Determine if formal_record_key is required and add a pin entry."
                )


def test_int_out_port_no_redundant_formal_record_key_declaration() -> None:
    """Registry lint: if formal_record_key is declared on an int port, it must differ from port_name.

    A declaration where formal_record_key == port_name is redundant (the fallback produces
    the same result) and should be removed to keep the registry free of noise.
    """
    for slug, entry in INTERLOCK_REGISTRY.items():
        for port_name, meta in entry["ports_out"].items():
            if meta.get("type") is not int:
                continue
            frk = meta.get("formal_record_key")
            if frk is not None:
                assert frk != port_name, (
                    f"{slug}.ports_out['{port_name}']: formal_record_key={frk!r} "
                    f"equals port_name - declaration is redundant, remove it"
                )


# -- Registry invariant: formal_record_key must match live formal_record on SAT solve ----

_T1_1_SAT_SPEC = {
    "theory": "bipartite_vertex_cover",
    "vertices": ["u1", "u2", "v1", "v2"],
    "edges": [["u1", "v1"], ["u1", "v2"], ["u2", "v1"], ["u2", "v2"]],
    "k": 2,
}

_T1_2_SAT_SPEC = {
    "theory": "pair_exclusion",
    "objects": ["F", "W", "G", "C"],
    "escort": "F",
    "start": {"F": "L", "W": "L", "G": "L", "C": "L"},
    "goal":  {"F": "R", "W": "R", "G": "R", "C": "R"},
    "predation": [["W", "G"], ["G", "C"]],
    "capacity": 1,
}

_T1_2B_SAT_SPEC = {
    "theory": "weighted_exclusion",
    "entities": ["a", "b", "c", "d"],
    "conflicts": [["a", "c"], ["a", "d"], ["b", "c"], ["b", "d"]],
    "weights": {"a": 1, "b": 1, "c": 1, "d": 1},
    "budget": 2.0,
}

_T2_1_SAT_SPEC = {
    "theory": "step_precedence",
    "entities": ["A", "B", "C"],
    "dependencies": [["A", "B"], ["B", "C"]],
}

_T2_2a_SAT_SPEC = {
    "theory": "critical_path_scheduling",
    "entities": ["x", "y", "z"],
    "dependencies": [["x", "y"], ["y", "z"]],
    "durations": {"x": 1, "y": 1, "z": 1},
    "deadline": 3,
}

_T2_2b_SAT_SPEC = {
    "theory": "parallel_workflow_cover",
    "entities": ["a", "b", "c"],
    "dependencies": [["a", "b"], ["b", "c"]],
    "workers": 1,
}

_T3_1_SAT_SPEC = {
    "theory": "binary_clause_logic",
    "propositions": ["P", "Q"],
    "clauses": [
        {"type": "assertion", "lit": {"var": "P", "negated": False}},
        {"type": "assertion", "lit": {"var": "Q", "negated": False}},
    ],
}

_T3_2_SAT_SPEC = {
    "theory": "temporal_clause_logic",
    "propositions": ["a", "b"],
    "horizon": 1,
    "clauses": [
        {"type": "assertion", "lit": {"var": "a", "negated": False, "step": 0}},
        {
            "type": "implication",
            "ante": {"var": "a", "negated": False, "step": 0},
            "cons": {"var": "b", "negated": False, "step": 1},
        },
    ],
}


@pytest.mark.parametrize("slug,sat_spec", [
    ("T1.1",  _T1_1_SAT_SPEC),
    ("T1.2",  _T1_2_SAT_SPEC),
    ("T1.2b", _T1_2B_SAT_SPEC),
    ("T2.1",  _T2_1_SAT_SPEC),
    ("T2.2a", _T2_2a_SAT_SPEC),
    ("T2.2b", _T2_2b_SAT_SPEC),
    ("T3.1",  _T3_1_SAT_SPEC),
    ("T3.2",  _T3_2_SAT_SPEC),
])
def test_ports_out_formal_record_key_exists_in_sat_solve(slug, sat_spec):
    """Every effective formal_record_key in ports_out exists in a SAT formal_record.

    For ports with a declared formal_record_key, that key must be present.
    For ports without one, the port name itself is the key and must be present.
    This ensures MacroDAG.run() registry-driven resolution never hits a KeyError.
    """
    entry = INTERLOCK_REGISTRY[slug]
    inst = entry["class"]()
    result = inst.solve(sat_spec)
    assert result.sat, f"{slug} SAT spec did not produce a SAT result: {result.formal_record}"
    formal_record = result.formal_record
    for port_name, meta in entry["ports_out"].items():
        effective_key = meta.get("formal_record_key", port_name)
        assert effective_key in formal_record, (
            f"{slug}.ports_out['{port_name}']: effective key {effective_key!r} "
            f"not found in formal_record. formal_record keys: {sorted(formal_record.keys())}"
        )
