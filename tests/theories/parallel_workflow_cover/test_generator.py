"""
Integration tests for generators/parallel_workflow_cover/backward_synthesizer.py.

Verifies the generator round-trip: certified output validates against
CertifiedParallelWorkflowCoverSpec, fields are structurally correct, the UNSAT
twin solves UNSAT, and the gate chain passes.
"""

import random

import networkx as nx
import pytest

from generators.parallel_workflow_cover.backward_synthesizer import (
    _sample_varied_ends_dag,
    synthesize,
    synthesize_pair,
)
from theories.parallel_workflow_cover.solver import ParallelWorkflowCoverTheory
from theories.parallel_workflow_cover.spec_models import (
    CertifiedParallelWorkflowCoverSpec,
)
from verifiers.gates import run_gates

_THEORY = ParallelWorkflowCoverTheory()


# ---------------------------------------------------------------------------
# Round-trip: certified fields present and correct
# ---------------------------------------------------------------------------

def test_round_trip_returns_dict():
    certified = synthesize(n=3, seed=0)
    assert isinstance(certified, dict)


def test_round_trip_certified_fields_present():
    certified = synthesize(n=3, seed=0)
    for field in (
        "entities", "workers", "Antichain_size", "Antichain_members",
        "Chain_cover", "Order", "sat_certificate", "unsat_certificate", "sat",
    ):
        assert field in certified, f"missing field: {field}"


def test_round_trip_sat_certificate_structure():
    certified = synthesize(n=3, seed=0)
    sc = certified["sat_certificate"]
    assert isinstance(sc, dict)
    assert sc["type"] == "chain_cover"
    assert "cover" in sc


def test_round_trip_unsat_certificate_is_none():
    certified = synthesize(n=3, seed=0)
    assert certified["unsat_certificate"] is None


def test_round_trip_antichain_size_matches_members():
    certified = synthesize(n=3, seed=0)
    assert certified["Antichain_size"] == len(certified["Antichain_members"])


def test_round_trip_workers_equals_antichain_size():
    certified = synthesize(n=3, seed=0)
    assert certified["workers"] == certified["Antichain_size"]


def test_round_trip_chain_cover_partitions_entities():
    certified = synthesize(n=3, seed=0)
    entity_set = set(certified["entities"])
    covered: list[str] = []
    for chain in certified["Chain_cover"]:
        covered.extend(chain)
    assert set(covered) == entity_set
    assert len(covered) == len(certified["entities"])


def test_round_trip_chain_cover_length_equals_workers():
    certified = synthesize(n=3, seed=0)
    assert len(certified["Chain_cover"]) == certified["workers"]


def test_round_trip_ordering_covers_entity_set():
    certified = synthesize(n=3, seed=0)
    assert sorted(certified["Order"]) == sorted(certified["entities"])


def test_round_trip_ordering_satisfies_dependencies():
    certified = synthesize(n=3, seed=1)
    pos = {v: i for i, v in enumerate(certified["Order"])}
    for a, b in certified["dependencies"]:
        assert pos[a] < pos[b], f"dependency [{a!r}, {b!r}] violated in ordering"


# ---------------------------------------------------------------------------
# Pydantic certified model validation
# ---------------------------------------------------------------------------

def test_certified_model_validates():
    certified = synthesize(n=3, seed=0)
    CertifiedParallelWorkflowCoverSpec.model_validate(certified)


def test_certified_model_validates_larger_n():
    certified = synthesize(n=5, seed=7)
    CertifiedParallelWorkflowCoverSpec.model_validate(certified)


# ---------------------------------------------------------------------------
# UNSAT twin
# ---------------------------------------------------------------------------

def test_unsat_twin_workers():
    certified = synthesize(n=3, seed=0)
    twin = _THEORY.make_twin(certified)
    assert twin["workers"] == certified["Antichain_size"] - 1


def test_unsat_twin_is_unsat():
    certified = synthesize(n=3, seed=0)
    twin = _THEORY.make_twin(certified)
    result = _THEORY.solve(twin)
    assert result.sat is False


def test_unsat_twin_reason_budget_exceeded():
    certified = synthesize(n=3, seed=0)
    twin = _THEORY.make_twin(certified)
    result = _THEORY.solve(twin)
    assert result.sat is False
    assert result.formal_record["unsat_reason"] == "budget_exceeded"


def test_unsat_twin_antichain_members_agree():
    certified = synthesize(n=3, seed=0)
    twin = _THEORY.make_twin(certified)
    result = _THEORY.solve(twin)
    assert result.sat is False
    assert result.formal_record["Antichain_members"] == certified["Antichain_members"]


# ---------------------------------------------------------------------------
# Gate chain passes on certified output
# ---------------------------------------------------------------------------

def test_gate_chain_passes_on_certified_output():
    certified = synthesize(n=3, seed=0)
    result_sat = _THEORY.solve(certified)
    twin = _THEORY.make_twin(certified)
    result_unsat = _THEORY.solve(twin)
    gate_result = run_gates(certified, result_sat, result_unsat)
    assert gate_result.passed is True
    assert gate_result.gate is None


def test_gate_chain_passes_different_seed():
    certified = synthesize(n=3, seed=3)
    result_sat = _THEORY.solve(certified)
    twin = _THEORY.make_twin(certified)
    result_unsat = _THEORY.solve(twin)
    gate_result = run_gates(certified, result_sat, result_unsat)
    assert gate_result.passed is True


# ---------------------------------------------------------------------------
# Polarity guard regression
# ---------------------------------------------------------------------------

def test_polarity_guard_rejects_candidate_when_twin_returns_sat(monkeypatch):
    import generators.parallel_workflow_cover.backward_synthesizer as mod
    from theories.base import SolveResult

    real_solve = mod._THEORY.solve
    call_count = {"n": 0}

    def patched_solve(spec):
        call_count["n"] += 1
        if call_count["n"] <= 2:
            return real_solve(spec)
        return SolveResult(sat=True, formal_record={}, model={})

    monkeypatch.setattr(mod._THEORY, "solve", patched_solve)
    with pytest.raises(RuntimeError):
        synthesize(n=3, max_retries=1, seed=1)
    assert call_count["n"] >= 3, (
        "patched solve was called fewer than 3 times -- polarity guard code path not reached; "
        "seed=1,n=3 should produce alpha=2 on the first candidate"
    )


# ---------------------------------------------------------------------------
# Seeded reproducibility and RNG isolation
# ---------------------------------------------------------------------------

def test_seeded_reproducibility():
    spec1 = synthesize(n=3, seed=42)
    spec2 = synthesize(n=3, seed=42)
    assert spec1 == spec2


def test_does_not_mutate_global_rng():
    state_before = random.getstate()
    synthesize(n=3, seed=42)
    state_after = random.getstate()
    assert state_before == state_after


# ---------------------------------------------------------------------------
# Argument validation
# ---------------------------------------------------------------------------

def test_raises_on_n_zero():
    with pytest.raises(ValueError, match="n"):
        synthesize(n=0)


def test_raises_on_n_one():
    with pytest.raises(ValueError, match="n"):
        synthesize(n=1)


def test_raises_on_n_bool():
    with pytest.raises(TypeError, match="n"):
        synthesize(n=True)


def test_raises_on_n_float():
    with pytest.raises(TypeError, match="n"):
        synthesize(n=2.5)  # type: ignore[arg-type]  # intentional float in TypeError test


def test_raises_on_max_retries_zero():
    with pytest.raises(ValueError, match="max_retries"):
        synthesize(n=3, max_retries=0)


def test_raises_on_max_retries_bool():
    with pytest.raises(TypeError, match="max_retries"):
        synthesize(n=3, max_retries=True)


# ---------------------------------------------------------------------------
# Budget exhaustion
# ---------------------------------------------------------------------------

def test_budget_exhaustion_raises_runtime_error(monkeypatch):
    import generators.parallel_workflow_cover.backward_synthesizer as mod
    monkeypatch.setattr(mod, "prefilter", lambda spec: False)
    with pytest.raises(RuntimeError):
        synthesize(n=3, max_retries=5, seed=0)


# ---------------------------------------------------------------------------
# varied_ends sampling
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [2, 9, 10, 24])
def test_varied_ends_dag_is_acyclic_and_in_range(n):
    names = {f"task_{i}" for i in range(n)}
    for seed in range(40):
        deps = _sample_varied_ends_dag(n, random.Random(seed))
        graph = nx.DiGraph(deps)
        assert nx.is_directed_acyclic_graph(graph)
        assert set(graph) <= names
        assert len({tuple(d) for d in deps}) == len(deps)


def test_varied_ends_shares_entry_and_exit_tasks():
    shared = 0
    for seed in range(200):
        graph = nx.DiGraph(_sample_varied_ends_dag(20, random.Random(seed)))
        graph.add_nodes_from(f"task_{i}" for i in range(20))
        sources = sum(1 for _, d in graph.in_degree() if d == 0)
        sinks = sum(1 for _, d in graph.out_degree() if d == 0)
        shared += sources <= 3 and sinks <= 3
    assert 100 <= shared <= 170


@pytest.mark.parametrize("check_nontriviality", [True, False])
def test_varied_ends_pair_is_certified_twin(check_nontriviality):
    sat, unsat = synthesize_pair(
        n=18, seed=3, max_retries=3000, varied_ends=True,
        check_nontriviality=check_nontriviality,
    )
    assert _THEORY.solve(sat).sat is True
    assert _THEORY.solve(unsat).sat is False
    assert sat["dependencies"] == unsat["dependencies"]
    assert sat["workers"] == unsat["workers"] + 1


# ---------------------------------------------------------------------------
# randomize_trap_shape
# ---------------------------------------------------------------------------

def _randomized_pair(n, width, seed=0, **kwargs):
    return synthesize_pair(
        n=n, target_antichain_size=width, seed=seed, randomize_trap_shape=True, **kwargs
    )


@pytest.mark.parametrize("check_nontriviality", [True, False])
@pytest.mark.parametrize(
    ("n", "width", "slack", "deficit"),
    [(14, 3, 0, 1), (17, 7, 1, 2), (22, 4, 2, 2), (23, 8, 2, 1), (20, 6, 0, 4)],
)
def test_randomized_trap_pair_is_certified_twin(n, width, slack, deficit, check_nontriviality):
    sat, unsat = _randomized_pair(
        n, width, slack=slack, deficit=deficit, check_nontriviality=check_nontriviality
    )
    assert sat["entities"] == unsat["entities"] == [f"task_{i}" for i in range(n)]
    assert sat["dependencies"] == unsat["dependencies"]
    assert sat["Antichain_size"] == width
    assert (sat["workers"], unsat["workers"]) == (width + slack, width - deficit)
    assert _THEORY.solve(sat).sat is True
    assert _THEORY.solve(unsat).sat is False
    if check_nontriviality:
        assert _THEORY.trivial_sat_bound(sat) > sat["workers"]
        assert _THEORY.trivial_unsat_bound(unsat) <= unsat["workers"]
    reduced = nx.transitive_reduction(nx.DiGraph(sat["dependencies"]))
    assert {tuple(d) for d in sat["dependencies"]} == set(reduced.edges())


def test_randomized_trap_shape_does_not_follow_the_width():
    def mean_counts(width, **kwargs):
        totals = [0.0, 0.0, 0.0]
        for seed in range(8):
            sat, _ = synthesize_pair(
                n=20, target_antichain_size=width, seed=seed, check_nontriviality=True, **kwargs
            )
            graph = nx.DiGraph(sat["dependencies"])
            totals[0] += graph.number_of_edges() / 8
            totals[1] += max(max(d for _, d in graph.in_degree()),
                             max(d for _, d in graph.out_degree())) / 8
            totals[2] += max(map(len, nx.topological_generations(graph))) / 8
        return totals

    narrow, wide = (mean_counts(w, randomize_trap_shape=True) for w in (4, 8))
    assert abs(wide[0] - narrow[0]) <= 3
    assert wide[1] - narrow[1] <= 1.5
    assert wide[2] - narrow[2] <= 1.75
    # The plain trap gives its width away through both the degree and the widest level.
    assert mean_counts(8)[1:] == [8, 8]


def test_randomized_trap_is_deterministic():
    first, second = (_randomized_pair(18, 6, seed=5, slack=1) for _ in range(2))
    assert first == second
    assert first != _randomized_pair(18, 6, seed=6, slack=1)


def test_randomized_trap_rejects_impossible_requests():
    with pytest.raises(ValueError, match="requires target_antichain_size"):
        synthesize_pair(n=20, randomize_trap_shape=True)
    for ignored in ("varied_ends", "prefer_general_small"):
        with pytest.raises(ValueError, match="cannot be combined"):
            _randomized_pair(20, 4, **{ignored: True})
    with pytest.raises(ValueError, match="fits in n=11"):
        _randomized_pair(11, 4, slack=1)
    with pytest.raises(ValueError, match="fits in n=40"):
        _randomized_pair(40, 3, slack=2)
    with pytest.raises(ValueError, match="max_retries"):
        synthesize_pair(n=18, target_antichain_size=6, max_retries=0, randomize_trap_shape=True)


def test_randomized_trap_tight_instance_succeeds_and_honours_max_retries():
    for seed in (2, 3):
        sat, unsat = synthesize_pair(
            n=12,
            target_antichain_size=4,
            slack=1,
            deficit=2,
            check_nontriviality=True,
            randomize_trap_shape=True,
            seed=seed,
        )
        assert (sat["sat"], unsat["sat"], sat["Antichain_size"]) == (True, False, 4)
        assert len(sat["entities"]) == 12

