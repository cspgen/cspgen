"""
Tests for ThresholdProtocol (target_threshold() on metric-overlay theories).

Pins:
  - critical_path_scheduling: target_threshold("deadline") returns the cached
    critical path length after solve(); raises ValueError before solve().
  - critical_path_scheduling: returns structural threshold even when deadline < critical_path_length (metric UNSAT).
  - pair_exclusion: target_threshold("capacity") returns tau after solve(); raises before.
  - pair_exclusion: returns structural threshold even when capacity < tau (metric UNSAT).
  - parallel_workflow_cover: target_threshold("workers") returns antichain_size after solve(); raises before.
  - parallel_workflow_cover: returns structural threshold even when workers < antichain_size (metric UNSAT).
  - bipartite_vertex_cover: target_threshold("k") returns tau after solve(); raises before.
  - bipartite_vertex_cover: returns structural threshold even when k < tau (metric UNSAT).
  - weighted_exclusion: target_threshold("budget") returns cut_weight after solve(); raises before.
  - weighted_exclusion: returns structural threshold even when budget < cut_weight (metric UNSAT).
  - critical_path_scheduling: NotImplementedError for any in_port other than "deadline".
  - pair_exclusion: NotImplementedError for any in_port other than "capacity".
  - parallel_workflow_cover: NotImplementedError for any in_port other than "workers".
  - bipartite_vertex_cover: NotImplementedError for any in_port other than "k".
  - weighted_exclusion: NotImplementedError for any in_port other than "budget".
  - T2.1 (StepPrecedence): inherits NotImplementedError (no scalar threshold).
  - Structural UNSAT / non-bipartite error: cached value stays unset and prior cache is cleared;
    subsequent target_threshold raises ValueError.
"""
import pytest

from theories.base import SpecContractError
from theories.bipartite_vertex_cover.solver import BipartiteVertexCoverTheory
from theories.critical_path_scheduling.solver import CriticalPathTheory
from theories.pair_exclusion.solver import PairExclusionTheory
from theories.parallel_workflow_cover.solver import ParallelWorkflowCoverTheory
from theories.step_precedence.solver import StepPrecedenceTheory
from theories.weighted_exclusion.solver import WeightedExclusionTheory

_linear_chain_7_spec = {
    "theory": "critical_path_scheduling",
    "entities": ["a", "b", "c", "d", "e", "f", "g"],
    "dependencies": [["a", "b"], ["b", "c"], ["c", "d"], ["d", "e"], ["e", "f"], ["f", "g"]],
    "durations": {"a": 1, "b": 1, "c": 1, "d": 1, "e": 1, "f": 1, "g": 1},
    "deadline": 7,
}

_linear_chain_7_spec_metric_unsat = {
    "theory": "critical_path_scheduling",
    "entities": ["a", "b", "c", "d", "e", "f", "g"],
    "dependencies": [["a", "b"], ["b", "c"], ["c", "d"], ["d", "e"], ["e", "f"], ["f", "g"]],
    "durations": {"a": 1, "b": 1, "c": 1, "d": 1, "e": 1, "f": 1, "g": 1},
    "deadline": 5,  # deadline < critical_path_length=7 -> metric UNSAT
}

_WGC = {
    "theory": "pair_exclusion",
    "objects": ["F", "W", "G", "C"],
    "escort": "F",
    "start": {"F": "L", "W": "L", "G": "L", "C": "L"},
    "goal": {"F": "R", "W": "R", "G": "R", "C": "R"},
    "predation": [["W", "G"], ["G", "C"]],
    "capacity": 1,
}

_cyclic_dependency_spec = {
    "theory": "critical_path_scheduling",
    "entities": ["a", "b", "c"],
    "dependencies": [["a", "b"], ["b", "c"], ["c", "a"]],
    "durations": {"a": 1, "b": 1, "c": 1},
    "deadline": 10,
}

_parallel_workflow_cover_fan_in_spec = {
    "entities": ["A", "B", "C"],
    "dependencies": [["A", "C"], ["B", "C"]],
    "workers": 2,  # alpha(G) = 2 (antichain {A, B}) -> SAT
}

_parallel_workflow_cover_fan_in_spec_metric_unsat = {
    "entities": ["A", "B", "C"],
    "dependencies": [["A", "C"], ["B", "C"]],
    "workers": 1,  # workers < antichain_size=2 -> metric UNSAT
}

_cyclic_dependency_spec_parallel_workflow_cover = {
    "entities": ["A", "B", "C"],
    "dependencies": [["A", "C"], ["B", "C"], ["C", "A"]],  # C->A creates cycle
    "workers": 10,
}


# -- CriticalPathScheduling --------------------------------------------------


def test_critical_path_scheduling_target_threshold_raises_before_solve():
    t = CriticalPathTheory()
    with pytest.raises(ValueError, match=r"solve\(\)"):
        t.target_threshold("deadline")


def test_critical_path_scheduling_target_threshold_returns_critical_path_length_after_solve():
    t = CriticalPathTheory()
    result = t.solve(_linear_chain_7_spec)
    assert result.sat is True
    assert t.target_threshold("deadline") == 7


def test_critical_path_scheduling_target_threshold_available_on_metric_unsat():
    """Even if deadline < critical_path_length (metric UNSAT), the structural threshold critical_path_length=7 is still valid."""
    t = CriticalPathTheory()
    result = t.solve(_linear_chain_7_spec_metric_unsat)
    assert result.sat is False
    assert t.target_threshold("deadline") == 7


def test_critical_path_scheduling_target_threshold_unknown_port_raises():
    t = CriticalPathTheory()
    t.solve(_linear_chain_7_spec)
    with pytest.raises(NotImplementedError):
        t.target_threshold("entities")


def test_critical_path_scheduling_target_threshold_stays_unset_after_cycle_unsat():
    """Cyclic dependency makes critical_path_length structurally undefined; threshold stays unset."""
    t = CriticalPathTheory()
    result = t.solve(_cyclic_dependency_spec)
    assert result.sat is False
    with pytest.raises(ValueError, match=r"solve\(\)"):
        t.target_threshold("deadline")


def test_critical_path_scheduling_target_threshold_cleared_after_structural_unsat_following_sat_solve():
    """Cache reset: a prior SAT result must not bleed into a subsequent structural-UNSAT solve."""
    t = CriticalPathTheory()
    sat_result = t.solve(_linear_chain_7_spec)
    assert sat_result.sat is True
    assert t.target_threshold("deadline") == 7

    cycle_result = t.solve(_cyclic_dependency_spec)
    assert cycle_result.sat is False
    with pytest.raises(ValueError, match=r"solve\(\)"):
        t.target_threshold("deadline")


# -- PairExclusion -----------------------------------------------------------


def test_pair_exclusion_target_threshold_raises_before_solve():
    t = PairExclusionTheory()
    with pytest.raises(ValueError, match=r"solve\(\)"):
        t.target_threshold("capacity")


def test_pair_exclusion_target_threshold_returns_tau_after_solve():
    t = PairExclusionTheory()
    result = t.solve(_WGC)
    assert result.sat is True
    assert t.target_threshold("capacity") == 1  # WGC: tau(G) = 1


def test_pair_exclusion_target_threshold_available_on_metric_unsat(wgc_unsat_spec):
    """tau(G)=1 is a structural invariant of the conflict graph, accessible even when capacity=0."""
    t = PairExclusionTheory()
    result = t.solve(wgc_unsat_spec)
    assert result.sat is False
    assert t.target_threshold("capacity") == 1


def test_pair_exclusion_target_threshold_unknown_port_raises():
    t = PairExclusionTheory()
    t.solve(_WGC)
    with pytest.raises(NotImplementedError):
        t.target_threshold("L_min")


# -- T2.1 (no scalar threshold) ----------------------------------------------


def test_step_precedence_target_threshold_raises():
    t = StepPrecedenceTheory()
    with pytest.raises(NotImplementedError):
        t.target_threshold("entities")


def test_step_precedence_target_threshold_raises_after_solve():
    t = StepPrecedenceTheory()
    t.solve({"entities": ["A", "B"], "dependencies": [["A", "B"]]})
    with pytest.raises(NotImplementedError):
        t.target_threshold("entities")


# -- ParallelWorkflowCover ---------------------------------------------------


def test_parallel_workflow_cover_target_threshold_raises_before_solve():
    t = ParallelWorkflowCoverTheory()
    with pytest.raises(ValueError, match=r"solve\(\)"):
        t.target_threshold("workers")


def test_parallel_workflow_cover_target_threshold_returns_antichain_size_after_solve():
    t = ParallelWorkflowCoverTheory()
    result = t.solve(_parallel_workflow_cover_fan_in_spec)
    assert result.sat is True
    assert t.target_threshold("workers") == 2  # fan-in graph: alpha({A,B,C}, {A->C,B->C}) = 2


def test_parallel_workflow_cover_target_threshold_available_on_metric_unsat():
    """antichain_size=2 is set before the budget check; accessible even when workers < antichain_size."""
    t = ParallelWorkflowCoverTheory()
    result = t.solve(_parallel_workflow_cover_fan_in_spec_metric_unsat)
    assert result.sat is False
    assert t.target_threshold("workers") == 2


def test_parallel_workflow_cover_target_threshold_unknown_port_raises():
    t = ParallelWorkflowCoverTheory()
    t.solve(_parallel_workflow_cover_fan_in_spec)
    with pytest.raises(NotImplementedError):
        t.target_threshold("entities")


def test_parallel_workflow_cover_target_threshold_stays_unset_after_cycle_unsat():
    t = ParallelWorkflowCoverTheory()
    result = t.solve(_cyclic_dependency_spec_parallel_workflow_cover)
    assert result.sat is False
    with pytest.raises(ValueError, match=r"solve\(\)"):
        t.target_threshold("workers")


def test_parallel_workflow_cover_cache_cleared_after_structural_unsat_following_sat_solve():
    """Cache reset: a prior SAT result must not bleed into a subsequent structural-UNSAT solve."""
    t = ParallelWorkflowCoverTheory()
    sat_result = t.solve(_parallel_workflow_cover_fan_in_spec)
    assert sat_result.sat is True
    assert t.target_threshold("workers") == 2

    cycle_result = t.solve(_cyclic_dependency_spec_parallel_workflow_cover)
    assert cycle_result.sat is False
    with pytest.raises(ValueError, match=r"solve\(\)"):
        t.target_threshold("workers")


# -- WeightedExclusion -------------------------------------------------------

_weighted_exclusion_sat_spec = {
    "theory": "weighted_exclusion",
    "entities": ["a", "b"],
    "conflicts": [["a", "b"]],
    "weights": {"a": 5.0, "b": 3.0},
    "budget": 3.0,
}

_weighted_exclusion_metric_unsat_spec = {
    "theory": "weighted_exclusion",
    "entities": ["a", "b"],
    "conflicts": [["a", "b"]],
    "weights": {"a": 5.0, "b": 3.0},
    "budget": 2.0,
}

_weighted_exclusion_non_bipartite_spec = {
    "theory": "weighted_exclusion",
    "entities": ["a", "b", "c"],
    "conflicts": [["a", "b"], ["b", "c"], ["c", "a"]],
    "weights": {"a": 1.0, "b": 1.0, "c": 1.0},
    "budget": 5.0,
}


def test_weighted_exclusion_target_threshold_raises_before_solve():
    t = WeightedExclusionTheory()
    with pytest.raises(ValueError, match=r"solve\(\)"):
        t.target_threshold("budget")


def test_weighted_exclusion_target_threshold_returns_cut_weight_after_solve():
    t = WeightedExclusionTheory()
    result = t.solve(_weighted_exclusion_sat_spec)
    assert result.sat is True
    assert t.target_threshold("budget") == 3.0


def test_weighted_exclusion_target_threshold_available_on_metric_unsat():
    """cut_weight=3.0 is computed before budget check; accessible when budget < cut_weight."""
    t = WeightedExclusionTheory()
    result = t.solve(_weighted_exclusion_metric_unsat_spec)
    assert result.sat is False
    assert t.target_threshold("budget") == 3.0


def test_weighted_exclusion_target_threshold_unknown_port_raises():
    t = WeightedExclusionTheory()
    t.solve(_weighted_exclusion_sat_spec)
    with pytest.raises(NotImplementedError):
        t.target_threshold("entities")


def test_weighted_exclusion_target_threshold_stays_unset_after_non_bipartite_error():
    """Non-bipartite graph raises SpecContractError; threshold stays unset."""
    t = WeightedExclusionTheory()
    with pytest.raises(SpecContractError):
        t.solve(_weighted_exclusion_non_bipartite_spec)
    with pytest.raises(ValueError, match=r"solve\(\)"):
        t.target_threshold("budget")


def test_weighted_exclusion_cache_cleared_after_non_bipartite_following_sat_solve():
    """Cache reset: a prior SAT cut_weight must be cleared when solve() fails."""
    t = WeightedExclusionTheory()
    sat_result = t.solve(_weighted_exclusion_sat_spec)
    assert sat_result.sat is True
    assert t.target_threshold("budget") == 3.0

    with pytest.raises(SpecContractError):
        t.solve(_weighted_exclusion_non_bipartite_spec)
    with pytest.raises(ValueError, match=r"solve\(\)"):
        t.target_threshold("budget")


# -- BipartiteVertexCover ----------------------------------------------------

_bipartite_vertex_cover_sat_spec = {
    "theory": "bipartite_vertex_cover",
    "vertices": ["a", "b", "c", "d"],
    "edges": [["a", "c"], ["a", "d"], ["b", "c"], ["b", "d"]],
    "k": 2,
}

_bipartite_vertex_cover_metric_unsat_spec = {
    "theory": "bipartite_vertex_cover",
    "vertices": ["a", "b", "c", "d"],
    "edges": [["a", "c"], ["a", "d"], ["b", "c"], ["b", "d"]],
    "k": 1,
}

_bipartite_vertex_cover_non_bipartite_spec = {
    "theory": "bipartite_vertex_cover",
    "vertices": ["a", "b", "c"],
    "edges": [["a", "b"], ["b", "c"], ["c", "a"]],
    "k": 2,
}


def test_bipartite_vertex_cover_target_threshold_raises_before_solve():
    t = BipartiteVertexCoverTheory()
    with pytest.raises(ValueError, match=r"solve\(\)"):
        t.target_threshold("k")


def test_bipartite_vertex_cover_target_threshold_returns_tau_after_solve():
    t = BipartiteVertexCoverTheory()
    result = t.solve(_bipartite_vertex_cover_sat_spec)
    assert result.sat is True
    assert t.target_threshold("k") == 2


def test_bipartite_vertex_cover_target_threshold_available_on_metric_unsat():
    """tau=2 is computed before budget check; accessible when k < tau."""
    t = BipartiteVertexCoverTheory()
    result = t.solve(_bipartite_vertex_cover_metric_unsat_spec)
    assert result.sat is False
    assert t.target_threshold("k") == 2


def test_bipartite_vertex_cover_target_threshold_unknown_port_raises():
    t = BipartiteVertexCoverTheory()
    t.solve(_bipartite_vertex_cover_sat_spec)
    with pytest.raises(NotImplementedError):
        t.target_threshold("vertices")


def test_bipartite_vertex_cover_target_threshold_stays_unset_after_non_bipartite_error():
    """Non-bipartite graph raises SpecContractError; threshold stays unset."""
    t = BipartiteVertexCoverTheory()
    with pytest.raises(SpecContractError):
        t.solve(_bipartite_vertex_cover_non_bipartite_spec)
    with pytest.raises(ValueError, match=r"solve\(\)"):
        t.target_threshold("k")


def test_bipartite_vertex_cover_cache_cleared_after_non_bipartite_following_sat_solve():
    """Cache reset: a prior SAT tau must be cleared when solve() fails."""
    t = BipartiteVertexCoverTheory()
    sat_result = t.solve(_bipartite_vertex_cover_sat_spec)
    assert sat_result.sat is True
    assert t.target_threshold("k") == 2

    with pytest.raises(SpecContractError):
        t.solve(_bipartite_vertex_cover_non_bipartite_spec)
    with pytest.raises(ValueError, match=r"solve\(\)"):
        t.target_threshold("k")
