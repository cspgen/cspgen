"""
Solver-level property tests for theories/pair_exclusion/solver.py.

Goal: verify structural invariants and regression pins for the
PairExclusionTheory solver. Pins cover L_min/N_paths values confirmed
in experiment runs; the monotonicity test verifies a structural invariant.
"""

import pytest

from theories.pair_exclusion.solver import PairExclusionTheory

_THEORY = PairExclusionTheory()

_BASE = {
    "theory": "pair_exclusion",
    "objects": ["E", "A", "B"],
    "escort": "E",
    "start": {"E": "L", "A": "L", "B": "L"},
    "goal":  {"E": "R", "A": "R", "B": "R"},
    "predation": [["A", "B"]],
    "capacity": 1,
}


def test_spec_validation_escort_not_in_objects():
    bad = {**_BASE, "escort": "Z"}
    with pytest.raises(ValueError, match="escort"):
        _THEORY.solve(bad)


def test_spec_validation_start_missing_object():
    bad = {**_BASE, "start": {"E": "L", "A": "L"}}  # B absent
    with pytest.raises(ValueError, match="start"):
        _THEORY.solve(bad)


def test_spec_validation_invalid_bank_value():
    bad = {**_BASE, "start": {"E": "X", "A": "L", "B": "L"}}
    with pytest.raises(ValueError, match="bank"):
        _THEORY.solve(bad)


def test_spec_validation_predation_unknown_endpoint():
    bad = {**_BASE, "predation": [["A", "Z"]]}  # Z not in objects
    with pytest.raises(ValueError, match="predation"):
        _THEORY.solve(bad)


def test_spec_validation_negative_capacity():
    bad = {**_BASE, "capacity": -1}
    with pytest.raises(ValueError, match="capacity"):
        _THEORY.solve(bad)


def test_spec_validation_non_integer_capacity():
    bad = {**_BASE, "capacity": "1"}
    with pytest.raises(ValueError, match="capacity"):
        _THEORY.solve(bad)


def test_spec_validation_missing_full_contract_field():
    # P4 [spec-contract-layering]: solve requires the full contract {objects, escort, capacity,
    # start, goal, predation}. A prefilter-valid subset spec must be rejected here.
    spec = {k: v for k, v in _BASE.items() if k != "capacity"}
    with pytest.raises(KeyError, match="capacity"):
        _THEORY.solve(spec)


@pytest.mark.parametrize("k, expected_L_min, expected_N_paths", [
    (1, 3, 2),  # star K_1,1 (single pair): trivial 3-step ferry
    (2, 7, 2),  # star K_1,2 (WGC predation): matches test_gate_chain
])
def test_star_predation_capacity1(k, expected_L_min, expected_N_paths):
    leaves = [f"L{i}" for i in range(1, k + 1)]
    objects = ["E", "C"] + leaves
    spec = {
        "theory": "pair_exclusion",
        "objects": objects,
        "escort": "E",
        "start": {o: "L" for o in objects},
        "goal":  {o: "R" for o in objects},
        "predation": [["C", l] for l in leaves],
        "capacity": 1,
    }
    result = _THEORY.solve(spec)
    assert result.sat
    assert result.formal_record["L_min"] == expected_L_min
    assert result.formal_record["N_paths"] == expected_N_paths


def test_star_3leaf_predation_unsat_at_cap1():
    leaves = ["L1", "L2", "L3"]
    objects = ["E", "C"] + leaves
    spec = {
        "theory": "pair_exclusion",
        "objects": objects,
        "escort": "E",
        "start": {o: "L" for o in objects},
        "goal":  {o: "R" for o in objects},
        "predation": [["C", l] for l in leaves],
        "capacity": 1,
    }
    result = _THEORY.solve(spec)
    assert not result.sat


def test_capacity_monotonicity(wgc_spec):
    result_cap1 = _THEORY.solve(wgc_spec)
    result_cap2 = _THEORY.solve({**wgc_spec, "capacity": 2})
    assert result_cap2.sat
    assert result_cap2.formal_record["L_min"] <= result_cap1.formal_record["L_min"]


_PATH_PREDATION_BASE = {
    "theory": "pair_exclusion",
    "objects": ["E", "A", "B", "C", "D"],
    "escort": "E",
    "start": {o: "L" for o in ["E", "A", "B", "C", "D"]},
    "goal":  {o: "R" for o in ["E", "A", "B", "C", "D"]},
    "predation": [["A", "B"], ["B", "C"], ["C", "D"]],
}


def test_path_predation_cap1_below_tau_unsat():
    # cap=1 < tau=2: UNSAT boundary
    result = _THEORY.solve({**_PATH_PREDATION_BASE, "capacity": 1})
    assert not result.sat


def test_path_predation_cap4_unconstrained_lmin1():
    # cap=N-1=4 (unconstrained): all objects cross in one step
    result = _THEORY.solve({**_PATH_PREDATION_BASE, "capacity": 4})
    assert result.sat
    assert result.formal_record["L_min"] == 1
    assert result.formal_record["N_paths"] == 1


_DISJOINT_PAIRS_BASE = {
    "theory": "pair_exclusion",
    "objects": ["E", "A", "B", "C", "D"],
    "escort": "E",
    "start": {o: "L" for o in ["E", "A", "B", "C", "D"]},
    "goal":  {o: "R" for o in ["E", "A", "B", "C", "D"]},
    "predation": [["A", "B"], ["C", "D"]],
}


def test_disjoint_pairs_cap2_npaths4():
    # Two independent predation pairs (2K_2) at cap=tau=2: N_paths=4.
    # Each pair contributes 2 orderings independently: 2x2=4.
    result = _THEORY.solve({**_DISJOINT_PAIRS_BASE, "capacity": 2})
    assert result.sat
    assert result.formal_record["L_min"] == 3
    assert result.formal_record["N_paths"] == 4


def test_no_predation_n4_cap2_npaths12():
    # No predation, 3 non-escort objects, cap=2: N_paths=12.
    # Isolates BFS from predation constraint; maximal combinatorial freedom at cap=tau.
    spec = {
        "theory": "pair_exclusion",
        "objects": ["E", "A", "B", "C"],
        "escort": "E",
        "start": {o: "L" for o in ["E", "A", "B", "C"]},
        "goal":  {o: "R" for o in ["E", "A", "B", "C"]},
        "predation": [],
        "capacity": 2,
    }
    result = _THEORY.solve(spec)
    assert result.sat
    assert result.formal_record["L_min"] == 3
    assert result.formal_record["N_paths"] == 12


def test_solve_instance_reuse_clears_cached_tau_on_failure():
    # Sequential solve() failure must not retain stale _tau from an earlier solve.
    theory = PairExclusionTheory()
    assert theory.solve(_BASE).sat is True
    assert theory.target_threshold("capacity") == 1
    bad = {**_BASE, "predation": [["A", "B"], ["B", "C"]]}  # invalid endpoint C
    with pytest.raises(ValueError, match="predation"):
        theory.solve(bad)
    with pytest.raises(ValueError, match=r"solve\(\)"):
        theory.target_threshold("capacity")


def test_z3_unknown_raises_runtime_error(monkeypatch):
    # z3.unknown must propagate as RuntimeError, never collapse to UNSAT.
    import z3
    monkeypatch.setattr(z3.Solver, "check", lambda self: z3.unknown)
    with pytest.raises(RuntimeError, match="Z3 returned unknown"):
        _THEORY.solve(_BASE)


@pytest.mark.parametrize("bad_spec", [
    "not-a-dict",
    {**_BASE, "objects": ["E"]},
    {**_BASE, "objects": ["E", "A", "A"]},
    {**_BASE, "objects": [["E"], "A", "B"]},
    {**_BASE, "escort": []},
    {**_BASE, "capacity": True},
    {**_BASE, "start": ["E", "A", "B"]},
    {**_BASE, "start": {"E": ["L"], "A": "L", "B": "L"}},
    {**_BASE, "predation": [["A", "A"]]},
    {**_BASE, "semantics": {"capacity_excludes_escort": False}},
    {**_BASE, "semantics": {"capacity_excludes_escort": 1}},
    {**_BASE, "semantics": {"unknown_key": True}},
    {**_BASE, "semantics": "strict"},
])
def test_solve_boundary_guards_raise_value_error(bad_spec):
    with pytest.raises(ValueError):
        _THEORY.solve(bad_spec)


@pytest.mark.parametrize("bad_sem", [
    {"capacity_excludes_escort": False},
    {"capacity_excludes_escort": 1},
    {"unknown_key": True},
    "strict",
])
def test_nx_and_asp_reject_contradictory_semantics(bad_sem):
    from theories.pair_exclusion.solver_asp import solve_asp
    from theories.pair_exclusion.solver_nx import solve_nx

    bad_spec = {**_BASE, "semantics": bad_sem}
    with pytest.raises(ValueError, match="semantics"):
        solve_nx(bad_spec)
    with pytest.raises(ValueError, match="semantics"):
        solve_asp(bad_spec)


_SAME_START_GOAL = {
    "theory": "pair_exclusion",
    "objects": ["F", "W"],
    "escort": "F",
    "start": {"F": "L", "W": "L"},
    "goal": {"F": "L", "W": "L"},
    "predation": [],
    "capacity": 1,
}


def test_start_equals_goal_rejected_across_solver_entry_points():
    from theories.base import SpecContractError
    from theories.pair_exclusion.solver import (
        _bfs_solve,
        _solve_z3_incremental,
        bfs_one_path,
    )

    with pytest.raises(ValueError, match="must differ"):
        _THEORY.solve(_SAME_START_GOAL)
    with pytest.raises(ValueError, match="must differ"):
        _bfs_solve(_SAME_START_GOAL)
    with pytest.raises(ValueError, match="must differ"):
        _solve_z3_incremental(_SAME_START_GOAL)
    with pytest.raises(ValueError, match="must differ"):
        bfs_one_path(_SAME_START_GOAL)
    with pytest.raises(SpecContractError):
        _THEORY.validate_boundary_conditions(_SAME_START_GOAL)
    assert _THEORY.equivalence_check(_SAME_START_GOAL, _SAME_START_GOAL) is False
    assert _THEORY.equivalence_check(_BASE, _SAME_START_GOAL) is False


@pytest.mark.parametrize("huge_cap", [2**31 - 1, 2**31, 2**32, 2**32 + 1, 10**12])
def test_large_capacity_solves_without_z3_error_or_mutation(huge_cap):
    from theories.pair_exclusion.solver import bfs_one_path

    spec = {
        "theory": "pair_exclusion",
        "objects": ["E", "W", "G", "C"],
        "escort": "E",
        "start": {"E": "L", "W": "L", "G": "L", "C": "L"},
        "goal": {"E": "R", "W": "R", "G": "R", "C": "R"},
        "predation": [["W", "G"], ["G", "C"]],
        "capacity": huge_cap,
    }
    res = _THEORY.solve(spec)
    assert res.sat is True
    assert res.formal_record["L_min"] == 1
    assert res.formal_record["N_paths"] == 1
    assert spec["capacity"] == huge_cap

    path = bfs_one_path(spec)
    assert path is not None
    assert len(path) == 1
    assert spec["capacity"] == huge_cap

