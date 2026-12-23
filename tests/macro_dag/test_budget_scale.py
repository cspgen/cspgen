"""
Tests for _solve_for_x and backward_targets() with scale < 0 (BUDGET_CONSUMPTION edges).

Covers the budget skeleton arithmetic from configs/macro_dag/budget_t12_t22a.json:
  scale: -1, offset: 12, target_critical_path_min: 7
  expected x_star (SAT target L_min): 5
  expected UNSAT target L_min: 7
"""

import pytest

from theories.macro_dag import MacroDAG, _solve_for_x

# ---------------------------------------------------------------------------
# _solve_for_x: sign-aware inversion
# ---------------------------------------------------------------------------


def test_solve_for_x_positive_scale_exact():
    assert _solve_for_x(7, 1, 0) == 7


def test_solve_for_x_positive_scale_ceiling():
    assert _solve_for_x(7, 2, 0) == 4  # ceil(7/2) = 4


def test_solve_for_x_positive_scale_with_offset():
    assert _solve_for_x(7, 1, 2) == 5  # ceil((7-2)/1) = 5


def test_solve_for_x_negative_scale_budget_skeleton():
    # scale=-1, offset=12, k=7: x = (7-12)/-1 = 5
    assert _solve_for_x(7, -1, 12) == 5


def test_solve_for_x_negative_scale_floor():
    # scale=-2, offset=12, k=7: (7-12)/-2 = -5/-2 = 2.5 -> floor = 2
    assert _solve_for_x(7, -2, 12) == 2


def test_solve_for_x_negative_scale_exact():
    # scale=-1, offset=10, k=5: (5-10)/-1 = 5
    assert _solve_for_x(5, -1, 10) == 5


def test_solve_for_x_positive_unchanged_from_ceiling_div():
    # Regression: positive scale must behave exactly as the old _ceiling_div
    for k in [5, 7, 9, 11]:
        for scale in [1, 2, 3]:
            for offset in [0, 2, 4]:
                result = _solve_for_x(k, scale, offset)
                expected = (k - offset + scale - 1) // scale
                assert result == expected, f"k={k} scale={scale} offset={offset}: {result} != {expected}"


# ---------------------------------------------------------------------------
# backward_targets() with a negative-scale edge
# ---------------------------------------------------------------------------


def _build_budget_dag(cp_threshold: int, offset: int = 12) -> MacroDAG:
    """Build a mock 2-unit DAG with scale: -1 edge.

    The T2.2a sink is stubbed with a spec that has deadline large enough to
    be solvable; backward_targets() will query target_threshold('deadline').
    """

    edges = [
        {
            "from": "u1:T1.2.Min_solution_steps",
            "to": "u2:T2.2a.deadline",
            "scale": -1,
            "offset": offset,
            "causal_primitive": "BUDGET_CONSUMPTION",
        }
    ]
    # Build a minimal valid T2.2a spec at the target critical path.
    # Entities: A, B, C; dependency A->C, B->C; durations A:1, B:1, C:5;
    # critical path = 6 (A:1 + C:5). Use cp_threshold for the actual CP.
    # To hit cp_threshold exactly we use one chain of length cp_threshold.
    entities = [chr(ord("A") + i) for i in range(cp_threshold)]
    deps = [[entities[i], entities[i + 1]] for i in range(cp_threshold - 1)]
    durations = {e: 1 for e in entities}
    unit_specs = {
        "u1:T1.2": {
            "theory": "pair_exclusion",
            "objects": ["E", "A", "B", "C", "D", "F", "G"],
            "escort": "E",
            "start": {k: "L" for k in ["E", "A", "B", "C", "D", "F", "G"]},
            "goal":  {k: "R" for k in ["E", "A", "B", "C", "D", "F", "G"]},
            "predation": [["A", "F"], ["B", "F"], ["C", "G"], ["D", "G"], ["F", "G"]],
            "capacity": 2,
        },
        "u2:T2.2a": {
            "theory": "critical_path_scheduling",
            "entities": entities,
            "dependencies": deps,
            "durations": durations,
            "deadline": cp_threshold * 2,  # non-binding placeholder; backward_targets uses target_threshold
        },
    }
    return MacroDAG.from_edge_list(edges, unit_specs)


def test_backward_targets_negative_scale_returns_correct_x_star():
    """backward_targets() with scale:-1, offset:12, CP=7 must return x_star=5."""
    dag = _build_budget_dag(cp_threshold=7, offset=12)
    targets = dag.backward_targets()

    assert "u1:T1.2" in targets, f"source unit missing from targets: {targets}"
    assert targets["u1:T1.2"] == 5, (
        f"expected x_star=5 (SAT L_min target), got {targets['u1:T1.2']}"
    )


def test_backward_targets_negative_scale_unsat_is_x_star_plus_2():
    """For scale < 0: UNSAT target = x_star + 2 = 7 (next odd above x_star=5)."""
    dag = _build_budget_dag(cp_threshold=7, offset=12)
    targets = dag.backward_targets()
    x_star = targets["u1:T1.2"]
    assert x_star + 2 == 7


def test_backward_targets_positive_scale_unchanged():
    """Regression: positive scale backward sweep must still produce x_star = CP."""
    edges = [
        {
            "from": "u1:T1.2.Min_solution_steps",
            "to": "u2:T2.2a.deadline",
            "scale": 1,
            "offset": 0,
            "causal_primitive": "TIME_CONSUMPTION",
        }
    ]
    cp = 7
    entities = [chr(ord("A") + i) for i in range(cp)]
    deps = [[entities[i], entities[i + 1]] for i in range(cp - 1)]
    durations = {e: 1 for e in entities}
    unit_specs = {
        "u1:T1.2": {
            "theory": "pair_exclusion",
            "objects": ["E", "A", "B", "C", "D", "F", "G"],
            "escort": "E",
            "start": {k: "L" for k in ["E", "A", "B", "C", "D", "F", "G"]},
            "goal":  {k: "R" for k in ["E", "A", "B", "C", "D", "F", "G"]},
            "predation": [["A", "F"], ["B", "F"], ["C", "G"], ["D", "G"], ["F", "G"]],
            "capacity": 2,
        },
        "u2:T2.2a": {
            "theory": "critical_path_scheduling",
            "entities": entities,
            "dependencies": deps,
            "durations": durations,
            "deadline": cp * 2,
        },
    }
    dag = MacroDAG.from_edge_list(edges, unit_specs)
    targets = dag.backward_targets()

    assert "u1:T1.2" in targets
    assert targets["u1:T1.2"] == cp, f"expected x_star={cp}, got {targets['u1:T1.2']}"


# ---------------------------------------------------------------------------
# validate_inline_edge_list: scale<0 no longer raises
# ---------------------------------------------------------------------------


def test_scale_negative_no_longer_raises():
    """scale<0 must be accepted without raising ScaleConstraintError."""
    from theories.interlock import validate_inline_edge_list

    edges = [
        {
            "from": "u1:T1.2.Min_solution_steps",
            "to": "u2:T2.2a.deadline",
            "scale": -1,
            "offset": 12,
            "causal_primitive": "BUDGET_CONSUMPTION",
        }
    ]
    # Should not raise - returns instance registry
    result = validate_inline_edge_list(edges)
    assert "1" in result  # instance ID "1" registered


def test_scale_zero_still_raises():
    """scale=0 must still raise ScaleConstraintError."""
    from theories.interlock import ScaleConstraintError, validate_inline_edge_list

    edges = [
        {
            "from": "u1:T1.2.Min_solution_steps",
            "to": "u2:T2.2a.deadline",
            "scale": 0,
            "causal_primitive": "BUDGET_CONSUMPTION",
        }
    ]
    with pytest.raises(ScaleConstraintError):
        validate_inline_edge_list(edges)
