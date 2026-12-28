"""
Agreement tests for the Clingo/ASP solver.

Two classes of tests:
  1. Known-answer pins: verify solve_asp returns correct SAT/L_min/N_paths
     on hand-verified instances (WGC, empty graph, star deadlock).
  2. Full agreement: verify solve_asp agrees with the primary Z3+BFS solver
     on every entry in the n=4 annotated catalog.
"""

import json
from pathlib import Path

import pytest

from theories.pair_exclusion.solver_asp import solve_asp

_CATALOG_N4 = Path(__file__).parent.parent.parent.parent / "catalogs" / "pair_exclusion" / "annotated_n4.json"


def _spec(objects, predation, capacity):
    return {
        "theory": "pair_exclusion",
        "objects": objects,
        "escort": objects[0],
        "start": {o: "L" for o in objects},
        "goal": {o: "R" for o in objects},
        "predation": predation,
        "capacity": capacity,
    }


# ---------------------------------------------------------------------------
# Known-answer pins
# ---------------------------------------------------------------------------

def test_wgc_sat_lmin_npaths():
    spec = _spec(["E", "W", "G", "C"], [["W", "G"], ["G", "C"]], capacity=1)
    r = solve_asp(spec)
    assert r["sat"] is True
    assert r["L_min"] == 7
    assert r["N_paths"] == 2


def test_empty_graph_n4():
    """No predation: L_min = 2*4-1 = 7, N_paths = 4! = 24."""
    spec = _spec(["E", "A", "B", "C", "D"], [], capacity=1)
    r = solve_asp(spec)
    assert r["sat"] is True
    assert r["L_min"] == 7
    assert r["N_paths"] == 24


def test_star_deadlock_unsat():
    """K_{1,3} at cap=1 is UNSAT (Star Deadlock theorem); horizon exhaustion raises."""
    spec = _spec(["E", "C", "L1", "L2", "L3"], [["C", "L1"], ["C", "L2"], ["C", "L3"]], capacity=1)
    with pytest.raises(RuntimeError, match="Horizon exhausted"):
        solve_asp(spec)


def test_single_pair_cap2():
    """Single predation pair at cap=2: split regime, L_min=3."""
    spec = _spec(["E", "A", "B", "C", "D"], [["A", "B"]], capacity=2)
    r = solve_asp(spec)
    assert r["sat"] is True
    assert r["L_min"] == 3


# ---------------------------------------------------------------------------
# Full n=4 catalog agreement: solve_asp vs primary Z3+BFS solver
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def catalog_n4():
    return json.loads(_CATALOG_N4.read_text(encoding="utf-8"))


def test_n4_catalog_agreement(catalog_n4):
    """solve_asp must agree with primary solver on SAT, L_min, N_paths for all n=4 entries."""
    assert len(catalog_n4) > 0, "annotated_n4.json catalog must not be empty"
    for entry in catalog_n4:
        spec = {
            "theory": "pair_exclusion",
            "objects": entry["objects"],
            "escort": entry["objects"][0],
            "start": {o: "L" for o in entry["objects"]},
            "goal": {o: "R" for o in entry["objects"]},
            "predation": entry["predation"],
            "capacity": entry["capacity"],
        }
        g = entry["graph6"]

        if entry["solvable_at_tau"]:
            asp_r = solve_asp(spec)
            assert asp_r["sat"] is True, (
                f"{g}: SAT mismatch -- primary=True asp={asp_r['sat']}"
            )
            assert asp_r["L_min"] == entry["L_min"], (
                f"{g}: L_min mismatch -- primary={entry['L_min']} asp={asp_r['L_min']}"
            )
            assert asp_r["N_paths"] == entry["N_paths"], (
                f"{g}: N_paths mismatch -- primary={entry['N_paths']} asp={asp_r['N_paths']}"
            )
        else:
            with pytest.raises(RuntimeError, match="Horizon exhausted"):
                solve_asp(spec)


@pytest.mark.parametrize("bad_spec", [
    "not-a-dict",
    _spec(["E"], [], capacity=1),
    {
        "objects": [["E"], "A", "B"], "escort": "A",
        "start": {"A": "L", "B": "L"}, "goal": {"A": "R", "B": "R"},
        "predation": [], "capacity": 1,
    },
    {**_spec(["E", "A", "B"], [], capacity=1), "escort": []},
    {**_spec(["E", "A", "B"], [], capacity=1), "capacity": True},
    {**_spec(["E", "A", "B"], [], capacity=1), "start": {"E": "L", "A": "L", "B": "L", "PHANTOM": "L"}},
    {**_spec(["E", "A", "B"], [], capacity=1), "goal": {"E": "R", "A": "R", "B": "R", "PHANTOM": "R"}},
    _spec(["E", "A", "B"], [["A"]], capacity=1),
    _spec(["E", "A", "B"], [["E", "A"]], capacity=1),
    _spec(["E", "A", "B"], [["A", "A"]], capacity=1),
    _spec(["E", "A", "B"], [[{}, "A"]], capacity=1),
])
def test_solve_asp_boundary_validation(bad_spec):
    with pytest.raises(ValueError):
        solve_asp(bad_spec)


def test_solve_asp_rejects_start_equals_goal():
    spec = {
        "theory": "pair_exclusion",
        "objects": ["F", "W"],
        "escort": "F",
        "start": {"F": "L", "W": "L"},
        "goal": {"F": "L", "W": "L"},
        "predation": [],
        "capacity": 1,
    }
    with pytest.raises(ValueError, match="must differ"):
        solve_asp(spec)


@pytest.mark.parametrize("huge_cap", [2**31 - 1, 2**31, 2**32, 2**32 + 1, 10**12])
def test_solve_asp_large_capacity_wgc(huge_cap):
    spec = _spec(["E", "W", "G", "C"], [["W", "G"], ["G", "C"]], capacity=huge_cap)
    assert solve_asp(spec) == {"sat": True, "L_min": 1, "N_paths": 1}


@pytest.mark.parametrize(
    "objects,predation",
    [
        (["E", "W"], []),
        (["E", "W", "G"], [["W", "G"]]),
    ],
)
@pytest.mark.parametrize("huge_cap", [2**31, 2**32 + 1, 10**12])
def test_solve_asp_large_capacity_small_n(objects, predation, huge_cap):
    spec = _spec(objects, predation, capacity=huge_cap)
    assert solve_asp(spec) == {"sat": True, "L_min": 1, "N_paths": 1}
