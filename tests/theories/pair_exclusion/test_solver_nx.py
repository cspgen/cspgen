"""
Agreement tests for the NetworkX state-graph solver.

Two classes of tests:
  1. Known-answer pins: verify solve_nx returns correct SAT/L_min/N_paths
     on hand-verified instances (WGC, empty graph, star deadlock).
  2. Full agreement: verify solve_nx agrees with the primary Z3+BFS solver
     on every entry in the n=4 annotated catalog.
"""

import json
from pathlib import Path

import pytest

from theories.pair_exclusion.replay_validator import replay_validator
from theories.pair_exclusion.solver import PairExclusionTheory
from theories.pair_exclusion.solver_nx import solve_nx

_THEORY = PairExclusionTheory()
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
    r = solve_nx(spec)
    assert r.sat is True
    assert r.formal_record["L_min"] == 7
    assert r.formal_record["N_paths"] == 2
    assert r.model is not None
    assert replay_validator(spec, r.model)


def test_empty_graph_n4():
    """No predation: L_min = 2*4-1 = 7, N_paths = 4! = 24."""
    spec = _spec(["E", "A", "B", "C", "D"], [], capacity=1)
    r = solve_nx(spec)
    assert r.sat is True
    assert r.formal_record["L_min"] == 7
    assert r.formal_record["N_paths"] == 24
    assert r.model is not None
    assert replay_validator(spec, r.model)


def test_star_deadlock_unsat():
    """K_{1,3} at cap=1 is UNSAT (Alcuin deadlock, NOT Koenig: cap=1=tau=1).
    Expects a reachability certificate, not a structural Koenig certificate.
    """
    spec = _spec(["E", "C", "L1", "L2", "L3"], [["C", "L1"], ["C", "L2"], ["C", "L3"]], capacity=1)
    r = solve_nx(spec)
    assert r.sat is False
    assert r.model is None
    assert r.formal_record["L_min"] is None
    assert r.formal_record["N_paths"] is None
    cert = r.formal_record["unsat_certificate"]
    assert cert["type"] == "reachability"


def test_konig_structural_unsat():
    """Two-edge predation graph (tau=2) at cap=1 (<tau): structurally UNSAT by Koenig."""
    spec = _spec(["E", "A", "B", "C", "D"], [["A", "B"], ["C", "D"]], capacity=1)
    r = solve_nx(spec)
    assert r.sat is False
    cert = r.formal_record["unsat_certificate"]
    assert cert["type"] == "structural"
    assert cert["theorem"] == "Koenig"
    assert len(cert["matching"]) == cert["tau"]


def test_single_pair_cap1():
    """Single predation pair at cap=1: split regime, L_min=3, N_paths=2."""
    spec = _spec(["E", "A", "B", "C", "D"], [["A", "B"]], capacity=2)
    r = solve_nx(spec)
    assert r.sat is True
    assert r.formal_record["L_min"] == 3
    assert r.model is not None
    assert replay_validator(spec, r.model)


# ---------------------------------------------------------------------------
# Full n=4 catalog agreement: solve_nx vs primary Z3+BFS solver
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def catalog_n4():
    return json.loads(_CATALOG_N4.read_text(encoding="utf-8"))


def test_n4_catalog_agreement(catalog_n4):
    """solve_nx must agree with primary solver on SAT, L_min, N_paths for all n=4 entries."""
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
        nx_r = solve_nx(spec)
        g = entry["graph6"]

        assert nx_r.sat == entry["solvable_at_tau"], (
            f"{g}: SAT mismatch -- primary={entry['solvable_at_tau']} nx={nx_r.sat}"
        )
        if entry["solvable_at_tau"]:
            assert nx_r.formal_record["L_min"] == entry["L_min"], (
                f"{g}: L_min mismatch -- primary={entry['L_min']} nx={nx_r.formal_record['L_min']}"
            )
            assert nx_r.formal_record["N_paths"] == entry["N_paths"], (
                f"{g}: N_paths mismatch -- primary={entry['N_paths']} nx={nx_r.formal_record['N_paths']}"
            )


@pytest.mark.parametrize("bad_spec", [
    _spec(["E"], [], capacity=1),
    {
        "objects": [["E"], "A", "B"], "escort": "A",
        "start": {"A": "L", "B": "L"}, "goal": {"A": "R", "B": "R"},
        "predation": [], "capacity": 1,
    },
    {**_spec(["E", "A", "B"], [], capacity=1), "escort": []},
    {**_spec(["E", "A", "B"], [], capacity=1), "capacity": True},
    {**_spec(["E", "A", "B"], [], capacity=1), "start": {"E": "L", "A": "L"}},
    {**_spec(["E", "A", "B"], [], capacity=1), "start": {"E": "L", "A": "L", "B": "L", "PHANTOM": "L"}},
    {**_spec(["E", "A", "B"], [], capacity=1), "goal": {"E": "R", "A": "R", "B": "R", "PHANTOM": "R"}},
    _spec(["E", "A", "B"], [["A"]], capacity=1),
    _spec(["E", "A", "B"], [["E", "A"]], capacity=1),
    _spec(["E", "A", "B"], [["A", "A"]], capacity=1),
    _spec(["E", "A", "B"], [[{}, "A"]], capacity=1),
])
def test_solve_nx_boundary_validation(bad_spec):
    with pytest.raises(ValueError):
        solve_nx(bad_spec)


def test_solve_nx_rejects_start_equals_goal():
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
        solve_nx(spec)


@pytest.mark.parametrize("huge_cap", [2**31 - 1, 2**31, 2**32, 2**32 + 1, 10**12])
def test_solve_nx_large_capacity_wgc(huge_cap):
    spec = _spec(["E", "W", "G", "C"], [["W", "G"], ["G", "C"]], capacity=huge_cap)
    res = solve_nx(spec)
    assert res.sat is True
    assert res.formal_record["L_min"] == 1
    assert res.formal_record["N_paths"] == 1

