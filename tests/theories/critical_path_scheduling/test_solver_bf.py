"""
Tests for the independent cross-check solver (solver_bf.py).

Coverage:
  - Standalone correctness: SAT, UNSAT-deadline, UNSAT-cycle, key topologies
  - critical_path_length arithmetic: diamond picks longer branch; parallel picks max not sum
  - Cycle detection: pure cycle (no sources), reachable cycle, isolated cycle component
  - Agreement with primary solver on all canonical catalog entries (SAT and UNSAT twins)
"""

import json
from pathlib import Path

import pytest

from theories.critical_path_scheduling.solver import CriticalPathTheory
from theories.critical_path_scheduling.solver_bf import BF_CAP, solve_bf

_THEORY = CriticalPathTheory()

_CATALOG_PATH = (
    Path(__file__).parent.parent.parent.parent
    / "catalogs"
    / "critical_path_scheduling"
    / "canonical.json"
)
_CATALOG = json.loads(_CATALOG_PATH.read_text(encoding="utf-8"))


def test_catalog_is_non_empty():
    assert len(_CATALOG) > 0, "canonical catalog must contain at least one benchmark entry"


# ---------------------------------------------------------------------------
# Standalone correctness
# ---------------------------------------------------------------------------

def test_sat_linear_chain():
    spec = {
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "B"], ["B", "C"]],
        "durations": {"A": 3, "B": 4, "C": 2},
        "deadline": 9,
    }
    r = solve_bf(spec)
    assert r.sat is True
    assert r.formal_record["critical_path_length"] == 9
    assert r.model is not None
    assert r.model["critical_path"] == ["A", "B", "C"]


def test_unsat_deadline_exceeded():
    spec = {
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "B"], ["B", "C"]],
        "durations": {"A": 3, "B": 4, "C": 2},
        "deadline": 8,
    }
    r = solve_bf(spec)
    assert r.sat is False
    assert r.formal_record["unsat_type"] == "deadline_exceeded"
    assert r.formal_record["critical_path_length"] == 9
    assert r.model is None


def test_sat_single_node():
    spec = {
        "entities": ["V"],
        "dependencies": [],
        "durations": {"V": 3},
        "deadline": 3,
    }
    r = solve_bf(spec)
    assert r.sat is True
    assert r.formal_record["critical_path_length"] == 3
    assert r.model is not None
    assert r.model["critical_path"] == ["V"]


def test_unsat_single_node_deadline_exceeded():
    spec = {
        "entities": ["V"],
        "dependencies": [],
        "durations": {"V": 3},
        "deadline": 2,
    }
    r = solve_bf(spec)
    assert r.sat is False
    assert r.formal_record["unsat_type"] == "deadline_exceeded"
    assert r.formal_record["critical_path_length"] == 3
    assert r.model is None


def test_deadline_exactly_critical_path_length_is_sat():
    spec = {
        "entities": ["A", "B"],
        "dependencies": [["A", "B"]],
        "durations": {"A": 2, "B": 3},
        "deadline": 5,
    }
    r = solve_bf(spec)
    assert r.sat is True
    assert r.formal_record["critical_path_length"] == 5
    assert r.model is not None
    assert r.model["critical_path"] == ["A", "B"]


# ---------------------------------------------------------------------------
# CP arithmetic: diamond and parallel chains
# ---------------------------------------------------------------------------

def test_diamond_picks_longer_branch():
    # A->B->D path: 2+5+2=9; A->C->D path: 2+1+2=5 - CP must be 9
    spec = {
        "entities": ["A", "B", "C", "D"],
        "dependencies": [["A", "B"], ["A", "C"], ["B", "D"], ["C", "D"]],
        "durations": {"A": 2, "B": 5, "C": 1, "D": 2},
        "deadline": 9,
    }
    r = solve_bf(spec)
    assert r.sat is True
    assert r.formal_record["critical_path_length"] == 9
    assert r.model is not None
    assert r.model["critical_path"] == ["A", "B", "D"]


def test_parallel_chains_critical_path_length_is_max_not_sum():
    # A1->A2 (3+4=7); B1->B2 (2+1=3) - CP must be 7, not 10
    spec = {
        "entities": ["A1", "A2", "B1", "B2"],
        "dependencies": [["A1", "A2"], ["B1", "B2"]],
        "durations": {"A1": 3, "A2": 4, "B1": 2, "B2": 1},
        "deadline": 7,
    }
    r = solve_bf(spec)
    assert r.sat is True
    assert r.formal_record["critical_path_length"] == 7
    assert r.model is not None
    assert r.model["critical_path"] == ["A1", "A2"]


def test_parallel_chains_unsat_below_cp():
    spec = {
        "entities": ["A1", "A2", "B1", "B2"],
        "dependencies": [["A1", "A2"], ["B1", "B2"]],
        "durations": {"A1": 3, "A2": 4, "B1": 2, "B2": 1},
        "deadline": 6,
    }
    r = solve_bf(spec)
    assert r.sat is False
    assert r.formal_record["unsat_type"] == "deadline_exceeded"
    assert r.formal_record["critical_path_length"] == 7
    assert r.model is None


# ---------------------------------------------------------------------------
# Cycle detection
# ---------------------------------------------------------------------------

def test_unsat_pure_cycle_no_sources():
    # A->B->C->A: no sources (all have predecessors)
    spec = {
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "B"], ["B", "C"], ["C", "A"]],
        "durations": {"A": 1, "B": 1, "C": 1},
        "deadline": 10,
    }
    r = solve_bf(spec)
    assert r.sat is False
    assert r.formal_record["unsat_type"] == "cycle"
    assert r.formal_record["critical_path_length"] is None
    assert r.model is None


def test_unsat_cycle_reachable_from_source():
    # A->B->C->B (B is in a cycle reachable from source A)
    spec = {
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "B"], ["B", "C"], ["C", "B"]],
        "durations": {"A": 1, "B": 1, "C": 1},
        "deadline": 10,
    }
    r = solve_bf(spec)
    assert r.sat is False
    assert r.formal_record["unsat_type"] == "cycle"
    assert r.formal_record["critical_path_length"] is None
    assert r.model is None


def test_unsat_isolated_cycle_component():
    # A->B (chain) + C->D->C (isolated cycle - no source in C,D component)
    spec = {
        "entities": ["A", "B", "C", "D"],
        "dependencies": [["A", "B"], ["C", "D"], ["D", "C"]],
        "durations": {"A": 1, "B": 2, "C": 1, "D": 1},
        "deadline": 10,
    }
    r = solve_bf(spec)
    assert r.sat is False
    assert r.formal_record["unsat_type"] == "cycle"
    assert r.formal_record["critical_path_length"] is None
    assert r.model is None


# ---------------------------------------------------------------------------
# Agreement with primary solver - SAT twins
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("entry", _CATALOG, ids=[e["name"] for e in _CATALOG])
def test_agreement_sat_twin_sat_flag(entry):
    spec = {
        "entities": entry["entities"],
        "dependencies": entry["dependencies"],
        "durations": entry["durations"],
        "deadline": entry["deadline"],
    }
    primary = _THEORY.solve(spec)
    cross = solve_bf(spec)
    assert cross.sat == primary.sat, (
        f"{entry['name']}: SAT mismatch - primary={primary.sat} bf={cross.sat}"
    )


@pytest.mark.parametrize("entry", _CATALOG, ids=[e["name"] for e in _CATALOG])
def test_agreement_sat_twin_critical_path_length(entry):
    spec = {
        "entities": entry["entities"],
        "dependencies": entry["dependencies"],
        "durations": entry["durations"],
        "deadline": entry["deadline"],
    }
    primary = _THEORY.solve(spec)
    cross = solve_bf(spec)
    assert primary.sat is True, f"{entry['name']}: primary solver returned UNSAT on SAT twin"
    assert cross.sat is True, f"{entry['name']}: bf solver returned UNSAT on SAT twin"
    assert cross.formal_record["critical_path_length"] == primary.formal_record["critical_path_length"], (
        f"{entry['name']}: critical_path_length mismatch - "
        f"primary={primary.formal_record['critical_path_length']} "
        f"bf={cross.formal_record['critical_path_length']}"
    )


# ---------------------------------------------------------------------------
# Agreement with primary solver - UNSAT twins
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("entry", _CATALOG, ids=[e["name"] for e in _CATALOG])
def test_agreement_unsat_twin_sat_flag(entry):
    twin = entry["unsat_twin"]
    primary = _THEORY.solve(twin)
    cross = solve_bf(twin)
    assert cross.sat == primary.sat, (
        f"{entry['name']} unsat_twin: SAT mismatch - primary={primary.sat} bf={cross.sat}"
    )


@pytest.mark.parametrize("entry", _CATALOG, ids=[e["name"] for e in _CATALOG])
def test_agreement_unsat_twin_is_unsat(entry):
    cross = solve_bf(entry["unsat_twin"])
    assert cross.sat is False, (
        f"{entry['name']} unsat_twin: bf solver returned SAT - twin deadline too loose?"
    )


# ---------------------------------------------------------------------------
# Boundary validation (_validate_spec)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("spec", "expected_exc", "match"),
    [
        (
            {},
            KeyError,
            "missing required keys",
        ),
        (
            {"entities": ["A"], "durations": {"A": 1}, "deadline": True},
            TypeError,
            "must be an int, not bool",
        ),
        (
            {"entities": ["A"], "durations": {"A": True}, "deadline": 1},
            TypeError,
            "must be an int, not bool",
        ),
        (
            {"entities": ["A"], "durations": {"A": 0}, "deadline": 1},
            ValueError,
            "must be >= 1",
        ),
        (
            {"entities": ["A"], "durations": {"A": 1}, "deadline": 0},
            ValueError,
            "must be >= 1",
        ),
        (
            {"entities": [], "durations": {}, "deadline": 0},
            ValueError,
            "must be >= 1",
        ),
        (
            {"entities": ["A", "B"], "durations": {"A": 1}, "deadline": 1},
            ValueError,
            "domain mismatch",
        ),
        (
            {
                "entities": ["A", "B"],
                "durations": {"A": 1, "B": 1},
                "deadline": 1,
                "dependencies": [["A", "GHOST"]],
            },
            ValueError,
            "endpoints must belong to entities",
        ),
        (
            {
                "entities": ["A", "B"],
                "durations": {"A": 1, "B": 1},
                "deadline": 1,
                "dependencies": [[{}, "B"]],
            },
            ValueError,
            "unhashable endpoint",
        ),
        (
            {
                "entities": [["A", "B"], "C"],
                "durations": {"C": 1},
                "deadline": 1,
            },
            ValueError,
            "unhashable elements",
        ),
        (
            {"entities": ["A", "A"], "durations": {"A": 1}, "deadline": 1},
            ValueError,
            "duplicate entities",
        ),
        (
            {
                "entities": ["A", "B"],
                "durations": {"A": 1, "B": 1},
                "deadline": 1,
                "dependencies": [["A"]],
            },
            ValueError,
            "2-element sequence",
        ),
        (
            {"entities": ["A"], "durations": {"A": 1, "B": 2}, "deadline": 1},
            ValueError,
            "domain mismatch",
        ),
        (
            {"entities": "A", "durations": {"A": 1}, "deadline": 1},
            TypeError,
            "must be a list",
        ),
        (
            {"entities": ["A"], "durations": [1], "deadline": 1},
            TypeError,
            "must be a dict",
        ),
        (
            {
                "entities": ["A"],
                "durations": {"A": 1},
                "deadline": 1,
                "dependencies": "bad",
            },
            TypeError,
            "must be a list",
        ),
    ],
)
def test_solve_bf_boundary_validation(spec, expected_exc, match):
    with pytest.raises(expected_exc, match=match):
        solve_bf(spec)


def test_solve_bf_exceeds_bf_cap_raises_runtime_error():
    entities = [f"step_{i}" for i in range(BF_CAP + 1)]
    spec = {
        "entities": entities,
        "dependencies": [],
        "durations": {e: 1 for e in entities},
        "deadline": 1,
    }
    with pytest.raises(RuntimeError, match="BF_CAP"):
        solve_bf(spec)


def test_solve_bf_validates_ingress_before_bf_cap():
    # Malformed spec with n > BF_CAP must raise ValueError/KeyError, not RuntimeError
    entities = [f"step_{i}" for i in range(BF_CAP + 1)]
    with pytest.raises(ValueError, match="must be >= 1"):
        solve_bf({
            "entities": entities,
            "dependencies": [],
            "durations": {e: 1 for e in entities},
            "deadline": 0,
        })
    with pytest.raises(ValueError, match="semantics"):
        solve_bf({
            "entities": entities,
            "dependencies": [],
            "durations": {e: 1 for e in entities},
            "deadline": 1,
            "semantics": {"deadline_inclusive": False},
        })


@pytest.mark.parametrize(
    "bad_sem",
    [
        {"dependency_direction": "start_to_start"},
        {"deadline_inclusive": False},
        {"unlimited_parallelism": False},
        {"unknown_rule": True},
    ],
)
def test_solve_bf_rejects_contradictory_semantics(bad_sem):
    with pytest.raises(ValueError, match="semantics"):
        solve_bf({
            "entities": ["A"],
            "durations": {"A": 1},
            "deadline": 1,
            "semantics": bad_sem,
        })
