"""
Tests for the Z3/SMT cross-check solver (solver_z3.py).

Coverage:
  - Standalone correctness: SAT, UNSAT-deadline, UNSAT-cycle
  - Schedule certificate: result.model is a valid schedule (verified by certifying_verifier)
  - critical_path_length arithmetic: diamond picks longer branch; parallel chains picks max not sum
  - Cycle detection: pure cycle (algebraic contradiction), reachable cycle, isolated cycle
  - Agreement with primary solver on all canonical catalog entries (SAT and UNSAT twins)
  - Certifying verifier accepts every Z3-produced SAT schedule
"""

import json
from pathlib import Path

import pytest

from theories.critical_path_scheduling.certifying_verifier import verify_schedule
from theories.critical_path_scheduling.solver import CriticalPathTheory
from theories.critical_path_scheduling.solver_z3 import solve_z3

_THEORY = CriticalPathTheory()

_CATALOG_PATH = (
    Path(__file__).parent.parent.parent.parent
    / "catalogs"
    / "critical_path_scheduling"
    / "canonical.json"
)
_CATALOG = json.loads(_CATALOG_PATH.read_text(encoding="utf-8"))


def test_catalog_is_non_empty():
    assert len(_CATALOG) > 0, "canonical.json catalog must not be empty"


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
    r = solve_z3(spec)
    assert r.sat is True
    assert r.formal_record["critical_path_length"] == 9


def test_sat_schedule_is_a_valid_certificate():
    spec = {
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "B"], ["B", "C"]],
        "durations": {"A": 3, "B": 4, "C": 2},
        "deadline": 9,
    }
    r = solve_z3(spec)
    assert r.sat is True
    assert r.model is not None
    cv = verify_schedule(r.model, spec)
    assert cv["valid"] is True, cv.get("violation")


def test_unsat_deadline_exceeded():
    spec = {
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "B"], ["B", "C"]],
        "durations": {"A": 3, "B": 4, "C": 2},
        "deadline": 8,
    }
    r = solve_z3(spec)
    assert r.sat is False
    assert r.formal_record["unsat_type"] == "deadline_exceeded"
    assert r.formal_record["critical_path_length"] == 9


def test_sat_single_node():
    spec = {
        "entities": ["V"],
        "dependencies": [],
        "durations": {"V": 3},
        "deadline": 3,
    }
    r = solve_z3(spec)
    assert r.sat is True
    assert r.formal_record["critical_path_length"] == 3


def test_unsat_single_node_deadline_exceeded():
    spec = {
        "entities": ["V"],
        "dependencies": [],
        "durations": {"V": 3},
        "deadline": 2,
    }
    r = solve_z3(spec)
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
    r = solve_z3(spec)
    assert r.sat is True


# ---------------------------------------------------------------------------
# CP arithmetic
# ---------------------------------------------------------------------------

def test_diamond_picks_longer_branch():
    # A->B->D: 2+5+2=9; A->C->D: 2+1+2=5 -- CP must be 9
    spec = {
        "entities": ["A", "B", "C", "D"],
        "dependencies": [["A", "B"], ["A", "C"], ["B", "D"], ["C", "D"]],
        "durations": {"A": 2, "B": 5, "C": 1, "D": 2},
        "deadline": 9,
    }
    r = solve_z3(spec)
    assert r.sat is True
    assert r.formal_record["critical_path_length"] == 9


def test_diamond_schedule_respects_both_paths():
    spec = {
        "entities": ["A", "B", "C", "D"],
        "dependencies": [["A", "B"], ["A", "C"], ["B", "D"], ["C", "D"]],
        "durations": {"A": 2, "B": 5, "C": 1, "D": 2},
        "deadline": 9,
    }
    r = solve_z3(spec)
    assert r.sat is True
    assert r.model is not None
    cv = verify_schedule(r.model, spec)
    assert cv["valid"] is True, cv.get("violation")


def test_parallel_chains_critical_path_length_is_max_not_sum():
    # A1->A2 (7); B1->B2 (3) -- CP must be 7, not 10
    spec = {
        "entities": ["A1", "A2", "B1", "B2"],
        "dependencies": [["A1", "A2"], ["B1", "B2"]],
        "durations": {"A1": 3, "A2": 4, "B1": 2, "B2": 1},
        "deadline": 7,
    }
    r = solve_z3(spec)
    assert r.sat is True
    assert r.formal_record["critical_path_length"] == 7


def test_parallel_chains_unsat_below_cp():
    spec = {
        "entities": ["A1", "A2", "B1", "B2"],
        "dependencies": [["A1", "A2"], ["B1", "B2"]],
        "durations": {"A1": 3, "A2": 4, "B1": 2, "B2": 1},
        "deadline": 6,
    }
    r = solve_z3(spec)
    assert r.sat is False
    assert r.formal_record["unsat_type"] == "deadline_exceeded"
    assert r.formal_record["critical_path_length"] == 7
    assert r.model is None


# ---------------------------------------------------------------------------
# Cycle detection (algebraic, not DFS)
# ---------------------------------------------------------------------------

def test_unsat_pure_cycle_no_sources():
    # A->B->C->A: S_A >= S_A + 3 -- algebraic contradiction
    spec = {
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "B"], ["B", "C"], ["C", "A"]],
        "durations": {"A": 1, "B": 1, "C": 1},
        "deadline": 10,
    }
    r = solve_z3(spec)
    assert r.sat is False
    assert r.formal_record["unsat_type"] == "cycle"
    assert r.formal_record["critical_path_length"] is None
    assert r.model is None


def test_unsat_cycle_two_nodes():
    # A->B->A: S_A >= S_A + w(A)+w(B) -- minimal cycle
    spec = {
        "entities": ["A", "B"],
        "dependencies": [["A", "B"], ["B", "A"]],
        "durations": {"A": 2, "B": 3},
        "deadline": 100,
    }
    r = solve_z3(spec)
    assert r.sat is False
    assert r.formal_record["unsat_type"] == "cycle"
    assert r.formal_record["critical_path_length"] is None
    assert r.model is None


def test_unsat_cycle_reachable_from_source():
    # A->B->C->B: cycle reachable from source A
    spec = {
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "B"], ["B", "C"], ["C", "B"]],
        "durations": {"A": 1, "B": 1, "C": 1},
        "deadline": 10,
    }
    r = solve_z3(spec)
    assert r.sat is False
    assert r.formal_record["unsat_type"] == "cycle"
    assert r.formal_record["critical_path_length"] is None
    assert r.model is None


def test_unsat_isolated_cycle_component():
    # A->B (valid chain) alongside C->D->C (isolated cycle)
    spec = {
        "entities": ["A", "B", "C", "D"],
        "dependencies": [["A", "B"], ["C", "D"], ["D", "C"]],
        "durations": {"A": 1, "B": 2, "C": 1, "D": 1},
        "deadline": 10,
    }
    r = solve_z3(spec)
    assert r.sat is False
    assert r.formal_record["unsat_type"] == "cycle"
    assert r.formal_record["critical_path_length"] is None
    assert r.model is None


# ---------------------------------------------------------------------------
# Agreement with primary solver -- SAT twins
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
    cross = solve_z3(spec)
    assert cross.sat == primary.sat, (
        f"{entry['name']}: SAT mismatch -- primary={primary.sat} z3={cross.sat}"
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
    cross = solve_z3(spec)
    assert primary.sat is True, f"{entry['name']}: primary solver returned UNSAT on a catalog SAT entry"
    assert cross.formal_record["critical_path_length"] == primary.formal_record["critical_path_length"], (
        f"{entry['name']}: critical_path_length mismatch -- "
        f"primary={primary.formal_record['critical_path_length']} "
        f"z3={cross.formal_record['critical_path_length']}"
    )


@pytest.mark.parametrize("entry", _CATALOG, ids=[e["name"] for e in _CATALOG])
def test_sat_schedule_certified_by_verifier(entry):
    spec = {
        "entities": entry["entities"],
        "dependencies": entry["dependencies"],
        "durations": entry["durations"],
        "deadline": entry["deadline"],
    }
    r = solve_z3(spec)
    assert r.sat is True
    assert r.model is not None
    cv = verify_schedule(r.model, spec)
    assert cv["valid"] is True, (
        f"{entry['name']}: Z3 schedule failed certifying verifier: {cv.get('violation')}"
    )


# ---------------------------------------------------------------------------
# Agreement with primary solver -- UNSAT twins
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("entry", _CATALOG, ids=[e["name"] for e in _CATALOG])
def test_agreement_unsat_twin_sat_flag(entry):
    twin = entry["unsat_twin"]
    primary = _THEORY.solve(twin)
    cross = solve_z3(twin)
    assert cross.sat == primary.sat, (
        f"{entry['name']} unsat_twin: SAT mismatch -- primary={primary.sat} z3={cross.sat}"
    )


@pytest.mark.parametrize("entry", _CATALOG, ids=[e["name"] for e in _CATALOG])
def test_agreement_unsat_twin_is_unsat(entry):
    cross = solve_z3(entry["unsat_twin"])
    assert cross.sat is False, (
        f"{entry['name']} unsat_twin: Z3 solver returned SAT -- twin deadline too loose?"
    )
    assert cross.formal_record["unsat_type"] == "deadline_exceeded", (
        f"{entry['name']} unsat_twin: expected deadline_exceeded, got {cross.formal_record.get('unsat_type')!r}"
    )


# ---------------------------------------------------------------------------
# _validate_spec boundary tests
# ---------------------------------------------------------------------------

_MINIMAL_VALID = {
    "entities": ["A"],
    "dependencies": [],
    "durations": {"A": 1},
    "deadline": 1,
}


class TestValidateSpec:
    def test_missing_required_key_raises(self):
        spec = {k: v for k, v in _MINIMAL_VALID.items() if k != "deadline"}
        with pytest.raises(KeyError, match="deadline"):
            solve_z3(spec)

    def test_missing_dependencies_key_raises(self):
        spec = {k: v for k, v in _MINIMAL_VALID.items() if k != "dependencies"}
        with pytest.raises(KeyError, match="dependencies"):
            solve_z3(spec)

    def test_entities_not_sequence_raises(self):
        spec = {**_MINIMAL_VALID, "entities": 42}
        with pytest.raises(TypeError, match="entities"):
            solve_z3(spec)

    def test_entities_unhashable_element_raises(self):
        spec = {**_MINIMAL_VALID, "entities": [[]], "durations": {}}
        with pytest.raises(ValueError, match="unhashable"):
            solve_z3(spec)

    def test_duplicate_entities_raises(self):
        spec = {
            "entities": ["A", "A"],
            "dependencies": [],
            "durations": {"A": 1},
            "deadline": 1,
        }
        with pytest.raises(ValueError, match="duplicate"):
            solve_z3(spec)

    def test_deadline_bool_raises(self):
        spec = {**_MINIMAL_VALID, "deadline": True}
        with pytest.raises(TypeError, match="deadline"):
            solve_z3(spec)

    def test_deadline_below_one_raises(self):
        spec = {**_MINIMAL_VALID, "deadline": 0}
        with pytest.raises(ValueError, match="deadline"):
            solve_z3(spec)

    def test_durations_not_dict_raises(self):
        spec = {**_MINIMAL_VALID, "durations": [1]}
        with pytest.raises(TypeError, match="durations"):
            solve_z3(spec)

    def test_durations_missing_entity_raises(self):
        spec = {
            "entities": ["A", "B"],
            "dependencies": [],
            "durations": {"A": 1},
            "deadline": 1,
        }
        with pytest.raises(ValueError, match="durations"):
            solve_z3(spec)

    def test_durations_extra_key_raises(self):
        spec = {
            "entities": ["A"],
            "dependencies": [],
            "durations": {"A": 1, "Z": 1},
            "deadline": 1,
        }
        with pytest.raises(ValueError, match="durations"):
            solve_z3(spec)

    def test_duration_bool_raises(self):
        spec = {**_MINIMAL_VALID, "durations": {"A": True}}
        with pytest.raises(TypeError, match="duration"):
            solve_z3(spec)

    def test_duration_below_one_raises(self):
        spec = {**_MINIMAL_VALID, "durations": {"A": 0}}
        with pytest.raises(ValueError, match="duration"):
            solve_z3(spec)

    def test_dependency_wrong_shape_raises(self):
        spec = {
            "entities": ["A", "B", "C"],
            "dependencies": [["A", "B", "C"]],
            "durations": {"A": 1, "B": 1, "C": 1},
            "deadline": 3,
        }
        with pytest.raises(ValueError, match="2-element"):
            solve_z3(spec)

    def test_dependency_unknown_entity_raises(self):
        spec = {
            "entities": ["A", "B"],
            "dependencies": [["A", "Z"]],
            "durations": {"A": 1, "B": 1},
            "deadline": 2,
        }
        with pytest.raises(ValueError, match="undeclared"):
            solve_z3(spec)

    def test_dependency_unhashable_endpoint_raises(self):
        spec = {
            "entities": ["A", "B"],
            "dependencies": [[{}, "B"]],
            "durations": {"A": 1, "B": 1},
            "deadline": 2,
        }
        with pytest.raises(ValueError, match="unhashable"):
            solve_z3(spec)


# ---------------------------------------------------------------------------
# Boundary parity -- primary and Z3 must agree on boundary rejection
# ---------------------------------------------------------------------------

_PARITY_REJECTION_CASES = [
    pytest.param({**_MINIMAL_VALID, "deadline": 0}, id="deadline_below_one"),
    pytest.param({**_MINIMAL_VALID, "deadline": True}, id="deadline_bool"),
    pytest.param({**_MINIMAL_VALID, "durations": {"A": 0}}, id="duration_value_below_one"),
    pytest.param({**_MINIMAL_VALID, "durations": {"A": True}}, id="duration_value_bool"),
    pytest.param(
        {k: v for k, v in _MINIMAL_VALID.items() if k != "deadline"},
        id="missing_deadline_key",
    ),
    pytest.param(
        {k: v for k, v in _MINIMAL_VALID.items() if k != "dependencies"},
        id="missing_dependencies_key",
    ),
    pytest.param(
        {
            "entities": ["A", "B"],
            "dependencies": [["A", "B", "extra"]],
            "durations": {"A": 1, "B": 1},
            "deadline": 2,
        },
        id="dependency_wrong_shape",
    ),
    pytest.param(
        {
            "entities": ["A", "B"],
            "dependencies": [["A", "Z"]],
            "durations": {"A": 1, "B": 1},
            "deadline": 2,
        },
        id="dependency_unknown_entity",
    ),
    pytest.param({**_MINIMAL_VALID, "dependencies": None}, id="dependencies_none"),
    pytest.param(
        {**_MINIMAL_VALID, "entities": [[]], "durations": {}},
        id="entities_unhashable_element",
    ),
    pytest.param(
        {
            "entities": ["A", "B"],
            "dependencies": [[{}, "B"]],
            "durations": {"A": 1, "B": 1},
            "deadline": 1,
        },
        id="dependency_unhashable_endpoint",
    ),
    pytest.param(
        {
            "entities": ["A"],
            "dependencies": [],
            "durations": {"A": 1, "Z": 1},
            "deadline": 1,
        },
        id="durations_extra_key",
    ),
]


class TestBoundaryParity:
    """P6.6 [solver-consensus]: Z3 must not admit inputs that the primary rejects.

    Each case is an input that _THEORY.solve() rejects. The test asserts that
    solve_z3() also raises, confirming no permissive boundary divergence.
    """

    @pytest.mark.parametrize("bad_spec", _PARITY_REJECTION_CASES)
    def test_primary_and_z3_agree_on_boundary_rejection(self, bad_spec):
        with pytest.raises((ValueError, KeyError, TypeError)) as exc_primary:
            _THEORY.solve(bad_spec)
        with pytest.raises(exc_primary.type):
            solve_z3(bad_spec)


def test_solve_z3_unknown_propagates_as_runtime_error(monkeypatch):
    import theories.critical_path_scheduling.solver_z3 as z3_mod

    class _FakeOpt:
        def add(self, *_args):
            pass

        def minimize(self, *_args):
            pass

        def check(self):
            return z3_mod._z3_unknown

        def reason_unknown(self):
            return "timeout"

    monkeypatch.setattr(z3_mod, "Optimize", _FakeOpt)
    with pytest.raises(RuntimeError, match="unknown"):
        solve_z3(_MINIMAL_VALID)


def test_solve_z3_distinct_types_with_same_str_do_not_collide():
    # Entities 1 (int) and "1" (str) are distinct; Z3 Int variable names must not collide
    spec = {
        "entities": [1, "1"],
        "dependencies": [[1, "1"]],
        "durations": {1: 2, "1": 3},
        "deadline": 5,
    }
    res = solve_z3(spec)
    assert res.sat is True
    assert res.formal_record["critical_path_length"] == 5


@pytest.mark.parametrize(
    "bad_sem",
    [
        {"dependency_direction": "start_to_start"},
        {"deadline_inclusive": False},
        {"unlimited_parallelism": False},
        {"unknown_rule": True},
    ],
)
def test_solve_z3_rejects_contradictory_semantics(bad_sem):
    with pytest.raises(ValueError, match="semantics"):
        solve_z3({**_MINIMAL_VALID, "semantics": bad_sem})
