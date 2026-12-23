"""
Tests for the certifying verifier (certifying_verifier.py).

Validates:
  - Variant B (verify_schedule, verify_unsat_path): valid certificates, constraint 1/2/3
    violations, spec boundary hardening (semantics, unhashables, mixed-type diff sorting)
  - Variant A (verify_candidate): valid SAT/UNSAT specs, catalog sweep, MacroDAG merged units,
    CPM tightness, cross-modality contamination, semantics backwards-compatibility &
    (False, reason) rejection, never-raises on malformed/missing/bool/unhashable inputs
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from theories.critical_path_scheduling.certifying_verifier import (
    verify_candidate,
    verify_schedule,
    verify_unsat_path,
)

_ROOT = Path(__file__).resolve().parents[3]
_CATALOG_PATH = _ROOT / "catalogs" / "critical_path_scheduling" / "canonical.json"
_CATALOG = json.loads(_CATALOG_PATH.read_text(encoding="utf-8"))
_MACRO_DAG_DIR = _ROOT / "generated" / "macro_dag"

_SPEC_LINEAR = {
    "entities": ["A", "B", "C"],
    "dependencies": [["A", "B"], ["B", "C"]],
    "durations": {"A": 3, "B": 4, "C": 2},
    "deadline": 9,
}

_SCHEDULE_VALID = {"A": 0, "B": 3, "C": 7}  # finishes: A=3, B=7, C=9 <= 9

_CERTIFIED_SAT: dict[str, Any] = {
    "theory": "critical_path_scheduling",
    "entities": ["A", "B", "C"],
    "dependencies": [["A", "B"], ["B", "C"]],
    "durations": {"A": 3, "B": 4, "C": 2},
    "deadline": 9,
    "critical_path_length": 9,
    "critical_path": ["A", "B", "C"],
    "Order": ["A", "B", "C"],
    "sat_certificate": {
        "type": "schedule",
        "schedule": {"A": 0, "B": 3, "C": 7},
        "makespan": 9,
    },
    "unsat_certificate": None,
    "sat": True,
}

_CERTIFIED_UNSAT: dict[str, Any] = {
    "theory": "critical_path_scheduling",
    "entities": ["A", "B", "C"],
    "dependencies": [["A", "B"], ["B", "C"]],
    "durations": {"A": 3, "B": 4, "C": 2},
    "deadline": 8,
    "critical_path_length": 9,
    "critical_path": ["A", "B", "C"],
    "Order": None,
    "sat_certificate": None,
    "unsat_certificate": {
        "type": "deadline_exceeded",
        "critical_path": ["A", "B", "C"],
        "critical_path_duration": 9,
        "proof": "critical path duration 9 exceeds deadline 8",
    },
    "sat": False,
}


# ---------------------------------------------------------------------------
# verify_schedule: accepts valid schedules
# ---------------------------------------------------------------------------

def test_accepts_valid_schedule():
    result = verify_schedule(_SCHEDULE_VALID, _SPEC_LINEAR)
    assert result["valid"] is True


def test_accepts_slack_schedule():
    spec = {
        "entities": ["A", "B"],
        "dependencies": [["A", "B"]],
        "durations": {"A": 2, "B": 3},
        "deadline": 10,
    }
    schedule = {"A": 1, "B": 4}  # A finishes at 3, B starts at 4>=3 OK, B finishes at 7<=10
    result = verify_schedule(schedule, spec)
    assert result["valid"] is True


def test_accepts_single_node():
    spec = {"entities": ["V"], "dependencies": [], "durations": {"V": 3}, "deadline": 3}
    result = verify_schedule({"V": 0}, spec)
    assert result["valid"] is True


def test_accepts_parallel_chains():
    spec = {
        "entities": ["A1", "A2", "B1", "B2"],
        "dependencies": [["A1", "A2"], ["B1", "B2"]],
        "durations": {"A1": 3, "A2": 4, "B1": 2, "B2": 1},
        "deadline": 7,
    }
    schedule = {"A1": 0, "A2": 3, "B1": 0, "B2": 2}
    result = verify_schedule(schedule, spec)
    assert result["valid"] is True


def test_accepts_diamond_schedule():
    spec = {
        "entities": ["A", "B", "C", "D"],
        "dependencies": [["A", "B"], ["A", "C"], ["B", "D"], ["C", "D"]],
        "durations": {"A": 2, "B": 5, "C": 1, "D": 2},
        "deadline": 9,
    }
    schedule = {"A": 0, "B": 2, "C": 2, "D": 7}
    result = verify_schedule(schedule, spec)
    assert result["valid"] is True


# ---------------------------------------------------------------------------
# verify_schedule: rejects constraint 1/2/3 violations and coverage mismatches
# ---------------------------------------------------------------------------

def test_rejects_negative_start_time():
    bad = dict(_SCHEDULE_VALID)
    bad["A"] = -1
    result = verify_schedule(bad, _SPEC_LINEAR)
    assert result["valid"] is False
    assert result["constraint"] == 1


def test_rejects_precedence_violation_direct():
    bad = {"A": 0, "B": 2, "C": 7}  # A finishes at 3, B must start >= 3
    result = verify_schedule(bad, _SPEC_LINEAR)
    assert result["valid"] is False
    assert result["constraint"] == 2


def test_rejects_reversed_dependency():
    bad = {"A": 5, "B": 1, "C": 7}  # B=1 < A+w(A)=5+3=8
    result = verify_schedule(bad, _SPEC_LINEAR)
    assert result["valid"] is False
    assert result["constraint"] == 2


def test_rejects_task_finishing_after_deadline():
    bad = {"A": 0, "B": 3, "C": 9}
    result = verify_schedule(bad, _SPEC_LINEAR)
    assert result["valid"] is False
    assert result["constraint"] == 3


def test_rejects_first_task_misses_deadline():
    spec = {"entities": ["V"], "dependencies": [], "durations": {"V": 5}, "deadline": 4}
    result = verify_schedule({"V": 0}, spec)
    assert result["valid"] is False
    assert result["constraint"] == 3


def test_rejects_missing_entity():
    bad = {"A": 0, "B": 3}  # C missing
    result = verify_schedule(bad, _SPEC_LINEAR)
    assert result["valid"] is False
    assert result["constraint"] is None


def test_rejects_extra_entity():
    bad = {"A": 0, "B": 3, "C": 7, "X": 0}  # X not in spec
    result = verify_schedule(bad, _SPEC_LINEAR)
    assert result["valid"] is False
    assert result["constraint"] is None


# ---------------------------------------------------------------------------
# verify_unsat_path: accepts and rejects
# ---------------------------------------------------------------------------

def test_accepts_valid_unsat_path():
    spec = {**_SPEC_LINEAR, "deadline": 8}
    result = verify_unsat_path(["A", "B", "C"], spec)
    assert result["valid"] is True


def test_accepts_partial_path_exceeding_deadline():
    spec = {**_SPEC_LINEAR, "deadline": 6}
    result = verify_unsat_path(["A", "B"], spec)
    assert result["valid"] is True


def test_rejects_path_with_nonexistent_edge():
    spec = {**_SPEC_LINEAR, "deadline": 8}
    result = verify_unsat_path(["A", "C"], spec)  # A->C is not an edge
    assert result["valid"] is False


def test_rejects_path_not_exceeding_deadline():
    spec = {**_SPEC_LINEAR, "deadline": 10}
    result = verify_unsat_path(["A", "B", "C"], spec)
    assert result["valid"] is False


# ---------------------------------------------------------------------------
# Variant B spec boundary hardening (semantics, unhashable, mixed-type diffs)
# ---------------------------------------------------------------------------

def test_split_graders_reject_contradictory_semantics():
    bad_spec = {**_SPEC_LINEAR, "semantics": {"deadline_inclusive": False}}
    with pytest.raises(ValueError, match="semantics"):
        verify_schedule(_SCHEDULE_VALID, bad_spec)
    with pytest.raises(ValueError, match="semantics"):
        verify_unsat_path(["A", "B", "C"], bad_spec)


def test_split_graders_reject_unhashable_spec_entities_and_deps_with_value_error():
    with pytest.raises(ValueError, match="hashable"):
        verify_schedule({}, {"entities": [[]], "durations": {}, "deadline": 1})
    with pytest.raises(ValueError, match="hashable"):
        verify_schedule(
            {"A": 0, "B": 0},
            {"entities": ["A", "B"], "durations": {"A": 1, "B": 1}, "deadline": 2, "dependencies": [[{}, "B"]]},
        )


def test_split_graders_mixed_type_diff_sorting():
    spec: dict[str, Any] = {"entities": [0, "A"], "dependencies": [], "durations": {0: 1, "A": 1}, "deadline": 2}
    res = verify_schedule({0: 0, "B": 0}, spec)
    assert res["valid"] is False


# ---------------------------------------------------------------------------
# Variant A: verify_candidate (full-spec pure-Python verifier)
# ---------------------------------------------------------------------------

def test_verify_candidate_accepts_valid_sat_and_unsat():
    assert verify_candidate(_CERTIFIED_SAT) == (True, "")
    assert verify_candidate(_CERTIFIED_UNSAT) == (True, "")


@pytest.mark.parametrize("entry", _CATALOG, ids=[e["name"] for e in _CATALOG])
def test_verify_candidate_accepts_all_catalog_entries(entry: dict[str, Any]):
    ok, reason = verify_candidate(entry)
    assert ok is True, f"{entry['name']}: {reason}"


def test_verify_candidate_accepts_macro_dag_units():
    for path in sorted(_MACRO_DAG_DIR.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        for uid, unit_spec in data["unit_specs"].items():
            if unit_spec.get("theory") == "critical_path_scheduling":
                merged = {**unit_spec, **data["formal_records"][uid]}
                ok, reason = verify_candidate(merged)
                assert ok is True, f"{path.name} ({uid}): {reason}"


def test_verify_candidate_semantics_backwards_compat_and_explicit():
    assert verify_candidate(_CERTIFIED_SAT) == (True, "")
    explicit = {
        **_CERTIFIED_SAT,
        "semantics": {
            "dependency_direction": "finish_to_start",
            "deadline_inclusive": True,
            "unlimited_parallelism": True,
        },
    }
    assert verify_candidate(explicit) == (True, "")


@pytest.mark.parametrize(
    "bad_sem",
    [
        "finish_to_start",
        {"dependency_direction": "start_to_start"},
        {"dependency_direction": 1},
        {"deadline_inclusive": False},
        {"deadline_inclusive": 1},
        {"unlimited_parallelism": False},
        {"unlimited_parallelism": "yes"},
        {"unknown_flag": True},
    ],
)
def test_verify_candidate_rejects_bad_semantics_without_raising(bad_sem: Any):
    ok, reason = verify_candidate({**_CERTIFIED_SAT, "semantics": bad_sem})
    assert ok is False
    assert "semantics" in reason


def test_verify_candidate_rejects_cpm_slack_and_cycles():
    slack_spec: dict[str, Any] = {
        "theory": "critical_path_scheduling",
        "entities": ["A", "B"],
        "dependencies": [],
        "durations": {"A": 5, "B": 1},
        "deadline": 5,
        "critical_path_length": 5,
        "critical_path": ["A"],
        "Order": ["A", "B"],
        "sat_certificate": {"type": "schedule", "schedule": {"A": 0, "B": 2}, "makespan": 5},
        "unsat_certificate": None,
        "sat": True,
    }
    ok, reason = verify_candidate(slack_spec)
    assert ok is False
    assert "tightness" in reason

    cyclic = {
        **_CERTIFIED_SAT,
        "dependencies": [["A", "B"], ["B", "C"], ["C", "A"]],
    }
    ok_cyc, reason_cyc = verify_candidate(cyclic)
    assert ok_cyc is False
    assert "cycle" in reason_cyc


@pytest.mark.parametrize(
    "bad_candidate",
    [
        None,
        42,
        "not_a_dict",
        [],
        {},
        {**_CERTIFIED_SAT, "theory": "step_precedence"},
        {**_CERTIFIED_SAT, "entities": []},
        {**_CERTIFIED_SAT, "entities": "ABC"},
        {**_CERTIFIED_SAT, "entities": [["A"], "B", "C"]},
        {**_CERTIFIED_SAT, "entities": ["A", "A", "C"]},
        {**_CERTIFIED_SAT, "durations": {"A": True, "B": 4, "C": 2}},
        {**_CERTIFIED_SAT, "durations": {"A": 0, "B": 4, "C": 2}},
        {**_CERTIFIED_SAT, "durations": {"A": 3, "B": 4}},
        {**_CERTIFIED_SAT, "deadline": True},
        {**_CERTIFIED_SAT, "deadline": 0},
        {**_CERTIFIED_SAT, "dependencies": None},
        {**_CERTIFIED_SAT, "dependencies": [["A"]]},
        {**_CERTIFIED_SAT, "dependencies": [[{}, "B"]]},
        {**_CERTIFIED_SAT, "dependencies": [["A", "A"]]},
        {**_CERTIFIED_SAT, "dependencies": [["A", "B"], ["A", "B"]]},
        {**_CERTIFIED_SAT, "dependencies": [["A", "GHOST"]]},
        {**_CERTIFIED_SAT, "sat": 1},
        {**_CERTIFIED_SAT, "critical_path_length": True},
        {**_CERTIFIED_SAT, "critical_path_length": 10},
        {**_CERTIFIED_SAT, "critical_path": [["A"], "B", "C"]},
        {**_CERTIFIED_SAT, "critical_path": ["A", "B", "A"]},
        {**_CERTIFIED_SAT, "critical_path": ["A", "C"]},
        {**_CERTIFIED_SAT, "Order": [["A"], "B", "C"]},
        {**_CERTIFIED_SAT, "Order": ["B", "A", "C"]},
        {**_CERTIFIED_SAT, "sat_certificate": None},
        {**_CERTIFIED_SAT, "sat_certificate": {"type": "schedule", "schedule": {"A": True, "B": 3, "C": 7}, "makespan": 9}},
        {**_CERTIFIED_SAT, "sat_certificate": {"type": "schedule", "schedule": {"A": 0, "B": 3, "C": 7}, "makespan": True}},
        {**_CERTIFIED_SAT, "unsat_certificate": _CERTIFIED_UNSAT["unsat_certificate"]},
        {**_CERTIFIED_SAT, "n": True},
        {**_CERTIFIED_SAT, "n": 99},
        {**_CERTIFIED_UNSAT, "deadline": 9},
        {**_CERTIFIED_UNSAT, "sat_certificate": _CERTIFIED_SAT["sat_certificate"]},
        {**_CERTIFIED_UNSAT, "Order": ["A", "B", "C"]},
        {**_CERTIFIED_UNSAT, "unsat_certificate": None},
        {**_CERTIFIED_UNSAT, "unsat_certificate": {"type": "deadline_exceeded", "critical_path": [[{}]], "critical_path_duration": 9, "proof": "p"}},
        {**_CERTIFIED_UNSAT, "unsat_certificate": {"type": "deadline_exceeded", "critical_path": ["A", "B", "C"], "critical_path_duration": True, "proof": "p"}},
        {**_CERTIFIED_SAT, "unsat_twin": "bad"},
        {**_CERTIFIED_SAT, "unsat_twin": {"entities": [["A"]], "durations": {"A": 3}, "dependencies": [], "deadline": 2}},
        {**_CERTIFIED_SAT, "unsat_twin": {"entities": ["A", "B", "C"], "durations": {"A": 3, "B": 4, "C": 2}, "dependencies": [["A", "B"], ["B", "C"]], "deadline": 9}},
        {**_CERTIFIED_SAT, "unsat_twin": {"entities": ["A", "B", "C"], "durations": {"A": 3, "B": 4, "C": 2}, "dependencies": [["A", "B"], ["B", "C"]], "deadline": 8, "semantics": {"deadline_inclusive": False}}},
    ],
)
def test_verify_candidate_never_raises_on_malformed_inputs(bad_candidate: Any):
    ok, reason = verify_candidate(copy.deepcopy(bad_candidate))
    assert ok is False
    assert isinstance(reason, str) and len(reason) > 0
