"""
Unit tests for theories/critical_path_scheduling/verifier.py (Pattern 1 multi-solver consensus).

Covers:
  - 3-solver consensus agreement (SAT, UNSAT-deadline, UNSAT-cycle)
  - Single-engine inconclusive degradation (Z3 RuntimeError/Z3Exception, BF RuntimeError/BF_CAP, NX None)
  - All-engines inconclusive -> RuntimeError
  - Disagreement detection (sat verdict, critical_path_length with None sentinel preservation,
    stored critical_path_length, stored sat flag)
  - Tri-state require_cert behavior (SKIPPED vs PASS vs FAIL) on SAT, UNSAT-deadline, and cyclic UNSAT
  - SAT & UNSAT certificate/witness tamper checks (never-raises on malformed/bool/unhashables)
  - Boundary validation (missing keys, non-dict, bool-as-int, < 1, unhashables, domain mismatch,
    bad sat flag, malformed unsat_twin, contradictory semantics)
  - Presentation crash immunity (integer entity IDs, mixed-type diff sorting)
"""

from __future__ import annotations

import copy
from typing import Any
from unittest.mock import patch

import pytest
import z3

from theories.base import SolveResult
from theories.critical_path_scheduling import verifier
from theories.critical_path_scheduling.solver_bf import BF_CAP
from theories.critical_path_scheduling.verifier import verify

_SAT_SPEC: dict[str, Any] = {
    "theory": "critical_path_scheduling",
    "entities": ["A", "B", "C"],
    "dependencies": [["A", "B"], ["B", "C"]],
    "durations": {"A": 3, "B": 4, "C": 2},
    "deadline": 9,
}

_UNSAT_DEADLINE_SPEC: dict[str, Any] = {
    **_SAT_SPEC,
    "deadline": 8,
}

_UNSAT_CYCLE_SPEC: dict[str, Any] = {
    "theory": "critical_path_scheduling",
    "entities": ["A", "B", "C"],
    "dependencies": [["A", "B"], ["B", "C"], ["C", "A"]],
    "durations": {"A": 1, "B": 1, "C": 1},
    "deadline": 5,
}

_CERTIFIED_SAT: dict[str, Any] = {
    **_SAT_SPEC,
    "sat": True,
    "critical_path_length": 9,
    "critical_path": ["A", "B", "C"],
    "Order": ["A", "B", "C"],
    "sat_certificate": {
        "type": "schedule",
        "schedule": {"A": 0, "B": 3, "C": 7},
        "makespan": 9,
    },
}

_CERTIFIED_UNSAT: dict[str, Any] = {
    **_UNSAT_DEADLINE_SPEC,
    "sat": False,
    "critical_path_length": 9,
    "critical_path": ["A", "B", "C"],
    "unsat_certificate": {
        "type": "deadline_exceeded",
        "critical_path": ["A", "B", "C"],
        "critical_path_duration": 9,
        "proof": "critical path duration 9 exceeds deadline 8",
    },
    "unsat_twin": {
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "B"], ["B", "C"]],
        "durations": {"A": 3, "B": 4, "C": 2},
        "deadline": 8,
    },
}


# ---------------------------------------------------------------------------
# Multi-solver consensus agreement
# ---------------------------------------------------------------------------


def test_verify_sat_consensus_agrees(capsys: pytest.CaptureFixture[str]) -> None:
    assert verify(_SAT_SPEC, name="chain-sat") is True
    out = capsys.readouterr().out
    assert "[PASS] chain-sat" in out
    assert "NetworkX*" in out
    assert "Z3" in out
    assert "BF-DFS" in out


def test_verify_unsat_deadline_consensus_agrees(capsys: pytest.CaptureFixture[str]) -> None:
    assert verify(_UNSAT_DEADLINE_SPEC, name="chain-unsat-dl") is True
    out = capsys.readouterr().out
    assert "[PASS] chain-unsat-dl" in out


def test_verify_unsat_cycle_consensus_agrees(capsys: pytest.CaptureFixture[str]) -> None:
    assert verify(_UNSAT_CYCLE_SPEC, name="chain-unsat-cycle") is True
    out = capsys.readouterr().out
    assert "[PASS] chain-unsat-cycle" in out
    assert "n/a (cycle)" in out


# ---------------------------------------------------------------------------
# Inconclusive degradation & total engine exhaustion
# ---------------------------------------------------------------------------


def test_verify_z3_inconclusive_runtime_error_falls_back(capsys: pytest.CaptureFixture[str]) -> None:
    with patch.object(verifier, "solve_z3", side_effect=RuntimeError("unknown")):
        assert verify(_SAT_SPEC, name="z3-timeout") is True
    out = capsys.readouterr().out
    assert "[PASS] z3-timeout" in out
    assert "INCONCLUSIVE" in out


def test_verify_z3_exception_falls_back() -> None:
    with patch.object(verifier, "solve_z3", side_effect=z3.Z3Exception("solver error")):
        assert verify(_SAT_SPEC, name="z3-exc") is True


def test_verify_bf_inconclusive_on_bf_cap_exceeded(capsys: pytest.CaptureFixture[str]) -> None:
    n = BF_CAP + 1
    entities = [f"step_{i}" for i in range(n)]
    deps = [[entities[i], entities[i + 1]] for i in range(n - 1)]
    durations = {e: 1 for e in entities}
    large_spec: dict[str, Any] = {
        "entities": entities,
        "dependencies": deps,
        "durations": durations,
        "deadline": n,
    }
    assert verify(large_spec, name="large-bf-cap") is True
    out = capsys.readouterr().out
    assert "[PASS] large-bf-cap" in out
    assert "INCONCLUSIVE" in out


def test_verify_nx_inconclusive_falls_back_to_z3_and_bf(capsys: pytest.CaptureFixture[str]) -> None:
    with patch.object(verifier, "_nx_solve", return_value=(None, None)):
        assert verify(_CERTIFIED_SAT, name="nx-inconclusive", require_cert=True) is True
    out = capsys.readouterr().out
    assert "[PASS] nx-inconclusive" in out
    assert "INCONCLUSIVE" in out


def test_verify_all_engines_inconclusive_raises_runtime_error() -> None:
    bf_stub = SolveResult(sat=None, model=None, formal_record={})  # type: ignore[arg-type]
    with (
        patch.object(verifier, "_nx_solve", return_value=(None, None)),
        patch.object(verifier, "_z3_solve", return_value=(None, None, False)),
        patch.object(verifier, "solve_bf", return_value=bf_stub),
    ):
        with pytest.raises(RuntimeError, match="All verification engines inconclusive"):
            verify(_SAT_SPEC, name="all-inconclusive")


# ---------------------------------------------------------------------------
# Disagreement detection & metric sentinel preservation
# ---------------------------------------------------------------------------


def test_verify_detects_sat_disagreement() -> None:
    with (
        patch.object(verifier, "_nx_solve", return_value=(True, 9)),
        patch.object(verifier, "_z3_solve", return_value=(False, 9, True)),
        patch.object(verifier, "_bf_solve", return_value=(True, 9, True)),
    ):
        assert verify(_SAT_SPEC, name="sat-disagree") is False


@pytest.mark.parametrize(
    "z3_cp,bf_cp",
    [(8, 9), (None, 9), (9, None)],
)
def test_verify_detects_critical_path_length_disagreement_preserving_none(
    z3_cp: int | None, bf_cp: int | None
) -> None:
    with (
        patch.object(verifier, "_nx_solve", return_value=(False, 9)),
        patch.object(verifier, "_z3_solve", return_value=(False, z3_cp, True)),
        patch.object(verifier, "_bf_solve", return_value=(False, bf_cp, True)),
    ):
        assert verify(_UNSAT_DEADLINE_SPEC, name="cp-disagree") is False


def test_verify_detects_stored_critical_path_length_mismatch() -> None:
    spec = {**_CERTIFIED_SAT, "critical_path_length": 10}
    assert verify(spec, name="stored-cp-mismatch", require_cert=False) is False


def test_verify_detects_stored_sat_flag_mismatch() -> None:
    assert verify({**_CERTIFIED_SAT, "sat": False}, require_cert=False) is False
    assert verify({**_CERTIFIED_UNSAT, "sat": True}, require_cert=False) is False


# ---------------------------------------------------------------------------
# Tri-state require_cert & certificate checks
# ---------------------------------------------------------------------------


def test_verify_require_cert_false_skips_missing_certs(capsys: pytest.CaptureFixture[str]) -> None:
    spec = {**_SAT_SPEC, "critical_path_length": 9}
    assert verify(spec, name="skip-certs", require_cert=False) is True
    out = capsys.readouterr().out
    assert "SKIPPED" in out


def test_verify_require_cert_true_rejects_missing_certs() -> None:
    assert verify(_SAT_SPEC, require_cert=True) is False
    assert verify(_UNSAT_DEADLINE_SPEC, require_cert=True) is False
    assert verify({**_SAT_SPEC, "critical_path_length": 9}, require_cert=True) is False
    assert verify({**_UNSAT_DEADLINE_SPEC, "critical_path_length": 9}, require_cert=True) is False


def test_verify_require_cert_true_accepts_certified_sat_and_unsat() -> None:
    assert verify(_CERTIFIED_SAT, require_cert=True) is True
    assert verify(_CERTIFIED_UNSAT, require_cert=True) is True


def test_verify_require_cert_true_rejects_cyclic_unsat_as_inapplicable(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert verify(_UNSAT_CYCLE_SPEC, name="cycle-cert", require_cert=True) is False
    out = capsys.readouterr().out
    assert "inapplicable" in out


@pytest.mark.parametrize(
    "override",
    [
        {"critical_path": []},
        {"critical_path": "not-a-list"},
        {"critical_path": [["A"], "B", "C"]},
        {"critical_path": ["A", "B", "GHOST"]},
        {"critical_path": ["A", "B", "A"]},
        {"critical_path": ["A", "C"]},
        {"critical_path": ["A", "B"]},  # sum 7 != 9
        {"Order": "not-a-list"},
        {"Order": [["A"], "B", "C"]},
        {"Order": ["A", "B"]},
        {"Order": ["B", "A", "C"]},
        {"sat_certificate": "not-a-dict"},
        {"sat_certificate": {"type": "wrong", "schedule": {"A": 0, "B": 3, "C": 7}, "makespan": 9}},
        {"sat_certificate": {"schedule": "not-a-dict"}},
        {"sat_certificate": {"schedule": {"A": 0, "B": 3}}},
        {"sat_certificate": {"schedule": {"A": True, "B": 3, "C": 7}}},
        {"sat_certificate": {"schedule": {"A": -1, "B": 3, "C": 7}}},
        {"sat_certificate": {"schedule": {"A": 0, "B": 2, "C": 7}}},  # precedence violated
        {"sat_certificate": {"schedule": {"A": 0, "B": 3, "C": 8}}},  # deadline violated
        {"sat_certificate": {"schedule": {"A": 0, "B": 3, "C": 7}, "makespan": True}},
        {"sat_certificate": {"schedule": {"A": 0, "B": 3, "C": 7}, "makespan": 10}},
    ],
)
def test_verify_rejects_tampered_sat_certificates_without_raising(override: dict[str, Any]) -> None:
    spec = {**_CERTIFIED_SAT, **override}
    assert verify(spec, require_cert=True) is False


@pytest.mark.parametrize(
    "override",
    [
        {"unsat_certificate": "not-a-dict"},
        {"unsat_certificate": {"type": "schedule", "critical_path": ["A", "B", "C"]}},
        {"unsat_certificate": {"critical_path": []}},
        {"unsat_certificate": {"critical_path": [["A"], "B", "C"]}},
        {"unsat_certificate": {"critical_path": ["A", "GHOST"]}},
        {"unsat_certificate": {"critical_path": ["A", "B", "A"]}},
        {"unsat_certificate": {"critical_path": ["A", "C"]}},
        {"unsat_certificate": {"critical_path": ["A", "B", "C"], "critical_path_duration": True}},
        {"unsat_certificate": {"critical_path": ["A", "B", "C"], "critical_path_duration": 10}},
        {"unsat_certificate": {"critical_path": ["A", "B"]}},  # weight 7 <= twin deadline 8
    ],
)
def test_verify_rejects_tampered_unsat_certificates_without_raising(override: dict[str, Any]) -> None:
    spec = copy.deepcopy(_CERTIFIED_UNSAT)
    spec.update(override)
    assert verify(spec, require_cert=True) is False


# ---------------------------------------------------------------------------
# Boundary validation & presentation safety
# ---------------------------------------------------------------------------


def test_verify_missing_key_raises_key_error() -> None:
    bad = {k: v for k, v in _SAT_SPEC.items() if k != "deadline"}
    with pytest.raises(KeyError, match="deadline"):
        verify(bad)


@pytest.mark.parametrize(
    "bad_spec",
    [
        "not-a-dict",
        {**_SAT_SPEC, "entities": "ABC"},
        {**_SAT_SPEC, "entities": [["A"], "B", "C"]},
        {**_SAT_SPEC, "entities": ["A", "A", "C"]},
        {**_SAT_SPEC, "durations": "not-a-dict"},
        {**_SAT_SPEC, "durations": {"A": 3, "B": 4}},
        {**_SAT_SPEC, "durations": {"A": True, "B": 4, "C": 2}},
        {**_SAT_SPEC, "durations": {"A": 0, "B": 4, "C": 2}},
        {**_SAT_SPEC, "deadline": True},
        {**_SAT_SPEC, "deadline": 0},
        {**_SAT_SPEC, "dependencies": "bad"},
        {**_SAT_SPEC, "dependencies": [["A"]]},
        {**_SAT_SPEC, "dependencies": [[{}, "B"]]},
        {**_SAT_SPEC, "dependencies": [["A", "GHOST"]]},
        {**_SAT_SPEC, "critical_path_length": True},
        {**_SAT_SPEC, "critical_path_length": -1},
        {**_SAT_SPEC, "sat": 1},
        {**_SAT_SPEC, "unsat_twin": "bad"},
        {**_SAT_SPEC, "unsat_twin": {"deadline": True}},
        {**_SAT_SPEC, "unsat_twin": {"deadline": -1}},
    ],
)
def test_verify_boundary_rejects_malformed_spec_with_value_error(bad_spec: Any) -> None:
    with pytest.raises(ValueError):
        verify(bad_spec)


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
def test_verify_rejects_contradictory_semantics(bad_sem: Any) -> None:
    with pytest.raises(ValueError, match="semantics"):
        verify({**_SAT_SPEC, "semantics": bad_sem})


def test_verify_accepts_canonical_semantics() -> None:
    spec = {
        **_SAT_SPEC,
        "semantics": {
            "dependency_direction": "finish_to_start",
            "deadline_inclusive": True,
            "unlimited_parallelism": True,
        },
    }
    assert verify(spec, name="canonical-sem") is True


def test_verify_integer_entities_and_mixed_type_diff_presentation_safe(
    capsys: pytest.CaptureFixture[str],
) -> None:
    int_spec: dict[str, Any] = {
        "entities": [0, 1, 2],
        "dependencies": [[0, 1], [1, 2]],
        "durations": {0: 3, 1: 4, 2: 2},
        "deadline": 9,
    }
    assert verify(int_spec, name="int-entities") is True
    assert "[PASS] int-entities" in capsys.readouterr().out

    with pytest.raises(ValueError, match="missing entities"):
        verify({
            "entities": [0, "A"],
            "durations": {0: 1},
            "deadline": 1,
        })
