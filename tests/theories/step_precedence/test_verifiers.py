"""
Unit tests for theories/step_precedence/verifier.py (Pattern 1 multi-solver consensus).

Covers:
  - Multi-solver consensus agreement (NetworkX + graphlib) on SAT and UNSAT
  - Single-engine inconclusive fallback and total engine exhaustion RuntimeError
  - SAT, N_ord, and longest_path_hops disagreements with None sentinel preservation
  - Tri-state require_cert behavior (SKIPPED vs PASS vs FAIL) on SAT and UNSAT
  - sat_certificate enum validation and contradiction detection
  - Non-raising SAT metric/Order checks and UNSAT cycle/cross-modality checks
  - Boundary validation (missing keys, non-list, empty, duplicates, unhashables, semantics)
  - Presentation crash immunity with integer entity IDs
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from theories.step_precedence import verifier
from theories.step_precedence.verifier import verify

_ROOT = Path(__file__).resolve().parents[3]
_CATALOG_PATH = _ROOT / "catalogs" / "step_precedence" / "canonical.json"

_LINEAR_SAT: dict[str, Any] = {
    "theory": "step_precedence",
    "entities": ["A", "B", "C"],
    "dependencies": [["A", "B"], ["B", "C"]],
}

_DIAMOND_SAT: dict[str, Any] = {
    "theory": "step_precedence",
    "entities": ["A", "B", "C", "D"],
    "dependencies": [["A", "B"], ["A", "C"], ["B", "D"], ["C", "D"]],
}

_CYCLE_UNSAT: dict[str, Any] = {
    "theory": "step_precedence",
    "entities": ["A", "B", "C"],
    "dependencies": [["A", "B"], ["B", "C"], ["C", "A"]],
}

_CERTIFIED_SAT: dict[str, Any] = {
    **_LINEAR_SAT,
    "sat": True,
    "is_dag": True,
    "N_ord": 1,
    "Order": ["A", "B", "C"],
    "longest_path_hops": 2,
    "sat_certificate": "SAT",
    "unsat_certificate": None,
}

_CERTIFIED_UNSAT: dict[str, Any] = {
    **_CYCLE_UNSAT,
    "sat": False,
    "is_dag": False,
    "N_ord": None,
    "Order": None,
    "longest_path_hops": None,
    "sat_certificate": None,
    "unsat_certificate": {
        "type": "cycle",
        "cycle": [["A", "B"], ["B", "C"], ["C", "A"]],
        "proof": "directed cycle A->B->C->A",
    },
}


# ---------------------------------------------------------------------------
# Multi-solver consensus agreement
# ---------------------------------------------------------------------------


def test_verify_sat_consensus_agrees(capsys):
    assert verify(_LINEAR_SAT, name="linear-sat") is True
    out = capsys.readouterr().out
    assert "[PASS] linear-sat" in out
    assert "SKIPPED" in out


def test_verify_diamond_sat_consensus_agrees():
    assert verify(_DIAMOND_SAT, name="diamond-sat") is True


def test_verify_unsat_consensus_agrees():
    assert verify(_CYCLE_UNSAT, name="cycle-unsat") is True


def test_verify_self_loop_unsat_consensus_agrees():
    spec = {"entities": ["A", "B"], "dependencies": [["A", "A"]]}
    assert verify(spec, name="self-loop") is True


# ---------------------------------------------------------------------------
# Single-engine inconclusive fallback & total exhaustion
# ---------------------------------------------------------------------------


def test_verify_nx_inconclusive_falls_back_to_graphlib(capsys):
    with patch.object(verifier, "_nx_solve", return_value=(None, None, None, False)):
        assert verify(_LINEAR_SAT, name="nx-inconclusive") is True
    out = capsys.readouterr().out
    assert "[PASS] nx-inconclusive" in out
    assert "INCONCLUSIVE" in out


def test_verify_gl_inconclusive_falls_back_to_nx(capsys):
    with patch.object(verifier, "_gl_solve", return_value=(None, None, None, False)):
        assert verify(_CYCLE_UNSAT, name="gl-inconclusive") is True
    out = capsys.readouterr().out
    assert "[PASS] gl-inconclusive" in out
    assert "INCONCLUSIVE" in out


def test_verify_solver_runtime_error_degrades_gracefully():
    with patch.object(
        verifier.StepPrecedenceTheory, "solve", side_effect=RuntimeError("timeout")
    ):
        assert verify(_LINEAR_SAT, name="nx-runtime-err") is True


def test_verify_all_engines_inconclusive_raises_runtime_error():
    with (
        patch.object(verifier, "_nx_solve", return_value=(None, None, None, False)),
        patch.object(verifier, "_gl_solve", return_value=(None, None, None, False)),
    ):
        with pytest.raises(RuntimeError, match="All verification engines inconclusive"):
            verify(_LINEAR_SAT, name="all-inconclusive")


# ---------------------------------------------------------------------------
# Disagreement detection & metric sentinel preservation
# ---------------------------------------------------------------------------


def test_verify_detects_sat_disagreement():
    with (
        patch.object(verifier, "_nx_solve", return_value=(True, 1, 2, True)),
        patch.object(verifier, "_gl_solve", return_value=(False, None, None, True)),
    ):
        assert verify(_LINEAR_SAT, name="sat-disagree") is False


@pytest.mark.parametrize("nx_nord,gl_nord", [(1, 2), (None, 1), (1, None)])
def test_verify_detects_n_ord_disagreement_preserving_none(nx_nord, gl_nord):
    with (
        patch.object(verifier, "_nx_solve", return_value=(True, nx_nord, 2, True)),
        patch.object(verifier, "_gl_solve", return_value=(True, gl_nord, 2, True)),
    ):
        assert verify(_LINEAR_SAT, name="nord-disagree") is False


@pytest.mark.parametrize("nx_hops,gl_hops", [(2, 1), (None, 2), (2, None)])
def test_verify_detects_hops_disagreement_preserving_none(nx_hops, gl_hops):
    with (
        patch.object(verifier, "_nx_solve", return_value=(True, 1, nx_hops, True)),
        patch.object(verifier, "_gl_solve", return_value=(True, 1, gl_hops, True)),
    ):
        assert verify(_LINEAR_SAT, name="hops-disagree") is False


# ---------------------------------------------------------------------------
# Tri-state require_cert & certificate checks
# ---------------------------------------------------------------------------


def test_verify_require_cert_false_skips_missing_certs(capsys):
    assert verify(_LINEAR_SAT, require_cert=False) is True
    assert "SKIPPED" in capsys.readouterr().out


@pytest.mark.parametrize("missing_key", ["sat_certificate", "N_ord", "longest_path_hops", "Order"])
def test_verify_require_cert_true_rejects_missing_sat_cert_fields(missing_key):
    spec = {k: v for k, v in _CERTIFIED_SAT.items() if k != missing_key}
    assert verify(spec, require_cert=True) is False


def test_verify_require_cert_true_rejects_missing_unsat_cert():
    assert verify(_CYCLE_UNSAT, require_cert=True) is False
    spec = {**_CERTIFIED_UNSAT, "unsat_certificate": None}
    assert verify(spec, require_cert=True) is False


def test_verify_require_cert_true_accepts_certified_sat():
    assert verify(_CERTIFIED_SAT, require_cert=True) is True


def test_verify_require_cert_true_accepts_certified_unsat():
    assert verify(_CERTIFIED_UNSAT, require_cert=True) is True


def test_verify_require_cert_true_accepts_capped_n_ord():
    # 8 isolated nodes: 8! = 40320 > 10000 -> ">10000"
    entities = [f"s{i}" for i in range(8)]
    spec = {
        "entities": entities,
        "dependencies": [],
        "N_ord": ">10000",
        "Order": list(entities),
        "longest_path_hops": 0,
        "sat_certificate": "SAT",
        "unsat_certificate": None,
        "sat": True,
    }
    assert verify(spec, require_cert=True) is True


def test_verify_accepts_all_canonical_catalog_entries():
    entries = json.loads(_CATALOG_PATH.read_text(encoding="utf-8"))
    for entry in entries:
        assert verify(entry, name=entry["name"], require_cert=True) is True


@pytest.mark.parametrize("bad_cert", ["UNKNOWN", "sat", "INVALID"])
def test_verify_invalid_sat_certificate_raises_value_error(bad_cert):
    with pytest.raises(ValueError, match="invalid sat_certificate"):
        verify({**_LINEAR_SAT, "sat_certificate": bad_cert})


def test_verify_sat_certificate_contradiction_returns_false():
    assert verify({**_LINEAR_SAT, "sat_certificate": "UNSAT"}) is False
    assert verify({**_CYCLE_UNSAT, "sat_certificate": "SAT"}) is False


@pytest.mark.parametrize(
    "override",
    [
        {"N_ord": True},
        {"N_ord": False},
        {"N_ord": 0},
        {"N_ord": 10001},
        {"N_ord": ">500"},
        {"N_ord": 2},
        {"longest_path_hops": True},
        {"longest_path_hops": 1},
        {"sat": False},
        {"is_dag": False},
        {"is_dag": 1},
        {"Order": "not-a-list"},
        {"Order": [["A"], "B", "C"]},
        {"Order": ["A", "B"]},
        {"Order": ["A", "B", "C", "D"]},
        {"Order": ["B", "A", "C"]},
    ],
)
def test_verify_rejects_malformed_or_invalid_sat_cert_without_raising(override):
    spec = {**_CERTIFIED_SAT, **override}
    assert verify(spec, require_cert=True) is False


@pytest.mark.parametrize(
    "override",
    [
        {"sat_certificate": "SAT"},
        {"N_ord": 1},
        {"Order": ["A", "B", "C"]},
        {"longest_path_hops": 2},
        {"sat": True},
        {"is_dag": True},
    ],
)
def test_verify_rejects_unsat_cross_modality_contamination(override):
    spec = {**_CERTIFIED_UNSAT, **override}
    assert verify(spec, require_cert=True) is False


@pytest.mark.parametrize(
    "bad_cert",
    [
        "not-a-dict",
        {"type": "antichain", "cycle": [["A", "B"], ["B", "C"], ["C", "A"]]},
        {"type": "cycle", "cycle": []},
        {"type": "cycle", "cycle": [["A"]]},
        {"type": "cycle", "cycle": [[{}, "B"], ["B", "C"], ["C", "A"]]},
        {"type": "cycle", "cycle": [["A", "C"], ["C", "A"]]},
        {"type": "cycle", "cycle": [["A", "B"], ["C", "A"]]},
        {"type": "cycle", "cycle": [["A", "B"], ["B", "C"]]},
    ],
)
def test_verify_rejects_invalid_unsat_certificate_without_raising(bad_cert):
    spec = copy.deepcopy(_CERTIFIED_UNSAT)
    spec["unsat_certificate"] = bad_cert
    assert verify(spec, require_cert=True) is False


def test_verify_rejects_figure_8_non_simple_cycle_without_raising():
    spec = {
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "B"], ["B", "A"], ["A", "C"], ["C", "A"]],
        "unsat_certificate": {
            "type": "cycle",
            "cycle": [["A", "B"], ["B", "A"], ["A", "C"], ["C", "A"]],
        },
    }
    assert verify(spec, require_cert=True) is False


# ---------------------------------------------------------------------------
# Boundary validation & presentation safety
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("missing_key", ["entities", "dependencies"])
def test_verify_missing_required_key_raises_key_error(missing_key):
    bad = {k: v for k, v in _LINEAR_SAT.items() if k != missing_key}
    with pytest.raises(KeyError, match=missing_key):
        verify(bad)


@pytest.mark.parametrize(
    "bad_spec",
    [
        "not-a-dict",
        {**_LINEAR_SAT, "entities": "ABC"},
        {**_LINEAR_SAT, "entities": []},
        {**_LINEAR_SAT, "entities": ["A", "A", "B"]},
        {**_LINEAR_SAT, "entities": [["A"], "B", "C"]},
        {**_LINEAR_SAT, "dependencies": "A->B"},
        {**_LINEAR_SAT, "dependencies": [["A"]]},
        {**_LINEAR_SAT, "dependencies": [["A", "B", "C"]]},
        {**_LINEAR_SAT, "dependencies": [[{}, "B"]]},
        {**_LINEAR_SAT, "dependencies": [["A", "GHOST"]]},
        {**_LINEAR_SAT, "sat": 1},
        {**_LINEAR_SAT, "unsat_twin": "not-a-dict"},
        {**_LINEAR_SAT, "unsat_twin": {"semantics": {"strict_total_order": False}}},
        {**_LINEAR_SAT, "semantics": {"dependency_direction": "dependent_before_prerequisite"}},
        {**_LINEAR_SAT, "semantics": {"strict_total_order": False}},
        {**_LINEAR_SAT, "semantics": {"strict_total_order": 1}},
        {**_LINEAR_SAT, "semantics": {"unknown_flag": True}},
        {**_LINEAR_SAT, "semantics": "canonical"},
    ],
)
def test_verify_boundary_rejects_malformed_spec_with_value_error(bad_spec):
    with pytest.raises(ValueError):
        verify(bad_spec)


def test_verify_integer_entity_ids_presentation_safe(capsys):
    sat_spec = {
        "entities": [0, 1, 2],
        "dependencies": [[0, 1], [1, 2]],
        "N_ord": 1,
        "Order": [0, 1, 2],
        "longest_path_hops": 2,
        "sat_certificate": "SAT",
    }
    assert verify(sat_spec, name="int-sat", require_cert=True) is True
    assert "[PASS] int-sat" in capsys.readouterr().out

    unsat_spec = {
        "entities": [0, 1],
        "dependencies": [[0, 1], [1, 0]],
        "unsat_certificate": {"type": "cycle", "cycle": [[0, 1], [1, 0]]},
    }
    assert verify(unsat_spec, name="int-unsat", require_cert=True) is True
    assert "[PASS] int-unsat" in capsys.readouterr().out
