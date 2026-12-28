"""
Unit tests for theories/pair_exclusion/verifier.py (Pattern 1 multi-solver consensus).

Covers:
  - 3-solver consensus agreement (SAT and UNSAT)
  - Single-engine inconclusive fallback (ASP HorizonExhaustedError, Primary RuntimeError/Z3Exception)
  - All-engines inconclusive RuntimeError
  - SAT, tau, L_min (including None sentinel preservation), and N_paths disagreements
  - Tri-state require_cert behavior (SKIPPED vs PASS vs FAIL) on SAT and UNSAT specs
  - sat_certificate enum validation and non-raising candidate witness/UNSAT cert checks
  - Boundary validation (missing keys, bool-as-int, unhashables, extra/missing bank keys)
  - Presentation crash immunity with integer object IDs
"""

from __future__ import annotations

import copy
from typing import Any
from unittest.mock import patch

import pytest
import z3

from theories.pair_exclusion import verifier
from theories.pair_exclusion.verifier import verify

_WGC = {
    "theory": "pair_exclusion",
    "objects": ["E", "W", "G", "C"],
    "escort": "E",
    "start": {"E": "L", "W": "L", "G": "L", "C": "L"},
    "goal": {"E": "R", "W": "R", "G": "R", "C": "R"},
    "predation": [["W", "G"], ["G", "C"]],
    "capacity": 1,
}

_KOENIG_UNSAT = {
    "theory": "pair_exclusion",
    "objects": ["E", "A", "B", "C", "D"],
    "escort": "E",
    "start": {"E": "L", "A": "L", "B": "L", "C": "L", "D": "L"},
    "goal": {"E": "R", "A": "R", "B": "R", "C": "R", "D": "R"},
    "predation": [["A", "B"], ["C", "D"]],
    "capacity": 1,
}

_STAR_UNSAT = {
    "theory": "pair_exclusion",
    "objects": ["E", "H", "L1", "L2", "L3"],
    "escort": "E",
    "start": {"E": "L", "H": "L", "L1": "L", "L2": "L", "L3": "L"},
    "goal": {"E": "R", "H": "R", "L1": "R", "L2": "R", "L3": "R"},
    "predation": [["H", "L1"], ["H", "L2"], ["H", "L3"]],
    "capacity": 1,
}

_CERTIFIED_SAT: dict[str, Any] = {
    **_WGC,
    "tau": 1,
    "sat": True,
    "L_min": 7,
    "N_paths": 2,
    "sat_certificate": "SAT",
    "witness": [
        {"step": 1, "cargo": ["G"], "dir": "L->R"},
        {"step": 2, "cargo": [], "dir": "R->L"},
        {"step": 3, "cargo": ["W"], "dir": "L->R"},
        {"step": 4, "cargo": ["G"], "dir": "R->L"},
        {"step": 5, "cargo": ["C"], "dir": "L->R"},
        {"step": 6, "cargo": [], "dir": "R->L"},
        {"step": 7, "cargo": ["G"], "dir": "L->R"},
    ],
    # Catalog SAT entries carry the paired Koenig UNSAT certificate; verifier must tolerate it.
    "unsat_certificate": {
        "type": "structural",
        "theorem": "Koenig",
        "capacity": 0,
        "tau": 1,
        "matching": [["W", "G"]],
        "proof": "Maximum matching of size 1",
    },
}

_CERTIFIED_KOENIG_UNSAT = {
    **_KOENIG_UNSAT,
    "tau": 2,
    "sat": False,
    "L_min": None,
    "N_paths": None,
    "sat_certificate": None,
    "witness": None,
    "unsat_certificate": {
        "type": "structural",
        "theorem": "Koenig",
        "capacity": 1,
        "tau": 2,
        "matching": [["B", "A"], ["C", "D"]],
        "proof": "Maximum matching of size 2; capacity 1 < tau=2.",
    },
}


# ---------------------------------------------------------------------------
# Multi-solver consensus agreement
# ---------------------------------------------------------------------------


def test_verify_sat_consensus_agrees(capsys):
    assert verify(_WGC, name="wgc-sat") is True
    out = capsys.readouterr().out
    assert "[PASS] wgc-sat" in out
    assert "SKIPPED" in out


def test_verify_unsat_koenig_consensus_agrees_with_asp_inconclusive(capsys):
    assert verify(_KOENIG_UNSAT, name="koenig-unsat") is True
    out = capsys.readouterr().out
    assert "[PASS] koenig-unsat" in out
    assert "INCONCLUSIVE" in out


def test_verify_unsat_star_consensus_agrees():
    assert verify(_STAR_UNSAT, name="star-unsat") is True


# ---------------------------------------------------------------------------
# Single-engine inconclusive fallback & total exhaustion
# ---------------------------------------------------------------------------


def test_verify_primary_inconclusive_falls_back_to_nx_and_asp(capsys):
    with patch.object(verifier, "_primary_solve", return_value=(None, None, None, None, None, False)):
        assert verify(_WGC, name="primary-inconclusive") is True
    out = capsys.readouterr().out
    assert "[PASS] primary-inconclusive" in out
    assert "INCONCLUSIVE" in out


def test_verify_primary_z3_exception_degrades_gracefully():
    with patch.object(
        verifier.PairExclusionTheory, "solve", side_effect=z3.Z3Exception("boom")
    ):
        assert verify(_WGC, name="z3-exc") is True


def test_verify_all_engines_inconclusive_raises_runtime_error():
    with (
        patch.object(verifier, "_primary_solve", return_value=(None, None, None, None, None, False)),
        patch.object(verifier, "_nx_solve", return_value=(None, None, None, None, False)),
        patch.object(verifier, "_asp_solve", return_value=(None, None, None, False)),
    ):
        with pytest.raises(RuntimeError, match="All verification engines inconclusive"):
            verify(_WGC, name="all-inconclusive")


# ---------------------------------------------------------------------------
# Disagreement detection & metric sentinel preservation
# ---------------------------------------------------------------------------


def test_verify_detects_sat_disagreement():
    with (
        patch.object(verifier, "_primary_solve", return_value=(True, 1, 7, 2, None, True)),
        patch.object(verifier, "_nx_solve", return_value=(False, 1, None, None, True)),
        patch.object(verifier, "_asp_solve", return_value=(None, None, None, False)),
    ):
        assert verify(_WGC, name="sat-disagree") is False


@pytest.mark.parametrize("nx_lmin,asp_lmin", [(5, 7), (None, 7), (7, None)])
def test_verify_detects_lmin_disagreement_preserving_none(nx_lmin, asp_lmin):
    with (
        patch.object(verifier, "_primary_solve", return_value=(True, 1, 7, 2, None, True)),
        patch.object(verifier, "_nx_solve", return_value=(True, 1, nx_lmin, 2, True)),
        patch.object(verifier, "_asp_solve", return_value=(True, asp_lmin, 2, True)),
    ):
        assert verify(_WGC, name="lmin-disagree") is False


@pytest.mark.parametrize("nx_npaths,asp_npaths", [(4, 2), (None, 2), (2, None)])
def test_verify_detects_npaths_disagreement_preserving_none(nx_npaths, asp_npaths):
    with (
        patch.object(verifier, "_primary_solve", return_value=(True, 1, 7, 2, None, True)),
        patch.object(verifier, "_nx_solve", return_value=(True, 1, 7, nx_npaths, True)),
        patch.object(verifier, "_asp_solve", return_value=(True, 7, asp_npaths, True)),
    ):
        assert verify(_WGC, name="npaths-disagree") is False


def test_verify_detects_tau_disagreement():
    with (
        patch.object(verifier, "_primary_solve", return_value=(True, 1, 7, 2, None, True)),
        patch.object(verifier, "_nx_solve", return_value=(True, 2, 7, 2, True)),
        patch.object(verifier, "_asp_solve", return_value=(True, 7, 2, True)),
    ):
        assert verify(_WGC, name="tau-disagree") is False


# ---------------------------------------------------------------------------
# Tri-state require_cert & certificate checks
# ---------------------------------------------------------------------------


def test_verify_require_cert_false_skips_missing_certs(capsys):
    assert verify(_WGC, require_cert=False) is True
    out = capsys.readouterr().out
    assert "SKIPPED" in out


def test_verify_require_cert_true_rejects_missing_certs():
    assert verify(_WGC, require_cert=True) is False
    assert verify(_KOENIG_UNSAT, require_cert=True) is False


def test_verify_require_cert_true_accepts_certified_sat():
    assert verify(_CERTIFIED_SAT, require_cert=True) is True


def test_verify_require_cert_true_accepts_certified_koenig_unsat():
    assert verify(_CERTIFIED_KOENIG_UNSAT, require_cert=True) is True


def test_verify_require_cert_true_accepts_star_deadlock_unsat():
    spec = {
        **_STAR_UNSAT,
        "tau": 1,
        "sat": False,
        "unsat_certificate": {"type": "structural", "theorem": "Star_Deadlock"},
    }
    assert verify(spec, require_cert=True) is True


@pytest.mark.parametrize("bad_cert", ["UNKNOWN", "sat", "INVALID"])
def test_verify_invalid_sat_certificate_raises_value_error(bad_cert):
    with pytest.raises(ValueError, match="invalid sat_certificate"):
        verify({**_WGC, "sat_certificate": bad_cert})


def test_verify_sat_certificate_contradiction_returns_false():
    assert verify({**_WGC, "sat_certificate": "UNSAT"}) is False


@pytest.mark.parametrize(
    "override",
    [
        {"L_min": True},
        {"L_min": 5},
        {"N_paths": True},
        {"N_paths": 99},
        {"tau": 2},
        {"sat": False},
    ],
)
def test_verify_rejects_mismatched_or_bool_sat_metrics(override):
    spec = {**_CERTIFIED_SAT, **override}
    assert verify(spec, require_cert=False) is False


@pytest.mark.parametrize(
    "tamper_witness",
    [
        [],
        "not-a-list",
        [{"step": 2, "cargo": ["G"], "dir": "L->R"}],
        [{"step": 1, "cargo": ["G"], "dir": "R->L"}] + _CERTIFIED_SAT["witness"][1:],
        [{"step": 1, "cargo": ["E"], "dir": "L->R"}] + _CERTIFIED_SAT["witness"][1:],
        [{"step": 1, "cargo": ["G", "G"], "dir": "L->R"}] + _CERTIFIED_SAT["witness"][1:],
        [{"step": 1, "cargo": [[]], "dir": "L->R"}] + _CERTIFIED_SAT["witness"][1:],
        [{"step": 1, "cargo": ["W"], "dir": "L->R"}] + _CERTIFIED_SAT["witness"][1:],
    ],
)
def test_verify_rejects_malformed_or_invalid_witness_without_raising(tamper_witness):
    spec = {**_CERTIFIED_SAT, "witness": tamper_witness}
    assert verify(spec, require_cert=True) is False


def test_verify_rejects_unsat_cross_modality_contamination():
    for override in (
        {"sat_certificate": "SAT"},
        {"L_min": 3},
        {"N_paths": 2},
        {"witness": [{"step": 1, "cargo": ["A"], "dir": "L->R"}]},
        {"sat": True},
    ):
        assert verify({**_CERTIFIED_KOENIG_UNSAT, **override}) is False


@pytest.mark.parametrize(
    "bad_cert",
    [
        "not-a-dict",
        {"type": "structural", "theorem": "Koenig", "tau": 2, "capacity": 1, "matching": [["A", "B"]]},
        {"type": "structural", "theorem": "Koenig", "tau": 2, "capacity": 1, "matching": [["A", "B"], ["B", "C"]]},
        {"type": "structural", "theorem": "Koenig", "tau": 2, "capacity": 1, "matching": [["A", "B"], ["A", "D"]]},
        {"type": "structural", "theorem": "Koenig", "tau": 2, "capacity": 1, "matching": [[{}, "B"], ["C", "D"]]},
        {"type": "structural", "theorem": "Koenig", "tau": True, "capacity": 1, "matching": [["A", "B"], ["C", "D"]]},
        {"type": "structural", "theorem": "Unknown"},
    ],
)
def test_verify_rejects_invalid_unsat_certificate_without_raising(bad_cert):
    spec = copy.deepcopy(_CERTIFIED_KOENIG_UNSAT)
    spec["unsat_certificate"] = bad_cert
    assert verify(spec, require_cert=True) is False


# ---------------------------------------------------------------------------
# Boundary validation & presentation safety
# ---------------------------------------------------------------------------


def test_verify_missing_key_raises_key_error():
    bad = {k: v for k, v in _WGC.items() if k != "capacity"}
    with pytest.raises(KeyError, match="capacity"):
        verify(bad)


@pytest.mark.parametrize(
    "bad_spec",
    [
        "not-a-dict",
        {**_WGC, "objects": ["E"]},
        {**_WGC, "objects": ["E", "W", "W", "C"]},
        {**_WGC, "objects": [["E"], "W", "G", "C"]},
        {**_WGC, "escort": []},
        {**_WGC, "capacity": True},
        {**_WGC, "capacity": 0},
        {**_WGC, "tau": True},
        {**_WGC, "sat": 1},
        {**_WGC, "start": {"E": "L", "W": "L", "G": "L"}},
        {**_WGC, "goal": {**_WGC["goal"], "PHANTOM": "R"}},
        {**_WGC, "predation": [["E", "W"]]},
        {**_WGC, "predation": [["W", "W"]]},
        {**_WGC, "predation": [[{}, "G"]]},
        {**_WGC, "predation": [["W", "G"], ["G", "C"], ["W", "C"]]},
    ],
)
def test_verify_boundary_rejects_malformed_spec_with_value_error(bad_spec):
    with pytest.raises(ValueError):
        verify(bad_spec)


def test_verify_integer_object_ids_presentation_safe(capsys):
    spec = {
        "objects": [0, 1, 2],
        "escort": 0,
        "start": {0: "L", 1: "L", 2: "L"},
        "goal": {0: "R", 1: "R", 2: "R"},
        "predation": [[1, 2]],
        "capacity": 1,
    }
    assert verify(spec, name="int-objs") is True
    assert "[PASS] int-objs" in capsys.readouterr().out


@pytest.mark.parametrize("bad_sem", [
    {"capacity_excludes_escort": False},
    {"capacity_excludes_escort": 1},
    {"unknown_flag": True},
    ["capacity_excludes_escort"],
])
def test_verify_rejects_contradictory_semantics(bad_sem):
    spec = {
        "theory": "pair_exclusion",
        "objects": ["E", "A", "B"],
        "escort": "E",
        "start": {"E": "L", "A": "L", "B": "L"},
        "goal": {"E": "R", "A": "R", "B": "R"},
        "predation": [["A", "B"]],
        "capacity": 1,
        "semantics": bad_sem,
    }
    with pytest.raises(ValueError, match="semantics"):
        verify(spec, name="bad-sem")


def test_verify_and_registry_reject_start_equals_goal():
    from theories.registry import THEORY_REGISTRY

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
        verify(spec, name="same-start-goal")
    verify_fn = THEORY_REGISTRY["pair_exclusion"]
    assert callable(verify_fn)
    with pytest.raises(ValueError, match="must differ"):
        verify_fn(spec)


@pytest.mark.parametrize("huge_cap", [2**31 - 1, 2**31, 2**32, 2**32 + 1, 10**12])
def test_verify_and_registry_accept_large_capacity(huge_cap):
    from theories.registry import THEORY_REGISTRY

    spec = {**_WGC, "capacity": huge_cap}
    assert verify(spec, name=f"wgc-cap-{huge_cap}") is True
    assert spec["capacity"] == huge_cap
    verify_fn = THEORY_REGISTRY["pair_exclusion"]
    assert callable(verify_fn)
    assert verify_fn(spec) is True
    assert spec["capacity"] == huge_cap


@pytest.mark.parametrize(
    "primary_ret,nx_ret,asp_ret,surviving_name",
    [
        ((True, 1, 7, 2, None, True), (None, None, None, None, False), (None, None, None, False), "Z3+BFS*"),
        ((None, None, None, None, None, False), (True, 1, 7, 2, True), (None, None, None, False), "NetworkX"),
        ((None, None, None, None, None, False), (None, None, None, None, False), (True, 7, 2, True), "ASP"),
    ],
)
def test_verify_single_conclusive_engine_fails_closed(
    primary_ret, nx_ret, asp_ret, surviving_name
):
    import re

    with (
        patch.object(verifier, "_primary_solve", return_value=primary_ret),
        patch.object(verifier, "_nx_solve", return_value=nx_ret),
        patch.object(verifier, "_asp_solve", return_value=asp_ret),
    ):
        with pytest.raises(
            RuntimeError,
            match=rf"Insufficient verification consensus: only 1 engine \({re.escape(surviving_name)}\)",
        ):
            verify(_WGC, name="single-engine")


def test_verify_nx_inconclusive_falls_back_to_primary_and_asp(capsys):
    with patch.object(verifier, "_nx_solve", return_value=(None, None, None, None, False)):
        assert verify(_WGC, name="nx-inconclusive") is True
    out = capsys.readouterr().out
    assert "[PASS] nx-inconclusive" in out
    assert "INCONCLUSIVE" in out

