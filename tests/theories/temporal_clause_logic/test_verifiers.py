"""Unit tests for verifier.py and certifying_verifier.py in temporal_clause_logic."""

from __future__ import annotations

import copy
import logging

import pytest

import theories.temporal_clause_logic.verifier as verifier_mod
from theories.registry import THEORY_REGISTRY
from theories.temporal_clause_logic.certifying_verifier import verify_candidate
from theories.temporal_clause_logic.solver import TemporalClauseLogicTheory
from theories.temporal_clause_logic.verifier import verify

_THEORY = TemporalClauseLogicTheory()


def _make_certified_sat(spec: dict) -> dict:
    res = _THEORY.solve(spec)
    assert res.sat is True
    return {**copy.deepcopy(spec), "sat": True, **copy.deepcopy(res.formal_record)}


def _make_certified_unsat(spec: dict) -> dict:
    res = _THEORY.solve(spec)
    assert res.sat is False
    return {**copy.deepcopy(spec), "sat": False, **copy.deepcopy(res.formal_record)}


# ---------------------------------------------------------------------------
# verifier.py (Pattern 1 consensus)
# ---------------------------------------------------------------------------


def test_verifier_registry_and_consensus(
    temporal_pin_3_h1: dict, temporal_pin_3_h1_unsat_twin: dict
) -> None:
    assert "temporal_clause_logic" in THEORY_REGISTRY
    sat_cert_spec = _make_certified_sat(temporal_pin_3_h1)
    unsat_cert_spec = _make_certified_unsat(temporal_pin_3_h1_unsat_twin)

    assert verify(sat_cert_spec, name="sat_pin", require_cert=True) is True
    assert verify(unsat_cert_spec, name="unsat_pin", require_cert=True) is True
    verify_fn = THEORY_REGISTRY["temporal_clause_logic"]
    assert callable(verify_fn)
    assert verify_fn(sat_cert_spec) is True
    assert verify_fn(unsat_cert_spec) is True


def test_verifier_large_horizon_logs_bf_warning(
    large_horizon_spec: dict, caplog: pytest.LogCaptureFixture
) -> None:
    sat_cert_spec = _make_certified_sat(large_horizon_spec)
    with caplog.at_level(logging.WARNING):
        assert verify(sat_cert_spec, name="large_sat", require_cert=True) is True
    assert "inconclusive" in caplog.text


def test_verifier_sat_flag_mismatch_rejected_even_without_require_cert(
    temporal_pin_3_h1: dict, temporal_pin_3_h1_unsat_twin: dict
) -> None:
    bad_sat = copy.deepcopy(temporal_pin_3_h1)
    bad_sat["sat"] = False
    assert verify(bad_sat, require_cert=False) is False

    bad_unsat = copy.deepcopy(temporal_pin_3_h1_unsat_twin)
    bad_unsat["sat"] = True
    assert verify(bad_unsat, require_cert=False) is False


def test_verifier_require_cert_gating_and_partial_contamination(
    temporal_pin_3_h1: dict, temporal_pin_3_h1_unsat_twin: dict
) -> None:
    # Bare specs skip cert when require_cert=False and fail when require_cert=True
    assert verify(temporal_pin_3_h1, require_cert=False) is True
    assert verify(temporal_pin_3_h1, require_cert=True) is False
    assert verify(temporal_pin_3_h1_unsat_twin, require_cert=False) is True
    assert verify(temporal_pin_3_h1_unsat_twin, require_cert=True) is False

    # Partial SAT cert rejected even when require_cert=False
    sat_spec = _make_certified_sat(temporal_pin_3_h1)
    partial_sat = copy.deepcopy(sat_spec)
    partial_sat["sat_certificate"] = None
    assert verify(partial_sat, require_cert=False) is False

    partial_sat_no_tc = copy.deepcopy(sat_spec)
    partial_sat_no_tc["true_count"] = None
    assert verify(partial_sat_no_tc, require_cert=False) is False

    for bad_tc in (3, True, -1):
        bad_tc_spec = copy.deepcopy(sat_spec)
        bad_tc_spec["true_count"] = bad_tc
        assert verify(bad_tc_spec, require_cert=True) is False

    # Cross-modality contamination on SAT rejected even when require_cert=False
    contam_sat = copy.deepcopy(sat_spec)
    contam_sat["unsat_reason"] = "contradiction"
    assert verify(contam_sat, require_cert=False) is False

    # Partial UNSAT cert rejected even when require_cert=False
    unsat_spec = _make_certified_unsat(temporal_pin_3_h1_unsat_twin)
    partial_unsat = copy.deepcopy(unsat_spec)
    partial_unsat["unsat_certificate"] = None
    assert verify(partial_unsat, require_cert=False) is False

    # Cross-modality contamination on UNSAT rejected even when require_cert=False
    contam_unsat = copy.deepcopy(unsat_spec)
    contam_unsat["uniqueness_by"] = "generator_admission"
    assert verify(contam_unsat, require_cert=False) is False

    contam_unsat_tc = copy.deepcopy(unsat_spec)
    contam_unsat_tc["true_count"] = 0
    assert verify(contam_unsat_tc, require_cert=False) is False


def test_verifier_rejects_int_bool_forgery_and_subset_scc(
    temporal_pin_3_h1: dict, temporal_pin_3_h1_unsat_twin: dict
) -> None:
    sat_spec = _make_certified_sat(temporal_pin_3_h1)
    sat_spec["sat_certificate"]["assignment"]["a"] = [1, 0]
    assert verify(sat_spec, require_cert=True) is False

    unsat_spec = _make_certified_unsat(temporal_pin_3_h1_unsat_twin)
    subset_scc = unsat_spec["contradiction_scc"][:2]
    unsat_spec["contradiction_scc"] = subset_scc
    unsat_spec["unsat_certificate"]["scc"] = subset_scc
    assert verify(unsat_spec, require_cert=True) is False


def test_verifier_schema_errors(temporal_pin_3_h1: dict) -> None:
    unhash = copy.deepcopy(temporal_pin_3_h1)
    unhash["propositions"] = [["a"]]
    with pytest.raises(ValueError):
        verify(unhash)

    unhash_var = copy.deepcopy(temporal_pin_3_h1)
    unhash_var["clauses"][0]["lit"]["var"] = ["a"]
    with pytest.raises(ValueError):
        verify(unhash_var)

    bad_sat_type = copy.deepcopy(temporal_pin_3_h1)
    bad_sat_type["sat"] = "true"
    with pytest.raises(ValueError):
        verify(bad_sat_type)

    missing = copy.deepcopy(temporal_pin_3_h1)
    del missing["horizon"]
    with pytest.raises(KeyError):
        verify(missing)


def test_verifier_consensus_degradation_and_disagreement(
    temporal_pin_3_h1: dict,
    temporal_pin_3_h1_unsat_twin: dict,
    large_horizon_spec: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. All engines inconclusive -> RuntimeError
    monkeypatch.setattr(verifier_mod, "_nx_solve", lambda _spec: None)
    with pytest.raises(RuntimeError, match="inconclusive"):
        verify(large_horizon_spec)

    # 2. _nx_solve returns None while solve_bf is conclusive -> consensus falls back to BF
    sat_cert_spec = _make_certified_sat(temporal_pin_3_h1)
    unsat_cert_spec = _make_certified_unsat(temporal_pin_3_h1_unsat_twin)
    assert verify(sat_cert_spec, require_cert=True) is True
    assert verify(unsat_cert_spec, require_cert=True) is True

    # 3. NX-vs-BF disagreement -> verify returns False
    monkeypatch.undo()
    monkeypatch.setattr(verifier_mod, "solve_bf", lambda _spec: (False, None))
    assert verify(sat_cert_spec, require_cert=False) is False


# ---------------------------------------------------------------------------
# certifying_verifier.py (Pattern 2 standalone)
# ---------------------------------------------------------------------------


def test_certifying_verifier_accepts_valid_sat_and_unsat(
    temporal_pin_3_h1: dict,
    temporal_pin_3_h1_unsat_twin: dict,
    large_horizon_spec: dict,
) -> None:
    ok_sat, reason_sat = verify_candidate(_make_certified_sat(temporal_pin_3_h1))
    assert ok_sat is True, reason_sat

    ok_unsat, reason_unsat = verify_candidate(_make_certified_unsat(temporal_pin_3_h1_unsat_twin))
    assert ok_unsat is True, reason_unsat

    ok_large, reason_large = verify_candidate(_make_certified_sat(large_horizon_spec))
    assert ok_large is True, reason_large


def test_certifying_verifier_never_raises_on_malformed(temporal_pin_3_h1: dict) -> None:
    assert verify_candidate("not_a_dict")[0] is False  # type: ignore[arg-type]
    assert verify_candidate({})[0] is False
    assert verify_candidate(temporal_pin_3_h1)[0] is False  # missing 'sat'

    sat_spec = _make_certified_sat(temporal_pin_3_h1)
    for bad_val in (0, True):
        s = copy.deepcopy(sat_spec)
        s["horizon"] = bad_val
        assert verify_candidate(s)[0] is False

    s_none = copy.deepcopy(sat_spec)
    s_none["clauses"][0]["lit"]["step"] = None
    assert verify_candidate(s_none)[0] is False

    s_unhash = copy.deepcopy(sat_spec)
    s_unhash["propositions"] = [["a"]]
    assert verify_candidate(s_unhash)[0] is False

    s_unhash_var = copy.deepcopy(sat_spec)
    s_unhash_var["clauses"][0]["lit"]["var"] = ["a"]
    assert verify_candidate(s_unhash_var)[0] is False

    s_asym = copy.deepcopy(sat_spec)
    del s_asym["clauses"][2]["cons"]["step"]
    assert verify_candidate(s_asym)[0] is False


def test_certifying_verifier_rejects_forged_certificates(
    temporal_pin_3_h1: dict, temporal_pin_3_h1_unsat_twin: dict
) -> None:
    # SAT: int instead of bool in Model / assignment
    sat_spec = _make_certified_sat(temporal_pin_3_h1)
    bad_assign = copy.deepcopy(sat_spec)
    bad_assign["sat_certificate"]["assignment"]["a"] = [1, 0]
    assert verify_candidate(bad_assign)[0] is False

    # SAT: Model violates clause
    bad_model = copy.deepcopy(sat_spec)
    bad_model["Model"]["a"] = [False, False]
    bad_model["true_count"] = 3
    bad_model["sat_certificate"]["assignment"]["a"] = [False, False]
    assert verify_candidate(bad_model)[0] is False

    # SAT: missing / wrong / bool / negative true_count
    for bad_tc in (None, 3, True, -1):
        bad_tc_spec = copy.deepcopy(sat_spec)
        bad_tc_spec["true_count"] = bad_tc
        assert verify_candidate(bad_tc_spec)[0] is False

    # SAT: cross-modality contamination
    contam_sat = copy.deepcopy(sat_spec)
    contam_sat["contradiction_var"] = "a"
    assert verify_candidate(contam_sat)[0] is False

    # UNSAT: subset-SCC forgery rejected (must equal maximal SCC)
    unsat_spec = _make_certified_unsat(temporal_pin_3_h1_unsat_twin)
    subset_scc = [
        {"var": "a", "step": 0, "negated": False},
        {"var": "a", "step": 0, "negated": True},
    ]
    forged_scc = copy.deepcopy(unsat_spec)
    forged_scc["contradiction_scc"] = subset_scc
    forged_scc["unsat_certificate"]["scc"] = subset_scc
    ok, reason = verify_candidate(forged_scc)
    assert ok is False
    assert "maximal Tarjan SCC" in reason

    # UNSAT: duplicate SCC entries rejected
    dup_scc = copy.deepcopy(unsat_spec)
    dup_scc["contradiction_scc"].append(copy.deepcopy(dup_scc["contradiction_scc"][0]))
    ok_dup, _ = verify_candidate(dup_scc)
    assert ok_dup is False

    # UNSAT: cross-modality contamination
    contam_unsat = copy.deepcopy(unsat_spec)
    contam_unsat["Model"] = {"a": [True, False], "b": [True, True], "c": [False, True]}
    assert verify_candidate(contam_unsat)[0] is False

    contam_unsat_tc = copy.deepcopy(unsat_spec)
    contam_unsat_tc["true_count"] = 0
    assert verify_candidate(contam_unsat_tc)[0] is False


def test_verifier_and_certifying_verifier_semantics_backwards_compat_and_rejection(
    temporal_pin_3_h1: dict, temporal_pin_3_h1_unsat_twin: dict
) -> None:
    canonical_sem = {
        "horizon_steps_inclusive": True,
        "stepless_quantification": "forall_steps_0_to_horizon",
        "implication_direction": "ante_implies_cons",
    }
    sat_legacy = _make_certified_sat(temporal_pin_3_h1)
    unsat_legacy = _make_certified_unsat(temporal_pin_3_h1_unsat_twin)
    assert "semantics" not in sat_legacy
    assert verify(sat_legacy, require_cert=True) is True
    assert verify_candidate(sat_legacy) == (True, "")
    assert verify_candidate(unsat_legacy) == (True, "")

    sat_explicit = {**sat_legacy, "semantics": canonical_sem}
    unsat_explicit = {**unsat_legacy, "semantics": canonical_sem}
    assert verify(sat_explicit, require_cert=True) is True
    assert verify_candidate(sat_explicit) == (True, "")
    assert verify_candidate(unsat_explicit) == (True, "")

    for bad_sem in (
        None,
        "canonical",
        {"unknown_rule": True},
        {"horizon_steps_inclusive": False},
        {"horizon_steps_inclusive": 1},
        {"stepless_quantification": "exists_step"},
        {"stepless_quantification": 1},
        {"implication_direction": "cons_implies_ante"},
        {"implication_direction": 1},
    ):
        with pytest.raises(ValueError, match="semantics"):
            verify({**sat_legacy, "semantics": bad_sem}, require_cert=True)
        ok, reason = verify_candidate({**sat_legacy, "semantics": bad_sem})
        assert ok is False
        assert "semantics" in reason

    for bad_n in (True, 0, 999):
        ok_n, reason_n = verify_candidate({**sat_legacy, "n": bad_n})
        assert ok_n is False
        assert "n" in reason_n


def test_horizon_exceeding_max_and_boundary_acceptance() -> None:
    import time

    from theories.temporal_clause_logic.valid_state import MAX_HORIZON

    repro_base = {
        "theory": "temporal_clause_logic",
        "propositions": ["p"],
        "clauses": [{"type": "assertion", "lit": {"var": "p", "negated": False}}],
    }
    verify_fn = THEORY_REGISTRY["temporal_clause_logic"]
    assert callable(verify_fn)

    for bad_horizon in (MAX_HORIZON + 1, 10**6, 10**12):
        bad_spec = {**repro_base, "horizon": bad_horizon}
        t0 = time.perf_counter()
        with pytest.raises(ValueError, match="horizon"):
            verify(bad_spec)
        with pytest.raises(ValueError, match="horizon"):
            verify_fn(bad_spec)
        ok, reason = verify_candidate({**bad_spec, "sat": True})
        assert ok is False
        assert "horizon" in reason
        assert time.perf_counter() - t0 < 0.5

    max_spec = _make_certified_sat({**repro_base, "horizon": MAX_HORIZON})
    assert verify(max_spec, require_cert=True) is True
    ok_max, reason_max = verify_candidate(max_spec)
    assert ok_max is True, reason_max

