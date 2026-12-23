"""
P6 [solver-consensus] - Solver Consensus Invariants.

Four invariants tested here:

Metric sentinel preservation - critical_path_length consensus must compare raw values
including None. {None, 10} has len 2 (disagree). Filtering None before
comparing masked cyclic-vs-deadline disagreement.

Modality gating (SAT) - verify() with require_cert=True dispatches only SAT
cert checks when nx_sat is True. An absent unsat_certificate must not fail.

Modality gating (UNSAT) - verify() with require_cert=True dispatches only
unsat_cert checks when nx_sat is False and nx_cp is not None (deadline-exceeded).
Absent critical_path / ordering / sat_certificate must not fail.

Total engine exhaustion - when all engines return inconclusive (None) sat
results, verify() must raise RuntimeError rather than silently agree on
an empty consensus set.

See docs/guides/code_audit_criteria.md P6 [solver-consensus].
"""

from unittest.mock import patch

import pytest
from pydantic import ValidationError

from theories.base import SolveResult
from theories.critical_path_scheduling.verifier import verify
from theories.step_precedence.spec_models import CertifiedStepPrecedenceSpec
from theories.weighted_exclusion.verifier import verify as weighted_exclusion_verify

_critical_path_sat = {
    "entities": ["A", "B", "C"],
    "dependencies": [["A", "B"], ["B", "C"]],
    "durations": {"A": 3, "B": 4, "C": 2},
    "deadline": 9,
    "critical_path_length": 9,
    "critical_path": ["A", "B", "C"],
    "Order": ["A", "B", "C"],
    "sat_certificate": {"schedule": {"A": 0, "B": 3, "C": 7}},
}

_critical_path_unsat = {
    "entities": ["A", "B", "C"],
    "dependencies": [["A", "B"], ["B", "C"]],
    "durations": {"A": 3, "B": 4, "C": 2},
    "deadline": 8,
    "critical_path_length": 9,
    "unsat_certificate": {"critical_path": ["A", "B", "C"]},
    # twin_deadline = stored_cp - 1 = 8; path weight 9 > 8 ✓
}

_BASE = {
    "entities": ["A", "B", "C"],
    "dependencies": [["A", "B"], ["B", "C"]],
    "durations": {"A": 3, "B": 4, "C": 2},
    "deadline": 8,
}


# ===========================================================================
# Metric sentinel preservation
# ===========================================================================

def test_consensus_rejects_cycle_vs_finite_metric_disagreement():
    # nx reports cyclic UNSAT (critical_path_length=None); bf reports deadline-exceeded (critical_path_length=10)
    # all_critical_path_lengths = {None, 10}; len == 2 -> critical_path_lengths_agree = False -> verify returns False
    bf_stub = SolveResult(
        sat=False,
        model=None,
        formal_record={"sat": False, "critical_path_length": 10, "unsat_type": "deadline_exceeded"},
    )
    with (
        patch("theories.critical_path_scheduling.verifier._nx_solve", return_value=(False, None)),
        patch("theories.critical_path_scheduling.verifier.solve_bf", return_value=bf_stub),
        patch("theories.critical_path_scheduling.verifier._z3_solve", return_value=(None, None, False)),
    ):
        result = verify(_BASE, name="disagreement-test")
    assert result is False


# ===========================================================================
# Modality gating
# ===========================================================================

def test_pure_sat_spec_passes_without_unsat_cert():
    assert verify(_critical_path_sat, name="pure-sat", require_cert=True) is True


def test_pure_unsat_spec_passes_without_sat_cert():
    assert verify(_critical_path_unsat, name="pure-unsat", require_cert=True) is True


# ===========================================================================
# Total engine exhaustion
# ===========================================================================

def test_total_engine_exhaustion_raises_runtime_error():
    bf_stub = SolveResult(sat=None, model=None, formal_record={})  # type: ignore[arg-type]
    with (
        patch("theories.critical_path_scheduling.verifier._nx_solve", return_value=(None, None)),
        patch("theories.critical_path_scheduling.verifier.solve_bf", return_value=bf_stub),
        patch("theories.critical_path_scheduling.verifier._z3_solve", return_value=(None, None, False)),
    ):
        with pytest.raises(RuntimeError, match="inconclusive"):
            verify(_BASE)


# ===========================================================================
# step_precedence modality gating - single-trace certificate mutual exclusivity
# ===========================================================================

_STEP_PRECEDENCE_CERTIFIED_SAT = {
    "theory": "step_precedence",
    "entities": ["A", "B", "C"],
    "dependencies": [["A", "B"], ["B", "C"]],
    "N_ord": 1,
    "Order": ["A", "B", "C"],
    "longest_path_hops": 2,
    "sat": True,
    "sat_certificate": "SAT",
    "unsat_certificate": None,
    "twin_path": None,
}

_STEP_PRECEDENCE_CERTIFIED_UNSAT = {
    "theory": "step_precedence",
    "entities": ["A", "B", "C"],
    "dependencies": [["A", "B"], ["B", "A"]],
    "N_ord": None,
    "Order": None,
    "longest_path_hops": None,
    "sat": False,
    "sat_certificate": None,
    "unsat_certificate": {
        "type": "cycle",
        "cycle": [["A", "B"], ["B", "A"]],
        "proof": "directed cycle",
    },
    "twin_path": None,
}


def test_step_precedence_certified_baselines_validate():
    sat_model = CertifiedStepPrecedenceSpec.model_validate(_STEP_PRECEDENCE_CERTIFIED_SAT)
    unsat_model = CertifiedStepPrecedenceSpec.model_validate(_STEP_PRECEDENCE_CERTIFIED_UNSAT)
    assert sat_model.sat is True
    assert unsat_model.sat is False


def test_step_precedence_sat_requires_sat_certificate_and_forbids_unsat_certificate():
    missing_cert = {
        k: v for k, v in _STEP_PRECEDENCE_CERTIFIED_SAT.items() if k != "sat_certificate"
    }
    with pytest.raises(ValidationError):
        CertifiedStepPrecedenceSpec.model_validate(missing_cert)

    null_cert = {**_STEP_PRECEDENCE_CERTIFIED_SAT, "sat_certificate": None}
    with pytest.raises(ValidationError):
        CertifiedStepPrecedenceSpec.model_validate(null_cert)

    both_certs = {
        **_STEP_PRECEDENCE_CERTIFIED_SAT,
        "unsat_certificate": _STEP_PRECEDENCE_CERTIFIED_UNSAT["unsat_certificate"],
    }
    with pytest.raises(ValidationError):
        CertifiedStepPrecedenceSpec.model_validate(both_certs)


def test_step_precedence_unsat_requires_unsat_certificate_and_forbids_sat_certificate():
    missing_cert = {
        k: v for k, v in _STEP_PRECEDENCE_CERTIFIED_UNSAT.items() if k != "unsat_certificate"
    }
    with pytest.raises(ValidationError):
        CertifiedStepPrecedenceSpec.model_validate(missing_cert)

    null_cert = {**_STEP_PRECEDENCE_CERTIFIED_UNSAT, "unsat_certificate": None}
    with pytest.raises(ValidationError):
        CertifiedStepPrecedenceSpec.model_validate(null_cert)

    both_certs = {**_STEP_PRECEDENCE_CERTIFIED_UNSAT, "sat_certificate": "SAT"}
    with pytest.raises(ValidationError):
        CertifiedStepPrecedenceSpec.model_validate(both_certs)


# ===========================================================================
# weighted_exclusion: P6 [solver-consensus] & R10 [multistate-propagation]
# ===========================================================================

_WEIGHTED_EXCLUSION_BASE = {
    "entities": ["a", "b"],
    "conflicts": [["a", "b"]],
    "weights": {"a": 2.0, "b": 3.0},
    "budget": 2.0,
}

_WEIGHTED_EXCLUSION_PURE_SAT = {
    **_WEIGHTED_EXCLUSION_BASE,
    "cut_weight": 2.0,
    "cover": ["a"],
    "bipartition": [["a"], ["b"]],
    "flow_dict": {"a": {"b": 2.0}, "b": {}},
}

_WEIGHTED_EXCLUSION_PURE_UNSAT = {
    **_WEIGHTED_EXCLUSION_BASE,
    "budget": 1.0,
    "cut_weight": 2.0,
    "bipartition": [["a"], ["b"]],
    "unsat_certificate": {
        "type": "min_cut",
        "cut_weight": 2.0,
        "bipartition": [["a"], ["b"]],
        "cut_partition": [[], ["a", "b"]],
        "flow_dict": {"a": {"b": 2.0}, "b": {}},
        "proof": "Max-Flow Min-Cut: tau_w(G) = 2.0 > budget = 1.0",
        "argument": "No cover within budget.",
    },
}


@pytest.mark.parametrize(
    ("nx_res", "bf_res"),
    [
        ((True, 2.0), (True, None, True)),
        ((True, None), (True, 2.0, True)),
        ((False, 2.0), (False, None, True)),
        ((False, None), (False, 2.0, True)),
    ],
)
def test_weighted_exclusion_metric_sentinel_preservation(nx_res, bf_res):
    with (
        patch("theories.weighted_exclusion.verifier._nx_solve", return_value=nx_res),
        patch("theories.weighted_exclusion.verifier._bf_solve", return_value=bf_res),
    ):
        assert weighted_exclusion_verify(_WEIGHTED_EXCLUSION_BASE, name="we-sentinel-disagree") is False


def test_weighted_exclusion_pure_sat_passes_without_unsat_cert():
    assert weighted_exclusion_verify(_WEIGHTED_EXCLUSION_PURE_SAT, name="we-pure-sat", require_cert=True) is True


def test_weighted_exclusion_pure_unsat_passes_without_sat_cert():
    assert weighted_exclusion_verify(_WEIGHTED_EXCLUSION_PURE_UNSAT, name="we-pure-unsat", require_cert=True) is True


def test_weighted_exclusion_total_engine_exhaustion_raises_runtime_error():
    with (
        patch("theories.weighted_exclusion.verifier._nx_solve", return_value=(None, None)),
        patch("theories.weighted_exclusion.verifier._bf_solve", return_value=(None, None, False)),
    ):
        with pytest.raises(RuntimeError, match="inconclusive"):
            weighted_exclusion_verify(_WEIGHTED_EXCLUSION_BASE)
