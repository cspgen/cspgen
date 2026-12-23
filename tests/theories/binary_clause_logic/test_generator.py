"""
Integration tests for generators/binary_clause_logic/backward_synthesizer.py.

Verifies the generator round-trip -- certified output passes CertifiedBinaryClauseLogicSpec
validation, includes at least one disjunction clause (OR coverage), and has all variables
forced (admission gate invariant 5). Also verifies seeded reproducibility, global RNG
isolation, boundary validation, and the solver polarity guard regression.
"""

import random

import pytest

from generators.binary_clause_logic import backward_synthesizer
from generators.binary_clause_logic.backward_synthesizer import (
    _all_variables_forced,
    synthesize,
    synthesize_pair,
)
from theories.base import SolveResult
from theories.binary_clause_logic.certifying_verifier import verify_candidate
from theories.binary_clause_logic.solver import (
    BinaryClauseLogicTheory,
    _build_implication_graph,
)
from theories.binary_clause_logic.spec_models import CertifiedBinaryClauseLogicSpec
from verifiers.gates import GateResult


def test_generator_round_trip():
    certified = synthesize(n=3, seed=0)
    assert certified is not None
    CertifiedBinaryClauseLogicSpec.model_validate(certified)


def test_generator_or_coverage():
    certified = synthesize(n=3, seed=0)
    assert certified is not None
    assert any(c["type"] == "disjunction" for c in certified["clauses"])


def test_generator_admission_gate():
    certified = synthesize(n=3, seed=0)
    assert certified is not None
    for prop in certified["propositions"]:
        assert prop in certified["Model"]
        assert isinstance(certified["Model"][prop], bool)


def test_generator_budget_exhausted_returns_none(monkeypatch):
    monkeypatch.setattr(
        backward_synthesizer,
        "run_gates",
        lambda *a, **kw: GateResult(passed=False, gate=1, signal="forced fail"),
    )
    result = synthesize(n=3, budget=5, seed=0)
    assert result is None


def test_generator_seeded_reproducibility():
    spec1 = synthesize(n=3, seed=42)
    spec2 = synthesize(n=3, seed=42)
    assert spec1 == spec2


def test_generator_does_not_mutate_global_rng():
    state_before = random.getstate()
    synthesize(n=3, seed=42)
    state_after = random.getstate()
    assert state_before == state_after


def test_solver_polarity_guard_regression(monkeypatch):
    fake_sat = SolveResult(
        sat=True,
        model={"Model": {}},
        formal_record={
            "Model": {},
            "uniqueness_by": "generator_admission",
            "contradiction_var": None,
            "contradiction_scc": None,
            "unsat_reason": None,
            "sat_certificate": {"type": "truth_assignment", "assignment": {}},
            "unsat_certificate": None,
        },
    )
    monkeypatch.setattr(BinaryClauseLogicTheory, "solve", lambda self, spec: fake_sat)
    result = synthesize(n=3, budget=5, seed=0)
    assert result is None


@pytest.mark.parametrize("bad_kwargs, match", [
    ({"n": 1}, "n must be an integer >= 2"),
    ({"n": True}, "n must be an integer >= 2"),
    ({"n": 3, "budget": 0}, "budget must be >= 1"),
    ({"n": 3, "budget": True}, "budget must be >= 1"),
])
def test_generator_boundary_validation_rejects(bad_kwargs, match):
    with pytest.raises(ValueError, match=match):
        synthesize(**bad_kwargs)


def test_generator_no_self_implications():
    for seed in range(10):
        certified = synthesize(n=4, seed=seed)
        assert certified is not None
        for clause in certified["clauses"]:
            if clause["type"] == "implication":
                assert clause["ante"]["var"] != clause["cons"]["var"]


def test_generator_disjunction_is_critical_path():
    # At n=2 and n=3, there is exactly one disjunction clause and it forces order[1].
    for n in (2, 3):
        certified = synthesize(n=n, seed=0)
        assert certified is not None
        disjs = [c for c in certified["clauses"] if c["type"] == "disjunction"]
        assert len(disjs) == 1
        without_disj = [c for c in certified["clauses"] if c["type"] != "disjunction"]
        H = _build_implication_graph(certified["propositions"], without_disj)
        assert _all_variables_forced(H, certified["propositions"]) is False


def test_generator_all_three_clause_types_present_for_n_ge_3():
    for seed in range(5):
        certified = synthesize(n=3, seed=seed)
        assert certified is not None
        ctypes = {c["type"] for c in certified["clauses"]}
        assert ctypes == {"assertion", "disjunction", "implication"}


def test_generator_synthesize_pair_passes_certifying_verifier_and_spec_model():
    sat_spec, unsat_spec = synthesize_pair(n=3, seed=0)
    ok_sat, reason_sat = verify_candidate(sat_spec)
    assert ok_sat is True, reason_sat
    ok_unsat, reason_unsat = verify_candidate(unsat_spec)
    assert ok_unsat is True, reason_unsat
    CertifiedBinaryClauseLogicSpec.model_validate(sat_spec)
    CertifiedBinaryClauseLogicSpec.model_validate(unsat_spec)


def test_generator_n_equals_2_succeeds():
    certified = synthesize(n=2, seed=0)
    assert certified is not None
    assert len(certified["propositions"]) == 2
    ok, reason = verify_candidate(certified)
    assert ok is True, reason
    CertifiedBinaryClauseLogicSpec.model_validate(certified)
