"""
Gate chain integration tests for parallel_workflow_cover theory (T2.2b).

Exercises run_gates() against SAT/UNSAT twin pairs. T2.2b has
has_scalar_bound()=True so Gate 3 is applicable and must be tested.

Gate sequence:
  Pre  -- validate_boundary_conditions (enforces spec schema via SpecContractError)
  1    -- SAT twin is SAT (alpha(G) <= workers)
  2    -- UNSAT twin is UNSAT (alpha(G) > workers after make_twin)
  replay_validator -- independent witness check between Gates 2 and 3
  3    -- make_unconstrained(spec) -> SAT (budget-only UNSAT, not structural)
"""

import pytest

from theories.base import SolveResult, SpecContractError
from theories.parallel_workflow_cover.solver import ParallelWorkflowCoverTheory
from verifiers.gates import run_gates

_THEORY = ParallelWorkflowCoverTheory()

# alpha(G) = 2 (antichain {A, B}). SAT with workers=2. UNSAT twin: workers=1.
_BASE_SPEC = {
    "theory": "parallel_workflow_cover",
    "entities": ["A", "B", "C"],
    "dependencies": [["A", "C"], ["B", "C"]],
    "workers": 2,
}


# ---------------------------------------------------------------------------
# Full-chain pass
# ---------------------------------------------------------------------------

def test_full_gate_chain():
    result_sat = _THEORY.solve(_BASE_SPEC)
    result_unsat = _THEORY.solve(_THEORY.make_twin(_BASE_SPEC))

    assert result_sat.sat is True
    assert result_sat.formal_record["Antichain_size"] == 2
    assert result_unsat.sat is False
    assert result_unsat.formal_record["unsat_reason"] == "budget_exceeded"

    gate_result = run_gates(_BASE_SPEC, result_sat, result_unsat)
    assert gate_result.passed is True
    assert gate_result.gate is None


# ---------------------------------------------------------------------------
# Gate 1 failure: SAT twin is UNSAT
# ---------------------------------------------------------------------------

def test_gate1_sat_twin_unsat():
    result_unsat = _THEORY.solve(_THEORY.make_twin(_BASE_SPEC))

    gate_result = run_gates(_BASE_SPEC, result_unsat, result_unsat)
    assert gate_result.passed is False
    assert gate_result.gate == 1


# ---------------------------------------------------------------------------
# Gate 2 failure: UNSAT twin is SAT
# ---------------------------------------------------------------------------

def test_gate2_unsat_twin_sat():
    result_sat = _THEORY.solve(_BASE_SPEC)

    gate_result = run_gates(_BASE_SPEC, result_sat, result_sat)
    assert gate_result.passed is False
    assert gate_result.gate == 2


# ---------------------------------------------------------------------------
# Gate 3 failure: cyclic spec bypasses boundary validation; Gate 3 catches it
# ---------------------------------------------------------------------------

def test_gate3_unconstrained_unsat(monkeypatch):
    cyclic_spec = {
        "theory": "parallel_workflow_cover",
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "B"], ["B", "C"], ["C", "A"]],
        "workers": 3,
    }

    fake_model = {"chain_cover": [["A", "B", "C"]], "Order": ["A", "B", "C"]}
    result_sat = SolveResult(sat=True, model=fake_model, formal_record={})
    result_unsat = SolveResult(sat=False, model=None, formal_record={})

    # Bypass validate_witness -- a cyclic spec has no valid chain cover
    monkeypatch.setattr(ParallelWorkflowCoverTheory, "validate_witness", lambda self, spec, model: True)
    # make_unconstrained returns cyclic_spec unchanged (cycle is still there)
    monkeypatch.setattr(ParallelWorkflowCoverTheory, "make_unconstrained", lambda self, spec: spec)

    gate_result = run_gates(cyclic_spec, result_sat, result_unsat)
    assert gate_result.passed is False
    assert gate_result.gate == 3


# ---------------------------------------------------------------------------
# Replay validator (between Gates 2 and 3): witness rejected -> RuntimeError
# ---------------------------------------------------------------------------

def test_replay_validator_witness_rejected(monkeypatch):
    result_sat = _THEORY.solve(_BASE_SPEC)
    result_unsat = _THEORY.solve(_THEORY.make_twin(_BASE_SPEC))

    monkeypatch.setattr(ParallelWorkflowCoverTheory, "validate_witness", lambda self, spec, model: False)

    with pytest.raises(RuntimeError):
        run_gates(_BASE_SPEC, result_sat, result_unsat)


# ---------------------------------------------------------------------------
# Pre-gate (gate 0): invalid spec raises SpecContractError
# ---------------------------------------------------------------------------

def test_pregate_invalid_spec():
    bad_spec = {"theory": "parallel_workflow_cover", "entities": ["A", "B"]}  # missing workers, dependencies
    dummy = SolveResult(sat=True, model={}, formal_record={})

    with pytest.raises(SpecContractError):
        run_gates(bad_spec, dummy, dummy)
