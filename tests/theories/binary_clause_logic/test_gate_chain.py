"""
Gate chain integration tests for binary_clause_logic theory (T3.1).

Exercises run_gates() against SAT/UNSAT twin pairs. T3.1 has
has_scalar_bound()=False so Gate 3 is skipped -- run_gates returns
GateResult(passed=True, gate=None) immediately after Gate 2 passes.

Gate sequence:
  Pre  -- validate_boundary_conditions (enforces spec schema via SpecContractError)
  1    -- SAT twin is SAT (formula is satisfiable)
  2    -- UNSAT twin is UNSAT (make_twin injects a contradiction)
  replay_validator -- independent witness check between Gates 2 and 3
  Gate 3 NOT applicable (has_scalar_bound() returns False)
"""

import pytest

from theories.base import SolveResult, SpecContractError
from theories.binary_clause_logic.solver import BinaryClauseLogicTheory
from verifiers.gates import run_gates

_THEORY = BinaryClauseLogicTheory()

_BASE_SPEC = {
    "theory": "binary_clause_logic",
    "propositions": ["north_gate_breached", "alarm_silent", "south_gate_breached"],
    "clauses": [
        {
            "type": "disjunction",
            "literals": [
                {"var": "north_gate_breached", "negated": False},
                {"var": "south_gate_breached", "negated": False},
            ],
        },
        {
            "type": "implication",
            "ante": {"var": "north_gate_breached", "negated": False},
            "cons": {"var": "alarm_silent", "negated": True},
        },
        {"type": "assertion", "lit": {"var": "alarm_silent", "negated": False}},
    ],
}


# ---------------------------------------------------------------------------
# Full-chain pass
# ---------------------------------------------------------------------------

def test_full_gate_chain():
    result_sat = _THEORY.solve(_BASE_SPEC)
    result_unsat = _THEORY.solve(_THEORY.make_twin(_BASE_SPEC))

    assert result_sat.sat is True
    assert result_unsat.sat is False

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
# Replay validator (between Gates 2 and 3): witness rejected -> RuntimeError
# ---------------------------------------------------------------------------

def test_witness_rejected(monkeypatch):
    result_sat = _THEORY.solve(_BASE_SPEC)
    result_unsat = _THEORY.solve(_THEORY.make_twin(_BASE_SPEC))

    monkeypatch.setattr(BinaryClauseLogicTheory, "validate_witness", lambda self, spec, model: False)

    with pytest.raises(RuntimeError):
        run_gates(_BASE_SPEC, result_sat, result_unsat)


# ---------------------------------------------------------------------------
# Pre-gate (gate 0): invalid spec raises SpecContractError
# ---------------------------------------------------------------------------

def test_pregate_invalid_spec():
    bad_spec = {
        "theory": "binary_clause_logic",
        "clauses": [
            {"type": "assertion", "lit": {"var": "alarm_silent", "negated": False}},
        ],
    }  # missing "propositions"
    dummy = SolveResult(sat=True, model={}, formal_record={})

    with pytest.raises(SpecContractError):
        run_gates(bad_spec, dummy, dummy)
