"""
Gate chain integration tests for critical_path_scheduling theory (T2.2a).

Exercises run_gates() against SAT/UNSAT twin pairs. Unlike T2.1, T2.2a has
has_scalar_bound()=True so Gate 3 is applicable and must be tested.

Gate sequence:
  Pre  -- validate_boundary_conditions (enforces spec schema via SpecContractError)
  1    -- SAT twin is SAT (CP(G,w) <= deadline, DAG)
  2    -- UNSAT twin is UNSAT (CP(G,w) > deadline after make_twin)
  replay_validator -- independent witness check between Gates 2 and 3
  3    -- make_unconstrained(spec) -> SAT (deadline-only UNSAT, not structural)
"""


from theories.base import SolveResult
from theories.critical_path_scheduling.solver import CriticalPathTheory
from verifiers.gates import run_gates

_THEORY = CriticalPathTheory()

_BASE_SPEC = {
    "theory": "critical_path_scheduling",
    "entities": ["A", "B", "C"],
    "dependencies": [["A", "B"], ["B", "C"]],
    "durations": {"A": 3, "B": 4, "C": 2},
    "deadline": 9,
}


# ---------------------------------------------------------------------------
# Full-chain pass
# ---------------------------------------------------------------------------

def test_full_chain_regression_pin():
    spec = _BASE_SPEC
    result_sat = _THEORY.solve(spec)
    result_unsat = _THEORY.solve(_THEORY.make_twin(spec))

    assert result_sat.sat is True
    assert result_sat.formal_record["critical_path_length"] == 9
    assert result_sat.formal_record["critical_path"] == ["A", "B", "C"]
    assert result_unsat.sat is False
    assert result_unsat.formal_record["unsat_certificate"]["type"] == "deadline_exceeded"

    gate_result = run_gates(spec, result_sat, result_unsat)
    assert gate_result.passed is True
    assert gate_result.gate is None


def test_full_chain_diamond():
    spec = {
        "theory": "critical_path_scheduling",
        "entities": ["A", "B", "C", "D"],
        "dependencies": [["A", "B"], ["A", "C"], ["B", "D"], ["C", "D"]],
        "durations": {"A": 1, "B": 5, "C": 1, "D": 1},
        "deadline": 7,
    }
    result_sat = _THEORY.solve(spec)
    result_unsat = _THEORY.solve(_THEORY.make_twin(spec))

    assert result_sat.sat is True
    assert result_unsat.sat is False

    gate_result = run_gates(spec, result_sat, result_unsat)
    assert gate_result.passed is True


def test_full_chain_parallel_chains():
    spec = {
        "theory": "critical_path_scheduling",
        "entities": ["A1", "A2", "B1", "B2"],
        "dependencies": [["A1", "A2"], ["B1", "B2"]],
        "durations": {"A1": 3, "A2": 4, "B1": 2, "B2": 1},
        "deadline": 7,
    }
    result_sat = _THEORY.solve(spec)
    result_unsat = _THEORY.solve(_THEORY.make_twin(spec))

    assert result_sat.sat is True
    assert result_unsat.sat is False

    gate_result = run_gates(spec, result_sat, result_unsat)
    assert gate_result.passed is True


def test_full_chain_make_unconstrained_on_unsat_twin():
    # Explicit Gate 3 assertion: make_unconstrained(make_twin(spec)) -> SAT
    spec = _BASE_SPEC
    unsat_twin = _THEORY.make_twin(spec)
    unconstrained = _THEORY.make_unconstrained(unsat_twin)
    assert _THEORY.solve(unconstrained).sat is True


# ---------------------------------------------------------------------------
# Gate 1 failure: SAT twin is UNSAT (CP > deadline)
# ---------------------------------------------------------------------------

def test_gate1_critical_path_exceeds_deadline():
    # Solve a spec where CP=9 > deadline=8 - result_sat.sat=False -> Gate 1 fires
    spec = {**_BASE_SPEC, "deadline": 8}
    result_sat = _THEORY.solve(spec)         # UNSAT: CP=9 > 8
    result_unsat = _THEORY.solve(spec)       # also UNSAT; Gate 1 fires before Gate 2

    assert result_sat.sat is False

    gate_result = run_gates(spec, result_sat, result_unsat)
    assert gate_result.passed is False
    assert gate_result.gate == 1


def test_gate1_passed_unsat_result_as_sat():
    # Directly pass the UNSAT twin's result as result_sat - Gate 1 must reject
    spec = _BASE_SPEC
    result_unsat = _THEORY.solve(_THEORY.make_twin(spec))

    gate_result = run_gates(spec, result_unsat, result_unsat)
    assert gate_result.passed is False
    assert gate_result.gate == 1


# ---------------------------------------------------------------------------
# Gate 2 failure: UNSAT twin is SAT (pass SAT twin in both slots)
# ---------------------------------------------------------------------------

def test_gate2_unsat_twin_is_sat():
    # Pass SAT result in both slots - Gate 2 must reject
    spec = _BASE_SPEC
    result_sat = _THEORY.solve(spec)

    gate_result = run_gates(spec, result_sat, result_sat)
    assert gate_result.passed is False
    assert gate_result.gate == 2


# ---------------------------------------------------------------------------
# Gate 3 failure: cyclic spec bypasses prefilter; Gate 3 catches it
# ---------------------------------------------------------------------------

def test_gate3_cyclic_spec_caught(monkeypatch):
    # Simulate a spec with a directed cycle that slipped past the prefilter.
    # make_unconstrained(cyclic_spec) still has the cycle -> solve -> structural UNSAT
    # -> Gate 3 fires.
    #
    # Gates 1 and 2 are satisfied by fake SolveResults.
    # The replay validator is bypassed via monkeypatch - a cyclic spec has no
    # valid topological ordering, so validate_witness would legitimately fail,
    # but that failure is not what Gate 3 is testing.
    cyclic_spec = {
        "theory": "critical_path_scheduling",
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "B"], ["B", "C"], ["C", "A"]],
        "durations": {"A": 1, "B": 1, "C": 1},
        "deadline": 10,
    }

    fake_model = {
        "Order": ["A", "B", "C"],
        "critical_path_length": 3,
        "critical_path": ["A", "B", "C"],
    }
    result_sat = SolveResult(sat=True, model=fake_model, formal_record={})
    result_unsat = SolveResult(sat=False, model=None, formal_record={})

    # Bypass witness validation so Gate 3 is the catching point.
    # Must patch the class (not the instance) because run_gates calls load_theory()
    # which creates a fresh CriticalPathTheory instance.
    monkeypatch.setattr(CriticalPathTheory, "validate_witness", lambda self, spec, model: True)

    gate_result = run_gates(cyclic_spec, result_sat, result_unsat)
    assert gate_result.passed is False
    assert gate_result.gate == 3
