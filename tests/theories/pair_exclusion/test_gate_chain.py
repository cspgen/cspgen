"""
Gate chain integration tests for pair_exclusion theory.

Goal: verify that run_gates() correctly certifies a valid SAT/UNSAT twin pair
and correctly rejects each failure mode (pre-gate, Gate 1, Gate 2). These tests
exercise the theory-agnostic verifier layer (verifiers/gates.py) via pair_exclusion
as the concrete theory specimen. When a second theory is added, add a parallel
test_gate_chain.py in its own subdirectory.

Scope: one test per gate exit path, plus one full-chain regression pin per
certified puzzle.
"""

from tests.theories.pair_exclusion.conftest import path_predation_spec
from theories.pair_exclusion.solver import PairExclusionTheory
from verifiers.gates import run_gates

_THEORY = PairExclusionTheory()


# ---------------------------------------------------------------------------
# Full gate chain -- regression pins
# ---------------------------------------------------------------------------

def test_wgc_full_gate_chain(wgc_spec):
    result_sat = _THEORY.solve(wgc_spec)
    result_unsat = _THEORY.solve(_THEORY.make_twin(wgc_spec))

    assert result_sat.sat
    assert result_sat.formal_record["tau"] == 1
    assert result_sat.formal_record["L_min"] == 7
    assert result_sat.formal_record["N_paths"] == 2
    assert _THEORY.make_twin(wgc_spec)["capacity"] == 0
    assert not result_unsat.sat
    assert run_gates(wgc_spec, result_sat, result_unsat).passed


def test_path_predation_full_gate_chain():
    result_sat = _THEORY.solve(path_predation_spec(2))
    assert result_sat.formal_record["tau"] == 2
    assert result_sat.formal_record["L_min"] == 3
    assert result_sat.formal_record["N_paths"] == 2

    result_unsat = _THEORY.solve(path_predation_spec(1))
    assert not result_unsat.sat

    twin_unsat = _THEORY.solve(_THEORY.make_twin(path_predation_spec(2)))
    assert run_gates(path_predation_spec(2), result_sat, twin_unsat).passed


# ---------------------------------------------------------------------------
# Gate failure paths
# ---------------------------------------------------------------------------

def test_gate0_invalid_goal(wgc_spec):
    bad = {**wgc_spec, "goal": {"F": "L", "W": "R", "G": "R", "C": "R"}}
    result_sat = _THEORY.solve(wgc_spec)
    result_unsat = _THEORY.solve(_THEORY.make_twin(wgc_spec))
    gate_result = run_gates(bad, result_sat, result_unsat)
    assert not gate_result.passed
    assert gate_result.gate == 0


def test_gate1_sat_twin_unsat(wgc_spec):
    result_unsat = _THEORY.solve(_THEORY.make_twin(wgc_spec))
    gate_result = run_gates(wgc_spec, result_unsat, result_unsat)
    assert not gate_result.passed
    assert gate_result.gate == 1


def test_gate2_unsat_twin_sat(wgc_spec):
    result_sat = _THEORY.solve(wgc_spec)
    gate_result = run_gates(wgc_spec, result_sat, result_sat)
    assert not gate_result.passed
    assert gate_result.gate == 2


def test_gate1_star_3leaf_alcuin_rejects():
    # K_1,3 star at capacity=tau=1: Alcuin(K_1,3)=2 > tau=1.
    # SAT twin (cap=1) is actually UNSAT -- Gate 1 must reject.
    leaves = ["L1", "L2", "L3"]
    objects = ["E", "C"] + leaves
    spec = {
        "theory": "pair_exclusion",
        "objects": objects,
        "escort": "E",
        "start": {o: "L" for o in objects},
        "goal":  {o: "R" for o in objects},
        "predation": [["C", l] for l in leaves],
        "capacity": 1,
    }
    result_sat   = _THEORY.solve(spec)
    result_unsat = _THEORY.solve(_THEORY.make_twin(spec))
    assert not result_sat.sat
    gate_result = run_gates(spec, result_sat, result_unsat)
    assert not gate_result.passed
    assert gate_result.gate == 1


def test_disjoint_pairs_full_gate_chain():
    # 2K_2 disconnected predation at cap=tau=2: certified, L_min=3, N_paths=4.
    # Confirms full pipeline handles disconnected predation graph.
    spec = {
        "theory": "pair_exclusion",
        "objects": ["E", "A", "B", "C", "D"],
        "escort": "E",
        "start": {o: "L" for o in ["E", "A", "B", "C", "D"]},
        "goal":  {o: "R" for o in ["E", "A", "B", "C", "D"]},
        "predation": [["A", "B"], ["C", "D"]],
        "capacity": 2,
    }
    result_sat   = _THEORY.solve(spec)
    result_unsat = _THEORY.solve(_THEORY.make_twin(spec))
    assert result_sat.sat
    assert result_sat.formal_record["tau"] == 2
    assert result_sat.formal_record["L_min"] == 3
    assert result_sat.formal_record["N_paths"] == 4
    assert not result_unsat.sat
    assert run_gates(spec, result_sat, result_unsat).passed


def test_dense_bipartite_full_gate_chain():
    # K_2_2 complete bipartite predation at cap=tau=2: certified, L_min=3, N_paths=2.
    # Confirms full pipeline handles dense bipartite predation graph.
    spec = {
        "theory": "pair_exclusion",
        "objects": ["E", "A", "B", "C", "D"],
        "escort": "E",
        "start": {o: "L" for o in ["E", "A", "B", "C", "D"]},
        "goal":  {o: "R" for o in ["E", "A", "B", "C", "D"]},
        "predation": [["A", "C"], ["A", "D"], ["B", "C"], ["B", "D"]],
        "capacity": 2,
    }
    result_sat   = _THEORY.solve(spec)
    result_unsat = _THEORY.solve(_THEORY.make_twin(spec))
    assert result_sat.sat
    assert result_sat.formal_record["tau"] == 2
    assert result_sat.formal_record["L_min"] == 3
    assert result_sat.formal_record["N_paths"] == 2
    assert not result_unsat.sat
    assert run_gates(spec, result_sat, result_unsat).passed
