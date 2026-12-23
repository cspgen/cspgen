"""
Slack and deficit tests for critical_path_scheduling (T2.2a):
- scalar_bound, trivial_sat_bound (sum(w)), trivial_unsat_bound (max(w))
- make_twin(spec, deficit=...) with positive integer deficits and validation
- Gate 4 boundary rejections on real CriticalPathTheory instances
- Standalone multi-deficit UNSAT verification in verifier.py
- Adversarial slack x deficit synthesis sweep with 3-solver consensus,
  verify_candidate(), CertifiedCriticalPathSchedulingSpec, and Gate 4 checks
"""

from __future__ import annotations

import copy
from typing import Any, cast

import pytest

from generators.critical_path_scheduling.backward_synthesizer import (
    synthesize,
    synthesize_pair,
)
from theories.critical_path_scheduling.certifying_verifier import verify_candidate
from theories.critical_path_scheduling.solver import CriticalPathTheory
from theories.critical_path_scheduling.solver_bf import solve_bf
from theories.critical_path_scheduling.solver_z3 import solve_z3
from theories.critical_path_scheduling.spec_models import (
    CertifiedCriticalPathSchedulingSpec,
)
from theories.critical_path_scheduling.verifier import verify
from verifiers.gates import run_gates

_THEORY = CriticalPathTheory()

_DIAMOND_SPEC: dict[str, Any] = {
    "theory": "critical_path_scheduling",
    "entities": ["A", "B", "C", "D"],
    "dependencies": [["A", "B"], ["A", "C"], ["B", "D"], ["C", "D"]],
    "durations": {"A": 2, "B": 4, "C": 3, "D": 2},
    "deadline": 8,
}
# CP = 2 + 4 + 2 = 8, sum(w) = 11, max(w) = 4

_PARALLEL_CHAINS_SPEC: dict[str, Any] = {
    "theory": "critical_path_scheduling",
    "entities": ["A1", "A2", "B1", "B2"],
    "dependencies": [["A1", "A2"], ["B1", "B2"]],
    "durations": {"A1": 3, "A2": 4, "B1": 2, "B2": 3},
    "deadline": 7,
}
# CP = 7, sum(w) = 12, max(w) = 4

_PURE_CHAIN_SPEC: dict[str, Any] = {
    "theory": "critical_path_scheduling",
    "entities": ["A", "B", "C"],
    "dependencies": [["A", "B"], ["B", "C"]],
    "durations": {"A": 3, "B": 4, "C": 2},
    "deadline": 9,
}
# CP = 9 == sum(w), max(w) = 4

_EDGELESS_SPEC: dict[str, Any] = {
    "theory": "critical_path_scheduling",
    "entities": ["A", "B", "C"],
    "dependencies": [],
    "durations": {"A": 2, "B": 5, "C": 3},
    "deadline": 5,
}
# CP = 5 == max(w), sum(w) = 10

_SINGLE_VERTEX_SPEC: dict[str, Any] = {
    "theory": "critical_path_scheduling",
    "entities": ["A"],
    "dependencies": [],
    "durations": {"A": 4},
    "deadline": 4,
}
# CP = 4 == sum(w) == max(w)


# ---------------------------------------------------------------------------
# Cliff bounds and scalar_bound
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("spec", "expected_bound", "expected_u_triv", "expected_l_triv"),
    [
        (_DIAMOND_SPEC, 8, 11, 4),
        (_PARALLEL_CHAINS_SPEC, 7, 12, 4),
        (_PURE_CHAIN_SPEC, 9, 9, 4),
        (_EDGELESS_SPEC, 5, 10, 5),
        (_SINGLE_VERTEX_SPEC, 4, 4, 4),
    ],
)
def test_cliff_bounds_and_scalar_bound(
    spec: dict[str, Any],
    expected_bound: int,
    expected_u_triv: int,
    expected_l_triv: int,
) -> None:
    assert _THEORY.scalar_bound(spec) == expected_bound
    assert _THEORY.trivial_sat_bound(spec) == expected_u_triv
    assert _THEORY.trivial_unsat_bound(spec) == expected_l_triv


def test_trivial_unsat_bound_empty_entities_raises() -> None:
    empty_spec: dict[str, Any] = {
        "theory": "critical_path_scheduling",
        "entities": [],
        "dependencies": [],
        "durations": {},
        "deadline": 1,
    }
    with pytest.raises(ValueError, match="entity"):
        _THEORY.trivial_unsat_bound(empty_spec)


# ---------------------------------------------------------------------------
# make_twin with multi-deficit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("deficit", [1, 2, 3, 2.0])
def test_make_twin_multi_deficit_from_slacked_spec(deficit: int | float) -> None:
    slacked = {**_DIAMOND_SPEC, "deadline": 10}  # CP = 8, slack = 2
    original = copy.deepcopy(slacked)

    twin = _THEORY.make_twin(slacked, deficit=deficit)
    assert slacked == original
    assert twin["deadline"] == 8 - int(deficit)
    assert type(twin["deadline"]) is int
    assert twin["entities"] == slacked["entities"]
    assert twin["dependencies"] == slacked["dependencies"]
    assert twin["durations"] == slacked["durations"]
    assert _THEORY.solve(twin).sat is False


@pytest.mark.parametrize(
    "bad_deficit",
    [
        True,
        False,
        0,
        -1,
        1.5,
        float("nan"),
        float("inf"),
        float("-inf"),
        "2",
        None,
    ],
)
def test_make_twin_rejects_invalid_deficit(bad_deficit: Any) -> None:
    with pytest.raises(ValueError, match="deficit"):
        _THEORY.make_twin(_DIAMOND_SPEC, deficit=bad_deficit)


def test_make_twin_raises_when_deficit_reaches_zero_deadline() -> None:
    with pytest.raises(ValueError, match="critical_path_length"):
        _THEORY.make_twin(_DIAMOND_SPEC, deficit=8)
    with pytest.raises(ValueError, match="critical_path_length"):
        _THEORY.make_twin(_DIAMOND_SPEC, deficit=9)

    cyclic_spec: dict[str, Any] = {
        "theory": "critical_path_scheduling",
        "entities": ["A", "B"],
        "dependencies": [["A", "B"], ["B", "A"]],
        "durations": {"A": 2, "B": 2},
        "deadline": 5,
    }
    with pytest.raises(ValueError, match="acyclic"):
        _THEORY.make_twin(cyclic_spec, deficit=2)


# ---------------------------------------------------------------------------
# Gate 4 boundary checks on CriticalPathTheory
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("sat_deadline", "unsat_deadline", "expected_pass"),
    [
        (10, 4, True),   # U_triv - 1, L_triv
        (11, 4, False),  # D_sat == U_triv (serial bound) -> Gate 4a reject
        (10, 3, False),  # D_unsat == L_triv - 1 (single task) -> Gate 4b reject
        (8, 7, True),    # CP, CP - 1
    ],
)
def test_gate4_boundaries_on_diamond_dag(
    sat_deadline: int,
    unsat_deadline: int,
    expected_pass: bool,
) -> None:
    sat_spec = {**_DIAMOND_SPEC, "deadline": sat_deadline}
    unsat_spec = {**_DIAMOND_SPEC, "deadline": unsat_deadline}
    res_sat = _THEORY.solve(sat_spec)
    res_unsat = _THEORY.solve(unsat_spec)

    gate_res = run_gates(
        sat_spec,
        res_sat,
        res_unsat,
        check_nontriviality=True,
        twin_spec=unsat_spec,
    )
    assert gate_res.passed is expected_pass
    if expected_pass:
        assert gate_res.gate is None
        return
    assert gate_res.gate == 4


def test_gate4_rejects_pure_chain_at_zero_slack_and_edgeless_at_unit_deficit() -> None:
    chain_unsat = _THEORY.make_twin(_PURE_CHAIN_SPEC, deficit=1)
    chain_gate = run_gates(
        _PURE_CHAIN_SPEC,
        _THEORY.solve(_PURE_CHAIN_SPEC),
        _THEORY.solve(chain_unsat),
        check_nontriviality=True,
        twin_spec=chain_unsat,
    )
    assert not chain_gate.passed
    assert chain_gate.gate == 4
    assert chain_gate.signal is not None and "Gate 4a" in chain_gate.signal

    edgeless_unsat = _THEORY.make_twin(_EDGELESS_SPEC, deficit=1)
    edgeless_gate = run_gates(
        _EDGELESS_SPEC,
        _THEORY.solve(_EDGELESS_SPEC),
        _THEORY.solve(edgeless_unsat),
        check_nontriviality=True,
        twin_spec=edgeless_unsat,
    )
    assert not edgeless_gate.passed
    assert edgeless_gate.gate == 4
    assert edgeless_gate.signal is not None and "Gate 4b" in edgeless_gate.signal


# ---------------------------------------------------------------------------
# Verifier standalone multi-deficit UNSAT fix
# ---------------------------------------------------------------------------


def test_verifier_standalone_multi_deficit_unsat_uses_spec_deadline() -> None:
    base_unsat: dict[str, Any] = {
        **_DIAMOND_SPEC,
        "deadline": 6,  # CP=8, deficit=2
        "sat": False,
        "critical_path_length": 8,
        "critical_path": ["A", "B", "D"],
        "unsat_certificate": {
            "type": "deadline_exceeded",
            "critical_path": ["A", "B", "D"],
            "critical_path_duration": 8,
            "proof": "critical path duration 8 exceeds deadline 6",
        },
    }
    assert verify(base_unsat, name="standalone-d2", require_cert=True) is True

    # A non-longest path (A->C->D, weight 7 > deadline 6) is a valid UNSAT proof
    # when unsat_twin is absent, even though 7 <= CP - 1 (= 7).
    alt_path_unsat = {
        **base_unsat,
        "unsat_certificate": {
            "type": "deadline_exceeded",
            "critical_path": ["A", "C", "D"],
            "critical_path_duration": 7,
            "proof": "path duration 7 exceeds deadline 6",
        },
    }
    assert verify(alt_path_unsat, name="standalone-alt-path", require_cert=True) is True

    # A path of weight 6 <= deadline 6 must fail.
    too_short_unsat = {
        **base_unsat,
        "unsat_certificate": {
            "type": "deadline_exceeded",
            "critical_path": ["A", "B"],
            "critical_path_duration": 6,
            "proof": "invalid",
        },
    }
    assert verify(too_short_unsat, name="standalone-too-short", require_cert=True) is False

    # When unsat_twin IS present, unsat_twin["deadline"] remains authoritative.
    with_twin = {
        **alt_path_unsat,
        "unsat_twin": {
            "entities": _DIAMOND_SPEC["entities"],
            "dependencies": _DIAMOND_SPEC["dependencies"],
            "durations": _DIAMOND_SPEC["durations"],
            "deadline": 7,
        },
    }
    assert verify(with_twin, name="with-unsat-twin", require_cert=True) is False

    # Empty or null unsat_twin.deadline falls back safely to spec["deadline"].
    with_empty_twin = {**alt_path_unsat, "unsat_twin": {}}
    with_none_deadline = {**alt_path_unsat, "unsat_twin": {"deadline": None}}
    assert verify(with_empty_twin, name="empty-unsat-twin", require_cert=True) is True
    assert verify(with_none_deadline, name="none-unsat-twin-deadline", require_cert=True) is True

    # deadline=0 in unsat_twin is respected (0 is not treated as falsy None).
    with_zero_twin = {
        **base_unsat,
        "unsat_twin": {
            "entities": _DIAMOND_SPEC["entities"],
            "dependencies": _DIAMOND_SPEC["dependencies"],
            "durations": _DIAMOND_SPEC["durations"],
            "deadline": 0,
        },
    }
    assert verify(with_zero_twin, name="zero-unsat-twin-deadline", require_cert=True) is True


# ---------------------------------------------------------------------------
# Adversarial synthesizer sweep & consensus checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("slack", [0, 1, 2, 3])
@pytest.mark.parametrize("deficit", [1, 2])
def test_adversarial_synthesize_pair_sweep(slack: int, deficit: int) -> None:
    sat_spec, unsat_spec = synthesize_pair(
        target_n=6,
        target_critical_path_min=6,
        target_critical_path_max=14,
        duration_range=(1, 4),
        budget=1000,
        seed=100 + slack * 10 + deficit,
        slack=slack,
        deficit=deficit,
        check_nontriviality=True,
    )

    cp = sat_spec["critical_path_length"]
    assert sat_spec["deadline"] == cp + slack
    assert unsat_spec["deadline"] == cp - deficit
    assert sat_spec["deadline"] < sum(sat_spec["durations"].values())
    assert unsat_spec["deadline"] >= max(unsat_spec["durations"].values())

    CertifiedCriticalPathSchedulingSpec.model_validate(sat_spec)
    CertifiedCriticalPathSchedulingSpec.model_validate(unsat_spec)
    assert verify_candidate(sat_spec) == (True, "")
    assert verify_candidate(unsat_spec) == (True, "")
    assert verify(sat_spec, name=f"sat-s{slack}-d{deficit}", require_cert=True) is True
    assert verify(unsat_spec, name=f"unsat-s{slack}-d{deficit}", require_cert=True) is True

    res_sat = _THEORY.solve(sat_spec)
    res_unsat = _THEORY.solve(unsat_spec)
    z3_sat = solve_z3(sat_spec)
    z3_unsat = solve_z3(unsat_spec)
    bf_sat = solve_bf(sat_spec)
    bf_unsat = solve_bf(unsat_spec)

    assert res_sat.sat is True and z3_sat.sat is True and bf_sat.sat is True
    assert res_unsat.sat is False and z3_unsat.sat is False and bf_unsat.sat is False
    assert (
        z3_sat.formal_record["critical_path_length"]
        == bf_sat.formal_record["critical_path_length"]
        == cp
    )
    assert (
        z3_unsat.formal_record["critical_path_length"]
        == bf_unsat.formal_record["critical_path_length"]
        == cp
    )

    gate_res = run_gates(
        sat_spec,
        res_sat,
        res_unsat,
        check_nontriviality=True,
        twin_spec=unsat_spec,
    )
    assert gate_res.passed is True
    assert gate_res.gate is None


def test_synthesize_slack_deficit_single_and_impossible_cases() -> None:
    sat_spec = synthesize(
        target_n=6,
        target_critical_path_min=6,
        target_critical_path_max=14,
        duration_range=(1, 4),
        budget=500,
        seed=7,
        slack=2,
        deficit=2,
        check_nontriviality=True,
    )
    assert sat_spec is not None
    assert sat_spec["deadline"] == sat_spec["critical_path_length"] + 2
    assert sat_spec["deadline"] < sum(sat_spec["durations"].values())

    # Single vertex always has CP == sum(w) == max(w), so non-trivial window is empty.
    impossible = synthesize(
        target_n=1,
        target_critical_path_min=2,
        target_critical_path_max=5,
        budget=20,
        slack=1,
        deficit=1,
        check_nontriviality=True,
    )
    assert impossible is None

    with pytest.raises(RuntimeError, match="certifiable"):
        synthesize_pair(
            target_n=1,
            target_critical_path_min=2,
            target_critical_path_max=5,
            budget=20,
            slack=1,
            deficit=1,
            check_nontriviality=True,
        )

    # Partial-cliff mode (slack > 0, check_nontriviality=False) allows CP - deficit < max(w)
    # while still enforcing CP + slack < sum(w).
    partial_sat, partial_unsat = synthesize_pair(
        target_n=3,
        target_critical_path_min=3,
        target_critical_path_max=3,
        duration_range=(3, 3),
        budget=200,
        seed=11,
        slack=1,
        deficit=1,
        check_nontriviality=False,
    )
    assert partial_sat["deadline"] == 4 < sum(partial_sat["durations"].values())
    assert partial_unsat["deadline"] == 2 < max(partial_unsat["durations"].values())

    # Positive-slack spec still rejects a non-CPM-tight schedule in verify_candidate.
    tampered = copy.deepcopy(partial_sat)
    tampered["sat_certificate"]["schedule"]["step_0"] += 1
    ok_tampered, reason_tampered = verify_candidate(tampered)
    assert ok_tampered is False
    assert "CPM" in reason_tampered


def test_synthesize_slack_deficit_validation_and_seeded_reproducibility() -> None:
    with pytest.raises(TypeError, match="slack"):
        synthesize(4, 4, 8, slack=cast(Any, True))
    with pytest.raises(ValueError, match="slack"):
        synthesize(4, 4, 8, slack=-1)
    with pytest.raises(TypeError, match="deficit"):
        synthesize(4, 4, 8, deficit=cast(Any, False))
    with pytest.raises(ValueError, match="deficit"):
        synthesize(4, 4, 8, deficit=0)
    with pytest.raises(TypeError, match="check_nontriviality"):
        synthesize(4, 4, 8, check_nontriviality=cast(Any, 1))
    with pytest.raises(ValueError, match="target_critical_path_max"):
        synthesize(4, 2, 3, deficit=3)

    legacy = synthesize(4, 4, 8, seed=42)
    explicit = synthesize(4, 4, 8, seed=42, slack=0, deficit=1, check_nontriviality=False)
    assert legacy == explicit

    legacy_pair = synthesize_pair(4, 4, 8, seed=42)
    explicit_pair = synthesize_pair(
        4, 4, 8, seed=42, slack=0, deficit=1, check_nontriviality=False
    )
    assert legacy_pair == explicit_pair
