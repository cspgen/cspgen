"""
Slack and deficit tests for weighted_exclusion (T1.2b):
- scalar_bound, per-component trivial_sat_bound, single-edge trivial_unsat_bound
- Disconnected components, isolated vertices, empty conflicts, odd cycles
- make_twin(spec, deficit=...) with float/int deficits and strict validation
- Gate 4 boundary rejections on real WeightedExclusionTheory instances
- Adversarial slack x deficit synthesis sweep with NetworkX+BF consensus,
  verify(), verify_candidate(), CertifiedWeightedExclusionSpec, and Gate 4 checks
"""

from __future__ import annotations

import copy
import math
from typing import Any, cast

import pytest

from generators.weighted_exclusion.backward_synthesizer import (
    _certify_unsat,
    synthesize,
    synthesize_pair,
)
from theories.base import SpecContractError
from theories.weighted_exclusion.certifying_verifier import verify_candidate
from theories.weighted_exclusion.replay_validator import validate_witness
from theories.weighted_exclusion.solver import WeightedExclusionTheory
from theories.weighted_exclusion.solver_bf import solve_bf
from theories.weighted_exclusion.spec_models import CertifiedWeightedExclusionSpec
from theories.weighted_exclusion.verifier import verify
from verifiers.gates import run_gates

_THEORY = WeightedExclusionTheory()

# Connected 6-vertex split-cover graph:
# Optimal cover {b1, b2} has tau_w = 4.0.
# Side weights: {a1, c1, b2} = 10.0, {b1, a2, c2} = 10.0 -> U_triv = 10.0.
# Every edge has min(w(u), w(v)) = 2.0 -> L_triv = 2.0.
_CONNECTED_WINDOW_SPEC: dict[str, Any] = {
    "theory": "weighted_exclusion",
    "entities": ["a1", "a2", "b1", "b2", "c1", "c2"],
    "conflicts": [
        ["a1", "b1"],
        ["b1", "c1"],
        ["a2", "b2"],
        ["b2", "c2"],
        ["b1", "b2"],
    ],
    "weights": {"a1": 4, "a2": 4, "b1": 2, "b2": 2, "c1": 4, "c2": 4},
    "budget": 4.0,
}

# Disconnected 2-component graph:
# Component 1: a1-b1-c1-d1 with w=(3,2,1,3): side weights 4 vs 5, tau_w1=3.0 ({b1,c1}), L1=2.0
# Component 2: a2-b2-c2-d2 with w=(6,2,2,4): side weights 8 vs 6, tau_w2=4.0 ({b2,c2}), L2=2.0
# Per-component U_triv = 4.0 + 6.0 = 10.0 (strictly tighter than naive global aligned 11.0).
# Total tau_w = 7.0, L_triv = 2.0.
_DISCONNECTED_SPEC: dict[str, Any] = {
    "theory": "weighted_exclusion",
    "entities": ["a1", "b1", "c1", "d1", "a2", "b2", "c2", "d2"],
    "conflicts": [
        ["a1", "b1"],
        ["b1", "c1"],
        ["c1", "d1"],
        ["a2", "b2"],
        ["b2", "c2"],
        ["c2", "d2"],
    ],
    "weights": {
        "a1": 3,
        "b1": 2,
        "c1": 1,
        "d1": 3,
        "a2": 6,
        "b2": 2,
        "c2": 2,
        "d2": 4,
    },
    "budget": 7.0,
}

_K22_UNIFORM_SPEC: dict[str, Any] = {
    "theory": "weighted_exclusion",
    "entities": ["a", "b", "c", "d"],
    "conflicts": [["a", "c"], ["a", "d"], ["b", "c"], ["b", "d"]],
    "weights": {"a": 1, "b": 1, "c": 1, "d": 1},
    "budget": 2.0,
}


# ---------------------------------------------------------------------------
# Cliff bounds and scalar_bound
# ---------------------------------------------------------------------------


def test_cliff_bounds_connected_disconnected_isolated_and_empty() -> None:
    assert _THEORY.scalar_bound(_CONNECTED_WINDOW_SPEC) == 4.0
    assert _THEORY.trivial_sat_bound(_CONNECTED_WINDOW_SPEC) == 10.0
    assert _THEORY.trivial_unsat_bound(_CONNECTED_WINDOW_SPEC) == 2.0

    assert _THEORY.scalar_bound(_DISCONNECTED_SPEC) == 7.0
    assert _THEORY.trivial_sat_bound(_DISCONNECTED_SPEC) == 10.0
    assert _THEORY.trivial_unsat_bound(_DISCONNECTED_SPEC) == 2.0

    # Isolated degree-0 entity with large weight contributes 0.0 to U_triv.
    with_isolated = {
        **_CONNECTED_WINDOW_SPEC,
        "entities": [*_CONNECTED_WINDOW_SPEC["entities"], "iso"],
        "weights": {**_CONNECTED_WINDOW_SPEC["weights"], "iso": 100.0},
    }
    assert _THEORY.trivial_sat_bound(with_isolated) == 10.0
    assert _THEORY.trivial_unsat_bound(with_isolated) == 2.0

    empty_conflicts: dict[str, Any] = {
        "theory": "weighted_exclusion",
        "entities": ["a", "b"],
        "conflicts": [],
        "weights": {"a": 3.0, "b": 5.0},
        "budget": 0.0,
    }
    assert _THEORY.trivial_sat_bound(empty_conflicts) == 0.0
    with pytest.raises(ValueError, match="empty conflict graph"):
        _THEORY.trivial_unsat_bound(empty_conflicts)


def test_cliff_bounds_reject_non_bipartite_graph() -> None:
    odd_cycle: dict[str, Any] = {
        "theory": "weighted_exclusion",
        "entities": ["a", "b", "c"],
        "conflicts": [["a", "b"], ["b", "c"], ["c", "a"]],
        "weights": {"a": 1, "b": 1, "c": 1},
        "budget": 2.0,
    }
    with pytest.raises(SpecContractError, match="bipartite"):
        _THEORY.trivial_sat_bound(odd_cycle)
    with pytest.raises(SpecContractError, match="bipartite"):
        _THEORY.trivial_unsat_bound(odd_cycle)


# ---------------------------------------------------------------------------
# make_twin with multi-deficit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("deficit", [1.0, 2.0, 0.5, 4.0, 2])
def test_make_twin_multi_deficit_from_slacked_spec(deficit: int | float) -> None:
    slacked = {**_CONNECTED_WINDOW_SPEC, "budget": 5.5}  # tau_w = 4.0, slack = 1.5
    original = copy.deepcopy(slacked)

    twin = _THEORY.make_twin(slacked, deficit=deficit)
    assert slacked == original
    assert twin["budget"] == pytest.approx(4.0 - float(deficit))
    assert isinstance(twin["budget"], float)
    assert _THEORY.solve(twin).sat is False


@pytest.mark.parametrize(
    "bad_deficit",
    [
        True,
        False,
        0,
        0.0,
        -1,
        -0.5,
        float("nan"),
        float("inf"),
        float("-inf"),
        "1",
        None,
    ],
)
def test_make_twin_rejects_invalid_deficit(bad_deficit: Any) -> None:
    with pytest.raises(ValueError, match="deficit"):
        _THEORY.make_twin(_CONNECTED_WINDOW_SPEC, deficit=bad_deficit)


def test_make_twin_rejects_excessive_and_sub_ulp_deficits() -> None:
    with pytest.raises(ValueError, match="exceeds cut_weight"):
        _THEORY.make_twin(_CONNECTED_WINDOW_SPEC, deficit=4.5)

    with pytest.raises(ValueError, match="too small"):
        _THEORY.make_twin(_CONNECTED_WINDOW_SPEC, deficit=1e-30)

    empty_conflicts: dict[str, Any] = {
        "theory": "weighted_exclusion",
        "entities": ["a", "b"],
        "conflicts": [],
        "weights": {"a": 1.0, "b": 1.0},
        "budget": 0.0,
    }
    with pytest.raises(ValueError, match="empty conflict graph"):
        _THEORY.make_twin(empty_conflicts, deficit=2.0)

    odd_cycle: dict[str, Any] = {
        "theory": "weighted_exclusion",
        "entities": ["a", "b", "c"],
        "conflicts": [["a", "b"], ["b", "c"], ["c", "a"]],
        "weights": {"a": 1.0, "b": 1.0, "c": 1.0},
        "budget": 2.0,
    }
    with pytest.raises(SpecContractError, match="bipartite"):
        _THEORY.make_twin(odd_cycle, deficit=2.0)


def test_zero_budget_unsat_twin_certifies_and_verifies_end_to_end() -> None:
    twin_zero = _THEORY.make_twin(_CONNECTED_WINDOW_SPEC, deficit=4.0)
    assert twin_zero["budget"] == 0.0

    res_unsat = _THEORY.solve(twin_zero)
    bf_unsat = solve_bf(twin_zero)
    assert res_unsat.sat is False
    assert bf_unsat is not None and bf_unsat.sat is False
    assert not validate_witness(twin_zero, {"cover": ["b1", "b2"]})

    certified_zero = _certify_unsat(twin_zero, res_unsat, solver_agreement="NetworkX+BF")
    CertifiedWeightedExclusionSpec.model_validate(certified_zero)
    assert verify_candidate(certified_zero) == (True, "")
    assert verify(certified_zero, name="zero-budget-unsat", require_cert=True) is True


# ---------------------------------------------------------------------------
# Gate 4 boundary checks on WeightedExclusionTheory
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("sat_budget", "unsat_budget", "expected_pass", "signal_tag"),
    [
        (9.5, 2.0, True, None),          # U_triv - 0.5, L_triv
        (10.0, 2.0, False, "Gate 4a"),   # budget == U_triv
        (9.5, 1.5, False, "Gate 4b"),    # budget == L_triv - 0.5
        (4.0, 3.0, True, None),          # tau_w, tau_w - 1
    ],
)
def test_gate4_boundaries_on_connected_spec(
    sat_budget: float,
    unsat_budget: float,
    expected_pass: bool,
    signal_tag: str | None,
) -> None:
    sat_spec = {**_CONNECTED_WINDOW_SPEC, "budget": sat_budget}
    unsat_spec = {**_CONNECTED_WINDOW_SPEC, "budget": unsat_budget}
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
    assert gate_res.signal is not None
    assert signal_tag is not None and signal_tag in gate_res.signal


def test_gate4_disconnected_per_component_cliff_and_k22_rejection() -> None:
    # For _DISCONNECTED_SPEC, per-component U_triv is 10.0 (< 11.0 global side min).
    disconn_sat_fail = {**_DISCONNECTED_SPEC, "budget": 10.0}
    disconn_unsat = _THEORY.make_twin(disconn_sat_fail, deficit=1.0)
    gate_disconn_fail = run_gates(
        disconn_sat_fail,
        _THEORY.solve(disconn_sat_fail),
        _THEORY.solve(disconn_unsat),
        check_nontriviality=True,
        twin_spec=disconn_unsat,
    )
    assert not gate_disconn_fail.passed
    assert gate_disconn_fail.gate == 4
    assert gate_disconn_fail.signal is not None and "Gate 4a" in gate_disconn_fail.signal

    disconn_sat_ok = {**_DISCONNECTED_SPEC, "budget": 9.0}
    gate_disconn_ok = run_gates(
        disconn_sat_ok,
        _THEORY.solve(disconn_sat_ok),
        _THEORY.solve(disconn_unsat),
        check_nontriviality=True,
        twin_spec=disconn_unsat,
    )
    assert gate_disconn_ok.passed

    k22_unsat = _THEORY.make_twin(_K22_UNIFORM_SPEC, deficit=1.0)
    k22_gate = run_gates(
        _K22_UNIFORM_SPEC,
        _THEORY.solve(_K22_UNIFORM_SPEC),
        _THEORY.solve(k22_unsat),
        check_nontriviality=True,
        twin_spec=k22_unsat,
    )
    assert not k22_gate.passed
    assert k22_gate.gate == 4
    assert k22_gate.signal is not None and "Gate 4a" in k22_gate.signal


# ---------------------------------------------------------------------------
# Adversarial synthesizer sweep & consensus checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("slack", [0.0, 1.0, 2.0])
@pytest.mark.parametrize("deficit", [1.0, 2.0])
def test_adversarial_synthesize_pair_sweep(slack: float, deficit: float) -> None:
    sat_spec, unsat_spec = synthesize_pair(
        seed=200 + int(slack) * 10 + int(deficit),
        max_retries=1000,
        slack=slack,
        deficit=deficit,
        check_nontriviality=True,
    )

    cw = sat_spec["cut_weight"]
    assert math.isclose(sat_spec["budget"], cw + slack, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(unsat_spec["budget"], cw - deficit, rel_tol=1e-9, abs_tol=1e-9)
    assert sat_spec["budget"] < _THEORY.trivial_sat_bound(sat_spec)
    assert unsat_spec["budget"] >= _THEORY.trivial_unsat_bound(unsat_spec)
    assert sat_spec["solver_agreement"] == "NetworkX+BF"
    assert unsat_spec["solver_agreement"] == "NetworkX+BF"

    CertifiedWeightedExclusionSpec.model_validate(sat_spec)
    CertifiedWeightedExclusionSpec.model_validate(unsat_spec)
    assert verify_candidate(sat_spec) == (True, "")
    assert verify_candidate(unsat_spec) == (True, "")
    assert verify(sat_spec, name=f"sat-s{slack}-d{deficit}", require_cert=True) is True
    assert verify(unsat_spec, name=f"unsat-s{slack}-d{deficit}", require_cert=True) is True

    res_sat = _THEORY.solve(sat_spec)
    res_unsat = _THEORY.solve(unsat_spec)
    bf_sat = solve_bf(sat_spec)
    bf_unsat = solve_bf(unsat_spec)
    assert bf_sat is not None and bf_unsat is not None
    assert res_sat.sat is True and bf_sat.sat is True
    assert res_unsat.sat is False and bf_unsat.sat is False
    assert math.isclose(bf_sat.formal_record["cut_weight"], cw, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(bf_unsat.formal_record["cut_weight"], cw, rel_tol=1e-9, abs_tol=1e-9)

    gate_res = run_gates(
        sat_spec,
        res_sat,
        res_unsat,
        check_nontriviality=True,
        twin_spec=unsat_spec,
    )
    assert gate_res.passed is True
    assert gate_res.gate is None


def test_synthesize_fractional_and_partial_cliff_modes() -> None:
    sat_frac, unsat_frac = synthesize_pair(
        seed=42,
        max_retries=1000,
        slack=0.5,
        deficit=0.5,
        check_nontriviality=True,
    )
    cw = sat_frac["cut_weight"]
    assert math.isclose(sat_frac["budget"], cw + 0.5, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(unsat_frac["budget"], cw - 0.5, rel_tol=1e-9, abs_tol=1e-9)
    assert verify(sat_frac, name="frac-sat", require_cert=True) is True
    assert verify(unsat_frac, name="frac-unsat", require_cert=True) is True
    assert verify_candidate(sat_frac) == (True, "")
    assert verify_candidate(unsat_frac) == (True, "")

    partial_sat = synthesize(
        seed=42,
        max_retries=1000,
        slack=1.0,
        deficit=1.0,
        check_nontriviality=False,
    )
    assert partial_sat["budget"] == pytest.approx(partial_sat["cut_weight"] + 1.0)
    assert partial_sat["budget"] < _THEORY.trivial_sat_bound(partial_sat)

    targeted_sat, targeted_unsat = synthesize_pair(
        target_cut_weight=3.0,
        seed=42,
        max_retries=1000,
        slack=1.0,
        deficit=1.0,
        check_nontriviality=True,
    )
    assert targeted_sat["cut_weight"] == 3.0
    assert targeted_sat["budget"] == 4.0
    assert targeted_unsat["budget"] == 2.0

    skip_small_sat, skip_small_unsat = synthesize_pair(
        seed=0,
        max_retries=200,
        slack=0.0,
        deficit=2.0,
        check_nontriviality=False,
    )
    assert skip_small_unsat["budget"] >= 0.0
    assert skip_small_sat["cut_weight"] >= 2.0


def test_synthesize_slack_deficit_validation_and_reproducibility() -> None:
    with pytest.raises(TypeError, match="slack"):
        synthesize(slack=cast(Any, True))
    with pytest.raises(ValueError, match="slack"):
        synthesize(slack=-0.1)
    with pytest.raises(ValueError, match="slack"):
        synthesize(slack=float("nan"))
    with pytest.raises(TypeError, match="deficit"):
        synthesize(deficit=cast(Any, False))
    with pytest.raises(ValueError, match="deficit"):
        synthesize(deficit=0.0)
    with pytest.raises(ValueError, match="deficit"):
        synthesize(deficit=float("inf"))
    with pytest.raises(TypeError, match="check_nontriviality"):
        synthesize(check_nontriviality=cast(Any, 1))
    with pytest.raises(ValueError, match="target_cut_weight"):
        synthesize(target_cut_weight=1.0, deficit=2.0)

    legacy = synthesize(seed=42)
    explicit = synthesize(seed=42, slack=0.0, deficit=1.0, check_nontriviality=False)
    assert legacy == explicit

    legacy_pair = synthesize_pair(seed=42)
    explicit_pair = synthesize_pair(seed=42, slack=0.0, deficit=1.0, check_nontriviality=False)
    assert legacy_pair == explicit_pair
