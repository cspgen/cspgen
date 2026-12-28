"""Unit tests for theories/temporal_clause_logic/replay_validator.py."""

from __future__ import annotations

import copy

import pytest

from theories.temporal_clause_logic.replay_validator import replay_validator
from theories.temporal_clause_logic.solver import TemporalClauseLogicTheory


@pytest.fixture(scope="module")
def pristine_pin_spec() -> dict:
    return {
        "theory": "temporal_clause_logic",
        "propositions": ["a", "b", "c"],
        "horizon": 1,
        "clauses": [
            {"type": "assertion", "lit": {"var": "a", "negated": False, "step": 0}},
            {
                "type": "disjunction",
                "literals": [
                    {"var": "a", "negated": True, "step": 0},
                    {"var": "b", "negated": False, "step": 0},
                ],
            },
            {
                "type": "implication",
                "ante": {"var": "b", "negated": False, "step": 0},
                "cons": {"var": "c", "negated": True, "step": 0},
            },
            {
                "type": "implication",
                "ante": {"var": "b", "negated": False, "step": 0},
                "cons": {"var": "a", "negated": True, "step": 1},
            },
            {
                "type": "disjunction",
                "literals": [
                    {"var": "c", "negated": False, "step": 0},
                    {"var": "b", "negated": False, "step": 1},
                ],
            },
            {
                "type": "implication",
                "ante": {"var": "c", "negated": True, "step": 0},
                "cons": {"var": "c", "negated": False, "step": 1},
            },
        ],
    }


@pytest.fixture(scope="module")
def pristine_model(pristine_pin_spec: dict) -> dict:
    res = TemporalClauseLogicTheory().solve(pristine_pin_spec)
    assert res.sat is True
    assert res.model is not None
    return res.model


def test_genuine_witness_passes(pristine_pin_spec: dict, pristine_model: dict) -> None:
    theory = TemporalClauseLogicTheory()
    assert replay_validator(pristine_pin_spec, pristine_model) is True
    assert theory.validate_witness(pristine_pin_spec, pristine_model) is True


@pytest.mark.parametrize(
    "tamper_fn",
    [
        lambda m: "not_a_dict",
        lambda m: {},
        lambda m: {"Model": "not_a_dict"},
        lambda m: {"Model": {k: v for k, v in m["Model"].items() if k != "c"}},
        lambda m: {"Model": {**m["Model"], "extra": [True, False]}},
        lambda m: {"Model": {**m["Model"], "a": [True]}},
        lambda m: {"Model": {**m["Model"], "a": [True, False, True]}},
        lambda m: {"Model": {**m["Model"], "a": [1, False]}},
        lambda m: {"Model": {**m["Model"], "a": ["True", False]}},
        lambda m: {"Model": {**m["Model"], "a": [False, False]}},  # violates assertion a(0)
        lambda m: {"Model": {**m["Model"], "b": [False, True]}},  # violates disj ~a(0) v b(0)
        lambda m: {"Model": {**m["Model"], "c": [True, True]}},   # violates imp b(0) -> ~c(0)
    ],
)
def test_tampered_models_rejected(
    pristine_pin_spec: dict, pristine_model: dict, tamper_fn
) -> None:
    bad_model = tamper_fn(copy.deepcopy(pristine_model))
    assert replay_validator(pristine_pin_spec, bad_model) is False


def test_stepless_clause_violation_at_higher_step(stepless_spec: dict) -> None:
    valid_model = {"Model": {"a": [True, True, True], "b": [True, True, True]}}
    assert replay_validator(stepless_spec, valid_model) is True

    violates_step_2 = {"Model": {"a": [True, True, True], "b": [True, True, False]}}
    assert replay_validator(stepless_spec, violates_step_2) is False


def test_malformed_spec_returns_false_without_raising(
    pristine_pin_spec: dict, pristine_model: dict
) -> None:
    bad_h = copy.deepcopy(pristine_pin_spec)
    bad_h["horizon"] = 0
    assert replay_validator(bad_h, pristine_model) is False

    bad_none = copy.deepcopy(pristine_pin_spec)
    bad_none["clauses"][0]["lit"]["step"] = None
    assert replay_validator(bad_none, pristine_model) is False

    bad_asym = copy.deepcopy(pristine_pin_spec)
    del bad_asym["clauses"][2]["cons"]["step"]
    assert replay_validator(bad_asym, pristine_model) is False


def test_replay_validator_semantics_accepts_canonical_and_rejects_invalid(
    pristine_pin_spec: dict, pristine_model: dict
) -> None:
    canonical = {
        **pristine_pin_spec,
        "semantics": {
            "horizon_steps_inclusive": True,
            "stepless_quantification": "forall_steps_0_to_horizon",
            "implication_direction": "ante_implies_cons",
        },
    }
    assert replay_validator(canonical, pristine_model) is True

    for bad_sem in (
        "canonical",
        {"unknown_rule": True},
        {"horizon_steps_inclusive": False},
        {"horizon_steps_inclusive": 1},
        {"stepless_quantification": "exists_step"},
        {"implication_direction": "cons_implies_ante"},
    ):
        with pytest.raises(ValueError, match="semantics"):
            replay_validator({**pristine_pin_spec, "semantics": bad_sem}, pristine_model)


def test_replay_validator_horizon_bounds() -> None:
    import time

    from theories.temporal_clause_logic.valid_state import MAX_HORIZON

    repro_base = {
        "theory": "temporal_clause_logic",
        "propositions": ["p"],
        "clauses": [{"type": "assertion", "lit": {"var": "p", "negated": False}}],
    }
    for bad_horizon in (MAX_HORIZON + 1, 10**6, 10**12):
        t0 = time.perf_counter()
        assert (
            replay_validator(
                {**repro_base, "horizon": bad_horizon},
                {"Model": {"p": [True]}},
            )
            is False
        )
        assert time.perf_counter() - t0 < 0.5

    max_spec = {**repro_base, "horizon": MAX_HORIZON}
    max_model = {"Model": {"p": [True] * (MAX_HORIZON + 1)}}
    assert replay_validator(max_spec, max_model) is True

