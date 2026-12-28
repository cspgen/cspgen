"""
Unit tests for theories/pair_exclusion/replay_validator.py.

Goal: verify that replay_validator() accepts a genuine solver witness and
rejects tampered witnesses. This is an independent correctness check on the
solver: if replay_validator() rejects a model that Z3 called SAT, the solver
has a defect. Pure Python, no Z3 dependency in the validator itself.
"""

import copy

import pytest

from theories.pair_exclusion.replay_validator import replay_validator
from theories.pair_exclusion.solver import PairExclusionTheory

_THEORY = PairExclusionTheory()


def test_replay_validator_valid(wgc_spec):
    result = _THEORY.solve(wgc_spec)
    assert result.model is not None
    assert replay_validator(wgc_spec, result.model)


@pytest.mark.parametrize("tamper_fn, label", [
    (
        lambda m: m.__setitem__(1, {**m[1], "W": "R"}) or m,
        "teleport",
    ),
    (
        lambda m: m.__setitem__(0, {**m[0], "G": "R"}) or m,
        "wrong_start",
    ),
    (
        lambda m: m.__setitem__(1, {**m[1], "C": "R"}) or m,
        "capacity_violation",
    ),
])
def test_replay_validator_tampered(wgc_spec, tamper_fn, label):
    result = _THEORY.solve(wgc_spec)
    assert result.model is not None
    model = copy.deepcopy(result.model)
    tamper_fn(model)
    assert not replay_validator(wgc_spec, model), f"{label} should be rejected"


@pytest.mark.parametrize("bad_override", [
    {"capacity": True},
    {"capacity": -1},
    {"objects": [["F"], "W", "G", "C"]},
    {"objects": ["F"]},
    {"start": {"F": ["L"], "W": "L", "G": "L", "C": "L"}},
    {"predation": [["F", "W"]]},
    {"semantics": {"capacity_excludes_escort": False}},
    {"semantics": {"unknown": True}},
])
def test_replay_validator_rejects_bad_spec_with_value_error(wgc_spec, bad_override):
    with pytest.raises(ValueError):
        replay_validator({**wgc_spec, **bad_override}, {0: wgc_spec["start"]})


def test_capacity_zero_escort_only_passes_solve_validate_and_run_gates():
    from theories.base import SolveResult
    from verifiers.gates import run_gates

    spec = {
        "theory": "pair_exclusion",
        "objects": ["E", "A"],
        "escort": "E",
        "capacity": 0,
        "start": {"E": "L", "A": "R"},
        "goal": {"E": "R", "A": "R"},
        "predation": [],
    }
    res_sat = _THEORY.solve(spec)
    assert res_sat.sat is True
    assert res_sat.model is not None
    assert replay_validator(spec, res_sat.model) is True
    assert _THEORY.validate_witness(spec, res_sat.model) is True
    gate = run_gates(spec, res_sat, SolveResult(sat=False, model=None, formal_record={}))
    assert gate.passed is True
    assert gate.gate is None

    # Moving cargo with capacity=0 must still be rejected as a bad witness.
    cargo_move_spec = {
        **spec,
        "start": {"E": "L", "A": "L"},
        "goal": {"E": "R", "A": "R"},
    }
    bad_model = {0: {"E": "L", "A": "L"}, 1: {"E": "R", "A": "R"}}
    assert replay_validator(cargo_move_spec, bad_model) is False


@pytest.mark.parametrize("bad_model", [
    None,
    {},
    {True: {}},
    {0: {"F": ["L"], "W": "L", "G": "L", "C": "L"}},
])
def test_replay_validator_malformed_model_returns_false(wgc_spec, bad_model):
    assert replay_validator(wgc_spec, bad_model) is False


def test_replay_validator_rejects_start_equals_goal():
    spec = {
        "theory": "pair_exclusion",
        "objects": ["F", "W"],
        "escort": "F",
        "start": {"F": "L", "W": "L"},
        "goal": {"F": "L", "W": "L"},
        "predation": [],
        "capacity": 1,
    }
    with pytest.raises(ValueError, match="must differ"):
        replay_validator(spec, {0: spec["start"]})

