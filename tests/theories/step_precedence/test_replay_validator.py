"""
Unit tests for theories/step_precedence/replay_validator.py.

Verifies that replay_validator accepts valid orderings and rejects violated
orderings. Independent correctness check on the solver: if replay_validator
returns False on a model the solver called SAT, that is a solver error.
"""

import pytest

from theories.step_precedence.replay_validator import replay_validator
from theories.step_precedence.solver import StepPrecedenceTheory

_THEORY = StepPrecedenceTheory()


# --- accepts -----------------------------------------------------------------

def test_accepts_solver_witness(regression_spec):
    result = _THEORY.solve(regression_spec)
    assert result.sat is True
    assert result.model is not None
    assert replay_validator(regression_spec, result.model)


def test_accepts_valid_ordering_explicit():
    spec = {
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "B"], ["B", "C"]],
    }
    assert replay_validator(spec, {"Order":["A", "B", "C"]})


def test_accepts_antichain_any_ordering():
    spec = {"entities": ["X", "Y", "Z"], "dependencies": []}
    assert replay_validator(spec, {"Order":["Z", "X", "Y"]})


def test_accepts_diamond_both_orderings():
    spec = {
        "entities": ["A", "B", "C", "D"],
        "dependencies": [["A", "B"], ["A", "C"], ["B", "D"], ["C", "D"]],
    }
    assert replay_validator(spec, {"Order":["A", "B", "C", "D"]})
    assert replay_validator(spec, {"Order":["A", "C", "B", "D"]})


# --- rejects -----------------------------------------------------------------

def test_rejects_violated_dependency():
    spec = {
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "B"], ["B", "C"]],
    }
    assert not replay_validator(spec, {"Order":["B", "A", "C"]})


def test_rejects_missing_entity():
    spec = {
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "B"]],
    }
    assert not replay_validator(spec, {"Order":["A", "B"]})


def test_rejects_extra_entity():
    spec = {
        "entities": ["A", "B"],
        "dependencies": [["A", "B"]],
    }
    assert not replay_validator(spec, {"Order":["A", "B", "C"]})


def test_rejects_duplicate_in_ordering():
    spec = {
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "B"]],
    }
    assert not replay_validator(spec, {"Order":["A", "A", "C"]})


# --- malformed input ---------------------------------------------------------

def test_missing_spec_key_raises():
    with pytest.raises(KeyError):
        replay_validator({"entities": ["A"]}, {"Order":["A"]})


def test_missing_model_key_returns_false():
    spec = {"entities": ["A"], "dependencies": []}
    assert replay_validator(spec, {}) is False


@pytest.mark.parametrize(
    "bad_model",
    [
        None,
        [],
        "Order",
        123,
        {},
        {"order": ["A", "B"]},
        {"wrong_key": ["A", "B"]},
        {"Order": None},
        {"Order": ("A", "B")},
        {"Order": 42},
        {"Order": {"A": 0, "B": 1}},
        {"Order": [1, []]},
        {"Order": [{"a": 1}, "B"]},
        {"Order": [["A"], "B"]},
    ],
    ids=[
        "none",
        "list",
        "str",
        "int",
        "empty_dict",
        "lowercase_order",
        "wrong_key",
        "order_none",
        "order_tuple",
        "order_int",
        "order_dict",
        "order_unhashable_list",
        "order_unhashable_dict",
        "order_nested_list",
    ],
)
def test_malformed_candidate_model_returns_false_without_raising(bad_model):
    from theories.base import load_theory

    spec = {"entities": ["A", "B"], "dependencies": [["A", "B"]]}
    assert replay_validator(spec, bad_model) is False
    assert load_theory("step_precedence").validate_witness(spec, bad_model) is False


def test_accepts_model_with_extra_keys():
    spec = {"entities": ["A", "B"], "dependencies": [["A", "B"]]}
    assert replay_validator(spec, {"Order": ["A", "B"], "extra": 123}) is True


def test_rejects_ghost_node_in_dependency():
    # dependency references entity not in spec["entities"];
    # now raises ValueError (spec domain error) rather than returning False
    spec = {
        "entities": ["A", "B"],
        "dependencies": [["A", "X"]],
    }
    with pytest.raises(ValueError, match="not in entities"):
        replay_validator(spec, {"Order":["A", "B"]})


@pytest.mark.parametrize(
    "bad_spec",
    [
        {"entities": [], "dependencies": []},
        {"entities": [["A"], "B"], "dependencies": []},
        {"entities": ["A", "B"], "dependencies": [[{}, "B"]]},
        {"entities": ["A", "B"], "dependencies": [["A", "B"]], "semantics": {"strict_total_order": False}},
        {"entities": ["A", "B"], "dependencies": [["A", "B"]], "semantics": {"unknown": True}},
    ],
)
def test_malformed_spec_or_semantics_raises(bad_spec):
    with pytest.raises(ValueError):
        replay_validator(bad_spec, {"Order": ["A", "B"]})


def test_unhashable_ordering_returns_false_without_raising():
    spec = {"entities": ["A", "B"], "dependencies": [["A", "B"]]}
    assert replay_validator(spec, {"Order": [["A"], "B"]}) is False


# --- tamper lambda pattern ---------------------------------------------------

_STEP_PRECEDENCE_CHAIN = {
    "entities": ["A", "B", "C"],
    "dependencies": [["A", "B"], ["B", "C"]],
}


@pytest.fixture(scope="module")  # solver runs once for the full parametrize grid
def pristine_model():
    result = _THEORY.solve(_STEP_PRECEDENCE_CHAIN)
    assert result.model is not None
    return result.model


@pytest.mark.parametrize("tamper_fn, label", [
    (lambda m: dict(m, Order=list(reversed(m["Order"]))), "reversed_order"),
    (lambda m: dict(m, Order=m["Order"][:-1]), "drop_last_entity"),
    (lambda m: dict(m, Order=m["Order"] + ["__phantom__"]), "phantom_entity"),
])
def test_replay_validator_tampered(pristine_model, tamper_fn, label):
    tampered = tamper_fn(pristine_model)
    assert not replay_validator(_STEP_PRECEDENCE_CHAIN, tampered), f"{label} should be rejected"
