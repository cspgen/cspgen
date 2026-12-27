"""
Unit tests for theories/parallel_workflow_cover/replay_validator.py.

Covers: accept genuine solver witness; reject missing entity, duplicate entity,
no-path consecutive pair, cover exceeds workers; spec defect raises.
"""

import pytest

from theories.parallel_workflow_cover.replay_validator import replay_validator
from theories.parallel_workflow_cover.solver import ParallelWorkflowCoverTheory


def _make_fan_in():
    return {
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "C"], ["B", "C"]],
        "workers": 2,
    }


# ---------------------------------------------------------------------------
# Accepts
# ---------------------------------------------------------------------------

def test_accepts_solver_witness(regression_spec):
    result = ParallelWorkflowCoverTheory().solve(regression_spec)
    assert result.sat is True
    assert result.model is not None
    assert replay_validator(regression_spec, result.model) is True


def test_accepts_explicit_valid_cover():
    assert replay_validator(_make_fan_in(), {"chain_cover": [["A", "C"], ["B"]]}) is True


def test_accepts_single_chain_total_order():
    spec = {
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "B"], ["B", "C"]],
        "workers": 1,
    }
    assert replay_validator(spec, {"chain_cover": [["A", "B", "C"]]}) is True


def test_accepts_singleton_chains():
    # Disconnected entities, each in its own chain
    spec = {"entities": ["X", "Y"], "dependencies": [], "workers": 2}
    assert replay_validator(spec, {"chain_cover": [["X"], ["Y"]]}) is True


# ---------------------------------------------------------------------------
# Rejects - entity coverage failures
# ---------------------------------------------------------------------------

def test_rejects_missing_entity_in_cover():
    # B is absent from all chains
    assert replay_validator(_make_fan_in(), {"chain_cover": [["A", "C"]]}) is False


def test_rejects_entity_in_two_chains():
    # C appears in both chains
    assert replay_validator(_make_fan_in(), {"chain_cover": [["A", "C"], ["B", "C"]]}) is False


def test_rejects_extra_entity_not_in_spec():
    # D is not declared in entities
    assert replay_validator(_make_fan_in(), {"chain_cover": [["A", "C"], ["B"], ["D"]]}) is False


# ---------------------------------------------------------------------------
# Rejects - path failures
# ---------------------------------------------------------------------------

def test_rejects_consecutive_pair_no_path():
    # A->B has no directed path in fan-in spec (only A->C and B->C exist)
    assert replay_validator(_make_fan_in(), {"chain_cover": [["A", "B"], ["C"]]}) is False


def test_rejects_reverse_direction():
    spec = {"entities": ["A", "B"], "dependencies": [["A", "B"]], "workers": 1}
    assert replay_validator(spec, {"chain_cover": [["B", "A"]]}) is False


# ---------------------------------------------------------------------------
# Rejects - budget failures
# ---------------------------------------------------------------------------

def test_rejects_cover_exceeds_workers():
    spec = {"entities": ["A", "B", "C"], "dependencies": [["A", "C"], ["B", "C"]], "workers": 1}
    assert replay_validator(spec, {"chain_cover": [["A", "C"], ["B"]]}) is False


# ---------------------------------------------------------------------------
# Spec defects raise
# ---------------------------------------------------------------------------

def test_missing_workers_key_raises():
    with pytest.raises(KeyError):
        replay_validator(
            {"entities": ["A", "B"], "dependencies": []},
            {"chain_cover": [["A"], ["B"]]},
        )


# ---------------------------------------------------------------------------
# Ticket #55 regressions: optional Order witness validation
# ---------------------------------------------------------------------------


def _make_diamond():
    return {
        "entities": ["A", "B", "C", "D"],
        "dependencies": [["A", "B"], ["A", "C"], ["B", "D"], ["C", "D"]],
        "workers": 2,
    }


def test_accepts_valid_order_and_omitted_order():
    spec = _make_fan_in()
    theory = ParallelWorkflowCoverTheory()
    solved = theory.solve(spec)
    assert solved.sat is True
    assert solved.model is not None

    # Solver output (includes Order)
    assert replay_validator(spec, solved.model) is True
    assert theory.validate_witness(spec, solved.model) is True

    # Alternative valid topological ordering
    alt_model = {"chain_cover": [["A", "C"], ["B"]], "Order": ["B", "A", "C"]}
    assert replay_validator(spec, alt_model) is True
    assert theory.validate_witness(spec, alt_model) is True

    # Omitted Order (RLVR receiver contract)
    no_order_model = {"chain_cover": [["A", "C"], ["B"]]}
    assert replay_validator(spec, no_order_model) is True
    assert theory.validate_witness(spec, no_order_model) is True


@pytest.mark.parametrize(
    "bad_order",
    [
        None,
        "ABC",
        ("A", "B", "C"),
        123,
        True,
        {},
        ["A", "B"],
        [],
        ["A", "B", "C", "A"],
        ["A", "A", "C"],
        ["A", "B", "D"],
        [["A"], "B", "C"],
        ["C", "A", "B"],
    ],
)
def test_rejects_invalid_order_when_present(bad_order):
    spec = _make_fan_in()
    model = {"chain_cover": [["A", "C"], ["B"]], "Order": bad_order}
    assert replay_validator(spec, model) is False
    assert ParallelWorkflowCoverTheory().validate_witness(spec, model) is False


def test_rejects_reversed_edge_order_in_four_node_dag():
    spec = _make_diamond()
    good_model = {"chain_cover": [["A", "B", "D"], ["C"]], "Order": ["A", "C", "B", "D"]}
    bad_model = {"chain_cover": [["A", "B", "D"], ["C"]], "Order": ["A", "B", "D", "C"]}
    assert replay_validator(spec, good_model) is True
    assert replay_validator(spec, bad_model) is False
    assert ParallelWorkflowCoverTheory().validate_witness(spec, bad_model) is False


def test_rlvr_grading_accepts_omitted_order_and_rejects_invalid_order():
    import json

    from verifiers.rlvr_reward import EvalItem, grade_single_theory_response

    spec = _make_fan_in()
    item = EvalItem(
        item_id="parallel_workflow_fan_in_test",
        kind="single_theory",
        theory="parallel_workflow_cover",
        level=0,
        prose="stub",
        spec=spec,
        expected_sat=True,
    )

    valid_without_order = json.dumps(
        {"sat": True, "witness": {"chain_cover": [["A", "C"], ["B"]]}}
    )
    assert grade_single_theory_response(item, valid_without_order).passed is True

    valid_with_order = json.dumps(
        {
            "sat": True,
            "witness": {"chain_cover": [["A", "C"], ["B"]], "order": ["B", "A", "C"]},
        }
    )
    assert grade_single_theory_response(item, valid_with_order).passed is True

    for key in ("order", "Order"):
        for bad_order in (None, ["A", "B"], ["C", "A", "B"]):
            payload = json.dumps(
                {
                    "sat": True,
                    "witness": {"chain_cover": [["A", "C"], ["B"]], key: bad_order},
                }
            )
            res = grade_single_theory_response(item, payload)
            assert res.passed is False, f"expected rejection for {key}={bad_order!r}"
