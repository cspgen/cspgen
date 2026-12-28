"""Unit tests for theories/temporal_clause_logic/prefilter.py."""

from __future__ import annotations

import copy
import time

import pytest

from theories.temporal_clause_logic.prefilter import prefilter
from theories.temporal_clause_logic.solver import TemporalClauseLogicTheory


def test_prefilter_passes_valid_specs(
    temporal_pin_3_h1: dict,
    temporal_pin_3_h1_unsat_twin: dict,
    stepless_spec: dict,
) -> None:
    theory = TemporalClauseLogicTheory()
    assert prefilter(temporal_pin_3_h1) is True
    assert theory.prefilter(temporal_pin_3_h1) is True
    # Different steps do not trigger TC1
    assert prefilter(temporal_pin_3_h1_unsat_twin) is True
    assert prefilter(stepless_spec) is True


def test_prefilter_tc1_step_step_conflict() -> None:
    spec = {
        "propositions": ["a"],
        "horizon": 2,
        "clauses": [
            {"type": "assertion", "lit": {"var": "a", "negated": False, "step": 1}},
            {"type": "assertion", "lit": {"var": "a", "negated": True, "step": 1}},
        ],
    }
    assert prefilter(spec) is False


def test_prefilter_tc1_stepless_stepless_conflict() -> None:
    spec = {
        "propositions": ["a"],
        "horizon": 2,
        "clauses": [
            {"type": "assertion", "lit": {"var": "a", "negated": False}},
            {"type": "assertion", "lit": {"var": "a", "negated": True}},
        ],
    }
    assert prefilter(spec) is False


@pytest.mark.parametrize("stepless_first", [True, False])
def test_prefilter_tc1_mixed_stepless_step_conflict(stepless_first: bool) -> None:
    c_stepless = {"type": "assertion", "lit": {"var": "a", "negated": False}}
    c_stepped = {"type": "assertion", "lit": {"var": "a", "negated": True, "step": 2}}
    clauses = [c_stepless, c_stepped] if stepless_first else [c_stepped, c_stepless]
    spec = {"propositions": ["a"], "horizon": 2, "clauses": clauses}
    assert prefilter(spec) is False


def test_prefilter_allows_different_step_assertions() -> None:
    spec = {
        "propositions": ["a"],
        "horizon": 2,
        "clauses": [
            {"type": "assertion", "lit": {"var": "a", "negated": False, "step": 0}},
            {"type": "assertion", "lit": {"var": "a", "negated": True, "step": 1}},
        ],
    }
    assert prefilter(spec) is True


@pytest.mark.parametrize("missing_key", ["propositions", "clauses", "horizon"])
def test_prefilter_missing_top_level_key_raises_key_error(
    temporal_pin_3_h1: dict, missing_key: str
) -> None:
    bad = copy.deepcopy(temporal_pin_3_h1)
    del bad[missing_key]
    with pytest.raises(KeyError):
        prefilter(bad)


def test_prefilter_rejects_schema_violations_without_raising(temporal_pin_3_h1: dict) -> None:
    assert prefilter("not_a_dict") is False  # type: ignore[arg-type]

    # horizon = 0, bool horizon
    for bad_h in (0, -1, True, False, "1"):
        s = copy.deepcopy(temporal_pin_3_h1)
        s["horizon"] = bad_h
        assert prefilter(s) is False

    # explicit "step": None
    s_none = copy.deepcopy(temporal_pin_3_h1)
    s_none["clauses"][0]["lit"]["step"] = None
    assert prefilter(s_none) is False

    # bool step
    s_bstep = copy.deepcopy(temporal_pin_3_h1)
    s_bstep["clauses"][0]["lit"]["step"] = True
    assert prefilter(s_bstep) is False

    # out-of-range step
    s_oor = copy.deepcopy(temporal_pin_3_h1)
    s_oor["clauses"][0]["lit"]["step"] = 2
    assert prefilter(s_oor) is False

    # asymmetric implication
    s_asym_imp = copy.deepcopy(temporal_pin_3_h1)
    del s_asym_imp["clauses"][2]["cons"]["step"]
    assert prefilter(s_asym_imp) is False

    # asymmetric disjunction
    s_asym_disj = copy.deepcopy(temporal_pin_3_h1)
    del s_asym_disj["clauses"][1]["literals"][1]["step"]
    assert prefilter(s_asym_disj) is False

    # unhashable propositions and unhashable var
    s_unhash_p = copy.deepcopy(temporal_pin_3_h1)
    s_unhash_p["propositions"] = [["a"]]
    assert prefilter(s_unhash_p) is False

    s_unhash_v = copy.deepcopy(temporal_pin_3_h1)
    s_unhash_v["clauses"][0]["lit"]["var"] = ["a"]
    assert prefilter(s_unhash_v) is False

    # extra key on clause and literal
    s_extra_c = copy.deepcopy(temporal_pin_3_h1)
    s_extra_c["clauses"][0]["extra"] = 1
    assert prefilter(s_extra_c) is False

    s_extra_l = copy.deepcopy(temporal_pin_3_h1)
    s_extra_l["clauses"][0]["lit"]["extra"] = 1
    assert prefilter(s_extra_l) is False


def test_prefilter_semantics_accepts_canonical_and_rejects_invalid(
    temporal_pin_3_h1: dict,
) -> None:
    canonical = copy.deepcopy(temporal_pin_3_h1)
    canonical["semantics"] = {
        "horizon_steps_inclusive": True,
        "stepless_quantification": "forall_steps_0_to_horizon",
        "implication_direction": "ante_implies_cons",
    }
    assert prefilter(canonical) is True

    for bad_sem in (
        "canonical",
        {"unknown_rule": True},
        {"horizon_steps_inclusive": False},
        {"horizon_steps_inclusive": 1},
        {"stepless_quantification": "exists_step"},
        {"implication_direction": "cons_implies_ante"},
    ):
        bad = copy.deepcopy(temporal_pin_3_h1)
        bad["semantics"] = bad_sem
        assert prefilter(bad) is False


def test_prefilter_large_horizon_o_clauses_complexity() -> None:
    from theories.temporal_clause_logic.valid_state import MAX_HORIZON

    base_spec = {
        "propositions": ["a", "b"],
        "clauses": [
            {"type": "assertion", "lit": {"var": "a", "negated": False}},
            {
                "type": "implication",
                "ante": {"var": "a", "negated": False},
                "cons": {"var": "b", "negated": False},
            },
        ],
    }
    t0 = time.perf_counter()
    assert prefilter({**base_spec, "horizon": MAX_HORIZON}) is True
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.2

    for bad_horizon in (MAX_HORIZON + 1, 10**6, 10**9):
        t1 = time.perf_counter()
        assert prefilter({**base_spec, "horizon": bad_horizon}) is False
        assert time.perf_counter() - t1 < 0.2

