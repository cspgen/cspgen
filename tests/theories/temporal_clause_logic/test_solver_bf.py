"""Unit tests for theories/temporal_clause_logic/solver_bf.py."""

from __future__ import annotations

import copy

import pytest

from theories.base import TheoryBase
from theories.temporal_clause_logic import solver_bf
from theories.temporal_clause_logic.solver import TemporalClauseLogicTheory
from theories.temporal_clause_logic.solver_bf import BF_CAP, solve_bf


def test_no_theory_base_subclass_in_solver_bf() -> None:
    for obj in vars(solver_bf).values():
        if isinstance(obj, type):
            assert not issubclass(obj, TheoryBase)


def test_bf_regression_pins(
    temporal_pin_3_h1: dict,
    temporal_pin_3_h1_unsat_twin: dict,
    stepless_spec: dict,
) -> None:
    assert BF_CAP == 16
    res_sat = solve_bf(temporal_pin_3_h1)
    assert res_sat == (True, {"a": [True, False], "b": [True, True], "c": [False, True]})

    res_unsat = solve_bf(temporal_pin_3_h1_unsat_twin)
    assert res_unsat == (False, None)

    theory = TemporalClauseLogicTheory()
    bf_stepless = solve_bf(stepless_spec)
    assert bf_stepless is not None
    assert bf_stepless[0] is True
    assert theory.validate_witness(stepless_spec, {"Model": bf_stepless[1]}) is True


def test_bf_boundary_cap_16_conclusive_and_17_none() -> None:
    # n=4, horizon=3 => 4 * 4 = 16 == BF_CAP (conclusive)
    spec_16_sat = {
        "propositions": ["a", "b", "c", "d"],
        "horizon": 3,
        "clauses": [
            {"type": "assertion", "lit": {"var": "a", "negated": False}},
            {
                "type": "implication",
                "ante": {"var": "a", "negated": False},
                "cons": {"var": "b", "negated": False},
            },
        ],
    }
    res_16 = solve_bf(spec_16_sat)
    assert res_16 is not None and res_16[0] is True

    # n=1, horizon=16 => 1 * 17 = 17 > BF_CAP (inconclusive -> None)
    spec_17 = {
        "propositions": ["a"],
        "horizon": 16,
        "clauses": [{"type": "assertion", "lit": {"var": "a", "negated": False, "step": 0}}],
    }
    assert solve_bf(spec_17) is None


def test_bf_validates_schema_before_cap(large_horizon_spec: dict) -> None:
    # n*(T+1) = 20 > BF_CAP: malformed spec MUST raise, never return None
    bad_none = copy.deepcopy(large_horizon_spec)
    bad_none["clauses"][0]["lit"]["step"] = None
    with pytest.raises(ValueError):
        solve_bf(bad_none)

    bad_asym = copy.deepcopy(large_horizon_spec)
    bad_asym["clauses"][1]["ante"]["step"] = 0
    with pytest.raises(ValueError):
        solve_bf(bad_asym)

    missing = copy.deepcopy(large_horizon_spec)
    del missing["horizon"]
    with pytest.raises(KeyError):
        solve_bf(missing)


def test_bf_schema_rejections(temporal_pin_3_h1: dict) -> None:
    for missing_key in ("propositions", "clauses", "horizon"):
        bad_missing = copy.deepcopy(temporal_pin_3_h1)
        del bad_missing[missing_key]
        with pytest.raises(KeyError):
            solve_bf(bad_missing)

    bad_h = copy.deepcopy(temporal_pin_3_h1)
    bad_h["horizon"] = 0
    with pytest.raises(ValueError):
        solve_bf(bad_h)

    bad_bool = copy.deepcopy(temporal_pin_3_h1)
    bad_bool["horizon"] = True
    with pytest.raises(ValueError):
        solve_bf(bad_bool)

    for bad_props in ([], ["a", "a"], [""], [["a"]]):
        bad_p = copy.deepcopy(temporal_pin_3_h1)
        bad_p["propositions"] = bad_props
        with pytest.raises(ValueError):
            solve_bf(bad_p)

    bad_empty_clauses = copy.deepcopy(temporal_pin_3_h1)
    bad_empty_clauses["clauses"] = []
    with pytest.raises(ValueError):
        solve_bf(bad_empty_clauses)

    bad_unknown_var = copy.deepcopy(temporal_pin_3_h1)
    bad_unknown_var["clauses"][0]["lit"]["var"] = "unknown_prop"
    with pytest.raises(ValueError):
        solve_bf(bad_unknown_var)

    bad_unhash_var = copy.deepcopy(temporal_pin_3_h1)
    bad_unhash_var["clauses"][0]["lit"]["var"] = ["a"]
    with pytest.raises(ValueError):
        solve_bf(bad_unhash_var)

    for bad_step in (True, False, -1, 2, None):
        s_step = copy.deepcopy(temporal_pin_3_h1)
        s_step["clauses"][0]["lit"]["step"] = bad_step
        with pytest.raises(ValueError):
            solve_bf(s_step)

    bad_neg = copy.deepcopy(temporal_pin_3_h1)
    bad_neg["clauses"][0]["lit"]["negated"] = 1
    with pytest.raises(ValueError):
        solve_bf(bad_neg)

    bad_extra_clause = copy.deepcopy(temporal_pin_3_h1)
    bad_extra_clause["clauses"][0]["extra"] = 1
    with pytest.raises(ValueError):
        solve_bf(bad_extra_clause)

    bad_extra_lit = copy.deepcopy(temporal_pin_3_h1)
    bad_extra_lit["clauses"][0]["lit"]["extra"] = 1
    with pytest.raises(ValueError):
        solve_bf(bad_extra_lit)


def test_bf_semantics_accepts_canonical_and_rejects_invalid(
    temporal_pin_3_h1: dict, large_horizon_spec: dict
) -> None:
    canonical = {
        **temporal_pin_3_h1,
        "semantics": {
            "horizon_steps_inclusive": True,
            "stepless_quantification": "forall_steps_0_to_horizon",
            "implication_direction": "ante_implies_cons",
        },
    }
    res = solve_bf(canonical)
    assert res is not None and res[0] is True

    for bad_sem in (
        "canonical",
        {"unknown_rule": True},
        {"horizon_steps_inclusive": False},
        {"horizon_steps_inclusive": 1},
        {"stepless_quantification": "exists_step"},
        {"implication_direction": "cons_implies_ante"},
    ):
        with pytest.raises(ValueError, match="semantics"):
            solve_bf({**temporal_pin_3_h1, "semantics": bad_sem})
        # Also fail-fast above BF_CAP
        with pytest.raises(ValueError, match="semantics"):
            solve_bf({**large_horizon_spec, "semantics": bad_sem})


def test_bf_rejects_horizon_exceeding_max_before_cap() -> None:
    import time

    from theories.temporal_clause_logic.valid_state import MAX_HORIZON

    repro_base = {
        "theory": "temporal_clause_logic",
        "propositions": ["p"],
        "clauses": [{"type": "assertion", "lit": {"var": "p", "negated": False}}],
    }
    for bad_horizon in (MAX_HORIZON + 1, 10**6, 10**12):
        t0 = time.perf_counter()
        with pytest.raises(ValueError, match="horizon"):
            solve_bf({**repro_base, "horizon": bad_horizon})
        assert time.perf_counter() - t0 < 0.5

