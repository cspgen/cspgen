"""Unit tests for TemporalClauseLogicTheory.equivalence_check."""

from __future__ import annotations

import copy

from theories.temporal_clause_logic.solver import TemporalClauseLogicTheory

_THEORY = TemporalClauseLogicTheory()


def test_small_horizon_truth_table_parity_and_prop_order(
    temporal_pin_3_h1: dict,
) -> None:
    # Reorder propositions and convert an implication to equivalent disjunction
    alt = copy.deepcopy(temporal_pin_3_h1)
    alt["propositions"] = ["c", "a", "b"]
    # clause[2]: b(0) -> ~c(0)  ===  ~b(0) v ~c(0)
    alt["clauses"][2] = {
        "type": "disjunction",
        "literals": [
            {"var": "b", "negated": True, "step": 0},
            {"var": "c", "negated": True, "step": 0},
        ],
    }
    assert _THEORY.equivalence_check(temporal_pin_3_h1, alt) is True


def test_small_horizon_stepless_vs_explicit_expansion(stepless_spec: dict) -> None:
    explicit = {
        "propositions": ["a", "b"],
        "horizon": 2,
        "clauses": [
            {"type": "assertion", "lit": {"var": "a", "negated": False, "step": t}}
            for t in range(3)
        ]
        + [
            {
                "type": "implication",
                "ante": {"var": "a", "negated": False, "step": t},
                "cons": {"var": "b", "negated": False, "step": t},
            }
            for t in range(3)
        ],
    }
    assert _THEORY.equivalence_check(stepless_spec, explicit) is True


def test_small_horizon_mismatch_cases(temporal_pin_3_h1: dict) -> None:
    diff_horizon = copy.deepcopy(temporal_pin_3_h1)
    diff_horizon["horizon"] = 2
    assert _THEORY.equivalence_check(temporal_pin_3_h1, diff_horizon) is False

    diff_props = copy.deepcopy(temporal_pin_3_h1)
    diff_props["propositions"] = ["a", "b", "d"]
    assert _THEORY.equivalence_check(temporal_pin_3_h1, diff_props) is False

    extra_constraint = copy.deepcopy(temporal_pin_3_h1)
    extra_constraint["clauses"].append(
        {"type": "assertion", "lit": {"var": "a", "negated": False, "step": 1}}
    )
    assert _THEORY.equivalence_check(temporal_pin_3_h1, extra_constraint) is False


def test_large_horizon_forced_literal_subsumption_and_tautology() -> None:
    # n=4, horizon=4 => 4 * 5 = 20 > 16
    base = {
        "propositions": ["a", "b", "c", "d"],
        "horizon": 4,
        "clauses": [
            {"type": "assertion", "lit": {"var": "a", "negated": False, "step": 0}},
        ],
    }
    with_subsumed = {
        "propositions": ["d", "c", "b", "a"],
        "horizon": 4,
        "clauses": [
            {"type": "assertion", "lit": {"var": "a", "negated": False, "step": 0}},
            {
                "type": "disjunction",
                "literals": [
                    {"var": "a", "negated": False, "step": 0},
                    {"var": "b", "negated": False, "step": 0},
                ],
            },
            {
                "type": "disjunction",
                "literals": [
                    {"var": "b", "negated": False, "step": 0},
                    {"var": "b", "negated": True, "step": 0},
                ],
            },
        ],
    }
    assert _THEORY.equivalence_check(base, with_subsumed) is True


def test_large_horizon_transitive_shortcut_and_stepless(large_horizon_spec: dict) -> None:
    # Add transitive shortcut a(0) -> d(0) implied by a -> b -> ~c -> d
    shortcut = copy.deepcopy(large_horizon_spec)
    shortcut["clauses"].append(
        {
            "type": "implication",
            "ante": {"var": "a", "negated": False, "step": 0},
            "cons": {"var": "d", "negated": False, "step": 0},
        }
    )
    assert _THEORY.equivalence_check(large_horizon_spec, shortcut) is True

    # Adding an unforced assertion breaks equivalence
    stronger = copy.deepcopy(large_horizon_spec)
    stronger["clauses"].append(
        {"type": "assertion", "lit": {"var": "b", "negated": True, "step": 3}}
    )
    assert _THEORY.equivalence_check(large_horizon_spec, stronger) is False


def test_large_horizon_unsat_equivalence(large_horizon_spec: dict) -> None:
    unsat1 = copy.deepcopy(large_horizon_spec)
    unsat1["clauses"].append(
        {"type": "assertion", "lit": {"var": "a", "negated": True, "step": 2}}
    )
    unsat2 = copy.deepcopy(large_horizon_spec)
    unsat2["clauses"].append(
        {"type": "assertion", "lit": {"var": "d", "negated": True, "step": 4}}
    )
    assert _THEORY.equivalence_check(unsat1, unsat2) is True
    assert _THEORY.equivalence_check(large_horizon_spec, unsat1) is False


def test_equivalence_check_malformed_returns_false(temporal_pin_3_h1: dict) -> None:
    bad_none = copy.deepcopy(temporal_pin_3_h1)
    bad_none["clauses"][0]["lit"]["step"] = None
    assert _THEORY.equivalence_check(temporal_pin_3_h1, bad_none) is False
    assert _THEORY.equivalence_check(bad_none, temporal_pin_3_h1) is False

    bad_missing = copy.deepcopy(temporal_pin_3_h1)
    del bad_missing["horizon"]
    assert _THEORY.equivalence_check(temporal_pin_3_h1, bad_missing) is False


def test_equivalence_check_semantics_canonical_and_invalid(
    temporal_pin_3_h1: dict,
) -> None:
    canonical = {
        **copy.deepcopy(temporal_pin_3_h1),
        "semantics": {
            "horizon_steps_inclusive": True,
            "stepless_quantification": "forall_steps_0_to_horizon",
            "implication_direction": "ante_implies_cons",
        },
    }
    assert _THEORY.equivalence_check(temporal_pin_3_h1, canonical) is True

    bad_sem = {
        **copy.deepcopy(temporal_pin_3_h1),
        "semantics": {"implication_direction": "cons_implies_ante"},
    }
    assert _THEORY.equivalence_check(temporal_pin_3_h1, bad_sem) is False
    assert _THEORY.equivalence_check(bad_sem, temporal_pin_3_h1) is False


def test_equivalence_check_rejects_horizon_exceeding_max() -> None:
    import time

    from theories.temporal_clause_logic.valid_state import MAX_HORIZON

    repro_base = {
        "theory": "temporal_clause_logic",
        "propositions": ["p"],
        "clauses": [{"type": "assertion", "lit": {"var": "p", "negated": False}}],
    }
    for bad_horizon in (MAX_HORIZON + 1, 10**6, 10**12):
        bad_spec = {**repro_base, "horizon": bad_horizon}
        t0 = time.perf_counter()
        assert _THEORY.equivalence_check(bad_spec, bad_spec) is False
        assert time.perf_counter() - t0 < 0.5

