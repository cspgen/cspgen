"""Simple counts in a training prompt must not reveal the verdict (issue #77).

The rules, limits, sample sizes and scoring live in ``verdict_leakage.py``. To print
the observed accuracies as a table, run ``python -m tests.training.verdict_leakage``.
"""

from __future__ import annotations

import os
import random
import statistics
from math import inf
from typing import Any

import pytest

import scripts.training.build_curriculum_dataset as bcd
from generators.pair_exclusion.backward_synthesizer import synthesize_pair
from tests.training.verdict_leakage import (
    BOUND_WITH_COUNTS,
    BOUND_WITH_LIMITS,
    COUNTS,
    LIMITS,
    OWN_LIMITS,
    SIZE_PROFILES,
    Rule,
    RuleScore,
    _chains_of_length,
    _cover_estimates,
    _diamonds,
    _implication_triangles,
    _implications,
    _loops_of_length,
    _neighbours,
    _shortest_start_to_end,
    _slots_beside_a_chain_end,
    fit_rules,
    fixed_hash_pool,
    limit_for,
    pair_exclusion_without_search,
    pairs_for,
    rule_accuracy,
    rule_per_bound_accuracy,
    score_case_group,
)

# Theories whose eval_matched and default profiles share cached synthesizers in verdict_leakage.
_SHARED_SMALL_PROFILE_THEORIES = frozenset(
    {"pair_exclusion", "step_precedence", "binary_clause_logic", "temporal_clause_logic"}
)
# Longest-processing-time scheduling weights so slow cases start first on the worker pool.
_THEORY_PRIORITY = {
    "parallel_workflow_cover": 0,
    "step_precedence": 1,
    "pair_exclusion": 2,
}


def _schedule_case_groups(
    selected: list[tuple[str, str]],
) -> list[list[tuple[str, str, int]]]:
    """Group selected (theory, profile) pairs to keep shared caches together and run heaviest first."""
    selected_set = set(selected)
    groups: list[list[tuple[str, str, int]]] = []
    grouped_keys: set[tuple[str, str]] = set()
    for theory, profile in selected:
        if (theory, profile) in grouped_keys:
            continue
        if (
            theory in _SHARED_SMALL_PROFILE_THEORIES
            and profile in ("default", "eval_matched")
            and (theory, "default") in selected_set
            and (theory, "eval_matched") in selected_set
        ):
            group = [
                (theory, "default", pairs_for(theory, "default")),
                (theory, "eval_matched", pairs_for(theory, "eval_matched")),
            ]
            grouped_keys.update({(theory, "default"), (theory, "eval_matched")})
        else:
            group = [(theory, profile, pairs_for(theory, profile))]
            grouped_keys.add((theory, profile))
        groups.append(group)
    groups.sort(
        key=lambda grp: (
            _THEORY_PRIORITY.get(grp[0][0], 3),
            -max(n_pairs for _, _, n_pairs in grp),
            grp[0][0],
            grp[0][1],
        )
    )
    return groups


@pytest.fixture(scope="module")
def scored_cases(request: pytest.FixtureRequest) -> dict[tuple[str, str], list[RuleScore]]:
    selected: list[tuple[str, str]] = []
    for item in request.session.items:
        if (
            isinstance(item, pytest.Function)
            and item.originalname == "test_no_simple_count_reveals_the_verdict"
            and hasattr(item, "callspec")
        ):
            theory = item.callspec.params.get("theory")
            profile = item.callspec.params.get("profile")
            if isinstance(theory, str) and isinstance(profile, str):
                selected.append((theory, profile))
    if not selected:
        return {}
    groups = _schedule_case_groups(selected)
    jobs = min(len(groups), os.cpu_count() or 1, 4)
    results: dict[tuple[str, str], list[RuleScore]] = {}
    with fixed_hash_pool(jobs=jobs) as executor:
        futures = [executor.submit(score_case_group, group) for group in groups]
        for future in futures:
            results.update(future.result())
    return results


@pytest.mark.parametrize("profile", SIZE_PROFILES)
@pytest.mark.parametrize("theory", bcd.ALL_SINGLE_THEORIES)
def test_no_simple_count_reveals_the_verdict(
    scored_cases: dict[tuple[str, str], list[RuleScore]], theory: str, profile: str
) -> None:
    n_pairs = pairs_for(theory, profile)
    scores = scored_cases[(theory, profile)]
    leaks = [
        score for score in scores if score.accuracy > limit_for(theory, profile, score.rule)
    ]
    if leaks:
        lines = [
            f"  {score.accuracy:.3f} +/- {score.standard_error:.3f}  "
            f"(limit {limit_for(theory, profile, score.rule):.2f})  {score.rule} [{score.kind}]"
            for score in leaks
        ]
        pytest.fail(
            f"{theory} ({profile}): {len(leaks)} count rule(s) guess the verdict too "
            f"well on {n_pairs} pairs:\n" + "\n".join(lines),
            pytrace=False,
        )


@pytest.mark.parametrize(
    ("profile", "limit"), [("eval_matched", 0.70), ("default", 0.68), ("frontier", 0.64)]
)
def test_worker_budget_alone_says_little(profile: str, limit: float) -> None:
    # Exact accuracy of the best cut-off on the budget, over every width that can be drawn.
    # It has no sampling noise, so it notices a narrower range of widths that lifts the
    # sampled scores by only 0.02-0.04. Budgets that stop at 5 give 0.74.
    slacks, deficits = (
        range(low, high + 1)
        for low, high in (bcd.DEFAULT_SLACK_RANGE, bcd.DEFAULT_DEFICIT_RANGE)
    )

    def accuracy(cut_off: int) -> float:
        return statistics.fmean(
            statistics.fmean(
                ((width + slack >= cut_off) + (width - deficit < cut_off)) / 2
                for width in bcd._parallel_workflow_cover_widths(slack, deficit, profile)
            )
            for slack in slacks
            for deficit in deficits
        )

    assert max(map(accuracy, range(2, 20))) <= limit


def test_every_theory_has_rules_and_a_limit() -> None:
    assert set(COUNTS) == set(LIMITS) == set(bcd.ALL_SINGLE_THEORIES)
    assert set(BOUND_WITH_COUNTS) == set(BOUND_WITH_LIMITS)
    for limits in (*LIMITS.values(), *OWN_LIMITS.values(), *BOUND_WITH_LIMITS.values()):
        assert set(limits) == set(SIZE_PROFILES)


@pytest.mark.parametrize("tau", [2, 3])
@pytest.mark.parametrize("slack", [0, 1, 2])
def test_skipping_the_plan_search_keeps_the_pair_exclusion_puzzle(slack: int, tau: int) -> None:
    # The leak test skips the exponential plan search. On small puzzles, where the search
    # is cheap, it must accept the same graphs and confirm both verdicts. The options are
    # those that the builder passes.
    for seed in range(2 if tau + slack < 5 else 1):

        def synthesize(seed: int = seed) -> tuple[dict, dict]:
            return synthesize_pair(
                target_tau=tau,
                n_objects=2 * (tau + slack) + 2,
                target_N_paths=(1, bcd._PAIR_EXCLUSION_MAX_SHORTEST_PLANS),
                budget=50,
                seed=seed,
                slack=slack,
                check_nontriviality=True,
                varied_degrees=True,
            )

        solved_twins = synthesize()
        with pair_exclusion_without_search():
            stubbed_twins = synthesize()
        assert [spec["sat"] for spec in solved_twins] == [True, False]
        for stubbed, solved in zip(stubbed_twins, solved_twins, strict=True):
            for field in ("objects", "escort", "predation", "capacity", "sat"):
                assert stubbed[field] == solved[field]


@pytest.mark.parametrize("sign", [1, -1])
def test_a_perfect_rule_scores_one_in_either_direction(sign: int) -> None:
    pairs = [(sign * (10.0 + i % 7), sign * (i % 7 + 1.0)) for i in range(50)]
    assert rule_accuracy(pairs)[:2] == (1.0, 0.0)


def test_equal_twins_score_exactly_one_half() -> None:
    assert rule_accuracy([(float(i % 9),) * 2 for i in range(50)])[:2] == (0.5, 0.0)


@pytest.mark.parametrize("sat_in_the_middle", [True, False])
def test_a_count_with_one_verdict_in_the_middle_is_found(sat_in_the_middle: bool) -> None:
    # One twin always takes 5 and the other 1 or 9, so the count decides every puzzle, yet
    # any single cut-off gets only half of the pairs fully right.
    twins = [(5.0, 9.0 if i // 2 % 2 else 1.0) for i in range(40)]
    pairs = twins if sat_in_the_middle else [(other, middle) for middle, other in twins]
    assert rule_accuracy(pairs) == (1.0, 0.0, "range")
    cut_off, middle_range = fit_rules(pairs)
    assert middle_range == Rule(3.0, 7.0, sat_in_the_middle)
    assert statistics.fmean(cut_off.score(*pair) for pair in pairs) == 0.75


def test_fitted_rules_are_the_most_accurate_ones() -> None:
    # Compare with trying every cut-off and every range.
    rng = random.Random(3)
    for _ in range(200):
        pairs = [(float(rng.randint(0, 6)), float(rng.randint(0, 6))) for _ in range(9)]
        edges = [-inf, *(i + 0.5 for i in range(6)), inf]
        rules = [
            Rule(low, high, inside_is_sat)
            for low in edges for high in edges if low < high for inside_is_sat in (True, False)
        ]

        def accuracy(rule: Rule, pairs: list[tuple[float, float]] = pairs) -> float:
            return sum(rule.score(*pair) for pair in pairs)

        cut_off, value_range = map(accuracy, fit_rules(pairs))
        assert cut_off == max(accuracy(rule) for rule in rules if rule.high == inf)
        assert value_range == max(map(accuracy, rules))


def test_a_partly_informative_rule_scores_its_expected_accuracy() -> None:
    # A quarter of the pairs differ, so a cut-off gets 1/4 * 1 + 3/4 * 1/2 = 0.625.
    pairs = [(1.0, 1.0) if i % 8 > 1 else (1.0, 0.0) for i in range(80)]
    assert rule_accuracy(pairs)[0] == 0.625


def test_noise_scores_about_one_half() -> None:
    rng = random.Random(0)
    accuracies = [
        rule_accuracy([(rng.random(), rng.random()) for _ in range(200)])[0]
        for _ in range(50)
    ]
    assert abs(sum(accuracies) / len(accuracies) - 0.5) < 0.02
    assert max(accuracies) < 0.6


def test_cut_off_is_not_scored_on_the_pairs_it_was_fitted_on() -> None:
    # Each half separates perfectly, but in opposite directions.
    pairs = [(1.0, 0.0) if i % 2 else (0.0, 1.0) for i in range(20)]
    assert rule_accuracy(pairs)[0] == 0.0


def test_a_count_with_another_cut_off_at_every_bound_is_found() -> None:
    # Bound 4 needs a count of 1 or less for SAT, bound 5 a count of 3 or more, and bound 6
    # is always SAT.
    pairs = [
        [((4.0, 1.0), (4.0, 2.0)), ((5.0, 3.0), (5.0, 2.0)), ((6.0, 2.0), (4.0, 2.0))][i // 2 % 3]
        for i in range(60)
    ]
    assert rule_per_bound_accuracy(pairs) == (1.0, 0.0, "cut-offs")
    for position in (0, 1):
        assert rule_accuracy([(sat[position], unsat[position]) for sat, unsat in pairs])[0] < 0.9


def test_cut_offs_per_bound_are_not_scored_on_the_pairs_they_were_fitted_on() -> None:
    # Each half separates perfectly, but in opposite directions.
    pairs = [((4.0, i % 2 + 0.0), (4.0, 1.0 - i % 2)) for i in range(20)]
    assert rule_per_bound_accuracy(pairs)[0] == 0.0


def test_a_bound_that_was_not_fitted_is_called_sat() -> None:
    # The halves share no bound, so every puzzle is called SAT and half the answers are right.
    pairs = [((i % 2 + 4.0, 1.0), (i % 2 + 4.0, 0.0)) for i in range(20)]
    assert rule_per_bound_accuracy(pairs)[0] == 0.5


def test_loops_diamonds_and_triangles_are_counted_once() -> None:
    square = [("a", "b"), ("b", "d"), ("a", "c"), ("c", "d")]
    linked = _neighbours(square)
    assert [_loops_of_length(linked, length) for length in (3, 4, 5)] == [0, 1, 0]
    assert _diamonds(square) == 1

    def implies(ante: str, cons: str) -> dict[str, Any]:
        literals = [{"var": name, "negated": False} for name in (ante, cons)]
        return {"type": "implication", "ante": literals[0], "cons": literals[1]}

    # "not b or c" states b -> c, which closes the triangle a -> b -> c with a -> c.
    b_implies_c = {
        "type": "disjunction",
        "literals": [{"var": "b", "negated": True}, {"var": "c", "negated": False}],
    }
    path = [implies("a", "b"), b_implies_c]
    assert _implication_triangles(_implications(path)) == 0
    assert _implication_triangles(_implications([*path, implies("a", "c")])) == 1


def test_cover_estimates_count_busy_objects_and_missed_conflicts() -> None:
    # Hub a has three conflicts. The path c - d - e - f touches it only at c.
    pairs = [("d", "c"), ("d", "e"), ("a", "p"), ("a", "q"), ("a", "c"), ("e", "f")]
    assert _cover_estimates(pairs) == {
        "conflicts without an object that has 2+": 0,
        "objects with 2+ conflicts and conflicts without them": 4,
        "objects with 2+ conflicts and half the conflicts without them": 4,
        "conflicts without an object that has 3+": 3,
        "objects with 3+ conflicts and conflicts without them": 4,
        "objects with 3+ conflicts and half the conflicts without them": 2.5,
        "conflicts without an object that has 4+": 6,
        "objects with 4+ conflicts and conflicts without them": 6,
        "objects with 4+ conflicts and half the conflicts without them": 3,
        "conflicts picked down the list without reusing an object": 3,
    }


def test_chains_and_start_to_end_distances() -> None:
    # Two starts, a and x, and two ends, e and z; the nearest ones are two edges apart.
    edges = [("a", "b"), ("b", "c"), ("c", "d"), ("d", "e"), ("x", "c"), ("c", "z")]
    assert [_chains_of_length(edges, length) for length in (1, 3, 4, 5)] == [6, 4, 1, 0]
    assert _shortest_start_to_end(edges) == 2
    cycle = [("a", "b"), ("b", "a")]
    assert _chains_of_length(cycle, 5) == 2
    assert _shortest_start_to_end(cycle) == -1
    assert _shortest_start_to_end([*cycle, ("s", "a"), ("p", "q")]) == 1


def test_slots_beside_a_chain_end_read_implications_as_clauses() -> None:
    def lit(name: str) -> dict[str, Any]:
        return {"var": name.lstrip("-"), "negated": name.startswith("-")}

    def clause(a: str, b: str) -> dict[str, Any]:
        return {"type": "disjunction", "literals": [lit(a), lit(b)]}

    # p and q each appear with both signs, r and s with one, around the slot u.
    clauses = [
        clause("u", "p"), clause("u", "q"), clause("-u", "r"), clause("-u", "s"),
        clause("-p", "t"), clause("-q", "t"),
    ]
    assert _slots_beside_a_chain_end(_implications(clauses)) == 1
    clauses[0] = {"type": "implication", "ante": lit("-u"), "cons": lit("p")}
    assert _slots_beside_a_chain_end(_implications(clauses)) == 1
    assert _slots_beside_a_chain_end(_implications([*clauses, clause("-r", "t")])) == 0
