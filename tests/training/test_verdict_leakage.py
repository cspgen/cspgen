"""Simple counts in a training prompt must not reveal the verdict (issue #77).

The rules, limits, sample sizes and scoring live in ``verdict_leakage.py``. To print
the observed accuracies as a table, run ``python -m tests.training.verdict_leakage``.
"""

from __future__ import annotations

import random
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import pytest

import scripts.training.build_curriculum_dataset as bcd
from generators.pair_exclusion.backward_synthesizer import synthesize_pair
from tests.training.verdict_leakage import (
    COUNTS,
    LIMITS,
    SIZE_PROFILES,
    _chains_of_length,
    _diamonds,
    _implication_triangles,
    _implications,
    _loops_of_length,
    _neighbours,
    _shortest_start_to_end,
    _slots_beside_a_chain_end,
    fixed_hash_pool,
    limit_for,
    pair_exclusion_without_search,
    pairs_for,
    rule_accuracy,
    score_case,
)


@pytest.fixture(scope="module")
def pool() -> Iterator[ProcessPoolExecutor]:
    with fixed_hash_pool() as executor:
        yield executor


@pytest.mark.parametrize("profile", SIZE_PROFILES)
@pytest.mark.parametrize("theory", bcd.ALL_SINGLE_THEORIES)
def test_no_simple_count_reveals_the_verdict(
    pool: ProcessPoolExecutor, theory: str, profile: str
) -> None:
    n_pairs = pairs_for(theory, profile)
    scores = pool.submit(score_case, theory, profile, n_pairs).result()
    leaks = [score for score in scores if score.accuracy > limit_for(theory, score.rule)]
    if leaks:
        lines = [
            f"  {score.accuracy:.3f} +/- {score.standard_error:.3f}  "
            f"(limit {limit_for(theory, score.rule):.2f})  {score.rule}"
            for score in leaks
        ]
        pytest.fail(
            f"{theory} ({profile}): {len(leaks)} count rule(s) guess the verdict too "
            f"well on {n_pairs} pairs:\n" + "\n".join(lines),
            pytrace=False,
        )


def test_every_theory_has_rules_and_a_limit() -> None:
    assert set(COUNTS) == set(LIMITS) == set(bcd.ALL_SINGLE_THEORIES)


@pytest.mark.parametrize("slack", [0, 1, 2])
def test_skipping_the_plan_search_keeps_the_pair_exclusion_puzzle(slack: int) -> None:
    # The leak test skips the exponential plan search. On small puzzles, where the search
    # is cheap, it must accept the same graphs and confirm both verdicts.
    for seed in range(2):

        def synthesize(seed: int = seed) -> tuple[dict, dict]:
            return synthesize_pair(
                target_tau=2,
                n_objects=2 * (2 + slack) + 2,
                budget=50,
                seed=seed,
                slack=slack,
                check_nontriviality=True,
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
    assert rule_accuracy(pairs) == (1.0, 0.0)


def test_equal_twins_score_exactly_one_half() -> None:
    assert rule_accuracy([(float(i % 9),) * 2 for i in range(50)]) == (0.5, 0.0)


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
