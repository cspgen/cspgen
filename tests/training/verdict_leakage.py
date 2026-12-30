"""Surface-count rules that must not reveal the SAT/UNSAT verdict (issue #77).

A model trained on ``build-training-batch`` output should not be able to guess the
verdict from numbers it can count in the prompt. This module draws twin pairs the way
the builder draws them, reads simple counts and ratios from each puzzle, and scores
every count as a one-threshold classifier. ``test_verdict_leakage.py`` asserts on the
result; run this module directly to print the observed accuracies:

    python -m tests.training.verdict_leakage [--theory T] [--profile P] [--pairs N]

How one rule is scored
    A rule is one number per puzzle plus a cut-off: "UNSAT below the cut-off, SAT from
    it up", or the reverse. Fitting the cut-off and measuring it on the same sample is
    too optimistic, so the cut-off and the direction are fitted on one half of the
    pairs and scored on the other half, then the halves swap roles (`rule_accuracy`).
    Twins always stay in the same half. Accuracy is per puzzle; guessing scores 0.5,
    and so does a count that is equal in both twins.

What counts as a rule
    Only counts that need no reasoning about the puzzle. Finding the contradiction
    itself (for example a directed cycle in step_precedence) is what the model is
    supposed to learn, so it is not listed.
"""

from __future__ import annotations

import argparse
import multiprocessing
import os
import random
import statistics
import time
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import combinations
from typing import Any
from unittest import mock

import scripts.training.build_curriculum_dataset as bcd
from generators.pair_exclusion import backward_synthesizer as pair_exclusion_synthesizer
from theories.base import SolveResult
from theories.pair_exclusion.prefilter import is_alcuin_deadlocked
from theories.pair_exclusion.solver import (
    PairExclusionTheory,
    build_predation_graph,
    compute_tau,
)

Spec = dict[str, Any]
Counts = dict[str, float]
SIZE_PROFILES: tuple[str, ...] = tuple(sorted(bcd._VALID_SIZE_PROFILES))
_SEED = 77

# Highest held-out accuracy allowed for any single rule, per theory, in every profile.
#
# Structural theories: both twins can share every count, so the target is 0.50. Taking
# the best of 13 to 20 rules adds sampling noise: with the verdicts shuffled inside each
# pair, the best rule reached 0.53 on average and 0.58 at most on 200 pairs (0.55 and
# 0.63 on 80), so 0.60 leaves room for noise only.
#
# Scalar theories: the twins differ only in the bound (SAT = optimum + slack, UNSAT =
# optimum - deficit), so 0.50 is impossible. If the bound is spread evenly over R
# values, a cut-off on it scores about 0.5 + mean(slack + deficit) / (2 * R): with the
# default mean of 2.5, 0.75 for R = 5 and 0.63 for R = 10. The design target is 0.75;
# 0.80 adds about two standard errors at 80 pairs.
#
# pair_exclusion search cost is exponential in the object count, which keeps the
# capacity range narrow: the target there is 0.85, plus two standard errors.
LIMITS: dict[str, float] = {
    "pair_exclusion": 0.88,
    "bipartite_vertex_cover": 0.80,
    "weighted_exclusion": 0.80,
    "critical_path_scheduling": 0.80,
    "parallel_workflow_cover": 0.80,
    "step_precedence": 0.60,
    "binary_clause_logic": 0.60,
    "temporal_clause_logic": 0.60,
}

# Pairs per case. The unit is the pair, not the puzzle, because twins are not
# independent: a pair scores 0, 0.5 or 1, so the standard error is at most
# 0.5 / sqrt(pairs). For "high bound means SAT" a pair scores 0.5 or 1, so it is at most
# 0.25 / sqrt(pairs): 0.018 at 200 pairs, 0.05 at 24. Slow generators get smaller
# samples to keep the test fast; use --pairs for a precise figure.
_DEFAULT_PAIRS = 200
_PAIRS: dict[tuple[str, str], int] = {
    ("weighted_exclusion", "default"): 60,
    ("weighted_exclusion", "eval_matched"): 60,
    ("weighted_exclusion", "frontier"): 120,
    ("parallel_workflow_cover", "eval_matched"): 60,
    ("parallel_workflow_cover", "frontier"): 24,
    ("step_precedence", "frontier"): 120,
}


def pairs_for(theory: str, profile: str) -> int:
    """Return the sample size the regression test uses for one case."""
    return _PAIRS.get((theory, profile), _DEFAULT_PAIRS)


# --- Counts a reader can take from the prompt -------------------------------------


def _degrees(nodes: Sequence[str], edges: Sequence[Sequence[str]]) -> list[int]:
    degree = Counter(node for edge in edges for node in edge)
    return [degree[node] for node in nodes]


def _bound_counts(bound: float, n_nodes: int, n_edges: int) -> Counts:
    """Compare the stated bound with the two sizes that every prompt shows."""
    return {
        "bound": bound,
        "nodes": n_nodes,
        "edges": n_edges,
        "edges / nodes": n_edges / n_nodes,
        "bound / nodes": bound / n_nodes,
        "bound - nodes / 2": bound - n_nodes / 2,
        "bound - nodes / 3": bound - n_nodes / 3,
        "bound / edges": bound / n_edges,
    }


def _cover_counts(bound: float, degrees: Sequence[int], n_edges: int) -> Counts:
    """Compare a cover-style bound with degree counts."""
    max_degree = max(degrees)
    covered = hubs_needed = 0
    for degree in sorted(degrees, reverse=True):
        if covered >= n_edges:
            break
        covered += degree
        hubs_needed += 1
    return {
        "max degree": max_degree,
        "degree-1 nodes": degrees.count(1),
        "bound - degree-1 nodes": bound - degrees.count(1),
        "bound - nodes of degree 2+": bound - sum(degree >= 2 for degree in degrees),
        "bound - nodes of degree 3+": bound - sum(degree >= 3 for degree in degrees),
        "bound - fewest degrees summing to edges": bound - hubs_needed,
        "bound * max degree / edges": bound * max_degree / n_edges,
    }


def _naming_order_counts(bound: float, edges: Sequence[Sequence[str]]) -> Counts:
    """Compare the bound with how many items are named first, or second, in an edge.

    The prose keeps the order in which the spec lists each edge. If a generator always
    writes a planted cover node first, "distinct items named first" is the optimum.
    """
    first, second = (len({edge[side] for edge in edges}) for side in (0, 1))
    return {
        "bound - distinct items named first": bound - first,
        "bound - distinct items named second": bound - second,
        "bound - min(named first, named second)": bound - min(first, second),
    }


def _pair_exclusion_counts(spec: Spec) -> Counts:
    capacity, objects, pairs = spec["capacity"], spec["objects"], spec["predation"]
    cargo = [name for name in objects if name != spec["escort"]]
    return {
        **_bound_counts(capacity, len(objects), len(pairs)),
        **_cover_counts(capacity, _degrees(cargo, pairs), len(pairs)),
        **_naming_order_counts(capacity, pairs),
        "capacity - (objects - 2) // 2": capacity - (len(objects) - 2) // 2,
    }


def _bipartite_vertex_cover_counts(spec: Spec) -> Counts:
    # Known leak: "bound / nodes" is k / len(vertices).
    k, vertices, edges = spec["k"], spec["vertices"], spec["edges"]
    return {
        **_bound_counts(k, len(vertices), len(edges)),
        **_cover_counts(k, _degrees(vertices, edges), len(edges)),
        **_naming_order_counts(k, edges),
    }


def _weighted_exclusion_counts(spec: Spec) -> Counts:
    budget, entities, conflicts = spec["budget"], spec["entities"], spec["conflicts"]
    weights = spec["weights"]
    degrees = _degrees(entities, conflicts)
    total = sum(weights.values())
    in_conflict = sum(weights[name] for name, d in zip(entities, degrees, strict=True) if d)
    return {
        **_bound_counts(budget, len(entities), len(conflicts)),
        **_naming_order_counts(budget, conflicts),
        "total weight": total,
        "budget / total weight": budget / total,
        "budget - total weight / 2": budget - total / 2,
        "budget - total weight / 3": budget - total / 3,
        "budget / weight in conflicts": budget / in_conflict,
        "budget - max weight": budget - max(weights.values()),
        "max degree": max(degrees),
        "degree-1 nodes": degrees.count(1),
    }


def _critical_path_scheduling_counts(spec: Spec) -> Counts:
    deadline, entities = spec["deadline"], spec["entities"]
    dependencies, durations = spec["dependencies"], spec["durations"]
    total = sum(durations.values())
    n, m = len(entities), len(dependencies)
    has_input = {target for _, target in dependencies}
    has_output = {source for source, _ in dependencies}
    return {
        "bound": deadline,
        "nodes": n,
        "edges": m,
        "bound / nodes": deadline / n,
        "bound - nodes / 2": deadline - n / 2,
        "bound - nodes / 3": deadline - n / 3,
        "total duration": total,
        "deadline / total duration": deadline / total,
        "deadline - total duration / 2": deadline - total / 2,
        "deadline - max duration": deadline - max(durations.values()),
        "deadline - (edges + 1) * mean duration": deadline - (m + 1) * total / n,
        "sources": n - len(has_input),
        "sinks": n - len(has_output),
    }


def _parallel_workflow_cover_counts(spec: Spec) -> Counts:
    workers, entities = spec["workers"], spec["entities"]
    dependencies = spec["dependencies"]
    inputs = Counter(target for _, target in dependencies)
    outputs = Counter(source for source, _ in dependencies)
    sources = len(entities) - len(inputs)
    sinks = len(entities) - len(outputs)
    return {
        **_bound_counts(workers, len(entities), len(dependencies)),
        "sources": sources,
        "sinks": sinks,
        "workers - max(sources, sinks)": workers - max(sources, sinks),
        "workers - min(sources, sinks)": workers - min(sources, sinks),
        "workers - max degree": workers - max(*inputs.values(), *outputs.values()),
        "workers - (nodes - edges)": workers - (len(entities) - len(dependencies)),
    }


def _step_precedence_counts(spec: Spec) -> Counts:
    entities, dependencies = spec["entities"], spec["dependencies"]
    inputs = Counter(target for _, target in dependencies)
    outputs = Counter(source for source, _ in dependencies)
    linked = {frozenset(edge) for edge in dependencies}
    sources = len(entities) - len(inputs)
    sinks = len(entities) - len(outputs)
    return {
        "nodes": len(entities),
        "edges": len(dependencies),
        "edges / nodes": len(dependencies) / len(entities),
        "sources": sources,
        "sinks": sinks,
        "sources + sinks": sources + sinks,
        "min(sources, sinks)": min(sources, sinks),
        "isolated steps": len(entities) - len(set(inputs) | set(outputs)),
        "steps with both inputs and outputs": len(set(inputs) & set(outputs)),
        "max inputs": max(inputs.values()),
        "max outputs": max(outputs.values()),
        "max degree": max((inputs + outputs).values()),
        # Three steps that are all linked to one another, whatever the direction.
        "linked triples": sum(
            all(frozenset(pair) in linked for pair in combinations(triple, 2))
            for triple in combinations(entities, 3)
        ),
    }


def _literals(clause: Spec) -> list[Spec]:
    if clause["type"] == "assertion":
        return [clause["lit"]]
    if clause["type"] == "implication":
        return [clause["ante"], clause["cons"]]
    return list(clause["literals"])


def _clause_counts(spec: Spec) -> Counts:
    """Counts shared by the two clause theories.

    A slot is a variable, or a (variable, step) pair in temporal_clause_logic.
    """
    propositions, clauses = spec["propositions"], spec["clauses"]
    steps = range(spec["horizon"] + 1) if "horizon" in spec else (None,)
    slots = [(name, step) for name in propositions for step in steps]

    def slot(literal: Spec) -> tuple[str, int | None]:
        return literal["var"], literal.get("step")

    def signed(literals: Sequence[Spec]) -> set[tuple[tuple[str, int | None], bool]]:
        return {(slot(literal), literal["negated"]) for literal in literals}

    def both_signs(group: set[tuple[tuple[str, int | None], bool]]) -> int:
        return sum((where, not negated) in group for where, negated in group if negated)

    literals = [literal for clause in clauses for literal in _literals(clause)]
    implications = [clause for clause in clauses if clause["type"] == "implication"]
    disjunctions = [clause for clause in clauses if clause["type"] == "disjunction"]
    asserted = signed([c["lit"] for c in clauses if c["type"] == "assertion"])
    consequents = signed([c["cons"] for c in implications])
    antecedents = signed([c["ante"] for c in implications])
    disjuncts = signed([literal for c in disjunctions for literal in c["literals"]])
    forced = {where for where, _ in consequents | disjuncts | asserted}
    named = Counter(slot(literal) for literal in literals)
    mentions = Counter(literal["var"] for literal in literals)
    per_name = [mentions[name] for name in propositions]
    variable_pairs = Counter(
        frozenset(slot(literal) for literal in _literals(clause))
        for clause in clauses
        if clause["type"] != "assertion"
    )
    return {
        "clauses": len(clauses),
        "clauses / variables": len(clauses) / len(propositions),
        "implications": len(implications),
        "disjunctions": len(disjunctions),
        "negated literals / literals": sum(lit["negated"] for lit in literals) / len(literals),
        # X -> v together with Y -> not v.
        "opposite consequents": both_signs(consequents),
        "opposite antecedents": both_signs(antecedents),
        "opposite disjuncts": both_signs(disjuncts),
        "opposite signs in two-literal clauses": both_signs(
            consequents | antecedents | disjuncts
        ),
        "repeated variable pairs": sum(count - 1 for count in variable_pairs.values()),
        "fewest mentions of a variable": min(per_name),
        "most mentions of a variable": max(per_name),
        "variables mentioned once": per_name.count(1),
        "mentions of asserted slots": sum(named[where] for where, _ in asserted),
        "assertions opposed by a consequent": sum(
            (where, not negated) in consequents for where, negated in asserted
        ),
        "assertions opposed by a disjunct": sum(
            (where, not negated) in disjuncts for where, negated in asserted
        ),
        "slots that nothing concludes": sum(where not in forced for where in slots),
    }


def _temporal_clause_logic_counts(spec: Spec) -> Counts:
    named = Counter(
        (literal["var"], literal.get("step"))
        for clause in spec["clauses"]
        for literal in _literals(clause)
    )
    propositions, horizon = spec["propositions"], spec["horizon"]
    at_last_step = [named[name, horizon] for name in propositions]
    return {
        **_clause_counts(spec),
        "unnamed (proposition, step) pairs": sum(
            named[name, step] == 0 for name in propositions for step in range(horizon + 1)
        ),
        "propositions unnamed at the last step": at_last_step.count(0),
        "propositions named twice at the last step": sum(count > 1 for count in at_last_step),
    }


COUNTS: dict[str, Callable[[Spec], Counts]] = {
    "pair_exclusion": _pair_exclusion_counts,
    "bipartite_vertex_cover": _bipartite_vertex_cover_counts,
    "weighted_exclusion": _weighted_exclusion_counts,
    "critical_path_scheduling": _critical_path_scheduling_counts,
    "parallel_workflow_cover": _parallel_workflow_cover_counts,
    "step_precedence": _step_precedence_counts,
    "binary_clause_logic": _clause_counts,
    "temporal_clause_logic": _temporal_clause_logic_counts,
}


# --- Scoring ----------------------------------------------------------------------


def _pair_score(sat: float, unsat: float, cut: float, high_is_sat: bool) -> float:
    """Share of the two twins that the rule classifies correctly: 0, 0.5 or 1."""
    return (((sat >= cut) == high_is_sat) + ((unsat >= cut) != high_is_sat)) / 2


def fit_rule(pairs: Sequence[tuple[float, float]]) -> tuple[float, bool]:
    """Return the (cut-off, high_is_sat) with the best accuracy on (sat, unsat) pairs."""
    values = sorted({value for pair in pairs for value in pair})
    cuts = [values[0]] + [(a + b) / 2 for a, b in zip(values, values[1:], strict=False)]
    n_sat = Counter(sat for sat, _ in pairs)
    n_unsat = Counter(unsat for _, unsat in pairs)
    best = (-1, cuts[0], True)
    sat_below = unsat_below = 0
    for value, cut in zip(values, cuts, strict=True):
        # Correct answers minus the number of pairs, when high values mean SAT.
        margin = unsat_below - sat_below
        if abs(margin) > best[0]:
            best = (abs(margin), cut, margin >= 0)
        sat_below += n_sat[value]
        unsat_below += n_unsat[value]
    return best[1], best[2]


def rule_accuracy(pairs: Sequence[tuple[float, float]]) -> tuple[float, float]:
    """Return (accuracy, standard error) of the best cut-off on held-out pairs.

    Each half is scored with the rule fitted on the other half. The standard error is
    taken over pairs, not puzzles, because the two twins are not independent.
    """
    halves = pairs[::2], pairs[1::2]
    scores = [
        _pair_score(sat, unsat, *rule)
        for held_out, rule in zip(halves, map(fit_rule, reversed(halves)), strict=True)
        for sat, unsat in held_out
    ]
    return statistics.fmean(scores), statistics.stdev(scores) / len(scores) ** 0.5


@dataclass(frozen=True)
class RuleScore:
    """Held-out accuracy of one rule on one (theory, size profile) sample."""

    rule: str
    accuracy: float
    standard_error: float


def score_rules(theory: str, twins: Sequence[tuple[Spec, Spec]]) -> list[RuleScore]:
    """Score every rule of a theory on (sat_spec, unsat_spec) pairs, best rule first."""
    count = COUNTS[theory]
    counted = [(count(sat_spec), count(unsat_spec)) for sat_spec, unsat_spec in twins]
    scores = [
        RuleScore(rule, *rule_accuracy([(sat[rule], unsat[rule]) for sat, unsat in counted]))
        for rule in counted[0][0]
    ]
    return sorted(scores, key=lambda score: -score.accuracy)


# --- Sampling ---------------------------------------------------------------------


class _NoSearchPairExclusionTheory(PairExclusionTheory):
    """Answer the UNSAT twin from tau instead of exploring every reachable state."""

    def solve(self, spec: Spec, npaths_cap: int | None = None) -> SolveResult:
        tau = compute_tau(build_predation_graph(spec))
        if spec["capacity"] >= tau:
            return super().solve(spec, npaths_cap=npaths_cap)
        record = {"tau": tau, "L_min": None, "N_paths": 0, "unsat_certificate": "UNSAT"}
        return SolveResult(sat=False, model=None, formal_record=record)


def _run_candidate_without_search(
    candidate: Spec, _cargo: list[str], edges: list[list[str]], *_args: Any, **_kwargs: Any
) -> Spec | None:
    """Stand in for _run_candidate: accept when tau proves that the plan exists.

    Capacity tau + 1 always suffices, and capacity tau does unless the graph is
    Alcuin-deadlocked, so the verdict is certain without the exponential plan search.
    """
    tau = compute_tau(build_predation_graph(candidate))
    margin = candidate["capacity"] - tau
    if margin < 0 or (margin == 0 and is_alcuin_deadlocked(edges, tau)):
        return None
    return {**candidate, "tau": tau, "sat": True}


@contextmanager
def pair_exclusion_without_search() -> Iterator[None]:
    """Skip the pair_exclusion plan search (0.1 to 15 s per pair).

    The graph, sizes and capacities are drawn and pre-filtered (Gate 4 included) before
    the search, so the counts are the ones the builder would publish as long as the
    search accepts what the pre-filter accepts; test_verdict_leakage.py samples that.
    """
    with (
        mock.patch.object(
            pair_exclusion_synthesizer, "_run_candidate", _run_candidate_without_search
        ),
        mock.patch.object(
            pair_exclusion_synthesizer, "PairExclusionTheory", _NoSearchPairExclusionTheory
        ),
    ):
        yield


def draw_pair(theory: str, profile: str, index: int) -> tuple[Spec, Spec]:
    """Draw one twin pair the way ``_generate_single_theory_slice`` draws it."""
    rng = random.Random(f"{_SEED}/{theory}/{profile}/{index}")
    for _ in range(100):
        sub_seed = rng.randint(0, 2**31 - 1)
        try:
            if theory not in bcd.SCALAR_THEORIES:
                return bcd._synthesize_structural_theory_pair(
                    theory, rng, sub_seed=sub_seed, size_profile=profile
                )
            return bcd._synthesize_scalar_theory_pair(
                theory,
                rng,
                rng.randint(*bcd.DEFAULT_SLACK_RANGE),
                rng.randint(*bcd.DEFAULT_DEFICIT_RANGE),
                check_nontriviality=True,
                sub_seed=sub_seed,
                size_profile=profile,
            )
        except (ValueError, RuntimeError):
            continue
    raise RuntimeError(f"no {theory}/{profile} pair in 100 attempts")


def score_case(theory: str, profile: str, n_pairs: int) -> list[RuleScore]:
    """Draw n_pairs twin pairs and score every rule of the theory on them."""
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise RuntimeError("score_case needs PYTHONHASHSEED=0; call it through fixed_hash_pool")
    with pair_exclusion_without_search():
        return score_rules(theory, [draw_pair(theory, profile, i) for i in range(n_pairs)])


@contextmanager
def fixed_hash_pool(jobs: int = 1) -> Iterator[ProcessPoolExecutor]:
    """Yield worker processes that run with PYTHONHASHSEED=0.

    step_precedence twins depend on set iteration order (networkx's
    transitive_reduction), so a fixed random seed alone does not fix the sample.
    """
    with (
        mock.patch.dict(os.environ, PYTHONHASHSEED="0"),
        ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context("spawn")) as pool,
    ):
        yield pool


def main() -> None:
    """Print the observed accuracies next to the limits the test enforces."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--theory", choices=sorted(COUNTS), action="append")
    parser.add_argument("--profile", choices=SIZE_PROFILES, action="append")
    parser.add_argument("--pairs", type=int, help="override the sample size of the test")
    parser.add_argument("--top", type=int, default=1, help="rules to print per case")
    args = parser.parse_args()
    print(
        f"{'profile':<13}{'theory':<26}{'pairs':>6}{'secs':>6}{'limit':>7}{'acc':>7}{'+/-':>7}"
        "        rule"
    )
    with fixed_hash_pool() as pool:
        for profile in args.profile or SIZE_PROFILES:
            for theory in args.theory or bcd.ALL_SINGLE_THEORIES:
                n_pairs = args.pairs or pairs_for(theory, profile)
                started = time.perf_counter()
                scores = pool.submit(score_case, theory, profile, n_pairs).result()
                seconds = time.perf_counter() - started
                for score in scores[: args.top]:
                    verdict = "ABOVE" if score.accuracy > LIMITS[theory] else "ok"
                    print(
                        f"{profile:<13}{theory:<26}{n_pairs:>6}{seconds:>6.1f}"
                        f"{LIMITS[theory]:>7.2f}{score.accuracy:>7.3f}"
                        f"{score.standard_error:>7.3f}  {verdict:<6}{score.rule}",
                        flush=True,
                    )


if __name__ == "__main__":
    main()
