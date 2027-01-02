"""Surface-count rules that must not reveal the SAT/UNSAT verdict (issue #77).

A model trained on ``build-training-batch`` output should not be able to guess the
verdict from numbers it can count in the prompt. This module draws twin pairs the way
the builder draws them, reads simple counts and ratios from each puzzle, and scores
how well each of them guesses the verdict on its own. ``test_verdict_leakage.py`` asserts on the
result; run this module directly to print the observed accuracies:

    python -m tests.training.verdict_leakage [--theory T] [--profile P] [--pairs N] [--seed S]

How one rule is scored
    A rule is one number per puzzle plus a fitted decision, of two kinds:
      cut-off  UNSAT below the cut-off and SAT from it up, or the reverse;
      range    SAT if the number lies between two values, or the reverse. This finds
               counts where one verdict takes the middle values and the other takes both
               ends, which no single cut-off can use.
    Fitting a rule and measuring it on the same sample is too optimistic, so the rule is
    fitted on one half of the pairs and scored on the other half, then the halves swap
    roles (`rule_accuracy`). Twins always stay in the same half. The better kind counts.
    Accuracy is per puzzle; guessing scores 0.5, and so does a count that is equal in
    both twins. Rules that combine several counts are not searched for, with one
    exception: for theories in BOUND_WITH_COUNTS, more rules combine the bound with one
    count, with a cut-off of its own for every bound (`rule_per_bound_accuracy`).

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
from functools import cache
from itertools import accumulate, product
from math import comb, inf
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
BOUND_WITH = "bound with "
BUSY_PAIRS = "conflicts between two objects with 3+ conflicts"
BUSY_AND_MISSED = "objects with 3+ conflicts and conflicts without them"
BUSY_AND_HALF = "objects with 3+ conflicts and half the conflicts without them"
HUBS_AND_MISSED = "objects with 4+ conflicts and conflicts without them"
HUBS_AND_HALF = "objects with 4+ conflicts and half the conflicts without them"
COVER_ESTIMATE = "k - estimated cover (hubs + half the other edges)"
LOOPS_OF_6 = "loops of 6 steps"
SIZE_PROFILES: tuple[str, ...] = tuple(sorted(bcd._VALID_SIZE_PROFILES))
DEFAULT_SEED = 77

# Highest held-out accuracy allowed for any single rule, per theory and size profile.
#
# The test looks at the best of 13 to 25 rules, so sampling noise alone lifts it above the
# true score of any one rule. Each limit is the average best rule over many random samples
# of the size used here, plus about 2.5 standard deviations. Changing the random draws
# alone then fails a case about 1% of the time.
#
# Structural theories: both twins can share every count, so the target is 0.50.
#
# Scalar theories: the twins differ only in the bound (SAT = optimum + slack, UNSAT =
# optimum - deficit), so 0.50 is impossible. If the bound is spread evenly over R
# values, a cut-off on it scores about 0.5 + mean(slack + deficit) / (2 * R): with the
# default mean of 2.5, 0.75 for R = 5 and 0.63 for R = 10. weighted_exclusion has the
# widest range. pair_exclusion has the narrowest, because its search cost is exponential
# in the object count: at 14 or 15 objects no generator can bring the capacity alone below
# about 0.83. The capacity alone scores 0.86, and the best rule without a limit of its own
# averages 0.89 with a standard deviation of 0.006 over 17 samples of 800 pairs.
LIMITS: dict[str, dict[str, float]] = {
    "pair_exclusion": {"eval_matched": 0.91, "default": 0.91, "frontier": 0.91},
    "bipartite_vertex_cover": {"eval_matched": 0.80, "default": 0.79, "frontier": 0.81},
    "weighted_exclusion": {"eval_matched": 0.64, "default": 0.63, "frontier": 0.59},
    "critical_path_scheduling": {"eval_matched": 0.72, "default": 0.66, "frontier": 0.64},
    "parallel_workflow_cover": {"eval_matched": 0.83, "default": 0.78, "frontier": 0.78},
    "step_precedence": {"eval_matched": 0.62, "default": 0.62, "frontier": 0.58},
    "binary_clause_logic": {"eval_matched": 0.58, "default": 0.58, "frontier": 0.56},
    "temporal_clause_logic": {"eval_matched": 0.55, "default": 0.55, "frontier": 0.55},
}

# Rules with their own limits, which keep them from silently getting better.
OWN_LIMITS: dict[tuple[str, str], dict[str, float]] = {
    # Combines several counts into a rough solution of the puzzle, so a high score is not a
    # shortcut around the reasoning.
    ("bipartite_vertex_cover", COVER_ESTIMATE): {
        "eval_matched": 0.88, "default": 0.87, "frontier": 0.96
    },
    # A directed 6-cycle is itself such a loop, and too few graphs have an acyclic twin
    # with another loop to match it. It averages 0.60 and varies by 0.05 on 60 pairs.
    ("step_precedence", LOOPS_OF_6): {
        "eval_matched": 0.73, "default": 0.73, "frontier": 0.70
    },
    # Estimates of the optimum, see _cover_estimates. A capacity of at least BUSY_AND_MISSED
    # proves SAT, and at tau 4 with deficit 2 that sum nearly always is the optimum. It
    # decided 0.998 of the puzzles when nearly every graph had tau such objects and missed
    # conflicts. Now it averages 0.926, and 0.950 with its own cut-off at every capacity. The
    # other three average 0.91-0.93. This leak is smaller, not gone: in a search over the
    # graphs that pass Gate 4 at 14 objects, no mix brought every count below about 0.90.
    # Each limit is the average on 800 pairs plus about 2.5 standard deviations.
    ("pair_exclusion", f"capacity - {BUSY_AND_MISSED}"): dict.fromkeys(SIZE_PROFILES, 0.95),
    ("pair_exclusion", f"capacity - {BUSY_AND_HALF}"): dict.fromkeys(SIZE_PROFILES, 0.93),
    ("pair_exclusion", f"capacity - {HUBS_AND_HALF}"): dict.fromkeys(SIZE_PROFILES, 0.94),
    ("pair_exclusion", BOUND_WITH + BUSY_AND_MISSED): dict.fromkeys(SIZE_PROFILES, 0.97),
    ("pair_exclusion", BOUND_WITH + BUSY_AND_HALF): dict.fromkeys(SIZE_PROFILES, 0.95),
    ("pair_exclusion", BOUND_WITH + HUBS_AND_MISSED): dict.fromkeys(SIZE_PROFILES, 0.95),
    ("pair_exclusion", BOUND_WITH + HUBS_AND_HALF): dict.fromkeys(SIZE_PROFILES, 0.95),
}

# Rules that use a different cut-off on a count at every value of the bound. They find
# estimates of the optimum that no rule above spells out: the first fix of pair_exclusion
# passed those, but scored 0.97 here. The best of these rules without a limit of its own now
# averages 0.915, with a standard deviation of 0.006 over 17 samples of 800 pairs.
BOUND_WITH_LIMITS: dict[str, dict[str, float]] = {
    "pair_exclusion": {"eval_matched": 0.93, "default": 0.93, "frontier": 0.93},
}

# Pairs per case. The unit is the pair, not the puzzle, because twins are not
# independent: a pair scores 0, 0.5 or 1, so the standard error is at most
# 0.5 / sqrt(pairs). For "high bound means SAT" a pair scores 0.5 or 1, so it is at most
# 0.25 / sqrt(pairs): 0.018 at 200 pairs, 0.046 at 30. parallel_workflow_cover takes about
# 0.3 s per pair and step_precedence 0.2 s; the others 0.02 s or less. Use --pairs for a
# precise figure. parallel_workflow_cover still needs 200 pairs: with 30, a generator whose
# worker budgets stop at 5 passed. The best rule averages 0.740 (default) and 0.772
# (eval_matched) there, against 0.81 with such budgets. The frontier leak to detect, 0.87
# for "workers - widest level", is far enough from today's 0.70 for a smaller sample.
# step_precedence needs few pairs because its twins share nearly every count used here, so
# its score varies little; the old generators scored 0.67-0.69 (frontier) and 0.85-0.97.
_DEFAULT_PAIRS = 200
_PAIRS: dict[tuple[str, str], int] = {
    **{("pair_exclusion", profile): 800 for profile in SIZE_PROFILES},
    **{("bipartite_vertex_cover", profile): 400 for profile in SIZE_PROFILES},
    **{("critical_path_scheduling", profile): 400 for profile in SIZE_PROFILES},
    ("parallel_workflow_cover", "default"): 200,
    ("parallel_workflow_cover", "eval_matched"): 200,
    ("parallel_workflow_cover", "frontier"): 70,
    **{("step_precedence", profile): 60 for profile in SIZE_PROFILES},
}


def limit_for(theory: str, profile: str, rule: str) -> float:
    """Return the highest accuracy allowed for one rule."""
    if (theory, rule) in OWN_LIMITS:
        return OWN_LIMITS[theory, rule][profile]
    if rule.startswith(BOUND_WITH):
        return BOUND_WITH_LIMITS[theory][profile]
    return LIMITS[theory][profile]


def pairs_for(theory: str, profile: str) -> int:
    """Return the sample size the regression test uses for one case."""
    return _PAIRS.get((theory, profile), _DEFAULT_PAIRS)


# --- Counts a reader can take from the prompt -------------------------------------


def _degrees(nodes: Sequence[str], edges: Sequence[Sequence[str]]) -> list[int]:
    degree = Counter(node for edge in edges for node in edge)
    return [degree[node] for node in nodes]


def _neighbours(edges: Sequence[Sequence[Any]]) -> dict[Any, set[Any]]:
    """Return the undirected neighbours of every node that has an edge."""
    linked: dict[Any, set[Any]] = {}
    for a, b in edges:
        linked.setdefault(a, set()).add(b)
        linked.setdefault(b, set()).add(a)
    return linked


def _loops_of_length(linked: dict[Any, set[Any]], length: int) -> int:
    """Count closed loops through `length` different nodes, whatever the edge directions."""

    def extend(path: list[Any]) -> int:
        start, end = path[0], path[-1]
        if len(path) == length:
            return start in linked[end]
        # Start every loop at its smallest node; each is then found once per direction.
        return sum(extend([*path, n]) for n in linked[end] if n > start and n not in path)

    return sum(extend([start]) for start in linked) // 2


def _diamonds(edges: Sequence[Sequence[Any]]) -> int:
    """Count pairs of two-step routes with the same ends: A -> B -> D and A -> C -> D."""
    following: dict[Any, set[Any]] = {}
    for a, b in edges:
        following.setdefault(a, set()).add(b)
    routes = Counter(
        (a, d) for a, middle in following.items() for b in middle for d in following.get(b, ())
    )
    return sum(comb(count, 2) for (a, d), count in routes.items() if a != d)


def _chains_of_length(edges: Sequence[Sequence[Any]], length: int) -> int:
    """Count directed walks along `length` edges; steps may repeat."""
    ending = Counter({node: 1 for edge in edges for node in edge})
    for _ in range(length):
        longer: Counter[Any] = Counter()
        for a, b in edges:
            longer[b] += ending[a]
        ending = longer
    return ending.total()


def _shortest_start_to_end(edges: Sequence[Sequence[Any]]) -> int:
    """Return the fewest edges from a node without inputs to a node without outputs.

    Nodes without any edge do not count. Returns -1 if no such route exists.
    """
    following: dict[Any, set[Any]] = {}
    for a, b in edges:
        following.setdefault(a, set()).add(b)
    layer = seen = set(following) - {b for _, b in edges}
    hops = 0
    while layer:
        if any(node not in following for node in layer):
            return hops
        layer = {b for a in layer for b in following[a]} - seen
        seen = seen | layer
        hops += 1
    return -1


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
    cover = _cover_counts(capacity, _degrees(cargo, pairs), len(pairs))
    return {
        **_bound_counts(capacity, len(objects), len(pairs)),
        **cover,
        # The same estimate of the optimum as a ratio.
        "bound / fewest degrees summing to edges": capacity
        / (capacity - cover["bound - fewest degrees summing to edges"]),
        **_naming_order_counts(capacity, pairs),
        "capacity - (objects - 2) // 2": capacity - (len(objects) - 2) // 2,
        f"capacity - {BUSY_PAIRS}": capacity - _conflict_counts(spec)[BUSY_PAIRS],
        **{f"capacity - {name}": capacity - count for name, count in _cover_estimates(pairs).items()},
    }


def _cover_estimates(pairs: Sequence[Sequence[str]]) -> Counts:
    """Estimate the optimum of pair_exclusion by counting the busy objects and what they miss.

    The objects with `least` or more conflicts, plus one object for every conflict between
    two others, always cover everything. So a capacity of at least that sum proves SAT, and
    where no smaller cover exists the sum is the optimum itself.
    """
    degree = Counter(name for pair in pairs for name in pair)
    counts: Counts = {}
    for least in (2, 3, 4):
        busy = sum(d >= least for d in degree.values())
        missed = [pair for pair in pairs if max(degree[name] for name in pair) < least]
        counts[f"conflicts without an object that has {least}+"] = len(missed)
        counts[f"objects with {least}+ conflicts and conflicts without them"] = busy + len(missed)
        counts[f"objects with {least}+ conflicts and half the conflicts without them"] = (
            busy + len(missed) / 2
        )
    # Go down the list and pick every conflict whose two objects are both new.
    used: set[str] = set()
    for pair in pairs:
        if used.isdisjoint(pair):
            used.update(pair)
    counts["conflicts picked down the list without reusing an object"] = len(used) // 2
    return counts


def _conflict_counts(spec: Spec) -> Counts:
    """Counts that say how large the optimum is, without the capacity."""
    pairs = spec["predation"]
    degrees = sorted(_degrees(spec["objects"], pairs), reverse=True)
    counts: Counts = {"conflicts": len(pairs)}
    for k in range(1, 6):
        held = sum(degrees[:k])
        counts[f"conflicts - degrees of the {k} busiest"] = len(pairs) - held
        counts[f"degrees of the {k} busiest / conflicts"] = held / len(pairs)
        counts[f"degree of number {k}"] = degrees[k - 1]
    for least in (2, 3, 4):
        counts[f"objects with {least}+ conflicts"] = sum(d >= least for d in degrees)
    linked = _neighbours(pairs)
    counts[BUSY_PAIRS] = sum(min(len(linked[a]), len(linked[b])) >= 3 for a, b in pairs)
    counts["objects next to a one-conflict object"] = len(
        {name for others in linked.values() if len(others) == 1 for name in others}
    )
    counts.update(_cover_estimates(pairs))
    return counts


def _bipartite_vertex_cover_counts(spec: Spec) -> Counts:
    # Known leak: "bound / nodes" is k / len(vertices).
    k, vertices, edges = spec["k"], spec["vertices"], spec["edges"]
    degree = Counter(node for edge in edges for node in edge)
    hubs = {node for node in vertices if degree[node] > 4}
    edges_without_hub = sum(hubs.isdisjoint(edge) for edge in edges)
    return {
        **_bound_counts(k, len(vertices), len(edges)),
        **_cover_counts(k, _degrees(vertices, edges), len(edges)),
        **_naming_order_counts(k, edges),
        COVER_ESTIMATE: k
        - len(hubs)
        - edges_without_hub / 2,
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


def _widest_level(nodes: Sequence[str], edges: Sequence[Sequence[str]]) -> int:
    """Return the most tasks that sit equally many steps from a start, or from an end."""

    def widest(edges: list[tuple[str, str]]) -> int:
        level = dict.fromkeys(nodes, 0)
        for _ in nodes:
            for before, after in edges:
                level[after] = max(level[after], level[before] + 1)
        return max(Counter(level.values()).values())

    forward = [(before, after) for before, after in edges]
    return max(widest(forward), widest([(after, before) for before, after in forward]))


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
        "workers - sources - sinks": workers - sources - sinks,
        "workers - widest level": workers - _widest_level(entities, dependencies),
        "workers - max degree": workers - max(*inputs.values(), *outputs.values()),
        "workers - (nodes - edges)": workers - (len(entities) - len(dependencies)),
    }


def _step_precedence_counts(spec: Spec) -> Counts:
    entities, dependencies = spec["entities"], spec["dependencies"]
    inputs = Counter(target for _, target in dependencies)
    outputs = Counter(source for source, _ in dependencies)
    linked = _neighbours(dependencies)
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
        # Loops ignore direction, so a shortcut A -> B -> C plus A -> C counts as well.
        "loops of 3 steps": _loops_of_length(linked, 3),
        "loops of 4 steps": _loops_of_length(linked, 4),
        "loops of 5 steps": _loops_of_length(linked, 5),
        LOOPS_OF_6: _loops_of_length(linked, 6),
        "diamonds (A->B->D and A->C->D)": _diamonds(dependencies),
        "chains of 5 dependencies": _chains_of_length(dependencies, 5),
        "fewest dependencies from a start to an end": _shortest_start_to_end(dependencies),
    }


def _literals(clause: Spec) -> list[Spec]:
    if clause["type"] == "assertion":
        return [clause["lit"]]
    if clause["type"] == "implication":
        return [clause["ante"], clause["cons"]]
    return list(clause["literals"])


def _implications(clauses: Sequence[Spec]) -> set[tuple[Any, Any]]:
    """Return every implication the clauses state, as (literal, literal) edges.

    "a or b" says that not a implies b, and every implication comes with its
    contrapositive. A literal is (variable, step, negated).
    """
    edges = set()
    for clause in clauses:
        if clause["type"] == "assertion":
            continue
        (a, not_a), (b, not_b) = (
            tuple((lit["var"], lit.get("step", -1), sign) for sign in (lit["negated"], not lit["negated"]))
            for lit in _literals(clause)
        )
        if clause["type"] == "disjunction":
            a, not_a = not_a, a
        edges |= {(a, b), (not_b, not_a)}
    return edges


def _implication_triangles(edges: set[tuple[Any, Any]]) -> int:
    """Count a -> c, c -> b with the shortcut a -> b, over three different variables."""
    following: dict[Any, set[Any]] = {}
    for a, b in edges:
        following.setdefault(a, set()).add(b)
    found = sum(
        len({a[:2], b[:2], c[:2]}) == 3
        for a, c in edges
        for b in following.get(c, set()) & following[a]
    )
    return found // 2  # Each triangle also appears as its contrapositive.


def _slots_beside_a_chain_end(edges: set[tuple[Any, Any]]) -> int:
    """Count slots whose neighbours show a chain that stops one clause away.

    Read every clause as "a or b", so that "X implies Y" is "not X or Y". Counted are the
    slots with two such clauses for either sign, where the neighbours for one sign all
    appear with both signs and those for the other sign all appear with a single sign.
    """
    # An implication a -> b is the clause "not a or b".
    beside: dict[tuple[Any, bool], list[Any]] = {}
    for (*slot, negated), (*other, _) in edges:
        beside.setdefault((tuple(slot), not negated), []).append(tuple(other))
    signs = Counter(slot for slot, _ in beside)
    return sum(
        len(others) == len(beside.get((slot, not negated), ())) == 2
        and all(signs[other] == 2 for other in others)
        and all(signs[other] == 1 for other in beside[slot, not negated])
        for (slot, negated), others in beside.items()
    )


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
    implied = _implications(clauses)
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
        "implication triangles": _implication_triangles(implied),
        "implication diamonds": _diamonds(list(implied)),
        "slots beside a chain end": _slots_beside_a_chain_end(implied),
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


# Counts for the "bound with ..." rules, which use another cut-off at every bound.
BOUND_WITH_COUNTS: dict[str, tuple[str, Callable[[Spec], Counts]]] = {
    "pair_exclusion": ("capacity", _conflict_counts),
}


# --- Scoring ----------------------------------------------------------------------


@dataclass(frozen=True)
class Rule:
    """Give one verdict from `low` up to but not including `high`, the other elsewhere."""

    low: float
    high: float
    inside_is_sat: bool

    def says_sat(self, value: float) -> bool:
        """Return the verdict of this rule on one puzzle."""
        return (self.low <= value < self.high) == self.inside_is_sat

    def score(self, sat: float, unsat: float) -> float:
        """Share of the two twins that this rule classifies correctly: 0, 0.5 or 1."""
        return (self.says_sat(sat) + (not self.says_sat(unsat))) / 2


def _excess(sats: Sequence[float], unsats: Sequence[float]) -> tuple[list[float], list[int]]:
    """Return the boundaries between the values, and SAT minus UNSAT values below each one."""
    n_sat, n_unsat = Counter(sats), Counter(unsats)
    values = sorted({*n_sat, *n_unsat})
    # edges[i] is the boundary just below values[i].
    edges = [-inf, *((a + b) / 2 for a, b in zip(values, values[1:], strict=False)), inf]
    return edges, [0, *accumulate(n_sat[value] - n_unsat[value] for value in values)]


def fit_rules(pairs: Sequence[tuple[float, float]]) -> tuple[Rule, Rule]:
    """Return the most accurate cut-off and the most accurate range on (sat, unsat) pairs."""
    edges, excess = _excess([sat for sat, _ in pairs], [unsat for _, unsat in pairs])
    # A rule gets abs(excess[high] - excess[low]) more puzzles right than guessing does.
    cut = max(range(len(edges) - 1), key=lambda i: abs(excess[i]))
    lowest, highest = min(excess), max(excess)
    low, high = sorted((excess.index(lowest), excess.index(highest)))
    return (
        Rule(edges[cut], inf, excess[cut] <= 0),
        Rule(edges[low], edges[high], excess[high] >= excess[low]),
    )


def _fit_cut_off(sats: Sequence[float], unsats: Sequence[float]) -> Rule:
    """Return the most accurate cut-off when the two verdicts may differ in number."""
    edges, excess = _excess(sats, unsats)
    # Right answers: len(sats) - excess[i] if SAT starts at edges[i], else len(unsats) + excess[i].
    _, cut, high_is_sat = max(
        (correct, -i, high_is_sat)
        for i, below in enumerate(excess[:-1])
        for correct, high_is_sat in ((len(sats) - below, True), (len(unsats) + below, False))
    )
    return Rule(edges[-cut], inf, high_is_sat)


def rule_accuracy(pairs: Sequence[tuple[float, float]]) -> tuple[float, float, str]:
    """Return (accuracy, standard error, kind) of the better kind of rule on held-out pairs.

    Each half is scored with the rule fitted on the other half. The standard error is
    taken over pairs, not puzzles, because the two twins are not independent.
    """
    halves = pairs[::2], pairs[1::2]
    fitted = [fit_rules(half) for half in reversed(halves)]
    results = []
    for index, kind in enumerate(("cut-off", "range")):
        scores = [
            rules[index].score(sat, unsat)
            for held_out, rules in zip(halves, fitted, strict=True)
            for sat, unsat in held_out
        ]
        error = statistics.stdev(scores) / len(scores) ** 0.5
        results.append((statistics.fmean(scores), error, kind))
    return max(results, key=lambda result: result[0])


def rule_per_bound_accuracy(
    pairs: Sequence[tuple[tuple[float, float], tuple[float, float]]]
) -> tuple[float, float, str]:
    """Like rule_accuracy, but with a cut-off and a direction of its own for every bound.

    Each twin is a (bound, value) tuple. This finds rules such as "SAT if the capacity is
    6 or more, or if it is 5 and the count is 0 or less". A bound that the rule was not
    fitted on is called SAT.
    """
    halves = pairs[::2], pairs[1::2]
    scores = []
    for held_out, fitted in zip(halves, reversed(halves), strict=True):
        values: dict[float, tuple[list[float], list[float]]] = {}
        for twins in fitted:
            for side, (bound, value) in enumerate(twins):
                values.setdefault(bound, ([], []))[side].append(value)
        rules = {bound: _fit_cut_off(*sides) for bound, sides in values.items()}
        always_sat = Rule(-inf, inf, True)
        for (sat_bound, sat), (unsat_bound, unsat) in held_out:
            sat_rule = rules.get(sat_bound, always_sat)
            unsat_rule = rules.get(unsat_bound, always_sat)
            scores.append((sat_rule.says_sat(sat) + (not unsat_rule.says_sat(unsat))) / 2)
    error = statistics.stdev(scores) / len(scores) ** 0.5
    return statistics.fmean(scores), error, "cut-offs"


@dataclass(frozen=True)
class RuleScore:
    """Held-out accuracy of one rule on one (theory, size profile) sample."""

    rule: str
    accuracy: float
    standard_error: float
    kind: str


def score_rules(theory: str, twins: Sequence[tuple[Spec, Spec]]) -> list[RuleScore]:
    """Score every rule of a theory on (sat_spec, unsat_spec) pairs, best rule first."""
    count = COUNTS[theory]
    counted = [(count(sat_spec), count(unsat_spec)) for sat_spec, unsat_spec in twins]
    scores = [
        RuleScore(rule, *rule_accuracy([(sat[rule], unsat[rule]) for sat, unsat in counted]))
        for rule in counted[0][0]
    ]
    if theory in BOUND_WITH_COUNTS:
        bound, count = BOUND_WITH_COUNTS[theory]
        counted = [(count(sat_spec), count(unsat_spec)) for sat_spec, unsat_spec in twins]
        for rule in counted[0][0]:
            valued = [
                ((sat_spec[bound], sat[rule]), (unsat_spec[bound], unsat[rule]))
                for (sat_spec, unsat_spec), (sat, unsat) in zip(twins, counted, strict=True)
            ]
            scores.append(RuleScore(f"{BOUND_WITH}{rule}", *rule_per_bound_accuracy(valued)))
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
    the search, so skipping it changes the sample only where the search rejects a graph.
    With the options that the builder passes, it rejected none of 96 graphs with 6 to 12
    objects. With 14 or 15 objects it rejects a few percent (5 of 70 pairs), for having
    more than 1.25 million shortest plans. The builder then draws another graph with the
    same number of objects, tau, slack and deficit; this module does not.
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


def draw_pair(
    theory: str, profile: str, index: int, seed: int = DEFAULT_SEED
) -> tuple[Spec, Spec]:
    """Draw one twin pair the way ``_generate_single_theory_slice`` draws it.

    The random seed leaves the profile out, so profiles that request the same puzzles get
    the same sample.
    """
    rng = random.Random(f"{seed}/{theory}/{index}")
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


# eval_matched and default request the same puzzles in these theories: solve them once.
_CACHED_SYNTHESIZERS = {
    name: cache(getattr(bcd, name))
    for name in (
        "synthesize_pair_exclusion_pair",
        "synthesize_step_precedence_pair",
        "synthesize_binary_clause_logic_pair",
        "synthesize_temporal_clause_logic_pair",
    )
}


def score_case(
    theory: str, profile: str, n_pairs: int, seed: int = DEFAULT_SEED
) -> list[RuleScore]:
    """Draw n_pairs twin pairs and score every rule of the theory on them."""
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise RuntimeError("score_case needs PYTHONHASHSEED=0; call it through fixed_hash_pool")
    with pair_exclusion_without_search(), mock.patch.dict(vars(bcd), _CACHED_SYNTHESIZERS):
        twins = [draw_pair(theory, profile, index, seed) for index in range(n_pairs)]
    return score_rules(theory, twins)


def score_case_group(
    cases: Sequence[tuple[str, str, int]], seed: int = DEFAULT_SEED
) -> dict[tuple[str, str], list[RuleScore]]:
    """Score a group of (theory, profile, n_pairs) cases sequentially in one worker."""
    return {
        (theory, profile): score_case(theory, profile, n_pairs, seed)
        for theory, profile, n_pairs in cases
    }


@contextmanager
def fixed_hash_pool(jobs: int = 1) -> Iterator[ProcessPoolExecutor]:
    """Yield worker processes that run with PYTHONHASHSEED=0.

    A generator whose result depends on set iteration order gives another sample in every
    process, even for a fixed random seed. The twins that step_precedence built before
    issue #77 did, through networkx's transitive_reduction. The current generators should
    not, but this keeps the scores repeatable if one ever does.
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
    parser.add_argument("--seed", type=int, action="append", help="repeat to compare seeds")
    parser.add_argument("--top", type=int, default=1, help="rules to print per case")
    args = parser.parse_args()
    print(
        f"{'profile':<13}{'theory':<26}{'seed':>5}{'pairs':>6}{'secs':>6}{'limit':>7}"
        f"{'acc':>7}{'+/-':>7}         kind     rule"
    )
    cases = product(
        args.profile or SIZE_PROFILES,
        args.theory or bcd.ALL_SINGLE_THEORIES,
        args.seed or [DEFAULT_SEED],
    )
    with fixed_hash_pool() as pool:
        for profile, theory, seed in cases:
            n_pairs = args.pairs or pairs_for(theory, profile)
            started = time.perf_counter()
            scores = pool.submit(score_case, theory, profile, n_pairs, seed).result()
            seconds = time.perf_counter() - started
            plain = [s for s in scores if (theory, s.rule) not in OWN_LIMITS]
            estimates = [s for s in scores if (theory, s.rule) in OWN_LIMITS]
            for score in plain[: args.top] + estimates:
                limit = limit_for(theory, profile, score.rule)
                verdict = "ABOVE" if score.accuracy > limit else "ok"
                print(
                    f"{profile:<13}{theory:<26}{seed:>5}{n_pairs:>6}{seconds:>6.1f}"
                    f"{limit:>7.2f}{score.accuracy:>7.3f}{score.standard_error:>7.3f}"
                    f"  {verdict:<7}{score.kind:<9}{score.rule}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
