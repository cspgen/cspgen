"""
Backward synthesizer for step_precedence puzzles.

Proposes random DAG candidates, filters by target N_ord, runs the gate chain,
and certifies the first candidate that passes within budget.

Sampling strategy:
  target_N_ord=1  - sample random total orders (path graphs); N_ord=1 by
                    construction so every proposal reaches the gate chain.
  other targets   - sample random DAGs via random upper-triangular adjacency
                    matrix on a shuffled entity list, then transitive reduction.
                    Edge density p adapts dynamically based on feedback from
                    candidate evaluation.

N_ord cap note: _count_orderings returns ">10000" (string) when the count
exceeds the cap.  _in_range handles this via string equality: a capped result
matches only the literal string ">10000", never an integer target.
"""

import argparse
import copy
import itertools
import json
import math
import random
import sys
from collections import Counter
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import networkx as nx

from cspgen._cli_envelope import emit_json, emit_synthesis_error, parse_args_json_aware
from cspgen._paths import output_root
from theories.step_precedence.solver import (
    StepPrecedenceTheory,
    apply_vocab,
    build_vocab_name_map,
    load_vocab,
)
from theories.step_precedence.spec_models import (
    CertifiedStepPrecedenceSpec,
    StepPrecedenceSemantics,
)
from verifiers.gates import run_gates

Edge = tuple[int, int]

_THEORY = StepPrecedenceTheory()
_TARGET_FIELDS = ("target_n", "target_N_ord")
_MAX_COLLISION_RETRIES = 99
_MIN_MATCHED_CYCLE = 6
_MIN_MATCHED_N = 13  # Below this, hardly any graph has a twin that matches in full.
_MAX_REWIRINGS = 3000
_MAX_MATCHED_SAMPLES = 5000


def _load_vocab(domain: str) -> list[str]:
    return load_vocab(domain)


def _apply_vocab(
    spec: dict,
    vocab_names: list[str],
    *,
    name_map: dict[str, str] | None = None,
) -> dict:
    return apply_vocab(spec, vocab_names, name_map=name_map)


def _in_range(value, target) -> bool:
    if isinstance(value, str):
        return value == target
    if isinstance(target, (list, tuple)):
        lo, hi = target
        return lo <= value <= hi
    return value == target


def _fast_structural_check(G: nx.DiGraph, target_n: int, target_N_ord):
    """O(V+E) necessary-condition check with directional prune signals."""
    if target_N_ord == ">10000":
        return True

    hi = target_N_ord if isinstance(target_N_ord, int) else target_N_ord[1]

    longest = nx.dag_longest_path_length(G) + 1  # length in vertices
    if longest == target_n:
        return True if _in_range(1, target_N_ord) else "too_dense"

    # Without a Hamiltonian path, N_ord is guaranteed to be >= 2
    if hi < 2:
        return "too_sparse"

    # Isolated nodes form an antichain of size k -> N_ord >= k!
    isolated = sum(1 for _, d in G.degree() if d == 0)
    if isolated > 1 and math.factorial(isolated) > hi:
        return "too_sparse"

    return True


def _sample_path_dag(entities: list, rng: random.Random) -> list:
    order = entities[:]
    rng.shuffle(order)
    return [[order[i], order[i + 1]] for i in range(len(order) - 1)]


def _sample_adaptive_dag(
    entities: list, p: float, rng: random.Random
) -> tuple[list, nx.DiGraph]:
    order = entities[:]
    rng.shuffle(order)
    n = len(order)
    G = nx.DiGraph()
    G.add_nodes_from(entities)
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < p:
                G.add_edge(order[i], order[j])
    G = nx.transitive_reduction(G)
    return [[u, v] for u, v in G.edges()], G


def _certify_sat(spec: dict, result_sat) -> dict:
    certified = copy.deepcopy(spec)
    for field in _TARGET_FIELDS:
        certified.pop(field, None)
    rec = result_sat.formal_record
    certified["semantics"] = StepPrecedenceSemantics().model_dump()
    certified["N_ord"] = rec["N_ord"]
    certified["Order"] = copy.deepcopy(rec["Order"])
    certified["longest_path_hops"] = rec["longest_path_hops"]
    certified["sat_certificate"] = rec["sat_certificate"]
    certified["unsat_certificate"] = None
    certified["sat"] = True
    return certified


def _certify_unsat(twin_spec: dict, result_unsat) -> dict:
    if result_unsat.sat:
        raise ValueError("_certify_unsat requires an UNSAT result")
    certified = copy.deepcopy(twin_spec)
    for field in _TARGET_FIELDS:
        certified.pop(field, None)
    rec = result_unsat.formal_record
    certified["semantics"] = StepPrecedenceSemantics().model_dump()
    certified["N_ord"] = None
    certified["Order"] = None
    certified["longest_path_hops"] = None
    certified["sat_certificate"] = None
    certified["unsat_certificate"] = copy.deepcopy(rec["unsat_certificate"])
    certified["sat"] = False
    return certified


def _make_balanced_twin(spec: dict, rng: random.Random) -> dict:
    """
    Construct a cyclic UNSAT twin with the exact same number of dependencies as spec.

    Replaces one edge not lying on a chosen directed path u ->* v with the back-edge
    [v, u], closing a simple directed cycle while preserving len(dependencies).
    Prefers cycles of length >= 3 before falling back to 2-cycles.
    """
    deps = [tuple(d) for d in spec["dependencies"]]
    if len(deps) < 2:
        raise ValueError("balanced twin requires at least 2 dependencies")
    G = nx.DiGraph()
    G.add_nodes_from(spec["entities"])
    G.add_edges_from(deps)
    if not nx.is_directed_acyclic_graph(G):
        raise ValueError("balanced twin: spec is already cyclic")

    multi_hop: list[tuple[int, list[str]]] = []
    two_hop: list[tuple[int, list[str]]] = []
    for u in nx.topological_sort(G):
        shortest_paths = nx.single_source_shortest_path(G, u)
        for v, path in shortest_paths.items():
            if v == u or G.has_edge(v, u):
                continue
            path_edges = {(path[i], path[i + 1]) for i in range(len(path) - 1)}
            non_path_indices = [
                idx for idx, edge in enumerate(deps) if edge not in path_edges
            ]
            if not non_path_indices:
                continue
            target_bucket = multi_hop if len(path_edges) >= 2 else two_hop
            for idx in non_path_indices:
                target_bucket.append((idx, [v, u]))

    choices = multi_hop if multi_hop else two_hop
    if not choices:
        raise ValueError("balanced twin: no non-path edge available to replace")

    rem_idx, back_edge = rng.choice(choices)
    twin = copy.deepcopy(spec)
    twin["dependencies"][rem_idx] = back_edge
    return twin


def _bits(mask: int) -> Iterator[int]:
    """Yield the positions of the set bits of mask."""
    while mask:
        low = mask & -mask
        yield low.bit_length() - 1
        mask ^= low


def _union(masks: list[int], members: int) -> int:
    """Return the union of masks[x] over the members x."""
    merged = 0
    for x in _bits(members):
        merged |= masks[x]
    return merged


def _neighbour_masks(n: int, edges: list[Edge]) -> tuple[list[int], list[int]]:
    """Return each step's successors and predecessors as bit masks."""
    succ, pred = [0] * n, [0] * n
    for a, b in edges:
        succ[a] |= 1 << b
        pred[b] |= 1 << a
    return succ, pred


def _return_length(succ: list[int], start: int) -> int:
    """Return the length of the shortest directed cycle through start, or 0."""
    layer = seen = succ[start]
    length = 1
    while layer:
        if layer >> start & 1:
            return length
        reached = 0
        while layer:  # _union(succ, layer), written out because this loop dominates the search
            low = layer & -layer
            reached |= succ[low.bit_length() - 1]
            layer ^= low
        layer = reached & ~seen
        seen |= layer
        length += 1
    return 0


def _has_shortcut_edge(succ: list[int]) -> bool:
    """Return True if some edge a->b is implied by a longer path from a to b."""
    for a, direct in enumerate(succ):
        for b in _bits(direct):
            # Going round a cycle and back to a or b does not count as a longer path.
            layer = direct & ~(1 << b)
            seen = layer | 1 << a
            while layer:
                layer = _union(succ, layer) & ~seen
                seen |= layer
            if seen >> b & 1:
                return True
    return False


def _component_count(succ: list[int], pred: list[int]) -> int:
    linked = [a | b for a, b in zip(succ, pred, strict=True)]
    left = (1 << len(succ)) - 1
    count = 0
    while left:
        layer = seen = left & -left
        while layer:
            layer = _union(linked, layer) & ~seen
            seen |= layer
        left &= ~seen
        count += 1
    return count


def _loop_counts(succ: list[int], pred: list[int], length: int) -> Counter[tuple[int, int]]:
    """
    Count loops of `length` edges, ignoring direction, by the directions of their edges.

    The key is (number of direction changes around the loop, edges pointing the rarer way).
    For length 4, (2, 2) is a diamond a->b->d, a->c->d and (4, 2) is a->c, a->d, b->c, b->d.
    """
    linked = [a | b for a, b in zip(succ, pred, strict=True)]
    counts: Counter[tuple[int, int]] = Counter()

    def _extend(walk: list[int], allowed: int) -> None:
        if len(walk) < length:
            for x in _bits(linked[walk[-1]] & allowed):
                _extend([*walk, x], allowed & ~(1 << x))
        # Each loop is met once per direction; keep the one with the smaller second step.
        elif linked[walk[-1]] >> walk[0] & 1 and walk[1] < walk[-1]:
            ahead = [succ[a] >> b & 1 for a, b in itertools.pairwise([*walk, walk[0]])]
            changes = sum(ahead[k] != ahead[k - 1] for k in range(length))
            counts[changes, min(sum(ahead), length - sum(ahead))] += 1

    for start in range(len(succ)):
        _extend([start], -1 << (start + 1))
    return counts


def _walk_count(succ: list[int], length: int) -> int:
    """Return the number of directed walks of `length` >= 1 edges."""
    walks = [targets.bit_count() for targets in succ]
    for _ in range(length - 1):
        walks = [sum(walks[y] for y in _bits(targets)) for targets in succ]
    return sum(walks)


def _pattern_counts(succ: list[int], pred: list[int]) -> tuple[Any, ...]:
    """Return the number of components, of 4-edge walks, and of 4- and 5-step loops by kind."""
    return (
        _component_count(succ, pred),
        _walk_count(succ, 4),
        _loop_counts(succ, pred, 4),
        _loop_counts(succ, pred, 5),
    )


def _sample_reduced_dag_with_path(n: int, rng: random.Random) -> list[Edge]:
    """Sample a transitively reduced DAG on 0..n-1 whose edges ascend, seeded with a path."""
    path = sorted(rng.sample(range(n), rng.randint(2 * n // 3, n - 2)))
    on_path = set(path)
    density = rng.uniform(0.03, 0.4)
    succ, _ = _neighbour_masks(n, list(itertools.pairwise(path)))
    for i, j in itertools.combinations(range(n), 2):
        if rng.random() < (density / 3 if i in on_path and j in on_path else density):
            succ[i] |= 1 << j
    descendants = [0] * n
    edges: list[Edge] = []
    for i in reversed(range(n)):
        implied = _union(descendants, succ[i])
        descendants[i] = succ[i] | implied
        edges += [(i, j) for j in _bits(succ[i] & ~implied)]
    return edges


def _start_to_end_distances(succ: list[int], pred: list[int]) -> tuple[int, ...]:
    """
    Summarize the fewest hops from each start (no prerequisite) to each end it can reach.

    Isolated steps are neither. Returns the number of connected (start, end) pairs, then the
    shortest and longest distance, their sum, and the sum and maximum of the distances from
    each start to its nearest end and from each end to its nearest start.
    """
    ends = sum(1 << x for x, (a, b) in enumerate(zip(succ, pred, strict=True)) if b and not a)
    found: list[int] = []
    from_start: list[int] = []
    from_end: dict[int, int] = {}
    for start in range(len(succ)):
        if pred[start] or not succ[start]:
            continue
        layer = seen = 1 << start
        first = len(found)
        hops = 0
        while layer:
            for end in _bits(layer & ends):
                found.append(hops)
                from_end[end] = min(hops, from_end.get(end, hops))
            layer = _union(succ, layer) & ~seen
            seen |= layer
            hops += 1
        if len(found) > first:
            from_start.append(found[first])
    if not found:
        return (0,) * 8
    nearest = [*from_end.values()]
    return (
        len(found), min(found), max(found), sum(found),
        sum(from_start), max(from_start), sum(nearest), max(nearest),
    )


def _swaps(
    edges: list[Edge], succ: list[int], degrees: list[tuple[int, int]]
) -> Iterator[tuple[int, int, list[int]]]:
    """
    Yield every swap a->b, c->d => a->d, c->b where a and c, or b and d, have equal degrees.

    Each item is the positions of the two edges and the successor masks after the swap. Such
    a swap keeps all degrees and, for all p, q, r and s, the number of edges from a step with
    p predecessors and q successors to a step with r predecessors and s successors.
    """
    for i, (a, b) in enumerate(edges):
        from_a, to_b = degrees[a], degrees[b]
        for j in range(i + 1, len(edges)):
            c, d = edges[j]
            if a == c or b == d or a == d or b == c or succ[a] >> d & 1 or succ[c] >> b & 1:
                continue
            if from_a == degrees[c] or to_b == degrees[d]:
                swapped = succ.copy()
                flip = 1 << b | 1 << d
                swapped[a] ^= flip
                swapped[c] ^= flip
                yield i, j, swapped


def _swapped_edges(edges: list[Edge], i: int, j: int) -> list[Edge]:
    (a, b), (c, d) = edges[i], edges[j]
    swapped = list(edges)
    swapped[i], swapped[j] = (a, d), (c, b)
    return swapped


def _matched_cyclic_rewiring(
    n: int, edges: list[Edge], rng: random.Random
) -> list[Edge] | None:
    """Return a cyclic graph one or two swaps from edges that looks alike, or None."""
    base, base_pred = _neighbour_masks(n, edges)
    degrees = [(a.bit_count(), b.bit_count()) for a, b in zip(base_pred, base, strict=True)]
    distances = _start_to_end_distances(base, base_pred)
    walks = _walk_count(base, 4)
    counts = _pattern_counts(base, base_pred)
    long_walks = _walk_count(base, 5)
    long_loops = _loop_counts(base, base_pred, 6).total()

    def _candidates() -> Iterator[tuple[list[Edge], int, int, list[int]]]:
        once = [(edges, *swap) for swap in _swaps(edges, base, degrees)]
        rng.shuffle(once)
        yield from once
        for _, i, j, succ in once:
            first = _swapped_edges(edges, i, j)
            for swap in _swaps(first, succ, degrees):
                yield (first, *swap)

    seen = {tuple(base)}
    matched: list[tuple[int, int, list[Edge]]] = []
    for before, i, j, succ in itertools.islice(_candidates(), _MAX_REWIRINGS):
        key = tuple(succ)
        if key in seen:
            continue
        seen.add(key)
        # The base graph is acyclic, so every cycle uses an added edge.
        shortest = 0
        for x in range(n):
            if succ[x] != base[x] and (length := _return_length(succ, x)):
                if length < _MIN_MATCHED_CYCLE:
                    break
                shortest = min(length, shortest or length)
        else:
            if not shortest:
                continue
            rewired = _swapped_edges(before, i, j)
            _, pred = _neighbour_masks(n, rewired)
            if (
                _start_to_end_distances(succ, pred) == distances
                and _walk_count(succ, 4) == walks
                and not _has_shortcut_edge(succ)
                and _pattern_counts(succ, pred) == counts
            ):
                gap = abs(_walk_count(succ, 5) - long_walks)
                gap += 2 * abs(_loop_counts(succ, pred, 6).total() - long_loops)
                matched.append((gap, shortest, rewired))
    if not matched:
        return None
    # Few graphs allow equal numbers of 5-edge walks and 6-step loops: those are preferred.
    closest = min(gap for gap, _, _ in matched)
    by_length: dict[int, list[list[Edge]]] = {}
    for gap, cycle_length, rewired in matched:
        if gap == closest:
            by_length.setdefault(cycle_length, []).append(rewired)
    # A longer cycle is harder to find, so leave out the shortest one where there is a choice.
    if len(by_length) > 1:
        by_length.pop(_MIN_MATCHED_CYCLE, None)
    return rng.choice(by_length[rng.choice(sorted(by_length))])


def _sample_degree_matched_twins(
    entities: list[str], rng: random.Random
) -> tuple[list[list[str]], list[list[str]]]:
    """
    Sample the dependencies of an acyclic graph and of a cyclic twin that looks alike.

    _make_balanced_twin moves one edge, which often isolates a step and usually closes a
    3-cycle. Here one or two swaps (a->b, c->d) => (a->d, c->b) are applied instead, and the
    twins agree on

        - every step's in- and out-degree, and the number of connected components;
        - the number of edges between steps of any two (in-degree, out-degree) types;
        - the number of 4-edge walks, and of 4- and 5-step loops of each _loop_counts kind;
        - having no edge that a longer path implies, hence no three mutually linked steps;
        - the summary of start-to-end distances that _start_to_end_distances returns.
          Rewiring mostly shortens those distances, so unequal ones would mark UNSAT.

    The shortest cycle has at least _MIN_MATCHED_CYCLE steps, because a shorter one would
    itself be a loop that the acyclic twin cannot have. Few random graphs have such a
    twin, so graphs are seeded with a path long enough to close the cycle.
    """
    n = len(entities)
    # Graphs with other edge counts hardly ever have a twin. The sampler draws few with n + 2
    # edges, but those rarely repeat, so they are preferred.
    n_edges = n + rng.choices((0, 1, 2), weights=(1, 3, 4))[0]
    for _ in range(_MAX_MATCHED_SAMPLES):
        edges = _sample_reduced_dag_with_path(n, rng)
        if len(edges) != n_edges:
            continue
        rewired = _matched_cyclic_rewiring(n, edges, rng)
        if rewired is not None:
            break
    else:
        raise ValueError(f"degree-matched twin: none among {_MAX_MATCHED_SAMPLES} graphs")
    names = rng.sample(entities, n)
    twins = []
    for graph in (edges, rewired):
        rng.shuffle(graph)
        twins.append([[names[a], names[b]] for a, b in graph])
    return twins[0], twins[1]


def _synthesize_core(  # noqa: C901  # Structural: inherent budget search loop
    target_n: int,
    target_N_ord,
    budget: int = 500,
    seed=None,
    *,
    balanced_twin: bool = False,
    degree_matched_twin: bool = False,
):
    """
    Run the synthesis loop. Returns (candidate, result_sat, twin, result_unsat) or None.
    """
    if isinstance(target_n, bool) or not isinstance(target_n, int) or target_n < 1:
        raise ValueError(f"target_n must be >= 1, got {target_n!r}")
    if isinstance(budget, bool) or not isinstance(budget, int) or budget <= 0:
        raise ValueError(f"budget must be >= 1, got {budget!r}")
    if degree_matched_twin and not balanced_twin:
        raise ValueError("degree_matched_twin requires balanced_twin=True")
    if degree_matched_twin and target_n < _MIN_MATCHED_N:
        raise ValueError(
            f"degree_matched_twin requires target_n >= {_MIN_MATCHED_N}, got {target_n}"
        )
    if degree_matched_twin and target_N_ord in (1, [1, 1], (1, 1)):
        # One order means a single path through every step, which has no cyclic look-alike.
        raise ValueError(f"degree_matched_twin requires target_N_ord > 1, got {target_N_ord!r}")

    rng = random.Random(seed)
    entities = [f"step_{i}" for i in range(target_n)]

    # Path sampler applies when target is strictly 1
    use_path_sampler = (
        target_N_ord == 1
        or target_N_ord == [1, 1]
        or target_N_ord == (1, 1)
    ) and (target_n >= 2)

    # Initial bracket for p
    if target_N_ord == ">10000":
        p_min, p_max = 0.0, min(0.3, 2.0 / target_n)
    elif use_path_sampler:
        p_min, p_max = 0.5, 1.0
    else:
        center = max(0.05, min(0.7, 2.0 / math.sqrt(target_n)))
        p_min = max(0.01, center - 0.25)
        p_max = min(0.9, center + 0.25)

    for _ in range(budget):
        twin_deps: list[list[str]] = []
        if degree_matched_twin:
            try:
                deps, twin_deps = _sample_degree_matched_twins(entities, rng)
            except ValueError:
                continue
        elif use_path_sampler:
            deps = _sample_path_dag(entities, rng)
        else:
            p = rng.uniform(p_min, p_max)
            deps, G = _sample_adaptive_dag(entities, p, rng)
            check = _fast_structural_check(G, target_n, target_N_ord)
            # `is not True` required: "too_dense"/"too_sparse" are truthy strings
            if check is not True:
                # Steer sampling window even on structural rejection
                if target_N_ord != ">10000":
                    if check == "too_dense":
                        p_max = max(p_max - 0.01, 0.05)
                        p_min = min(p_min, max(0.01, p_max - 0.05))
                    elif check == "too_sparse":
                        p_min = min(p_min + 0.01, 0.85)
                        p_max = max(p_max, min(0.95, p_min + 0.05))
                continue

        candidate = {
            "theory": "step_precedence",
            "entities": entities,
            "dependencies": deps,
            "target_n": target_n,
            "target_N_ord": target_N_ord,
        }

        if not _THEORY.prefilter(candidate):
            continue

        result_sat = _THEORY.solve(candidate)
        if not result_sat.sat:
            continue

        actual_n_ord = result_sat.formal_record["N_ord"]

        # Dynamic window adaptation with sliding window margin
        if not use_path_sampler and target_N_ord != ">10000":
            if actual_n_ord == ">10000":
                p_min = min(p_min + 0.02, 0.85)
                p_max = max(p_max, min(0.95, p_min + 0.05))
            else:
                target_mid = (
                    target_N_ord
                    if isinstance(target_N_ord, int)
                    else (target_N_ord[0] + target_N_ord[1]) / 2
                )
                if actual_n_ord > target_mid:
                    # Too sparse -> increase lower bound, slide upper bound if needed
                    p_min = min(p_min + 0.01, 0.85)
                    p_max = max(p_max, min(0.95, p_min + 0.05))
                elif actual_n_ord < target_mid:
                    # Too dense -> decrease upper bound, slide lower bound if needed
                    p_max = max(p_max - 0.01, 0.05)
                    p_min = min(p_min, max(0.01, p_max - 0.05))

        if not _in_range(actual_n_ord, target_N_ord):
            continue

        try:
            if degree_matched_twin:
                twin = {**copy.deepcopy(candidate), "dependencies": twin_deps}
            elif balanced_twin:
                twin = _make_balanced_twin(candidate, rng)
            else:
                twin = _THEORY.make_twin(candidate)
        except ValueError:
            continue

        if balanced_twin and len(twin["dependencies"]) != len(candidate["dependencies"]):
            continue

        result_unsat = _THEORY.solve(twin)
        if result_unsat.sat:
            continue
        if not run_gates(candidate, result_sat, result_unsat).passed:
            continue

        return candidate, result_sat, twin, result_unsat

    return None


def synthesize(target_n: int, target_N_ord, budget: int = 500, seed=None):
    """
    Return a certified SAT step_precedence spec, or None if budget is exhausted.

    target_n:     number of steps (entities).
    target_N_ord: desired ordering count - int (exact) or [lo, hi] (inclusive).
                  Pass ">10000" to target the capped case.
    budget:       max candidate proposals before giving up.
    seed:         RNG seed for reproducibility.
    """
    result = _synthesize_core(target_n, target_N_ord, budget, seed)
    if result is None:
        return None
    candidate, result_sat, _twin, _result_unsat = result
    sat_dict = _certify_sat(candidate, result_sat)
    CertifiedStepPrecedenceSpec.model_validate(sat_dict)
    return sat_dict


def synthesize_pair(
    target_n: int,
    target_N_ord,
    budget: int = 500,
    seed=None,
    *,
    balanced_twin: bool = False,
    degree_matched_twin: bool = False,
) -> tuple[dict, dict]:
    """
    Return (certified SAT dict, certified UNSAT dict) for a step_precedence puzzle.

    Both dicts have sat=True/False respectively. twin_path is not set here; the
    caller should set it before writing to disk. When balanced_twin=True, the
    UNSAT twin has the exact same dependency count as the SAT spec.
    degree_matched_twin=True (requires balanced_twin=True, target_n >= 13 and target_N_ord
    above 1) also keeps every step's in- and out-degree and the number of several small
    patterns, keeps start-to-end distances, and closes no cycle shorter than 6; see
    _sample_degree_matched_twins.

    Raises RuntimeError if budget is exhausted.
    """
    result = _synthesize_core(
        target_n,
        target_N_ord,
        budget,
        seed,
        balanced_twin=balanced_twin,
        degree_matched_twin=degree_matched_twin,
    )
    if result is None:
        raise RuntimeError(
            f"No certifiable puzzle found within budget={budget} "
            f"for target_n={target_n}, target_N_ord={target_N_ord}"
        )
    candidate, result_sat, twin, result_unsat = result
    sat_dict = _certify_sat(candidate, result_sat)
    CertifiedStepPrecedenceSpec.model_validate(sat_dict)
    unsat_dict = _certify_unsat(twin, result_unsat)
    CertifiedStepPrecedenceSpec.model_validate(unsat_dict)
    if balanced_twin and len(unsat_dict["dependencies"]) != len(sat_dict["dependencies"]):
        raise RuntimeError("synthesize_pair: balanced_twin violated dependency count parity")
    return sat_dict, unsat_dict


def _prepare_output_paths(stem: str, custom_output: str | None) -> tuple[Path, Path]:
    """Return collision-safe (sat_path, unsat_path) under generated/step_precedence/."""
    if custom_output:
        base = Path(custom_output)
        name_stem = base.stem if base.suffix.lower() == ".json" else base.name
        sat_path = base.parent / f"{name_stem}_sat.json"
        unsat_path = base.parent / f"{name_stem}_unsat.json"
        sat_path.parent.mkdir(parents=True, exist_ok=True)
        return sat_path, unsat_path

    out_dir = output_root() / "generated" / "step_precedence"
    out_dir.mkdir(parents=True, exist_ok=True)
    sat_path = out_dir / f"{stem}_sat.json"
    unsat_path = out_dir / f"{stem}_unsat.json"
    if sat_path.exists() or unsat_path.exists():
        i = 2
        while (
            (out_dir / f"{stem}_{i}_sat.json").exists()
            or (out_dir / f"{stem}_{i}_unsat.json").exists()
        ) and i <= _MAX_COLLISION_RETRIES:
            i += 1
        sat_path = out_dir / f"{stem}_{i}_sat.json"
        unsat_path = out_dir / f"{stem}_{i}_unsat.json"
    return sat_path, unsat_path


def build_parser(cfg: dict[str, Any] | None = None) -> argparse.ArgumentParser:
    """Build CLI argument parser for step_precedence synthesis."""
    _ = cfg
    parser = argparse.ArgumentParser(
        description="Synthesize a certified step_precedence puzzle pair."
    )
    parser.add_argument(
        "--n",
        type=int,
        required=True,
        help="Number of steps (entities).",
    )
    parser.add_argument(
        "--n-ord",
        type=str,
        required=True,
        dest="n_ord",
        metavar="INT_OR_LO,HI",
        help="Target N_ord: exact int, inclusive range 'lo,hi', "
        "or the string '>10000' for the capped case.",
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=500,
        help="Max candidate proposals (default: 500).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="RNG seed for reproducibility.",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        help="Output stem. Writes <stem>_sat.json and <stem>_unsat.json. "
        "Defaults to generated/step_precedence/{stem}_sat/unsat.json.",
    )
    parser.add_argument(
        "--vocab",
        type=str,
        default=None,
        metavar="DOMAIN",
        help="Domain vocab for entity names (e.g. xenoforge, fantasy_brewing, xeno_cultivation, nonsense). "
        "Names are assigned in topological sort order so the vocab list "
        "reads causally. Omit to keep generic step_N names.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Emit structured JSON result or error envelope to stdout.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for step_precedence synthesis."""
    args, json_mode, code = parse_args_json_aware(build_parser(), argv)
    if args is None:
        return code

    target_N_ord: list[int] | str | int
    vocab_err = False
    try:
        if "," in args.n_ord:
            lo, hi = args.n_ord.split(",", 1)
            target_N_ord = [int(lo), int(hi)]
        elif args.n_ord.startswith(">"):
            target_N_ord = args.n_ord
        else:
            target_N_ord = int(args.n_ord)

        sat_spec, unsat_spec = synthesize_pair(
            target_n=args.n,
            target_N_ord=target_N_ord,
            budget=args.budget,
            seed=args.seed,
        )
        if args.vocab:
            vocab_err = True
            vocab_names = _load_vocab(args.vocab)
            name_map = build_vocab_name_map(sat_spec, vocab_names)
            sat_spec = _apply_vocab(sat_spec, vocab_names, name_map=name_map)
            unsat_spec = _apply_vocab(unsat_spec, vocab_names, name_map=name_map)
            vocab_err = False

        stem = f"n{args.n}_nord{args.n_ord.replace(',', '-')}"
        if args.vocab:
            stem = f"{stem}_{args.vocab}"

        sat_path, unsat_path = _prepare_output_paths(stem, args.output)
        sat_spec["twin_path"] = unsat_path.name
        unsat_spec["twin_path"] = sat_path.name
        sat_path.write_text(json.dumps(sat_spec, indent=2, ensure_ascii=True))
        unsat_path.write_text(json.dumps(unsat_spec, indent=2, ensure_ascii=True))
    except (RuntimeError, ValueError, TypeError, OSError) as exc:
        if json_mode:
            return emit_synthesis_error(exc)
        if (isinstance(exc, OSError) and not isinstance(exc, TimeoutError)) or (
            vocab_err and isinstance(exc, ValueError)
        ):
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        raise

    if json_mode:
        emit_json(
            {
                "ok": True,
                "theory": "step_precedence",
                "output_path": str(sat_path),
                "unsat_output_path": str(unsat_path),
                "spec": sat_spec,
            }
        )
    else:
        print(json.dumps(sat_spec, indent=2, ensure_ascii=True))
        print(f"\n  -> {sat_path}", file=sys.stderr)
        print(f"\n  -> {unsat_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
