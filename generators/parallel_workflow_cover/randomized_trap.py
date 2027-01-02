"""Randomized greedy-trap DAGs whose size and shape do not give away their width.

The planted traps in backward_synthesizer.py route every chain through one entry and one
exit task, so the largest degree and the widest level both equal the DAG's width. Comparing
them with the worker budget settles SAT or UNSAT without any reasoning. This module keeps
the trap (peeling longest chains needs at least min_gap workers too many) but rewires the
DAG at random until its counts match targets that are drawn independently of the width.

A DAG on n tasks is a list of n bitmasks over task positions. Every dependency points to a
higher position, so positions are always a valid task order. `covers[i]` holds the direct
successors of i (transitively reduced) and `after[i]` all successors of i.
"""

import math
import random
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

import networkx as nx

_STEPS = 2500
_MIN_STEPS = 200
_RESTARTS = 3
_RESHUFFLE_EVERY = 40
_GOOD_ENOUGH = 1.0


@lru_cache(maxsize=1 << 15)
def _bits(mask: int) -> tuple[int, ...]:
    """Return the positions of the set bits, lowest first (cached: masks recur a lot)."""
    positions = []
    while mask:
        low = mask & -mask
        positions.append(low.bit_length() - 1)
        mask ^= low
    return tuple(positions)


def _close(covers: list[int]) -> list[int]:
    after = [0] * len(covers)
    for i in range(len(covers) - 1, -1, -1):
        mask = covers[i]
        for j in _bits(covers[i]):
            mask |= after[j]
        after[i] = mask
    return after


def _reduce(after: list[int]) -> list[int]:
    covers = []
    for mask in after:
        implied = 0
        for j in _bits(mask):
            implied |= after[j]
        covers.append(mask & ~implied)
    return covers


def _width(after: list[int]) -> int:
    """Return the largest antichain: n minus a maximum matching (Dilworth)."""
    matched_to = [-1] * len(after)
    seen = 0

    def augment(i: int) -> bool:
        nonlocal seen
        while free := after[i] & ~seen:
            low = free & -free
            seen |= low
            j = low.bit_length() - 1
            if matched_to[j] < 0 or augment(matched_to[j]):
                matched_to[j] = i
                return True
        return False

    size = 0
    for i in range(len(after) - 1, -1, -1):
        seen = 0
        size += augment(i)
    return len(after) - size


def _greedy_chains(after: list[int], prefer_high: bool) -> int:
    """Count chains when a longest remaining chain is peeled off until no task is left."""
    n = len(after)
    remaining = (1 << n) - 1
    chains = 0
    while remaining:
        length, successor = [0] * n, [-1] * n
        best, best_length = -1, 0
        for i in range(n - 1, -1, -1):
            if not remaining >> i & 1:
                continue
            for j in _bits(after[i] & remaining):
                if length[j] > length[i] or (prefer_high and length[j] == length[i]):
                    length[i], successor[i] = length[j], j
            length[i] += 1
            if length[i] > best_length or (not prefer_high and length[i] == best_length):
                best, best_length = i, length[i]
        if best_length == 1:
            return chains + remaining.bit_count()
        while best >= 0:
            remaining &= ~(1 << best)
            best = successor[best]
        chains += 1
    return chains


def _is_trap(after: list[int], width: int, min_gap: int) -> bool:
    """Check the width, and that greedy peeling fails under two opposite tie-breaks."""
    return _width(after) == width and all(
        _greedy_chains(after, prefer_high) >= width + min_gap for prefer_high in (False, True)
    )


def _reposition(covers: list[int], rng: random.Random) -> list[int]:
    """Renumber tasks along a random topological order."""
    waiting = [0] * len(covers)
    for mask in covers:
        for j in _bits(mask):
            waiting[j] += 1
    ready = [i for i, count in enumerate(waiting) if not count]
    position = [0] * len(covers)
    for pos in range(len(covers)):
        i = ready.pop(rng.randrange(len(ready)))
        position[i] = pos
        for j in _bits(covers[i]):
            waiting[j] -= 1
            if not waiting[j]:
                ready.append(j)
    renumbered = [0] * len(covers)
    for i, mask in enumerate(covers):
        for j in _bits(mask):
            renumbered[position[i]] |= 1 << position[j]
    return renumbered


@dataclass(frozen=True)
class _Targets:
    """Counts a solver can read off the prompt, drawn without looking at the width."""

    edges: int
    sources: int
    sinks: int
    widest_level: int
    height: int
    degree: int

    @classmethod
    def draw(cls, n: int, rng: random.Random) -> "_Targets":
        return cls(
            edges=rng.randint(n + 3, int(1.45 * n) + 1),
            sources=rng.randint(1, 3),
            sinks=rng.randint(1, 3),
            widest_level=rng.randint(4, 5),
            height=rng.randint(n // 3 + 1, n // 3 + 3),
            degree=rng.randint(3, 5),
        )

    def distance(self, covers: list[int], width: int, max_ends: int) -> float:
        """Weighted distance to the targets, each capped at what this width allows."""
        n = len(covers)
        indegree, depth, height = [0] * n, [1] * n, [1] * n
        for i, mask in enumerate(covers):
            for j in _bits(mask):
                indegree[j] += 1
                depth[j] = max(depth[j], depth[i] + 1)
        for i in range(n - 1, -1, -1):
            height[i] += max((height[j] for j in _bits(covers[i])), default=0)
        sources, sinks = indegree.count(0), covers.count(0)
        widest = max(*Counter(depth).values(), *Counter(height).values())
        degree = max(max(indegree), max(mask.bit_count() for mask in covers))
        return (
            0.4 * max(0, abs(sum(indegree) - self.edges) - 1)
            + 0.7 * abs(sources - min(self.sources, max_ends))
            + 0.7 * abs(sinks - min(self.sinks, max_ends))
            + 0.7 * abs(widest - min(self.widest_level, width))
            + 0.5 * max(0, abs(max(depth) - self.height) - 1)
            + 0.5 * abs(degree - min(self.degree, width))
            + 2.0 * max(0, max(sources, sinks) - max_ends)
        )


def _propose(covers: list[int], targets: _Targets, rng: random.Random) -> list[int]:
    """Drop a dependency, add one, or both; some additions remove a spare source or sink."""
    n = len(covers)
    proposal = covers[:]
    roll = rng.random()
    if roll < 0.7:
        i, j = rng.choice([(i, j) for i, mask in enumerate(covers) for j in _bits(mask)])
        proposal[i] &= ~(1 << j)
    if roll > 0.3:
        i, j = sorted(rng.sample(range(n), 2))
        kind = rng.random()
        if kind < 0.2:
            has_predecessor = 0
            for mask in covers:
                has_predecessor |= mask
            sources = [v for v in range(1, n) if not has_predecessor >> v & 1]
            if len(sources) >= targets.sources:
                j = rng.choice(sources)
                i = rng.randrange(j)
        elif kind < 0.4:
            sinks = [v for v in range(n - 1) if not covers[v]]
            if len(sinks) >= targets.sinks:
                i = rng.choice(sinks)
                j = rng.randrange(i + 1, n)
        proposal[i] |= 1 << j
    return proposal


def _walk(
    covers: list[int],
    width: int,
    min_gap: int,
    max_ends: int,
    targets: _Targets,
    rng: random.Random,
) -> tuple[float, list[int]]:
    """Simulated annealing over traps of the given width; returns (distance, covers)."""
    after = _close(covers)
    distance = targets.distance(covers, width, max_ends)
    best: tuple[float, list[int]] | None = None
    for step in range(_STEPS):
        if step >= _MIN_STEPS:
            if best is None or distance < best[0]:
                best = (distance, covers)
            if best[0] == 0:
                break
        if step % _RESHUFFLE_EVERY == 0:
            covers = _reposition(covers, rng)
            after = _close(covers)
        new_after = _close(_propose(covers, targets, rng))
        if new_after == after:
            continue
        new_covers = _reduce(new_after)
        new_distance = targets.distance(new_covers, width, max_ends)
        temperature = max(0.1, 1 - step / _STEPS)
        if rng.random() >= math.exp(min(0.0, (distance - new_distance) / temperature)):
            continue
        if _is_trap(new_after, width, min_gap):
            covers, after, distance = new_covers, new_after, new_distance
            if step >= _MIN_STEPS and (best is None or distance < best[0]):
                best = (distance, covers)
    return best if best is not None else (distance, covers)


def randomize_trap(
    trap: nx.DiGraph, width: int, min_gap: int, max_ends: int, rng: random.Random
) -> list[tuple[int, int]]:
    """Return the dependencies of a random trap DAG on tasks 0..n-1 with the same width.

    trap must have the given width and must cost greedy peeling min_gap extra chains; both
    stay true. max_ends is a strong preference for the largest number of sources or sinks
    (Gate 4b); the caller still has to run the gates.
    """
    position = {v: i for i, v in enumerate(nx.lexicographical_topological_sort(trap, key=str))}
    covers = [0] * len(position)
    for u, v in trap.edges():
        covers[position[u]] |= 1 << position[v]
    covers = _reduce(_close(covers))
    targets = _Targets.draw(len(covers), rng)
    best = _walk(covers, width, min_gap, max_ends, targets, rng)
    for _ in range(_RESTARTS - 1):
        if best[0] <= _GOOD_ENOUGH:
            break
        best = min(best, _walk(covers, width, min_gap, max_ends, targets, rng))
    return [(i, j) for i, mask in enumerate(best[1]) for j in _bits(mask)]
