"""Shared seeded graph construction and partition-neutral presentation."""

import random
from collections.abc import Sequence

import networkx as nx


def resolve_min_degree(min_degree: int, frontier: bool) -> int:
    """Frontier always excludes degree-zero, degree-one and degree-two vertices."""
    if isinstance(min_degree, bool) or not isinstance(min_degree, int):
        raise TypeError("min_degree must be an int, not bool")
    if min_degree < 0:
        raise ValueError("min_degree must be >= 0")
    if not isinstance(frontier, bool):
        raise TypeError("frontier must be a bool")
    return max(3, min_degree) if frontier else min_degree


def neutralize(
    vertices: Sequence[str], edges: Sequence[Sequence[str]], rng: random.Random
) -> tuple[list[str], list[list[str]], dict[str, str]]:
    """Relabel all vertices and shuffle both edge order and endpoint orientation."""
    names = [f"v{i}" for i in range(len(vertices))]
    rng.shuffle(names)
    mapping = dict(zip(vertices, names, strict=True))
    new_edges = [
        [mapping[v], mapping[u]] if rng.random() < 0.5 else [mapping[u], mapping[v]]
        for u, v in edges
    ]
    rng.shuffle(new_edges)
    rng.shuffle(names)
    return names, new_edges, mapping


def ensure_min_degree(
    left: list[str],
    right: list[str],
    edges: list[tuple[str, str]],
    min_degree: int,
    rng: random.Random,
) -> None:
    """Add only distinct cross-edges, preserving every existing edge."""
    if min_degree > min(len(left), len(right)):
        raise ValueError("min_degree exceeds the smaller allowable partition")
    neighbors: dict[str, set[str]] = {v: set() for v in left + right}
    for u, v in edges:
        neighbors[u].add(v)
        neighbors[v].add(u)
    for side, other in ((left, right), (right, left)):
        for u in side:
            missing = min_degree - len(neighbors[u])
            if missing <= 0:
                continue
            available = [v for v in other if v not in neighbors[u]]
            for v in rng.sample(available, missing):
                edges.append((u, v) if side is left else (v, u))
                neighbors[u].add(v)
                neighbors[v].add(u)


def _populate_split_half(
    cover: list[str],
    indep: list[str],
    unique_cover: bool,
    min_degree: int,
    rng: random.Random,
) -> list[tuple[str, str]]:
    """Build a matching (or strict Hall surplus) plus sparse cross edges."""
    edges = [(u, indep[i]) for i, u in enumerate(cover)]
    if unique_cover:
        edges.extend((u, indep[i + 1]) for i, u in enumerate(cover))
    for v in indep[len(cover) + int(unique_cover) :]:
        edges.append((rng.choice(cover), v))
    existing = set(edges)
    for u in cover:
        for v in indep:
            if (u, v) not in existing and rng.random() < 0.25:
                edges.append((u, v))
    if min_degree:
        ensure_min_degree(cover, indep, edges, min_degree, rng)
    return edges


def split_cover_graph(
    tau: int, margin: int, unique_cover: bool, min_degree: int, rng: random.Random
) -> tuple[list[str], list[tuple[str, str]], list[tuple[str, str]]]:
    """Return nodes, edges and a matching saturating a planted mixed-side cover.

    Every edge meets the planted cover (the first endpoint of each matched
    pair); adding edges inside these two halves cannot raise the optimum.
    The extra independent vertices give both partitions strict surplus.
    """
    a = tau // 2
    b = tau - a
    extra_left = extra_right = margin
    if min_degree:
        # Vary the split and partition sizes for denser challenges.
        a = rng.randint(min_degree, tau - min_degree)
        b = tau - a
        extra_left += rng.randint(0, 2)
        extra_right += rng.randint(0, 2)
    lc = [f"lc{i}" for i in range(a)]
    rc = [f"rc{i}" for i in range(b)]
    ri = [f"ri{i}" for i in range(a + extra_right)]
    li = [f"li{i}" for i in range(b + extra_left)]
    edges = _populate_split_half(lc, ri, unique_cover, min_degree, rng)
    edges += _populate_split_half(rc, li, unique_cover, min_degree, rng)
    bridge_left, bridge_right = lc[:], rc[:]
    if min_degree:
        rng.shuffle(bridge_left)
        rng.shuffle(bridge_right)
    edges.extend(zip(bridge_left, bridge_right, strict=False))
    if len(rc) > len(lc):
        edges.extend((bridge_left[0], v) for v in bridge_right[len(lc) :])
    elif len(lc) > len(rc):
        edges.extend((u, bridge_right[0]) for u in bridge_left[len(rc) :])
    if min_degree:
        existing = set(edges)
        edges.extend(
            (u, v) for u in lc for v in rc
            if (u, v) not in existing and rng.random() < 0.25
        )
    # Every component contains a cover vertex. Join components through
    # cover-to-cover cross edges: no new uncovered edge can raise tau.
    graph = nx.Graph()
    graph.add_nodes_from(lc + rc + ri + li)
    graph.add_edges_from(edges)
    components = list(nx.connected_components(graph))
    root = next(c for c in components if lc[0] in c)
    root_right = [v for v in rc if v in root]
    for component in components:
        if component is root:
            continue
        left_cover = [v for v in lc if v in component]
        if left_cover:
            edges.append((rng.choice(left_cover), rng.choice(root_right)))
        else:
            edges.append((lc[0], rng.choice([v for v in rc if v in component])))
    matching = list(zip(lc, ri, strict=False)) + list(zip(rc, li, strict=False))
    return lc + rc + ri + li, edges, matching
