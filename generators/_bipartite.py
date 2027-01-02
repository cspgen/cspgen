"""Shared seeded graph construction and partition-neutral presentation."""

import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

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


def _skewed_weights(names: Sequence[str], rng: random.Random) -> dict[str, float]:
    """Give each name a sampling weight, from equal (exponent 0) to a few dominant ones."""
    exponent = rng.uniform(0.0, 3.0)
    return {v: rng.random() ** exponent + 0.05 for v in names}


def _weighted_order(
    pairs: Sequence[tuple[str, str]], weight: dict[str, float], rng: random.Random
) -> list[tuple[str, str]]:
    """Order pairs by weighted sampling without replacement."""
    keyed = [(rng.random() ** (1.0 / (weight[u] * weight[v])), u, v) for u, v in pairs]
    return [(u, v) for _, u, v in sorted(keyed, reverse=True)]


def _is_connected(neighbors: dict[str, set[str]]) -> bool:
    start = next(iter(neighbors))
    seen = {start}
    stack = [start]
    while stack:
        for v in neighbors[stack.pop()]:
            if v not in seen:
                seen.add(v)
                stack.append(v)
    return len(seen) == len(neighbors)


@dataclass
class SizedCoverGraph:
    """A planted cover (lc + rc), its independent sides (ri, li) and the edges.

    lc and li form one partition, rc and ri the other. edges[:n_fixed] holds one
    cover-to-independent edge per cover vertex, then the planted bridges.
    """

    lc: list[str]
    rc: list[str]
    ri: list[str]
    li: list[str]
    edges: list[tuple[str, str]]
    n_fixed: int

    @property
    def nodes(self) -> list[str]:
        return self.lc + self.rc + self.ri + self.li

    def allowed_edges(self) -> list[tuple[str, str]]:
        """Every cross-partition edge that meets the cover, cover endpoint first."""
        return [(u, v) for u in self.lc for v in self.ri + self.rc] + [
            (u, v) for u in self.rc for v in self.li
        ]

    def degrees(self) -> list[int]:
        count = Counter(v for edge in self.edges for v in edge)
        return sorted(count[v] for v in self.nodes)


def match_degrees(
    graph: SizedCoverGraph,
    target: Sequence[int],
    min_degree: int,
    rng: random.Random,
    steps: int = 1000,
) -> None:
    """Move unplanted edges so that the degree sequence approaches `target`.

    The planted edges, connectivity, the edge count and min_degree are preserved. The
    result can fall short of `target` when no graph with this cover attains it.
    """
    edges, n_fixed = graph.edges, graph.n_fixed
    allowed = graph.allowed_edges()
    neighbors: dict[str, set[str]] = {v: set() for v in graph.nodes}
    for u, v in edges:
        neighbors[u].add(v)
        neighbors[v].add(u)

    ordered_target = sorted(target)

    def distance() -> int:
        degrees = sorted(map(len, neighbors.values()))
        return sum(abs(d - t) for d, t in zip(degrees, ordered_target, strict=True))

    def add(u: str, v: str) -> None:
        neighbors[u].add(v)
        neighbors[v].add(u)

    def drop(u: str, v: str) -> None:
        neighbors[u].remove(v)
        neighbors[v].remove(u)

    if n_fixed >= len(edges):
        return
    best = distance()
    for _ in range(steps):
        if best == 0:
            return
        i = rng.randrange(n_fixed, len(edges))
        old, new = edges[i], rng.choice(allowed)
        if new[1] in neighbors[new[0]]:
            continue
        drop(*old)
        add(*new)
        edges[i] = new
        if min(len(neighbors[v]) for v in old) >= max(1, min_degree):
            score = distance()
            if score <= best and _is_connected(neighbors):
                best = score
                continue
        edges[i] = old
        drop(*new)
        add(*old)


def _sized_cover_split(
    cover_size: int,
    n_vertices: int,
    surplus: int,
    bridges: int,
    min_degree: int,
    matched: bool,
) -> tuple[int, int, int]:
    """Return the fewest cover vertices per side, and the fewest and spare outside it."""
    half = max(1, min_degree, bridges)
    least = cover_size + 2 * surplus if matched else 2 * max(1, min_degree)
    spare = n_vertices - cover_size - least
    if cover_size < 2 * half or spare < 0:
        raise ValueError(
            f"no graph with cover_size={cover_size}, n_vertices={n_vertices}, "
            f"surplus={surplus}, bridges={bridges}, min_degree={min_degree}"
        )
    return half, least, spare


def max_sized_cover_edges(
    cover_size: int,
    n_vertices: int,
    *,
    surplus: int,
    bridges: int,
    min_degree: int,
    matched: bool = True,
) -> int:
    """Return the most edges sized_cover_graph can give any graph of this size."""
    half, least, spare = _sized_cover_split(
        cover_size, n_vertices, surplus, bridges, min_degree, matched
    )
    outside = n_vertices - cover_size
    most = 0
    for a in range(half, cover_size - half + 1):
        b = cover_size - a
        # The count is linear in the vertices opposite `a`, so it peaks at either extreme.
        for extra in (0, spare):
            n_right = extra + (a + surplus if matched else least // 2)
            most = max(most, a * (n_right + b) + b * (outside - n_right))
    return most


def min_sized_cover_edges(
    cover_size: int,
    n_vertices: int,
    *,
    bridges: int,
    min_degree: int,
) -> int:
    """Return a lower bound on the edges sized_cover_graph needs for this size."""
    outside = n_vertices - cover_size
    return max(
        n_vertices - 1,
        max(1, min_degree) * outside + bridges,
        (min_degree * n_vertices + 1) // 2,
    )


def sized_cover_graph(
    cover_size: int,
    n_vertices: int,
    n_edges: int,
    *,
    surplus: int,
    bridges: int,
    min_degree: int,
    rng: random.Random,
    matched: bool = True,
) -> SizedCoverGraph | None:
    """Plant a mixed-side cover in a connected graph of exactly the requested size.

    Unlike split_cover_graph, the vertex and edge counts are inputs, so a caller can
    draw them independently of the optimum. Returns None when this draw cannot meet
    n_edges.

    Every edge meets the cover. With matched=True each cover vertex also has its own
    independent partner, so cover_size is the minimum vertex cover, and each partition
    has at least cover_size + surplus vertices. With matched=False, for weighted
    puzzles, cover vertices can share a partner. At least `bridges` disjoint edges join
    two cover vertices, which keeps a greedy matching (Gate 4) below cover_size.
    """
    half, least, spare = _sized_cover_split(
        cover_size, n_vertices, surplus, bridges, min_degree, matched
    )
    a = rng.randint(half, cover_size - half)
    b = cover_size - a
    extra_right = rng.randint(0, spare)
    n_right = extra_right + (a + surplus if matched else least // 2)
    lc = [f"lc{i}" for i in range(a)]
    rc = [f"rc{i}" for i in range(b)]
    ri = [f"ri{i}" for i in range(n_right)]
    li = [f"li{i}" for i in range(n_vertices - cover_size - n_right)]
    weight = {**_skewed_weights(lc + rc, rng), **_skewed_weights(ri + li, rng)}

    edges = [(u, ri[i % len(ri)]) for i, u in enumerate(lc)]
    edges += [(u, li[i % len(li)]) for i, u in enumerate(rc)]
    n_bridges = rng.randint(bridges, min(a, b))
    edges += zip(rng.sample(lc, n_bridges), rng.sample(rc, n_bridges), strict=True)
    graph = SizedCoverGraph(lc, rc, ri, li, edges, cover_size + bridges)
    for cover, free in ((lc, ri[a:]), (rc, li[b:])):
        edges += [(rng.choices(cover, [weight[u] for u in cover])[0], v) for v in free]

    allowed = graph.allowed_edges()
    component = {v: v for v in graph.nodes}

    def find(v: str) -> str:
        while component[v] != v:
            v = component[v]
        return v

    for u, v in edges:
        component[find(u)] = find(v)
    for u, v in _weighted_order(allowed, weight, rng):
        if find(u) != find(v):
            component[find(u)] = find(v)
            edges.append((u, v))

    present = set(edges)
    degree = Counter(v for edge in edges for v in edge)

    def add_edges(options: Sequence[tuple[str, str]], count: int) -> None:
        for u, v in _weighted_order(options, weight, rng)[:count]:
            present.add((u, v))
            edges.append((u, v))
            degree[u] += 1
            degree[v] += 1

    for w in ri + li + lc + rc:
        if degree[w] < min_degree:
            add_edges(
                [e for e in allowed if w in e and e not in present],
                min_degree - degree[w],
            )
    options = [e for e in allowed if e not in present]
    if not 0 <= n_edges - len(edges) <= len(options):
        return None
    add_edges(options, n_edges - len(edges))
    return graph
