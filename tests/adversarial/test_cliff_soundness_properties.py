"""
R4 [internal-invariants] / R7 [boundary-validation] / R12 [audit-searchability] -
Seeded randomized cliff-soundness property tests for all 5 scalar-bounded theories
in the Core Suite.

For each scalar-bounded theory, samples >= 64 diverse seeded graphs/DAGs
(connected, disconnected, isolated vertices, edgeless, non-dyadic float weights
for weighted_exclusion, deadlocked stars and split-covers for pair_exclusion)
and verifies:
  1. SAT-soundness at the upper trivial cliff (U_triv, with documented ULP
     tolerance only on non-dyadic float weights in weighted_exclusion).
  2. UNSAT-soundness strictly below the lower trivial cliff (L_triv) whenever
     L_triv > domain_min.
  3. Universal ordering L_triv <= theta <= U_triv (and L_triv <= tau <= alcuin
     <= U_triv for pair_exclusion).
  4. Strict interior Gate 4 [nontriviality-cliff] pass via run_gates(..., check_nontriviality=True).
  5. Edgeless cliff contracts for weighted_exclusion and bipartite_vertex_cover.
"""

from __future__ import annotations

import random
from typing import Any

import networkx as nx
import pytest

from generators.parallel_workflow_cover.backward_synthesizer import (
    _build_multi_chain_trap_dag,
)
from theories.bipartite_vertex_cover.solver import BipartiteVertexCoverTheory
from theories.critical_path_scheduling.solver import CriticalPathTheory
from theories.pair_exclusion.solver import PairExclusionTheory
from theories.parallel_workflow_cover.solver import ParallelWorkflowCoverTheory
from theories.weighted_exclusion.solver import WeightedExclusionTheory
from verifiers.gates import run_gates

_EXACT_WEIGHTS: tuple[float, ...] = (
    1,
    2,
    3,
    4,
    5,
    7,
    10,
    0.25,
    0.5,
    0.75,
    1.5,
    2.25,
    4.5,
)

_NONDYADIC_WEIGHTS: tuple[float, ...] = (
    0.05,
    0.1,
    0.2,
    0.3,
    0.7,
    1.1,
    1.3,
    1.7,
    2.3,
    3.7,
    10.1,
    100.3,
)


# ---------------------------------------------------------------------------
# Shared graph topology helpers
# ---------------------------------------------------------------------------


def _classify_dag_topology(
    entities: list[str],
    dependencies: list[list[str]],
) -> str:
    if not dependencies:
        return "edgeless"
    graph = nx.DiGraph()
    graph.add_nodes_from(entities)
    graph.add_edges_from((u, v) for u, v in dependencies)
    if any(graph.degree(node) == 0 for node in graph.nodes()):
        return "isolated"
    if nx.is_weakly_connected(graph):
        return "connected"
    return "disconnected"


def _classify_bipartite_topology(
    vertices: list[str],
    edges: list[list[str]],
) -> str:
    if not edges:
        return "edgeless"
    graph = nx.Graph()
    graph.add_nodes_from(vertices)
    graph.add_edges_from((u, v) for u, v in edges)
    if any(graph.degree(node) == 0 for node in graph.nodes()):
        return "isolated"
    if nx.is_connected(graph):
        return "connected"
    return "disconnected"


def _ensure_dag_connected(
    graph: nx.DiGraph,
    order: list[str],
    rng: random.Random,
) -> None:
    if len(order) < 2:
        return
    rank = {node: idx for idx, node in enumerate(order)}
    while not nx.is_weakly_connected(graph):
        comps = [sorted(comp, key=lambda n: rank[n]) for comp in nx.weakly_connected_components(graph)]
        comps.sort(key=lambda c: rank[c[0]])
        u = rng.choice(comps[0])
        later = [v for v in comps[1] if rank[v] > rank[u]]
        if later:
            graph.add_edge(u, rng.choice(later))
        else:
            v = rng.choice(comps[1])
            graph.add_edge(v, u)


def _sample_dag_edges(
    nodes: list[str],
    prob: float,
    rng: random.Random,
    *,
    force_connected: bool = False,
) -> list[list[str]]:
    order = list(nodes)
    rng.shuffle(order)
    graph = nx.DiGraph()
    graph.add_nodes_from(order)
    for i in range(len(order)):
        for j in range(i + 1, len(order)):
            if rng.random() < prob:
                graph.add_edge(order[i], order[j])
    if force_connected:
        _ensure_dag_connected(graph, order, rng)
    return sorted([u, v] for u, v in graph.edges())


def _sample_layered_dag_edges(
    layer_sizes: list[int],
    prob: float,
    rng: random.Random,
) -> tuple[list[str], list[list[str]]]:
    layers: list[list[str]] = []
    entities: list[str] = []
    counter = 0
    for size in layer_sizes:
        layer = [f"node_{counter + idx}" for idx in range(size)]
        counter += size
        layers.append(layer)
        entities.extend(layer)

    graph = nx.DiGraph()
    graph.add_nodes_from(entities)
    for idx in range(len(layers) - 1):
        curr = layers[idx]
        nxt = layers[idx + 1]
        for u in curr:
            graph.add_edge(u, rng.choice(nxt))
        for v in nxt:
            if graph.in_degree(v) == 0:
                graph.add_edge(rng.choice(curr), v)
        for j in range(idx + 1, len(layers)):
            for u in curr:
                for v in layers[j]:
                    if rng.random() < prob:
                        graph.add_edge(u, v)
    return entities, sorted([u, v] for u, v in graph.edges())


def _sample_bipartite_edges(
    left_nodes: list[str],
    right_nodes: list[str],
    prob: float,
    rng: random.Random,
    *,
    force_connected: bool = True,
) -> list[list[str]]:
    graph = nx.Graph()
    graph.add_nodes_from(left_nodes)
    graph.add_nodes_from(right_nodes)
    for u in left_nodes:
        for v in right_nodes:
            if rng.random() < prob:
                graph.add_edge(u, v)
    if graph.number_of_edges() == 0 and left_nodes and right_nodes:
        graph.add_edge(rng.choice(left_nodes), rng.choice(right_nodes))
    if force_connected and left_nodes and right_nodes:
        for u in left_nodes:
            if graph.degree(u) == 0:
                graph.add_edge(u, rng.choice(right_nodes))
        for v in right_nodes:
            if graph.degree(v) == 0:
                graph.add_edge(rng.choice(left_nodes), v)
        while not nx.is_connected(graph):
            comps = list(nx.connected_components(graph))
            c0_left = [n for n in comps[0] if n in left_nodes]
            c0_right = [n for n in comps[0] if n in right_nodes]
            c1_left = [n for n in comps[1] if n in left_nodes]
            c1_right = [n for n in comps[1] if n in right_nodes]
            if c0_left and c1_right:
                graph.add_edge(rng.choice(c0_left), rng.choice(c1_right))
            elif c0_right and c1_left:
                graph.add_edge(rng.choice(c1_left), rng.choice(c0_right))
            else:
                break
    return sorted([u, v] for u, v in graph.edges())


# ---------------------------------------------------------------------------
# 1. critical_path_scheduling (T2.2a)
# ---------------------------------------------------------------------------


def _make_critical_path_spec(
    entities: list[str],
    dependencies: list[list[str]],
    durations: dict[str, int],
    deadline: int = 1,
) -> dict[str, Any]:
    return {
        "theory": "critical_path_scheduling",
        "entities": entities,
        "dependencies": dependencies,
        "durations": durations,
        "deadline": deadline,
    }


def _sample_critical_path_durations(
    entities: list[str],
    rng: random.Random,
    *,
    all_ones: bool,
) -> dict[str, int]:
    if all_ones:
        return {node: 1 for node in entities}
    durations = {node: rng.randint(1, 20) for node in entities}
    if len(entities) >= 1 and max(durations.values()) == 1:
        durations[entities[0]] = rng.randint(2, 20)
    return durations


def _sample_critical_path_scheduling_specs() -> list[dict[str, Any]]:
    rng = random.Random(202601)
    specs: list[dict[str, Any]] = []

    # Single-vertex DAGs (|V| = 1)
    specs.append(_make_critical_path_spec(["node_0"], [], {"node_0": 1}))
    specs.append(_make_critical_path_spec(["node_0"], [], {"node_0": 7}))

    # Edgeless DAGs (|V| in 2..6)
    for idx in range(6):
        n_nodes = rng.randint(2, 6)
        entities = [f"node_{k}" for k in range(n_nodes)]
        durs = _sample_critical_path_durations(entities, rng, all_ones=(idx < 2))
        specs.append(_make_critical_path_spec(entities, [], durs))

    # Pure chains (|V| in 3..9)
    for idx in range(6):
        n_nodes = rng.randint(3, 9)
        entities = [f"node_{k}" for k in range(n_nodes)]
        deps = [[entities[k], entities[k + 1]] for k in range(n_nodes - 1)]
        durs = _sample_critical_path_durations(entities, rng, all_ones=(idx < 2))
        specs.append(_make_critical_path_spec(entities, deps, durs))

    # Layered multi-branch DAGs
    for idx in range(12):
        n_layers = rng.randint(3, 5)
        layer_sizes = [rng.randint(2, 4) for _ in range(n_layers)]
        entities, deps = _sample_layered_dag_edges(layer_sizes, 0.25, rng)
        durs = _sample_critical_path_durations(entities, rng, all_ones=(idx < 2))
        specs.append(_make_critical_path_spec(entities, deps, durs))

    # Connected random DAGs across sparse, medium, dense
    for prob in (0.2, 0.45, 0.8):
        for idx in range(8):
            n_nodes = rng.randint(4, 12)
            entities = [f"node_{k}" for k in range(n_nodes)]
            deps = _sample_dag_edges(entities, prob, rng, force_connected=True)
            durs = _sample_critical_path_durations(entities, rng, all_ones=(idx == 0))
            specs.append(_make_critical_path_spec(entities, deps, durs))

    # Disconnected 2-3 component DAGs
    for idx in range(10):
        n_comps = 2 if idx < 6 else 3
        entities = []
        deps = []
        offset = 0
        for _ in range(n_comps):
            comp_size = rng.randint(2, 4)
            comp_nodes = [f"node_{offset + k}" for k in range(comp_size)]
            offset += comp_size
            entities.extend(comp_nodes)
            deps.extend(_sample_dag_edges(comp_nodes, 0.45, rng, force_connected=True))
        durs = _sample_critical_path_durations(entities, rng, all_ones=(idx == 0))
        specs.append(_make_critical_path_spec(entities, deps, durs))

    # DAGs with explicit isolated vertices
    for idx in range(8):
        core_size = rng.randint(3, 8)
        iso_count = rng.randint(1, 3)
        core_nodes = [f"node_{k}" for k in range(core_size)]
        iso_nodes = [f"iso_{k}" for k in range(iso_count)]
        deps = _sample_dag_edges(core_nodes, 0.4, rng, force_connected=True)
        entities = core_nodes + iso_nodes
        durs = _sample_critical_path_durations(entities, rng, all_ones=(idx == 0))
        specs.append(_make_critical_path_spec(entities, deps, durs))

    return specs


def test_critical_path_scheduling_cliff_soundness_properties() -> None:
    theory = CriticalPathTheory()
    specs = _sample_critical_path_scheduling_specs()

    below_checked = 0
    at_domain_min = 0
    gate4_checked = 0
    topo_counts = {"connected": 0, "disconnected": 0, "isolated": 0, "edgeless": 0}

    for spec in specs:
        topo = _classify_dag_topology(spec["entities"], spec["dependencies"])
        topo_counts[topo] += 1

        u_triv = theory.trivial_sat_bound(spec)
        l_triv = theory.trivial_unsat_bound(spec)

        res_u = theory.solve({**spec, "deadline": u_triv})
        assert res_u.sat is True
        theta = theory.target_threshold("deadline")
        assert l_triv <= theta <= u_triv

        if l_triv > 1:
            assert theory.solve({**spec, "deadline": l_triv - 1}).sat is False
            below_checked += 1
        else:
            assert l_triv == 1
            at_domain_min += 1

        if l_triv < theta < u_triv:
            sat_spec = {**spec, "deadline": theta}
            unsat_spec = {**spec, "deadline": theta - 1}
            gate_res = run_gates(
                sat_spec,
                theory.solve(sat_spec),
                theory.solve(unsat_spec),
                check_nontriviality=True,
                twin_spec=unsat_spec,
            )
            assert gate_res.passed is True, gate_res.signal
            gate4_checked += 1

    assert len(specs) >= 60
    assert below_checked >= 45
    assert at_domain_min >= 4
    assert gate4_checked >= 15
    assert all(count > 0 for count in topo_counts.values())


# ---------------------------------------------------------------------------
# 2. weighted_exclusion (T1.2b)
# ---------------------------------------------------------------------------


def _make_weighted_exclusion_spec(
    entities: list[str],
    conflicts: list[list[str]],
    weights: dict[str, float],
    budget: float = 0.0,
) -> dict[str, Any]:
    return {
        "theory": "weighted_exclusion",
        "entities": entities,
        "conflicts": conflicts,
        "weights": weights,
        "budget": budget,
    }


def _build_weighted_split_cover(
    n_bridges: int,
    bridge_weight: float,
    leaf_weight: float,
) -> tuple[list[str], list[list[str]], dict[str, float]]:
    entities: list[str] = []
    conflicts: list[list[str]] = []
    weights: dict[str, float] = {}
    for idx in range(n_bridges):
        a_node = f"a_{idx}"
        b_node = f"b_{idx}"
        c_node = f"c_{idx}"
        entities.extend([a_node, b_node, c_node])
        conflicts.extend([[a_node, b_node], [b_node, c_node]])
        weights[a_node] = leaf_weight
        weights[b_node] = bridge_weight
        weights[c_node] = leaf_weight
    for idx in range(n_bridges - 1):
        conflicts.append([f"b_{idx}", f"b_{idx + 1}"])
    return entities, conflicts, weights


def _sample_weighted_family(
    pool: tuple[float, ...],
    is_exact: bool,
    rng: random.Random,
) -> list[tuple[dict[str, Any], bool, str]]:
    items: list[tuple[dict[str, Any], bool, str]] = []

    # 1. Connected random bipartite graphs (sparse, medium, dense, complete)
    for prob in (0.25, 0.5, 0.8, 1.0):
        for _ in range(3):
            n_left = rng.randint(2, 5)
            n_right = rng.randint(2, 5)
            left = [f"left_{i}" for i in range(n_left)]
            right = [f"right_{j}" for j in range(n_right)]
            edges = _sample_bipartite_edges(left, right, prob, rng, force_connected=True)
            entities = left + right
            weights = {v: float(rng.choice(pool)) for v in entities}
            items.append((_make_weighted_exclusion_spec(entities, edges, weights), is_exact, "connected"))
    for _ in range(2):
        left = [f"left_{i}" for i in range(rng.randint(3, 5))]
        right = [f"right_{j}" for j in range(rng.randint(3, 5))]
        edges = _sample_bipartite_edges(left, right, 0.5, rng, force_connected=True)
        entities = left + right
        weights = {v: float(rng.choice(pool)) for v in entities}
        items.append((_make_weighted_exclusion_spec(entities, edges, weights), is_exact, "connected"))

    # 2. Disconnected 2-3 component bipartite graphs (including opposite lighter sides)
    for idx in range(8):
        n_comps = 2 if idx < 5 else 3
        entities = []
        edges = []
        weights = {}
        for comp_idx in range(n_comps):
            c_left = [f"c{comp_idx}_l_{i}" for i in range(rng.randint(2, 3))]
            c_right = [f"c{comp_idx}_r_{j}" for j in range(rng.randint(2, 3))]
            edges.extend(_sample_bipartite_edges(c_left, c_right, 0.65, rng, force_connected=True))
            entities.extend(c_left + c_right)
            light_pool = pool[:4]
            heavy_pool = pool[-4:]
            if comp_idx % 2 == 0:
                for v in c_left:
                    weights[v] = float(rng.choice(light_pool))
                for v in c_right:
                    weights[v] = float(rng.choice(heavy_pool))
            else:
                for v in c_left:
                    weights[v] = float(rng.choice(heavy_pool))
                for v in c_right:
                    weights[v] = float(rng.choice(light_pool))
        items.append((_make_weighted_exclusion_spec(entities, edges, weights), is_exact, "disconnected"))

    # 3. Graphs with explicit isolated vertices having large weights
    for _ in range(6):
        left = [f"left_{i}" for i in range(rng.randint(2, 4))]
        right = [f"right_{j}" for j in range(rng.randint(2, 4))]
        iso = [f"iso_{k}" for k in range(rng.randint(1, 3))]
        edges = _sample_bipartite_edges(left, right, 0.5, rng, force_connected=True)
        entities = left + right + iso
        weights = {v: float(rng.choice(pool)) for v in left + right}
        for v in iso:
            weights[v] = float(pool[-1])
        items.append((_make_weighted_exclusion_spec(entities, edges, weights), is_exact, "isolated"))

    # 4. Split-cover graphs for strict interior Gate 4 [nontriviality-cliff] windows
    for idx in range(10):
        n_bridges = 2 + (idx % 3)
        bridge_w = float(pool[idx % 4])
        leaf_w = float(pool[-1 - (idx % 4)])
        entities, edges, weights = _build_weighted_split_cover(n_bridges, bridge_w, leaf_w)
        items.append((_make_weighted_exclusion_spec(entities, edges, weights), is_exact, "split_cover"))

    # 5. Stars K_{1,k}
    star_ks = [2, 3, 4, 5]
    for k_val in star_ks:
        center = "center_0"
        leaves = [f"leaf_{i}" for i in range(k_val)]
        edges = [[center, leaf] for leaf in leaves]
        entities = [center, *leaves]
        weights = {leaf: float(rng.choice(pool[:6])) for leaf in leaves}
        if not is_exact and k_val == 5:
            weights[center] = 1.7
            for leaf in leaves:
                weights[leaf] = 0.7
        else:
            weights[center] = float(rng.choice(pool[4:8]))
        items.append((_make_weighted_exclusion_spec(entities, edges, weights), is_exact, "star"))

    return items


def _sample_weighted_exclusion_specs() -> list[tuple[dict[str, Any], bool, str]]:
    rng = random.Random(202602)
    exact_items = _sample_weighted_family(_EXACT_WEIGHTS, True, rng)
    nondyadic_items = _sample_weighted_family(_NONDYADIC_WEIGHTS, False, rng)
    return exact_items + nondyadic_items


def test_weighted_exclusion_cliff_soundness_properties() -> None:
    theory = WeightedExclusionTheory()
    items = _sample_weighted_exclusion_specs()

    exact_count = 0
    nondyadic_count = 0
    below_checked = 0
    nondyadic_strict_exact_u = 0
    gate4_checked = 0
    topo_counts = {"connected": 0, "disconnected": 0, "isolated": 0}

    for spec, is_exact, _tag in items:
        assert len(spec["conflicts"]) >= 1
        topo = _classify_bipartite_topology(spec["entities"], spec["conflicts"])
        assert topo in topo_counts
        topo_counts[topo] += 1

        u_triv = theory.trivial_sat_bound(spec)
        l_triv = theory.trivial_unsat_bound(spec)

        if is_exact:
            exact_count += 1
            assert theory.solve({**spec, "budget": u_triv}).sat is True
            theta = theory.target_threshold("budget")
            assert l_triv <= theta <= u_triv
        else:
            nondyadic_count += 1
            float_tol = 1e-9 * max(1.0, abs(u_triv))
            assert theory.solve({**spec, "budget": u_triv + float_tol}).sat is True
            theta = theory.target_threshold("budget")
            assert l_triv - float_tol <= theta <= u_triv + float_tol
            if theta < u_triv - float_tol:
                assert theory.solve({**spec, "budget": u_triv}).sat is True
                nondyadic_strict_exact_u += 1

        assert l_triv > 0.0
        step = min(l_triv * 0.5, max(1e-6, l_triv * 1e-6))
        below = l_triv - step
        assert 0.0 <= below < l_triv
        assert theory.solve({**spec, "budget": below}).sat is False
        below_checked += 1

        if l_triv + 1e-4 < theta < u_triv - 1e-4:
            sat_budget = theta + min(1e-6, (u_triv - theta) * 0.25)
            unsat_budget = 0.5 * (l_triv + theta)
            sat_spec = {**spec, "budget": sat_budget}
            unsat_spec = {**spec, "budget": unsat_budget}
            gate_res = run_gates(
                sat_spec,
                theory.solve(sat_spec),
                theory.solve(unsat_spec),
                check_nontriviality=True,
                twin_spec=unsat_spec,
            )
            assert gate_res.passed is True, gate_res.signal
            gate4_checked += 1

    assert len(items) >= 72
    assert exact_count >= 36
    assert nondyadic_count >= 36
    assert below_checked == len(items)
    assert nondyadic_strict_exact_u >= 10
    assert gate4_checked >= 15
    assert all(count > 0 for count in topo_counts.values())


def test_weighted_exclusion_edgeless_cliff_contract() -> None:
    theory = WeightedExclusionTheory()
    edgeless_specs = [
        _make_weighted_exclusion_spec(
            ["node_0", "node_1", "node_2"],
            [],
            {"node_0": 1.5, "node_1": 2.25, "node_2": 4.5},
            budget=0.0,
        ),
        _make_weighted_exclusion_spec(
            ["node_0", "node_1", "node_2", "node_3"],
            [],
            {"node_0": 0.1, "node_1": 0.3, "node_2": 1.7, "node_3": 100.3},
            budget=0.0,
        ),
    ]
    for spec in edgeless_specs:
        assert theory.trivial_sat_bound(spec) == 0.0
        assert theory.solve({**spec, "budget": 0.0}).sat is True
        assert theory.target_threshold("budget") == 0.0
        with pytest.raises(ValueError, match="empty conflict graph"):
            theory.trivial_unsat_bound(spec)


# ---------------------------------------------------------------------------
# 3. parallel_workflow_cover (T2.2b)
# ---------------------------------------------------------------------------


def _make_parallel_workflow_cover_spec(
    entities: list[str],
    dependencies: list[list[str]],
    workers: int = 1,
) -> dict[str, Any]:
    return {
        "theory": "parallel_workflow_cover",
        "entities": entities,
        "dependencies": dependencies,
        "workers": workers,
    }


def _sample_parallel_workflow_cover_specs() -> list[dict[str, Any]]:
    rng = random.Random(202603)
    specs: list[dict[str, Any]] = []

    # 1. Multi-chain trap DAGs (strict interior Gate 4 [nontriviality-cliff] windows)
    for idx in range(16):
        target_alpha = 3 + (idx % 3)
        min_gap = 1 + (idx % 2)
        extra_pad = idx % 3
        entities, deps = _build_multi_chain_trap_dag(
            target_alpha=target_alpha,
            min_gap=min_gap,
            add_bottleneck=True,
            extra_pad=extra_pad,
            rng=rng,
        )
        specs.append(_make_parallel_workflow_cover_spec(entities, deps))

    # 2. Random connected DAGs
    for prob in (0.15, 0.35, 0.65, 0.85):
        for _ in range(4):
            n_nodes = rng.randint(4, 12)
            entities = [f"task_{k}" for k in range(n_nodes)]
            deps = _sample_dag_edges(entities, prob, rng, force_connected=True)
            specs.append(_make_parallel_workflow_cover_spec(entities, deps))

    # 3. Disconnected 2-3 component DAGs
    for idx in range(12):
        n_comps = 2 if idx < 6 else 3
        entities = []
        deps = []
        offset = 0
        for _ in range(n_comps):
            comp_size = rng.randint(2, 4)
            comp_nodes = [f"task_{offset + k}" for k in range(comp_size)]
            offset += comp_size
            entities.extend(comp_nodes)
            deps.extend(_sample_dag_edges(comp_nodes, 0.5, rng, force_connected=True))
        specs.append(_make_parallel_workflow_cover_spec(entities, deps))

    # 4. DAGs with explicit isolated vertices
    for _ in range(8):
        core_size = rng.randint(3, 8)
        iso_count = rng.randint(1, 3)
        core_nodes = [f"task_{k}" for k in range(core_size)]
        iso_nodes = [f"iso_{k}" for k in range(iso_count)]
        deps = _sample_dag_edges(core_nodes, 0.45, rng, force_connected=True)
        specs.append(_make_parallel_workflow_cover_spec(core_nodes + iso_nodes, deps))

    # 5. Pure chains (alpha = 1 -> L_triv == 1)
    for n_nodes in (2, 3, 4, 5, 6, 8):
        entities = [f"task_{k}" for k in range(n_nodes)]
        deps = [[entities[k], entities[k + 1]] for k in range(n_nodes - 1)]
        specs.append(_make_parallel_workflow_cover_spec(entities, deps))

    # 6. Width-2 DAGs (alpha = 2 -> L_triv == 1)
    for length in (2, 3, 4, 2, 3, 4):
        left_chain = [f"left_{k}" for k in range(length)]
        right_chain = [f"right_{k}" for k in range(length)]
        deps = [[left_chain[k], left_chain[k + 1]] for k in range(length - 1)]
        deps.extend([[right_chain[k], right_chain[k + 1]] for k in range(length - 1)])
        entities = left_chain + right_chain
        specs.append(_make_parallel_workflow_cover_spec(entities, deps))

    # 7. Edgeless DAGs (|V| in {1, 2, 4, 5})
    for n_nodes in (1, 2, 4, 5):
        entities = [f"task_{k}" for k in range(n_nodes)]
        specs.append(_make_parallel_workflow_cover_spec(entities, []))

    return specs


def test_parallel_workflow_cover_cliff_soundness_properties() -> None:
    theory = ParallelWorkflowCoverTheory()
    specs = _sample_parallel_workflow_cover_specs()

    below_checked = 0
    at_domain_min = 0
    gate4_checked = 0
    topo_counts = {"connected": 0, "disconnected": 0, "isolated": 0, "edgeless": 0}

    for spec in specs:
        topo = _classify_dag_topology(spec["entities"], spec["dependencies"])
        topo_counts[topo] += 1

        u_triv = theory.trivial_sat_bound(spec)
        l_triv = theory.trivial_unsat_bound(spec)

        assert theory.solve({**spec, "workers": u_triv}).sat is True
        theta = theory.target_threshold("workers")
        assert l_triv <= theta <= u_triv

        if l_triv > 1:
            assert theory.solve({**spec, "workers": l_triv - 1}).sat is False
            below_checked += 1
        else:
            assert l_triv == 1
            at_domain_min += 1

        if l_triv < theta < u_triv:
            sat_spec = {**spec, "workers": theta}
            unsat_spec = {**spec, "workers": theta - 1}
            gate_res = run_gates(
                sat_spec,
                theory.solve(sat_spec),
                theory.solve(unsat_spec),
                check_nontriviality=True,
                twin_spec=unsat_spec,
            )
            assert gate_res.passed is True, gate_res.signal
            gate4_checked += 1

    assert len(specs) >= 60
    assert below_checked >= 35
    assert at_domain_min >= 5
    assert gate4_checked >= 12
    assert all(count > 0 for count in topo_counts.values())


# ---------------------------------------------------------------------------
# 4. bipartite_vertex_cover (T1.1)
# ---------------------------------------------------------------------------


def _make_bipartite_vertex_cover_spec(
    vertices: list[str],
    edges: list[list[str]],
    k: int = 0,
) -> dict[str, Any]:
    return {
        "theory": "bipartite_vertex_cover",
        "vertices": vertices,
        "edges": edges,
        "k": k,
    }


def _build_bipartite_split_cover(k1: int, m: int) -> tuple[list[str], list[list[str]]]:
    l1 = [f"l1_{i}" for i in range(k1)]
    r1 = [f"r1_{i}" for i in range(k1)]
    r2 = [f"r2_{j}" for j in range(m)]
    l2 = [f"l2_{j}" for j in range(m)]
    vertices = l1 + r1 + r2 + l2
    edges: list[list[str]] = []

    for i in range(k1):
        edges.append([l1[i], r2[i]])
        edges.append([l1[i], r2[(i + 1) % k1]])
        edges.append([r1[i], l2[i]])
        edges.append([r1[i], l2[(i + 1) % k1]])
        edges.append([l1[i], r1[i]])
    for j in range(k1, m):
        edges.append([l1[j % k1], r2[j]])
        edges.append([r1[j % k1], l2[j]])
    return vertices, edges


def _sample_bipartite_vertex_cover_specs() -> list[dict[str, Any]]:
    rng = random.Random(202604)
    specs: list[dict[str, Any]] = []

    # 1. Connected split-cover graphs (L_triv < tau < U_triv)
    for idx in range(18):
        k1 = 2 + (idx % 3)
        m = k1 + 2 + (idx // 3) % 3
        vertices, edges = _build_bipartite_split_cover(k1, m)
        specs.append(_make_bipartite_vertex_cover_spec(vertices, edges))

    # 2. Connected random bipartite graphs (sparse, medium, dense, complete)
    for prob in (0.25, 0.5, 0.8, 1.0):
        for _ in range(6):
            left = [f"left_{i}" for i in range(rng.randint(2, 6))]
            right = [f"right_{j}" for j in range(rng.randint(2, 6))]
            edges = _sample_bipartite_edges(left, right, prob, rng, force_connected=True)
            specs.append(_make_bipartite_vertex_cover_spec(left + right, edges))

    # 3. Disconnected 2-3 component bipartite graphs
    for idx in range(14):
        n_comps = 2 if idx < 9 else 3
        comp_vertices: list[str] = []
        comp_edges: list[list[str]] = []
        for comp_idx in range(n_comps):
            c_left = [f"c{comp_idx}_l_{i}" for i in range(rng.randint(2, 4))]
            c_right = [f"c{comp_idx}_r_{j}" for j in range(rng.randint(2, 4))]
            comp_edges.extend(
                _sample_bipartite_edges(c_left, c_right, 0.6, rng, force_connected=True)
            )
            comp_vertices.extend(c_left + c_right)
        specs.append(_make_bipartite_vertex_cover_spec(comp_vertices, comp_edges))

    # 4. Bipartite graphs with explicit isolated vertices
    for _ in range(10):
        left = [f"left_{i}" for i in range(rng.randint(2, 5))]
        right = [f"right_{j}" for j in range(rng.randint(2, 5))]
        iso = [f"iso_{k}" for k in range(rng.randint(1, 3))]
        edges = _sample_bipartite_edges(left, right, 0.55, rng, force_connected=True)
        specs.append(_make_bipartite_vertex_cover_spec(left + right + iso, edges))

    return specs


def test_bipartite_vertex_cover_cliff_soundness_properties() -> None:
    theory = BipartiteVertexCoverTheory()
    specs = _sample_bipartite_vertex_cover_specs()

    below_checked = 0
    gate4_checked = 0
    topo_counts = {"connected": 0, "disconnected": 0, "isolated": 0}

    for spec in specs:
        assert len(spec["edges"]) >= 1
        topo = _classify_bipartite_topology(spec["vertices"], spec["edges"])
        assert topo in topo_counts
        topo_counts[topo] += 1

        u_triv = theory.trivial_sat_bound(spec)
        l_triv = theory.trivial_unsat_bound(spec)

        assert theory.solve({**spec, "k": u_triv}).sat is True
        theta = theory.target_threshold("k")
        assert l_triv <= theta <= u_triv

        assert l_triv > 0
        assert theory.solve({**spec, "k": l_triv - 1}).sat is False
        below_checked += 1

        if l_triv < theta < u_triv:
            sat_spec = {**spec, "k": theta}
            unsat_spec = {**spec, "k": theta - 1}
            gate_res = run_gates(
                sat_spec,
                theory.solve(sat_spec),
                theory.solve(unsat_spec),
                check_nontriviality=True,
                twin_spec=unsat_spec,
            )
            assert gate_res.passed is True, gate_res.signal
            gate4_checked += 1

    assert len(specs) >= 60
    assert below_checked == len(specs)
    assert gate4_checked >= 15
    assert all(count > 0 for count in topo_counts.values())


def test_bipartite_vertex_cover_edgeless_cliff_contract() -> None:
    theory = BipartiteVertexCoverTheory()
    for n_vertices in (0, 1, 4):
        vertices = [f"v_{i}" for i in range(n_vertices)]
        spec = _make_bipartite_vertex_cover_spec(vertices, [], k=0)
        assert theory.trivial_sat_bound(spec) == 0
        assert theory.solve({**spec, "k": 0}).sat is True
        assert theory.target_threshold("k") == 0
        with pytest.raises(ValueError, match="empty edge set"):
            theory.trivial_unsat_bound(spec)


# ---------------------------------------------------------------------------
# 5. pair_exclusion (T1.2)
# ---------------------------------------------------------------------------


def _make_pair_exclusion_spec(
    non_escort: list[str],
    predation: list[list[str]],
    capacity: int = 1,
) -> dict[str, Any]:
    objects = ["escort", *non_escort]
    return {
        "theory": "pair_exclusion",
        "objects": objects,
        "escort": "escort",
        "start": {obj: "L" for obj in objects},
        "goal": {obj: "R" for obj in objects},
        "predation": predation,
        "capacity": capacity,
    }


def _make_complete_bipartite_predation(
    n_left: int,
    n_right: int,
    prefix: str = "",
) -> tuple[list[str], list[list[str]]]:
    left = [f"{prefix}left_{i}" for i in range(n_left)]
    right = [f"{prefix}right_{j}" for j in range(n_right)]
    edges = [[u, v] for u in left for v in right]
    return left + right, edges


def _sample_pair_exclusion_specs() -> list[dict[str, Any]]:
    rng = random.Random(202605)
    specs: list[dict[str, Any]] = []

    # 1. Deadlocked stars: K_{1,3}..K_{1,7} and K_{2,5}
    for n_left, n_right in ((1, 3), (1, 4), (1, 5), (1, 6), (1, 7), (2, 5)):
        nodes, edges = _make_complete_bipartite_predation(n_left, n_right)
        specs.append(_make_pair_exclusion_spec(nodes, edges))

    # 2. Multi-component graphs (2 <= n_non_escort <= 8)
    # 2 K_{1,3}
    n0, e0 = _make_complete_bipartite_predation(1, 3, "c0_")
    n1, e1 = _make_complete_bipartite_predation(1, 3, "c1_")
    specs.append(_make_pair_exclusion_spec(n0 + n1, e0 + e1))

    # K_{1,3} + K_{1,1}
    n0, e0 = _make_complete_bipartite_predation(1, 3, "c0_")
    n1, e1 = _make_complete_bipartite_predation(1, 1, "c1_")
    specs.append(_make_pair_exclusion_spec(n0 + n1, e0 + e1))

    # K_{1,2} + K_{1,2} + 2 isolated
    n0, e0 = _make_complete_bipartite_predation(1, 2, "c0_")
    n1, e1 = _make_complete_bipartite_predation(1, 2, "c1_")
    specs.append(_make_pair_exclusion_spec(n0 + n1 + ["iso_0", "iso_1"], e0 + e1))

    # Random 2-component bipartite graphs (n <= 8)
    for _ in range(10):
        l0 = [f"c0_l_{i}" for i in range(rng.randint(1, 2))]
        r0 = [f"c0_r_{j}" for j in range(rng.randint(1, 2))]
        l1 = [f"c1_l_{i}" for i in range(rng.randint(1, 2))]
        r1 = [f"c1_r_{j}" for j in range(rng.randint(1, 2))]
        edges = _sample_bipartite_edges(l0, r0, 0.7, rng, force_connected=True)
        edges.extend(_sample_bipartite_edges(l1, r1, 0.7, rng, force_connected=True))
        specs.append(_make_pair_exclusion_spec(l0 + r0 + l1 + r1, edges))

    # Random bipartite graphs with isolated vertices (n <= 8)
    for _ in range(8):
        n_iso = rng.randint(1, 2)
        max_core = 8 - n_iso
        n_left = rng.randint(1, min(3, max_core - 1))
        n_right = rng.randint(1, max_core - n_left)
        left = [f"left_{i}" for i in range(n_left)]
        right = [f"right_{j}" for j in range(n_right)]
        iso = [f"iso_{k}" for k in range(n_iso)]
        edges = _sample_bipartite_edges(left, right, 0.65, rng, force_connected=True)
        specs.append(_make_pair_exclusion_spec(left + right + iso, edges))

    # 3. Split-cover graphs (n in {6, 7, 8}, tau=2, bridge l1_0 - r1_0)
    split_shapes = [(2, 2), (2, 3), (3, 2), (3, 3), (2, 4), (4, 2)]
    for idx in range(14):
        m1, m2 = split_shapes[idx % len(split_shapes)]
        l2 = [f"l2_{i}" for i in range(m1)]
        r2 = [f"r2_{j}" for j in range(m2)]
        nodes = ["l1_0", "r1_0", *l2, *r2]
        edges = [["l1_0", "r1_0"]]
        edges.extend([["l1_0", r_node] for r_node in r2])
        edges.extend([["r1_0", l_node] for l_node in l2])
        specs.append(_make_pair_exclusion_spec(nodes, edges))

    # 4. Edgeless graphs (n in {2, 4, 6})
    for n_nodes in (2, 4, 4, 6):
        specs.append(_make_pair_exclusion_spec([f"node_{i}" for i in range(n_nodes)], []))

    # 5. Random connected bipartite graphs (n in 2..8, p in {0.2, 0.4, 0.65, 0.85, 1.0})
    probs = (0.2, 0.4, 0.65, 0.85, 1.0)
    for idx in range(23):
        prob = probs[idx % len(probs)]
        n_left = rng.randint(1, 4)
        n_right = rng.randint(1, 8 - n_left)
        left = [f"left_{i}" for i in range(n_left)]
        right = [f"right_{j}" for j in range(n_right)]
        edges = _sample_bipartite_edges(left, right, prob, rng, force_connected=True)
        specs.append(_make_pair_exclusion_spec(left + right, edges))

    return specs


def test_pair_exclusion_cliff_soundness_properties() -> None:
    theory = PairExclusionTheory()
    specs = _sample_pair_exclusion_specs()

    below_checked = 0
    deadlock_count = 0
    gate4_checked = 0
    topo_counts = {"connected": 0, "disconnected": 0, "isolated": 0, "edgeless": 0}

    for spec in specs:
        non_escort = [obj for obj in spec["objects"] if obj != spec["escort"]]
        assert 2 <= len(non_escort) <= 8

        topo = _classify_bipartite_topology(non_escort, spec["predation"])
        topo_counts[topo] += 1

        u_triv = theory.trivial_sat_bound(spec)
        l_triv = theory.trivial_unsat_bound(spec)

        assert theory.solve({**spec, "capacity": u_triv}).sat is True
        assert l_triv >= 1
        assert theory.solve({**spec, "capacity": l_triv - 1}).sat is False
        below_checked += 1

        tau = theory.target_threshold("capacity")

        if len(spec["predation"]) == 0:
            assert tau == 0
            assert l_triv == 1
            assert u_triv == 1
            alcuin = 1
            assert l_triv <= alcuin <= u_triv
            assert alcuin == tau + 1
        else:
            res_tau = theory.solve({**spec, "capacity": tau})
            if res_tau.sat:
                alcuin = tau
            else:
                assert theory.solve({**spec, "capacity": tau + 1}).sat is True
                alcuin = tau + 1
                deadlock_count += 1
            assert alcuin in (tau, tau + 1)
            assert l_triv <= tau <= alcuin <= u_triv

        if l_triv <= alcuin - 1 and alcuin < u_triv:
            sat_spec = {**spec, "capacity": alcuin}
            unsat_spec = {**spec, "capacity": alcuin - 1}
            gate_res = run_gates(
                sat_spec,
                theory.solve(sat_spec),
                theory.solve(unsat_spec),
                check_nontriviality=True,
                twin_spec=unsat_spec,
            )
            assert gate_res.passed is True, gate_res.signal
            gate4_checked += 1

    assert len(specs) >= 60
    assert below_checked == len(specs)
    assert deadlock_count >= 6
    assert gate4_checked >= 12
    assert all(count > 0 for count in topo_counts.values())
