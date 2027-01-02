"""Regression coverage for label leakage and degree-constrained frontier puzzles."""

import json
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import networkx as nx
import pytest

from generators._bipartite import max_sized_cover_edges, neutralize, sized_cover_graph
from generators.bipartite_vertex_cover.backward_synthesizer import (
    synthesize_pair as bipartite_vertex_cover_pair,
)
from generators.weighted_exclusion.backward_synthesizer import _neutralize_weighted
from generators.weighted_exclusion.backward_synthesizer import (
    synthesize_pair as weighted_pair,
)
from scripts.macro_dag.synthesize_dag import synthesize_dag
from theories.bipartite_vertex_cover.certifying_verifier import (
    verify_candidate as verify_bipartite_vertex_cover,
)
from theories.bipartite_vertex_cover.solver import BipartiteVertexCoverTheory
from theories.bipartite_vertex_cover.verifier import (
    verify as verify_bipartite_vertex_cover_consensus,
)
from theories.macro_dag_witness import count_min_vertex_covers
from theories.weighted_exclusion.certifying_verifier import (
    verify_candidate as verify_weighted,
)
from theories.weighted_exclusion.solver import WeightedExclusionTheory
from theories.weighted_exclusion.verifier import verify as verify_weighted_consensus
from verifiers.gates import run_gates


def _graph(spec: dict) -> nx.Graph:
    graph: nx.Graph = nx.Graph()
    if spec["theory"] == "bipartite_vertex_cover":
        graph.add_nodes_from(spec["vertices"])
        graph.add_edges_from(spec["edges"])
    else:
        graph.add_nodes_from(spec["entities"])
        graph.add_edges_from(spec["conflicts"])
    return graph


def _assert_neutral_names(graph: nx.Graph) -> None:
    assert set(graph) == {f"v{i}" for i in range(len(graph))}


def test_neutralize_preserves_graph_and_weights() -> None:
    nodes = ["L0", "L1", "R0", "R1"]
    raw_edges = [("L0", "R0"), ("L1", "R0"), ("L1", "R1")]
    weights = {"L0": 1.0, "L1": 2.0, "R0": 3.0, "R1": 4.0}
    names, edges, mapping = neutralize(nodes, raw_edges, random.Random(77))
    assert len(set(names)) == len(nodes)
    assert {frozenset(e) for e in edges} == {
        frozenset((mapping[u], mapping[v])) for u, v in raw_edges
    }
    mapped_names, mapped_edges, mapped_weights = _neutralize_weighted(
        nodes, raw_edges, weights, random.Random(77)
    )
    assert (mapped_names, mapped_edges) == (names, edges)
    assert mapped_weights == {mapping[v]: w for v, w in weights.items()}
    assert list(mapped_weights) == names


@pytest.mark.parametrize("unique", [False, True])
def test_seed_77_no_contiguous_partition_labels(unique: bool) -> None:
    sat, _ = bipartite_vertex_cover_pair(target_tau=10, seed=77, unique_cover=unique)
    graph = _graph(sat)
    _assert_neutral_names(graph)
    colors = nx.bipartite.color(graph)
    prefix = {f"v{i}" for i in range(10)}
    assert len({colors[v] for v in prefix}) == 2
    # A random orientation must not systematically put one side first.
    assert len({colors[u] for u, _ in sat["edges"]}) == 2
    assert sat["tau"] == 10


def test_seed_77_weighted_labels_neutral() -> None:
    sat, _ = weighted_pair(target_cut_weight=14, seed=77)
    _assert_neutral_names(_graph(sat))
    assert set(sat["entities"]) == set(sat["weights"])
    assert sat["cut_weight"] == 14


@pytest.mark.parametrize("seed", [0, 7, 42, 77])
@pytest.mark.parametrize("degree,slack", [(3, 0), (4, 1)])
def test_bipartite_vertex_cover_frontier_pair(
    seed: int, degree: int, slack: int
) -> None:
    sat, unsat = bipartite_vertex_cover_pair(
        target_tau=10, seed=seed, frontier=True, min_degree=degree, slack=slack
    )
    graph = _graph(sat)
    _assert_neutral_names(graph)
    assert nx.is_connected(graph)
    assert all(d >= degree for _, d in graph.degree())
    left, right = nx.bipartite.sets(graph)
    assert sat["tau"] == 10
    assert sat["k"] == 10 + slack < min(len(left), len(right))
    assert set(sat["Vertex_cover"]) & left and set(sat["Vertex_cover"]) & right
    assert sat["edges"] == unsat["edges"]
    assert unsat["k"] == 9
    assert verify_bipartite_vertex_cover(sat) == (True, "")
    assert verify_bipartite_vertex_cover(unsat) == (True, "")
    assert verify_bipartite_vertex_cover_consensus(sat, require_cert=True)
    assert verify_bipartite_vertex_cover_consensus(unsat, require_cert=True)
    theory = BipartiteVertexCoverTheory()
    assert run_gates(
        sat,
        theory.solve(sat),
        theory.solve(unsat),
        check_nontriviality=True,
        twin_spec=unsat,
    ).passed
    assert bipartite_vertex_cover_pair(
        target_tau=10, seed=seed, frontier=True, min_degree=degree, slack=slack
    ) == (sat, unsat)


@pytest.mark.parametrize("seed", [0, 7, 42, 77])
@pytest.mark.parametrize("degree,target,slack", [(3, None, 0.0), (4, 14.0, 1.5)])
def test_weighted_frontier_pair(
    seed: int, degree: int, target: float | None, slack: float
) -> None:
    sat, unsat = weighted_pair(
        target_cut_weight=target,
        seed=seed,
        frontier=True,
        min_degree=degree,
        slack=slack,
    )
    graph = _graph(sat)
    _assert_neutral_names(graph)
    assert nx.is_connected(graph)
    assert all(d >= degree for _, d in graph.degree())
    left, right = nx.bipartite.sets(graph)
    assert sat["budget"] < min(
        sum(sat["weights"][v] for v in part) for part in (left, right)
    )
    assert set(sat["cover"]) & left and set(sat["cover"]) & right
    if target is not None:
        assert sat["cut_weight"] == target
    assert sat["budget"] == sat["cut_weight"] + slack
    assert unsat["budget"] == sat["cut_weight"] - 1
    assert sat["conflicts"] == unsat["conflicts"]
    assert sat["weights"] == unsat["weights"]
    assert verify_weighted(sat) == (True, "")
    assert verify_weighted(unsat) == (True, "")
    assert verify_weighted_consensus(sat, require_cert=True)
    assert verify_weighted_consensus(unsat, require_cert=True)
    theory = WeightedExclusionTheory()
    assert run_gates(
        sat,
        theory.solve(sat),
        theory.solve(unsat),
        check_nontriviality=True,
        twin_spec=unsat,
    ).passed
    assert weighted_pair(
        target_cut_weight=target,
        seed=seed,
        frontier=True,
        min_degree=degree,
        slack=slack,
    ) == (sat, unsat)


@pytest.mark.parametrize("weighted", [False, True])
def test_solver_invariant_to_vertex_permutation(weighted: bool) -> None:
    theory: WeightedExclusionTheory | BipartiteVertexCoverTheory
    if weighted:
        sat, unsat = weighted_pair(target_cut_weight=14, seed=77, frontier=True)
        theory = WeightedExclusionTheory()
        vertex_key, edge_key, scalar, optimum = (
            "entities",
            "conflicts",
            "budget",
            "cut_weight",
        )
    else:
        sat, unsat = bipartite_vertex_cover_pair(target_tau=10, seed=77, frontier=True)
        theory = BipartiteVertexCoverTheory()
        vertex_key, edge_key, scalar, optimum = "vertices", "edges", "k", "tau"
    for original in (sat, unsat):
        names, edges, mapping = neutralize(
            original[vertex_key], original[edge_key], random.Random(123)
        )
        renamed = {
            "theory": original["theory"],
            vertex_key: names,
            edge_key: edges,
            scalar: original[scalar],
        }
        if weighted:
            renamed["weights"] = {mapping[v]: w for v, w in original["weights"].items()}
        result = theory.solve(renamed)
        assert result.sat == original["sat"]
        assert result.formal_record[optimum] == original[optimum]


def test_independent_degree_floor_and_unique_cover() -> None:
    sat, _ = bipartite_vertex_cover_pair(
        target_tau=3, seed=4, min_degree=3, unique_cover=True
    )
    assert all(d >= 3 for _, d in _graph(sat).degree())
    assert count_min_vertex_covers(sat) == 1
    weighted, _ = weighted_pair(target_cut_weight=14, seed=77, min_degree=3)
    assert all(d >= 3 for _, d in _graph(weighted).degree())
    unique, _ = bipartite_vertex_cover_pair(
        target_tau=8, seed=5, frontier=True, unique_cover=True
    )
    assert count_min_vertex_covers(unique) == 1


@pytest.mark.parametrize(
    "pair,kwargs",
    [
        (bipartite_vertex_cover_pair, {"target_tau": 5, "frontier": True}),
        (bipartite_vertex_cover_pair, {"target_tau": 3, "min_degree": 4}),
        (weighted_pair, {"target_cut_weight": 5, "frontier": True}),
        (weighted_pair, {"target_cut_weight": 7.5, "frontier": True}),
    ],
)
def test_impossible_targets_rejected(pair, kwargs) -> None:
    with pytest.raises(ValueError, match="target"):
        pair(**kwargs)


@pytest.mark.parametrize(
    "pair,kwargs",
    [
        (bipartite_vertex_cover_pair, {"target_tau": 6}),
        (weighted_pair, {}),
    ],
)
def test_degree_parameter_validation(pair, kwargs) -> None:
    with pytest.raises(ValueError, match="min_degree"):
        pair(min_degree=-1, **kwargs)
    with pytest.raises(TypeError, match="min_degree"):
        pair(min_degree=True, **kwargs)
    with pytest.raises(TypeError, match="frontier"):
        pair(frontier=1, **kwargs)


@pytest.mark.parametrize("theory", ["bipartite_vertex_cover", "weighted_exclusion"])
def test_frontier_cli(theory: str, tmp_path) -> None:
    output = tmp_path / "sat.json"
    run = subprocess.run(
        [
            sys.executable,
            "-m",
            "cspgen",
            "synthesize",
            "--theory",
            theory,
            "--frontier",
            "--seed",
            "77",
            "--output",
            str(output),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    sat = json.loads(output.read_text())
    unsat = json.loads((tmp_path / "sat_unsat.json").read_text())
    assert json.loads(run.stdout)["ok"]
    assert sat["sat"] and not unsat["sat"]
    if theory == "bipartite_vertex_cover":
        assert sat["tau"] >= 10
    assert all(d >= 3 for _, d in _graph(sat).degree())


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("degree,slack,gate", [(3, 0.0, True), (4, 1.5, False)])
def test_weighted_exclusion_degree_with_gate_or_slack(
    seed: int, degree: int, slack: float, gate: bool
) -> None:
    sat, unsat = weighted_pair(
        target_cut_weight=14, seed=seed, min_degree=degree,
        slack=slack, check_nontriviality=gate,
    )
    graph = _graph(sat)
    assert nx.is_connected(graph)
    assert min(d for _, d in graph.degree()) >= degree
    assert sat["cut_weight"] == 14
    assert sat["budget"] == 14 + slack
    assert verify_weighted_consensus(sat, require_cert=True)
    assert verify_weighted_consensus(unsat, require_cert=True)


def test_bipartite_vertex_cover_default_frontier_diversity() -> None:
    graphs = []
    for seed in range(30):
        sat, _ = bipartite_vertex_cover_pair(target_tau=10, frontier=True, seed=seed)
        graph = _graph(sat)
        if not any(nx.is_isomorphic(graph, previous) for previous in graphs):
            graphs.append(graph)
    assert len(graphs) >= 25


@pytest.mark.parametrize("seed", [0, 42])
@pytest.mark.parametrize("name", [
    "hourglass_t31_t11_t22b_t22a_t12b",
    "diamond_t22b_t11_t21_t22a",
])
def test_bipartite_vertex_cover_fixed_entity_set_alignment(
    seed: int, name: str, tmp_path: Path
) -> None:
    root = Path(__file__).resolve().parents[2]
    skeleton = root / "configs" / "macro_dag" / f"{name}.json"
    sat, unsat = synthesize_dag(str(skeleton), name, seed=seed, output_dir=tmp_path)
    assert Path(sat).is_file()
    assert Path(unsat).is_file()


@pytest.mark.parametrize("theory,args", [
    ("bipartite_vertex_cover", ["--target-tau", "5"]),
    ("weighted_exclusion", ["--target-cut-weight", "6", "--min-degree", "4"]),
])
def test_frontier_invalid_arguments_json(theory: str, args: list[str]) -> None:
    result = subprocess.run(
        [sys.executable, "-m", "cspgen", "synthesize", "--theory", theory,
         "--frontier", *args, "--json"],
        capture_output=True, text=True,
    )
    assert result.returncode != 0
    envelope = json.loads(result.stdout)
    assert not envelope["ok"]
    assert envelope["error_code"] == "INVALID_ARGS"
    assert not envelope["retryable"]


def test_weighted_exclusion_frontier_impossible_twin_budget() -> None:
    with pytest.raises(ValueError, match="target_cut_weight - deficit"):
        weighted_pair(target_cut_weight=6, frontier=True, deficit=6, max_retries=1)


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("tau,slack,deficit,degree,vertices,edges", [
    (5, 0, 1, 0, 20, 28),
    (8, 1, 2, 0, 20, 27),
    (5, 2, 2, 0, 16, 20),
    (7, 0, 1, 3, 24, 57),
    (11, 0, 2, 3, 24, 57),
])
def test_sized_cover_pair_has_the_requested_size(
    seed: int, tau: int, slack: int, deficit: int, degree: int, vertices: int, edges: int
) -> None:
    kwargs: dict[str, Any] = dict(
        target_tau=tau, seed=seed, max_retries=500, slack=slack, deficit=deficit,
        check_nontriviality=True, min_degree=degree, frontier=degree == 3,
        n_vertices=vertices, n_edges=edges,
    )
    sat, unsat = bipartite_vertex_cover_pair(**kwargs)
    graph = _graph(sat)
    _assert_neutral_names(graph)
    assert nx.is_connected(graph)
    assert (len(graph), graph.number_of_edges(), len(sat["edges"])) == (vertices, edges, edges)
    assert min(d for _, d in graph.degree()) >= max(1, degree)
    assert (sat["tau"], sat["k"], unsat["k"]) == (tau, tau + slack, tau - deficit)
    assert sat["edges"] == unsat["edges"]
    assert verify_bipartite_vertex_cover_consensus(sat, require_cert=True)
    assert verify_bipartite_vertex_cover_consensus(unsat, require_cert=True)
    assert bipartite_vertex_cover_pair(**kwargs) == (sat, unsat)


def test_sized_cover_degree_sequence_does_not_track_tau() -> None:
    """A few hubs must not mean a small cover: compare the smallest and a large tau."""
    top_degrees = {}
    for tau in (5, 9):
        top = 0
        for seed in range(40):
            sat, _ = bipartite_vertex_cover_pair(
                target_tau=tau, seed=seed, max_retries=500, check_nontriviality=True,
                n_vertices=22, n_edges=30,
            )
            top += sum(sorted((d for _, d in _graph(sat).degree()), reverse=True)[:3])
        top_degrees[tau] = top / 40
    # 2.3 apart; 7.6 apart when the degree matching is switched off.
    assert abs(top_degrees[5] - top_degrees[9]) < 4.0


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("weight,slack,degree,entities,conflicts,total", [
    (4, 0.0, 0, 7, 8, 36),
    (15, 2.0, 0, 7, 9, 38),
    (25, 1.5, 0, 10, 14, 58),
    (14, 0.0, 3, 18, 41, 95),
    (45, 1.0, 3, 18, 41, 95),
])
def test_sized_weighted_pair_has_the_requested_size(
    seed: int, weight: int, slack: float, degree: int,
    entities: int, conflicts: int, total: int,
) -> None:
    kwargs: dict[str, Any] = dict(
        target_cut_weight=float(weight), seed=seed, slack=slack, check_nontriviality=True,
        min_degree=degree, frontier=degree == 3,
        n_entities=entities, n_conflicts=conflicts, total_weight=total,
    )
    sat, unsat = weighted_pair(**kwargs)
    graph = _graph(sat)
    _assert_neutral_names(graph)
    assert nx.is_connected(graph)
    assert (len(graph), graph.number_of_edges()) == (entities, conflicts)
    assert min(d for _, d in graph.degree()) >= max(1, degree)
    assert sum(sat["weights"].values()) == total
    assert all(1 <= w <= 9 and w == int(w) for w in sat["weights"].values())
    assert (sat["cut_weight"], sat["budget"], unsat["budget"]) == (
        weight, weight + slack, weight - 1
    )
    assert verify_weighted_consensus(sat, require_cert=True)
    assert verify_weighted_consensus(unsat, require_cert=True)
    assert weighted_pair(**kwargs) == (sat, unsat)


@pytest.mark.parametrize("matched", [True, False])
def test_largest_edge_count_is_reached_and_never_passed(matched: bool) -> None:
    for cover, vertices, bridges, degree in ((2, 7, 0, 0), (4, 11, 2, 0), (6, 15, 1, 3)):
        kwargs: dict[str, Any] = dict(
            surplus=int(matched), bridges=bridges, min_degree=degree, matched=matched
        )
        most = max_sized_cover_edges(cover, vertices, **kwargs)

        def drawn(
            edges: int, size: tuple[int, int] = (cover, vertices), kwargs: dict = kwargs
        ) -> bool:
            return any(
                sized_cover_graph(*size, edges, rng=random.Random(seed), **kwargs)
                for seed in range(200)
            )

        assert drawn(most)
        assert not drawn(most + 1)


@pytest.mark.parametrize("theory,kwargs,error,match", [
    ("cover", {"n_vertices": 20}, ValueError, "together"),
    ("cover", {"n_vertices": 20, "n_edges": True}, TypeError, "n_edges"),
    ("cover", {"n_vertices": 13, "n_edges": 20, "slack": 1}, ValueError, "n_vertices"),
    ("cover", {"n_vertices": 20, "n_edges": 18}, ValueError, "n_edges"),
    ("cover", {"n_vertices": 20, "n_edges": 19, "frontier": True}, ValueError, "n_edges must be >= 43"),
    ("cover", {"n_vertices": 20, "n_edges": 1000}, ValueError, r"n_edges must be <= 67\b"),
    ("cover", {"n_vertices": 20, "n_edges": 25, "unique_cover": True}, ValueError, "combined"),
    ("weighted", {"n_entities": 8}, ValueError, "together"),
    ("weighted", {"n_entities": 8, "n_conflicts": 9, "total_weight": 40.0}, TypeError, "total"),
    ("weighted", {"n_entities": 3, "n_conflicts": 9, "total_weight": 20}, ValueError, "entities"),
    ("weighted", {"n_entities": 8, "n_conflicts": 6, "total_weight": 40}, ValueError, "conflicts"),
    ("weighted", {"n_entities": 8, "n_conflicts": 60, "total_weight": 40}, ValueError,
     r"n_conflicts must be <= 14\b"),
    ("weighted", {"n_entities": 8, "n_conflicts": 9, "total_weight": 11}, ValueError, "total"),
    ("weighted", {"n_entities": 8, "n_conflicts": 9, "total_weight": 73}, ValueError, "total"),
])
def test_size_parameter_validation(theory, kwargs, error, match) -> None:
    with pytest.raises(error, match=match):
        if theory == "cover":
            bipartite_vertex_cover_pair(target_tau=6, seed=0, **kwargs)
        else:
            weighted_pair(target_cut_weight=5.0, seed=0, **kwargs)


def test_sized_cover_frontier_succeeds_below_reference_tau_edge_floor() -> None:
    """Feasible sparse frontier targets must not fail just because reference_tau needs more edges."""
    sat, unsat = bipartite_vertex_cover_pair(
        target_tau=11,
        frontier=True,
        n_vertices=24,
        n_edges=48,
        seed=0,
        max_retries=50,
    )
    graph = _graph(sat)
    assert (len(graph), graph.number_of_edges()) == (24, 48)
    assert min(d for _, d in graph.degree()) >= 3
    assert verify_bipartite_vertex_cover_consensus(sat, require_cert=True)
    assert verify_bipartite_vertex_cover_consensus(unsat, require_cert=True)

