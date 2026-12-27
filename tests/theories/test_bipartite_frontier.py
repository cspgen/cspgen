"""Regression coverage for label leakage and degree-constrained frontier puzzles."""

import json
import random
import subprocess
import sys
from pathlib import Path

import networkx as nx
import pytest

from generators._bipartite import neutralize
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
