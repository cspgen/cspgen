"""
Integration tests for generators/step_precedence/backward_synthesizer.py.

Verifies the generator round-trip - certified output has correct N_ord, ordering,
certificates, and no residual target_ keys - and that infeasible targets return None.
"""

import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import networkx as nx
import pytest

from generators.step_precedence.backward_synthesizer import (
    _has_shortcut_edge,
    _neighbour_masks,
    synthesize,
    synthesize_pair,
)
from theories.step_precedence.solver import StepPrecedenceTheory

_REPO_ROOT = Path(__file__).resolve().parents[3]


def test_generator_round_trip_n_ord_1():
    certified = synthesize(target_n=3, target_N_ord=1, seed=0)
    assert certified is not None
    assert certified["N_ord"] == 1
    assert isinstance(certified["Order"], list)
    assert len(certified["Order"]) == 3
    assert certified["sat_certificate"] == "SAT"
    assert certified["unsat_certificate"] is None
    assert certified["sat"] is True
    assert not any(k.startswith("target_") for k in certified)


def test_generator_round_trip_n_ord_range():
    certified = synthesize(target_n=4, target_N_ord=[1, 6], seed=1)
    assert certified is not None
    assert 1 <= certified["N_ord"] <= 6
    assert certified["sat_certificate"] == "SAT"
    assert certified["unsat_certificate"] is None
    assert certified["sat"] is True
    assert not any(k.startswith("target_") for k in certified)


def test_generator_certified_fields_complete():
    certified = synthesize(target_n=3, target_N_ord=1, seed=0)
    assert certified is not None
    for field in ("N_ord", "Order", "longest_path_hops",
                  "sat_certificate", "unsat_certificate", "sat"):
        assert field in certified, f"missing field: {field}"


def test_generator_ordering_satisfies_dependencies():
    certified = synthesize(target_n=4, target_N_ord=1, seed=2)
    assert certified is not None
    ordering = certified["Order"]
    pos = {step: i for i, step in enumerate(ordering)}
    for a, b in certified["dependencies"]:
        assert pos[a] < pos[b], f"dependency {a}->{b} violated in ordering"


def test_generator_infeasible_n_ord_unreachable():
    # max N_ord for n=3 is 6 (antichain); 999 is never reachable
    assert synthesize(target_n=3, target_N_ord=999, budget=50) is None


def test_generator_infeasible_no_twin():
    # n=1: N_ord=1 matches but make_twin raises (no edges) -- no certifiable candidate
    assert synthesize(target_n=1, target_N_ord=1, budget=20) is None


def test_generator_seeded_reproducibility():
    spec1 = synthesize(target_n=3, target_N_ord=1, seed=42)
    spec2 = synthesize(target_n=3, target_N_ord=1, seed=42)
    assert spec1 == spec2


def test_generator_does_not_mutate_global_rng():
    import random
    state_before = random.getstate()
    synthesize(target_n=3, target_N_ord=1, seed=42)
    state_after = random.getstate()
    assert state_before == state_after


def test_generator_emits_canonical_semantics():
    expected_sem = {
        "dependency_direction": "prerequisite_before_dependent",
        "strict_total_order": True,
    }
    certified = synthesize(target_n=3, target_N_ord=1, seed=0)
    assert certified is not None
    assert certified["semantics"] == expected_sem

    sat_dict, unsat_dict = synthesize_pair(target_n=3, target_N_ord=1, seed=0)
    assert sat_dict["semantics"] == expected_sem
    assert unsat_dict["semantics"] == expected_sem


@pytest.mark.parametrize("bad_kwargs", [{"target_n": True}, {"budget": True}, {"target_n": 0}, {"budget": 0}])
def test_generator_rejects_bool_and_non_positive_args(bad_kwargs):
    params = {"target_n": 3, "target_N_ord": 1, "budget": 10, **bad_kwargs}
    with pytest.raises(ValueError):
        synthesize(**params)


def test_cli_vocab_preserves_unsat_twin_correspondence(tmp_path):
    import json

    from generators.step_precedence import backward_synthesizer
    from theories.step_precedence.spec_models import CertifiedStepPrecedenceSpec

    out_path = tmp_path / "xenoforge.json"
    code = backward_synthesizer.main(
        [
            "--n",
            "6",
            "--n-ord",
            "3,20",
            "--vocab",
            "xenoforge",
            "--seed",
            "0",
            "--output",
            str(out_path),
        ]
    )
    assert code == 0

    sat_path = tmp_path / "xenoforge_sat.json"
    sat = json.loads(sat_path.read_text(encoding="utf-8"))
    unsat_path = sat_path.parent / sat["twin_path"]
    unsat = json.loads(unsat_path.read_text(encoding="utf-8"))

    CertifiedStepPrecedenceSpec.model_validate(sat)
    CertifiedStepPrecedenceSpec.model_validate(unsat)

    assert sat["entities"] == unsat["entities"]
    sat_deps = {tuple(d) for d in sat["dependencies"]}
    unsat_deps = {tuple(d) for d in unsat["dependencies"]}
    assert sat_deps < unsat_deps
    assert len(unsat_deps - sat_deps) == 1

    cycle_edges = {tuple(e) for e in unsat["unsat_certificate"]["cycle"]}
    assert cycle_edges.issubset(unsat_deps)
    entity_set = set(unsat["entities"])
    assert all(u in entity_set and v in entity_set for u, v in cycle_edges)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"target_n": 14}, "requires balanced_twin=True"),
        ({"target_n": 12, "balanced_twin": True}, "target_n >= 13"),
        # The search could never succeed, and would only end once the budget ran out.
        ({"target_n": 14, "balanced_twin": True, "target_N_ord": 1}, "target_N_ord > 1"),
        ({"target_n": 14, "balanced_twin": True, "target_N_ord": (1, 1)}, "target_N_ord > 1"),
    ],
)
def test_degree_matched_twin_rejects_unsupported_arguments(kwargs, match):
    with pytest.raises(ValueError, match=match):
        synthesize_pair(**{"target_N_ord": (2, 30), **kwargs}, seed=0, degree_matched_twin=True)


@pytest.mark.parametrize(
    ("extra", "expected"),
    [
        ([(4, 0)], False),  # An edge into the cycle, whose head the cycle returns to.
        ([(0, 4)], False),  # An edge out of the cycle, whose tail the cycle returns to.
        ([(4, 0), (4, 5), (5, 0)], True),
        ([(0, 4), (1, 4)], True),
    ],
)
def test_shortcut_edges_beside_a_cycle(extra: list[tuple[int, int]], expected: bool) -> None:
    cycle = [(0, 1), (1, 2), (2, 3), (3, 0)]
    succ, _ = _neighbour_masks(6, cycle + extra)
    assert _has_shortcut_edge(succ) is expected


def _step_graph(spec: dict) -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_nodes_from(spec["entities"])
    graph.add_edges_from(map(tuple, spec["dependencies"]))
    assert graph.number_of_edges() == len(spec["dependencies"])
    return graph


def _loops_by_direction(graph: nx.DiGraph, max_length: int) -> Counter:
    """Count loops, ignoring direction, by the pattern of edge directions around them."""
    found: Counter = Counter()
    for loop in nx.simple_cycles(graph.to_undirected(), length_bound=max_length):
        ahead = tuple(graph.has_edge(a, b) for a, b in zip(loop, loop[1:] + loop[:1], strict=True))
        behind = tuple(not x for x in reversed(ahead))
        found[
            min(way[k:] + way[:k] for way in (ahead, behind) for k in range(len(loop)))
        ] += 1
    return found


def _start_to_end_distances(graph: nx.DiGraph) -> tuple[int, ...]:
    """Return the number, extremes and sums of the fewest hops from each start to each end."""
    starts = [v for v in graph if graph.out_degree(v) and not graph.in_degree(v)]
    ends = {v for v in graph if graph.in_degree(v) and not graph.out_degree(v)}
    hops = {
        (start, end): length
        for start in starts
        for end, length in nx.single_source_shortest_path_length(graph, start).items()
        if end in ends
    }
    from_start = [min(h for (a, _), h in hops.items() if a == x) for x in {a for a, _ in hops}]
    from_end = [min(h for (_, b), h in hops.items() if b == x) for x in {b for _, b in hops}]
    return (
        len(hops), min(hops.values()), max(hops.values()), sum(hops.values()),
        sum(from_start), max(from_start), sum(from_end), max(from_end),
    )


@pytest.mark.parametrize("target_n", [13, 14, 16])
def test_degree_matched_twins_share_every_local_count(target_n: int) -> None:
    theory = StepPrecedenceTheory()

    def edge_types(graph: nx.DiGraph) -> Counter:
        degrees = {v: (graph.in_degree(v), graph.out_degree(v)) for v in graph}
        return Counter((degrees[a], degrees[b]) for a, b in graph.edges())

    for seed in range(5):
        sat, unsat = synthesize_pair(
            target_n, (2, 10000), seed=seed, balanced_twin=True, degree_matched_twin=True
        )
        assert theory.solve(sat).sat is True
        assert theory.solve(unsat).sat is False
        before, after = _step_graph(sat), _step_graph(unsat)
        for graph in (before, after):
            # No edge a->b is implied by a longer path from a to b.
            assert not any(
                nx.has_path(nx.restricted_view(graph, [], [edge]), *edge) for edge in graph.edges()
            )
        assert dict(before.in_degree()) == dict(after.in_degree())
        assert dict(before.out_degree()) == dict(after.out_degree())
        assert edge_types(before) == edge_types(after)
        assert nx.number_weakly_connected_components(
            before
        ) == nx.number_weakly_connected_components(after)
        assert _loops_by_direction(before, 5) == _loops_by_direction(after, 5)
        assert min(map(len, nx.simple_cycles(after))) >= 6
        assert _start_to_end_distances(before) == _start_to_end_distances(after)


def test_degree_matched_twins_do_not_depend_on_the_hash_seed() -> None:
    code = (
        "import json\n"
        "from generators.step_precedence.backward_synthesizer import synthesize_pair\n"
        "print(json.dumps([synthesize_pair(n, (2, 10000), seed=n, balanced_twin=True,"
        " degree_matched_twin=True) for n in (13, 14, 15)]))\n"
    )
    outputs = [
        subprocess.run(
            [sys.executable, "-c", code],
            env={**os.environ, "PYTHONHASHSEED": hash_seed, "PYTHONPATH": str(_REPO_ROOT)},
            capture_output=True,
            text=True,
            cwd=_REPO_ROOT,
            check=True,
        ).stdout
        for hash_seed in ("0", "1", "2")
    ]
    assert len(json.loads(outputs[0])) == 3
    assert outputs[0] == outputs[1] == outputs[2]
