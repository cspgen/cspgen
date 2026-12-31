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

from generators.step_precedence.backward_synthesizer import synthesize, synthesize_pair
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
        ({"target_n": 8}, "requires balanced_twin=True"),
        ({"target_n": 5, "balanced_twin": True}, "target_n >= 6"),
    ],
)
def test_degree_matched_twin_rejects_unsupported_arguments(kwargs, match):
    with pytest.raises(ValueError, match=match):
        synthesize_pair(target_N_ord=(2, 30), seed=0, degree_matched_twin=True, **kwargs)


@pytest.mark.parametrize(("target_n", "max_n_ord"), [(6, 30), (7, 30), (9, 200), (13, 1000)])
def test_degree_matched_twins_share_every_count(target_n: int, max_n_ord: int) -> None:
    theory = StepPrecedenceTheory()

    def edge_kinds(graph: nx.DiGraph) -> Counter:
        return Counter(
            (graph.in_degree(a) > 0, graph.out_degree(b) > 0) for a, b in graph.edges()
        )

    def squares(graph: nx.DiGraph) -> int:
        """Return four times the number of undirected 4-cycles."""
        linked = {v: set(graph.to_undirected()[v]) for v in graph}
        shared = [len(linked[a] & linked[b]) for a in graph for b in graph if a < b]
        return sum(k * (k - 1) for k in shared)

    def implied_edges(graph: nx.DiGraph) -> list:
        """Return edges a->b that a longer path from a to b implies."""
        return [
            (a, b)
            for a, b in graph.edges()
            if nx.has_path(nx.restricted_view(graph, [], [(a, b)]), a, b)
        ]

    for seed in range(8):
        sat, unsat = synthesize_pair(
            target_n, (2, max_n_ord), seed=seed, balanced_twin=True, degree_matched_twin=True
        )
        assert theory.solve(sat).sat is True
        assert theory.solve(unsat).sat is False
        graphs = []
        for spec in (sat, unsat):
            graph = nx.DiGraph()
            graph.add_nodes_from(spec["entities"])
            graph.add_edges_from(map(tuple, spec["dependencies"]))
            assert graph.number_of_edges() == len(spec["dependencies"])
            assert nx.transitivity(graph.to_undirected()) == 0
            assert implied_edges(graph) == []
            graphs.append(graph)
        before, after = graphs
        assert dict(before.in_degree()) == dict(after.in_degree())
        assert dict(before.out_degree()) == dict(after.out_degree())
        assert nx.number_weakly_connected_components(
            before
        ) == nx.number_weakly_connected_components(after)
        assert min(map(len, nx.simple_cycles(after))) >= 4
        if target_n >= 8:
            assert edge_kinds(before) == edge_kinds(after)
            assert squares(before) == squares(after)


def test_degree_matched_twins_do_not_depend_on_the_hash_seed() -> None:
    code = (
        "import json\n"
        "from generators.step_precedence.backward_synthesizer import synthesize_pair\n"
        "print(json.dumps([synthesize_pair(n, (2, 200), seed=n, balanced_twin=True,"
        " degree_matched_twin=True) for n in (7, 8, 9, 11)]))\n"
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
    assert len(json.loads(outputs[0])) == 4
    assert outputs[0] == outputs[1] == outputs[2]
