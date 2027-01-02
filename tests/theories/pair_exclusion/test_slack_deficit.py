"""Tests for pair_exclusion cliff bounds, multi-deficit twins, Gate 4, and slack synthesis."""

from __future__ import annotations

import random
from collections import Counter
from typing import Any

import networkx as nx
import pytest

from generators.pair_exclusion.backward_synthesizer import (
    _count_conflicts,
    _sample_varied_cover,
    _varied_conflict_target,
    synthesize,
    synthesize_pair,
)
from theories.pair_exclusion.prefilter import build_predation_graph, can_split
from theories.pair_exclusion.replay_validator import replay_validator
from theories.pair_exclusion.solver import (
    PairExclusionTheory,
    _bipartite_two_coloring_bound,
    _c_split_bipartite,
)
from theories.pair_exclusion.spec_models import CertifiedPuzzleSpec, UnsatCertificate
from theories.pair_exclusion.verifier import verify
from verifiers.gates import run_gates


def _make_spec(non_escort: list[str], edges: list[list[str]], capacity: int) -> dict:
    objects = ["E"] + non_escort
    return {
        "theory": "pair_exclusion",
        "objects": objects,
        "escort": "E",
        "start": {o: "L" for o in objects},
        "goal": {o: "R" for o in objects},
        "predation": edges,
        "capacity": capacity,
    }


def _split_cover_cliff_spec(capacity: int) -> dict:
    # Split-cover graph with tau = 2, L = {o1, o4, o5, o6} (4), R = {o2, o3, o7, o8} (4):
    # L1={o1}, R1={o2}, L2={o4,o5,o6}, R2={o3,o7,o8}
    # Edges L1 x R2, R1 x L2, plus bridge [o1, o2]:
    # Connected, tau = 2, U_triv = min(4 + 1, 4) = 4, L_triv = max(1, 1) = 1.
    non_escort = [f"o{i}" for i in range(1, 9)]
    edges = [
        ["o1", "o3"],
        ["o1", "o7"],
        ["o1", "o8"],
        ["o2", "o4"],
        ["o2", "o5"],
        ["o2", "o6"],
        ["o1", "o2"],
    ]
    return _make_spec(non_escort, edges, capacity)


def test_c_split_dp_matches_can_split_and_disconnected_cliffs():
    rng = random.Random(17)
    for _ in range(40):
        n = rng.randint(2, 9)
        nodes = [f"o{i}" for i in range(1, n + 1)]
        k = rng.randint(1, n - 1)
        left, right = nodes[:k], nodes[k:]
        p = rng.uniform(0.0, 0.7)
        edges = [[u, v] for u in left for v in right if rng.random() < p]
        graph = nx.Graph()
        graph.add_nodes_from(nodes)
        graph.add_edges_from((u, v) for u, v in edges)
        expected_c_split = next(c for c in range(1, n + 1) if can_split(nodes, edges, c))
        assert _c_split_bipartite(graph) == expected_c_split
        assert _bipartite_two_coloring_bound(graph) <= expected_c_split

    # Disconnected components: K_{1,2} (min 1) + K_{1,2} (min 1) + 2 isolated vertices.
    # Two-coloring bound B = 1 + 1 = 2 (B + 1 = 3); C_split with optimal component orientation = 4.
    spec = _make_spec(
        ["a1", "a2", "a3", "b1", "b2", "b3", "c1", "c2"],
        [["a1", "a2"], ["a1", "a3"], ["b1", "b2"], ["b1", "b3"]],
        capacity=2,
    )
    theory = PairExclusionTheory()
    assert theory.scalar_bound(spec) == 2
    assert theory.trivial_sat_bound(spec) == 3
    assert theory.trivial_unsat_bound(spec) == 2

    edgeless = _make_spec(["a1", "a2"], [], capacity=1)
    assert theory.trivial_sat_bound(edgeless) == 1
    assert theory.solve(edgeless).sat is True


def test_trivial_sat_bound_k13_deadlock_and_random_bipartite_soundness():
    theory = PairExclusionTheory()

    # K_{1,3}: tau = 1, B = 1, C_split = 3, alcuin = 2 -> U_triv = min(2, 3) = 2
    k13 = _make_spec(["a", "b", "c", "d"], [["a", "b"], ["a", "c"], ["a", "d"]], capacity=2)
    assert theory.trivial_sat_bound(k13) == 2
    assert theory.solve({**k13, "capacity": 1}).sat is False
    assert theory.solve({**k13, "capacity": 2}).sat is True

    # K_{1,1}: tau = 1, B = 1, C_split = 1 -> U_triv = min(2, 1) = 1
    k11 = _make_spec(["a", "b"], [["a", "b"]], capacity=1)
    assert theory.trivial_sat_bound(k11) == 1
    assert theory.solve(k11).sat is True

    # K_{1,2}: tau = 1, B = 1, C_split = 2 -> U_triv = min(2, 2) = 2
    k12 = _make_spec(["a", "b", "c"], [["a", "b"], ["a", "c"]], capacity=2)
    assert theory.trivial_sat_bound(k12) == 2
    assert theory.solve(k12).sat is True

    # Disconnected 2 K_{1,3}: tau = 2, B = 2, C_split = 4 -> U_triv = min(3, 4) = 3
    # Cross-component core swap solves 2 K_{1,3} at capacity=2 (alcuin=2), UNSAT at 1, SAT at 3
    two_k13 = _make_spec(
        ["a1", "a2", "a3", "a4", "b1", "b2", "b3", "b4"],
        [["a1", "a2"], ["a1", "a3"], ["a1", "a4"], ["b1", "b2"], ["b1", "b3"], ["b1", "b4"]],
        capacity=3,
    )
    assert theory.trivial_sat_bound(two_k13) == 3
    assert theory.solve({**two_k13, "capacity": 1}).sat is False
    assert theory.solve({**two_k13, "capacity": 2}).sat is True
    assert theory.solve({**two_k13, "capacity": 3}).sat is True

    # K_{2,5}: tau = 2, B = 2, C_split = 5, alcuin = 3 -> U_triv = min(3, 5) = 3 (UNSAT at 2, SAT at 3)
    k25 = _make_spec(
        ["a1", "a2", "b1", "b2", "b3", "b4", "b5"],
        [[u, v] for u in ("a1", "a2") for v in ("b1", "b2", "b3", "b4", "b5")],
        capacity=3,
    )
    assert theory.trivial_sat_bound(k25) == 3
    assert theory.solve({**k25, "capacity": 2}).sat is False
    assert theory.solve({**k25, "capacity": 3}).sat is True

    # Seeded deterministic sweep over 120 random bipartite graphs (n in 2..8, connected/disconnected, p in [0.0, 0.9])
    rng = random.Random(2026)
    probs = (0.0, 0.15, 0.3, 0.5, 0.7, 0.9)
    for idx in range(120):
        n = rng.randint(2, 8)
        nodes = [f"v{i}" for i in range(n)]
        split = rng.randint(1, n - 1)
        left, right = nodes[:split], nodes[split:]
        p = probs[idx % len(probs)]
        edges = [[u, v] for u in left for v in right if rng.random() < p]
        spec = _make_spec(nodes, edges, capacity=1)
        u_triv = theory.trivial_sat_bound(spec)
        assert theory.solve({**spec, "capacity": u_triv}).sat is True


def test_cliff_bounds_reject_non_bipartite_and_invalid_specs():
    theory = PairExclusionTheory()
    triangle = _make_spec(["a", "b", "c"], [["a", "b"], ["b", "c"], ["a", "c"]], capacity=2)
    with pytest.raises(ValueError, match="not bipartite"):
        theory.trivial_sat_bound(triangle)
    with pytest.raises(ValueError, match="not bipartite"):
        theory.trivial_unsat_bound(triangle)
    with pytest.raises(ValueError, match="capacity"):
        theory.scalar_bound(_make_spec(["a", "b"], [["a", "b"]], capacity=True))


def test_make_twin_multi_deficit_and_validation():
    theory = PairExclusionTheory()
    # Two disjoint edges + P3 -> tau = 2; 4 disjoint edges -> tau = 4
    disjoint_four = _make_spec(
        ["a1", "a2", "b1", "b2", "c1", "c2", "d1", "d2"],
        [["a1", "a2"], ["b1", "b2"], ["c1", "c2"], ["d1", "d2"]],
        capacity=4,
    )
    twin_d1 = theory.make_twin(disjoint_four, deficit=1)
    twin_d2 = theory.make_twin(disjoint_four, deficit=2)
    twin_d4 = theory.make_twin(disjoint_four, deficit=4)
    assert twin_d1["capacity"] == 3
    assert twin_d2["capacity"] == 2
    assert twin_d4["capacity"] == 0
    assert theory.make_twin(disjoint_four, deficit=1.0)["capacity"] == 3
    assert theory.make_twin(disjoint_four, deficit=2.0)["capacity"] == 2

    single_edge = _make_spec(["a", "b"], [["a", "b"]], capacity=1)
    assert theory.make_twin(single_edge, deficit=1)["capacity"] == 0

    for bad_deficit in (
        0,
        -1,
        True,
        False,
        0.5,
        1.5,
        float("nan"),
        float("inf"),
        float("-inf"),
    ):
        with pytest.raises(ValueError, match="deficit"):
            theory.make_twin(disjoint_four, deficit=bad_deficit)

    with pytest.raises(ValueError, match="deficit <= tau"):
        theory.make_twin(disjoint_four, deficit=5)

    no_edges = _make_spec(["a", "b"], [], capacity=1)
    with pytest.raises(ValueError, match="tau >= 1"):
        theory.make_twin(no_edges, deficit=1)


def test_schema_and_verifier_accept_multi_deficit_koenig_twins():
    # tau = 4 with UNSAT capacity = 2 (deficit = 2)
    objects = ["E", "a1", "a2", "b1", "b2", "c1", "c2", "d1", "d2"]
    predation = [["a1", "a2"], ["b1", "b2"], ["c1", "c2"], ["d1", "d2"]]
    cert = {
        "type": "structural",
        "theorem": "Koenig",
        "capacity": 2,
        "tau": 4,
        "matching": [["a1", "a2"], ["b1", "b2"], ["c1", "c2"], ["d1", "d2"]],
        "proof": "Maximum matching of size 4; cap 2 < tau=4.",
        "argument": "Four disjoint pairs cannot be separated at capacity 2.",
    }
    assert UnsatCertificate.model_validate(cert).capacity == 2

    unsat_certified = {
        "theory": "pair_exclusion",
        "objects": objects,
        "escort": "E",
        "start": {o: "L" for o in objects},
        "goal": {o: "R" for o in objects},
        "predation": predation,
        "capacity": 2,
        "tau": 4,
        "sat": False,
        "L_min": None,
        "N_paths": None,
        "sat_certificate": None,
        "witness": None,
        "puzzle_grade": None,
        "optimality_certificate": None,
        "unsat_certificate": cert,
    }
    assert CertifiedPuzzleSpec.model_validate(unsat_certified).capacity == 2
    assert verify(unsat_certified, name="koenig-deficit2", require_cert=True) is True

    # Reject out-of-range or mismatched certificate capacity
    with pytest.raises(ValueError, match="0 <= capacity < tau"):
        UnsatCertificate.model_validate({**cert, "capacity": 4})
    with pytest.raises(ValueError, match="does not match UNSAT spec capacity"):
        CertifiedPuzzleSpec.model_validate({
            **unsat_certified,
            "unsat_certificate": {**cert, "capacity": 3},
        })
    bad_verifier_spec = {
        **unsat_certified,
        "unsat_certificate": {**cert, "capacity": 3},
    }
    assert verify(bad_verifier_spec, name="koenig-mismatch", require_cert=True) is False


def test_gate4_boundaries_on_split_cover_graph():
    theory = PairExclusionTheory()
    spec_u_minus_1 = _split_cover_cliff_spec(capacity=3)
    assert theory.trivial_sat_bound(spec_u_minus_1) == 4
    assert theory.trivial_unsat_bound(spec_u_minus_1) == 1

    twin_l = theory.make_twin(spec_u_minus_1, deficit=1)  # capacity = 1 == L_triv
    res_sat_pass = theory.solve(spec_u_minus_1)
    res_unsat_pass = theory.solve(twin_l)
    assert res_sat_pass.sat is True and res_unsat_pass.sat is False

    # Passing U_triv - 1 and L_triv passes Gate 4
    gate_pass = run_gates(
        spec_u_minus_1,
        res_sat_pass,
        res_unsat_pass,
        check_nontriviality=True,
        twin_spec=twin_l,
    )
    assert gate_pass.passed is True

    # Trivial SAT at capacity = U_triv = 4 passes Gates 0-3 by default, fails Gate 4
    spec_u = _split_cover_cliff_spec(capacity=4)
    res_sat_triv = theory.solve(spec_u)
    assert run_gates(spec_u, res_sat_triv, res_unsat_pass, check_nontriviality=False).passed is True
    gate_fail_sat = run_gates(
        spec_u,
        res_sat_triv,
        res_unsat_pass,
        check_nontriviality=True,
        twin_spec=twin_l,
    )
    assert gate_fail_sat.passed is False
    assert gate_fail_sat.gate == 4

    # Trivial UNSAT at capacity = L_triv - 1 = 0 passes Gates 0-3, fails Gate 4
    twin_triv = theory.make_twin(spec_u_minus_1, deficit=2)  # capacity = 0 < L_triv = 1
    res_unsat_triv = theory.solve(twin_triv)
    assert run_gates(
        spec_u_minus_1, res_sat_pass, res_unsat_triv, check_nontriviality=False
    ).passed is True
    gate_fail_unsat = run_gates(
        spec_u_minus_1,
        res_sat_pass,
        res_unsat_triv,
        check_nontriviality=True,
        twin_spec=twin_triv,
    )
    assert gate_fail_unsat.passed is False
    assert gate_fail_unsat.gate == 4


@pytest.mark.parametrize(
    ("target_tau", "n_objects", "slack", "deficit"),
    [
        (2, 9, 1, 1),
        (2, 11, 2, 1),
        (3, 11, 1, 1),
        (4, 11, 0, 2),
        (4, 13, 1, 2),
    ],
)
def test_synthesize_pair_nontrivial_slack_and_deficit_sweep(
    target_tau: int, n_objects: int, slack: int, deficit: int
):
    sat_spec, unsat_spec = synthesize_pair(
        target_tau=target_tau,
        n_objects=n_objects,
        budget=50,
        seed=42,
        slack=slack,
        deficit=deficit,
        check_nontriviality=True,
    )
    assert sat_spec["tau"] == target_tau
    assert sat_spec["capacity"] == target_tau + slack
    assert unsat_spec["capacity"] == target_tau - deficit

    CertifiedPuzzleSpec.model_validate(sat_spec)
    CertifiedPuzzleSpec.model_validate(unsat_spec)
    assert verify(sat_spec, name="sat-sweep", require_cert=True) is True
    assert verify(unsat_spec, name="unsat-sweep", require_cert=True) is True

    theory = PairExclusionTheory()
    res_sat = theory.solve(sat_spec)
    res_unsat = theory.solve(unsat_spec)
    assert res_sat.sat is True and res_sat.model is not None
    assert res_unsat.sat is False
    assert replay_validator(sat_spec, res_sat.model) is True
    assert run_gates(
        sat_spec,
        res_sat,
        res_unsat,
        check_nontriviality=True,
        twin_spec=unsat_spec,
    ).passed is True

    graph = build_predation_graph(sat_spec)
    assert sat_spec["capacity"] < theory.trivial_sat_bound(sat_spec)
    assert unsat_spec["capacity"] >= theory.trivial_unsat_bound(unsat_spec)
    assert not can_split(
        [o for o in sat_spec["objects"] if o != sat_spec["escort"]],
        sat_spec["predation"],
        sat_spec["capacity"],
    )
    assert graph.number_of_edges() >= target_tau
    if slack > 0:
        assert sat_spec["puzzle_grade"]["n_backtracking_steps"] >= 1


def test_synthesize_infeasible_and_arg_validation():
    assert synthesize(target_tau=1, n_objects=5, slack=0, deficit=1, check_nontriviality=True) is None
    assert synthesize(target_tau=2, n_objects=8, slack=2, deficit=1, check_nontriviality=True) is None
    assert synthesize(target_tau=3, n_objects=11, slack=0, deficit=2, check_nontriviality=True) is None
    # Tight boundary: n_non_escort = 8 < 2 * (2 + 2) + 1 = 9 is infeasible
    assert synthesize(target_tau=2, n_objects=9, slack=2, deficit=1, check_nontriviality=True) is None

    # Tight feasible boundary: target_tau=2, slack=0, n_objects=6 -> n_non_escort = 5 = 2*(2+0)+1
    spec_min = synthesize(
        target_tau=2,
        n_objects=6,
        slack=0,
        deficit=1,
        check_nontriviality=True,
        seed=42,
    )
    assert spec_min is not None
    theory = PairExclusionTheory()
    assert spec_min["capacity"] == 2
    assert theory.trivial_sat_bound(spec_min) == 3
    twin_min = theory.make_twin(spec_min, deficit=1)
    res_sat = theory.solve(spec_min)
    res_unsat = theory.solve(twin_min)
    assert run_gates(
        spec_min,
        res_sat,
        res_unsat,
        check_nontriviality=True,
        twin_spec=twin_min,
    ).passed is True

    with pytest.raises(ValueError, match="slack"):
        synthesize(target_tau=2, n_objects=9, slack=True)
    with pytest.raises(ValueError, match="deficit"):
        synthesize(target_tau=2, n_objects=9, deficit=0)
    with pytest.raises(ValueError, match="check_nontriviality"):
        synthesize(target_tau=2, n_objects=9, check_nontriviality=1)  # type: ignore[arg-type]


def test_default_synthesize_backwards_compatibility_and_reproducibility():
    spec_a = synthesize(target_tau=3, n_objects=12, budget=100, seed=42, allow_catalog_fallback=True)
    spec_b = synthesize(target_tau=3, n_objects=12, budget=100, seed=42, allow_catalog_fallback=True)
    assert spec_a is not None
    assert spec_a == spec_b
    assert spec_a["capacity"] == spec_a["tau"] == 3
    assert spec_a["solvable_at_tau"] is True


def test_slack_certified_spec_when_deadlocked_at_tau():
    # (7, 0, 0, 0, 0, 0, 0, 0) at tau=3, n=10 prey is deadlocked at capacity=3
    # (solvable_at_tau=False, alcuin=4) and SAT with backtracking at capacity=4.
    spec = synthesize(
        target_tau=3,
        n_objects=11,
        slack=1,
        from_vector=(7, 0, 0, 0, 0, 0, 0, 0),
    )
    assert spec is not None
    CertifiedPuzzleSpec.model_validate(spec)
    assert spec["capacity"] == 4
    assert spec["tau"] == 3
    assert spec["alcuin"] == 4
    assert spec["solvable_at_tau"] is False
    assert spec["puzzle_grade"]["tier"] == "REJECT"
    assert spec["puzzle_grade"]["rejection_reasons"] == ["unsolvable_at_tau"]
    assert spec["puzzle_grade"]["n_backtracking_steps"] >= 1


@pytest.mark.parametrize(("tau", "slack", "n"), [(2, 0, 5), (2, 2, 13), (4, 2, 13), (6, 0, 14)])
def test_varied_cover_keeps_tau_exact_and_leaves_gate4_room(tau: int, slack: int, n: int) -> None:
    rng = random.Random(3)
    nodes = [f"o{i}" for i in range(1, n + 1)]
    first_names = set()
    for _ in range(30):
        target = _varied_conflict_target(n, tau, slack, 1, rng)
        sample = _sample_varied_cover(nodes, tau, slack, target, rng)
        assert sample is not None
        distance, edges = sample
        assert len({frozenset(edge) for edge in edges}) == len(edges)
        graph = nx.Graph(edges)
        assert set(graph) == set(nodes)
        assert nx.is_connected(graph)
        assert min(map(len, nx.bipartite.sets(graph))) >= tau + slack
        assert len(nx.max_weight_matching(graph, maxcardinality=True)) == tau
        counts = _count_conflicts({name: set(graph[name]) for name in graph})
        assert (distance == 0) == (counts == target)
        # Busy objects and one object per missed conflict cover every conflict.
        assert counts.busy + counts.missed >= tau
        first_names.add(len({edge[0] for edge in edges}))
    # The split-cover sampler names a cover object first in every conflict.
    assert first_names != {tau}
    assert _sample_varied_cover(nodes, 1, 0, target, rng) is None
    assert _sample_varied_cover(nodes, tau, (n + 1) // 2 - tau, target, rng) is None


def test_count_conflicts_matches_a_hand_count() -> None:
    # Hub a has four conflicts, b has three, and c - d and d - e touch neither.
    edges = [("a", "p"), ("a", "q"), ("a", "r"), ("a", "b"), ("b", "s"), ("b", "c"), ("c", "d"), ("d", "e")]
    graph = nx.Graph(edges)
    counts = _count_conflicts({name: set(graph[name]) for name in graph})
    assert counts._asdict() == {
        "conflicts": 8, "busy": 2, "missed": 2, "beside_two": 1, "beside_four": -3,
        "hub_cover": 2 * 1 + 4,
    }


@pytest.mark.parametrize("n", [5, 9, 13, 14, 20])
def test_varied_conflict_target_never_claims_too_small_a_cover(n: int) -> None:
    rng = random.Random(n)
    for tau in range(2, n // 2 + 1):
        for slack, deficit in ((0, 1), (1, 1), (0, 2), (2, 3)):
            for _ in range(50):
                target = _varied_conflict_target(n, tau, slack, deficit, rng)
                assert target.busy + target.missed >= tau
                assert target.busy >= 2
                assert target.missed >= 0


@pytest.mark.parametrize("n", [13, 14])
def test_busy_objects_and_missed_conflicts_do_not_add_up_to_tau(n: int) -> None:
    # Both used to hold: the sum was tau in 92% of the graphs, and rose with it one for one.
    rng = random.Random(5)
    nodes = [f"o{i}" for i in range(1, n + 1)]
    sums, conflicts = {}, {}
    for tau in (4, 5, 6):
        found = []
        for _ in range(80):
            target = _varied_conflict_target(n, tau, 0, 1, rng)
            sample = _sample_varied_cover(nodes, tau, 0, target, rng)
            assert sample is not None
            degree = Counter(name for edge in sample[1] for name in edge)
            busy = {name for name, count in degree.items() if count >= 3}
            found.append((len(busy) + sum(busy.isdisjoint(e) for e in sample[1]), len(sample[1])))
        sums[tau] = [total for total, _ in found]
        conflicts[tau] = sum(count for _, count in found) / len(found)
        assert sums[tau].count(tau) <= 0.7 * len(found)
    means = [sum(values) / len(values) for values in sums.values()]
    assert max(means) - min(means) < 1.3
    assert max(conflicts.values()) - min(conflicts.values()) < 1


@pytest.mark.parametrize(("tau", "slack", "deficit", "check"), [
    (2, 0, 1, True), (2, 1, 1, False), (4, 0, 2, True), (3, 1, 1, True), (4, 0, 1, False),
])
def test_varied_degrees_pairs_are_certified(
    tau: int, slack: int, deficit: int, check: bool
) -> None:
    kwargs: dict[str, Any] = dict(
        target_tau=tau, n_objects=11, slack=slack, deficit=deficit, seed=8,
        check_nontriviality=check, varied_degrees=True,
    )
    sat_spec, unsat_spec = synthesize_pair(**kwargs)
    assert (sat_spec["capacity"], unsat_spec["capacity"]) == (tau + slack, tau - deficit)
    assert sat_spec["predation"] == unsat_spec["predation"]
    CertifiedPuzzleSpec.model_validate(sat_spec)
    CertifiedPuzzleSpec.model_validate(unsat_spec)
    theory = PairExclusionTheory()
    assert theory.solve(sat_spec).sat is True
    assert theory.solve(unsat_spec).sat is False
    if check:
        assert sat_spec["capacity"] < theory.trivial_sat_bound(sat_spec)
        assert unsat_spec["capacity"] >= theory.trivial_unsat_bound(unsat_spec)
    again = synthesize_pair(**kwargs)[0]
    assert again["predation"] == sat_spec["predation"]


def test_varied_degrees_rejects_unsupported_requests() -> None:
    assert synthesize(target_tau=3, n_objects=9, slack=1, varied_degrees=True) is None
    assert synthesize(target_tau=1, n_objects=9, varied_degrees=True) is None
    with pytest.raises(ValueError, match="varied_degrees"):
        synthesize(target_tau=3, n_objects=9, varied_degrees=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="varied_degrees"):
        synthesize(target_tau=3, n_objects=9, vector_sample=True, varied_degrees=True)
