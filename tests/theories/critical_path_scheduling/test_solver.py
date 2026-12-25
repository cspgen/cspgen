"""
Unit tests for theories/critical_path_scheduling/solver.py - SAT path (priority 4),
UNSAT-deadline path (priority 5), UNSAT-structural path (priority 6),
make_twin (priority 7), make_unconstrained (priority 8).

Each SAT test checks: sat=True, critical_path_length, critical_path, ordering validity,
sat_certificate is a schedule dict, unsat_certificate is None.
"""

import tracemalloc
from typing import Any

import networkx as nx
import pytest

from theories.critical_path_scheduling.solver import (
    CriticalPathTheory,
    _compute_critical_path,
    compute_critical_path,
)
from theories.graph_utils import build_dependency_graph

_THEORY = CriticalPathTheory()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ordering_is_valid(ordering, dependencies):
    pos = {step: i for i, step in enumerate(ordering)}
    return all(pos[a] < pos[b] for a, b in dependencies)


# ---------------------------------------------------------------------------
# SAT path
# ---------------------------------------------------------------------------

def test_regression_pin(regression_spec):
    result = _THEORY.solve(regression_spec)
    assert result.sat is True
    assert result.formal_record["critical_path_length"] == 9
    assert result.formal_record["critical_path"] == ["A", "B", "C"]
    sc = result.formal_record["sat_certificate"]
    assert sc["type"] == "schedule"
    assert sc["makespan"] == 9
    assert set(sc["schedule"].keys()) == {"A", "B", "C"}
    assert all(t >= 0 for t in sc["schedule"].values())
    assert result.formal_record["unsat_certificate"] is None
    assert result.model is not None
    assert result.model["critical_path_length"] == 9
    assert result.model["critical_path"] == ["A", "B", "C"]
    assert _ordering_is_valid(result.model["Order"], regression_spec["dependencies"])


def test_diamond_sat():
    # A->B, A->C, B->D, C->D; CP via A->B->D: 1+5+1=7; not A->C->D: 1+1+1=3
    spec = {
        "entities": ["A", "B", "C", "D"],
        "dependencies": [["A", "B"], ["A", "C"], ["B", "D"], ["C", "D"]],
        "durations": {"A": 1, "B": 5, "C": 1, "D": 1},
        "deadline": 7,
    }
    result = _THEORY.solve(spec)
    assert result.sat is True
    assert result.formal_record["critical_path_length"] == 7
    assert result.formal_record["critical_path"] == ["A", "B", "D"]
    assert result.model is not None
    assert _ordering_is_valid(result.model["Order"], spec["dependencies"])


def test_diamond_longer_branch_wins():
    # w={A:2, B:5, C:1, D:2}, D=9; CP via A->B->D: 2+5+2=9
    # A naive DP that accepts the first predecessor would produce CP=5 (A->C->D)
    spec = {
        "entities": ["A", "B", "C", "D"],
        "dependencies": [["A", "B"], ["A", "C"], ["B", "D"], ["C", "D"]],
        "durations": {"A": 2, "B": 5, "C": 1, "D": 2},
        "deadline": 9,
    }
    result = _THEORY.solve(spec)
    assert result.sat is True
    assert result.formal_record["critical_path_length"] == 9
    assert result.formal_record["critical_path"] == ["A", "B", "D"]


def test_parallel_chains_sat():
    # Two disconnected chains A1->A2 (sum=7) and B1->B2 (sum=3); CP = max = 7
    # A naive sum-all implementation would report CP=10 (false UNSAT at D=7)
    spec = {
        "entities": ["A1", "A2", "B1", "B2"],
        "dependencies": [["A1", "A2"], ["B1", "B2"]],
        "durations": {"A1": 3, "A2": 4, "B1": 2, "B2": 1},
        "deadline": 7,
    }
    result = _THEORY.solve(spec)
    assert result.sat is True
    assert result.formal_record["critical_path_length"] == 7
    assert result.formal_record["critical_path"] == ["A1", "A2"]
    assert result.model is not None
    assert _ordering_is_valid(result.model["Order"], spec["dependencies"])


def test_single_step_sat():
    spec = {
        "entities": ["V"],
        "dependencies": [],
        "durations": {"V": 3},
        "deadline": 3,
    }
    result = _THEORY.solve(spec)
    assert result.sat is True
    assert result.formal_record["critical_path_length"] == 3
    assert result.formal_record["critical_path"] == ["V"]
    assert result.model is not None
    assert result.model["Order"] == ["V"]


def test_unit_weights_chain():
    # A->B->C, all w=1, D=3; critical_path_length = 3 = CP(G)+1 = 2+1
    # Confirms vertex-sum interpretation, not edge-count from step_precedence
    spec = {
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "B"], ["B", "C"]],
        "durations": {"A": 1, "B": 1, "C": 1},
        "deadline": 3,
    }
    result = _THEORY.solve(spec)
    assert result.sat is True
    assert result.formal_record["critical_path_length"] == 3
    assert result.formal_record["critical_path"] == ["A", "B", "C"]


def test_deadline_exactly_equals_critical_path_length():
    # Boundary: critical_path_length <= deadline is non-strict; D=9=CP must be SAT
    result = _THEORY.solve({
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "B"], ["B", "C"]],
        "durations": {"A": 3, "B": 4, "C": 2},
        "deadline": 9,
    })
    assert result.sat is True
    assert result.formal_record["critical_path_length"] == 9


def test_sat_certificate_present():
    result = _THEORY.solve({
        "entities": ["A", "B"],
        "dependencies": [["A", "B"]],
        "durations": {"A": 1, "B": 1},
        "deadline": 2,
    })
    sc = result.formal_record["sat_certificate"]
    assert sc["type"] == "schedule"
    assert sc["makespan"] == 2
    assert set(sc["schedule"].keys()) == {"A", "B"}
    assert all(t >= 0 for t in sc["schedule"].values())
    assert result.formal_record["unsat_certificate"] is None


def test_model_contains_required_keys():
    result = _THEORY.solve({
        "entities": ["A", "B"],
        "dependencies": [["A", "B"]],
        "durations": {"A": 2, "B": 3},
        "deadline": 5,
    })
    assert result.sat is True
    assert result.model is not None
    assert "Order" in result.model
    assert "critical_path_length" in result.model
    assert "critical_path" in result.model


def test_ordering_contains_all_entities():
    spec: dict[str, Any] = {
        "entities": ["A", "B", "C", "D"],
        "dependencies": [["A", "B"], ["B", "C"]],
        "durations": {"A": 1, "B": 2, "C": 3, "D": 1},
        "deadline": 7,
    }
    result = _THEORY.solve(spec)
    assert result.sat is True
    assert result.model is not None
    assert sorted(result.model["Order"]) == sorted(spec["entities"])


def test_missing_required_key_raises():
    with pytest.raises(KeyError, match="deadline"):
        _THEORY.solve({
            "entities": ["A", "B"],
            "dependencies": [["A", "B"]],
            "durations": {"A": 1, "B": 1},
        })


# ---------------------------------------------------------------------------
# _compute_critical_path unit tests
# ---------------------------------------------------------------------------

def _reference_compute_critical_path(G: nx.DiGraph, durations: dict) -> tuple[int, list, dict]:
    """Reference path-storing DP preserving exact tie-breaking semantics."""
    if G.number_of_nodes() == 0:
        return (0, [], {})
    dp: dict[str, tuple[int, list]] = {}
    for v in nx.topological_sort(G):
        best_dur = durations[v]
        best_path = [v]
        for pred in G.predecessors(v):
            candidate = dp[pred][0] + durations[v]
            if candidate <= best_dur:
                continue
            best_dur = candidate
            best_path = dp[pred][1] + [v]
        dp[v] = (best_dur, best_path)
    critical_path_length, critical_path = max(dp.values(), key=lambda x: x[0])
    schedule = {v: dp[v][0] - durations[v] for v in G.nodes()}
    return (critical_path_length, critical_path, schedule)


def _build_transitive_tournament(n: int) -> tuple[nx.DiGraph, list[str], dict[str, int]]:
    """Build an n-vertex transitive tournament with predecessors in topo order."""
    nodes = [f"v{i}" for i in range(n)]
    G = nx.DiGraph()
    G.add_nodes_from(nodes)
    for i in range(n):
        for j in range(i + 1, n):
            G.add_edge(nodes[i], nodes[j])
    durations = {v: 1 for v in nodes}
    return G, nodes, durations


def test_critical_path_alias():
    assert compute_critical_path is _compute_critical_path


def test_critical_path_linear_chain():
    G = build_dependency_graph({
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "B"], ["B", "C"]],
    })
    result = _compute_critical_path(G, {"A": 3, "B": 4, "C": 2})
    assert result == (9, ["A", "B", "C"], {"A": 0, "B": 3, "C": 7})


def test_critical_path_empty_graph():
    G = nx.DiGraph()
    assert _compute_critical_path(G, {}) == (0, [], {})


def test_critical_path_single_node():
    G = nx.DiGraph()
    G.add_node("V")
    assert _compute_critical_path(G, {"V": 5}) == (5, ["V"], {"V": 0})


def test_critical_path_disconnected_dag():
    G = build_dependency_graph({
        "entities": ["A1", "A2", "B1", "B2", "C"],
        "dependencies": [["A1", "A2"], ["B1", "B2"]],
    })
    durations = {"A1": 3, "A2": 4, "B1": 2, "B2": 1, "C": 5}
    expected = (7, ["A1", "A2"], {"A1": 0, "A2": 3, "B1": 0, "B2": 2, "C": 0})
    assert _compute_critical_path(G, durations) == expected
    assert _compute_critical_path(G, durations) == _reference_compute_critical_path(G, durations)


@pytest.mark.parametrize("mid_order", [("B", "C"), ("C", "B")])
def test_critical_path_tie_breaking_predecessor_order(mid_order):
    # Both A->B->D and A->C->D achieve duration 1+4+2=7.
    # Strict improvement (candidate > best_dur) must keep the first predecessor.
    first, second = mid_order
    G = nx.DiGraph()
    G.add_nodes_from(["A", first, second, "E", "D"])
    G.add_edges_from([("A", first), ("A", second), (first, "D"), (second, "D"), ("E", "D")])
    durations = {"A": 1, "B": 4, "C": 4, "E": 2, "D": 2}
    result = _compute_critical_path(G, durations)
    assert result == (7, ["A", first, "D"], {"A": 0, first: 1, second: 1, "E": 0, "D": 5})
    assert result == _reference_compute_critical_path(G, durations)


@pytest.mark.parametrize("chain_order", [("A", "B"), ("B", "A")])
def test_critical_path_tie_breaking_endpoint_topo_order(chain_order):
    # Two equal-length disconnected chains (duration 7 each).
    # Global endpoint must be the first vertex in topological order achieving max.
    first, second = chain_order
    G = nx.DiGraph()
    G.add_edges_from([(f"{first}1", f"{first}2"), (f"{second}1", f"{second}2")])
    durations = {"A1": 3, "A2": 4, "B1": 2, "B2": 5}
    topo = list(nx.topological_sort(G))
    assert topo.index(f"{first}2") < topo.index(f"{second}2")
    result = _compute_critical_path(G, durations)
    assert result == (
        7,
        [f"{first}1", f"{first}2"],
        {"A1": 0, "A2": 3, "B1": 0, "B2": 2},
    )
    assert result == _reference_compute_critical_path(G, durations)


def test_critical_path_sum_matches_path():
    # Verify critical_path_length == sum of durations along critical_path
    spec: dict[str, Any] = {
        "entities": ["A", "B", "C", "D"],
        "dependencies": [["A", "B"], ["A", "C"], ["B", "D"], ["C", "D"]],
        "durations": {"A": 2, "B": 5, "C": 1, "D": 2},
        "deadline": 9,
    }
    G = build_dependency_graph(spec)
    critical_path_length, critical_path, _ = _compute_critical_path(G, spec["durations"])
    assert critical_path_length == sum(spec["durations"][v] for v in critical_path)


def test_critical_path_transitive_tournament_linear_extra_space():
    # Worst-case input for the old path-copying DP (Theta(|V|^3) time, Theta(|V|^2) space).
    # Warm up once so lazy NetworkX imports do not skew peak memory measurements.
    g_warm, _, d_warm = _build_transitive_tournament(10)
    _compute_critical_path(g_warm, d_warm)

    g_small, _, d_small = _build_transitive_tournament(200)
    g_large, nodes_large, d_large = _build_transitive_tournament(400)

    tracemalloc.start()
    res_small = _compute_critical_path(g_small, d_small)
    _, peak_small = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    tracemalloc.start()
    res_large = _compute_critical_path(g_large, d_large)
    _, peak_large = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert res_small[0] == 200
    assert res_large == (
        400,
        nodes_large,
        {v: i for i, v in enumerate(nodes_large)},
    )
    # O(|V|) extra space scales ~2x when |V| doubles (old Theta(|V|^2) scales ~4x).
    assert peak_large < 3.0 * peak_small, (
        f"Expected O(|V|) extra space scaling (<3x), got peak_small={peak_small}B, "
        f"peak_large={peak_large}B ({peak_large / max(peak_small, 1):.2f}x)"
    )


# ---------------------------------------------------------------------------
# UNSAT-deadline path (priority 5)
# ---------------------------------------------------------------------------

def test_unsat_deadline_linear_chain_3():
    # Regression pin UNSAT twin: D=8 = CP-1
    result = _THEORY.solve({
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "B"], ["B", "C"]],
        "durations": {"A": 3, "B": 4, "C": 2},
        "deadline": 8,
    })
    assert result.sat is False
    assert result.model is None
    assert result.formal_record["critical_path_length"] == 9
    assert result.formal_record["critical_path"] == ["A", "B", "C"]
    assert result.formal_record["Order"] is None
    assert result.formal_record["sat_certificate"] is None
    cert = result.formal_record["unsat_certificate"]
    assert cert["type"] == "deadline_exceeded"
    assert cert["critical_path_duration"] == 9
    assert cert["critical_path"] == ["A", "B", "C"]
    assert "9" in cert["proof"] and "8" in cert["proof"]


def test_unsat_deadline_single_step():
    result = _THEORY.solve({
        "entities": ["V"],
        "dependencies": [],
        "durations": {"V": 3},
        "deadline": 2,
    })
    assert result.sat is False
    assert result.formal_record["critical_path_length"] == 3
    assert result.formal_record["critical_path"] == ["V"]
    cert = result.formal_record["unsat_certificate"]
    assert cert["type"] == "deadline_exceeded"
    assert cert["critical_path_duration"] == 3


def test_unsat_deadline_diamond():
    # Diamond w={A:1, B:5, C:1, D:1}, D=6 < CP=7
    result = _THEORY.solve({
        "entities": ["A", "B", "C", "D"],
        "dependencies": [["A", "B"], ["A", "C"], ["B", "D"], ["C", "D"]],
        "durations": {"A": 1, "B": 5, "C": 1, "D": 1},
        "deadline": 6,
    })
    assert result.sat is False
    assert result.formal_record["critical_path_length"] == 7
    assert result.formal_record["critical_path"] == ["A", "B", "D"]
    assert result.formal_record["unsat_certificate"]["type"] == "deadline_exceeded"


def test_unsat_deadline_parallel_chains():
    # CP = max(7, 3) = 7; D=6 -> UNSAT
    # A naive sum-all bug would see total=10 and also report UNSAT, but with wrong CP
    result = _THEORY.solve({
        "entities": ["A1", "A2", "B1", "B2"],
        "dependencies": [["A1", "A2"], ["B1", "B2"]],
        "durations": {"A1": 3, "A2": 4, "B1": 2, "B2": 1},
        "deadline": 6,
    })
    assert result.sat is False
    assert result.formal_record["critical_path_length"] == 7
    assert result.formal_record["critical_path"] == ["A1", "A2"]
    cert = result.formal_record["unsat_certificate"]
    assert cert["type"] == "deadline_exceeded"
    assert cert["critical_path"] == ["A1", "A2"]


def test_unsat_deadline_critical_path_lengthgth_emitted():
    # critical_path_length and critical_path must be present even on UNSAT - they are the certificate
    result = _THEORY.solve({
        "entities": ["A", "B"],
        "dependencies": [["A", "B"]],
        "durations": {"A": 3, "B": 4},
        "deadline": 5,
    })
    assert result.sat is False
    assert result.formal_record["critical_path_length"] == 7
    assert result.formal_record["critical_path"] == ["A", "B"]
    assert result.formal_record["critical_path_length"] is not None
    assert result.formal_record["critical_path"] is not None


def test_sat_unsat_boundary():
    # Same spec: D=9 -> SAT, D=8 -> UNSAT; confirms non-strict inequality
    base = {
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "B"], ["B", "C"]],
        "durations": {"A": 3, "B": 4, "C": 2},
    }
    sat_result = _THEORY.solve({**base, "deadline": 9})
    unsat_result = _THEORY.solve({**base, "deadline": 8})
    assert sat_result.sat is True
    assert unsat_result.sat is False
    assert unsat_result.formal_record["critical_path_length"] == 9


# ---------------------------------------------------------------------------
# UNSAT-structural path (priority 6)
# ---------------------------------------------------------------------------

def _cycle_edges_closed(cycle):
    """Every edge's tail must equal the next edge's head (closed walk)."""
    for i in range(len(cycle)):
        if cycle[i][1] != cycle[(i + 1) % len(cycle)][0]:
            return False
    return True


def test_unsat_structural_c3():
    spec = {
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "B"], ["B", "C"], ["C", "A"]],
        "durations": {"A": 1, "B": 1, "C": 1},
        "deadline": 5,
    }
    result = _THEORY.solve(spec)
    assert result.sat is False
    assert result.model is None
    assert result.formal_record["critical_path_length"] is None
    assert result.formal_record["critical_path"] is None
    assert result.formal_record["Order"] is None
    assert result.formal_record["sat_certificate"] is None
    cert = result.formal_record["unsat_certificate"]
    assert cert["type"] == "cycle"
    assert len(cert["cycle"]) == 3
    assert _cycle_edges_closed(cert["cycle"])
    assert "cycle" in cert["proof"]


def test_unsat_structural_two_node_cycle():
    result = _THEORY.solve({
        "entities": ["A", "B"],
        "dependencies": [["A", "B"], ["B", "A"]],
        "durations": {"A": 1, "B": 1},
        "deadline": 2,
    })
    assert result.sat is False
    cert = result.formal_record["unsat_certificate"]
    assert cert["type"] == "cycle"
    assert len(cert["cycle"]) == 2
    assert _cycle_edges_closed(cert["cycle"])


def test_unsat_structural_self_loop():
    result = _THEORY.solve({
        "entities": ["A", "B"],
        "dependencies": [["A", "A"]],
        "durations": {"A": 1, "B": 1},
        "deadline": 2,
    })
    assert result.sat is False
    assert result.formal_record["unsat_certificate"]["type"] == "cycle"


def test_unsat_structural_cycle_embedded():
    # D->A is a valid prefix; A->B->C->A is the cycle
    result = _THEORY.solve({
        "entities": ["A", "B", "C", "D"],
        "dependencies": [["D", "A"], ["A", "B"], ["B", "C"], ["C", "A"]],
        "durations": {"A": 1, "B": 1, "C": 1, "D": 1},
        "deadline": 10,
    })
    assert result.sat is False
    assert result.formal_record["unsat_certificate"]["type"] == "cycle"
    assert result.formal_record["critical_path_length"] is None


def test_unsat_structural_critical_path_not_computed(monkeypatch):
    # _compute_critical_path must never be called on cyclic input
    import theories.critical_path_scheduling.solver as solver_mod
    calls = []
    original = solver_mod._compute_critical_path

    def spy(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(solver_mod, "_compute_critical_path", spy)

    _THEORY.solve({
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "B"], ["B", "C"], ["C", "A"]],
        "durations": {"A": 1, "B": 1, "C": 1},
        "deadline": 5,
    })
    assert calls == [], "_compute_critical_path must not be called on cyclic input"


def test_unsat_structural_vs_deadline_distinction():
    # Same entities/durations; cyclic graph -> structural UNSAT (critical_path_length=None)
    # vs. deadline-exceeded -> critical_path_length is set
    cyclic = {
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "B"], ["B", "C"], ["C", "A"]],
        "durations": {"A": 3, "B": 4, "C": 2},
        "deadline": 5,
    }
    deadline_unsat = {
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "B"], ["B", "C"]],
        "durations": {"A": 3, "B": 4, "C": 2},
        "deadline": 5,
    }
    r_structural = _THEORY.solve(cyclic)
    r_deadline = _THEORY.solve(deadline_unsat)

    assert r_structural.formal_record["unsat_certificate"]["type"] == "cycle"
    assert r_structural.formal_record["critical_path_length"] is None

    assert r_deadline.formal_record["unsat_certificate"]["type"] == "deadline_exceeded"
    assert r_deadline.formal_record["critical_path_length"] == 9


# ---------------------------------------------------------------------------
# make_twin (priority 7)
# ---------------------------------------------------------------------------

def test_make_twin_deadline_is_critical_path_length_minus_1(regression_spec):
    twin = _THEORY.make_twin(regression_spec)
    assert twin["deadline"] == 8  # CP=9, twin deadline = 9-1


def test_make_twin_dag_unchanged(regression_spec):
    twin = _THEORY.make_twin(regression_spec)
    assert twin["entities"] == regression_spec["entities"]
    assert twin["dependencies"] == regression_spec["dependencies"]


def test_make_twin_durations_unchanged(regression_spec):
    twin = _THEORY.make_twin(regression_spec)
    assert twin["durations"] == regression_spec["durations"]


def test_make_twin_original_not_mutated(regression_spec):
    original_deadline = regression_spec["deadline"]
    original_durations = dict(regression_spec["durations"])
    _THEORY.make_twin(regression_spec)
    assert regression_spec["deadline"] == original_deadline
    assert regression_spec["durations"] == original_durations


def test_make_twin_deep_copy_durations(regression_spec):
    # Mutating twin["durations"] must not corrupt original
    twin = _THEORY.make_twin(regression_spec)
    twin["durations"]["A"] = 999
    assert regression_spec["durations"]["A"] == 3


def test_make_twin_solves_unsat(regression_spec):
    twin = _THEORY.make_twin(regression_spec)
    result = _THEORY.solve(twin)
    assert result.sat is False
    assert result.formal_record["unsat_certificate"]["type"] == "deadline_exceeded"


def test_make_twin_unsat_certificate_matches_critical_path_length(regression_spec):
    twin = _THEORY.make_twin(regression_spec)
    result = _THEORY.solve(twin)
    cert = result.formal_record["unsat_certificate"]
    assert cert["critical_path_duration"] == 9
    assert cert["critical_path"] == ["A", "B", "C"]


def test_make_twin_diamond():
    spec = {
        "entities": ["A", "B", "C", "D"],
        "dependencies": [["A", "B"], ["A", "C"], ["B", "D"], ["C", "D"]],
        "durations": {"A": 2, "B": 5, "C": 1, "D": 2},
        "deadline": 9,
    }
    twin = _THEORY.make_twin(spec)
    assert twin["deadline"] == 8  # CP=9, twin=8
    result = _THEORY.solve(twin)
    assert result.sat is False
    assert result.formal_record["unsat_certificate"]["type"] == "deadline_exceeded"


def test_make_twin_raises_when_critical_path_length_equals_1():
    # Single step w=1 -> CP=1, twin would need deadline=0 (invalid)
    spec = {
        "entities": ["V"],
        "dependencies": [],
        "durations": {"V": 1},
        "deadline": 1,
    }
    with pytest.raises(ValueError, match="critical_path_length"):
        _THEORY.make_twin(spec)


def test_make_twin_raises_when_critical_path_length_equals_1_chain():
    # Two steps w=0 is disallowed by prefilter, so minimum CP >= 1;
    # single step w=1 is the minimal CP=1 case
    spec = {"entities": ["X"], "dependencies": [], "durations": {"X": 1}, "deadline": 5}
    with pytest.raises(ValueError):
        _THEORY.make_twin(spec)


def test_make_twin_raises_for_cyclic_spec():
    spec = {
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "B"], ["B", "C"], ["C", "A"]],
        "durations": {"A": 1, "B": 1, "C": 1},
        "deadline": 10,
    }
    with pytest.raises(ValueError, match="acyclic"):
        _THEORY.make_twin(spec)


# ---------------------------------------------------------------------------
# make_unconstrained (priority 8)
# ---------------------------------------------------------------------------

def test_make_unconstrained_deadline_is_sum_of_weights(regression_spec):
    # sum({A:3, B:4, C:2}) = 9; coincidentally equals CP for this spec
    unconstrained = _THEORY.make_unconstrained(regression_spec)
    assert unconstrained["deadline"] == 9


def test_make_unconstrained_deadline_sum_general():
    spec = {
        "entities": ["A", "B", "C", "D"],
        "dependencies": [["A", "B"], ["A", "C"], ["B", "D"], ["C", "D"]],
        "durations": {"A": 2, "B": 5, "C": 1, "D": 2},
        "deadline": 1,
    }
    unconstrained = _THEORY.make_unconstrained(spec)
    assert unconstrained["deadline"] == 10  # 2+5+1+2


def test_make_unconstrained_solves_sat(regression_spec):
    unconstrained = _THEORY.make_unconstrained(regression_spec)
    assert _THEORY.solve(unconstrained).sat is True


def test_make_unconstrained_on_unsat_twin_gives_sat(regression_spec):
    # Gate 3: make_unconstrained(make_twin(spec)) must be SAT
    # Confirms UNSAT is deadline-only, not structural
    twin = _THEORY.make_twin(regression_spec)
    assert twin["deadline"] == 8  # UNSAT twin
    unconstrained = _THEORY.make_unconstrained(twin)
    assert unconstrained["deadline"] == 9  # sum(w) = 9 >= CP = 9
    assert _THEORY.solve(unconstrained).sat is True


def test_make_unconstrained_dag_unchanged(regression_spec):
    unconstrained = _THEORY.make_unconstrained(regression_spec)
    assert unconstrained["entities"] == regression_spec["entities"]
    assert unconstrained["dependencies"] == regression_spec["dependencies"]
    assert unconstrained["durations"] == regression_spec["durations"]


def test_make_unconstrained_original_not_mutated(regression_spec):
    original_deadline = regression_spec["deadline"]
    _THEORY.make_unconstrained(regression_spec)
    assert regression_spec["deadline"] == original_deadline


def test_make_unconstrained_deep_copy(regression_spec):
    unconstrained = _THEORY.make_unconstrained(regression_spec)
    unconstrained["durations"]["A"] = 999
    assert regression_spec["durations"]["A"] == 3


def test_make_unconstrained_parallel_chains():
    # sum(w) = 3+4+2+1 = 10 >= CP = 7; must be SAT
    spec = {
        "entities": ["A1", "A2", "B1", "B2"],
        "dependencies": [["A1", "A2"], ["B1", "B2"]],
        "durations": {"A1": 3, "A2": 4, "B1": 2, "B2": 1},
        "deadline": 1,
    }
    unconstrained = _THEORY.make_unconstrained(spec)
    assert unconstrained["deadline"] == 10
    assert _THEORY.solve(unconstrained).sat is True


def test_make_unconstrained_tight_unsat_twin_becomes_sat():
    # Chain with large individual durations; UNSAT twin has deadline = CP-1
    spec = {
        "entities": ["A", "B"],
        "dependencies": [["A", "B"]],
        "durations": {"A": 10, "B": 10},
        "deadline": 20,
    }
    twin = _THEORY.make_twin(spec)
    assert twin["deadline"] == 19  # CP=20, twin=19
    assert _THEORY.solve(twin).sat is False
    unconstrained = _THEORY.make_unconstrained(twin)
    assert unconstrained["deadline"] == 20  # sum=20 >= CP=20
    assert _THEORY.solve(unconstrained).sat is True


def test_make_unconstrained_empty_spec_preserves_positive_deadline():
    # D >= 1 boundary: sum({}) = 0; max(1, 0) must produce 1, not 0
    empty_spec = {
        "entities": [],
        "dependencies": [],
        "durations": {},
        "deadline": 5,
    }
    unconstrained = _THEORY.make_unconstrained(empty_spec)
    assert unconstrained["deadline"] == 1


def test_duplicate_entities_raises_value_error():
    with pytest.raises(ValueError, match="duplicate"):
        _THEORY.solve({
            "entities": ["A", "A"],
            "dependencies": [],
            "durations": {"A": 1},
            "deadline": 1,
        })


@pytest.mark.parametrize(
    "bad_sem",
    [
        {"dependency_direction": "start_to_start"},
        {"deadline_inclusive": False},
        {"unlimited_parallelism": False},
        {"unknown_rule": True},
        "finish_to_start",
    ],
)
def test_solve_rejects_contradictory_semantics(regression_spec, bad_sem):
    with pytest.raises(ValueError, match="semantics"):
        _THEORY.solve({**regression_spec, "semantics": bad_sem})


def test_solve_accepts_canonical_semantics(regression_spec):
    spec = {
        **regression_spec,
        "semantics": {
            "dependency_direction": "finish_to_start",
            "deadline_inclusive": True,
            "unlimited_parallelism": True,
        },
    }
    assert _THEORY.solve(spec).sat is True
