"""
Unit tests for theories/pair_exclusion/prefilter.py.

Goal: verify compute_tau() returns the correct minimum vertex cover size
(via Konig's theorem) for a range of bipartite graph shapes, and raises
ValueError on non-bipartite input. These are pure-function tests with no
solver dependency.
"""

import copy
import json

import networkx as nx
import pytest

from generators.pair_exclusion.build_annotated_catalog import (
    _can_split as _catalog_can_split,
)
from theories.pair_exclusion.prefilter import (
    _bfs_frontier_closure,
    _bfs_frontier_sizes,
    alcuin_deadlock_certificate,
    can_split,
    classify_optimality,
    compute_tau,
    is_alcuin_deadlocked,
    verify_alcuin_deadlock_certificate,
)
from theories.pair_exclusion.solver import PairExclusionTheory

_THEORY = PairExclusionTheory()


@pytest.mark.parametrize("edges, expected", [
    ([], 0),
    ([("W", "G"), ("G", "C")], 1),                                              # WGC chain (path P_3)
    ([("B", "A"), ("B", "C")], 1),                                              # star K_1_2 -- center covers all edges
    ([("X", "K"), ("K", "T"), ("T", "V")], 2),                                  # path P_4
    ([("A", "B"), ("C", "D")], 2),                                              # two disjoint edges 2K_2
    ([("A", "C"), ("A", "D"), ("A", "F"), ("B", "C"), ("B", "D"), ("B", "F")], 2),  # K_2_3 asymmetric bipartition
    ([("A", "B"), ("B", "C"), ("C", "D"), ("D", "E"), ("E", "F"), ("F", "A")], 3),  # even cycle C_6
    ([("A", "B")], 1),                                                          # single edge
])
def test_compute_tau(edges, expected):
    G = nx.Graph()
    G.add_edges_from(edges)
    assert compute_tau(G) == expected


def test_compute_tau_non_bipartite_raises():
    G = nx.Graph()
    G.add_edges_from([("A", "B"), ("B", "C"), ("C", "A")])  # triangle
    with pytest.raises(ValueError, match="not bipartite"):
        compute_tau(G)


@pytest.mark.parametrize("name, objects, predation", [
    ("triangle C_3",      ["E","A","B","C"],         [["A","B"],["B","C"],["A","C"]]),
    ("pentagon C_5",      ["E","A","B","C","D","F"],  [["A","B"],["B","C"],["C","D"],["D","F"],["F","A"]]),
])
def test_prefilter_rejects_non_bipartite(name, objects, predation):
    # prefilter() must return False for any odd-cycle predation graph.
    spec = {"objects": objects, "escort": "E", "predation": predation, "target_tau": 1}
    assert not _THEORY.prefilter(spec)


@pytest.mark.parametrize("name, leaves", [
    ("K_1_3", ["B", "C", "D"]),
    ("K_1_4", ["B", "C", "D", "F"]),
])
def test_prefilter_rejects_k1k_alcuin(name, leaves):
    # K_1,k stars (k>=3) at tau=1 are provably UNSAT (Q2). Prefilter rejects
    # before solver, saving the full BFS/Z3 call.
    objects = ["E", "A"] + leaves
    predation = [["A", l] for l in leaves]
    spec = {"objects": objects, "escort": "E", "predation": predation, "target_tau": 1}
    assert not _THEORY.prefilter(spec)


def test_prefilter_passes_star_at_tau2():
    # K_1,3 + one extra edge raises tau to 2; Alcuin check must NOT fire at target_tau=2.
    # edges: A-B, A-C, A-D, D-F  ->  tau=2 (vertex cover {A, D})
    spec = {
        "objects": ["E", "A", "B", "C", "D", "F"], "escort": "E",
        "predation": [["A", "B"], ["A", "C"], ["A", "D"], ["D", "F"]],
        "target_tau": 2,
    }
    assert _THEORY.prefilter(spec)


def test_prefilter_missing_key_raises():
    # spec missing 'escort' must raise KeyError, not crash with AttributeError or return wrong value
    spec = {"objects": ["E", "A", "B"], "predation": [], "target_tau": 0}
    with pytest.raises(KeyError, match="escort"):
        _THEORY.prefilter(spec)


def test_can_split_sub_capacity_partition():
    # n=4, capacity=3, predation forces partition {A,C}+{B,D} of size 2 each.
    # Old code only tried size-3 subsets and returned False incorrectly.
    non_escort = ["A", "B", "C", "D"]
    predation = [("A", "B"), ("C", "D")]
    assert can_split(non_escort, predation, capacity=3) is True


def test_can_split_local_copies_agree():
    # build_annotated_catalog._can_split must produce the same result as prefilter.can_split
    # for the sub-capacity case that was previously broken.
    non_escort = ["A", "B", "C", "D"]
    predation = [("A", "B"), ("C", "D")]
    assert can_split(non_escort, predation, 3) == _catalog_can_split(non_escort, predation, 3)


def test_can_split_no_valid_partition():
    # K_4 predation (complete bipartite K_2,2): can_split at capacity=2 is True
    # (partition {A,B} + {C,D} -- but A-C, A-D, B-C, B-D are all edges, so
    # no independent set of size 2 exists on either side).
    # A-C, A-D, B-C, B-D: {A,B} has no internal edges; {C,D} has no internal edges.
    # Actually this IS a valid split. Adjust to a case that fails.
    # Use a triangle-free graph where no 2-partition exists:
    # Path A-B-C-D-E (bipartite), capacity=2, n=5: valid split {A,C,E}+{B,D} is size 3+2
    # but capacity=2 -- no 2+3 split works. Returns False.
    non_escort = ["A", "B", "C", "D", "E"]
    predation = [("A", "B"), ("B", "C"), ("C", "D"), ("D", "E")]
    assert can_split(non_escort, predation, capacity=2) is False


def test_classify_empty_predation_requires_capacity_one():
    # tau=0, capacity=2: empty-predation theorem must NOT fire; cert falls through to bfs_frontier.
    spec = {
        "objects": ["E", "A", "B", "C", "D", "F"],
        "escort": "E",
        "predation": [],
        "capacity": 2,
        "start": {"E": "L", "A": "L", "B": "L", "C": "L", "D": "L", "F": "L"},
        "goal":  {"E": "R", "A": "R", "B": "R", "C": "R", "D": "R", "F": "R"},
        "target_tau": 0,
    }
    cert = classify_optimality(
        tau=0, L_min=5, regime="shuttle", predation=[], split=False, n_cargo=5, spec=spec
    )
    assert cert["type"] == "bfs_frontier"
    assert cert.get("theorem") != "Q7"


def test_classify_q1_requires_n_gt_capacity():
    # split=True but n=2, capacity=3: Q1 must NOT fire (n <= capacity).
    # Falls through to bfs_frontier.
    spec = {
        "objects": ["E", "A", "B"],
        "escort": "E",
        "predation": [],
        "capacity": 3,
        "start": {"E": "L", "A": "L", "B": "L"},
        "goal":  {"E": "R", "A": "R", "B": "R"},
        "target_tau": 0,
    }
    cert = classify_optimality(
        tau=0, L_min=1, regime="split", predation=[], split=True, n_cargo=2, spec=spec
    )
    assert cert.get("theorem") != "Q1"
    assert cert["proven_lower_bound"] == cert["witness_length"]


def test_bfs_frontier_raises_on_unsat():
    # UNSAT spec: single predation pair A-B at capacity 1 with no escort supervision.
    # start all L, goal all R, cap=1; A and B can never cross together without escort --
    # make it UNSAT by using a star K_1,3 which has no solution at cap=1 (Alcuin > 1).
    spec = {
        "objects": ["E", "A", "B", "C", "D"],
        "escort": "E",
        "predation": [["A", "B"], ["A", "C"], ["A", "D"]],
        "capacity": 1,
        "start": {"E": "L", "A": "L", "B": "L", "C": "L", "D": "L"},
        "goal":  {"E": "R", "A": "R", "B": "R", "C": "R", "D": "R"},
    }
    with pytest.raises(ValueError, match="BFS exhausted"):
        _bfs_frontier_sizes(spec)


def test_bfs_frontier_closure_returns_sizes_on_unsat():
    spec = {
        "objects": ["E", "A", "B", "C", "D"],
        "escort": "E",
        "predation": [["A", "B"], ["A", "C"], ["A", "D"]],
        "capacity": 1,
        "start": {"E": "L", "A": "L", "B": "L", "C": "L", "D": "L"},
        "goal":  {"E": "R", "A": "R", "B": "R", "C": "R", "D": "R"},
    }
    sizes = _bfs_frontier_closure(spec)
    assert isinstance(sizes, list) and len(sizes) > 0
    assert all(isinstance(s, int) and s > 0 for s in sizes)


def test_bfs_frontier_closure_raises_on_sat():
    spec = {
        "objects": ["E", "A", "B"],
        "escort": "E",
        "predation": [["A", "B"]],
        "capacity": 1,
        "start": {"E": "L", "A": "L", "B": "L"},
        "goal":  {"E": "R", "A": "R", "B": "R"},
    }
    with pytest.raises(ValueError, match="puzzle is SAT"):
        _bfs_frontier_closure(spec)


def test_is_alcuin_deadlocked_tier1_k3_7():
    # K_3,7: Left={A,B,C}, Right={X1..X7}, each Xi adjacent to all of A,B,C.
    # tau=3, threshold=7. Core {A,B,C}: shared={X1..X7}, score=7 = threshold.
    # Vertex cover check: each Xi has all neighbours in {A,B,C} -> valid.
    right = [f"X{i}" for i in range(1, 8)]
    predation = [(a, x) for a in ["A", "B", "C"] for x in right]
    assert is_alcuin_deadlocked(predation, tau=3)


def test_is_alcuin_not_deadlocked_k3_3():
    # K_3,3: tau=3, threshold=7. Core {A,B,C}: shared={X,Y,Z}, score=3 < 7.
    # Tier 2/3 also does not fire (all pair-scores=3, min_pair<5). Returns False.
    predation = [(a, x) for a in ["A", "B", "C"] for x in ["X", "Y", "Z"]]
    assert not is_alcuin_deadlocked(predation, tau=3)


def test_prefilter_accepts_subset_contract_spec():
    # P4 [spec-contract-layering]: prefilter requires only {objects, escort, predation}.
    # capacity, start, and goal are full-contract fields enforced only by solve.
    spec = {
        "objects": ["wolf", "goat", "cabbage"],
        "escort": "wolf",
        "predation": [["wolf", "goat"]],
    }
    assert _THEORY.prefilter(spec) is True


def test_is_alcuin_deadlocked_cross_bipartition_mvc():
    # dualScanBadGraph: two paths 0-1-2 and 3-4-5 joined by 1-4.
    # Its unique minimum vertex cover {1, 4} spans both bipartition sides, so no
    # one-sided MVC exists. Must return False without crashing, and prefilter /
    # can_split handle it cleanly.
    predation = [["0", "1"], ["1", "2"], ["3", "4"], ["4", "5"], ["1", "4"]]
    non_escort = ["0", "1", "2", "3", "4", "5"]
    assert is_alcuin_deadlocked(predation, tau=2) is False
    assert can_split(non_escort, predation, capacity=2) is False
    spec = {
        "objects": ["E"] + non_escort,
        "escort": "E",
        "predation": predation,
        "target_tau": 2,
    }
    assert _THEORY.prefilter(spec) is True


def test_classify_empty_predation_requires_n_ge_1():
    # tau=0, capacity=1, n_cargo=0 must NOT trigger Q7 (would yield lb = -1).
    spec = {
        "objects": ["E"],
        "escort": "E",
        "predation": [],
        "capacity": 1,
        "start": {"E": "L"},
        "goal": {"E": "R"},
        "target_tau": 0,
    }
    cert = classify_optimality(
        tau=0, L_min=1, regime="shuttle", predation=[], split=False, n_cargo=0, spec=spec
    )
    assert cert.get("theorem") != "Q7"
    assert cert["type"] == "bfs_frontier"
    assert cert["proven_lower_bound"] == 1


@pytest.mark.parametrize("bad_spec", [
    "not-a-dict",
    {"objects": [["E"], "A"], "escort": "A", "predation": []},
    {"objects": ["E", "A"], "escort": [], "predation": []},
    {"objects": ["E", "A", "B"], "escort": "E", "predation": [[{}, "A"]]},
    {"objects": ["E", "A", "B"], "escort": "E", "predation": [["A", "A"]]},
    {"objects": ["E", "A", "B"], "escort": "E", "predation": [["A", "B"]], "target_tau": True},
    {"objects": ["E", "A", "B"], "escort": "E", "predation": [["A", "B"]], "target_tau": False},
    {"objects": ["E", "A", "B"], "escort": "E", "predation": [["A", "B"]], "target_tau": -1},
])
def test_prefilter_boundary_rejects_malformed_inputs(bad_spec):
    with pytest.raises(ValueError):
        _THEORY.prefilter(bad_spec)


def test_is_alcuin_deadlocked_tau4_deadlocked_and_solvable():
    hubs = ["h1", "h2", "h3", "h4"]
    sats9 = [f"s{i}" for i in range(9)]
    k4_9 = [(h, s) for h in hubs for s in sats9]
    k4_9_sparse = [
        (h, s)
        for h, s in k4_9
        if (h, s) not in {("h1", "s0"), ("h1", "s1"), ("h2", "s2"), ("h2", "s3"), ("h3", "s4")}
    ]
    k4_8 = [(h, s) for h in hubs for s in sats9[:8]]

    assert is_alcuin_deadlocked(k4_9, tau=4) is True
    assert is_alcuin_deadlocked(k4_9_sparse, tau=4) is True
    assert is_alcuin_deadlocked(k4_8, tau=4) is False


@pytest.mark.parametrize("edges, tau", [
    ([("c1", "a1"), ("c1", "a2"), ("c1", "a3"), ("c2", "b1"), ("c2", "b2"), ("c2", "b3")], 2),
    ([("c1", "a1"), ("c1", "a2"), ("c2", "b1"), ("c2", "b2"), ("c2", "b3")], 2),
    ([("c1", "a1"), ("c1", "a2"), ("c2", "b1"), ("c2", "b2")], 2),
])
def test_is_alcuin_deadlocked_disconnected_bipartite_solvable(edges, tau):
    # Disconnected bipartite graphs with >= 2 edge-components are always solvable at tau:
    # choosing y1 in component 1 and y2 in component 2 gives |N(y1) cap N(y2)| = 0 <= 2.
    # Also exercises cross-color independent unique MVC {c1, c2}.
    assert is_alcuin_deadlocked(edges, tau=tau) is False


@pytest.mark.parametrize("edges, tau", [
    ([("a", "b"), ("b", "c"), ("c", "d")], 2),                                  # P_4
    ([("a", "b"), ("b", "c"), ("c", "d"), ("d", "a")], 2),                      # C_4
    ([("a", "b"), ("b", "c"), ("c", "d"), ("d", "e"), ("e", "f"), ("f", "a")], 3),  # C_6
])
def test_is_alcuin_deadlocked_multiple_mvcs_return_false(edges, tau):
    assert is_alcuin_deadlocked(edges, tau=tau) is False


def test_is_alcuin_deadlocked_cross_bipartition_bridged_k13():
    # Bridged K_{1,3} + K_{1,3} via center-to-center edge (c1, c2):
    # unique MVC is {c1, c2}, which is NOT independent -> solvable -> False.
    edges = [
        ("c1", "a1"), ("c1", "a2"), ("c1", "a3"),
        ("c2", "b1"), ("c2", "b2"), ("c2", "b3"),
        ("c1", "c2"),
    ]
    assert is_alcuin_deadlocked(edges, tau=2) is False


def test_is_alcuin_deadlocked_preconditions_and_non_bipartite():
    k1_3 = [("c", "a"), ("c", "b"), ("c", "d")]
    assert is_alcuin_deadlocked(k1_3, tau=0) is False
    assert is_alcuin_deadlocked([], tau=1) is False
    assert is_alcuin_deadlocked(k1_3, tau=2) is False
    assert is_alcuin_deadlocked([("a", "b"), ("c", "d")], tau=1) is False

    triangle = [("a", "b"), ("b", "c"), ("c", "a")]
    with pytest.raises(ValueError, match="not bipartite"):
        is_alcuin_deadlocked(triangle, tau=1)


def test_is_alcuin_deadlocked_arbitrary_hashable_vertices():
    # Mix ints and tuple nodes to verify deterministic sorting and tag isolation.
    edges = [(0, ("leaf", i)) for i in range(3)]
    assert is_alcuin_deadlocked(edges, tau=1) is True
    cert = alcuin_deadlock_certificate(edges, tau=1)
    assert cert is not None
    assert verify_alcuin_deadlock_certificate(edges, tau=1, cert=cert) is True


def test_alcuin_deadlock_certificate_roundtrip_and_sat_none():
    k2_5 = [(h, s) for h in ["h1", "h2"] for s in ["s1", "s2", "s3", "s4", "s5"]]
    cert = alcuin_deadlock_certificate(k2_5, tau=2)
    assert cert is not None
    assert cert["algorithm"] == "csorba_bipartite_mincut"
    assert cert["tau"] == 2
    assert cert["threshold"] == 5
    assert cert["unique_mvc"] == ["h1", "h2"]
    assert len(cert["pair_certificates"]) == 3

    serialized = json.dumps(cert)
    assert serialized.isascii()
    reloaded = json.loads(serialized)
    assert verify_alcuin_deadlock_certificate(k2_5, tau=2, cert=reloaded) is True

    k2_4 = [(h, s) for h in ["h1", "h2"] for s in ["s1", "s2", "s3", "s4"]]
    assert alcuin_deadlock_certificate(k2_4, tau=2) is None


def test_verify_alcuin_deadlock_certificate_accepts_swapped_pair_order():
    k2_5 = [(h, s) for h in ["h1", "h2"] for s in ["s1", "s2", "s3", "s4", "s5"]]
    cert = alcuin_deadlock_certificate(k2_5, tau=2)
    assert cert is not None
    # Replace the ("h1", "h2") pair cert with ("h2", "h1") computed legitimately.
    swapped = copy.deepcopy(cert)
    for idx, entry in enumerate(swapped["pair_certificates"]):
        if entry["y1"] == "h1" and entry["y2"] == "h2":
            # Swap S->A and B->T pinning in the flow edges for ("h2", "h1") by
            # mirroring edge direction roles? Easier: swap vertex names in K2,5 (symmetric).
            new_edges = []
            for u_tag, v_tag, amt in entry["flow_edges"]:
                new_u = [u_tag[0], "h2" if u_tag[1] == "h1" else ("h1" if u_tag[1] == "h2" else u_tag[1])]
                new_v = [v_tag[0], "h2" if v_tag[1] == "h1" else ("h1" if v_tag[1] == "h2" else v_tag[1])]
                new_edges.append([new_u, new_v, amt])
            swapped["pair_certificates"][idx] = {
                "y1": "h2",
                "y2": "h1",
                "flow_value": entry["flow_value"],
                "flow_edges": new_edges,
            }
    assert verify_alcuin_deadlock_certificate(k2_5, tau=2, cert=swapped) is True


def test_verify_alcuin_deadlock_certificate_rejects_tampering():
    k2_5 = [(h, s) for h in ["h1", "h2"] for s in ["s1", "s2", "s3", "s4", "s5"]]
    cert = alcuin_deadlock_certificate(k2_5, tau=2)
    assert cert is not None

    # Malformed top-level types
    for bad in [None, "bad", [], 123, {}]:
        assert verify_alcuin_deadlock_certificate(k2_5, tau=2, cert=bad) is False

    # Missing pair
    missing_pair = copy.deepcopy(cert)
    missing_pair["pair_certificates"].pop()
    assert verify_alcuin_deadlock_certificate(k2_5, tau=2, cert=missing_pair) is False

    # Duplicate pair
    dup_pair = copy.deepcopy(cert)
    dup_pair["pair_certificates"][-1] = copy.deepcopy(dup_pair["pair_certificates"][0])
    assert verify_alcuin_deadlock_certificate(k2_5, tau=2, cert=dup_pair) is False

    # Wrong unique_mvc
    wrong_mvc = copy.deepcopy(cert)
    wrong_mvc["unique_mvc"] = ["h1", "s1"]
    assert verify_alcuin_deadlock_certificate(k2_5, tau=2, cert=wrong_mvc) is False

    # Sub-threshold flow_value
    sub_thresh = copy.deepcopy(cert)
    sub_thresh["pair_certificates"][0]["flow_value"] = 4
    assert verify_alcuin_deadlock_certificate(k2_5, tau=2, cert=sub_thresh) is False

    # Capacity violation on unit-capacity C -> D edge
    cap_violation = copy.deepcopy(cert)
    mutated = False
    for edge in cap_violation["pair_certificates"][0]["flow_edges"]:
        if edge[0][0] == "C" and edge[1][0] == "D":
            edge[2] = 2
            mutated = True
            break
    assert mutated
    assert verify_alcuin_deadlock_certificate(k2_5, tau=2, cert=cap_violation) is False

    # Flow conservation violation
    non_conserving = copy.deepcopy(cert)
    non_conserving["pair_certificates"][0]["flow_edges"].pop()
    assert verify_alcuin_deadlock_certificate(k2_5, tau=2, cert=non_conserving) is False

    # Forged non-edge A -> C (add a missing predation edge inside flow_edges)
    k2_5_plus = k2_5 + [("h2", "s6")]
    cert_plus = alcuin_deadlock_certificate(k2_5_plus, tau=2)
    assert cert_plus is not None
    forged_non_edge = copy.deepcopy(cert_plus)
    forged_non_edge["pair_certificates"][0]["flow_edges"].append(
        [["A", "h1"], ["C", "s6"], 1]
    )
    assert verify_alcuin_deadlock_certificate(k2_5_plus, tau=2, cert=forged_non_edge) is False

    # Removing a used predation edge invalidates an existing certificate
    forged_predation = [(h, s) for h, s in k2_5 if (h, s) != ("h1", "s1")]
    assert verify_alcuin_deadlock_certificate(forged_predation, tau=2, cert=cert) is False

    # Unhashable payload inside flow_edges should return False cleanly, not crash
    bad_payload = copy.deepcopy(cert)
    bad_payload["pair_certificates"][0]["flow_edges"][0][0] = ["A", {"bad": 1}]
    assert verify_alcuin_deadlock_certificate(k2_5, tau=2, cert=bad_payload) is False

    # Bool masquerading as flow_value or flow amount
    bool_flow = copy.deepcopy(cert)
    bool_flow["pair_certificates"][0]["flow_edges"][0][2] = True
    assert verify_alcuin_deadlock_certificate(k2_5, tau=2, cert=bool_flow) is False


def test_bfs_frontier_helpers_reject_start_equals_goal():
    spec = {
        "objects": ["F", "W"],
        "escort": "F",
        "start": {"F": "L", "W": "L"},
        "goal": {"F": "L", "W": "L"},
        "predation": [],
        "capacity": 1,
    }
    with pytest.raises(ValueError, match="must differ"):
        _bfs_frontier_sizes(spec)
    with pytest.raises(ValueError, match="must differ"):
        _bfs_frontier_closure(spec)
