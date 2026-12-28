"""
Prefilter and structural analysis for pair_exclusion puzzles.

Responsibilities:
  - prefilter: gate on bipartiteness and target tau before the solver runs
  - build_predation_graph / compute_tau: shared graph primitives used by solver.py
  - can_split: Q1 structural check (independent-set partition -> L_min = 3)
  - is_alcuin_deadlocked: exact Csorba-Hurkens-Woeginger (2010/2012) s-t min-cut
    deadlock criterion for bipartite graphs at arbitrary tau
  - alcuin_deadlock_certificate / verify_alcuin_deadlock_certificate:
    dual max-flow UNSAT certificate generation and independent verification
  - classify_optimality: routes solved puzzles to a named theorem (Q1/Q7/Q8) or
    falls back to a BFS frontier fingerprint for unclassified cases
"""

from collections import defaultdict
from itertools import combinations
from typing import Any

import networkx as nx

# Q-theorem registry -- structural lower-bound theorems used by classify_optimality().
# Each entry: condition that triggers the theorem, the L_min bound, and proof status.
# Derivations and theorem summary: docs/theories/pair_exclusion.md
# (companion Lean 4 formal proofs are maintained separately).
# Note on Q14 (Slack Ladder Principle): Lean 4 proves the equivalence with FwdNonempty
# and closes non-bipartite graphs (fwdNonempty_of_not_bipartite, slack_ladder_of_not_bipartite)
# and L_min <= 7 (1 <= k <= 4, n >= 1: fwdNonempty_of_isLmin_le_seven, slack_ladder_le_seven);
# bipartite L_min >= 9 remains open.
_STRUCTURAL_THEOREMS = {
    "Q1": {
        "condition": "non-escort objects split into two independent sets each of size <= capacity",
        "bound": "L_min = 3",
        "status": "proved",
        "scope": "all n, bipartite G, capacity = tau(G) >= 1 (Lean 4 bipartite_lmin_three_iff_canSplit)",
    },
    "Q7": {
        "condition": "predation graph is empty (tau = 0, no edges)",
        "bound": "L_min = 2n - 1",
        "status": "proved",
        "scope": "all n >= 1, capacity = 1 (Lean 4 empty_lmin; L_min = 1 at n = 0 via empty_lmin_zero)",
    },
    "Q8": {
        "condition": "tau = 1, shuttle regime; K_{1,1} (1 edge): L_min = 2n-1; K_{1,2} (2 edges): L_min = 2n+1 (K_{1,k} k>=3 unsolvable at C=1)",
        "bound": "L_min = 2n-1 (K_{1,1}) or 2n+1 (K_{1,2})",
        "status": "proved",
        "scope": "all n >= 2 (K_{1,1}, Lean 4 k11_lmin) and n >= 3 (K_{1,2}, Lean 4 k12_lmin), bipartite G, capacity = tau(G) = 1; N_paths = 2(n-2)! confirmed n = 4..8",
    },
}

def _validate_prefilter_spec(spec: dict) -> None:
    """Validate the subset contract {objects, escort, predation} and optional target_tau (P4/R7)."""
    if not isinstance(spec, dict):
        raise ValueError(f"prefilter: spec must be a dict, got {type(spec).__name__}")
    for key in ("objects", "escort", "predation"):
        if key not in spec:
            raise KeyError(f"prefilter: required key '{key}' missing from spec")

    objects = spec["objects"]
    if not isinstance(objects, (list, tuple)) or not objects:
        raise ValueError("prefilter: 'objects' must be a non-empty list or tuple")
    try:
        obj_set = set(objects)
    except TypeError as err:
        raise ValueError(f"prefilter: 'objects' contains unhashable element: {err}") from err
    if len(obj_set) != len(objects):
        raise ValueError("prefilter: 'objects' must contain unique identifiers")

    escort = spec["escort"]
    try:
        escort_in = escort in obj_set
    except TypeError as err:
        raise ValueError(f"prefilter: 'escort' must be hashable: {err}") from err
    if not escort_in:
        raise ValueError(f"prefilter: escort {escort!r} not in 'objects'")

    predation = spec["predation"]
    if not isinstance(predation, (list, tuple)):
        raise ValueError(f"prefilter: 'predation' must be a sequence, got {type(predation).__name__}")
    for pair in predation:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"prefilter: predation pair must be a 2-element sequence, got {pair!r}")
        u, v = pair
        try:
            u_in = u in obj_set
            v_in = v in obj_set
        except TypeError as err:
            raise ValueError(f"prefilter: predation endpoints must be hashable: {pair!r}") from err
        if not u_in or not v_in:
            raise ValueError(f"prefilter: predation pair {pair!r} references unknown object")
        if u == v:
            raise ValueError(f"prefilter: predation pair {pair!r} cannot be a self-loop")

    if "target_tau" in spec:
        target_tau = spec["target_tau"]
        if isinstance(target_tau, bool) or not isinstance(target_tau, int) or target_tau < 0:
            raise ValueError(f"prefilter: 'target_tau' must be a non-negative integer, got {target_tau!r}")


def build_predation_graph(spec: dict) -> nx.Graph:
    _validate_prefilter_spec(spec)
    escort = spec["escort"]
    objects = set(spec["objects"]) - {escort}
    G = nx.Graph()
    G.add_nodes_from(objects)
    for a, b in spec["predation"]:
        if a != escort and b != escort:
            G.add_edge(a, b)
    return G


def compute_tau(G: nx.Graph) -> int:
    # Konig's theorem: min vertex cover == max matching on bipartite graphs.
    # top_nodes is derived from a 2-coloring so disconnected graphs (routine
    # in generator output) don't raise AmbiguousSolution.
    if G.number_of_edges() == 0:
        return 0
    if not nx.is_bipartite(G):
        raise ValueError("Predation graph is not bipartite; tau is undefined.")
    color = nx.bipartite.color(G)
    top_nodes = {n for n, c in color.items() if c == 0}
    matching = nx.bipartite.maximum_matching(G, top_nodes=top_nodes)
    return len(matching) // 2


def compute_tau_with_matching(G: nx.Graph) -> tuple:
    """Return (tau, matching_pairs) where matching_pairs is the Konig UNSAT certificate.

    matching_pairs is a list of [u, v] edges forming the maximum matching -- tau(G)
    vertex-disjoint predation pairs that cannot all be separated at capacity tau-1.
    Empty list when tau=0 (no edges).
    """
    if G.number_of_edges() == 0:
        return 0, []
    if not nx.is_bipartite(G):
        raise ValueError("Predation graph is not bipartite; tau is undefined.")
    color = nx.bipartite.color(G)
    top_nodes = {n for n, c in color.items() if c == 0}
    matching = nx.bipartite.maximum_matching(G, top_nodes=top_nodes)
    pairs = [[u, v] for u, v in matching.items() if u in top_nodes]
    return len(pairs), pairs


def can_split(non_escort, predation, capacity):
    """True iff non_escort partitions into two independent sets each of size <= capacity.
    Proved equivalent to L_min=3 at cap=tau(G) >= 1 on bipartite G for all n (Q1; requires 2*cap <= n).
    """
    n_cargo = len(non_escort)
    if n_cargo <= capacity:
        return True
    pred_edges = {frozenset(p) for p in predation}
    for k in range(n_cargo - capacity, capacity + 1):
        for s1 in combinations(non_escort, k):
            s1_set = set(s1)
            s2_set = set(non_escort) - s1_set
            if len(s2_set) > capacity:
                continue
            if any(frozenset([a, b]) in pred_edges for a, b in combinations(s1_set, 2)):
                continue
            if any(frozenset([a, b]) in pred_edges for a, b in combinations(s2_set, 2)):
                continue
            return True
    return False


def min_split_capacity(G: nx.Graph) -> int:
    """Exact minimum capacity C >= 1 such that vertices split into 2 independent sets <= C.

    Assumes G is bipartite. Returns 0 if G has no nodes.
    """
    n = G.number_of_nodes()
    if n == 0:
        return 0
    reachable = {0}
    for comp in nx.connected_components(G):
        sub = G.subgraph(comp)
        if sub.number_of_edges() == 0:
            a, b = 0, 1
        else:
            color = nx.bipartite.color(sub)
            c0 = sum(1 for v in comp if color[v] == 0)
            c1 = len(comp) - c0
            a, b = (c0, c1) if c0 <= c1 else (c1, c0)
        reachable = {s + a for s in reachable} | {s + b for s in reachable}
    return min(max(s, n - s) for s in reachable)


_FLOW_SOURCE: tuple[str, None] = ("__S__", None)
_FLOW_SINK: tuple[str, None] = ("__T__", None)


def _deterministic_sort_key(vertex: Any) -> tuple[str, str]:
    """Deterministic total sort key for arbitrary hashable graph vertices."""
    return (type(vertex).__name__, repr(vertex))


def _alternating_reachable(
    G: nx.Graph,
    primary_side: set[Any],
    matching: dict[Any, Any],
) -> set[Any]:
    """Return vertices reachable via alternating paths from unmatched primary_side nodes."""
    unmatched = [u for u in primary_side if u not in matching]
    visited = set(unmatched)
    stack = list(unmatched)
    while stack:
        u = stack.pop()
        if u in primary_side:
            partner = matching.get(u)
            for v in G.neighbors(u):
                if (u not in matching or v != partner) and v not in visited:
                    visited.add(v)
                    stack.append(v)
        elif u in matching:
            partner = matching[u]
            if partner not in visited:
                visited.add(partner)
                stack.append(partner)
    return visited


def _find_unique_bipartite_mvc(
    G: nx.Graph,
    part_a: set[Any],
    part_b: set[Any],
    matching: dict[Any, Any],
) -> set[Any] | None:
    """Return the unique independent MVC of bipartite G, or None if none exists."""
    z_a = _alternating_reachable(G, part_a, matching)
    k_min_a = (part_a - z_a) | (part_b & z_a)
    z_b = _alternating_reachable(G, part_b, matching)
    k_min_b = (part_b - z_b) | (part_a & z_b)
    if k_min_a != k_min_b:
        return None
    if any(v in k_min_a for u in k_min_a for v in G.neighbors(u)):
        return None
    return k_min_a


def _prepare_csorba_instance(
    predation: Any,
    tau: int,
) -> tuple[nx.Graph, set[Any]] | None:
    """Validate bipartiteness and return (G, unique_independent_mvc) or None."""
    if not isinstance(tau, int) or isinstance(tau, bool) or tau <= 0 or predation is None:
        return None
    G = nx.Graph()
    G.add_edges_from(predation)
    if G.number_of_edges() == 0:
        return None
    try:
        color = nx.bipartite.color(G)
    except nx.NetworkXError as err:
        raise ValueError("Predation graph is not bipartite.") from err
    part_a = {node for node, side in color.items() if side == 0}
    part_b = {node for node, side in color.items() if side == 1}
    matching = nx.bipartite.maximum_matching(G, top_nodes=part_a)
    if len(matching) // 2 != tau:
        return None
    unique_mvc = _find_unique_bipartite_mvc(G, part_a, part_b, matching)
    if unique_mvc is None:
        return None
    return G, unique_mvc


def _build_csorba_flow_network(
    G: nx.Graph,
    unique_mvc: set[Any],
    tau: int,
) -> tuple[nx.DiGraph, list[Any], list[Any], int]:
    """Build the Csorba-Hurkens-Woeginger Section 7.2 {1, inf_cap}-capacity s-t flow network."""
    y_sorted = sorted(unique_mvc, key=_deterministic_sort_key)
    x_nodes = sorted(set(G.nodes()) - unique_mvc, key=_deterministic_sort_key)
    inf_cap = 2 * tau + len(x_nodes) + 1
    flow_graph = nx.DiGraph()
    for y in y_sorted:
        flow_graph.add_edge(_FLOW_SOURCE, ("A", y), capacity=1)
        flow_graph.add_edge(("B", y), _FLOW_SINK, capacity=1)
        for x in sorted(G.neighbors(y), key=_deterministic_sort_key):
            flow_graph.add_edge(("A", y), ("C", x), capacity=inf_cap)
            flow_graph.add_edge(("D", x), ("B", y), capacity=inf_cap)
    for x in x_nodes:
        flow_graph.add_edge(("C", x), ("D", x), capacity=1)
    return flow_graph, y_sorted, x_nodes, inf_cap


def _run_pair_max_flow(
    flow_graph: nx.DiGraph,
    y1: Any,
    y2: Any,
    inf_cap: int,
) -> tuple[int, nx.DiGraph]:
    """Run deterministic Edmonds-Karp max-flow for pinned pair (y1, y2) and restore capacities."""
    flow_graph[_FLOW_SOURCE][("A", y1)]["capacity"] = inf_cap
    flow_graph[("B", y2)][_FLOW_SINK]["capacity"] = inf_cap
    try:
        residual = nx.algorithms.flow.edmonds_karp(flow_graph, _FLOW_SOURCE, _FLOW_SINK)
        return int(residual.graph["flow_value"]), residual
    finally:
        flow_graph[_FLOW_SOURCE][("A", y1)]["capacity"] = 1
        flow_graph[("B", y2)][_FLOW_SINK]["capacity"] = 1


def is_alcuin_deadlocked(predation: Any, tau: int) -> bool:
    """Return True iff bipartite predation graph G is deadlocked at capacity tau.

    Implements the exact polynomial-time Csorba-Hurkens-Woeginger (2010/2012)
    Section 7.2 s-t min-cut characterization for bipartite graphs:
      - Raises ValueError if predation is non-bipartite (with tau > 0).
      - Returns False if tau <= 0, predation is empty, tau(G) != tau, G has >= 2
        distinct minimum vertex covers, or the unique MVC Y* is not independent.
      - Otherwise returns True iff mincut(y1, y2) >= 2*tau + 1 for every pair
        (y1, y2) in Y* x Y*.
    """
    prepared = _prepare_csorba_instance(predation, tau)
    if prepared is None:
        return False
    G, unique_mvc = prepared
    flow_graph, y_sorted, _, inf_cap = _build_csorba_flow_network(G, unique_mvc, tau)
    threshold = 2 * tau + 1
    for i, y1 in enumerate(y_sorted):
        for j in range(i, len(y_sorted)):
            flow_val, _ = _run_pair_max_flow(flow_graph, y1, y_sorted[j], inf_cap)
            if flow_val < threshold:
                return False
    return True


def alcuin_deadlock_certificate(predation: Any, tau: int) -> dict[str, Any] | None:
    """Return a JSON-serializable dual max-flow UNSAT certificate, or None if not deadlocked."""
    prepared = _prepare_csorba_instance(predation, tau)
    if prepared is None:
        return None
    G, unique_mvc = prepared
    flow_graph, y_sorted, _, inf_cap = _build_csorba_flow_network(G, unique_mvc, tau)
    threshold = 2 * tau + 1
    pair_certificates: list[dict[str, Any]] = []
    for i, y1 in enumerate(y_sorted):
        for j in range(i, len(y_sorted)):
            y2 = y_sorted[j]
            flow_val, residual = _run_pair_max_flow(flow_graph, y1, y2, inf_cap)
            if flow_val < threshold:
                return None
            flow_edges = [
                [list(u), list(v), int(residual[u][v]["flow"])]
                for u, v in flow_graph.edges()
                if residual[u][v]["flow"] > 0
            ]
            pair_certificates.append(
                {
                    "y1": y1,
                    "y2": y2,
                    "flow_value": flow_val,
                    "flow_edges": flow_edges,
                }
            )
    return {
        "algorithm": "csorba_bipartite_mincut",
        "tau": tau,
        "threshold": threshold,
        "unique_mvc": list(y_sorted),
        "pair_certificates": pair_certificates,
    }


def _parse_flow_tag(
    tag: Any,
    valid_node_map: dict[tuple[str, type[Any], Any], tuple[str, Any]],
) -> tuple[str, Any] | None:
    """Parse a serialized flow node tag into an internal flow node tuple, or None."""
    if not isinstance(tag, (list, tuple)) or len(tag) != 2:
        return None
    role, payload = tag
    if not isinstance(role, str):
        return None
    try:
        return valid_node_map.get((role, type(payload), payload))
    except TypeError:
        return None


def _build_pair_capacity_map(
    G: nx.Graph,
    y_sorted: list[Any],
    x_nodes: list[Any],
    y1: Any,
    y2: Any,
    inf_cap: int,
) -> dict[tuple[tuple[str, Any], tuple[str, Any]], int]:
    """Build exact edge capacities for pinned pair (y1, y2) without NetworkX max-flow."""
    cap_map: dict[tuple[tuple[str, Any], tuple[str, Any]], int] = {}
    for y in y_sorted:
        cap_map[(_FLOW_SOURCE, ("A", y))] = inf_cap if y == y1 else 1
        cap_map[(("B", y), _FLOW_SINK)] = inf_cap if y == y2 else 1
        for x in G.neighbors(y):
            cap_map[(("A", y), ("C", x))] = inf_cap
            cap_map[(("D", x), ("B", y))] = inf_cap
    for x in x_nodes:
        cap_map[(("C", x), ("D", x))] = 1
    return cap_map


def _accumulate_pair_flow_edges(
    flow_edges: Any,
    valid_node_map: dict[tuple[str, type[Any], Any], tuple[str, Any]],
    cap_map: dict[tuple[tuple[str, Any], tuple[str, Any]], int],
) -> tuple[dict[tuple[str, Any], int], dict[tuple[str, Any], int]] | None:
    """Validate flow edge capacities and return (in_flow, out_flow) maps, or None."""
    if not isinstance(flow_edges, (list, tuple)):
        return None
    in_flow: dict[tuple[str, Any], int] = defaultdict(int)
    out_flow: dict[tuple[str, Any], int] = defaultdict(int)
    seen_edges: set[tuple[tuple[str, Any], tuple[str, Any]]] = set()
    for edge_entry in flow_edges:
        if not isinstance(edge_entry, (list, tuple)) or len(edge_entry) != 3:
            return None
        u_tag, v_tag, flow_amt = edge_entry
        if isinstance(flow_amt, bool) or not isinstance(flow_amt, int) or flow_amt <= 0:
            return None
        u_node = _parse_flow_tag(u_tag, valid_node_map)
        v_node = _parse_flow_tag(v_tag, valid_node_map)
        if u_node is None or v_node is None:
            return None
        edge_key = (u_node, v_node)
        if edge_key in seen_edges:
            return None
        cap = cap_map.get(edge_key)
        if cap is None or flow_amt > cap:
            return None
        seen_edges.add(edge_key)
        out_flow[u_node] += flow_amt
        in_flow[v_node] += flow_amt
    return in_flow, out_flow


def _check_flow_conservation(
    in_flow: dict[tuple[str, Any], int],
    out_flow: dict[tuple[str, Any], int],
    flow_value: int,
    intermediate_nodes: list[tuple[str, Any]],
) -> bool:
    """Verify source/sink totals and strict flow conservation at intermediate nodes."""
    if out_flow.get(_FLOW_SOURCE, 0) != flow_value or in_flow.get(_FLOW_SOURCE, 0) != 0:
        return False
    if in_flow.get(_FLOW_SINK, 0) != flow_value or out_flow.get(_FLOW_SINK, 0) != 0:
        return False
    return all(in_flow.get(node, 0) == out_flow.get(node, 0) for node in intermediate_nodes)


def _validate_cert_header(
    cert: Any,
    tau: int,
    mvc_lookup: dict[tuple[type[Any], Any], int],
) -> list[Any] | None:
    """Validate top-level certificate fields and return pair_certificates, or None."""
    if not isinstance(cert, dict):
        return None
    if cert.get("algorithm") != "csorba_bipartite_mincut":
        return None
    cert_tau = cert.get("tau")
    cert_threshold = cert.get("threshold")
    if isinstance(cert_tau, bool) or not isinstance(cert_tau, int) or cert_tau != tau:
        return None
    if (
        isinstance(cert_threshold, bool)
        or not isinstance(cert_threshold, int)
        or cert_threshold != 2 * tau + 1
    ):
        return None
    cert_mvc = cert.get("unique_mvc")
    if not isinstance(cert_mvc, (list, tuple)) or len(cert_mvc) != tau:
        return None
    seen_mvc: set[int] = set()
    for item in cert_mvc:
        try:
            idx = mvc_lookup.get((type(item), item))
        except TypeError:
            return None
        if idx is None or idx in seen_mvc:
            return None
        seen_mvc.add(idx)
    pair_certs = cert.get("pair_certificates")
    if not isinstance(pair_certs, (list, tuple)):
        return None
    return list(pair_certs)


def _verify_single_pair_certificate(
    G: nx.Graph,
    pair_cert: Any,
    y_sorted: list[Any],
    x_nodes: list[Any],
    inf_cap: int,
    threshold: int,
    mvc_lookup: dict[tuple[type[Any], Any], int],
    valid_node_map: dict[tuple[str, type[Any], Any], tuple[str, Any]],
    intermediate_nodes: list[tuple[str, Any]],
) -> tuple[int, int] | None:
    """Verify one pair certificate and return canonical (min_idx, max_idx), or None."""
    if not isinstance(pair_cert, dict):
        return None
    if "y1" not in pair_cert or "y2" not in pair_cert:
        return None
    raw_y1, raw_y2 = pair_cert["y1"], pair_cert["y2"]
    try:
        i1 = mvc_lookup.get((type(raw_y1), raw_y1))
        i2 = mvc_lookup.get((type(raw_y2), raw_y2))
    except TypeError:
        return None
    if i1 is None or i2 is None:
        return None
    flow_value = pair_cert.get("flow_value")
    if isinstance(flow_value, bool) or not isinstance(flow_value, int) or flow_value < threshold:
        return None
    cap_map = _build_pair_capacity_map(G, y_sorted, x_nodes, y_sorted[i1], y_sorted[i2], inf_cap)
    accum = _accumulate_pair_flow_edges(pair_cert.get("flow_edges"), valid_node_map, cap_map)
    if accum is None:
        return None
    in_flow, out_flow = accum
    if not _check_flow_conservation(in_flow, out_flow, flow_value, intermediate_nodes):
        return None
    return (i1, i2) if i1 <= i2 else (i2, i1)


def verify_alcuin_deadlock_certificate(predation: Any, tau: int, cert: Any) -> bool:
    """Independently verify a dual max-flow UNSAT certificate without calling max-flow."""
    try:
        prepared = _prepare_csorba_instance(predation, tau)
    except ValueError:
        return False
    if prepared is None:
        return False
    G, unique_mvc = prepared
    y_sorted = sorted(unique_mvc, key=_deterministic_sort_key)
    x_nodes = sorted(set(G.nodes()) - unique_mvc, key=_deterministic_sort_key)
    mvc_lookup: dict[tuple[type[Any], Any], int] = {
        (type(y), y): idx for idx, y in enumerate(y_sorted)
    }
    pair_certs = _validate_cert_header(cert, tau, mvc_lookup)
    if pair_certs is None:
        return False
    expected_pairs = tau * (tau + 1) // 2
    if len(pair_certs) != expected_pairs:
        return False

    intermediate_nodes: list[tuple[str, Any]] = (
        [("A", y) for y in y_sorted]
        + [("B", y) for y in y_sorted]
        + [("C", x) for x in x_nodes]
        + [("D", x) for x in x_nodes]
    )
    all_nodes: list[tuple[str, Any]] = [_FLOW_SOURCE, _FLOW_SINK, *intermediate_nodes]
    valid_node_map: dict[tuple[str, type[Any], Any], tuple[str, Any]] = {
        (role, type(payload), payload): (role, payload) for role, payload in all_nodes
    }
    inf_cap = 2 * tau + len(x_nodes) + 1
    threshold = 2 * tau + 1
    seen_pairs: set[tuple[int, int]] = set()
    for pair_cert in pair_certs:
        pair_key = _verify_single_pair_certificate(
            G,
            pair_cert,
            y_sorted,
            x_nodes,
            inf_cap,
            threshold,
            mvc_lookup,
            valid_node_map,
            intermediate_nodes,
        )
        if pair_key is None or pair_key in seen_pairs:
            return False
        seen_pairs.add(pair_key)
    return len(seen_pairs) == expected_pairs


def _bfs_expand(state, ei, n_obj, cap, pred_pairs, idx):
    """Return all valid successor states reachable in one crossing from state."""
    es = state[ei]
    other = "R" if es == "L" else "L"
    same = [i for i in range(n_obj) if i != ei and state[i] == es]
    out = []
    for r in range(0, min(cap, len(same)) + 1):
        for combo in combinations(same, r):
            ns = list(state)
            ns[ei] = other
            for i in combo:
                ns[i] = other
            t = tuple(ns)
            escort_side = t[ei]
            if all(t[idx[a]] != t[idx[b]] or t[idx[a]] == escort_side
                   for a, b in pred_pairs):
                out.append(t)
    return out


def _bfs_frontier_sizes(spec):
    """BFS over puzzle states; return frontier sizes at depths 0..L_min-1."""
    objects = spec["objects"]
    escort = spec["escort"]
    pred_pairs = [(p[0], p[1]) for p in spec["predation"]]
    cap = spec["capacity"]
    idx = {o: i for i, o in enumerate(objects)}
    ei = idx[escort]
    n_obj = len(objects)

    start = tuple(spec["start"][o] for o in objects)
    goal = tuple(spec["goal"][o] for o in objects)
    if start == goal:
        raise ValueError("_bfs_frontier_sizes: start and goal states must differ")

    frontier = {start}
    visited = {start}
    sizes = []
    while goal not in frontier:
        sizes.append(len(frontier))
        nxt = set()
        for s in frontier:
            for ns in _bfs_expand(s, ei, n_obj, cap, pred_pairs, idx):
                if ns not in visited:
                    visited.add(ns)
                    nxt.add(ns)
        if not nxt:
            raise ValueError(
                "_bfs_frontier_sizes: BFS exhausted without reaching goal -- puzzle appears UNSAT"
            )
        frontier = nxt
    return sizes


def _bfs_frontier_closure(spec):
    """BFS over UNSAT puzzle states; return frontier sizes until BFS closes."""
    objects = spec["objects"]
    escort = spec["escort"]
    pred_pairs = [(p[0], p[1]) for p in spec["predation"]]
    cap = spec["capacity"]
    idx = {o: i for i, o in enumerate(objects)}
    ei = idx[escort]
    n_obj = len(objects)

    start = tuple(spec["start"][o] for o in objects)
    goal = tuple(spec["goal"][o] for o in objects)
    if start == goal:
        raise ValueError("_bfs_frontier_closure: start and goal states must differ")

    frontier = {start}
    visited = {start}
    sizes = []
    while frontier:
        if goal in frontier:
            raise ValueError(
                "_bfs_frontier_closure: BFS reached goal -- puzzle is SAT, not UNSAT"
            )
        sizes.append(len(frontier))
        nxt = set()
        for s in frontier:
            for ns in _bfs_expand(s, ei, n_obj, cap, pred_pairs, idx):
                if ns not in visited:
                    visited.add(ns)
                    nxt.add(ns)
        frontier = nxt
    return sizes


def classify_optimality(*, tau, L_min, regime, predation, split, n_cargo, spec):
    """Return the optimality_certificate for a solvable puzzle.

    Routes to a named structural theorem (Q1/Q7/Q8) when one covers the case;
    falls back to a BFS frontier fingerprint for unclassified tau>=2 shuttle cases.
    """
    edge_count = len(predation)
    capacity = spec["capacity"]
    start_banks = set(spec.get("start", {}).values())
    goal_banks = set(spec.get("goal", {}).values())
    is_standard = (start_banks == {"L"} and goal_banks == {"R"}) or (
        start_banks == {"R"} and goal_banks == {"L"}
    )

    if is_standard and split and n_cargo > capacity:
        return {
            "type": "structural",
            "theorem": "Q1",
            "preconditions": {"can_split": True},
            "lower_bound_formula": "3",
            "proven_lower_bound": 3,
            "witness_length": L_min,
            "parity": "odd",
            "claim": "can_split -> L_min = 3 (Q1, proved all n)",
        }

    if is_standard and tau == 0 and capacity == 1 and n_cargo >= 1:
        lb = 2 * n_cargo - 1
        return {
            "type": "structural",
            "theorem": "Q7",
            "preconditions": {"tau": 0, "predation_edge_count": 0},
            "lower_bound_formula": "2 * n - 1",
            "proven_lower_bound": lb,
            "witness_length": L_min,
            "parity": "odd",
            "claim": "Empty predation -> L_min = 2n-1 (Q7, proved all n)",
        }

    if is_standard and tau == 1 and regime == "shuttle" and capacity == 1:
        if edge_count == 1:
            lb = 2 * n_cargo - 1
            return {
                "type": "structural",
                "theorem": "Q8",
                "preconditions": {"tau": 1, "predation_edge_count": 1},
                "lower_bound_formula": "2 * n - 1",
                "proven_lower_bound": lb,
                "witness_length": L_min,
                "parity": "odd",
                "claim": "K_{1,1} predation -> L_min = 2n-1 (Q8/E26, confirmed n=4..8)",
            }
        lb = 2 * n_cargo + 1
        return {
            "type": "structural",
            "theorem": "Q8",
            "preconditions": {"tau": 1, "predation_edge_count_min": 2},
            "lower_bound_formula": "2 * n + 1",
            "proven_lower_bound": lb,
            "witness_length": L_min,
            "parity": "odd",
            "claim": "K_{1,k} (k>=2) predation -> L_min = 2n+1 (Q8/E26, confirmed n=4..8)",
        }

    sizes = _bfs_frontier_sizes(spec)
    return {
        "type": "bfs_frontier",
        "proven_lower_bound": L_min,
        "witness_length": L_min,
        "frontier_sizes": sizes,
        "frontier_store": None,
        "parity": "odd",
    }


def prefilter(spec: dict) -> bool:
    """
    Returns True iff the predation graph is bipartite and tau(G) == spec['target_tau'].
    A theory with no target_tau field returns True unconditionally.
    """
    _validate_prefilter_spec(spec)

    if "target_tau" not in spec:
        return True

    G = build_predation_graph(spec)

    try:
        tau = compute_tau(G)
    except ValueError:
        return False  # non-bipartite predation graph

    if tau != spec["target_tau"]:
        return False
    # K_1,k stars (k>=3) at tau=1 are provably UNSAT (Alcuin > tau).
    # tau=1 means a single vertex covers all edges, i.e. the graph is a pure star.
    # Any pure star with max_degree>=3 has no valid solution at cap=1.
    if tau == 1 and max((d for _, d in G.degree()), default=0) >= 3:
        return False
    return True
