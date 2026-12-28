"""
NetworkX state-graph solver for pair_exclusion.

Architecture: construct the full valid state space as a directed graph, then
query it with standard graph algorithms.  Architecturally independent of both
the Z3 SMT solver and the BFS search in solver.py:

  Z3      -- unrolls time-step axioms, asks satisfiability at each horizon T
  BFS     -- explores reachable states level-by-level from start state
  This    -- builds the complete valid-state digraph, then applies library
            shortest-path and path-enumeration algorithms

Used exclusively as an independent agreement check in build_annotated_catalog.py.
Not intended for production puzzle generation: the state graph is O(2^(n+1)),
limiting practical use to offline certification at n<=10.

Validity predicate and move-generation logic are copied verbatim from
solver.py:_bfs_solve to ensure semantic identity.  Any future change to the
canonical rules must be mirrored here and caught by test_solver_nx.py.
"""

from itertools import combinations, product

import networkx as nx

from theories.base import SolveResult
from theories.pair_exclusion.prefilter import (
    build_predation_graph,
    compute_tau_with_matching,
)
from theories.pair_exclusion.valid_state import validate_semantics

_REQUIRED_SPEC_KEYS = ("objects", "escort", "capacity", "start", "goal", "predation")


def _validate_bank_mappings(spec: dict, obj_set: set) -> None:
    for name in ("start", "goal"):
        bank_map = spec[name]
        if not isinstance(bank_map, dict):
            raise TypeError(f"'{name}' must be a dict mapping objects to banks")
        keys_set = set(bank_map.keys())
        if keys_set != obj_set:
            missing_objs = obj_set - keys_set
            extra_objs = keys_set - obj_set
            reasons = []
            if missing_objs:
                reasons.append(f"missing objects {sorted(missing_objs, key=str)}")
            if extra_objs:
                reasons.append(f"unknown objects {sorted(extra_objs, key=str)}")
            raise ValueError(f"'{name}' keys must match objects: {', '.join(reasons)}")
        for o, bank in bank_map.items():
            if not isinstance(bank, str) or bank not in ("L", "R"):
                raise ValueError(f"'{name}[{o}]' must be 'L' or 'R', got '{bank}'")


def _validate_predation(predation: object, obj_set: set, escort: object) -> None:
    if not isinstance(predation, (list, tuple)):
        raise ValueError(f"'predation' must be a sequence, got {type(predation).__name__}")
    for pair in predation:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"Predation edge must be a 2-tuple, got {pair!r}")
        u, v = pair
        try:
            endpoint_missing = u not in obj_set or v not in obj_set
        except TypeError as err:
            raise ValueError(
                f"predation pair ({u!r}, {v!r}) contains unhashable endpoint: {err}"
            ) from err
        if endpoint_missing:
            raise ValueError(f"Predation edge ({u}, {v}) references unknown object")
        if u == escort or v == escort:
            raise ValueError(f"Predation edge ({u}, {v}) must not include escort '{escort}'")
        if u == v:
            raise ValueError(f"Predation edge ({u}, {v}) cannot be a self-loop")


def _validate_spec(spec: dict) -> None:
    if not isinstance(spec, dict):
        raise TypeError(f"spec must be a dict, got {type(spec).__name__}")

    for key in _REQUIRED_SPEC_KEYS:
        if key not in spec:
            raise KeyError(f"Missing required spec key: '{key}'")

    objects = spec["objects"]
    if not isinstance(objects, (list, tuple)) or len(objects) < 2:
        raise ValueError("'objects' must be a sequence with at least 2 identifiers")
    try:
        obj_set = set(objects)
    except TypeError as err:
        raise ValueError(f"'objects' contains unhashable element: {err}") from err
    if len(obj_set) != len(objects):
        raise ValueError("'objects' contains duplicate identifiers")
    escort = spec["escort"]
    try:
        escort_in = escort in obj_set
    except TypeError as err:
        raise ValueError(f"'escort' must be hashable: {err}") from err
    if not escort_in:
        raise ValueError(f"Escort '{escort}' must be a member of objects")

    capacity = spec["capacity"]
    if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:
        raise ValueError(f"'capacity' must be a positive integer, got {capacity!r}")

    _validate_bank_mappings(spec, obj_set)
    if spec["start"] == spec["goal"]:
        raise ValueError("'start' and 'goal' states must differ")
    _validate_predation(spec["predation"], obj_set, escort)
    validate_semantics(spec)


def _state_dict_to_tuple(bank_map: dict, objects: list) -> tuple:
    return tuple(bank_map[o] for o in objects)


def _generate_successors(state: tuple, escort_idx: int, non_escort_indices: list,
                         capacity: int, is_valid_fn) -> list:
    escort_bank = state[escort_idx]
    next_bank = "R" if escort_bank == "L" else "L"
    boardable = [i for i in non_escort_indices if state[i] == escort_bank]
    successors = []
    for size in range(min(capacity, len(boardable)) + 1):
        for subset in combinations(boardable, size):
            moved = set(subset) | {escort_idx}
            candidate = tuple(next_bank if i in moved else state[i] for i in range(len(state)))
            if is_valid_fn(candidate):
                successors.append(candidate)
    return successors


def _build_state_graph(objects: list, escort: str, capacity: int, predation) -> nx.DiGraph:
    assert objects and len(set(objects)) == len(objects), "objects must be non-empty and unique"
    assert escort in objects, "escort must be in objects"
    assert isinstance(capacity, int) and capacity >= 1, "capacity must be >= 1"
    idx = {o: i for i, o in enumerate(objects)}
    assert all(a in idx and b in idx for a, b in predation), "all predation pairs must be in objects"

    escort_idx = idx[escort]
    non_escort_indices = [idx[o] for o in objects if o != escort]
    predation_indices = [(idx[a], idx[b]) for a, b in predation]

    def is_valid(state: tuple) -> bool:
        escort_bank = state[escort_idx]
        for a_idx, b_idx in predation_indices:
            if state[a_idx] != escort_bank and state[a_idx] == state[b_idx]:
                return False
        return True

    valid_states = [
        s for s in (tuple(combo) for combo in product(["L", "R"], repeat=len(objects)))
        if is_valid(s)
    ]

    G = nx.DiGraph()
    G.add_nodes_from(valid_states)
    for state in valid_states:
        for ns in _generate_successors(state, escort_idx, non_escort_indices, capacity, is_valid):
            G.add_edge(state, ns)
    return G


def _count_shortest_paths(G: nx.DiGraph, start: tuple, goal: tuple,
                          d_fwd: dict, L_min: int) -> int:
    _INF = float("inf")
    d_bwd = nx.single_source_shortest_path_length(G.reverse(copy=False), goal)
    dag = nx.DiGraph(
        (u, v) for u, v in G.edges()
        if d_fwd.get(u, _INF) + 1 + d_bwd.get(v, _INF) == L_min
    )
    dag.add_node(start)
    dp = {node: 0 for node in dag.nodes()}
    dp[start] = 1
    for u in nx.topological_sort(dag):
        for v in dag.successors(u):
            dp[v] += dp[u]
    return dp.get(goal, 0)


def _format_witness_model(path: list, objects: list) -> dict:
    return {
        step: {objects[i]: path[step][i] for i in range(len(objects))}
        for step in range(len(path))
    }


def solve_nx(spec: dict) -> SolveResult:
    """Solve a pair_exclusion puzzle using NetworkX graph algorithms.

    Returns a SolveResult with sat, model (step-indexed witness or None), and
    formal_record (tau, L_min, N_paths, sat_certificate or unsat_certificate).

    N_paths is counted via shortest-path DAG DP -- O(V+E), not O(N_paths).
    Suitable for offline certification at n<=10; the state graph is O(2^(n+1)).
    """
    _validate_spec(spec)

    objects = spec["objects"]
    capacity = spec["capacity"]

    G_pred = build_predation_graph(spec)
    tau, matching_pairs = compute_tau_with_matching(G_pred)

    start = _state_dict_to_tuple(spec["start"], objects)
    goal = _state_dict_to_tuple(spec["goal"], objects)
    G = _build_state_graph(objects, spec["escort"], capacity, spec["predation"])

    if start not in G or goal not in G:
        return SolveResult(
            sat=False,
            model=None,
            formal_record={
                "tau": tau,
                "L_min": None,
                "N_paths": None,
                "unsat_certificate": {
                    "type": "boundary_violation",
                    "reason": "start or goal state violates predation invariants",
                },
            },
        )

    d_fwd = nx.single_source_shortest_path_length(G, start)

    if goal not in d_fwd:
        if capacity < tau:
            unsat_cert = {
                "type": "structural",
                "theorem": "Koenig",
                "capacity": capacity,
                "tau": tau,
                "matching": matching_pairs,
                "proof": "maximum matching of size tau(G); cap < tau(G) is structurally UNSAT",
            }
        else:
            unsat_cert = {
                "type": "reachability",
                "capacity": capacity,
                "tau": tau,
                "proof": "no valid path exists from start to goal in the state transition digraph",
            }
        return SolveResult(
            sat=False,
            model=None,
            formal_record={"tau": tau, "L_min": None, "N_paths": None, "unsat_certificate": unsat_cert},
        )

    L_min = d_fwd[goal]
    N_paths = _count_shortest_paths(G, start, goal, d_fwd, L_min)
    path = nx.shortest_path(G, start, goal)
    model = _format_witness_model(path, objects)

    return SolveResult(
        sat=True,
        model=model,
        formal_record={
            "tau": tau,
            "L_min": L_min,
            "N_paths": N_paths,
            "sat_certificate": "SAT",
        },
    )
