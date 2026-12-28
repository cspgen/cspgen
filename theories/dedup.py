"""Canonicalization, isomorphism-invariant WL fingerprinting, and dedup index.

Provides deterministic problem-only canonicalization, Weisfeiler-Lehman graph
hashing (with and without scalar bounds), and an index for deduplicating
generated specs against held-out catalogs and previously registered specs.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import networkx as nx
from networkx.algorithms.isomorphism import (
    categorical_edge_match,
    categorical_multiedge_match,
    categorical_node_match,
)

from cspgen._paths import data_root
from theories.base import load_theory
from theories.macro_dag import _port_from_slug, _unit_id_from_slug
from theories.temporal_clause_logic.valid_state import (
    MAX_HORIZON as MAX_TEMPORAL_HORIZON,
)

_MACRO_DAG_FORMATS = ("macro_dag", "macro_dag_v1")
_MULTI_BRANCH = object()
_SCALAR_BOUND_KEYS: dict[str, str] = {
    "bipartite_vertex_cover": "k",
    "weighted_exclusion": "budget",
    "pair_exclusion": "capacity",
    "critical_path_scheduling": "deadline",
    "parallel_workflow_cover": "workers",
}


@dataclass(frozen=True)
class SpecFingerprint:
    kind: str  # "single_theory" or "macro_dag"
    theory: str  # theory name or "macro_dag"
    dedup_hash: str  # 64-char hex SHA-256 (isomorphism-invariant, includes scalar bound / edge scale+offset)
    structure_hash: str  # 64-char hex SHA-256 (isomorphism-invariant, excludes scalar bound)
    exact_hash: str  # 64-char hex SHA-256 (normalized JSON of problem-defining fields)
    unit_hashes: dict[str, str]  # {} for single_theory; {unit_id: unit_fp.dedup_hash} for macro_dag


def _canon_float(value: int | float | str) -> str:
    """Format a finite numeric scalar to fixed 9-decimal canonical string."""
    if isinstance(value, bool):
        raise ValueError(f"Expected finite int or float (not bool), got {value!r}")
    if isinstance(value, str):
        try:
            fval = float(value)
        except ValueError as err:
            raise ValueError(f"Expected finite int or float, got {value!r}") from err
    elif isinstance(value, (int, float)):
        fval = float(value)
    else:
        raise ValueError(f"Expected finite int or float (not bool), got {value!r}")
    if not math.isfinite(fval):
        raise ValueError(f"Expected finite value, got {value!r}")
    rounded = round(fval, 9)
    if rounded == 0.0:
        rounded = 0.0
    return f"{rounded:.9f}"


def _sha256_json(payload: Any) -> str:
    """Return 64-char hex SHA-256 digest of canonical ASCII JSON serialization."""
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def _canon_int(value: Any, context: str) -> int:
    """Require an exact non-bool int value."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"{context}: expected exact int (not bool/float/str), got {value!r}"
        )
    return value


def _sorted_unique_strings(items: list[Any] | tuple[Any, ...]) -> list[str]:
    """Return sorted unique string representations, rejecting mixed-type collisions."""
    if not isinstance(items, (list, tuple)):
        raise ValueError(
            f"Expected list or tuple of entities, got {type(items).__name__}"
        )
    seen: dict[str, tuple[type[Any], Any]] = {}
    for item in items:
        key = str(item)
        prev = seen.get(key)
        if prev is None:
            seen[key] = (type(item), item)
        elif prev[0] is not type(item) or prev[1] != item:
            raise ValueError(
                f"Mixed-type entity collision on {key!r}: {prev[1]!r} vs {item!r}"
            )
    return sorted(seen)


def _normalize_entity_dict(raw_map: dict[Any, Any], context: str) -> dict[str, Any]:
    """Normalize dict keys to str, rejecting mixed-type key collisions."""
    if not isinstance(raw_map, dict):
        raise ValueError(f"{context}: expected dict, got {type(raw_map).__name__}")
    out: dict[str, Any] = {}
    seen: dict[str, tuple[type[Any], Any]] = {}
    for raw_key, val in raw_map.items():
        key = str(raw_key)
        prev = seen.get(key)
        if prev is None:
            seen[key] = (type(raw_key), raw_key)
            out[key] = val
        elif prev[0] is not type(raw_key) or prev[1] != raw_key:
            raise ValueError(
                f"{context}: mixed-type key collision on {key!r}: {prev[1]!r} vs {raw_key!r}"
            )
    return out


def _validate_pair_endpoints(
    pairs: list[list[str]],
    valid_nodes: set[str],
    context: str,
) -> None:
    """Reject any pair whose endpoints are absent from valid_nodes."""
    for u, v in pairs:
        if u not in valid_nodes or v not in valid_nodes:
            raise ValueError(
                f"{context}: pair [{u!r}, {v!r}] references unknown node(s)"
            )


def _sorted_undirected_pairs(pairs: list[Any] | tuple[Any, ...]) -> list[list[str]]:
    """Return sorted unique undirected [min(u, v), max(u, v)] string pairs."""
    unique: set[tuple[str, str]] = set()
    for pair in pairs:
        if isinstance(pair[0], bool) or isinstance(pair[1], bool):
            raise ValueError(f"Boolean endpoint not allowed in pair {pair!r}")
        u = str(pair[0])
        v = str(pair[1])
        unique.add((u, v) if u <= v else (v, u))
    return [[u, v] for u, v in sorted(unique)]


def _sorted_directed_pairs(pairs: list[Any] | tuple[Any, ...]) -> list[list[str]]:
    """Return sorted unique directed [str(u), str(v)] pairs."""
    unique: set[tuple[str, str]] = set()
    for pair in pairs:
        if isinstance(pair[0], bool) or isinstance(pair[1], bool):
            raise ValueError(f"Boolean endpoint not allowed in pair {pair!r}")
        unique.add((str(pair[0]), str(pair[1])))
    return [[u, v] for u, v in sorted(unique)]


def _canonicalize_binary_clause(
    clause: dict[str, Any] | list[Any],
) -> tuple[tuple[str, bool], ...]:
    """Convert a binary_clause_logic clause into a sorted deduplicated 2-CNF tuple."""
    if isinstance(clause, list):
        return tuple(sorted({(str(item[0]), bool(item[1])) for item in clause}))
    ctype = clause.get("type")
    if ctype == "assertion":
        lit = clause["lit"]
        lits = {(str(lit["var"]), bool(lit["negated"]))}
    elif ctype == "disjunction":
        lits = {(str(item["var"]), bool(item["negated"])) for item in clause["literals"]}
    elif ctype == "implication":
        ante = clause["ante"]
        cons = clause["cons"]
        lits = {
            (str(ante["var"]), not bool(ante["negated"])),
            (str(cons["var"]), bool(cons["negated"])),
        }
    else:
        raise ValueError(f"Unknown binary_clause_logic clause type: {ctype!r}")
    return tuple(sorted(lits))


def _validate_temporal_horizon(horizon: object, context: str) -> int:
    """Validate that a temporal horizon is a non-bool int in 1..MAX_TEMPORAL_HORIZON."""
    if (
        isinstance(horizon, bool)
        or not isinstance(horizon, int)
        or horizon < 1
        or horizon > MAX_TEMPORAL_HORIZON
    ):
        raise ValueError(
            f"{context}: 'horizon' must be an int in 1..{MAX_TEMPORAL_HORIZON} "
            f"(bool excluded), got {horizon!r}"
        )
    return horizon


def _canonicalize_temporal_clause(
    clause: dict[str, Any] | list[Any],
    horizon: int,
) -> list[tuple[tuple[str, int, bool], ...]]:
    """Expand and convert a temporal_clause_logic clause into canonical 2-CNF tuples."""
    horizon = _validate_temporal_horizon(horizon, "_canonicalize_temporal_clause")
    if isinstance(clause, list):
        return [
            tuple(
                sorted(
                    {
                        (str(item[0]), _canon_int(item[1], "temporal_clause.step"), bool(item[2]))
                        for item in clause
                    }
                )
            )
        ]
    ctype = clause.get("type")
    if ctype == "assertion":
        lit = clause["lit"]
        steps = (
            (_canon_int(lit["step"], "temporal_clause.assertion.step"),)
            if "step" in lit
            else range(horizon + 1)
        )
        return [((str(lit["var"]), t, bool(lit["negated"])),) for t in steps]
    if ctype == "disjunction":
        lit0, lit1 = clause["literals"]
        steps = (
            (_canon_int(lit0["step"], "temporal_clause.disjunction.step0"),)
            if "step" in lit0
            else range(horizon + 1)
        )
        out: list[tuple[tuple[str, int, bool], ...]] = []
        for t in steps:
            t1 = (
                _canon_int(lit1["step"], "temporal_clause.disjunction.step1")
                if "step" in lit1
                else t
            )
            lits = {
                (str(lit0["var"]), t, bool(lit0["negated"])),
                (str(lit1["var"]), t1, bool(lit1["negated"])),
            }
            out.append(tuple(sorted(lits)))
        return out
    if ctype == "implication":
        ante = clause["ante"]
        cons = clause["cons"]
        steps = (
            (_canon_int(ante["step"], "temporal_clause.implication.ante.step"),)
            if "step" in ante
            else range(horizon + 1)
        )
        out_imp: list[tuple[tuple[str, int, bool], ...]] = []
        for t in steps:
            tc = (
                _canon_int(cons["step"], "temporal_clause.implication.cons.step")
                if "step" in cons
                else t
            )
            lits = {
                (str(ante["var"]), t, not bool(ante["negated"])),
                (str(cons["var"]), tc, bool(cons["negated"])),
            }
            out_imp.append(tuple(sorted(lits)))
        return out_imp
    raise ValueError(f"Unknown temporal_clause_logic clause type: {ctype!r}")


def _canon_bipartite_vertex_cover(spec: dict[str, Any]) -> dict[str, Any]:
    vertices = _sorted_unique_strings(spec["vertices"])
    edges = _sorted_undirected_pairs(spec["edges"])
    _validate_pair_endpoints(edges, set(vertices), "bipartite_vertex_cover.edges")
    return {
        "theory": "bipartite_vertex_cover",
        "vertices": vertices,
        "edges": edges,
        "k": _canon_int(spec["k"], "bipartite_vertex_cover.k"),
    }


def _canon_weighted_exclusion(spec: dict[str, Any]) -> dict[str, Any]:
    entities = _sorted_unique_strings(spec["entities"])
    raw_weights = _normalize_entity_dict(spec["weights"], "weighted_exclusion.weights")
    conflicts = _sorted_undirected_pairs(spec["conflicts"])
    _validate_pair_endpoints(conflicts, set(entities), "weighted_exclusion.conflicts")
    return {
        "theory": "weighted_exclusion",
        "entities": entities,
        "weights": {e: _canon_float(raw_weights[e]) for e in entities},
        "conflicts": conflicts,
        "budget": _canon_float(spec["budget"]),
    }


def _canon_pair_exclusion(spec: dict[str, Any]) -> dict[str, Any]:
    objects = _sorted_unique_strings(spec["objects"])
    object_set = set(objects)
    if isinstance(spec["escort"], bool):
        raise ValueError(f"pair_exclusion.escort cannot be bool, got {spec['escort']!r}")
    escort = str(spec["escort"])
    if escort not in object_set:
        raise ValueError(f"pair_exclusion.escort {escort!r} is absent from objects")
    raw_start = _normalize_entity_dict(spec["start"], "pair_exclusion.start")
    raw_goal = _normalize_entity_dict(spec["goal"], "pair_exclusion.goal")
    predation = _sorted_undirected_pairs(spec["predation"])
    _validate_pair_endpoints(predation, object_set, "pair_exclusion.predation")
    return {
        "theory": "pair_exclusion",
        "objects": objects,
        "escort": escort,
        "start": {o: str(raw_start[o]) for o in objects},
        "goal": {o: str(raw_goal[o]) for o in objects},
        "predation": predation,
        "capacity": _canon_int(spec["capacity"], "pair_exclusion.capacity"),
    }


def _canon_critical_path_scheduling(spec: dict[str, Any]) -> dict[str, Any]:
    entities = _sorted_unique_strings(spec["entities"])
    raw_durations = _normalize_entity_dict(
        spec["durations"], "critical_path_scheduling.durations"
    )
    deps = _sorted_directed_pairs(spec["dependencies"])
    _validate_pair_endpoints(deps, set(entities), "critical_path_scheduling.dependencies")
    return {
        "theory": "critical_path_scheduling",
        "entities": entities,
        "durations": {
            e: _canon_int(raw_durations[e], f"critical_path_scheduling.durations[{e!r}]")
            for e in entities
        },
        "dependencies": deps,
        "deadline": _canon_int(spec["deadline"], "critical_path_scheduling.deadline"),
    }


def _canon_parallel_workflow_cover(spec: dict[str, Any]) -> dict[str, Any]:
    entities = _sorted_unique_strings(spec["entities"])
    deps = _sorted_directed_pairs(spec["dependencies"])
    _validate_pair_endpoints(deps, set(entities), "parallel_workflow_cover.dependencies")
    return {
        "theory": "parallel_workflow_cover",
        "entities": entities,
        "dependencies": deps,
        "workers": _canon_int(spec["workers"], "parallel_workflow_cover.workers"),
    }


def _canon_step_precedence(spec: dict[str, Any]) -> dict[str, Any]:
    entities = _sorted_unique_strings(spec["entities"])
    deps = _sorted_directed_pairs(spec["dependencies"])
    _validate_pair_endpoints(deps, set(entities), "step_precedence.dependencies")
    return {
        "theory": "step_precedence",
        "entities": entities,
        "dependencies": deps,
    }


def _canon_binary_clause_logic(spec: dict[str, Any]) -> dict[str, Any]:
    propositions = _sorted_unique_strings(spec["propositions"])
    prop_set = set(propositions)
    canon_clauses = sorted({_canonicalize_binary_clause(c) for c in spec["clauses"]})
    for clause in canon_clauses:
        for var, _ in clause:
            if var not in prop_set:
                raise ValueError(
                    f"binary_clause_logic.clauses references unknown proposition {var!r}"
                )
    return {
        "theory": "binary_clause_logic",
        "propositions": propositions,
        "clauses": [[[var, neg] for var, neg in clause] for clause in canon_clauses],
    }


def _canon_temporal_clause_logic(spec: dict[str, Any]) -> dict[str, Any]:
    propositions = _sorted_unique_strings(spec["propositions"])
    prop_set = set(propositions)
    horizon = _validate_temporal_horizon(
        spec["horizon"], "_canon_temporal_clause_logic"
    )
    clause_set: set[tuple[tuple[str, int, bool], ...]] = set()
    for clause in spec["clauses"]:
        for expanded in _canonicalize_temporal_clause(clause, horizon):
            for var, _, _ in expanded:
                if var not in prop_set:
                    raise ValueError(
                        f"temporal_clause_logic.clauses references unknown proposition {var!r}"
                    )
            clause_set.add(expanded)
    canon_clauses = sorted(clause_set)
    return {
        "theory": "temporal_clause_logic",
        "propositions": propositions,
        "horizon": horizon,
        "clauses": [
            [[var, step, neg] for var, step, neg in clause]
            for clause in canon_clauses
        ],
    }


_SINGLE_THEORY_CANONICALIZERS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "bipartite_vertex_cover": _canon_bipartite_vertex_cover,
    "weighted_exclusion": _canon_weighted_exclusion,
    "pair_exclusion": _canon_pair_exclusion,
    "critical_path_scheduling": _canon_critical_path_scheduling,
    "parallel_workflow_cover": _canon_parallel_workflow_cover,
    "step_precedence": _canon_step_precedence,
    "binary_clause_logic": _canon_binary_clause_logic,
    "temporal_clause_logic": _canon_temporal_clause_logic,
}


def _canon_macro_dag(spec: dict[str, Any]) -> dict[str, Any]:
    raw_edges = spec.get("edges", [])
    canon_edges: list[dict[str, Any]] = []
    for edge in raw_edges:
        scale = _canon_int(edge["scale"], "macro_dag.edge.scale") if "scale" in edge else 1
        offset = _canon_int(edge["offset"], "macro_dag.edge.offset") if "offset" in edge else 0
        raw_cp = edge.get("causal_primitive")
        raw_frk = edge.get("from_record_key")
        canon_edges.append(
            {
                "from": str(edge["from"]),
                "to": str(edge["to"]),
                "scale": scale,
                "offset": offset,
                "causal_primitive": "" if raw_cp is None else str(raw_cp),
                "from_record_key": "" if raw_frk is None else str(raw_frk),
            }
        )
    canon_edges.sort(
        key=lambda e: (
            e["from"],
            e["to"],
            e["scale"],
            e["offset"],
            e["causal_primitive"],
            e["from_record_key"],
        )
    )
    raw_units = spec["unit_specs"]
    unit_specs = {uid: canonicalize_spec(raw_units[uid]) for uid in sorted(raw_units)}
    out: dict[str, Any] = {
        "format": "macro_dag",
        "edges": canon_edges,
        "unit_specs": unit_specs,
    }
    raw_super = spec.get("supergraph_unit_specs")
    if raw_super is not None:
        if not isinstance(raw_super, dict):
            raise ValueError(
                f"supergraph_unit_specs must be a dict, got {type(raw_super).__name__}"
            )
        if len(raw_super) > 0:
            orphan_keys = sorted(set(raw_super) - set(unit_specs))
            if orphan_keys:
                raise ValueError(
                    f"supergraph_unit_specs contains key(s) not in unit_specs: {orphan_keys}"
                )
            out["supergraph_unit_specs"] = {
                uid: canonicalize_spec(raw_super[uid]) for uid in sorted(raw_super)
            }
    return out


def canonicalize_spec(spec: dict[str, Any]) -> dict[str, Any]:
    """Strip metadata/certificates and return canonical problem-defining fields."""
    if not isinstance(spec, dict):
        raise ValueError(f"Expected spec dict, got {type(spec).__name__}")
    if spec.get("format") in _MACRO_DAG_FORMATS:
        return _canon_macro_dag(spec)
    theory = spec.get("theory")
    if not isinstance(theory, str) or theory not in _SINGLE_THEORY_CANONICALIZERS:
        raise ValueError(f"Unknown theory: {theory!r}")
    return _SINGLE_THEORY_CANONICALIZERS[theory](spec)


def _build_bipartite_vertex_cover_graph(canon: dict[str, Any]) -> nx.Graph:
    """Build labeled undirected graph for a canonical bipartite_vertex_cover spec."""
    graph = nx.Graph()
    for u in canon["vertices"]:
        graph.add_node(u, lbl="v")
    for u, v in canon["edges"]:
        graph.add_edge(u, v)
    return graph


def _build_weighted_exclusion_graph(canon: dict[str, Any]) -> nx.Graph:
    """Build labeled undirected graph for a canonical weighted_exclusion spec."""
    weights: dict[str, str] = canon["weights"]
    graph = nx.Graph()
    for u in canon["entities"]:
        graph.add_node(u, lbl=f"w:{weights[u]}")
    for u, v in canon["conflicts"]:
        graph.add_edge(u, v)
    return graph


def _build_pair_exclusion_graph(canon: dict[str, Any]) -> nx.Graph:
    """Build labeled undirected graph for a canonical pair_exclusion spec."""
    escort: str = canon["escort"]
    start: dict[str, str] = canon["start"]
    goal: dict[str, str] = canon["goal"]
    graph = nx.Graph()
    for o in canon["objects"]:
        lbl = f"escort:{int(o == escort)}|s:{start.get(o, 'L')}|g:{goal.get(o, 'R')}"
        graph.add_node(o, lbl=lbl)
    for u, v in canon["predation"]:
        graph.add_edge(u, v)
    return graph


def _build_directed_theory_graph(canon: dict[str, Any]) -> nx.DiGraph:
    """Build labeled directed graph for a canonical scheduling/precedence theory spec."""
    theory = canon["theory"]
    graph = nx.DiGraph()
    if theory == "critical_path_scheduling":
        durations: dict[str, int] = canon["durations"]
        for e in canon["entities"]:
            graph.add_node(e, lbl=f"dur:{durations[e]}")
    else:
        for e in canon["entities"]:
            graph.add_node(e, lbl="")
    for u, v in canon["dependencies"]:
        graph.add_edge(u, v)
    return graph


def _build_binary_clause_logic_graph(canon: dict[str, Any]) -> nx.Graph:
    """Build variable-literal-clause factor graph for a canonical binary_clause_logic spec."""
    graph = nx.Graph()
    for p in canon["propositions"]:
        graph.add_node(("var", p), lbl="var")
        for neg in (False, True):
            graph.add_node(("lit", p, neg), lbl="lit:neg" if neg else "lit:pos")
            graph.add_edge(("var", p), ("lit", p, neg), role="var")
    for idx, lits in enumerate(canon["clauses"]):
        cnode = ("c", idx)
        graph.add_node(cnode, lbl=f"c:{len(lits)}")
        for p, neg in lits:
            graph.add_edge(cnode, ("lit", p, neg), role="in")
    return graph


def _build_temporal_clause_logic_graph(canon: dict[str, Any]) -> nx.Graph:
    """Build variable-literal-clause factor graph for a canonical temporal_clause_logic spec."""
    horizon = _validate_temporal_horizon(
        canon["horizon"], "_build_temporal_clause_logic_graph"
    )
    graph = nx.Graph()
    for p in canon["propositions"]:
        graph.add_node(("var", p), lbl="var")
        for step in range(horizon + 1):
            for neg in (False, True):
                lbl = f"lit:{step}:{'neg' if neg else 'pos'}"
                graph.add_node(("lit", p, step, neg), lbl=lbl)
                graph.add_edge(("var", p), ("lit", p, step, neg), role=f"t:{step}")
    for idx, lits in enumerate(canon["clauses"]):
        cnode = ("c", idx)
        graph.add_node(cnode, lbl=f"c:{len(lits)}")
        for p, step, neg in lits:
            graph.add_edge(cnode, ("lit", p, step, neg), role="in")
    return graph


def _build_directed_incidence_graph(
    nodes: list[str] | set[str],
    node_labels: dict[str, str],
    directed_edges: list[tuple[str, str, str]],
) -> nx.Graph:
    """Build the undirected incidence graph for a directed multigraph."""
    graph = nx.Graph()
    for u in sorted(nodes):
        graph.add_node(("v", u), lbl=f"v:{node_labels.get(u, '')}")
    for idx, (u, v, elbl) in enumerate(directed_edges):
        enode = ("e", idx)
        graph.add_node(enode, lbl=f"e:{elbl}")
        if u == v:
            graph.add_edge(("v", u), enode, role="self")
        else:
            graph.add_edge(("v", u), enode, role="src")
            graph.add_edge(("v", v), enode, role="dst")
    return graph


def _update_min_cycle(current: int | None, candidate: int) -> int:
    """Return the smaller positive cycle length when current may be None."""
    if current is None or candidate < current:
        return candidate
    return current


def _bfs_distance_and_girth(
    adj: dict[Any, tuple[Any, ...]],
    labels: dict[Any, str],
    start: Any,
    *,
    has_self_loop: bool,
) -> tuple[int | None, list[list[Any]]]:
    """Compute shortest simple cycle length through start and distance-multiplicity profile."""
    dist: dict[Any, int] = {start: 0}
    shortest_paths: dict[Any, int] = {start: 1}
    branch: dict[Any, Any] = {}
    queue: deque[Any] = deque([start])
    min_cycle: int | None = 1 if has_self_loop else None

    while queue:
        curr = queue.popleft()
        curr_dist = dist[curr]
        curr_paths = shortest_paths[curr]
        for nbr in adj[curr]:
            if nbr == start:
                continue
            src_branch = nbr if curr == start else branch[curr]
            nbr_dist = dist.get(nbr)
            if nbr_dist is None:
                dist[nbr] = curr_dist + 1
                shortest_paths[nbr] = curr_paths
                branch[nbr] = src_branch
                queue.append(nbr)
            elif nbr_dist == curr_dist + 1:
                shortest_paths[nbr] += curr_paths
                existing_branch = branch[nbr]
                if existing_branch is _MULTI_BRANCH or src_branch is _MULTI_BRANCH:
                    min_cycle = _update_min_cycle(min_cycle, 2 * (curr_dist + 1))
                elif existing_branch != src_branch:
                    branch[nbr] = _MULTI_BRANCH
                    min_cycle = _update_min_cycle(min_cycle, 2 * (curr_dist + 1))
            elif nbr_dist == curr_dist and curr != start:
                if (
                    branch[curr] is _MULTI_BRANCH
                    or branch[nbr] is _MULTI_BRANCH
                    or branch[curr] != branch[nbr]
                ):
                    min_cycle = _update_min_cycle(min_cycle, 2 * curr_dist + 1)

    counts = Counter((dist[node], shortest_paths[node], labels[node]) for node in dist)
    dist_profile = [
        [d, cnt, lbl, freq] for (d, cnt, lbl), freq in sorted(counts.items())
    ]
    return min_cycle, dist_profile


def _bfs_directed_profile(
    adj: dict[Any, tuple[Any, ...]],
    labels: dict[Any, str],
    start: Any,
    *,
    has_self_loop: bool = False,
    track_cycle: bool = False,
) -> tuple[int | None, list[list[Any]]]:
    """Compute directed BFS distance-multiplicity profile and optional shortest cycle."""
    dist: dict[Any, int] = {start: 0}
    shortest_paths: dict[Any, int] = {start: 1}
    queue: deque[Any] = deque([start])
    min_cycle: int | None = 1 if (track_cycle and has_self_loop) else None

    while queue:
        curr = queue.popleft()
        curr_dist = dist[curr]
        curr_paths = shortest_paths[curr]
        for nbr in adj[curr]:
            if nbr == start:
                if track_cycle and min_cycle is None:
                    min_cycle = curr_dist + 1
                continue
            nbr_dist = dist.get(nbr)
            if nbr_dist is None:
                dist[nbr] = curr_dist + 1
                shortest_paths[nbr] = curr_paths
                queue.append(nbr)
            elif nbr_dist == curr_dist + 1:
                shortest_paths[nbr] += curr_paths

    counts = Counter((dist[node], shortest_paths[node], labels[node]) for node in dist)
    profile = [[d, cnt, lbl, freq] for (d, cnt, lbl), freq in sorted(counts.items())]
    return min_cycle, profile


def _neighborhood_ego_signature(
    graph: nx.Graph,
    node: Any,
    labels: dict[Any, str],
) -> list[Any]:
    """Compute an isomorphism-invariant summary of node's induced open neighborhood."""
    nbrs = [nbr for nbr in graph.neighbors(node) if nbr != node]
    if len(nbrs) < 2:
        return [len(nbrs), 0, []]
    subgraph = graph.subgraph(nbrs)
    edge_count = subgraph.number_of_edges()
    if edge_count == 0:
        return [len(nbrs), 0, []]
    comp_sigs: list[list[Any]] = []
    for comp in nx.connected_components(subgraph):
        comp_sub = subgraph.subgraph(comp)
        node_sigs = sorted([comp_sub.degree(v), labels[v]] for v in comp)
        comp_sigs.append(
            [comp_sub.number_of_nodes(), comp_sub.number_of_edges(), node_sigs]
        )
    comp_sigs.sort()
    return [len(nbrs), edge_count, comp_sigs]


def _directed_vertex_profiles(
    nodes: list[str] | set[str],
    node_labels: dict[str, str],
    directed_edges: list[tuple[str, str, str]],
) -> dict[Any, str]:
    """Compute isomorphism-invariant directed structural signatures for incidence vertices."""
    sorted_nodes = sorted(nodes)
    digraph = nx.DiGraph()
    labels: dict[str, str] = {}
    out_edge_labels: dict[str, list[str]] = {}
    in_edge_labels: dict[str, list[str]] = {}
    self_loops: set[str] = set()
    for u in sorted_nodes:
        digraph.add_node(u)
        labels[u] = node_labels.get(u, "")
        out_edge_labels[u] = []
        in_edge_labels[u] = []
    for u, v, elbl in directed_edges:
        out_edge_labels[u].append(elbl)
        in_edge_labels[v].append(elbl)
        if u == v:
            self_loops.add(u)
        else:
            digraph.add_edge(u, v)

    scc_size: dict[str, int] = {}
    for comp in nx.strongly_connected_components(digraph):
        size = len(comp)
        for u in comp:
            scc_size[u] = size

    fwd_adj: dict[str, tuple[str, ...]] = {
        u: tuple(digraph.successors(u)) for u in sorted_nodes
    }
    bwd_adj: dict[str, tuple[str, ...]] = {
        u: tuple(digraph.predecessors(u)) for u in sorted_nodes
    }
    profiles: dict[Any, str] = {}
    for u in sorted_nodes:
        has_loop = u in self_loops
        min_dir_cycle, fwd_profile = _bfs_directed_profile(
            fwd_adj, labels, u, has_self_loop=has_loop, track_cycle=True
        )
        _, bwd_profile = _bfs_directed_profile(
            bwd_adj, labels, u, has_self_loop=False, track_cycle=False
        )
        profiles[("v", u)] = _sha256_json(
            [
                scc_size[u],
                min_dir_cycle,
                sorted(out_edge_labels[u]),
                sorted(in_edge_labels[u]),
                fwd_profile,
                bwd_profile,
            ]
        )
    return profiles


def _enriched_component_wl_signature(
    graph: nx.Graph,
    *,
    edge_attr: str | None = None,
    extra_node_sigs: dict[Any, str] | None = None,
) -> tuple[str, list[list[Any]]]:
    """Compute component-decomposed WL signature enriched with graph invariants."""
    component_sigs: list[list[Any]] = []
    for comp in nx.connected_components(graph):
        sub = graph.subgraph(comp)
        n_comp = sub.number_of_nodes()
        m_comp = sub.number_of_edges()
        is_bip = bool(nx.is_bipartite(sub))
        base_lbl = {u: str(sub.nodes[u].get("lbl", "")) for u in comp}
        adj = {u: tuple(v for v in sub.neighbors(u) if v != u) for u in comp}
        enriched = nx.Graph()
        for u in comp:
            has_loop = sub.has_edge(u, u)
            min_cycle, dist_profile = _bfs_distance_and_girth(
                adj, base_lbl, u, has_self_loop=has_loop
            )
            ego_sig = (
                _neighborhood_ego_signature(sub, u, base_lbl)
                if edge_attr is None
                else None
            )
            extra_sig = extra_node_sigs.get(u, "") if extra_node_sigs else ""
            node_sig = _sha256_json(
                [
                    base_lbl[u],
                    n_comp,
                    m_comp,
                    is_bip,
                    has_loop,
                    min_cycle,
                    dist_profile,
                    ego_sig,
                    extra_sig,
                ]
            )
            enriched.add_node(u, lbl=node_sig)
        if edge_attr is None:
            for u, v in sub.edges():
                enriched.add_edge(u, v)
        else:
            for u, v, data in sub.edges(data=True):
                enriched.add_edge(u, v, **{edge_attr: data.get(edge_attr, "")})
        comp_wl = str(
            nx.weisfeiler_lehman_graph_hash(
                enriched,
                node_attr="lbl",
                edge_attr=edge_attr,
                iterations=4,
                digest_size=16,
            )
        )
        component_sigs.append([n_comp, m_comp, is_bip, comp_wl])
    component_sigs.sort()
    return _sha256_json(component_sigs), component_sigs


def _directed_incidence_wl(
    nodes: list[str] | set[str],
    node_labels: dict[str, str],
    directed_edges: list[tuple[str, str, str]],
) -> str:
    """Compute enriched WL hash of a directed multigraph via its undirected incidence graph."""
    graph = _build_directed_incidence_graph(nodes, node_labels, directed_edges)
    dir_profiles = _directed_vertex_profiles(nodes, node_labels, directed_edges)
    sig, _ = _enriched_component_wl_signature(
        graph, edge_attr="role", extra_node_sigs=dir_profiles
    )
    return sig


def _wl_bipartite_vertex_cover(
    canon: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    vertices: list[str] = canon["vertices"]
    edges: list[list[str]] = canon["edges"]
    graph = _build_bipartite_vertex_cover_graph(canon)
    wl, _ = _enriched_component_wl_signature(graph)
    structure_payload = {
        "theory": "bipartite_vertex_cover",
        "n": len(vertices),
        "m": len(edges),
        "deg_seq": sorted(dict(graph.degree()).values()),
        "wl": wl,
    }
    dedup_payload = {**structure_payload, "k": canon["k"]}
    return structure_payload, dedup_payload


def _wl_weighted_exclusion(
    canon: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    entities: list[str] = canon["entities"]
    weights: dict[str, str] = canon["weights"]
    conflicts: list[list[str]] = canon["conflicts"]
    graph = _build_weighted_exclusion_graph(canon)
    wl, _ = _enriched_component_wl_signature(graph)
    structure_payload = {
        "theory": "weighted_exclusion",
        "n": len(entities),
        "m": len(conflicts),
        "weights": sorted(weights[u] for u in entities),
        "wl": wl,
    }
    dedup_payload = {**structure_payload, "budget": canon["budget"]}
    return structure_payload, dedup_payload


def _wl_pair_exclusion(canon: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    objects: list[str] = canon["objects"]
    predation: list[list[str]] = canon["predation"]
    graph = _build_pair_exclusion_graph(canon)
    wl, _ = _enriched_component_wl_signature(graph)
    structure_payload = {
        "theory": "pair_exclusion",
        "n": len(objects),
        "m": len(predation),
        "deg_seq": sorted(dict(graph.degree()).values()),
        "wl": wl,
    }
    dedup_payload = {**structure_payload, "capacity": canon["capacity"]}
    return structure_payload, dedup_payload


def _wl_critical_path_scheduling(
    canon: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    entities: list[str] = canon["entities"]
    durations: dict[str, int] = canon["durations"]
    deps: list[list[str]] = canon["dependencies"]
    node_labels = {e: f"dur:{durations[e]}" for e in entities}
    directed_edges = [(u, v, "") for u, v in deps]
    wl = _directed_incidence_wl(entities, node_labels, directed_edges)
    structure_payload = {
        "theory": "critical_path_scheduling",
        "n": len(entities),
        "m": len(deps),
        "durations": sorted(durations[e] for e in entities),
        "wl": wl,
    }
    dedup_payload = {**structure_payload, "deadline": canon["deadline"]}
    return structure_payload, dedup_payload


def _wl_parallel_workflow_cover(
    canon: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    entities: list[str] = canon["entities"]
    deps: list[list[str]] = canon["dependencies"]
    node_labels = {e: "" for e in entities}
    directed_edges = [(u, v, "") for u, v in deps]
    wl = _directed_incidence_wl(entities, node_labels, directed_edges)
    structure_payload = {
        "theory": "parallel_workflow_cover",
        "n": len(entities),
        "m": len(deps),
        "wl": wl,
    }
    dedup_payload = {**structure_payload, "workers": canon["workers"]}
    return structure_payload, dedup_payload


def _wl_step_precedence(canon: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    entities: list[str] = canon["entities"]
    deps: list[list[str]] = canon["dependencies"]
    node_labels = {e: "" for e in entities}
    directed_edges = [(u, v, "") for u, v in deps]
    wl = _directed_incidence_wl(entities, node_labels, directed_edges)
    structure_payload = {
        "theory": "step_precedence",
        "n": len(entities),
        "m": len(deps),
        "wl": wl,
    }
    return structure_payload, structure_payload


def _wl_binary_clause_logic(
    canon: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    propositions: list[str] = canon["propositions"]
    clauses: list[list[list[Any]]] = canon["clauses"]
    graph = _build_binary_clause_logic_graph(canon)
    wl, _ = _enriched_component_wl_signature(graph, edge_attr="role")
    structure_payload = {
        "theory": "binary_clause_logic",
        "n": len(propositions),
        "m": len(clauses),
        "wl": wl,
    }
    return structure_payload, structure_payload


def _wl_temporal_clause_logic(
    canon: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    propositions: list[str] = canon["propositions"]
    horizon = _validate_temporal_horizon(
        canon["horizon"], "_wl_temporal_clause_logic"
    )
    clauses: list[list[list[Any]]] = canon["clauses"]
    graph = _build_temporal_clause_logic_graph(canon)
    wl, _ = _enriched_component_wl_signature(graph, edge_attr="role")
    structure_payload = {
        "theory": "temporal_clause_logic",
        "n": len(propositions),
        "horizon": horizon,
        "m": len(clauses),
        "wl": wl,
    }
    return structure_payload, structure_payload


_SINGLE_THEORY_PAYLOAD_BUILDERS: dict[
    str, Callable[[dict[str, Any]], tuple[dict[str, Any], dict[str, Any]]]
] = {
    "bipartite_vertex_cover": _wl_bipartite_vertex_cover,
    "weighted_exclusion": _wl_weighted_exclusion,
    "pair_exclusion": _wl_pair_exclusion,
    "critical_path_scheduling": _wl_critical_path_scheduling,
    "parallel_workflow_cover": _wl_parallel_workflow_cover,
    "step_precedence": _wl_step_precedence,
    "binary_clause_logic": _wl_binary_clause_logic,
    "temporal_clause_logic": _wl_temporal_clause_logic,
}


def _fingerprint_from_canon(canon: dict[str, Any]) -> SpecFingerprint:
    exact_hash = _sha256_json(canon)
    if canon.get("format") == "macro_dag":
        return _fingerprint_macro_dag(canon, exact_hash)
    theory = str(canon["theory"])
    structure_payload, dedup_payload = _SINGLE_THEORY_PAYLOAD_BUILDERS[theory](canon)
    return SpecFingerprint(
        kind="single_theory",
        theory=theory,
        dedup_hash=_sha256_json(dedup_payload),
        structure_hash=_sha256_json(structure_payload),
        exact_hash=exact_hash,
        unit_hashes={},
    )


def _macro_edge_label(edge: dict[str, Any]) -> tuple[str, str, str]:
    """Return (src_uid, dst_uid, canonical_edge_label) for a canonical MacroDAG edge."""
    src_slug = str(edge["from"])
    dst_slug = str(edge["to"])
    src_uid = _unit_id_from_slug(src_slug)
    dst_uid = _unit_id_from_slug(dst_slug)
    src_port = _port_from_slug(src_slug) or ""
    dst_port = _port_from_slug(dst_slug) or ""
    scale = _canon_int(edge["scale"], "macro_dag.edge.scale") if "scale" in edge else 1
    offset = _canon_int(edge["offset"], "macro_dag.edge.offset") if "offset" in edge else 0
    raw_cp = edge.get("causal_primitive")
    raw_frk = edge.get("from_record_key")
    elbl = json.dumps(
        [
            src_port,
            dst_port,
            scale,
            offset,
            "" if raw_cp is None else str(raw_cp),
            "" if raw_frk is None else str(raw_frk),
        ],
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return src_uid, dst_uid, elbl


def _fingerprint_macro_dag(canon: dict[str, Any], exact_hash: str) -> SpecFingerprint:
    unit_specs: dict[str, dict[str, Any]] = canon["unit_specs"]
    super_specs: dict[str, dict[str, Any]] = canon.get("supergraph_unit_specs", {})
    edges: list[dict[str, Any]] = canon["edges"]

    unit_fps: dict[str, SpecFingerprint] = {
        uid: _fingerprint_from_canon(unit_specs[uid]) for uid in sorted(unit_specs)
    }
    super_fps: dict[str, SpecFingerprint] = {
        uid: _fingerprint_from_canon(super_specs[uid])
        for uid in sorted(unit_specs)
        if uid in super_specs
    }

    directed_edges = sorted(_macro_edge_label(edge) for edge in edges)

    dedup_node_labels: dict[str, str] = {}
    struct_node_labels: dict[str, str] = {}
    for uid in sorted(unit_specs):
        unit_theory = str(unit_specs[uid]["theory"])
        unit_fp = unit_fps[uid]
        super_fp = super_fps.get(uid)
        sdh = super_fp.dedup_hash if super_fp is not None else ""
        ssh = super_fp.structure_hash if super_fp is not None else ""
        dedup_node_labels[uid] = f"u:{unit_theory}|dh:{unit_fp.dedup_hash}|sdh:{sdh}"
        struct_node_labels[uid] = (
            f"u:{unit_theory}|sh:{unit_fp.structure_hash}|ssh:{ssh}"
        )

    unit_ids = sorted(unit_specs)
    dedup_wl = _directed_incidence_wl(unit_ids, dedup_node_labels, directed_edges)
    struct_wl = _directed_incidence_wl(unit_ids, struct_node_labels, directed_edges)
    unit_theories = sorted(str(unit_specs[uid]["theory"]) for uid in unit_specs)

    structure_payload = {
        "format": "macro_dag",
        "unit_count": len(unit_specs),
        "edge_count": len(edges),
        "unit_theories": unit_theories,
        "wl": struct_wl,
    }
    dedup_payload = {
        "format": "macro_dag",
        "unit_count": len(unit_specs),
        "edge_count": len(edges),
        "unit_theories": unit_theories,
        "wl": dedup_wl,
    }
    return SpecFingerprint(
        kind="macro_dag",
        theory="macro_dag",
        dedup_hash=_sha256_json(dedup_payload),
        structure_hash=_sha256_json(structure_payload),
        exact_hash=exact_hash,
        unit_hashes={uid: unit_fps[uid].dedup_hash for uid in sorted(unit_fps)},
    )


_SINGLE_THEORY_GRAPH_BUILDERS: dict[str, Callable[[dict[str, Any]], nx.Graph | nx.DiGraph]] = {
    "bipartite_vertex_cover": _build_bipartite_vertex_cover_graph,
    "weighted_exclusion": _build_weighted_exclusion_graph,
    "pair_exclusion": _build_pair_exclusion_graph,
    "critical_path_scheduling": _build_directed_theory_graph,
    "parallel_workflow_cover": _build_directed_theory_graph,
    "step_precedence": _build_directed_theory_graph,
    "binary_clause_logic": _build_binary_clause_logic_graph,
    "temporal_clause_logic": _build_temporal_clause_logic_graph,
}


def _build_macro_dag_multidigraph(
    canon: dict[str, Any],
    *,
    check_bound: bool,
) -> nx.MultiDiGraph:
    """Build labeled MultiDiGraph for exact MacroDAG isomorphism verification."""
    unit_specs: dict[str, dict[str, Any]] = canon["unit_specs"]
    super_specs: dict[str, dict[str, Any]] = canon.get("supergraph_unit_specs", {})
    graph = nx.MultiDiGraph()
    for uid in sorted(unit_specs):
        unit_canon = unit_specs[uid]
        unit_fp = _fingerprint_from_canon(unit_canon)
        super_canon = super_specs.get(uid)
        super_fp = _fingerprint_from_canon(super_canon) if super_canon is not None else None
        unit_hash = unit_fp.dedup_hash if check_bound else unit_fp.structure_hash
        super_hash = (
            (super_fp.dedup_hash if check_bound else super_fp.structure_hash)
            if super_fp is not None
            else ""
        )
        graph.add_node(
            uid,
            unit_canon=unit_canon,
            super_canon=super_canon,
            unit_hash=unit_hash,
            super_hash=super_hash,
        )
    for edge in canon["edges"]:
        src_uid, dst_uid, elbl = _macro_edge_label(edge)
        graph.add_edge(src_uid, dst_uid, lbl=elbl)
    return graph


def _macro_unit_match(
    attrs_a: dict[str, Any],
    attrs_b: dict[str, Any],
    *,
    check_bound: bool,
) -> bool:
    """Match two MacroDAG unit nodes by fast hash and exact unit/supergraph isomorphism."""
    if attrs_a["unit_hash"] != attrs_b["unit_hash"]:
        return False
    if attrs_a["super_hash"] != attrs_b["super_hash"]:
        return False
    if not _canon_specs_are_isomorphic(
        attrs_a["unit_canon"], attrs_b["unit_canon"], check_bound=check_bound
    ):
        return False
    super_a = attrs_a["super_canon"]
    super_b = attrs_b["super_canon"]
    if (super_a is None) != (super_b is None):
        return False
    if super_a is not None and super_b is not None:
        return _canon_specs_are_isomorphic(super_a, super_b, check_bound=check_bound)
    return True


def _canon_specs_are_isomorphic(
    canon_a: dict[str, Any],
    canon_b: dict[str, Any],
    *,
    check_bound: bool = True,
) -> bool:
    """Return True iff two canonicalized specs are exactly isomorphic."""
    if canon_a.get("format") != canon_b.get("format"):
        return False
    if canon_a.get("theory") != canon_b.get("theory"):
        return False
    if canon_a == canon_b:
        return True

    if canon_a.get("format") == "macro_dag":
        if len(canon_a["unit_specs"]) != len(canon_b["unit_specs"]):
            return False
        if len(canon_a["edges"]) != len(canon_b["edges"]):
            return False
        graph_a = _build_macro_dag_multidigraph(canon_a, check_bound=check_bound)
        graph_b = _build_macro_dag_multidigraph(canon_b, check_bound=check_bound)

        def _unit_match(attrs_a: dict[str, Any], attrs_b: dict[str, Any]) -> bool:
            return _macro_unit_match(attrs_a, attrs_b, check_bound=check_bound)

        return bool(
            nx.is_isomorphic(
                graph_a,
                graph_b,
                node_match=_unit_match,
                edge_match=categorical_multiedge_match("lbl", ""),
            )
        )

    theory = str(canon_a["theory"])
    if check_bound and theory in _SCALAR_BOUND_KEYS:
        bound_key = _SCALAR_BOUND_KEYS[theory]
        if canon_a[bound_key] != canon_b[bound_key]:
            return False
    if theory == "temporal_clause_logic" and canon_a["horizon"] != canon_b["horizon"]:
        return False

    builder = _SINGLE_THEORY_GRAPH_BUILDERS[theory]
    single_a = builder(canon_a)
    single_b = builder(canon_b)
    if (
        single_a.number_of_nodes() != single_b.number_of_nodes()
        or single_a.number_of_edges() != single_b.number_of_edges()
    ):
        return False
    node_match = categorical_node_match("lbl", "")
    if theory in ("binary_clause_logic", "temporal_clause_logic"):
        return bool(
            nx.is_isomorphic(
                single_a,
                single_b,
                node_match=node_match,
                edge_match=categorical_edge_match("role", ""),
            )
        )
    return bool(nx.is_isomorphic(single_a, single_b, node_match=node_match))


def specs_are_isomorphic(
    spec_a: dict[str, Any],
    spec_b: dict[str, Any],
    *,
    check_bound: bool = True,
) -> bool:
    """Return True iff two specs are exactly isomorphic (optionally checking scalar bounds)."""
    canon_a = canonicalize_spec(spec_a)
    canon_b = canonicalize_spec(spec_b)
    return _canon_specs_are_isomorphic(canon_a, canon_b, check_bound=check_bound)


def fingerprint_spec(spec: dict[str, Any]) -> SpecFingerprint:
    """Compute exact and isomorphism-invariant enriched WL fingerprints for a spec."""
    canon = canonicalize_spec(spec)
    return _fingerprint_from_canon(canon)


@dataclass
class DedupIndex:
    """Index of held-out and previously generated spec fingerprints."""

    held_out_dedup_hashes: set[str] = field(default_factory=set)
    held_out_structure_hashes: set[str] = field(default_factory=set)
    held_out_exact_hashes: set[str] = field(default_factory=set)
    held_out_sources: dict[str, str] = field(default_factory=dict)
    seen_dedup_hashes: set[str] = field(default_factory=set)
    seen_exact_hashes: set[str] = field(default_factory=set)
    _held_out_dedup_buckets: dict[str, list[tuple[dict[str, Any], str]]] = field(
        default_factory=dict
    )
    _held_out_structure_buckets: dict[str, list[tuple[dict[str, Any], str]]] = field(
        default_factory=dict
    )
    _held_out_exact_buckets: dict[str, list[tuple[dict[str, Any], str]]] = field(
        default_factory=dict
    )
    _seen_dedup_buckets: dict[str, list[dict[str, Any] | None]] = field(
        default_factory=dict
    )
    _seen_exact_buckets: dict[str, list[dict[str, Any] | None]] = field(
        default_factory=dict
    )

    @property
    def held_out_count(self) -> int:
        return max(
            len(self.held_out_dedup_hashes),
            sum(len(bucket) for bucket in self._held_out_dedup_buckets.values()),
        )

    @property
    def seen_count(self) -> int:
        return max(
            len(self.seen_dedup_hashes),
            sum(len(bucket) for bucket in self._seen_dedup_buckets.values()),
        )

    @staticmethod
    def _append_or_upgrade_bucket(
        bucket: list[tuple[dict[str, Any], str]],
        canon: dict[str, Any],
        source: str,
        *,
        exact_only: bool,
        check_bound: bool,
    ) -> None:
        for idx, (existing, existing_source) in enumerate(bucket):
            hit = (
                (existing == canon)
                if exact_only
                else _canon_specs_are_isomorphic(canon, existing, check_bound=check_bound)
            )
            if hit:
                if not existing_source and source:
                    bucket[idx] = (existing, source)
                return
        bucket.append((canon, source))

    def add_held_out(self, spec: dict[str, Any], source: str = "") -> SpecFingerprint:
        canon = canonicalize_spec(spec)
        fp = _fingerprint_from_canon(canon)
        self.held_out_dedup_hashes.add(fp.dedup_hash)
        self.held_out_structure_hashes.add(fp.structure_hash)
        self.held_out_exact_hashes.add(fp.exact_hash)
        if source:
            self.held_out_sources.setdefault(fp.dedup_hash, source)
            self.held_out_sources.setdefault(fp.structure_hash, source)
            self.held_out_sources.setdefault(fp.exact_hash, source)

        self._append_or_upgrade_bucket(
            self._held_out_dedup_buckets.setdefault(fp.dedup_hash, []),
            canon,
            source,
            exact_only=False,
            check_bound=True,
        )
        self._append_or_upgrade_bucket(
            self._held_out_structure_buckets.setdefault(fp.structure_hash, []),
            canon,
            source,
            exact_only=False,
            check_bound=False,
        )
        self._append_or_upgrade_bucket(
            self._held_out_exact_buckets.setdefault(fp.exact_hash, []),
            canon,
            source,
            exact_only=True,
            check_bound=True,
        )
        return fp

    def _index_pair_exclusion_twin(
        self,
        entry: dict[str, Any],
        source: str,
        pair_exclusion_theory: Any,
    ) -> int:
        sat_flag = entry.get("sat")
        is_sat = (
            bool(sat_flag)
            if isinstance(sat_flag, bool)
            else pair_exclusion_theory.solve(entry).sat
        )
        if not is_sat:
            return 0
        try:
            twin = pair_exclusion_theory.make_twin(entry)
        except ValueError:
            return 0
        self.add_held_out(twin, source=source)
        return 1

    def load_catalog_file(
        self,
        path: Path,
        *,
        theory_override: str | None = None,
    ) -> int:
        raw = json.loads(path.read_text(encoding="utf-8"))
        entries = raw if isinstance(raw, list) else [raw]
        added = 0
        pair_exclusion_theory: Any = None
        for idx, raw_entry in enumerate(entries):
            if not isinstance(raw_entry, dict):
                continue
            entry = raw_entry
            if theory_override is not None and "theory" not in entry:
                entry = {**entry, "theory": theory_override}
            entry_source = f"{path}#{idx}" if isinstance(raw, list) else str(path)
            self.add_held_out(entry, source=entry_source)
            added += 1

            twin = entry.get("unsat_twin")
            if isinstance(twin, dict):
                twin_theory = twin.get("theory") or entry.get("theory") or theory_override
                twin_spec = (
                    twin
                    if "theory" in twin or twin_theory is None
                    else {**twin, "theory": twin_theory}
                )
                self.add_held_out(twin_spec, source=f"{entry_source}:unsat_twin")
                added += 1
            elif entry.get("theory") == "pair_exclusion":
                if pair_exclusion_theory is None:
                    pair_exclusion_theory = load_theory("pair_exclusion")
                added += self._index_pair_exclusion_twin(
                    entry,
                    f"{entry_source}:synthesized_unsat_twin",
                    pair_exclusion_theory,
                )
        return added

    def load_macro_dag_file(self, path: Path) -> int:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Expected dict in MacroDAG file {path}")
        self.add_held_out(data, source=str(path))
        return 1

    @classmethod
    def from_repo_held_out(
        cls,
        repo_root: Path | None = None,
        *,
        include_specs_pair_exclusion: bool = True,
    ) -> DedupIndex:
        root = repo_root if repo_root is not None else data_root()
        index = cls()
        for catalog_path in sorted((root / "catalogs").glob("*/canonical.json")):
            index.load_catalog_file(catalog_path, theory_override=catalog_path.parent.name)
        specs_dir = root / "specs" / "pair_exclusion"
        if include_specs_pair_exclusion and specs_dir.is_dir():
            for spec_path in sorted(specs_dir.glob("*.json")):
                index.load_catalog_file(spec_path, theory_override="pair_exclusion")
        macro_dir = root / "generated" / "macro_dag"
        if macro_dir.is_dir():
            for macro_path in sorted(macro_dir.glob("*.json")):
                index.load_macro_dag_file(macro_path)
        return index

    @staticmethod
    def _coerce_canon_and_fp(
        spec_or_fp: dict[str, Any] | SpecFingerprint,
    ) -> tuple[dict[str, Any] | None, SpecFingerprint]:
        if isinstance(spec_or_fp, SpecFingerprint):
            return None, spec_or_fp
        canon = canonicalize_spec(spec_or_fp)
        return canon, _fingerprint_from_canon(canon)

    def _match_held_out_bucket(
        self,
        *,
        hash_name: str,
        hash_val: str,
        hash_set: set[str],
        bucket_map: dict[str, list[tuple[dict[str, Any], str]]],
        canon: dict[str, Any] | None,
        exact_only: bool,
        check_bound: bool,
    ) -> tuple[bool, list[str]]:
        if hash_val not in hash_set:
            return False, []
        if canon is None or hash_val not in bucket_map:
            src = self.held_out_sources.get(hash_val)
            return True, ([src] if src else [])
        matched = False
        sources: list[str] = []
        for existing, src in bucket_map[hash_val]:
            hit = (
                (existing == canon)
                if exact_only
                else _canon_specs_are_isomorphic(canon, existing, check_bound=check_bound)
            )
            if hit:
                matched = True
                if src:
                    sources.append(src)
        return matched, sources

    def _find_held_out_matches_for(
        self,
        canon: dict[str, Any] | None,
        fp: SpecFingerprint,
        *,
        check_structure: bool = True,
    ) -> tuple[list[str], list[str]]:
        matched_hashes: list[str] = []
        sources: list[str] = []
        checks = [
            (
                "dedup_hash",
                fp.dedup_hash,
                self.held_out_dedup_hashes,
                self._held_out_dedup_buckets,
                False,
                True,
            ),
            (
                "exact_hash",
                fp.exact_hash,
                self.held_out_exact_hashes,
                self._held_out_exact_buckets,
                True,
                True,
            ),
        ]
        if check_structure:
            checks.append(
                (
                    "structure_hash",
                    fp.structure_hash,
                    self.held_out_structure_hashes,
                    self._held_out_structure_buckets,
                    False,
                    False,
                )
            )
        for hash_name, hash_val, hash_set, bucket_map, exact_only, check_bound in checks:
            matched, found_sources = self._match_held_out_bucket(
                hash_name=hash_name,
                hash_val=hash_val,
                hash_set=hash_set,
                bucket_map=bucket_map,
                canon=canon,
                exact_only=exact_only,
                check_bound=check_bound,
            )
            if matched:
                matched_hashes.append(hash_name)
                sources.extend(found_sources)
        return matched_hashes, sorted(set(sources))

    def find_held_out_matches(
        self,
        spec_or_fp: dict[str, Any] | SpecFingerprint,
        *,
        check_structure: bool = True,
    ) -> tuple[list[str], list[str]]:
        """Return matched held-out hash names and sorted unique provenance sources."""
        canon, fp = self._coerce_canon_and_fp(spec_or_fp)
        return self._find_held_out_matches_for(canon, fp, check_structure=check_structure)

    def _is_seen_duplicate(
        self,
        canon: dict[str, Any] | None,
        fp: SpecFingerprint,
    ) -> bool:
        if fp.dedup_hash in self.seen_dedup_hashes:
            if canon is None or fp.dedup_hash not in self._seen_dedup_buckets:
                return True
            for existing in self._seen_dedup_buckets[fp.dedup_hash]:
                if existing is None or _canon_specs_are_isomorphic(
                    canon, existing, check_bound=True
                ):
                    return True
        if fp.exact_hash in self.seen_exact_hashes:
            if canon is None or fp.exact_hash not in self._seen_exact_buckets:
                return True
            for existing in self._seen_exact_buckets[fp.exact_hash]:
                if existing is None or existing == canon:
                    return True
        return False

    def _record_seen(self, canon: dict[str, Any] | None, fp: SpecFingerprint) -> None:
        self.seen_dedup_hashes.add(fp.dedup_hash)
        self.seen_exact_hashes.add(fp.exact_hash)
        self._seen_dedup_buckets.setdefault(fp.dedup_hash, []).append(canon)
        self._seen_exact_buckets.setdefault(fp.exact_hash, []).append(canon)

    def is_held_out(
        self,
        spec_or_fp: dict[str, Any] | SpecFingerprint,
        *,
        check_structure: bool = True,
    ) -> bool:
        matched_hashes, _ = self.find_held_out_matches(
            spec_or_fp, check_structure=check_structure
        )
        return bool(matched_hashes)

    def is_duplicate(
        self,
        spec_or_fp: dict[str, Any] | SpecFingerprint,
        *,
        check_held_out_structure: bool = True,
    ) -> bool:
        canon, fp = self._coerce_canon_and_fp(spec_or_fp)
        matched_hashes, _ = self._find_held_out_matches_for(
            canon, fp, check_structure=check_held_out_structure
        )
        if matched_hashes:
            return True
        return self._is_seen_duplicate(canon, fp)

    def register(
        self,
        spec_or_fp: dict[str, Any] | SpecFingerprint,
        *,
        check_held_out_structure: bool = True,
    ) -> tuple[bool, SpecFingerprint]:
        canon, fp = self._coerce_canon_and_fp(spec_or_fp)
        matched_hashes, _ = self._find_held_out_matches_for(
            canon, fp, check_structure=check_held_out_structure
        )
        if matched_hashes or self._is_seen_duplicate(canon, fp):
            return False, fp
        self._record_seen(canon, fp)
        return True, fp

    def register_pair(
        self,
        sat_spec: dict[str, Any],
        unsat_spec: dict[str, Any],
        *,
        check_held_out_structure: bool = True,
    ) -> tuple[bool, SpecFingerprint, SpecFingerprint]:
        sat_canon = canonicalize_spec(sat_spec)
        unsat_canon = canonicalize_spec(unsat_spec)
        sat_fp = _fingerprint_from_canon(sat_canon)
        unsat_fp = _fingerprint_from_canon(unsat_canon)
        sat_held, _ = self._find_held_out_matches_for(
            sat_canon, sat_fp, check_structure=check_held_out_structure
        )
        unsat_held, _ = self._find_held_out_matches_for(
            unsat_canon, unsat_fp, check_structure=check_held_out_structure
        )
        same_pair = (
            sat_fp.exact_hash == unsat_fp.exact_hash and sat_canon == unsat_canon
        ) or (
            sat_fp.dedup_hash == unsat_fp.dedup_hash
            and _canon_specs_are_isomorphic(sat_canon, unsat_canon, check_bound=True)
        )
        if (
            sat_held
            or unsat_held
            or self._is_seen_duplicate(sat_canon, sat_fp)
            or self._is_seen_duplicate(unsat_canon, unsat_fp)
            or same_pair
        ):
            return False, sat_fp, unsat_fp
        self._record_seen(sat_canon, sat_fp)
        self._record_seen(unsat_canon, unsat_fp)
        return True, sat_fp, unsat_fp
