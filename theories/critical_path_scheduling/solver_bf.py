"""
Independent cross-check solver for critical_path_scheduling (T2.2a).

Orthogonality properties:
  - No NetworkX calls; zero external dependencies - pure Python stdlib only
  - Builds own adjacency dict directly from spec["entities"] / spec["dependencies"]
    (bypasses build_dependency_graph entirely)
  - CP computed as max(sum(w(v) for v in path) over all source-to-sink paths),
    evaluated by exhaustive DFS - no shared DP recurrence with solver.py
  - Cycle detection via DFS active-stack back-edge check, not nx.is_directed_acyclic_graph
  - Deadline comparison: critical_path_length <= deadline (SAT) / critical_path_length > deadline (UNSAT)

Intended use: offline certification via --cross-check flag in build_annotated_catalog.py.

Time complexity: O(paths * V), exponential in the worst case.
Practical for n <= ~12; the catalog has n <= 4.
"""

from typing import Any

from theories.base import SolveResult
from theories.critical_path_scheduling.valid_state import validate_semantics

_REQUIRED = frozenset({"entities", "durations", "deadline"})
BF_CAP = 15


class _CycleDetectedError(Exception):
    pass


def _validate_spec(spec: dict[str, Any]) -> None:
    """Validate spec boundary schema, relational integrity, and domain constraints."""
    if not isinstance(spec, dict):
        raise TypeError(f"solve_bf: spec must be a dict, got {type(spec).__name__}")
    missing = _REQUIRED - spec.keys()
    if missing:
        raise KeyError(f"solve_bf: spec missing required keys {sorted(missing, key=str)}")
    validate_semantics(spec)

    entities = spec["entities"]
    if not isinstance(entities, list):
        raise TypeError("spec['entities'] must be a list")

    try:
        entity_set = set(entities)
    except TypeError as err:
        raise ValueError(f"spec['entities'] contains unhashable elements: {err}") from err

    if len(entity_set) != len(entities):
        raise ValueError("spec['entities'] must not contain duplicate entities")

    durations = spec["durations"]
    if not isinstance(durations, dict):
        raise TypeError("spec['durations'] must be a dict")

    durations_keys_set = set(durations.keys())

    if durations_keys_set != entity_set:
        raise ValueError(
            f"spec['durations'] domain mismatch: expected {sorted(entity_set, key=str)}, "
            f"got {sorted(durations_keys_set, key=str)}"
        )

    for v, d in durations.items():
        if isinstance(d, bool) or not isinstance(d, int):
            raise TypeError(f"duration for entity {v!r} must be an int, not {type(d).__name__}")
        if d < 1:
            raise ValueError(f"duration for entity {v!r} must be >= 1, got {d}")

    deadline = spec["deadline"]
    if isinstance(deadline, bool) or not isinstance(deadline, int):
        raise TypeError(f"spec['deadline'] must be an int, not {type(deadline).__name__}")
    if deadline < 1:
        raise ValueError(f"spec['deadline'] must be >= 1, got {deadline}")

    deps = spec.get("dependencies", [])
    if not isinstance(deps, list):
        raise TypeError("spec['dependencies'] must be a list if provided")

    for dep in deps:
        if not isinstance(dep, (list, tuple)) or len(dep) != 2:
            raise ValueError(f"dependency must be a 2-element sequence, got {dep!r}")
        u, v = dep
        try:
            u_in = u in entity_set
            v_in = v in entity_set
        except TypeError as err:
            raise ValueError(f"unhashable endpoint in dependency {dep!r}: {err}") from err
        if not (u_in and v_in):
            raise ValueError(f"dependency endpoints must belong to entities: ({u!r}, {v!r})")


def _build_adj(spec: dict) -> dict[str, list[str]]:
    """Adjacency list built from raw spec - no external library, no shared graph object."""
    adj: dict[str, list[str]] = {v: [] for v in spec["entities"]}
    for dep in spec.get("dependencies", []):
        adj[dep[0]].append(dep[1])
    return adj


def _dfs(
    v: str,
    weight: int,
    path: list[str],
    adj: dict[str, list[str]],
    durations: dict[str, int],
    active: set[str],
    visited: set[str],
) -> tuple[int, list[str]]:
    """Explore directed paths from vertex v, checking active back-edges for cycles."""
    if v in active:
        raise _CycleDetectedError(v)
    active.add(v)
    visited.add(v)
    cur_weight = weight + durations[v]
    cur_path = path + [v]
    successors = adj[v]
    if not successors:
        active.discard(v)
        return (cur_weight, cur_path)
    best: tuple[int, list[str]] = (0, [])
    for s in successors:
        sub = _dfs(s, cur_weight, cur_path, adj, durations, active, visited)
        if sub[0] > best[0]:
            best = sub
    active.discard(v)
    return best


def _longest_path(
    adj: dict[str, list[str]],
    durations: dict[str, int],
    entities: list[str],
) -> tuple[int, list[str]]:
    """
    Return (critical_path_length, critical_path) where critical_path_length = max path weight over all
    source-to-sink directed paths, enumerated by exhaustive DFS.

    Raises _CycleDetectedError if:
      - no source node exists (all vertices have predecessors - pure cycle), or
      - a back-edge is found during DFS (cycle reachable from a source), or
      - some vertex is unreachable from all sources (isolated cycle component).
    """
    if not entities:
        return (0, [])

    in_degree: dict[str, int] = {v: 0 for v in entities}
    for v in entities:
        for s in adj[v]:
            in_degree[s] += 1

    sources = [v for v in entities if in_degree[v] == 0]
    if not sources:
        raise _CycleDetectedError("no source nodes - all vertices have predecessors")

    # active: vertices currently on the live DFS call stack (back-edge detection)
    # visited: all vertices ever reached from any source (cycle component detection)
    active: set[str] = set()
    visited: set[str] = set()

    global_best: tuple[int, list[str]] = (0, [])
    for src in sources:
        result = _dfs(src, 0, [], adj, durations, active, visited)
        if result[0] > global_best[0]:
            global_best = result

    if len(visited) < len(entities):
        raise _CycleDetectedError("unreachable cycle component")

    return global_best


def solve_bf(spec: dict) -> SolveResult:
    """
    Cross-check solver entry point. Accepts same raw spec dict as CriticalPathTheory.solve.

    Validates ingress schema before checking BF_CAP (P6.6).
    Raises RuntimeError when len(entities) > BF_CAP.

    Returns SolveResult with formal_record containing:
      {"sat": bool, "critical_path_length": int | None, "unsat_type": str (on UNSAT only)}
    """
    _validate_spec(spec)

    entities: list[str] = spec["entities"]
    if len(entities) > BF_CAP:
        raise RuntimeError(
            f"solve_bf: instance size n={len(entities)} exceeds BF_CAP={BF_CAP}; "
            "use the primary NetworkX solver for large instances"
        )

    durations: dict[str, int] = spec["durations"]
    deadline: int = spec["deadline"]

    adj = _build_adj(spec)

    try:
        critical_path_length, critical_path = _longest_path(adj, durations, entities)
    except _CycleDetectedError:
        return SolveResult(
            sat=False,
            model=None,
            formal_record={"sat": False, "critical_path_length": None, "unsat_type": "cycle"},
        )

    sat = critical_path_length <= deadline

    if sat:
        return SolveResult(
            sat=True,
            model={"critical_path_length": critical_path_length, "critical_path": critical_path},
            formal_record={"sat": True, "critical_path_length": critical_path_length},
        )

    return SolveResult(
        sat=False,
        model=None,
        formal_record={
            "sat": False,
            "critical_path_length": critical_path_length,
            "unsat_type": "deadline_exceeded",
        },
    )
