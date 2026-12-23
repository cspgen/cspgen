"""
Independent Z3/SMT cross-check solver for critical_path_scheduling (T2.2a).

Paradigm: time-indexed schedule synthesis via constraint satisfaction.
Formulates the scheduling problem as a system of difference constraints over
integer start-time variables S_v, then asks Z3 to find the minimum makespan.

Orthogonality properties vs. Primary Solver (NetworkX DP) and independent exhaustive DFS solver (solver_bf.py):
  - No NetworkX calls, no shared DP recurrence, no path enumeration
  - Cycle detection is algebraic: a cycle A->B->A yields S_A >= S_A + w(A)+w(B),
    which is unsatisfiable when w > 0 -- no DFS or topological sort required
  - CP computed as the minimized makespan M = min(max_v S_v + w(v)) subject to
    S_v >= S_u + w(u) for all edges -- this is the LP dual of the longest-path DP,
    not a recurrence over a topological ordering
  - Produces a SAT certificate in a fundamentally different form: a complete
    schedule {v: start_time} rather than a scalar CP length

SAT certificate: schedule dict sigma: V -> Z>=0 satisfying
    (1) sigma(v) >= 0              for all v in V
    (2) sigma(v) >= sigma(u)+w(u)  for all (u,v) in E
    (3) sigma(v) + w(v) <= D       for all v in V

Intended use: offline certification via --cross-check-asp flag in build_annotated_catalog.py.
"""

from collections.abc import Sequence
from typing import Any

from z3 import Int, Optimize
from z3 import sat as _z3_sat
from z3 import unknown as _z3_unknown
from z3 import unsat as _z3_unsat

from theories.base import SolveResult
from theories.critical_path_scheduling.valid_state import validate_semantics

_REQUIRED = frozenset({"entities", "dependencies", "durations", "deadline"})


def _validate_spec(spec: dict) -> tuple[list[Any], dict[Any, int], int, list[tuple[Any, Any]]]:
    """Validate boundary schema, relational integrity, and domain constraints."""
    if not isinstance(spec, dict):
        raise TypeError(f"solve_z3: spec must be a dict, got {type(spec).__name__}")
    missing = _REQUIRED - spec.keys()
    if missing:
        raise KeyError(f"solve_z3: spec missing required keys {sorted(missing, key=str)}")
    validate_semantics(spec)

    raw_entities = spec["entities"]
    if not isinstance(raw_entities, Sequence) or isinstance(raw_entities, (str, bytes)):
        raise TypeError("solve_z3: 'entities' must be a sequence of identifiers")

    entities: list[Any] = list(raw_entities)
    try:
        entity_set = set(entities)
    except TypeError as err:
        raise ValueError(f"solve_z3: unhashable element in entities: {err}") from err

    if len(entity_set) != len(entities):
        raise ValueError("solve_z3: duplicate entries found in 'entities'")

    deadline = spec["deadline"]
    if isinstance(deadline, bool) or not isinstance(deadline, int):
        raise TypeError(f"solve_z3: 'deadline' must be an integer, got {type(deadline).__name__}")
    if deadline < 1:
        raise ValueError(f"solve_z3: 'deadline' must be >= 1, got {deadline}")

    durations = spec["durations"]
    if not isinstance(durations, dict):
        raise TypeError("solve_z3: 'durations' must be a dictionary")

    duration_keys = set(durations.keys())
    if duration_keys != entity_set:
        missing_keys = entity_set - duration_keys
        extra_keys = duration_keys - entity_set
        raise ValueError(
            f"solve_z3: durations domain mismatch; missing: {sorted(missing_keys, key=str)}, "
            f"extra: {sorted(extra_keys, key=str)}"
        )

    for v, w in durations.items():
        if isinstance(w, bool) or not isinstance(w, int):
            raise TypeError(f"solve_z3: duration for {v!r} must be an integer, got {type(w).__name__}")
        if w < 1:
            raise ValueError(f"solve_z3: duration for {v!r} must be >= 1, got {w}")

    raw_deps = spec["dependencies"]
    if not isinstance(raw_deps, (list, tuple)):
        raise TypeError("solve_z3: 'dependencies' must be a list or tuple of pairs")

    dependencies: list[tuple[Any, Any]] = []
    for dep in raw_deps:
        if not isinstance(dep, (list, tuple)) or len(dep) != 2:
            raise ValueError(f"solve_z3: dependency must be a 2-element pair, got {dep!r}")
        u, v = dep[0], dep[1]
        try:
            if u not in entity_set or v not in entity_set:
                raise ValueError(f"solve_z3: dependency pair ({u!r}, {v!r}) references undeclared entity")
        except TypeError as err:
            raise ValueError(f"solve_z3: unhashable endpoint in dependency {dep!r}: {err}") from err
        dependencies.append((u, v))

    return entities, durations, deadline, dependencies


def solve_z3(spec: dict) -> SolveResult:
    """
    Synthesise a feasible schedule via Z3 integer optimisation.

    Returns SolveResult with formal_record containing:
      SAT:   {"sat": True,  "critical_path_length": int, "schedule": {v: start_time}}
      UNSAT: {"sat": False, "critical_path_length": int|None, "unsat_type": "cycle"|"deadline_exceeded"}
    """
    entities, durations, deadline, dependencies = _validate_spec(spec)

    if not entities:
        return SolveResult(
            sat=True,
            model={},
            formal_record={"sat": True, "critical_path_length": 0, "schedule": {}},
        )

    S = {v: Int(f"S_{idx}") for idx, v in enumerate(entities)}
    M = Int("M")  # makespan variable

    opt = Optimize()

    # (1) All start times are non-negative
    for v in entities:
        opt.add(S[v] >= 0)

    # (2) Precedence constraints: S[v] >= S[u] + w(u) for all (u,v) in E
    #     Algebraic consequence: any cycle yields 0 >= sum(w(v)) -- UNSAT
    for u, v in dependencies:
        opt.add(S[v] >= S[u] + durations[u])

    # (3) Makespan lower-bound: M >= S[v] + w(v) for all v
    for v in entities:
        opt.add(M >= S[v] + durations[v])

    # Minimize M: the optimum equals CP(G, w) for a valid DAG
    opt.minimize(M)

    result = opt.check()

    if result == _z3_unknown:
        raise RuntimeError(f"Z3 solver returned unknown: {opt.reason_unknown()}")
    if result == _z3_unsat:
        # UNSAT from precedence constraints alone (no deadline added) -> cycle
        return SolveResult(
            sat=False,
            model=None,
            formal_record={"sat": False, "critical_path_length": None, "unsat_type": "cycle"},
        )
    if result != _z3_sat:
        raise RuntimeError(f"Z3 solver returned unexpected CheckSatResult: {result!r}")

    m = opt.model()
    critical_path_length = m[M].as_long()

    if critical_path_length <= deadline:
        schedule = {v: m[S[v]].as_long() for v in entities}
        return SolveResult(
            sat=True,
            model=schedule,
            formal_record={"sat": True, "critical_path_length": critical_path_length, "schedule": schedule},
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
