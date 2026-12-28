"""
Pattern 2 - Linear Certifying Verification for critical_path_scheduling (T2.2a).

Provides both Pattern 2 contracts:
  - Variant B (split graders): verify_schedule(schedule, spec) -> dict and
    verify_unsat_path(path, spec) -> dict. Spec errors raise KeyError/ValueError;
    candidate errors return {"valid": False, "violation": ...}.
  - Variant A (full-spec verifier): verify_candidate(spec) -> tuple[bool, str].
    Treats the entire spec dict as untrusted candidate input and never raises
    on missing keys, wrong types, bool-as-int, or unhashable elements (P5).

Pure Python stdlib only - zero pydantic, spec_models, or solver imports.
Complexity: O(|V| + |E|) per verification.
"""

from __future__ import annotations

from collections import deque
from typing import Any, TypeGuard

from theories.critical_path_scheduling.valid_state import validate_semantics


def _validate_spec_dependencies(dependencies: object, entity_set: set) -> None:
    """Validate dependencies list structure, arity, endpoint hashability, and membership."""
    if not isinstance(dependencies, list):
        raise ValueError(f"'dependencies' must be a list, got {type(dependencies).__name__}")

    for i, dep in enumerate(dependencies):
        if not (isinstance(dep, (tuple, list)) and len(dep) == 2):
            raise ValueError(f"dependency at index {i} must be a 2-tuple: {dep!r}")
        u, v = dep[0], dep[1]
        try:
            u_in = u in entity_set
            v_in = v in entity_set
        except TypeError as err:
            raise ValueError(f"dependency endpoints must be hashable: {dep!r}") from err
        if not u_in or not v_in:
            unknown = [x for x in (u, v) if x not in entity_set]
            raise ValueError(
                f"dependency ({u!r} -> {v!r}) references unknown entity: {unknown}"
            )


def _validate_spec(spec: dict) -> None:
    """
    Validate spec schema, value domains, and relational integrity (R7).
    Raises KeyError for missing required keys.
    Raises ValueError for type, domain, or relational violations.
    """
    if not isinstance(spec, dict):
        raise ValueError(f"spec must be a dict, got {type(spec).__name__}")

    for key in ("entities", "durations", "deadline"):
        if key not in spec:
            raise KeyError(f"spec missing required key: '{key}'")

    validate_semantics(spec)

    entities = spec["entities"]
    if not isinstance(entities, list):
        raise ValueError(f"'entities' must be a list, got {type(entities).__name__}")
    try:
        entity_set = set(entities)
    except TypeError as err:
        raise ValueError(f"all items in 'entities' must be hashable: {err}") from err
    if len(entities) != len(entity_set):
        raise ValueError("duplicate entries found in 'entities'")
    if "n" in spec and spec["n"] is not None:
        n_val = spec["n"]
        if isinstance(n_val, bool) or not isinstance(n_val, int):
            raise ValueError(f"metadata 'n' must be an integer (bool excluded), got {n_val!r}")
        if n_val != len(entities):
            raise ValueError(
                f"metadata 'n' ({n_val}) does not match len(entities) ({len(entities)})"
            )

    durations = spec["durations"]
    if not isinstance(durations, dict):
        raise ValueError(f"'durations' must be a dict, got {type(durations).__name__}")

    duration_keys = set(durations.keys())
    if duration_keys != entity_set:
        missing = entity_set - duration_keys
        extra = duration_keys - entity_set
        reasons = []
        if missing:
            reasons.append(f"missing entities {sorted(missing, key=str)}")
        if extra:
            reasons.append(f"unknown entities {sorted(extra, key=str)}")
        raise ValueError(f"'durations' keys must match 'entities': {', '.join(reasons)}")

    for v, w in durations.items():
        if isinstance(w, bool) or not isinstance(w, int) or w < 0:
            raise ValueError(f"duration for {v!r} must be a non-negative integer, got {w!r}")

    deadline = spec["deadline"]
    if isinstance(deadline, bool) or not isinstance(deadline, int) or deadline < 0:
        raise ValueError(f"'deadline' must be a non-negative integer, got {deadline!r}")

    _validate_spec_dependencies(spec.get("dependencies", []), entity_set)

    if "sat" in spec and not isinstance(spec["sat"], bool):
        raise ValueError(f"'sat' must be a bool, got {spec['sat']!r}")


def verify_schedule(schedule: dict[str, int], spec: dict) -> dict:
    """
    Verify a candidate schedule against a spec.

    Returns {"valid": True} or {"valid": False, "violation": str, "constraint": 1|2|3|None}.
    """
    _validate_spec(spec)

    if not isinstance(schedule, dict):
        return {
            "valid": False,
            "violation": f"schedule must be a dict, got {type(schedule).__name__}",
            "constraint": None,
        }

    entities: list[str] = spec["entities"]
    durations: dict[str, int] = spec["durations"]
    deadline: int = spec["deadline"]
    entity_set = set(entities)

    # Coverage check
    if set(schedule.keys()) != entity_set:
        extra = set(schedule.keys()) - entity_set
        missing = entity_set - set(schedule.keys())
        return {
            "valid": False,
            "violation": (
                f"schedule keys do not match entities - "
                f"extra: {sorted(extra, key=str) or 'none'}, "
                f"missing: {sorted(missing, key=str) or 'none'}"
            ),
            "constraint": None,
        }

    # Constraint 1: S[v] >= 0 and integer type
    for v in entities:
        s_v = schedule[v]
        if isinstance(s_v, bool) or not isinstance(s_v, int):
            return {
                "valid": False,
                "violation": f"S[{v!r}] must be an integer, got {s_v!r}",
                "constraint": 1,
            }
        if s_v < 0:
            return {
                "valid": False,
                "violation": f"S[{v!r}] = {s_v} < 0",
                "constraint": 1,
            }

    # Constraint 2: S[v] >= S[u] + w(u) for all (u,v) in E
    for dep in spec.get("dependencies", []):
        u, v = dep[0], dep[1]
        required = schedule[u] + durations[u]
        if schedule[v] < required:
            return {
                "valid": False,
                "violation": (
                    f"precedence violated for edge ({u!r} -> {v!r}): "
                    f"S[{v!r}] = {schedule[v]} < S[{u!r}] + w[{u!r}] = "
                    f"{schedule[u]} + {durations[u]} = {required}"
                ),
                "constraint": 2,
            }

    # Constraint 3: S[v] + w(v) <= D
    for v in entities:
        finish = schedule[v] + durations[v]
        if finish > deadline:
            return {
                "valid": False,
                "violation": (
                    f"deadline violated for {v!r}: "
                    f"S[{v!r}] + w[{v!r}] = {schedule[v]} + {durations[v]} = {finish} > D = {deadline}"
                ),
                "constraint": 3,
            }

    return {"valid": True}


def verify_unsat_path(path: list[str], spec: dict) -> dict:
    """
    Verify an UNSAT-deadline certificate: an ordered simple path whose weight exceeds D.

    Returns {"valid": True} or {"valid": False, "violation": str}.
    """
    _validate_spec(spec)

    if not isinstance(path, list):
        return {
            "valid": False,
            "violation": f"path must be a list, got {type(path).__name__}",
        }

    if not path:
        return {
            "valid": False,
            "violation": "path cannot be empty",
        }

    entity_set = set(spec["entities"])

    # Membership check first - guards against unhashable or out-of-domain elements
    for i, v in enumerate(path):
        try:
            is_member = v in entity_set
        except TypeError:
            is_member = False

        if not is_member:
            return {
                "valid": False,
                "violation": f"path vertex at index {i} ({v!r}) is not in spec entities",
            }

    # Simplicity check second - safe now that all elements are validated hashable entities
    if len(path) != len(set(path)):
        return {
            "valid": False,
            "violation": "path is not simple (contains repeated vertices)",
        }

    edges = {(dep[0], dep[1]) for dep in spec.get("dependencies", [])}
    durations: dict[str, int] = spec["durations"]
    deadline: int = spec["deadline"]

    for i in range(len(path) - 1):
        u, v = path[i], path[i + 1]
        if (u, v) not in edges:
            return {
                "valid": False,
                "violation": f"path step ({u!r} -> {v!r}) is not an edge in spec",
            }

    total = sum(durations[v] for v in path)
    if total <= deadline:
        return {
            "valid": False,
            "violation": (
                f"path weight {total} does not exceed deadline {deadline} "
                "(not a valid UNSAT-deadline certificate)"
            ),
        }

    return {"valid": True}


# ---------------------------------------------------------------------------
# Variant A: standalone full-spec verify_candidate (P5 never-raises)
# ---------------------------------------------------------------------------


def _is_strict_int(val: object, minimum: int = 0) -> TypeGuard[int]:
    """Return True iff val is an int (excluding bool) >= minimum."""
    return not isinstance(val, bool) and isinstance(val, int) and val >= minimum


def _is_dag_pure_python(entity_set: set[Any], dep_pairs: set[tuple[Any, Any]]) -> bool:
    """Verify DAG acyclicity in O(|V| + |E|) via Kahn's algorithm."""
    in_degree: dict[Any, int] = {v: 0 for v in entity_set}
    adj: dict[Any, list[Any]] = {v: [] for v in entity_set}
    for u, v in dep_pairs:
        adj[u].append(v)
        in_degree[v] += 1
    queue: deque[Any] = deque(v for v in entity_set if in_degree[v] == 0)
    visited = 0
    while queue:
        curr = queue.popleft()
        visited += 1
        for nxt in adj[curr]:
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                queue.append(nxt)
    return visited == len(entity_set)


def _check_candidate_base_fields(spec: dict[str, Any]) -> tuple[bool, str, set[Any], set[tuple[Any, Any]]]:
    """Validate base spec fields, semantics, durations, deadline, dependencies, and DAG acyclicity."""
    if "theory" in spec and spec["theory"] != "critical_path_scheduling":
        return False, f"unexpected theory: {spec['theory']!r}", set(), set()

    try:
        validate_semantics(spec)
    except ValueError as err:
        return False, str(err), set(), set()

    for key in ("entities", "durations", "deadline"):
        if key not in spec:
            return False, f"missing required key: {key!r}", set(), set()

    entities = spec["entities"]
    if not isinstance(entities, list) or not entities:
        return False, "'entities' must be a non-empty list", set(), set()
    try:
        entity_set = set(entities)
    except TypeError as err:
        return False, f"'entities' contains unhashable element: {err}", set(), set()
    if len(entity_set) != len(entities):
        return False, "'entities' must not contain duplicates", set(), set()

    durations = spec["durations"]
    if not isinstance(durations, dict) or set(durations.keys()) != entity_set:
        return False, "'durations' must be a dict with keys matching 'entities'", set(), set()
    for v, w in durations.items():
        if not _is_strict_int(w, minimum=1):
            return False, f"durations[{v!r}] must be an integer >= 1, got {w!r}", set(), set()

    if not _is_strict_int(spec["deadline"], minimum=1):
        return False, f"'deadline' must be an integer >= 1, got {spec['deadline']!r}", set(), set()

    ok_deps, dep_reason, dep_pairs = _parse_candidate_dependencies(spec, entity_set)
    if not ok_deps:
        return False, dep_reason, set(), set()
    if not _is_dag_pure_python(entity_set, dep_pairs):
        return False, "dependencies contain a directed cycle", set(), set()

    return True, "", entity_set, dep_pairs


def _parse_candidate_dependencies(
    spec: dict[str, Any], entity_set: set[Any]
) -> tuple[bool, str, set[tuple[Any, Any]]]:
    """Validate candidate dependencies list, arity, endpoints, self-loops, and duplicates."""
    raw_deps = spec.get("dependencies", [])
    if not isinstance(raw_deps, list):
        return False, f"'dependencies' must be a list, got {type(raw_deps).__name__}", set()
    dep_pairs: set[tuple[Any, Any]] = set()
    for idx, dep in enumerate(raw_deps):
        if not isinstance(dep, (list, tuple)) or len(dep) != 2:
            return False, f"dependency at index {idx} must be a 2-element pair: {dep!r}", set()
        u, v = dep[0], dep[1]
        try:
            u_in = u in entity_set
            v_in = v in entity_set
        except TypeError as err:
            return False, f"dependency endpoints must be hashable: {err}", set()
        if not u_in or not v_in:
            return False, f"dependency ({u!r}, {v!r}) references unknown entity", set()
        if u == v:
            return False, f"dependency ({u!r}, {v!r}) cannot be a self-loop", set()
        if (u, v) in dep_pairs:
            return False, f"duplicate dependency ({u!r}, {v!r})", set()
        dep_pairs.add((u, v))
    return True, "", dep_pairs


def _check_candidate_path(
    path: object,
    label: str,
    entity_set: set[Any],
    dep_pairs: set[tuple[Any, Any]],
    durations: dict[Any, int],
    expected_sum: int | None = None,
) -> tuple[bool, str, int]:
    """Validate a simple directed path in dep_pairs and return (ok, reason, weight_sum)."""
    if not isinstance(path, list) or not path:
        return False, f"{label} must be a non-empty list", 0
    for v in path:
        try:
            in_set = v in entity_set
        except TypeError:
            in_set = False
        if not in_set:
            return False, f"{label} vertex {v!r} is not in entities", 0
    if len(path) != len(set(path)):
        return False, f"{label} must be simple (contains duplicate vertices)", 0
    for i in range(len(path) - 1):
        u, v = path[i], path[i + 1]
        if (u, v) not in dep_pairs:
            return False, f"{label} step ({u!r} -> {v!r}) is not a declared dependency", 0
    weight_sum = sum(durations[v] for v in path)
    if expected_sum is not None and weight_sum != expected_sum:
        return False, f"{label} weight sum {weight_sum} != {expected_sum}", 0
    return True, "", weight_sum


def _check_candidate_sat_branch(
    spec: dict[str, Any],
    entity_set: set[Any],
    dep_pairs: set[tuple[Any, Any]],
    cp_len: int,
) -> tuple[bool, str]:
    """Validate SAT branch: deadline, Order, sat_certificate (CPM tightness), and unsat_certificate."""
    if spec.get("unsat_certificate") is not None:
        return False, "sat=True requires unsat_certificate to be null"
    if spec["deadline"] < cp_len:
        return False, f"sat=True requires deadline ({spec['deadline']}) >= critical_path_length ({cp_len})"

    order = spec.get("Order")
    if not isinstance(order, list):
        return False, "'Order' must be a list when sat=True"
    try:
        order_set = set(order)
    except TypeError:
        return False, "'Order' contains unhashable elements"
    if len(order) != len(entity_set) or order_set != entity_set:
        return False, "'Order' must be a bijection over entities"
    pos = {v: i for i, v in enumerate(order)}
    for u, v in dep_pairs:
        if pos[u] >= pos[v]:
            return False, f"'Order' violates dependency ({u!r} -> {v!r})"

    return _check_candidate_sat_cert(spec.get("sat_certificate"), spec, entity_set, dep_pairs, cp_len)


def _check_candidate_sat_cert(
    sat_cert: object,
    spec: dict[str, Any],
    entity_set: set[Any],
    dep_pairs: set[tuple[Any, Any]],
    cp_len: int,
) -> tuple[bool, str]:
    """Validate sat_certificate structure, precedence, CPM forward-pass tightness, and makespan."""
    if not isinstance(sat_cert, dict):
        return False, "'sat_certificate' must be a dict when sat=True"
    if sat_cert.get("type") != "schedule":
        return False, f"sat_certificate.type must be 'schedule', got {sat_cert.get('type')!r}"

    sched = sat_cert.get("schedule")
    if not isinstance(sched, dict) or set(sched.keys()) != entity_set:
        return False, "sat_certificate.schedule keys must match entities"
    for v, start in sched.items():
        if not _is_strict_int(start, minimum=0):
            return False, f"sat_certificate.schedule[{v!r}] must be an integer >= 0, got {start!r}"

    durations = spec["durations"]
    preds: dict[Any, list[Any]] = {v: [] for v in entity_set}
    for u, v in dep_pairs:
        preds[v].append(u)
        if sched[v] < sched[u] + durations[u]:
            return False, f"sat_certificate.schedule violates dependency ({u!r} -> {v!r})"

    for v in entity_set:
        expected_start = max((sched[u] + durations[u] for u in preds[v]), default=0)
        if sched[v] != expected_start:
            return False, f"sat_certificate.schedule[{v!r}] violates CPM forward-pass tightness"

    makespan = sat_cert.get("makespan")
    if not _is_strict_int(makespan, minimum=1) or makespan != cp_len:
        return False, f"sat_certificate.makespan ({makespan!r}) must equal critical_path_length ({cp_len})"
    max_finish = max(sched[v] + durations[v] for v in entity_set)
    if max_finish != makespan:
        return False, f"schedule max completion ({max_finish}) != makespan ({makespan})"
    return True, ""


def _check_candidate_unsat_branch(
    spec: dict[str, Any],
    entity_set: set[Any],
    dep_pairs: set[tuple[Any, Any]],
    cp_len: int,
) -> tuple[bool, str]:
    """Validate UNSAT branch: deadline < CP, absent SAT artifacts, and deadline_exceeded cert."""
    if spec.get("sat_certificate") is not None:
        return False, "sat=False requires sat_certificate to be null"
    if spec.get("Order") is not None:
        return False, "sat=False requires Order to be null"
    if spec["deadline"] >= cp_len:
        return False, f"sat=False requires deadline ({spec['deadline']}) < critical_path_length ({cp_len})"

    unsat_cert = spec.get("unsat_certificate")
    if not isinstance(unsat_cert, dict):
        return False, "'unsat_certificate' must be a dict when sat=False"
    if unsat_cert.get("type") != "deadline_exceeded":
        return False, f"unsat_certificate.type must be 'deadline_exceeded', got {unsat_cert.get('type')!r}"
    if not isinstance(unsat_cert.get("proof"), str):
        return False, "unsat_certificate.proof must be a str"

    cert_dur = unsat_cert.get("critical_path_duration")
    if not _is_strict_int(cert_dur, minimum=1):
        return False, f"unsat_certificate.critical_path_duration must be an integer >= 1, got {cert_dur!r}"

    ok_path, path_reason, path_sum = _check_candidate_path(
        unsat_cert.get("critical_path"),
        "unsat_certificate.critical_path",
        entity_set,
        dep_pairs,
        spec["durations"],
        expected_sum=cert_dur,
    )
    if not ok_path:
        return False, path_reason

    twin_deadline = spec["deadline"]
    if path_sum <= twin_deadline:
        return False, f"unsat_certificate duration {path_sum} must exceed deadline {twin_deadline}"
    return True, ""


def _check_candidate_unsat_twin(
    twin: object,
    spec: dict[str, Any],
    entity_set: set[Any],
    dep_pairs: set[tuple[Any, Any]],
    cp_len: int,
) -> tuple[bool, str]:
    """Validate optional unsat_twin structural consistency, semantics, and infeasible deadline."""
    if twin is None:
        return True, ""
    if not isinstance(twin, dict):
        return False, f"'unsat_twin' must be a dict, got {type(twin).__name__}"
    if "theory" in twin and twin["theory"] != "critical_path_scheduling":
        return False, f"unsat_twin unexpected theory: {twin['theory']!r}"
    try:
        validate_semantics(twin)
    except ValueError as err:
        return False, f"unsat_twin {err}"

    twin_entities = twin.get("entities")
    if not isinstance(twin_entities, list):
        return False, "unsat_twin.entities must be a list"
    try:
        twin_entity_set = set(twin_entities)
    except TypeError as err:
        return False, f"unsat_twin.entities contains unhashable element: {err}"
    if len(twin_entity_set) != len(twin_entities) or twin_entity_set != entity_set:
        return False, "unsat_twin.entities do not match spec entities"

    twin_durations = twin.get("durations")
    if not isinstance(twin_durations, dict) or twin_durations != spec["durations"]:
        return False, "unsat_twin.durations do not match spec durations"
    if any(isinstance(v, bool) or not isinstance(v, int) for v in twin_durations.values()):
        return False, "unsat_twin.durations values must be integers"

    ok_deps, dep_reason, twin_dep_pairs = _parse_candidate_dependencies(twin, entity_set)
    if not ok_deps:
        return False, f"unsat_twin {dep_reason}"
    if twin_dep_pairs != dep_pairs:
        return False, "unsat_twin.dependencies do not match spec dependencies"

    if "n" in twin and twin["n"] is not None:
        if not _is_strict_int(twin["n"], minimum=1) or twin["n"] != len(twin_entities):
            return (
                False,
                f"unsat_twin.n ({twin['n']!r}) does not match len(entities) ({len(twin_entities)})",
            )
    if "sat" in twin and twin["sat"] is not False:
        return False, f"unsat_twin.sat must be False, got {twin['sat']!r}"

    twin_deadline = twin.get("deadline")
    if not _is_strict_int(twin_deadline, minimum=0) or twin_deadline >= cp_len:
        return False, f"unsat_twin.deadline ({twin_deadline!r}) must be an integer in [0, {cp_len - 1}]"
    return True, ""


def verify_candidate(spec: dict) -> tuple[bool, str]:
    """
    Standalone O(|V| + |E|) certifying verifier for a full critical_path_scheduling spec.

    Never raises on malformed, missing-key, bool-as-int, or unhashable inputs (P5).
    Returns (True, "") on pass or (False, reason) on any structural, semantic, or
    certificate defect.
    """
    if not isinstance(spec, dict):
        return False, f"spec must be a dict, got {type(spec).__name__}"

    ok_base, base_reason, entity_set, dep_pairs = _check_candidate_base_fields(spec)
    if not ok_base:
        return False, base_reason

    sat = spec.get("sat")
    if not isinstance(sat, bool):
        return False, f"'sat' must be a boolean, got {sat!r}"

    cp_len = spec.get("critical_path_length")
    if not _is_strict_int(cp_len, minimum=1):
        return False, f"'critical_path_length' must be an integer >= 1, got {cp_len!r}"

    ok_cp, cp_reason, _ = _check_candidate_path(
        spec.get("critical_path"),
        "critical_path",
        entity_set,
        dep_pairs,
        spec["durations"],
        expected_sum=cp_len,
    )
    if not ok_cp:
        return False, cp_reason

    if "n" in spec and spec["n"] is not None:
        if not _is_strict_int(spec["n"], minimum=1) or spec["n"] != len(spec["entities"]):
            return False, f"metadata 'n' ({spec['n']!r}) does not match len(entities)"

    if sat:
        ok_branch, branch_reason = _check_candidate_sat_branch(spec, entity_set, dep_pairs, cp_len)
    else:
        ok_branch, branch_reason = _check_candidate_unsat_branch(spec, entity_set, dep_pairs, cp_len)
    if not ok_branch:
        return False, branch_reason

    if "unsat_twin" in spec:
        ok_twin, twin_reason = _check_candidate_unsat_twin(
            spec["unsat_twin"], spec, entity_set, dep_pairs, cp_len
        )
        if not ok_twin:
            return False, twin_reason

    return True, ""
