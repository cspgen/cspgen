"""
Pattern 1 - Multi-Solver Consensus for critical_path_scheduling.
Called by tools/verify_puzzle.py via theories/registry.THEORY_REGISTRY.

Three independent engines (NetworkX DP, Z3 SMT, brute-force DFS) cross-check
sat verdict and critical_path_length. Certificate checks validate critical_path, topological
ordering, SAT schedule, and UNSAT deadline-exceeded path when require_cert=True.
"""

from __future__ import annotations

import logging

import networkx as nx
import z3

from theories.critical_path_scheduling.solver_bf import solve_bf
from theories.critical_path_scheduling.solver_z3 import solve_z3
from theories.critical_path_scheduling.valid_state import validate_semantics

logger = logging.getLogger(__name__)


def _validate_spec(spec: dict) -> None:  # noqa: C901  # Structural: R7 [boundary-validation] flat boundary checklist
    """Boundary schema and relational integrity (R7). Raises KeyError / ValueError."""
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
    except TypeError as e:
        raise ValueError(f"all items in 'entities' must be hashable: {e}") from e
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

    for ent, dur in durations.items():
        if isinstance(dur, bool) or not isinstance(dur, int) or dur < 1:
            raise ValueError(
                f"'durations[{ent!r}]' must be a positive integer (>= 1), got {dur!r}"
            )

    deadline = spec["deadline"]
    if isinstance(deadline, bool) or not isinstance(deadline, int) or deadline < 1:
        raise ValueError(f"'deadline' must be a positive integer (>= 1), got {deadline!r}")

    dependencies = spec.get("dependencies", [])
    if not isinstance(dependencies, list):
        raise ValueError(f"'dependencies' must be a list, got {type(dependencies).__name__}")
    for i, dep in enumerate(dependencies):
        if not (isinstance(dep, (tuple, list)) and len(dep) == 2):
            raise ValueError(f"dependency at index {i} must be a 2-tuple: {dep!r}")
        u, v = dep[0], dep[1]
        try:
            u_in = u in entity_set
            v_in = v in entity_set
        except TypeError as e:
            raise ValueError(f"dependency endpoints must be hashable: {dep!r}") from e
        if not u_in or not v_in:
            missing_nodes = [x for x in (u, v) if x not in entity_set]
            raise ValueError(
                f"dependency ({u!r} -> {v!r}) references unknown entity: {missing_nodes}"
            )

    critical_path_length = spec.get("critical_path_length")
    if critical_path_length is not None:
        if isinstance(critical_path_length, bool) or not isinstance(critical_path_length, int) or critical_path_length < 0:
            raise ValueError(
                f"'critical_path_length' must be a non-negative integer, got {critical_path_length!r}"
            )

    if "sat" in spec and not isinstance(spec["sat"], bool):
        raise ValueError(f"'sat' must be a bool, got {spec['sat']!r}")

    unsat_twin = spec.get("unsat_twin")
    if unsat_twin is not None:
        _validate_unsat_twin(unsat_twin, entities, entity_set, durations, dependencies)


def _validate_unsat_twin_graph_fields(
    unsat_twin: dict,
    entity_set: set,
    durations: dict,
    dependencies: list,
) -> None:
    """Validate optional durations and dependencies on unsat_twin against parent spec."""
    if "durations" in unsat_twin:
        twin_durations = unsat_twin["durations"]
        if not isinstance(twin_durations, dict) or set(twin_durations.keys()) != entity_set:
            raise ValueError("'unsat_twin.durations' must be a dict matching spec 'entities'")
        for ent, dur in twin_durations.items():
            if isinstance(dur, bool) or not isinstance(dur, int):
                raise ValueError(
                    f"'unsat_twin.durations[{ent!r}]' must be an integer (bool excluded), got {dur!r}"
                )
        if twin_durations != durations:
            raise ValueError("'unsat_twin.durations' must match spec 'durations'")
    if "dependencies" not in unsat_twin:
        return
    twin_deps = unsat_twin["dependencies"]
    if not isinstance(twin_deps, list):
        raise ValueError(
            f"'unsat_twin.dependencies' must be a list, got {type(twin_deps).__name__}"
        )
    twin_dep_set: set[tuple] = set()
    for i, dep in enumerate(twin_deps):
        if not (isinstance(dep, (tuple, list)) and len(dep) == 2):
            raise ValueError(
                f"'unsat_twin.dependencies[{i}]' must be a 2-tuple: {dep!r}"
            )
        try:
            pair = (dep[0], dep[1])
            is_duplicate = pair in twin_dep_set
        except TypeError as err:
            raise ValueError(
                f"'unsat_twin.dependencies[{i}]' endpoints must be hashable: {dep!r}"
            ) from err
        if is_duplicate:
            raise ValueError(f"'unsat_twin.dependencies' contains duplicate edge {pair!r}")
        twin_dep_set.add(pair)
    spec_dep_set = {(dep[0], dep[1]) for dep in dependencies}
    if twin_dep_set != spec_dep_set:
        raise ValueError("'unsat_twin.dependencies' must match spec 'dependencies'")


def _validate_unsat_twin(
    unsat_twin: object,
    entities: list,
    entity_set: set,
    durations: dict,
    dependencies: list,
) -> None:
    """Strictly validate present fields on optional unsat_twin against parent spec."""
    if not isinstance(unsat_twin, dict):
        raise ValueError(f"'unsat_twin' must be a dict, got {type(unsat_twin).__name__}")
    validate_semantics(unsat_twin)
    if "entities" in unsat_twin:
        raw_twin_entities = unsat_twin["entities"]
        if not isinstance(raw_twin_entities, list):
            raise ValueError(
                f"'unsat_twin.entities' must be a list, got {type(raw_twin_entities).__name__}"
            )
        try:
            twin_entity_set = set(raw_twin_entities)
        except TypeError as err:
            raise ValueError(
                f"'unsat_twin.entities' must contain hashable elements: {err}"
            ) from err
        if len(twin_entity_set) != len(raw_twin_entities) or twin_entity_set != entity_set:
            raise ValueError("'unsat_twin.entities' must match spec 'entities' without duplicates")
        expected_twin_n = len(raw_twin_entities)
    else:
        expected_twin_n = len(entities)
    if "n" in unsat_twin and unsat_twin["n"] is not None:
        twin_n = unsat_twin["n"]
        if isinstance(twin_n, bool) or not isinstance(twin_n, int):
            raise ValueError(
                f"'unsat_twin.n' must be an integer (bool excluded), got {twin_n!r}"
            )
        if twin_n != expected_twin_n:
            raise ValueError(
                f"'unsat_twin.n' ({twin_n}) does not match len(entities) ({expected_twin_n})"
            )
    if "sat" in unsat_twin and unsat_twin["sat"] is not False:
        raise ValueError(
            f"'unsat_twin.sat' must be False, got {unsat_twin['sat']!r}"
        )
    _validate_unsat_twin_graph_fields(unsat_twin, entity_set, durations, dependencies)
    td = unsat_twin.get("deadline")
    if td is not None and (isinstance(td, bool) or not isinstance(td, int) or td < 0):
        raise ValueError(
            f"'unsat_twin.deadline' must be a non-negative integer, got {td!r}"
        )


def _nx_solve(spec: dict) -> tuple[bool | None, int | None]:
    """NetworkX topological DP. Returns (sat, critical_path_length). critical_path_length is None on cycle."""
    entities = spec["entities"]
    durations = spec["durations"]
    deadline = spec["deadline"]

    G = nx.DiGraph()
    G.add_nodes_from(entities)
    for dep in spec.get("dependencies", []):
        G.add_edge(dep[0], dep[1])

    if not nx.is_directed_acyclic_graph(G):
        return (False, None)

    if not entities:
        return (True, 0)

    dp: dict[str, int] = {}
    for v in nx.topological_sort(G):
        pred_max = max((dp[u] for u in G.predecessors(v)), default=0)
        dp[v] = pred_max + durations[v]

    critical_path_length = max(dp.values())
    return (critical_path_length <= deadline, critical_path_length)


def _z3_solve(spec: dict) -> tuple[bool | None, int | None, bool]:
    """Z3 SMT cross-check. Returns (sat, critical_path_length, conclusive)."""
    try:
        res = solve_z3(spec)
    except (z3.Z3Exception, RuntimeError) as exc:
        logger.warning("Z3 solver inconclusive due to resource limits or solver fault: %s", exc)
        return (None, None, False)
    cp = res.formal_record.get("critical_path_length")
    return (res.sat, cp, True)


def _bf_solve(spec: dict) -> tuple[bool | None, int | None, bool]:
    """BF-DFS cross-check. Returns (sat, critical_path_length, conclusive)."""
    try:
        res = solve_bf(spec)
    except RuntimeError as exc:
        logger.warning("BF-DFS solver inconclusive due to instance cap or fault: %s", exc)
        return (None, None, False)
    if res.sat is None:
        return (None, None, False)
    cp = res.formal_record.get("critical_path_length")
    return (res.sat, cp, True)


def _check_critical_path(
    spec: dict,
    entity_set: set,
    edge_set: set,
    durations: dict,
    stored_critical_path_length: int,
    require_cert: bool,
) -> tuple[bool | None, str]:
    critical_path = spec.get("critical_path")
    if critical_path is None:
        if require_cert:
            return False, "missing required 'critical_path'"
        return None, "no critical_path provided (skipped)"

    if not isinstance(critical_path, list) or not critical_path:
        return False, "critical_path must be a non-empty list"

    for v in critical_path:
        try:
            is_member = v in entity_set
        except TypeError:
            is_member = False
        if not is_member:
            return False, f"critical_path vertex {v!r} is not in entities"

    if len(critical_path) != len(set(critical_path)):
        return False, "critical_path contains duplicate vertices"

    for i in range(len(critical_path) - 1):
        u, v = critical_path[i], critical_path[i + 1]
        if (u, v) not in edge_set:
            return False, f"critical_path step ({u!r} -> {v!r}) is not a declared dependency"

    path_weight = sum(durations[v] for v in critical_path)
    if path_weight != stored_critical_path_length:
        return False, f"critical_path weight sum {path_weight} != stored critical_path_length {stored_critical_path_length}"

    return True, ""


def _check_ordering(
    spec: dict,
    entity_set: set,
    edge_set: set,
    require_cert: bool,
) -> tuple[bool | None, str]:
    """
    Candidate verification for topological ordering (P5).
    Precondition: entity_set validated hashable by _validate_spec.
    """
    ordering = spec.get("Order")
    if ordering is None:
        if require_cert:
            return False, "missing required 'ordering'"
        return None, "no ordering provided (skipped)"

    if not isinstance(ordering, list):
        return False, f"'ordering' must be a list, got {type(ordering).__name__}"

    try:
        ordering_set = set(ordering)
    except TypeError:
        return False, "ordering contains unhashable elements"

    if len(ordering) != len(entity_set) or ordering_set != entity_set:
        return False, "ordering is not a bijection over entities"

    pos = {v: i for i, v in enumerate(ordering)}
    for u, v in edge_set:
        if pos[u] >= pos[v]:
            return (
                False,
                f"ordering violates dependency ({u!r} -> {v!r}): "
                f"pos[{u!r}]={pos[u]} >= pos[{v!r}]={pos[v]}",
            )

    return True, ""


def _check_sat_cert(
    spec: dict,
    entity_set: set,
    edge_set: set,
    durations: dict,
    deadline: int,
    stored_critical_path_length: int,
    require_cert: bool,
) -> tuple[bool | None, str]:
    sat_cert = spec.get("sat_certificate")
    if sat_cert is None:
        if require_cert:
            return False, "missing required 'sat_certificate'"
        return None, "no sat_certificate provided (skipped)"

    if not isinstance(sat_cert, dict):
        return False, f"'sat_certificate' must be a dict, got {type(sat_cert).__name__}"

    if "type" in sat_cert and sat_cert["type"] != "schedule":
        return False, f"sat_certificate.type must be 'schedule', got {sat_cert['type']!r}"

    schedule = sat_cert.get("schedule")
    if not isinstance(schedule, dict):
        return False, "sat_certificate.schedule must be a dict"

    if set(schedule.keys()) != entity_set:
        extra = set(schedule.keys()) - entity_set
        missing = entity_set - set(schedule.keys())
        return (
            False,
            f"sat_certificate.schedule keys do not match entities - "
            f"extra: {sorted(extra, key=str) or 'none'}, missing: {sorted(missing, key=str) or 'none'}",
        )

    for v, t in schedule.items():
        if isinstance(t, bool) or not isinstance(t, int) or t < 0:
            return False, f"sat_certificate.schedule[{v!r}] must be non-negative int, got {t!r}"

    for u, v in edge_set:
        required = schedule[u] + durations[u]
        if schedule[v] < required:
            return (
                False,
                f"sat_certificate.schedule violates ({u!r} -> {v!r}): "
                f"S[{v!r}]={schedule[v]} < S[{u!r}]+w[{u!r}]={required}",
            )

    for v in schedule:
        finish = schedule[v] + durations[v]
        if finish > deadline:
            return (
                False,
                f"sat_certificate.schedule: {v!r} finishes at {finish} > deadline {deadline}",
            )

    makespan = sat_cert.get("makespan")
    if makespan is not None:
        if isinstance(makespan, bool) or not isinstance(makespan, int):
            return False, f"sat_certificate.makespan must be an integer, got {makespan!r}"
        if makespan != stored_critical_path_length:
            return False, f"sat_certificate.makespan {makespan} != stored critical_path_length {stored_critical_path_length}"

    return True, ""


def _check_unsat_cert(
    spec: dict,
    entity_set: set,
    edge_set: set,
    durations: dict,
    stored_critical_path_length: int,
    require_cert: bool,
) -> tuple[bool | None, str]:
    unsat_cert = spec.get("unsat_certificate")
    if unsat_cert is None:
        if require_cert:
            return False, "missing required 'unsat_certificate'"
        return None, "no unsat_certificate provided (skipped)"

    if not isinstance(unsat_cert, dict):
        return False, f"'unsat_certificate' must be a dict, got {type(unsat_cert).__name__}"

    if "type" in unsat_cert and unsat_cert["type"] != "deadline_exceeded":
        return False, f"unsat_certificate.type must be 'deadline_exceeded', got {unsat_cert['type']!r}"

    cp = unsat_cert.get("critical_path")
    if not isinstance(cp, list) or not cp:
        return False, "unsat_certificate.critical_path must be a non-empty list"

    for v in cp:
        try:
            is_member = v in entity_set
        except TypeError:
            is_member = False
        if not is_member:
            return False, f"unsat_certificate.critical_path vertex {v!r} not in entities"

    if len(cp) != len(set(cp)):
        return False, "unsat_certificate.critical_path contains duplicate vertices"

    for i in range(len(cp) - 1):
        u, v = cp[i], cp[i + 1]
        if (u, v) not in edge_set:
            return (
                False,
                f"unsat_certificate.critical_path step ({u!r} -> {v!r}) "
                "is not a declared dependency",
            )

    path_weight = sum(durations[v] for v in cp)
    stored_duration = unsat_cert.get("critical_path_duration")
    if stored_duration is not None:
        if isinstance(stored_duration, bool) or not isinstance(stored_duration, int):
            return (
                False,
                f"unsat_certificate.critical_path_duration must be an integer, got {stored_duration!r}",
            )
        if stored_duration != path_weight:
            return (
                False,
                f"unsat_certificate.critical_path_duration {stored_duration} != path weight {path_weight}",
            )

    unsat_twin = spec.get("unsat_twin")
    twin_deadline = (
        unsat_twin["deadline"]
        if isinstance(unsat_twin, dict) and unsat_twin.get("deadline") is not None
        else spec["deadline"]
    )
    if path_weight <= twin_deadline:
        return (
            False,
            f"unsat_certificate path weight {path_weight} does not exceed "
            f"twin deadline {twin_deadline} (not a valid UNSAT proof)",
        )

    return True, ""


def _run_cert_checks(
    spec: dict,
    entity_set: set,
    edge_set: set,
    durations: dict,
    deadline: int,
    consensus_sat: bool | None,
    consensus_cp: int | None,
    stored_critical_path_length: int | None,
    require_cert: bool,
) -> dict[str, tuple[bool | None, str]]:
    """Dispatch certificate validation strictly on the active consensus modality."""
    cert_results: dict[str, tuple[bool | None, str]] = {}
    if consensus_sat is None:
        return cert_results

    if consensus_sat:
        if stored_critical_path_length is not None:
            cert_results["critical_path"] = _check_critical_path(
                spec, entity_set, edge_set, durations, stored_critical_path_length, require_cert
            )
            cert_results["ordering"] = _check_ordering(spec, entity_set, edge_set, require_cert)
            cert_results["sat_cert"] = _check_sat_cert(
                spec, entity_set, edge_set, durations, deadline, stored_critical_path_length, require_cert
            )
        elif require_cert:
            cert_results["certificates"] = (
                False,
                "spec missing stored critical_path_length; no certificates present",
            )
        return cert_results

    if consensus_cp is not None:  # deadline-exceeded UNSAT
        if stored_critical_path_length is not None:
            cert_results["unsat_cert"] = _check_unsat_cert(
                spec, entity_set, edge_set, durations, stored_critical_path_length, require_cert
            )
        elif require_cert:
            cert_results["certificates"] = (
                False,
                "spec missing stored critical_path_length; no certificates present",
            )
        return cert_results

    # cyclic UNSAT - unsat_certificate inapplicable
    if require_cert:
        cert_results["unsat_cert"] = (
            False,
            "UNSAT due to cycle: unsat_certificate inapplicable",
        )
    return cert_results


def _print_report(
    name: str,
    n_entities: int,
    n_deps: int,
    nx_sat: bool | None,
    nx_critical_path_length: int | None,
    nx_conclusive: bool,
    z3_sat: bool | None,
    z3_critical_path_length: int | None,
    z3_conclusive: bool,
    bf_sat: bool | None,
    bf_critical_path_length: int | None,
    bf_conclusive: bool,
    stored_critical_path_length: int | None,
    stored_critical_path_length_agrees: bool,
    sat_flag_agrees: bool,
    consensus_cp: int | None,
    solvers_agree: bool,
    critical_path_lengths_agree: bool,
    cert_results: dict,
    ok: bool,
) -> None:
    status = "PASS" if ok else "FAIL"
    print(f"\n{'='*60}")
    print(f"[{status}] {name}")
    print(f"  n={n_entities}  deps={n_deps}")

    print("\n  Solver results:")
    print(f"  {'Solver':<10} {'sat':<8} {'critical_path_length'}")
    print(f"  {'-'*32}")
    for label, conclusive, sat_val, cp_val in (
        ("NetworkX*", nx_conclusive, nx_sat, nx_critical_path_length),
        ("Z3", z3_conclusive, z3_sat, z3_critical_path_length),
        ("BF-DFS", bf_conclusive, bf_sat, bf_critical_path_length),
    ):
        if conclusive:
            cp_str = str(cp_val) if cp_val is not None else "n/a (cycle)"
            print(f"  {label:<10} {str(sat_val):<8} {cp_str}")
        else:
            print(f"  {label:<10} INCONCLUSIVE")
    if stored_critical_path_length is not None:
        print(f"  {'stored':<10} {'-':<8} {stored_critical_path_length}")

    if not solvers_agree:
        print("\n  [FAIL] Solver disagreement on sat verdict")
    if not critical_path_lengths_agree:
        print("\n  [FAIL] Solver disagreement on critical_path_length")
    if not stored_critical_path_length_agrees:
        print(f"\n  [FAIL] Stored critical_path_length {stored_critical_path_length} != solver critical_path_length {consensus_cp}")
    if not sat_flag_agrees:
        print("\n  [FAIL] Stored sat flag disagrees with solver consensus")

    for cert_name, (cert_ok, cert_note) in cert_results.items():
        if cert_ok is True:
            cert_status = "PASS"
        elif cert_ok is False:
            cert_status = "FAIL"
        else:
            cert_status = "SKIPPED"
        print(f"\n  Certificate check ({cert_name}): {cert_status}")
        if cert_note and cert_ok is not True:
            print(f"    {cert_note}")


def verify(spec: dict, name: str = "spec", require_cert: bool = False) -> bool:
    """
    Run three independent solvers + certificate checks on a critical_path_scheduling spec.
    Prints results to stdout. Returns True on full agreement, False otherwise.
    Raises KeyError if spec is missing required keys.
    Raises ValueError if spec violates schema or domain constraints.
    """
    _validate_spec(spec)

    entities = spec["entities"]
    dependencies = spec.get("dependencies", [])
    entity_set = set(entities)
    edge_set = {(d[0], d[1]) for d in dependencies}
    durations = spec["durations"]
    deadline = spec["deadline"]

    # 1. NetworkX DP
    nx_sat, nx_critical_path_length = _nx_solve(spec)
    nx_conclusive = nx_sat is not None

    # 2. Z3 cross-check (graceful degradation per R10)
    z3_sat, z3_critical_path_length, z3_conclusive = _z3_solve(spec)

    # 3. Brute-force DFS (graceful degradation on BF_CAP per R10/P6)
    bf_sat, bf_critical_path_length, bf_conclusive = _bf_solve(spec)

    # Consensus on sat verdict
    conclusive_sats: list[bool] = []
    if nx_conclusive and nx_sat is not None:
        conclusive_sats.append(nx_sat)
    if bf_conclusive and bf_sat is not None:
        conclusive_sats.append(bf_sat)
    if z3_conclusive and z3_sat is not None:
        conclusive_sats.append(z3_sat)
    if not conclusive_sats:
        raise RuntimeError(
            "All verification engines inconclusive; cannot determine sat verdict"
        )
    solvers_agree = len(set(conclusive_sats)) == 1
    consensus_sat: bool | None = conclusive_sats[0] if solvers_agree else None

    # Consensus on critical_path_length across all conclusive engines (preserve None sentinel)
    all_critical_path_lengths: set[int | None] = set()
    if nx_conclusive:
        all_critical_path_lengths.add(nx_critical_path_length)
    if bf_conclusive:
        all_critical_path_lengths.add(bf_critical_path_length)
    if z3_conclusive:
        all_critical_path_lengths.add(z3_critical_path_length)
    critical_path_lengths_agree = len(all_critical_path_lengths) == 1
    consensus_cp: int | None = (
        next(iter(all_critical_path_lengths)) if critical_path_lengths_agree else None
    )

    stored_critical_path_length = spec.get("critical_path_length")
    stored_critical_path_length_agrees = (
        stored_critical_path_length is None
        or (critical_path_lengths_agree and stored_critical_path_length == consensus_cp)
    )

    stored_sat = spec.get("sat")
    sat_flag_agrees = (
        stored_sat is None
        or (solvers_agree and stored_sat == consensus_sat)
    )

    cert_results = _run_cert_checks(
        spec=spec,
        entity_set=entity_set,
        edge_set=edge_set,
        durations=durations,
        deadline=deadline,
        consensus_sat=consensus_sat if critical_path_lengths_agree else None,
        consensus_cp=consensus_cp,
        stored_critical_path_length=stored_critical_path_length,
        require_cert=require_cert,
    )
    unsat_twin = spec.get("unsat_twin")
    if (
        consensus_sat is True
        and critical_path_lengths_agree
        and consensus_cp is not None
        and isinstance(unsat_twin, dict)
        and unsat_twin.get("deadline") is not None
    ):
        twin_deadline = unsat_twin["deadline"]
        if twin_deadline >= consensus_cp:
            cert_results["unsat_twin"] = (
                False,
                f"unsat_twin.deadline ({twin_deadline}) >= critical_path_length ({consensus_cp})",
            )

    cert_ok = (
        all(v[0] is True for v in cert_results.values())
        if require_cert
        else all(v[0] is not False for v in cert_results.values())
    )

    ok = (
        solvers_agree
        and critical_path_lengths_agree
        and stored_critical_path_length_agrees
        and sat_flag_agrees
        and cert_ok
    )

    _print_report(
        name=name,
        n_entities=len(entities),
        n_deps=len(dependencies),
        nx_sat=nx_sat,
        nx_critical_path_length=nx_critical_path_length,
        nx_conclusive=nx_conclusive,
        z3_sat=z3_sat,
        z3_critical_path_length=z3_critical_path_length,
        z3_conclusive=z3_conclusive,
        bf_sat=bf_sat,
        bf_critical_path_length=bf_critical_path_length,
        bf_conclusive=bf_conclusive,
        stored_critical_path_length=stored_critical_path_length,
        stored_critical_path_length_agrees=stored_critical_path_length_agrees,
        sat_flag_agrees=sat_flag_agrees,
        consensus_cp=consensus_cp,
        solvers_agree=solvers_agree,
        critical_path_lengths_agree=critical_path_lengths_agree,
        cert_results=cert_results,
        ok=ok,
    )

    return ok
