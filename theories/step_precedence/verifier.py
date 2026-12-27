"""
Pattern 1 - Multi-Solver Consensus for step_precedence specs.
Called by tools/verify_puzzle.py via theories/registry.THEORY_REGISTRY.

Two independent solvers (NetworkX, graphlib) cross-check sat verdict, N_ord, and
longest_path_hops, plus O(|V|+|E|) certificate checks on stored Order / metrics
(SAT) or cycle edges (UNSAT). Returns True only when all conclusive checks agree.
"""

from __future__ import annotations

import logging
from typing import Any

import networkx as nx

from theories.step_precedence.constants import N_ORD_CAP, N_ORD_CAP_STR
from theories.step_precedence.solver import StepPrecedenceTheory
from theories.step_precedence.solver_graphlib import solve_graphlib
from theories.step_precedence.valid_state import validate_semantics

logger = logging.getLogger(__name__)


def _validate_spec(spec: dict[str, Any]) -> None:  # noqa: C901  # Structural: R7 flat boundary checklist
    """Boundary schema and domain validation (R7). Raises KeyError / ValueError."""
    if not isinstance(spec, dict):
        raise ValueError(f"spec must be a dict, got {type(spec).__name__}")
    for key in ("entities", "dependencies"):
        if key not in spec:
            raise KeyError(f"spec missing required key: '{key}'")
    validate_semantics(spec)

    entities = spec["entities"]
    if not isinstance(entities, list):
        raise ValueError(f"'entities' must be a list, got {type(entities).__name__}")
    if not entities:
        raise ValueError("'entities' must be non-empty")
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

    dependencies = spec["dependencies"]
    if not isinstance(dependencies, list):
        raise ValueError(f"'dependencies' must be a list, got {type(dependencies).__name__}")

    for i, dep in enumerate(dependencies):
        if not (isinstance(dep, (tuple, list)) and len(dep) == 2):
            raise ValueError(f"dependency at index {i} must be a 2-tuple: {dep!r}")
        u, v = dep
        try:
            u_in = u in entity_set
            v_in = v in entity_set
        except TypeError as err:
            raise ValueError(f"dependency endpoints must be hashable: {dep!r}") from err
        if not u_in or not v_in:
            missing = [x for x in (u, v) if x not in entity_set]
            raise ValueError(
                f"dependency ({u!r}, {v!r}) references entity not in 'entities': {missing}"
            )

    stored_sat_cert = spec.get("sat_certificate")
    if stored_sat_cert is not None and stored_sat_cert not in ("SAT", "UNSAT"):
        raise ValueError(
            f"invalid sat_certificate value: {stored_sat_cert!r}; expected 'SAT' or 'UNSAT'"
        )

    if "sat" in spec and not isinstance(spec["sat"], bool):
        raise ValueError(f"'sat' must be a bool, got {spec['sat']!r}")

    unsat_twin = spec.get("unsat_twin")
    if unsat_twin is not None:
        _validate_unsat_twin(unsat_twin, entities, entity_set)


def _validate_unsat_twin_dependencies(twin_deps: object, entity_set: set[Any]) -> None:
    """Validate optional unsat_twin.dependencies structure, membership, and cyclicity."""
    if not isinstance(twin_deps, list):
        raise ValueError(
            f"'unsat_twin.dependencies' must be a list, got {type(twin_deps).__name__}"
        )
    twin_graph = nx.DiGraph()
    twin_graph.add_nodes_from(entity_set)
    for i, dep in enumerate(twin_deps):
        if not (isinstance(dep, (list, tuple)) and len(dep) == 2):
            raise ValueError(
                f"'unsat_twin.dependencies[{i}]' must be a 2-tuple: {dep!r}"
            )
        u, v = dep
        try:
            u_in = u in entity_set
            v_in = v in entity_set
        except TypeError as err:
            raise ValueError(
                f"'unsat_twin.dependencies[{i}]' endpoints must be hashable: {dep!r}"
            ) from err
        if not u_in or not v_in:
            raise ValueError(
                f"'unsat_twin.dependencies[{i}]' ({u!r}, {v!r}) references unknown entity"
            )
        twin_graph.add_edge(u, v)
    if nx.is_directed_acyclic_graph(twin_graph):
        raise ValueError("'unsat_twin.dependencies' must contain a cycle")


def _validate_unsat_twin(
    unsat_twin: object,
    entities: list[Any],
    entity_set: set[Any],
) -> None:
    """Strictly validate present fields on optional step_precedence unsat_twin."""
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
            raise ValueError(
                "'unsat_twin.entities' must match spec 'entities' without duplicates"
            )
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
    if "is_dag" in unsat_twin and unsat_twin["is_dag"] is not False:
        raise ValueError(
            f"'unsat_twin.is_dag' must be False, got {unsat_twin['is_dag']!r}"
        )
    if "dependencies" in unsat_twin:
        _validate_unsat_twin_dependencies(unsat_twin["dependencies"], entity_set)


def _nx_solve(
    spec: dict[str, Any],
) -> tuple[bool | None, int | str | None, int | None, bool]:
    """Primary NetworkX solver. Returns (sat, N_ord, longest_path_hops, conclusive)."""
    try:
        res = StepPrecedenceTheory().solve(spec)
    except RuntimeError as exc:
        logger.warning("NetworkX solver inconclusive: %s", exc)
        return (None, None, None, False)
    rec = res.formal_record
    n_ord = rec.get("N_ord") if res.sat else None
    hops = rec.get("longest_path_hops") if res.sat else None
    return (res.sat, n_ord, hops, True)


def _gl_solve(
    spec: dict[str, Any],
) -> tuple[bool | None, int | str | None, int | None, bool]:
    """Independent graphlib solver. Returns (sat, N_ord, longest_path_hops, conclusive)."""
    try:
        res = solve_graphlib(spec)
    except RuntimeError as exc:
        logger.warning("graphlib solver inconclusive: %s", exc)
        return (None, None, None, False)
    rec = res.formal_record
    n_ord = rec.get("N_ord") if res.sat else None
    hops = rec.get("longest_path_hops") if res.sat else None
    return (res.sat, n_ord, hops, True)


def _check_ordering(ordering: Any, entities: list[Any], dependencies: list[Any]) -> tuple[bool, str]:
    """
    Candidate verification for SAT topological ordering (P5).
    Precondition: 'entities' and 'dependencies' are validated by _validate_spec.
    """
    if not isinstance(ordering, list):
        return False, f"'Order' must be a list, got {type(ordering).__name__}"
    entity_set = set(entities)  # Guaranteed hashable via _validate_spec ingress contract
    try:
        ordering_set = set(ordering)
    except TypeError:
        return False, "ordering contains unhashable elements"

    if len(ordering) != len(entity_set) or ordering_set != entity_set:
        return False, "ordering is not a bijection over entities"

    pos = {step: i for i, step in enumerate(ordering)}
    for a, b in dependencies:
        if a not in pos or b not in pos:
            return False, f"edge ({a!r} -> {b!r}) endpoint not in ordering mapping"
        if pos[a] >= pos[b]:
            return (
                False,
                f"edge ({a!r} -> {b!r}) violated: pos[{a!r}]={pos[a]} >= pos[{b!r}]={pos[b]}",
            )
    return True, ""


def _check_cycle_cert(cycle_edges: Any, dependencies: list[Any]) -> tuple[bool, str]:
    """
    Candidate verification for UNSAT cycle certificate (P5, R4).
    Precondition: 'dependencies' endpoints are validated hashable by _validate_spec.
    """
    if not isinstance(cycle_edges, list) or not cycle_edges:
        return False, "cycle certificate is empty"

    # Invariant: dependencies endpoints guaranteed hashable by _validate_spec
    dep_set = {(a, b) for a, b in dependencies}
    n = len(cycle_edges)

    # Pass 1: Validate structural integrity of all edges upfront to protect lookahead indexing
    for i, edge in enumerate(cycle_edges):
        if not (isinstance(edge, (tuple, list)) and len(edge) == 2):
            return False, f"cycle edge at index {i} is not a 2-tuple: {edge!r}"

    # Pass 2: Verify edge membership, continuity/closure, and vertex simplicity
    seen_sources: set[Any] = set()
    for i in range(n):
        u, v = cycle_edges[i]
        try:
            in_deps = (u, v) in dep_set
            repeated = u in seen_sources
        except TypeError:
            return False, f"cycle edge ({u!r} -> {v!r}) contains unhashable endpoints"
        if not in_deps:
            return False, f"cycle edge ({u!r} -> {v!r}) not in spec dependencies"
        if repeated:
            return False, f"cycle must be simple (repeated vertex {u!r})"
        seen_sources.add(u)

        next_u = cycle_edges[(i + 1) % n][0]
        if v != next_u:
            return (
                False,
                f"cycle is not continuous: edge ({u!r} -> {v!r}) does not connect "
                f"to next source {next_u!r}",
            )

    return True, ""


def _check_sat_certificate(spec: dict[str, Any], require_cert: bool) -> tuple[bool | None, str]:
    """Validate stored sat_certificate on a SAT consensus verdict."""
    cert = spec.get("sat_certificate")
    if cert is None:
        if require_cert:
            return False, "missing required 'sat_certificate'"
        return None, "no sat_certificate provided (skipped)"
    if cert != "SAT":
        return False, f"sat_certificate is {cert!r}, expected 'SAT'"
    return True, ""


def _check_n_ord(
    spec: dict[str, Any],
    consensus_n_ord: int | str | None,
    require_cert: bool,
) -> tuple[bool | None, str]:
    """Validate stored N_ord metric against consensus without raising (P5/P6.2)."""
    val = spec.get("N_ord")
    if val is None:
        if require_cert:
            return False, "missing required 'N_ord'"
        return None, "no N_ord provided (skipped)"
    if isinstance(val, bool) or not isinstance(val, (int, str)):
        return False, f"'N_ord' must be an integer or '{N_ORD_CAP_STR}', got {val!r}"
    if isinstance(val, int) and (val < 1 or val > N_ORD_CAP):
        return False, f"'N_ord' integer out of range [1, {N_ORD_CAP}]: {val}"
    if isinstance(val, str) and val != N_ORD_CAP_STR:
        return False, f"'N_ord' string must be '{N_ORD_CAP_STR}', got {val!r}"
    if consensus_n_ord is not None and val != consensus_n_ord:
        return False, f"'N_ord' {val!r} != consensus {consensus_n_ord!r}"
    return True, ""


def _check_longest_path_hops(
    spec: dict[str, Any],
    consensus_hops: int | None,
    require_cert: bool,
) -> tuple[bool | None, str]:
    """Validate stored longest_path_hops metric against consensus without raising (P5/P6.2)."""
    val = spec.get("longest_path_hops")
    if val is None:
        if require_cert:
            return False, "missing required 'longest_path_hops'"
        return None, "no longest_path_hops provided (skipped)"
    if isinstance(val, bool) or not isinstance(val, int):
        return False, f"'longest_path_hops' must be an integer, got {val!r}"
    if consensus_hops is not None and val != consensus_hops:
        return False, f"'longest_path_hops' {val} != consensus {consensus_hops}"
    return True, ""


def _check_order_certificate(
    spec: dict[str, Any],
    entities: list[Any],
    dependencies: list[Any],
    require_cert: bool,
) -> tuple[bool | None, str]:
    """Validate stored Order topological permutation without raising (P5/P6.2)."""
    ordering = spec.get("Order")
    if ordering is None:
        if require_cert:
            return False, "spec is SAT but missing required 'Order' certificate"
        return None, "no Order provided (skipped)"
    if not isinstance(ordering, list):
        return False, f"'Order' must be a list, got {type(ordering).__name__}"
    return _check_ordering(ordering, entities, dependencies)


def _check_unsat_certificate(
    spec: dict[str, Any],
    dependencies: list[Any],
    require_cert: bool,
) -> tuple[bool | None, str]:
    """Validate stored unsat_certificate cycle proof without raising (P5/P6.2)."""
    unsat_cert = spec.get("unsat_certificate")
    if unsat_cert is None:
        if require_cert:
            return False, "spec is UNSAT but missing required 'unsat_certificate'"
        return None, "no unsat_certificate provided (skipped)"
    if not isinstance(unsat_cert, dict):
        return False, f"'unsat_certificate' must be a dict, got {type(unsat_cert).__name__}"
    cert_type = unsat_cert.get("type")
    if cert_type is not None and cert_type != "cycle":
        return False, f"unsat_certificate.type must be 'cycle', got {cert_type!r}"
    cycle_edges = unsat_cert.get("cycle")
    if not isinstance(cycle_edges, list) or not cycle_edges:
        return False, "unsat_certificate missing non-empty 'cycle' list"
    return _check_cycle_cert(cycle_edges, dependencies)


def _check_unsat_contamination(spec: dict[str, Any]) -> tuple[bool, str]:
    """Reject SAT-only fields present on an UNSAT spec."""
    if spec.get("sat_certificate") is not None:
        return False, f"UNSAT spec has sat_certificate={spec['sat_certificate']!r}"
    if spec.get("N_ord") is not None:
        return False, f"UNSAT spec has non-null N_ord={spec['N_ord']!r}"
    if spec.get("Order") is not None:
        return False, "UNSAT spec must not carry Order"
    if spec.get("longest_path_hops") is not None:
        return False, f"UNSAT spec has non-null longest_path_hops={spec['longest_path_hops']!r}"
    return True, ""


def _evaluate_certificates(
    spec: dict[str, Any],
    consensus_sat: bool,
    consensus_n_ord: int | str | None,
    consensus_hops: int | None,
    entities: list[Any],
    dependencies: list[Any],
    require_cert: bool,
) -> dict[str, tuple[bool | None, str]]:
    """Run verdict-gated certificate and cross-modality checks (P6.2/P6.4/P5)."""
    results: dict[str, tuple[bool | None, str]] = {}
    if spec.get("sat") is not None:
        if spec["sat"] != consensus_sat:
            results["sat"] = (False, f"stored sat={spec['sat']} != consensus {consensus_sat}")
        else:
            results["sat"] = (True, "")
    if "is_dag" in spec:
        is_dag = spec["is_dag"]
        if not isinstance(is_dag, bool) or is_dag != consensus_sat:
            results["is_dag"] = (False, f"stored is_dag={is_dag!r} != consensus {consensus_sat}")
        else:
            results["is_dag"] = (True, "")

    if consensus_sat:
        results["sat_certificate"] = _check_sat_certificate(spec, require_cert)
        results["N_ord"] = _check_n_ord(spec, consensus_n_ord, require_cert)
        results["longest_path_hops"] = _check_longest_path_hops(spec, consensus_hops, require_cert)
        results["Order"] = _check_order_certificate(spec, entities, dependencies, require_cert)
    else:
        contam_ok, contam_msg = _check_unsat_contamination(spec)
        if not contam_ok:
            results["cross_modality"] = (False, contam_msg)
        results["unsat_certificate"] = _check_unsat_certificate(spec, dependencies, require_cert)

    return results


def _check_solver_consensus(
    conclusive: dict[str, dict[str, Any]],
) -> tuple[bool, bool, bool, bool, int | str | None, int | None, list[str]]:
    """Evaluate raw-sentinel consensus over all conclusive engines (P6.5/R10)."""
    disagreements: list[str] = []
    sats = {res["sat"] for res in conclusive.values()}
    sats_agree = len(sats) == 1
    if not sats_agree:
        for sname, res in conclusive.items():
            disagreements.append(f"  {sname}: sat={res['sat']}")
        return False, False, False, False, None, None, disagreements

    consensus_sat = bool(next(iter(sats)))
    all_n_ords = {res["N_ord"] for res in conclusive.values()}
    all_hops = {res["longest_path_hops"] for res in conclusive.values()}
    n_ords_agree = len(all_n_ords) == 1
    hops_agree = len(all_hops) == 1
    if not n_ords_agree:
        disagreements.append(f"  N_ord disagreement: {sorted(all_n_ords, key=str)}")
    if not hops_agree:
        disagreements.append(f"  longest_path_hops disagreement: {sorted(all_hops, key=str)}")

    c_n_ord = next(iter(all_n_ords)) if n_ords_agree else None
    c_hops = next(iter(all_hops)) if hops_agree else None
    return consensus_sat, sats_agree, n_ords_agree, hops_agree, c_n_ord, c_hops, disagreements


def _print_report(
    name: str,
    entities: list[Any],
    dependencies: list[Any],
    solvers: dict[str, dict[str, Any]],
    stored_sat_cert: str | None,
    stored_sat: bool | None,
    disagreements: list[str],
    stored_agrees: bool,
    cert_results: dict[str, tuple[bool | None, str]],
    consensus_sat: bool,
    consensus_n_ord: int | str | None,
    consensus_hops: int | None,
    spec: dict[str, Any],
    ok: bool,
) -> None:
    status = "PASS" if ok else "FAIL"
    print(f"\n{'='*60}")
    print(f"[{status}] {name}")
    print(f"  n={len(entities)}  deps={len(dependencies)}")

    print("\n  Solver results:")
    for solver_name, res in solvers.items():
        if not res["conclusive"]:
            print(f"  [WARNING] {solver_name} solver inconclusive -- excluded from cross-check")
    print(f"  {'Solver':<12} {'sat':<13} {'N_ord':<8} {'hops'}")
    print(f"  {'-'*40}")
    for solver_name, res in solvers.items():
        sat_str = str(res["sat"]) if res["conclusive"] else "INCONCLUSIVE"
        nord_str = str(res["N_ord"]) if res["N_ord"] is not None else "-"
        hops_str = str(res["longest_path_hops"]) if res["longest_path_hops"] is not None else "-"
        print(f"  {solver_name:<12} {sat_str:<13} {nord_str:<8} {hops_str}")
    if stored_sat_cert is not None:
        print(f"  {'stored':<12} {str(stored_sat)}")

    if disagreements:
        print("\n  Disagreements:")
        for line in disagreements:
            print(line)
    if not stored_agrees:
        print(
            f"\n  [FAIL] Stored certificate disagrees: stored={stored_sat}, solver={consensus_sat}"
        )

    if cert_results:
        print("\n  Certificates:")
        for cname, (cok, msg) in cert_results.items():
            label = "SKIPPED" if cok is None else ("PASS" if cok else "FAIL")
            detail = f" ({msg})" if msg else ""
            print(f"  {cname:<20} {label}{detail}")

    order_ok = cert_results.get("Order", (None, ""))[0] is True
    if consensus_sat and order_ok and isinstance(spec.get("Order"), list):
        ordering_str = " -> ".join(str(step) for step in spec["Order"])
        print(f"\n  SAT proof - ordering (N_ord={consensus_n_ord}, hops={consensus_hops}):")
        print(f"  {ordering_str}")
    elif not consensus_sat and cert_results.get("unsat_certificate", (None, ""))[0] is True:
        unsat_cert = spec.get("unsat_certificate")
        cycle_edges = unsat_cert.get("cycle", []) if isinstance(unsat_cert, dict) else []
        cycle_str = " -> ".join(f"{a}->{b}" for a, b in cycle_edges)
        print(f"\n  UNSAT certificate (cycle): {cycle_str}")


def verify(spec: dict[str, Any], name: str = "spec", require_cert: bool = False) -> bool:
    """
    Run two independent solvers + certificate check on a step_precedence spec.
    Prints results to stdout. Returns True on full agreement, False otherwise.
    Raises KeyError if spec is missing required keys.
    Raises ValueError if spec violates schema or domain constraints.
    Raises RuntimeError if all verification engines are inconclusive.
    """
    _validate_spec(spec)

    entities = spec["entities"]
    dependencies = spec["dependencies"]

    nx_sat, nx_n_ord, nx_hops, nx_conclusive = _nx_solve(spec)
    gl_sat, gl_n_ord, gl_hops, gl_conclusive = _gl_solve(spec)

    solvers = {
        "NetworkX*": {
            "sat": nx_sat,
            "N_ord": nx_n_ord,
            "longest_path_hops": nx_hops,
            "conclusive": nx_conclusive,
        },
        "graphlib": {
            "sat": gl_sat,
            "N_ord": gl_n_ord,
            "longest_path_hops": gl_hops,
            "conclusive": gl_conclusive,
        },
    }

    conclusive = {sname: res for sname, res in solvers.items() if res["conclusive"]}
    if not conclusive:
        raise RuntimeError("All verification engines inconclusive; cannot determine sat verdict")

    (
        consensus_sat,
        sats_agree,
        n_ords_agree,
        hops_agree,
        consensus_n_ord,
        consensus_hops,
        disagreements,
    ) = _check_solver_consensus(conclusive)

    cert_results: dict[str, tuple[bool | None, str]] = {}
    if sats_agree and n_ords_agree and hops_agree:
        cert_results = _evaluate_certificates(
            spec,
            consensus_sat=consensus_sat,
            consensus_n_ord=consensus_n_ord,
            consensus_hops=consensus_hops,
            entities=entities,
            dependencies=dependencies,
            require_cert=require_cert,
        )

    stored_sat_cert = spec.get("sat_certificate")
    stored_sat = (stored_sat_cert == "SAT") if stored_sat_cert is not None else None
    stored_agrees = stored_sat_cert is None or (sats_agree and consensus_sat == stored_sat)
    certs_ok = all(cok is not False for cok, _ in cert_results.values())

    ok = sats_agree and n_ords_agree and hops_agree and stored_agrees and certs_ok

    _print_report(
        name=name,
        entities=entities,
        dependencies=dependencies,
        solvers=solvers,
        stored_sat_cert=stored_sat_cert,
        stored_sat=stored_sat,
        disagreements=disagreements,
        stored_agrees=stored_agrees,
        cert_results=cert_results,
        consensus_sat=consensus_sat,
        consensus_n_ord=consensus_n_ord,
        consensus_hops=consensus_hops,
        spec=spec,
        ok=ok,
    )

    return ok
