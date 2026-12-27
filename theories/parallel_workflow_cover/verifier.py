"""
Pattern 1 - Multi-Solver Consensus for parallel_workflow_cover (T2.2b).
Called by tools/verify_puzzle.py via theories/registry.THEORY_REGISTRY.

Two independent engines (Dilworth bipartite matching, brute-force subset enumeration)
cross-check sat verdict and antichain size alpha(G). Certificate checks validate
Chain_cover and Order (SAT), Antichain_members and unsat_certificate (UNSAT-budget),
and unsat_certificate cycle edges (UNSAT-structural) when require_cert=True.
"""

from __future__ import annotations

import itertools
import logging

import networkx as nx
from networkx.algorithms import bipartite

from theories.graph_utils import build_dependency_graph
from theories.parallel_workflow_cover.replay_validator import replay_validator
from theories.parallel_workflow_cover.solver_bf import BF_CAP, solve_bf

logger = logging.getLogger(__name__)


def _validate_optional_metadata(spec: dict, n_entities: int) -> None:
    """Validate optional 'n' and 'sat' metadata fields."""
    if "n" in spec and spec["n"] is not None:
        n_val = spec["n"]
        if isinstance(n_val, bool) or not isinstance(n_val, int):
            raise ValueError(f"metadata 'n' must be an integer (bool excluded), got {n_val!r}")
        if n_val != n_entities:
            raise ValueError(f"metadata 'n' ({n_val}) does not match len(entities) ({n_entities})")
    if "sat" in spec and not isinstance(spec["sat"], bool):
        raise ValueError(f"'sat' must be a bool, got {spec['sat']!r}")


def _validate_spec(spec: dict) -> None:
    """Boundary schema and relational integrity. Raises KeyError / ValueError."""
    if not isinstance(spec, dict):
        raise ValueError(f"spec must be a dict, got {type(spec).__name__}")
    for key in ("entities", "dependencies", "workers"):
        if key not in spec:
            raise KeyError(f"spec missing required key: '{key}'")

    entities = spec["entities"]
    if not isinstance(entities, list):
        raise ValueError(f"'entities' must be a list, got {type(entities).__name__}")
    try:
        entity_set = set(entities)
    except TypeError as e:
        raise ValueError(f"all items in 'entities' must be hashable: {e}") from e
    if len(entities) != len(entity_set):
        raise ValueError("duplicate entries found in 'entities'")
    _validate_optional_metadata(spec, len(entities))

    dependencies = spec["dependencies"]
    if not isinstance(dependencies, list):
        raise ValueError(f"'dependencies' must be a list, got {type(dependencies).__name__}")
    for i, dep in enumerate(dependencies):
        if not (isinstance(dep, (tuple, list)) and len(dep) == 2):
            raise ValueError(f"dependency at index {i} must be a 2-element list or tuple: {dep!r}")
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

    workers = spec["workers"]
    if isinstance(workers, bool) or not isinstance(workers, int):
        raise ValueError(f"'workers' must be an integer, got {type(workers).__name__}")
    if workers < 1:
        raise ValueError(f"'workers' must be >= 1, got {workers}")

    antichain_size = spec.get("Antichain_size")
    if antichain_size is not None:
        if isinstance(antichain_size, bool) or not isinstance(antichain_size, int):
            raise ValueError(f"'Antichain_size' must be an integer, got {type(antichain_size).__name__}")
        if not entities and antichain_size != 0:
            raise ValueError(f"'Antichain_size' must be 0 when 'entities' is empty, got {antichain_size}")
        if entities and antichain_size < 1:
            raise ValueError(f"'Antichain_size' must be >= 1 when 'entities' is non-empty, got {antichain_size}")


def _dilworth_solve(spec: dict) -> tuple[bool, int | None]:
    """
    Dilworth bipartite matching engine. Returns (sat, alpha).
    alpha is None when G contains a directed cycle (no chain cover possible).
    Always conclusive for valid specs.
    """
    G = build_dependency_graph(spec)
    raw_entities = spec["entities"]
    V = list(raw_entities) if isinstance(raw_entities, (list, tuple)) else sorted(raw_entities, key=str)

    if not nx.is_directed_acyclic_graph(G):
        return (False, None)

    if not V:
        return (True, 0)

    G_star = nx.transitive_closure(G)

    top_nodes = {(v, "L") for v in V}
    bottom_nodes = {(v, "R") for v in V}
    B = nx.Graph()
    B.add_nodes_from(top_nodes, bipartite=0)
    B.add_nodes_from(bottom_nodes, bipartite=1)
    for u, v in G_star.edges():
        if u != v:
            B.add_edge((u, "L"), (v, "R"))

    matching = bipartite.maximum_matching(B, top_nodes)
    mu = len(matching) // 2
    alpha = len(V) - mu

    sat = alpha <= spec["workers"]
    return (sat, alpha)


def _bf_solve(spec: dict) -> tuple[bool | None, int | None, bool]:
    """
    Brute-force subset engine. Returns (sat, alpha, conclusive).
    Inconclusive when n > BF_CAP.
    """
    entities = spec.get("entities", [])
    if len(entities) > BF_CAP:
        return (None, None, False)

    G = build_dependency_graph(spec)
    if not nx.is_directed_acyclic_graph(G):
        return (False, None, True)

    result = solve_bf(spec)
    if result is None:
        return (None, None, False)

    alpha, _ = result
    sat = alpha <= spec["workers"]
    return (sat, alpha, True)


def _check_chain_cover_cert(
    spec: dict,
    require_cert: bool,
) -> tuple[bool | None, str]:
    """Certificate check for SAT: Chain_cover partitions entities via replay_validator."""
    chain_cover = spec.get("Chain_cover")
    if chain_cover is None:
        if require_cert:
            return False, "missing required 'Chain_cover'"
        return None, "no Chain_cover provided (skipped)"

    model: dict[str, object] = {"chain_cover": chain_cover}
    if (order := spec.get("Order")) is not None:
        model["Order"] = order
    elif require_cert:
        return False, "missing required 'Order'"

    try:
        ok = replay_validator(spec, model)
    except (KeyError, TypeError, ValueError, IndexError) as e:
        return False, f"replay_validator raised on malformed candidate: {e}"

    if not ok:
        return False, "Chain_cover failed replay_validator check"
    return True, ""


def _check_order_cert(
    spec: dict,
    require_cert: bool,
) -> tuple[bool | None, str]:
    """Certificate check for SAT: Order is a valid topological ordering of entities."""
    order = spec.get("Order")
    if order is None:
        if require_cert:
            return False, "missing required 'Order'"
        return None, "no Order provided (skipped)"

    if not isinstance(order, list):
        return False, f"'Order' must be a list, got {type(order).__name__}"

    try:
        order_set = set(order)
    except TypeError:
        return False, "'Order' contains unhashable elements"

    entity_set = set(spec["entities"])
    if len(order) != len(entity_set) or order_set != entity_set:
        return False, "'Order' is not a bijection over entities"

    pos = {entity: idx for idx, entity in enumerate(order)}
    for u, v in spec["dependencies"]:
        if pos[u] >= pos[v]:
            return (
                False,
                f"'Order' violates dependency ({u!r} -> {v!r}): pos[{u!r}]={pos[u]} >= pos[{v!r}]={pos[v]}",
            )

    return True, ""


def _validate_antichain_members(
    members: object,
    label: str,
    entity_set: set,
    G_star: nx.DiGraph,
    workers: int,
    stored_alpha: int | None,
) -> tuple[bool, str]:
    """Validate that members is a duplicate-free antichain of size > workers."""
    if not isinstance(members, list) or not members:
        return False, f"'{label}' must be a non-empty list"

    try:
        member_set = set(members)
    except TypeError:
        return False, f"{label} contains unhashable elements"
    if len(members) != len(member_set):
        return False, f"{label} contains duplicate vertices"

    for v in members:
        if v not in entity_set:
            return False, f"{label} contains unknown entity: {v!r}"

    for u, v in itertools.combinations(members, 2):
        if G_star.has_edge(u, v) or G_star.has_edge(v, u):
            return False, f"{label} pair ({u!r}, {v!r}) is comparable - not an antichain"

    if len(members) <= workers:
        return (
            False,
            f"{label} size {len(members)} <= workers {workers} - not a valid UNSAT proof",
        )

    if stored_alpha is not None and len(members) != stored_alpha:
        return False, f"{label} size {len(members)} != Antichain_size {stored_alpha}"

    return True, ""


def _check_antichain_cert(
    spec: dict,
    G_star: nx.DiGraph,
    require_cert: bool,
) -> tuple[bool | None, str]:
    """Certificate check for UNSAT-budget: Antichain_members are pairwise incomparable and exceed workers."""
    antichain = spec.get("Antichain_members")
    if antichain is None:
        if require_cert:
            return False, "missing required 'Antichain_members'"
        return None, "no Antichain_members provided (skipped)"

    return _validate_antichain_members(
        antichain,
        "Antichain_members",
        set(spec["entities"]),
        G_star,
        spec["workers"],
        spec.get("Antichain_size"),
    )


def _check_unsat_antichain_cert(
    spec: dict,
    G_star: nx.DiGraph,
    require_cert: bool,
) -> tuple[bool | None, str]:
    """Certificate check for UNSAT-budget: unsat_certificate antichain proof."""
    unsat_cert = spec.get("unsat_certificate")
    if unsat_cert is None:
        if require_cert:
            return False, "missing required 'unsat_certificate'"
        return None, "no unsat_certificate provided (skipped)"

    if not isinstance(unsat_cert, dict):
        return False, f"'unsat_certificate' must be a dict, got {type(unsat_cert).__name__}"

    if unsat_cert.get("type") != "antichain":
        return False, f"unsat_certificate.type must be 'antichain', got {unsat_cert.get('type')!r}"

    if "proof" in unsat_cert and not isinstance(unsat_cert["proof"], str):
        return (
            False,
            f"unsat_certificate.proof must be a str, got {type(unsat_cert['proof']).__name__}",
        )

    members = unsat_cert.get("members")
    if members is None:
        return False, "unsat_certificate missing 'members' key"

    ok, reason = _validate_antichain_members(
        members,
        "unsat_certificate.members",
        set(spec["entities"]),
        G_star,
        spec["workers"],
        spec.get("Antichain_size"),
    )
    if not ok:
        return False, reason

    antichain = spec.get("Antichain_members")
    if antichain is not None:
        if not isinstance(antichain, list):
            return False, f"'Antichain_members' must be a list, got {type(antichain).__name__}"
        try:
            antichain_set = set(antichain)
        except TypeError:
            return False, "Antichain_members contains unhashable elements"
        if len(antichain) != len(antichain_set):
            return False, "Antichain_members contains duplicate vertices"
        if antichain_set != set(members):
            return False, "unsat_certificate.members does not match Antichain_members"

    return True, ""


def _check_cycle_cert(
    spec: dict,
    G: nx.DiGraph,
    require_cert: bool,
) -> tuple[bool | None, str]:
    """Certificate check for UNSAT-structural: unsat_certificate cycle edges form a valid closed walk in G."""
    unsat_cert = spec.get("unsat_certificate")
    if unsat_cert is None:
        if require_cert:
            return False, "missing required 'unsat_certificate'"
        return None, "no unsat_certificate provided (skipped)"

    if not isinstance(unsat_cert, dict):
        return False, f"'unsat_certificate' must be a dict, got {type(unsat_cert).__name__}"

    if unsat_cert.get("type") != "cycle":
        return False, f"unsat_certificate.type must be 'cycle', got {unsat_cert.get('type')!r}"

    cycle = unsat_cert.get("cycle")
    if not isinstance(cycle, list) or not cycle:
        return False, "unsat_certificate.cycle must be a non-empty list"

    # Phase 1: validate ALL edge structures up front before any indexing
    for i, edge in enumerate(cycle):
        if not (isinstance(edge, (list, tuple)) and len(edge) == 2):
            return False, f"unsat_certificate.cycle entry {i} must be a 2-element list or tuple: {edge!r}"

    # Phase 2: verify topological continuity (closed walk: v_i == u_{(i+1) mod k})
    k = len(cycle)
    for i in range(k):
        _, v_i = cycle[i]
        u_next, _ = cycle[(i + 1) % k]
        if v_i != u_next:
            return (
                False,
                f"unsat_certificate.cycle is not a closed walk: "
                f"cycle[{i}][1]={v_i!r} != cycle[{(i + 1) % k}][0]={u_next!r}",
            )

    # Phase 3: verify all edges are present in G
    for edge in cycle:
        u, v = edge[0], edge[1]
        try:
            if not G.has_edge(u, v):
                return False, f"unsat_certificate.cycle edge ({u!r} -> {v!r}) is not in G"
        except TypeError:
            return False, f"unsat_certificate.cycle edge has unhashable endpoints: ({u!r}, {v!r})"

    return True, ""


def _print_report(
    name: str,
    n_entities: int,
    n_deps: int,
    dilworth_sat: bool,
    dilworth_alpha: int | None,
    bf_sat: bool | None,
    bf_alpha: int | None,
    bf_conclusive: bool,
    stored_alpha: int | None,
    stored_alpha_agrees: bool,
    solvers_agree: bool,
    alphas_agree: bool,
    cert_results: dict,
    ok: bool,
    sat_flag_agrees: bool = True,
) -> None:
    status = "PASS" if ok else "FAIL"
    print(f"\n{'='*60}")
    print(f"[{status}] {name}")
    print(f"  n={n_entities}  deps={n_deps}")

    print("\n  Solver results:")
    print(f"  {'Solver':<12} {'sat':<8} {'alpha'}")
    print(f"  {'-'*32}")
    alpha_str = str(dilworth_alpha) if dilworth_alpha is not None else "n/a (cycle)"
    print(f"  {'Dilworth*':<12} {str(dilworth_sat):<8} {alpha_str}")
    if bf_conclusive:
        alpha_str = str(bf_alpha) if bf_alpha is not None else "n/a (cycle)"
        print(f"  {'BF-subset':<12} {str(bf_sat):<8} {alpha_str}")
    else:
        print(f"  {'BF-subset':<12} INCONCLUSIVE (n > {BF_CAP})")
    if stored_alpha is not None:
        print(f"  {'stored':<12} {'-':<8} {stored_alpha}")

    if not solvers_agree:
        print("\n  [FAIL] Solver disagreement on sat verdict")
    if not alphas_agree:
        print("\n  [FAIL] Solver disagreement on alpha(G)")
    if not stored_alpha_agrees:
        print(f"\n  [FAIL] Stored Antichain_size {stored_alpha} != solver alpha {dilworth_alpha}")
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
    Run two independent solvers + certificate checks on a parallel_workflow_cover spec.
    Prints results to stdout. Returns True on full agreement, False otherwise.
    Raises KeyError if spec is missing required keys.
    Raises ValueError if spec violates schema or domain constraints.
    """
    _validate_spec(spec)

    entities = spec["entities"]
    dependencies = spec.get("dependencies", [])

    # 1. Dilworth bipartite matching (always conclusive)
    dilworth_sat, dilworth_alpha = _dilworth_solve(spec)

    # 2. BF-subset (conclusive only when n <= BF_CAP)
    bf_sat, bf_alpha, bf_conclusive = _bf_solve(spec)

    if not bf_conclusive:
        logger.warning(
            "BF-subset solver inconclusive (n=%d > BF_CAP=%d); proceeding with Dilworth consensus only",
            len(entities),
            BF_CAP,
        )

    # Consensus on sat verdict
    conclusive_sats: list[bool] = [dilworth_sat]
    conclusive_alphas: list[int | None] = [dilworth_alpha]
    if bf_conclusive:
        assert bf_sat is not None
        conclusive_sats.append(bf_sat)
        conclusive_alphas.append(bf_alpha)

    if not conclusive_sats:
        raise RuntimeError("All verification engines inconclusive; cannot determine sat verdict")

    solvers_agree = len(set(conclusive_sats)) == 1
    alphas_agree = len(set(conclusive_alphas)) == 1

    # Stored antichain size agreement
    stored_alpha = spec.get("Antichain_size")
    stored_alpha_agrees = stored_alpha is None or stored_alpha == dilworth_alpha

    # Certificate checks - dispatch on verdict
    cert_results: dict[str, tuple[bool | None, str]] = {}

    G = build_dependency_graph(spec)
    G_star = nx.transitive_closure(G) if dilworth_alpha is not None else None

    if dilworth_sat:
        cert_results["chain_cover"] = _check_chain_cover_cert(spec, require_cert)
        cert_results["order"] = _check_order_cert(spec, require_cert)
    elif dilworth_alpha is not None:
        # UNSAT-budget
        assert G_star is not None
        cert_results["antichain"] = _check_antichain_cert(spec, G_star, require_cert)
        cert_results["unsat_certificate"] = _check_unsat_antichain_cert(
            spec, G_star, require_cert
        )
    else:
        # UNSAT-structural (cycle)
        cert_results["cycle"] = _check_cycle_cert(spec, G, require_cert)

    cert_ok = (
        all(v[0] is True for v in cert_results.values())
        if require_cert
        else all(v[0] is not False for v in cert_results.values())
    )

    sat_flag_agrees = True if "sat" not in spec else (solvers_agree and spec["sat"] is dilworth_sat)

    ok = solvers_agree and alphas_agree and stored_alpha_agrees and sat_flag_agrees and cert_ok

    _print_report(
        name=name,
        n_entities=len(entities),
        n_deps=len(dependencies),
        dilworth_sat=dilworth_sat,
        dilworth_alpha=dilworth_alpha,
        bf_sat=bf_sat,
        bf_alpha=bf_alpha,
        bf_conclusive=bf_conclusive,
        stored_alpha=stored_alpha,
        stored_alpha_agrees=stored_alpha_agrees,
        solvers_agree=solvers_agree,
        alphas_agree=alphas_agree,
        cert_results=cert_results,
        ok=ok,
        sat_flag_agrees=sat_flag_agrees,
    )

    return ok
