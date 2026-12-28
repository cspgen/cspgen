"""
Pattern 1 - Multi-Solver Consensus for bipartite_vertex_cover (T1.1).
Called by tools/verify_puzzle.py via theories/registry.THEORY_REGISTRY.

Three independent engines cross-check sat verdict and tau (minimum vertex cover size):
  1. NetworkX bipartite matching (primary) - Koenig's theorem via alternating-path BFS
  2. Z3 ILP (secondary)                  - 0/1 optimisation, orthogonal to matching
  3. BF-enum (cross-check)               - exhaustive subset enumeration, stdlib only

Certificate checks validate:
  SAT branch:   Vertex_cover in spec (cover membership, size, minimality, edge coverage)
  UNSAT branch: unsat_certificate.matching in spec (disjoint matching, size, Koenig proof)
"""

from __future__ import annotations

import logging

import z3

from theories.bipartite_vertex_cover.solver import BipartiteVertexCoverTheory
from theories.bipartite_vertex_cover.solver_bf import solve_bf
from theories.bipartite_vertex_cover.solver_z3 import solve_z3

logger = logging.getLogger(__name__)

_BIPARTITE_VERTEX_COVER_THEORY = BipartiteVertexCoverTheory()


def _validate_optional_metadata(spec: dict, n_vertices: int) -> None:
    """Validate optional 'n' and 'sat' metadata fields."""
    if "n" in spec and spec["n"] is not None:
        n_val = spec["n"]
        if isinstance(n_val, bool) or not isinstance(n_val, int):
            raise ValueError(f"metadata 'n' must be an integer (bool excluded), got {n_val!r}")
        if n_val != n_vertices:
            raise ValueError(f"metadata 'n' ({n_val}) does not match len(vertices) ({n_vertices})")
    if "sat" in spec and not isinstance(spec["sat"], bool):
        raise ValueError(f"'sat' must be a bool, got {spec['sat']!r}")


def _validate_spec(spec: dict) -> None:  # noqa: C901  # Structural: R7 flat boundary checklist
    """Boundary schema and relational integrity (R7). Raises KeyError / ValueError."""
    if not isinstance(spec, dict):
        raise ValueError(f"spec must be a dict, got {type(spec).__name__}")
    for key in ("vertices", "edges", "k"):
        if key not in spec:
            raise KeyError(f"spec missing required key: '{key}'")

    vertices = spec["vertices"]
    if not isinstance(vertices, list):
        raise ValueError(f"'vertices' must be a list, got {type(vertices).__name__}")
    if len(vertices) < 2:
        raise ValueError(f"'vertices' must have at least 2 elements, got {len(vertices)}")

    try:
        vertex_set = set(vertices)
    except TypeError as e:
        raise ValueError(f"all items in 'vertices' must be hashable: {e}") from e

    if len(vertices) != len(vertex_set):
        raise ValueError("duplicate entries found in 'vertices'")

    _validate_optional_metadata(spec, len(vertices))

    k = spec["k"]
    if isinstance(k, bool) or not isinstance(k, int):
        raise ValueError(f"'k' must be an integer (bool excluded), got {k!r}")
    if k < 0:
        raise ValueError(f"'k' must be >= 0, got {k}")

    edges = spec["edges"]
    if not isinstance(edges, list):
        raise ValueError(f"'edges' must be a list, got {type(edges).__name__}")

    seen_edges: set[frozenset] = set()
    for i, edge in enumerate(edges):
        if not (isinstance(edge, (tuple, list)) and len(edge) == 2):
            raise ValueError(f"edge at index {i} must be a 2-tuple: {edge!r}")
        u, v = edge[0], edge[1]
        try:
            u_in = u in vertex_set
            v_in = v in vertex_set
        except TypeError as e:
            raise ValueError(f"edge endpoints must be hashable: {edge!r}") from e
        if not u_in or not v_in:
            missing_nodes = [x for x in (u, v) if x not in vertex_set]
            raise ValueError(
                f"edge ({u!r}, {v!r}) references unknown vertex: {missing_nodes}"
            )
        if u == v:
            raise ValueError(f"edge ({u!r}, {v!r}) is a self-loop")
        edge_key = frozenset({u, v})
        if edge_key in seen_edges:
            raise ValueError(f"duplicate edge ({u!r}, {v!r})")
        seen_edges.add(edge_key)

    tau = spec.get("tau")
    if tau is not None:
        if isinstance(tau, bool) or not isinstance(tau, int):
            raise ValueError(f"'tau' must be a non-negative integer (bool excluded), got {tau!r}")
        if tau < 0:
            raise ValueError(f"'tau' must be >= 0, got {tau}")


def _nx_solve(spec: dict) -> tuple[bool, int | None]:
    """NetworkX bipartite matching. Returns (sat, tau)."""
    res = _BIPARTITE_VERTEX_COVER_THEORY.solve(spec)
    tau = res.formal_record.get("tau")
    return res.sat, tau


def _z3_solve(spec: dict) -> tuple[bool | None, int | None, bool]:
    """Z3 ILP cross-check. Returns (sat, tau, conclusive)."""
    try:
        res = solve_z3(spec)
    except (z3.Z3Exception, RuntimeError) as exc:
        logger.warning("Z3 solver inconclusive due to resource limits or solver fault: %s", exc)
        return (None, None, False)
    tau = res.formal_record.get("tau")
    return (res.sat, tau, True)


def _bf_solve(spec: dict) -> tuple[bool | None, int | None, bool]:
    """BF enumeration cross-check. Returns (sat, tau, conclusive)."""
    n = len(spec["vertices"])
    if n > 15:
        logger.warning("BF-enum solver inconclusive: n=%d exceeds BF_CAP=15", n)
        return (None, None, False)
    try:
        res = solve_bf(spec)
    except RuntimeError as exc:
        logger.warning("BF-enum solver inconclusive: %s", exc)
        return (None, None, False)
    tau = res.formal_record.get("tau")
    return (res.sat, tau, True)


def _check_cover_cert(
    spec: dict,
    vertex_set: set,
    edge_set: set,
    nx_tau: int,
    require_cert: bool,
) -> tuple[bool | None, str]:
    """P5 candidate verification for SAT vertex cover certificate."""
    cover = spec.get("Vertex_cover")
    if cover is None:
        cover = spec.get("cover")
    if cover is None:
        if require_cert:
            return False, "missing required 'Vertex_cover'"
        return None, "no Vertex_cover provided (skipped)"

    if not isinstance(cover, list):
        return False, f"'Vertex_cover' must be a list, got {type(cover).__name__}"

    for v in cover:
        try:
            is_member = v in vertex_set
        except TypeError:
            is_member = False
        if not is_member:
            return False, f"cover vertex {v!r} is not in vertices"

    if len(cover) > spec["k"]:
        return False, f"cover size {len(cover)} > k={spec['k']}"

    if len(cover) != nx_tau:
        return False, f"cover size {len(cover)} != tau={nx_tau} (minimality claim)"

    cover_set = set(cover)
    if len(cover_set) != len(cover):
        return False, "Vertex_cover contains duplicate vertices"
    for u, v in edge_set:
        if u not in cover_set and v not in cover_set:
            return False, f"edge ({u!r}, {v!r}) is not covered"

    return True, ""


def _validate_cert_tau(unsat_cert: dict, expected_tau: int) -> tuple[bool, str]:
    """Validate unsat_certificate.tau matches expected_tau as a strict int."""
    if "tau" not in unsat_cert:
        return False, "unsat_certificate missing 'tau' key"
    cert_tau = unsat_cert["tau"]
    if isinstance(cert_tau, bool) or not isinstance(cert_tau, int):
        return (
            False,
            f"unsat_certificate.tau must be an integer (bool excluded), got {cert_tau!r}",
        )
    if cert_tau != expected_tau:
        return False, f"unsat_certificate.tau={cert_tau} != tau={expected_tau}"
    return True, ""


def _check_matching_cert(
    spec: dict,
    vertex_set: set,
    edge_set: set,
    nx_tau: int,
    require_cert: bool,
) -> tuple[bool | None, str]:
    """P5 candidate verification for UNSAT Koenig matching certificate."""
    unsat_cert = spec.get("unsat_certificate")
    if unsat_cert is None:
        if require_cert:
            return False, "missing required 'unsat_certificate'"
        return None, "no unsat_certificate provided (skipped)"

    if not isinstance(unsat_cert, dict):
        return False, f"'unsat_certificate' must be a dict, got {type(unsat_cert).__name__}"

    if unsat_cert.get("type") != "matching":
        return False, f"unsat_certificate.type must be 'matching', got {unsat_cert.get('type')!r}"

    matching = unsat_cert.get("matching")
    if matching is None:
        return False, "unsat_certificate missing 'matching' key"

    if not isinstance(matching, list):
        return False, f"unsat_certificate.matching must be a list, got {type(matching).__name__}"

    seen_endpoints: set = set()
    for edge in matching:
        if not (isinstance(edge, (list, tuple)) and len(edge) == 2):
            return False, f"matching entry must be a 2-tuple, got {edge!r}"
        u, v = edge[0], edge[1]
        try:
            u_in = u in vertex_set
            v_in = v in vertex_set
        except TypeError:
            return False, f"unhashable endpoint in matching edge {edge!r}"
        if not u_in or not v_in:
            return False, f"matching edge ({u!r}, {v!r}) references unknown vertex"
        if (u, v) not in edge_set and (v, u) not in edge_set:
            return False, f"matching edge ({u!r}, {v!r}) is not in spec edges"
        if u in seen_endpoints or v in seen_endpoints:
            return False, f"matching is not vertex-disjoint: endpoint reused at ({u!r}, {v!r})"
        seen_endpoints.add(u)
        seen_endpoints.add(v)

    if len(matching) != nx_tau:
        return False, f"matching size {len(matching)} != tau={nx_tau}"

    tau_ok, tau_reason = _validate_cert_tau(unsat_cert, nx_tau)
    if not tau_ok:
        return False, tau_reason

    if nx_tau <= spec["k"]:
        return False, f"tau={nx_tau} <= k={spec['k']} (matching does not prove UNSAT)"

    return True, ""


def _print_report(
    name: str,
    n_vertices: int,
    n_edges: int,
    nx_sat: bool,
    nx_tau: int | None,
    z3_sat: bool | None,
    z3_tau: int | None,
    z3_conclusive: bool,
    bf_sat: bool | None,
    bf_tau: int | None,
    bf_conclusive: bool,
    stored_tau: int | None,
    stored_tau_agrees: bool,
    solvers_agree: bool,
    taus_agree: bool,
    cert_results: dict,
    ok: bool,
    sat_flag_agrees: bool = True,
) -> None:
    status = "PASS" if ok else "FAIL"
    print(f"\n{'=' * 30}")
    print(f"[{status}] {name}")
    print(f"  n={n_vertices}  m={n_edges}")

    print("\n  Solver results:")
    print(f"  {'Solver':<10} {'sat':<8} {'tau'}")
    print(f"  {'--------':<10} {'------':<8} {'---'}")

    tau_str = str(nx_tau) if nx_tau is not None else "n/a"
    print(f"  {'NetworkX*':<10} {str(nx_sat):<8} {tau_str}")

    if z3_conclusive:
        tau_str = str(z3_tau) if z3_tau is not None else "n/a"
        print(f"  {'Z3':<10} {str(z3_sat):<8} {tau_str}")
    else:
        print(f"  {'Z3':<10} INCONCLUSIVE")

    if bf_conclusive:
        tau_str = str(bf_tau) if bf_tau is not None else "n/a"
        print(f"  {'BF-enum':<10} {str(bf_sat):<8} {tau_str}")
    else:
        print(f"  {'BF-enum':<10} INCONCLUSIVE")

    if stored_tau is not None:
        print(f"  {'stored':<10} {'-':<8} {stored_tau}")

    if not solvers_agree:
        print("\n  [FAIL] Solver disagreement on sat verdict")
    if not taus_agree:
        print("\n  [FAIL] Solver disagreement on tau")
    if not stored_tau_agrees:
        print(f"\n  [FAIL] Stored tau {stored_tau} != solver tau {nx_tau}")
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
    Run three independent solvers + certificate checks on a bipartite_vertex_cover spec.
    Prints results to stdout. Returns True on full agreement, False otherwise.
    Raises KeyError if spec is missing required keys.
    Raises ValueError if spec violates schema or domain constraints.
    Raises RuntimeError if all engines are inconclusive (R10 [multistate-propagation]).
    """
    _validate_spec(spec)

    vertices = spec["vertices"]
    edges = spec["edges"]
    vertex_set = set(vertices)
    # Build symmetric edge set: graph is undirected, matching may store (u,v) or (v,u)
    edge_set: set[tuple] = set()
    for e in edges:
        edge_set.add((e[0], e[1]))
        edge_set.add((e[1], e[0]))

    # 1. NetworkX bipartite matching (primary)
    nx_sat, nx_tau = _nx_solve(spec)

    # 2. Z3 ILP cross-check (graceful degradation per R10)
    z3_sat, z3_tau, z3_conclusive = _z3_solve(spec)

    # 3. BF enumeration cross-check (graceful degradation if n > BF_CAP)
    bf_sat, bf_tau, bf_conclusive = _bf_solve(spec)

    # Consensus on sat verdict
    conclusive_sats: list[bool] = []
    if nx_sat is not None:
        conclusive_sats.append(nx_sat)
    if z3_conclusive and z3_sat is not None:
        conclusive_sats.append(z3_sat)
    if bf_conclusive and bf_sat is not None:
        conclusive_sats.append(bf_sat)

    if not conclusive_sats:
        raise RuntimeError(
            "All verification engines inconclusive; cannot determine sat verdict"
        )

    solvers_agree = len(set(conclusive_sats)) == 1

    # Consensus on tau across conclusive engines - raw set comparison, no None filtering.
    all_taus: set = set()
    if nx_sat is not None:
        all_taus.add(nx_tau)
    if z3_conclusive:
        all_taus.add(z3_tau)
    if bf_conclusive:
        all_taus.add(bf_tau)
    taus_agree = len(all_taus) == 1

    # Stored tau agreement
    stored_tau = spec.get("tau")
    stored_tau_agrees = stored_tau is None or stored_tau == nx_tau

    # Certificate checks - dispatch on verdict modality (P6 [solver-consensus])
    cert_results: dict[str, tuple[bool | None, str]] = {}
    if nx_sat is True:
        cert_results["cover"] = _check_cover_cert(
            spec, vertex_set, edge_set, nx_tau, require_cert  # type: ignore[arg-type]  # tau is int when nx_sat is True
        )
    elif nx_sat is False:
        cert_results["matching"] = _check_matching_cert(
            spec, vertex_set, edge_set, nx_tau, require_cert  # type: ignore[arg-type]  # tau is int when nx_sat is False
        )

    cert_ok = (
        all(v[0] is True for v in cert_results.values())
        if require_cert
        else all(v[0] is not False for v in cert_results.values())
    )

    sat_flag_agrees = True if "sat" not in spec else (solvers_agree and spec["sat"] is nx_sat)

    ok = solvers_agree and taus_agree and stored_tau_agrees and sat_flag_agrees and cert_ok

    _print_report(
        name=name,
        n_vertices=len(vertices),
        n_edges=len(edges),
        nx_sat=nx_sat,
        nx_tau=nx_tau,
        z3_sat=z3_sat,
        z3_tau=z3_tau,
        z3_conclusive=z3_conclusive,
        bf_sat=bf_sat,
        bf_tau=bf_tau,
        bf_conclusive=bf_conclusive,
        stored_tau=stored_tau,
        stored_tau_agrees=stored_tau_agrees,
        solvers_agree=solvers_agree,
        taus_agree=taus_agree,
        cert_results=cert_results,
        ok=ok,
        sat_flag_agrees=sat_flag_agrees,
    )

    return ok
