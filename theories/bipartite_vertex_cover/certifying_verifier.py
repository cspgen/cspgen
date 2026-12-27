"""
Pattern 2 - Linear Certifying Verification for bipartite_vertex_cover (T1.1).

Single-pass, zero-dependency certifying verifier. Validates a pre-certified spec dict
(from catalog or generator output) without running any solver or graph algorithm.
Complexity: O(|V| + |E|) per verification.

SAT certificate: Vertex_cover - a list of vertices covering all edges in <= k vertices.
UNSAT certificate: unsat_certificate.matching - a vertex-disjoint matching of size > k.

By Koenig's theorem, a matching of size tau > k is a proof that no cover of size <= k exists.

This module does NOT import from spec_models.py (Step 5) - implements inline checks.
"""

from __future__ import annotations


def _validate_vertices(vertices: object) -> tuple[bool, str, set]:
    if not isinstance(vertices, list):
        return False, f"'vertices' must be a list, got {type(vertices).__name__}", set()
    if len(vertices) < 2:
        return False, f"'vertices' must have at least 2 elements, got {len(vertices)}", set()
    try:
        vertex_set = set(vertices)
    except TypeError as e:
        return False, f"vertices contains unhashable elements: {e}", set()
    if len(vertex_set) != len(vertices):
        return False, "'vertices' contains duplicate elements", set()
    return True, "", vertex_set


def _validate_edges(edges: object, vertex_set: set) -> tuple[bool, str, set[tuple]]:
    if not isinstance(edges, list):
        return False, f"'edges' must be a list, got {type(edges).__name__}", set()

    # Build symmetric edge set; guard against unhashable endpoints and validate E subset of V*V
    edge_set: set[tuple] = set()
    seen_edges: set[frozenset] = set()
    for edge in edges:
        if not (isinstance(edge, (list, tuple)) and len(edge) == 2):
            return False, f"edge must be a 2-element sequence, got {edge!r}", set()
        u, v = edge[0], edge[1]
        try:
            u_in = u in vertex_set
            v_in = v in vertex_set
        except TypeError:
            return False, f"edge endpoints must be hashable, got {edge!r}", set()
        if not u_in:
            return False, f"edge endpoint {u!r} is not in 'vertices'", set()
        if not v_in:
            return False, f"edge endpoint {v!r} is not in 'vertices'", set()
        if u == v:
            return False, f"self-loop not allowed: edge ({u!r}, {v!r})", set()
        key = frozenset({u, v})
        if key in seen_edges:
            return False, f"duplicate edge ({u!r}, {v!r})", set()
        seen_edges.add(key)
        edge_set.add((u, v))
        edge_set.add((v, u))
    return True, "", edge_set


def verify_candidate(spec: dict) -> tuple[bool, str]:
    """
    Validate a pre-certified bipartite_vertex_cover spec dict.

    Returns (True, "") on pass.
    Returns (False, reason) on any validation failure.
    Never raises - missing keys and malformed data return (False, reason) (P5 [candidate-contract]).
    """
    if not isinstance(spec, dict):
        return False, f"spec must be a dict, got {type(spec).__name__}"

    # Required structural keys
    for key in ("vertices", "edges", "k", "sat"):
        if key not in spec:
            return False, f"spec missing required key: '{key}'"

    ok, reason, vertex_set = _validate_vertices(spec.get("vertices"))
    if not ok:
        return False, reason

    if "n" in spec and spec["n"] is not None:
        n_val = spec["n"]
        if isinstance(n_val, bool) or not isinstance(n_val, int):
            return False, f"metadata 'n' must be an integer (bool excluded), got {n_val!r}"
        if n_val != len(spec["vertices"]):
            return False, f"metadata 'n' ({n_val}) does not match len(vertices) ({len(spec['vertices'])})"

    ok, reason, edge_set = _validate_edges(spec.get("edges"), vertex_set)
    if not ok:
        return False, reason

    k = spec.get("k")
    if isinstance(k, bool) or not isinstance(k, int):
        return False, f"'k' must be an integer (bool excluded), got {k!r}"
    if k < 0:
        return False, f"'k' must be >= 0, got {k}"

    sat = spec.get("sat")
    if sat is True:
        return _verify_sat_candidate(spec, vertex_set, edge_set, k)
    if sat is False:
        return _verify_unsat_candidate(spec, vertex_set, edge_set, k)
    return False, f"'sat' must be True or False, got {sat!r}"


def _verify_sat_certificate(spec: dict, cover_set: set) -> tuple[bool, str]:
    if "sat_certificate" not in spec or spec["sat_certificate"] is None:
        return True, ""
    sc = spec["sat_certificate"]
    if sc == "SAT":
        return True, ""
    if not isinstance(sc, dict):
        return False, f"invalid sat_certificate: {sc!r}"
    if sc.get("type") != "vertex_cover":
        return False, f"sat_certificate.type must be 'vertex_cover', got {sc.get('type')!r}"
    sc_cover = sc.get("cover")
    if not isinstance(sc_cover, list):
        return False, f"sat_certificate.cover must be a list, got {type(sc_cover).__name__}"
    try:
        sc_set = set(sc_cover)
    except TypeError:
        return False, "sat_certificate.cover contains unhashable elements"
    if len(sc_set) != len(sc_cover):
        return False, "sat_certificate.cover contains duplicate vertices"
    if sc_set != cover_set:
        return False, "sat_certificate.cover does not match Vertex_cover"
    return True, ""


def _verify_sat_candidate(
    spec: dict,
    vertex_set: set,
    edge_set: set,
    k: int,
) -> tuple[bool, str]:
    """Verify a SAT-labelled spec: Vertex_cover covers all edges in <= k vertices."""
    cover = spec.get("Vertex_cover")
    if cover is None:
        return False, "SAT spec missing 'Vertex_cover'"

    if not isinstance(cover, list):
        return False, f"'Vertex_cover' must be a list, got {type(cover).__name__}"

    # All cover vertices must exist in spec["vertices"]
    for v in cover:
        try:
            is_member = v in vertex_set
        except TypeError:
            return False, f"cover vertex {v!r} is unhashable"
        if not is_member:
            return False, f"cover vertex {v!r} is not in vertices"

    cover_set = set(cover)
    if len(cover_set) != len(cover):
        return False, "Vertex_cover contains duplicate vertices"

    if len(cover) > k:
        return False, f"cover size {len(cover)} > k={k}"

    # tau present and matches cover size (minimality claim)
    tau = spec.get("tau")
    if tau is None:
        return False, "SAT spec missing 'tau'"
    if isinstance(tau, bool) or not isinstance(tau, int) or tau < 0:
        return False, f"'tau' must be a non-negative integer (bool excluded), got {tau!r}"
    if len(cover) != tau:
        return False, f"len(Vertex_cover)={len(cover)} != tau={tau}"

    edges = spec.get("edges", [])
    if not edges and tau != 0:
        return False, f"empty edge set requires tau == 0, got {tau}"
    if edges and tau == 0:
        return False, "non-empty edge set requires tau >= 1, got 0"

    # Every edge must have at least one endpoint in the cover
    for edge in edges:
        u, v = edge[0], edge[1]
        if u not in cover_set and v not in cover_set:
            return False, f"edge ({u!r}, {v!r}) is not covered"

    return _verify_sat_certificate(spec, cover_set)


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


def _verify_unsat_candidate(
    spec: dict,
    vertex_set: set,
    edge_set: set,
    k: int,
) -> tuple[bool, str]:
    """Verify an UNSAT-labelled spec: matching certificate proves no cover of size <= k."""
    unsat_cert = spec.get("unsat_certificate")
    if unsat_cert is None:
        return False, "UNSAT spec missing 'unsat_certificate'"

    if not isinstance(unsat_cert, dict):
        return False, f"'unsat_certificate' must be a dict, got {type(unsat_cert).__name__}"

    if unsat_cert.get("type") != "matching":
        return False, f"unsat_certificate.type must be 'matching', got {unsat_cert.get('type')!r}"

    matching = unsat_cert.get("matching")
    if matching is None:
        return False, "unsat_certificate missing 'matching' key"

    if not isinstance(matching, list):
        return False, f"unsat_certificate.matching must be a list, got {type(matching).__name__}"

    # All matching edge endpoints must exist in spec["vertices"]
    seen_endpoints: set = set()
    for edge in matching:
        if not (isinstance(edge, (list, tuple)) and len(edge) == 2):
            return False, f"matching entry must be a 2-element sequence, got {edge!r}"
        u, v = edge[0], edge[1]
        try:
            u_in = u in vertex_set
            v_in = v in vertex_set
        except TypeError:
            return False, f"unhashable endpoint in matching edge {edge!r}"
        if not u_in or not v_in:
            return False, f"matching edge ({u!r}, {v!r}) references unknown vertex"
        # All matching edges must exist in spec["edges"] (edge_set is symmetric)
        if (u, v) not in edge_set:
            return False, f"matching edge ({u!r}, {v!r}) is not in spec edges"
        # Matching must be vertex-disjoint
        if u in seen_endpoints or v in seen_endpoints:
            return False, f"matching is not vertex-disjoint: endpoint reused at ({u!r}, {v!r})"
        seen_endpoints.add(u)
        seen_endpoints.add(v)

    # tau present and matches matching size
    tau = spec.get("tau")
    if tau is None:
        return False, "UNSAT spec missing 'tau'"
    if isinstance(tau, bool) or not isinstance(tau, int):
        return False, f"'tau' must be a non-negative integer (bool excluded), got {tau!r}"
    if len(matching) != tau:
        return False, f"len(matching)={len(matching)} != tau={tau}"

    # tau > k: the matching proves no cover of size <= k exists (Koenig's theorem)
    if tau <= k:
        return False, f"tau={tau} <= k={k}: matching does not prove UNSAT"

    tau_ok, tau_reason = _validate_cert_tau(unsat_cert, tau)
    if not tau_ok:
        return False, tau_reason

    return True, ""
