"""
Solver for bipartite_vertex_cover puzzles (T1.1).

Given bipartite graph G = (V, E) and budget K >= 1, determines whether a
vertex cover C subset of V of size <= K exists.

By Koenig's theorem: min vertex cover size tau(G) = max matching size nu(G).

SAT  iff tau(G) <= K  (witness = minimum vertex cover C extracted via alternating path)
UNSAT iff tau(G) > K  (certificate = maximum matching M of size tau > K)
"""

import copy
import math
from collections import deque

import networkx as nx
from pydantic import BaseModel

from theories.base import SolveResult, SpecContractError, TheoryBase
from theories.bipartite_vertex_cover.prefilter import (
    compute_tau,
)
from theories.bipartite_vertex_cover.replay_validator import (
    validate_witness as _validate_witness,
)
from theories.bipartite_vertex_cover.valid_state import valid_state as _valid_state


class _BipartiteVertexCoverExtractedSpec(BaseModel):
    theory: str
    vertices: list[str]
    edges: list[list[str]]
    k: int


def _validate_vertices(vertices: object) -> set:
    """Validate that vertices is a collection of unique hashable nodes."""
    if not isinstance(vertices, (list, tuple, set, frozenset)):
        raise TypeError(
            f"bipartite_vertex_cover: 'vertices' must be a list/tuple/set, got {type(vertices).__name__}"
        )
    try:
        vertex_set = set(vertices)
    except TypeError as exc:
        raise ValueError("bipartite_vertex_cover: 'vertices' must contain hashable elements") from exc
    if len(vertex_set) != len(vertices):
        raise ValueError("bipartite_vertex_cover: 'vertices' must not contain duplicates")
    return vertex_set


def _validate_edges(edges: object, vertex_set: set) -> None:
    """Validate that edges is a collection of distinct undirected pairs with endpoints in vertex_set."""
    if not isinstance(edges, (list, tuple, set, frozenset)):
        raise TypeError(
            f"bipartite_vertex_cover: 'edges' must be a list/tuple/set, got {type(edges).__name__}"
        )
    seen: set[frozenset] = set()
    for edge in edges:
        if not isinstance(edge, (list, tuple)) or len(edge) != 2:
            raise ValueError(
                f"bipartite_vertex_cover: each edge must be a 2-element list/tuple, got {edge!r}"
            )
        u, v = edge
        try:
            endpoints_valid = (u in vertex_set) and (v in vertex_set)
        except TypeError as exc:
            raise ValueError("bipartite_vertex_cover: edge endpoints must be hashable") from exc
        if not endpoints_valid:
            raise ValueError(
                f"bipartite_vertex_cover: edge {edge!r} references vertex not in 'vertices'"
            )
        if u == v:
            raise ValueError(
                f"bipartite_vertex_cover: self-loop edge {edge!r} is not allowed"
            )
        key = frozenset({u, v})
        if key in seen:
            raise ValueError(
                f"bipartite_vertex_cover: duplicate edge {edge!r}"
            )
        seen.add(key)


def _validate_spec_schema(spec: dict) -> None:
    """Validate minimal schema and types for bipartite_vertex_cover.solve()."""
    if not isinstance(spec, dict):
        raise TypeError(f"bipartite_vertex_cover: spec must be a dict, got {type(spec).__name__}")
    missing = {"vertices", "edges", "k"} - set(spec.keys())
    if missing:
        raise KeyError(f"bipartite_vertex_cover: spec missing required keys {sorted(missing)}")
    vertex_set = _validate_vertices(spec["vertices"])
    _validate_edges(spec["edges"], vertex_set)
    k = spec["k"]
    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError(f"bipartite_vertex_cover: 'k' must be an int, got {type(k).__name__}")
    if k < 0:
        raise ValueError(f"bipartite_vertex_cover: 'k' must be >= 0, got {k}")


def _spec_valid(spec: object) -> bool:
    """Return True iff spec passes schema validation, has no self-loops/duplicate edges, and is bipartite."""
    try:
        if not isinstance(spec, dict):
            return False
        _validate_spec_schema(spec)
        G = nx.Graph()
        G.add_nodes_from(spec["vertices"])
        G.add_edges_from(spec["edges"])
        return nx.is_bipartite(G)
    except (KeyError, TypeError, ValueError):
        return False


def equivalence_check(spec_orig: dict, spec_extr: dict) -> bool:
    """Entity-set, named undirected edge-set, and capacity equality check (sec. 7)."""
    if not _spec_valid(spec_orig) or not _spec_valid(spec_extr):
        return False
    if set(spec_orig["vertices"]) != set(spec_extr["vertices"]):
        return False
    edges_orig = frozenset(frozenset(e) for e in spec_orig["edges"])
    edges_extr = frozenset(frozenset(e) for e in spec_extr["edges"])
    if edges_orig != edges_extr:
        return False
    return spec_orig["k"] == spec_extr["k"]


def _parse_integer_deficit(deficit: int | float) -> int:
    """Validate and normalize deficit as a positive integer (>= 1, non-bool)."""
    if (
        isinstance(deficit, bool)
        or not isinstance(deficit, (int, float))
        or not math.isfinite(deficit)
    ):
        raise ValueError(
            f"bipartite_vertex_cover.make_twin: deficit must be a positive integer "
            f"(>= 1), got {deficit!r}"
        )
    if isinstance(deficit, float) and not deficit.is_integer():
        raise ValueError(
            f"bipartite_vertex_cover.make_twin: deficit must be an integer (>= 1), "
            f"got {deficit!r}"
        )
    deficit_int = int(deficit)
    if deficit_int < 1:
        raise ValueError(
            f"bipartite_vertex_cover.make_twin: deficit must be >= 1, got {deficit!r}"
        )
    return deficit_int


def _build_bipartite_graph(spec: dict, context: str) -> nx.Graph:
    """Build undirected graph from spec and verify bipartiteness."""
    G = nx.Graph()
    G.add_nodes_from(spec["vertices"])
    G.add_edges_from(spec["edges"])
    if not nx.is_bipartite(G):
        raise SpecContractError(
            f"bipartite_vertex_cover.{context}: graph is not bipartite"
        )
    return G


def _greedy_matching_size(G: nx.Graph) -> int:
    """Deterministic max-degree-sum greedy maximal matching size."""
    deg = dict(G.degree())
    ordered_edges = sorted(
        G.edges(),
        key=lambda e: (
            -(deg[e[0]] + deg[e[1]]),
            min(str(e[0]), str(e[1])),
            max(str(e[0]), str(e[1])),
        ),
    )
    matched: set = set()
    count = 0
    for u, v in ordered_edges:
        if u not in matched and v not in matched:
            matched.add(u)
            matched.add(v)
            count += 1
    return count


class BipartiteVertexCoverTheory(TheoryBase):

    def __init__(self) -> None:
        self._tau: int | None = None

    def prefilter(self, spec: dict) -> bool:
        from theories.bipartite_vertex_cover.prefilter import prefilter as _prefilter
        return _prefilter(spec)

    def validate_boundary_conditions(self, spec: dict) -> None:
        try:
            _validate_spec_schema(spec)
        except SpecContractError:
            raise
        except (KeyError, TypeError, ValueError) as exc:
            raise SpecContractError(
                f"spec structure invalid at boundary check: {exc}"
            ) from exc

    def solve(self, spec: dict) -> SolveResult:
        self._tau = None
        _validate_spec_schema(spec)
        G = nx.Graph()
        G.add_nodes_from(spec["vertices"])
        G.add_edges_from(spec["edges"])

        if not nx.is_bipartite(G):
            raise SpecContractError("bipartite_vertex_cover.solve: graph is not bipartite")

        color = nx.bipartite.color(G)
        left_nodes = {n for n, c in color.items() if c == 0}
        right_nodes = set(G.nodes()) - left_nodes

        matching = nx.bipartite.maximum_matching(G, top_nodes=left_nodes)
        tau = len(matching) // 2
        self._tau = tau

        matching_pairs = [[u, matching[u]] for u in sorted(left_nodes, key=str) if u in matching]

        if tau <= spec["k"]:
            cover = self._extract_cover(G, left_nodes, right_nodes, matching)
            sorted_cover = sorted(cover, key=str)
            return SolveResult(
                sat=True,
                model={"cover": sorted_cover},
                formal_record={
                    "tau": tau,
                    "Vertex_cover": sorted_cover,
                    "Max_matching": matching_pairs,
                    "sat_certificate": "SAT",
                    "unsat_certificate": None,
                },
            )
        return SolveResult(
            sat=False,
            model=None,
            formal_record={
                "tau": tau,
                "Vertex_cover": None,
                "Max_matching": matching_pairs,
                "sat_certificate": None,
                "unsat_certificate": {
                    "type": "matching",
                    "matching": matching_pairs,
                    "tau": tau,
                    "proof": f"Koenig's theorem: min vertex cover size equals max matching size tau={tau} > k={spec['k']}",
                    "argument": (
                        f"The {tau} edges in the maximum matching form a Koenig certificate: "
                        f"no vertex cover of size < {tau} can cover all matching edges since "
                        f"they are vertex-disjoint."
                    ),
                },
            },
        )

    def _extract_cover(
        self,
        G: nx.Graph,
        left_nodes: set,
        right_nodes: set,
        matching: dict,
    ) -> set:
        """Extract minimum vertex cover via Koenig alternating-path BFS."""
        matched_left = {u for u in left_nodes if u in matching}
        unmatched_left = left_nodes - matched_left

        # BFS from unmatched left nodes via alternating paths
        visited = set(unmatched_left)
        queue = deque(unmatched_left)

        while queue:
            node = queue.popleft()
            if node in left_nodes:
                # From left: follow unmatched edges to right
                for neighbor in G.neighbors(node):
                    if neighbor not in visited and matching.get(node) != neighbor:
                        visited.add(neighbor)
                        queue.append(neighbor)
            else:
                # From right: follow matched edge back to left
                left_match = matching.get(node)
                if left_match is not None and left_match in left_nodes and left_match not in visited:
                    visited.add(left_match)
                    queue.append(left_match)

        z_left = visited & left_nodes
        z_right = visited & right_nodes
        return (left_nodes - z_left) | z_right

    def _compute_tau(self, spec: dict) -> int:
        G = nx.Graph()
        G.add_nodes_from(spec["vertices"])
        G.add_edges_from(spec["edges"])
        if not nx.is_bipartite(G):
            raise SpecContractError("bipartite_vertex_cover: graph is not bipartite")
        return compute_tau(G)

    def make_twin(self, spec: dict, *, deficit: int | float = 1) -> dict:
        deficit_int = _parse_integer_deficit(deficit)
        _validate_spec_schema(spec)
        tau = self._compute_tau(spec)
        if tau == 0:
            raise ValueError(
                "bipartite_vertex_cover.make_twin: empty graph (tau=0); cannot construct UNSAT twin"
            )
        twin_k = tau - deficit_int
        if twin_k < 0:
            raise ValueError(
                f"bipartite_vertex_cover.make_twin: deficit={deficit_int} exceeds "
                f"tau={tau} (would produce negative k={twin_k})"
            )
        twin = copy.deepcopy(spec)
        twin["k"] = twin_k
        return twin

    def make_unconstrained(self, spec: dict) -> dict:
        _validate_spec_schema(spec)
        twin = copy.deepcopy(spec)
        twin["k"] = len(spec["vertices"])
        return twin

    def valid_state(self, spec: dict, state: dict) -> bool:
        return _valid_state(spec, state)

    def validate_witness(self, spec: dict, model: dict) -> bool:
        return _validate_witness(spec, model)

    def equivalence_check(self, spec_orig: dict, spec_extr: dict) -> bool:
        return equivalence_check(spec_orig, spec_extr)

    def has_scalar_bound(self) -> bool:
        return True

    def required_fields(self) -> frozenset:
        return frozenset({"vertices", "edges", "k"})

    def out_port_keys(self) -> frozenset:
        return frozenset({"Vertex_cover_size", "Vertex_cover", "Max_matching"})

    def target_threshold(self, in_port: str) -> int:
        if in_port != "k":
            raise NotImplementedError(
                f"target_threshold not defined for in_port={in_port!r}"
            )
        if self._tau is None:
            raise ValueError("solve() must be called before target_threshold()")
        return self._tau

    def scalar_bound(self, spec: dict) -> int:
        _validate_spec_schema(spec)
        return spec["k"]

    def trivial_sat_bound(self, spec: dict) -> int:
        _validate_spec_schema(spec)
        G = _build_bipartite_graph(spec, "trivial_sat_bound")
        total = 0
        for comp in nx.connected_components(G):
            sub = G.subgraph(comp)
            color = nx.bipartite.color(sub)
            n_left = sum(1 for c in color.values() if c == 0)
            n_right = len(color) - n_left
            total += min(n_left, n_right)
        return total

    def trivial_unsat_bound(self, spec: dict) -> int:
        _validate_spec_schema(spec)
        G = _build_bipartite_graph(spec, "trivial_unsat_bound")
        if G.number_of_edges() == 0:
            raise ValueError(
                "bipartite_vertex_cover.trivial_unsat_bound: empty edge set has no matching"
            )
        return max(1, _greedy_matching_size(G))

    def extractor_schema(self) -> type:
        """Return Pydantic model for structured extraction."""
        return _BipartiteVertexCoverExtractedSpec

    def diagnose(self, spec_orig: dict, spec_extr: dict) -> str:
        """Return an actionable diagnostic code when equivalence_check() returns False."""
        if not isinstance(spec_extr, dict) or not {"vertices", "edges", "k"}.issubset(
            spec_extr.keys()
        ):
            return "missing_fields"

        try:
            _validate_spec_schema(spec_extr)
        except (KeyError, TypeError, ValueError) as exc:
            return f"invalid_spec: {exc}"

        graph = nx.Graph()
        graph.add_nodes_from(spec_extr["vertices"])
        graph.add_edges_from(spec_extr["edges"])
        if not nx.is_bipartite(graph):
            return "non_bipartite_graph"

        orig_set = set(spec_orig["vertices"])
        extr_set = set(spec_extr["vertices"])
        if orig_set != extr_set:
            added = extr_set - orig_set
            removed = orig_set - extr_set
            parts = []
            if removed:
                parts.append(f"missing: {sorted(removed, key=str)}")
            if added:
                parts.append(f"extra: {sorted(added, key=str)}")
            return "vertex_set_mismatch: " + "; ".join(parts)

        edges_orig = frozenset(frozenset(e) for e in spec_orig["edges"])
        edges_extr = frozenset(frozenset(e) for e in spec_extr["edges"])
        if edges_orig != edges_extr:
            return "edge_set_mismatch"

        if spec_orig["k"] != spec_extr["k"]:
            return "budget_k_mismatch"

        return "equivalence_check_passed_but_diagnose_called"

    def constraint_leak_patterns(self) -> list[tuple[str, str]]:
        """Patterns for explicit constraint jargon that breaks narrative encoding."""
        return [
            (r"\bforbidden\b", "forbidden"),
            (r"\bprohibited\b", "prohibited"),
            (r"\bconstraint\b", "constraint"),
            (r"\bk\s*:", "k:"),
        ]
