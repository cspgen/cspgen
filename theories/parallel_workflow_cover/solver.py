"""
Solver for parallel_workflow_cover puzzles (T2.2b).

A parallel_workflow_cover puzzle is a DAG G = (V, E) and a worker budget W >= 1.
The puzzle is SAT iff the minimum number of chains that cover V (Dilworth's theorem)
is <= W. By Dilworth's theorem (proved via Konig's bipartite matching), the minimum
chain cover size equals the maximum antichain size alpha(G).

Three outcome paths:
  SAT              -- G is a DAG and alpha(G) <= W
  UNSAT-budget     -- G is a DAG but alpha(G) > W  (antichain of size alpha(G) as certificate)
  UNSAT-structural -- G contains a directed cycle   (cycle edges as certificate)

Algorithm: pure NetworkX, no Z3.
  nx.transitive_closure          -> G* for comparability
  nx.bipartite.maximum_matching  -> matching mu on split bipartite graph B(G*)
  alpha(G) = |V| - mu             -> Dilworth's theorem
  BFS on alternating paths in B  -> Konig vertex cover -> antichain
  Successor links from matching  -> minimum chain cover
"""

import copy
import math
from collections import deque

import networkx as nx
from networkx.algorithms import bipartite
from pydantic import BaseModel

from theories.base import SolveResult, SpecContractError, TheoryBase
from theories.graph_utils import build_dependency_graph
from theories.parallel_workflow_cover.prefilter import prefilter
from theories.parallel_workflow_cover.valid_state import valid_state

_SPEC_REQUIRED = frozenset({"entities", "dependencies", "workers"})


class _ParallelWorkflowCoverExtractedSpec(BaseModel):
    theory: str
    entities: list[str]
    dependencies: list[list[str]]
    workers: int


def _validate_spec_schema(spec: dict) -> None:
    if not isinstance(spec, dict):
        raise TypeError(f"spec must be a dict, got {type(spec).__name__}")
    missing = _SPEC_REQUIRED - spec.keys()
    if missing:
        raise KeyError(f"spec missing required keys {sorted(missing, key=str)}")

    entities = spec["entities"]
    if not isinstance(entities, (list, tuple, set, frozenset)):
        raise TypeError(f"entities must be a collection, got {type(entities).__name__}")
    if len(entities) == 0:
        raise ValueError("entities collection cannot be empty")
    try:
        entity_set = set(entities)
    except TypeError as err:
        raise ValueError(f"all entities must be hashable: {err}") from err
    if len(entities) != len(entity_set):
        raise ValueError(f"entities contains {len(entities) - len(entity_set)} duplicate element(s)")

    dependencies = spec["dependencies"]
    if not isinstance(dependencies, (list, tuple, set, frozenset)):
        raise TypeError(f"dependencies must be a collection, got {type(dependencies).__name__}")
    for dep in dependencies:
        if not isinstance(dep, (list, tuple)) or len(dep) != 2:
            raise ValueError(f"dependency must be an ordered pair (u, v), got {dep!r}")
        u, v = dep
        try:
            u_miss = u not in entity_set
            v_miss = v not in entity_set
        except TypeError as err:
            raise ValueError(f"dependency endpoints must be hashable: {err}") from err
        if u_miss or v_miss:
            raise ValueError(
                f"dependency ({u!r}, {v!r}) references unknown entity outside {entity_set}"
            )

    workers = spec["workers"]
    if isinstance(workers, bool) or not isinstance(workers, int):
        raise TypeError(f"workers must be an integer, not {type(workers).__name__}")
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")


def _build_comparability_bipartite(
    G_star: nx.Graph, V: list
) -> tuple[nx.Graph, set, set]:
    """
    Build split bipartite graph B from transitive closure G*.

    Left nodes:  {(v, "L") for v in V}
    Right nodes: {(v, "R") for v in V}
    Edge ((u,"L"), (v,"R")) iff (u,v) in G*.edges() and u != v.

    Returns (B, top_nodes, bottom_nodes) where top_nodes = V_L.
    """
    B = nx.Graph()
    top_nodes = {(v, "L") for v in V}
    bottom_nodes = {(v, "R") for v in V}
    B.add_nodes_from(top_nodes, bipartite=0)
    B.add_nodes_from(bottom_nodes, bipartite=1)
    for u, v in G_star.edges():
        if u != v:
            B.add_edge((u, "L"), (v, "R"))
    return B, top_nodes, bottom_nodes


def _extract_antichain(B: nx.Graph, matching: dict, V: list) -> list:
    """
    Extract maximum antichain from bipartite graph B using Konig's theorem.

    matching: dict returned by nx.bipartite.maximum_matching (maps both
              left->right and right->left for each matched pair).

    Algorithm:
      U_L = unmatched left nodes (not appearing as a key in matching for left side)
      BFS alternating from U_L:
        - unmatched edges: left -> right (L node to any R neighbor)
        - matched edges:   right -> left (R node back to its match in L)
      Z = all reachable nodes
      Konig cover C = (V_L \\ (Z & V_L)) union (Z & V_R)
      Antichain A* = V \\ ({v: (v,"L") in C} union {v: (v,"R") in C})
    """
    V_L = {(v, "L") for v in V}
    V_R = {(v, "R") for v in V}

    matched_left = {n for n in matching if isinstance(n, tuple) and n[1] == "L"}
    U_L = V_L - matched_left

    # BFS on alternating paths
    visited = set(U_L)
    queue = deque(U_L)
    while queue:
        node = queue.popleft()
        if node[1] == "L":
            # Traverse unmatched edges from left to right
            for neighbor in B.neighbors(node):
                if neighbor in visited or matching.get(node) == neighbor:
                    continue
                visited.add(neighbor)
                queue.append(neighbor)
        else:
            # Traverse matched edge backward from right to left
            match_partner = matching.get(node)
            if match_partner is not None and match_partner not in visited:
                visited.add(match_partner)
                queue.append(match_partner)

    Z = visited
    Z_L = Z & V_L
    Z_R = Z & V_R

    # Konig minimum vertex cover
    C = (V_L - Z_L) | Z_R

    covered = {v for (v, side) in C}
    antichain = sorted((v for v in V if v not in covered), key=str)
    return antichain


def _extract_chain_cover(matching: dict, V: list) -> list[list]:
    """
    Extract minimum chain cover from bipartite matching.

    matching maps left->right and right->left. We extract matched pairs
    (u,"L") -> (v,"R") meaning u is immediately followed by v in a chain.

    Chain starters: vertices that are not the right-side target of any match.
    Follow successor links to build each chain.
    """
    # Build successor: u -> v means (u,"L") matched to (v,"R")
    succ: dict = {}
    for node, partner in matching.items():
        if isinstance(node, tuple) and node[1] == "L":
            succ[node[0]] = partner[0]

    # Chain starters: vertices not appearing as a successor
    non_starters = set(succ.values())
    chains = []
    for v in V:
        if v in non_starters:
            continue
        chain = [v]
        cur = v
        while cur in succ:
            cur = succ[cur]
            chain.append(cur)
        chains.append(chain)

    return chains


def _spec_valid(spec: object) -> bool:
    """Return True iff spec passes schema validation, has no self-loops, and is a DAG."""
    try:
        if not isinstance(spec, dict):
            return False
        _validate_spec_schema(spec)
        for u, v in spec["dependencies"]:
            if u == v:
                return False
        G = build_dependency_graph(spec)
        return nx.is_directed_acyclic_graph(G)
    except (TypeError, KeyError, ValueError):
        return False


def equivalence_check(spec_orig: dict, spec_extr: dict) -> bool:
    """Entity-set, transitively reduced edge-set, and worker budget equality check."""
    if not _spec_valid(spec_orig) or not _spec_valid(spec_extr):
        return False
    if set(spec_orig["entities"]) != set(spec_extr["entities"]):
        return False
    G_orig = build_dependency_graph(spec_orig)
    G_extr = build_dependency_graph(spec_extr)
    if set(nx.transitive_reduction(G_orig).edges()) != set(
        nx.transitive_reduction(G_extr).edges()
    ):
        return False
    return spec_orig["workers"] == spec_extr["workers"]


def _parse_integer_deficit(deficit: int | float) -> int:
    """Validate and normalize deficit as a positive integer (>= 1, non-bool)."""
    if (
        isinstance(deficit, bool)
        or not isinstance(deficit, (int, float))
        or not math.isfinite(deficit)
    ):
        raise ValueError(
            f"make_twin: deficit must be a positive integer (>= 1), got {deficit!r}"
        )
    if isinstance(deficit, float) and not deficit.is_integer():
        raise ValueError(
            f"make_twin: deficit must be an integer (>= 1), got {deficit!r}"
        )
    deficit_int = int(deficit)
    if deficit_int < 1:
        raise ValueError(f"make_twin: deficit must be >= 1, got {deficit!r}")
    return deficit_int


def _ordered_entities(spec: dict) -> list:
    """Return entities in deterministic list order for Dilworth matching."""
    raw_entities = spec["entities"]
    if isinstance(raw_entities, (list, tuple)):
        return list(raw_entities)
    return sorted(raw_entities, key=str)


def _compute_dilworth_alpha(G_star: nx.DiGraph, V: list) -> int:
    """Compute Dilworth width alpha(G) = |V| - mu(B(G*))."""
    B, top_nodes, _ = _build_comparability_bipartite(G_star, V)
    matching = bipartite.maximum_matching(B, top_nodes)
    mu = len(matching) // 2
    return len(V) - mu


def _longest_chain_deterministic(G_dag: nx.DiGraph) -> list:
    """Return a deterministic longest directed path in an acyclic graph."""
    topo = list(nx.lexicographical_topological_sort(G_dag, key=str))
    dp: dict[object, tuple[int, list]] = {}
    for v in topo:
        best_len = 1
        best_path: list = [v]
        for pred in sorted(G_dag.predecessors(v), key=str):
            cand_len = dp[pred][0] + 1
            if cand_len > best_len:
                best_len = cand_len
                best_path = dp[pred][1] + [v]
        dp[v] = (best_len, best_path)
    return max((dp[v] for v in topo), key=lambda item: item[0])[1]


def _greedy_chain_peeling(G_star: nx.DiGraph) -> tuple[int, int]:
    """Peel longest chains greedily on G*; return (w_greedy, height)."""
    remaining = G_star.copy()
    chains = 0
    height = 0
    while remaining.number_of_nodes() > 0:
        longest = _longest_chain_deterministic(remaining)
        if chains == 0:
            height = len(longest)
        remaining.remove_nodes_from(longest)
        chains += 1
    return chains, height


class ParallelWorkflowCoverTheory(TheoryBase):

    _antichain_size: int | None = None  # cached after solve(); read by target_threshold()

    def prefilter(self, spec: dict) -> bool:
        return prefilter(spec)

    def valid_state(self, spec: dict, state: dict) -> bool:
        return valid_state(spec, state)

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
        self._antichain_size = None
        _validate_spec_schema(spec)

        G = build_dependency_graph(spec)
        raw_entities = spec["entities"]
        V = (
            list(raw_entities)
            if isinstance(raw_entities, (list, tuple))
            else sorted(raw_entities, key=str)
        )

        if not nx.is_directed_acyclic_graph(G):
            cycle = nx.find_cycle(G)
            cycle_edges = [[u, v] for u, v in cycle]
            formal_record = {
                "Antichain_size": None,
                "Antichain_members": None,
                "Chain_cover": None,
                "Order": None,
                "unsat_reason": "cycle",
                "unsat_certificate": {
                    "type": "cycle",
                    "cycle": cycle_edges,
                    "proof": (
                        f"directed cycle of length {len(cycle_edges)} -- "
                        "no linear ordering exists"
                    ),
                },
            }
            return SolveResult(sat=False, model=None, formal_record=formal_record)

        G_star = nx.transitive_closure(G)
        B, top_nodes, _ = _build_comparability_bipartite(G_star, V)
        matching = bipartite.maximum_matching(B, top_nodes)
        mu = len(matching) // 2
        alpha = len(V) - mu
        self._antichain_size = alpha

        antichain = _extract_antichain(B, matching, V)

        if alpha > spec["workers"]:
            formal_record = {
                "Antichain_size": alpha,
                "Antichain_members": antichain,
                "Chain_cover": None,
                "Order": None,
                "unsat_reason": "budget_exceeded",
                "unsat_certificate": {
                    "type": "antichain",
                    "members": antichain,
                    "proof": (
                        f"antichain of size {alpha} > workers {spec['workers']}"
                    ),
                },
            }
            return SolveResult(sat=False, model=None, formal_record=formal_record)

        chain_cover = _extract_chain_cover(matching, V)
        ordering = list(nx.topological_sort(G))
        formal_record = {
            "Antichain_size": alpha,
            "Antichain_members": antichain,
            "Chain_cover": chain_cover,
            "Order": ordering,
            "sat_certificate": {
                "type": "chain_cover",
                "cover": chain_cover,
            },
            "unsat_certificate": None,
        }
        return SolveResult(
            sat=True,
            model={"chain_cover": chain_cover, "Order": ordering},
            formal_record=formal_record,
        )

    def has_scalar_bound(self) -> bool:
        return True

    def make_twin(self, spec: dict, *, deficit: int | float = 1) -> dict:
        deficit_int = _parse_integer_deficit(deficit)
        _validate_spec_schema(spec)
        G = build_dependency_graph(spec)
        if not nx.is_directed_acyclic_graph(G):
            raise ValueError("make_twin requires an acyclic specification")
        G_star = nx.transitive_closure(G)
        V = _ordered_entities(spec)
        alpha = _compute_dilworth_alpha(G_star, V)
        twin_workers = alpha - deficit_int
        if twin_workers < 1:
            raise ValueError(
                f"alpha(G) = {alpha}; UNSAT twin with deficit={deficit_int} requires "
                f"workers = alpha - deficit >= 1, but {alpha} - {deficit_int} = "
                f"{twin_workers} <= 0 violates the workers >= 1 constraint. "
                "Use a spec with larger antichain size or smaller deficit."
            )
        twin = copy.deepcopy(spec)
        twin["workers"] = twin_workers
        return twin

    def make_unconstrained(self, spec: dict) -> dict:
        _validate_spec_schema(spec)
        twin = copy.deepcopy(spec)
        twin["workers"] = len(spec["entities"])
        return twin

    def validate_witness(self, spec: dict, model: dict) -> bool:
        _validate_spec_schema(spec)
        from theories.parallel_workflow_cover.replay_validator import replay_validator
        return replay_validator(spec, model)

    def equivalence_check(self, spec_orig: dict, spec_extr: dict) -> bool:
        return equivalence_check(spec_orig, spec_extr)

    def required_fields(self) -> frozenset:
        return frozenset({"entities", "dependencies", "workers"})

    def out_port_keys(self) -> frozenset:
        return frozenset({"Antichain_size", "Antichain_members", "Chain_cover", "Order"})

    def target_threshold(self, in_port: str) -> int:
        if in_port != "workers":
            raise NotImplementedError(
                f"ParallelWorkflowCoverTheory has no threshold for in_port={in_port!r}"
            )
        if self._antichain_size is None:
            raise ValueError(
                "target_threshold() requires solve() to have been called on a DAG spec first"
            )
        return self._antichain_size

    def scalar_bound(self, spec: dict) -> int:
        _validate_spec_schema(spec)
        return spec["workers"]

    def trivial_sat_bound(self, spec: dict) -> int:
        _validate_spec_schema(spec)
        G = build_dependency_graph(spec)
        if not nx.is_directed_acyclic_graph(G):
            raise ValueError("trivial_sat_bound requires an acyclic specification")
        w_greedy, height = _greedy_chain_peeling(nx.transitive_closure(G))
        return min(G.number_of_nodes() - height + 1, w_greedy)

    def trivial_unsat_bound(self, spec: dict) -> int:
        _validate_spec_schema(spec)
        G = build_dependency_graph(spec)
        if not nx.is_directed_acyclic_graph(G):
            raise ValueError("trivial_unsat_bound requires an acyclic specification")
        alpha = _compute_dilworth_alpha(nx.transitive_closure(G), _ordered_entities(spec))
        if alpha < 3:
            return 1
        n_sources = sum(1 for v in G.nodes() if G.in_degree(v) == 0)
        n_sinks = sum(1 for v in G.nodes() if G.out_degree(v) == 0)
        return max(2, n_sources, n_sinks)

    def solve_required_fields(self) -> frozenset:
        return self.required_fields()

    def extractor_schema(self) -> type:
        """Return Pydantic model for structured extraction."""
        return _ParallelWorkflowCoverExtractedSpec

    def diagnose(self, spec_orig: dict, spec_extr: dict) -> str:
        """Return an actionable error code when equivalence_check() returned False."""
        if not isinstance(spec_extr, dict) or not _SPEC_REQUIRED.issubset(spec_extr.keys()):
            return "missing_fields"

        try:
            _validate_spec_schema(spec_extr)
        except (KeyError, TypeError, ValueError) as exc:
            return f"invalid_spec: {exc}"

        G_extr = build_dependency_graph(spec_extr)
        if any(u == v for u, v in spec_extr["dependencies"]) or not nx.is_directed_acyclic_graph(
            G_extr
        ):
            return "cyclic_dependencies"

        orig_entities = set(spec_orig["entities"])
        extr_entities = set(spec_extr["entities"])
        if orig_entities != extr_entities:
            missing = sorted(orig_entities - extr_entities, key=str)
            extra = sorted(extr_entities - orig_entities, key=str)
            parts = []
            if missing:
                parts.append(f"missing: {missing}")
            if extra:
                parts.append(f"extra: {extra}")
            return "entity_set_mismatch: " + "; ".join(parts)

        G_orig = build_dependency_graph(spec_orig)
        if any(u == v for u, v in spec_orig["dependencies"]) or not nx.is_directed_acyclic_graph(
            G_orig
        ):
            return "cyclic_dependencies"

        if set(nx.transitive_reduction(G_orig).edges()) != set(
            nx.transitive_reduction(G_extr).edges()
        ):
            return "dependency_mismatch"

        if spec_orig["workers"] != spec_extr["workers"]:
            return "workers_mismatch"

        return "equivalence_check_passed_but_diagnose_called"

    def constraint_leak_patterns(self) -> list[tuple[str, str]]:
        """Patterns for explicit constraint jargon that breaks narrative encoding."""
        return [
            (r"\bforbidden\b", "forbidden"),
            (r"\bprohibited\b", "prohibited"),
            (r"\bconstraint\b", "constraint"),
            (r"workers\s*:", "workers:"),
        ]
