"""
Solver for weighted_exclusion puzzles (T1.2b).

Given a bipartite graph G = (V, E), per-entity weights w : V -> R+, and a
weight budget W >= 0, determines whether a weighted vertex cover C of total
weight <= W exists.

By Max-Flow Min-Cut on the flow network N:
  tau_w(G) = minimum s-t cut of N = minimum weighted vertex cover weight.

SAT  iff tau_w(G) <= W  (witness = minimum weighted cover C* extracted from cut)
UNSAT iff tau_w(G) > W  (certificate = cut partition + flow dict f*)
"""

import copy
import math

import networkx as nx
from pydantic import BaseModel

from theories.base import SolveResult, SpecContractError, TheoryBase
from theories.weighted_exclusion.prefilter import (
    _compute_cut_weight,
)
from theories.weighted_exclusion.prefilter import (
    prefilter as _prefilter,
)
from theories.weighted_exclusion.replay_validator import (
    validate_witness as _validate_witness,
)
from theories.weighted_exclusion.valid_state import valid_state as _valid_state
from theories.weighted_exclusion.valid_state import validate_semantics


class _WeightedExclusionExtractedSpec(BaseModel):
    theory: str
    entities: list[str]
    conflicts: list[list[str]]
    weights: dict[str, float]
    budget: float


def _strip_flow_sentinels(
    flow_dict_raw: dict,
    entity_set: set[str],
) -> dict[str, dict[str, float]]:
    """Strip sentinel source/sink entries so only entity-to-entity flows remain."""
    return {
        u: {v: f for v, f in inner.items() if v in entity_set}
        for u, inner in flow_dict_raw.items()
        if u in entity_set
    }


def _validate_entities(entities: object) -> set:
    """Validate that entities is a collection of >= 2 unique hashable values."""
    if not isinstance(entities, (list, tuple, set, frozenset)):
        raise TypeError(
            f"weighted_exclusion: 'entities' must be a list/tuple/set, got {type(entities).__name__}"
        )
    if len(entities) < 2:
        raise ValueError(
            f"weighted_exclusion: 'entities' must have at least 2 elements, got {len(entities)}"
        )
    try:
        entity_set = set(entities)
    except TypeError as exc:
        raise ValueError("weighted_exclusion: 'entities' must contain hashable elements") from exc
    if len(entity_set) != len(entities):
        raise ValueError("weighted_exclusion: 'entities' must not contain duplicates")
    return entity_set


def _validate_conflicts(conflicts: object, entity_set: set) -> None:
    """Validate that conflicts is a collection of distinct undirected 2-element pairs in entity_set."""
    if not isinstance(conflicts, (list, tuple, set, frozenset)):
        raise TypeError(
            f"weighted_exclusion: 'conflicts' must be a list/tuple/set, got {type(conflicts).__name__}"
        )
    seen: set[frozenset] = set()
    for conflict in conflicts:
        if not isinstance(conflict, (list, tuple)) or len(conflict) != 2:
            raise ValueError(
                f"weighted_exclusion: each conflict must be a 2-element list/tuple, got {conflict!r}"
            )
        u, v = conflict
        try:
            endpoints_valid = (u in entity_set) and (v in entity_set)
        except TypeError as exc:
            raise ValueError("weighted_exclusion: conflict endpoints must be hashable") from exc
        if not endpoints_valid:
            raise ValueError(
                f"weighted_exclusion: conflict {conflict!r} references entity not in 'entities'"
            )
        if u == v:
            raise ValueError(
                f"weighted_exclusion: conflict {conflict!r} is a self-loop"
            )
        key = frozenset({u, v})
        if key in seen:
            raise ValueError(
                f"weighted_exclusion: duplicate conflict {conflict!r}"
            )
        seen.add(key)


def _validate_weights_and_budget(weights: object, budget: object, entity_set: set) -> None:
    """Validate weights dict keys/values (> 0) and non-negative finite numeric budget."""
    if not isinstance(weights, dict):
        raise TypeError(
            f"weighted_exclusion: 'weights' must be a dict, got {type(weights).__name__}"
        )
    weight_keys = set(weights.keys())
    if weight_keys != entity_set:
        missing = sorted(entity_set - weight_keys, key=str)
        extra = sorted(weight_keys - entity_set, key=str)
        raise ValueError(
            f"weighted_exclusion: 'weights' keys must match 'entities' "
            f"(missing={missing}, extra={extra})"
        )
    for entity, w in weights.items():
        if isinstance(w, bool) or not isinstance(w, (int, float)):
            raise TypeError(
                f"weighted_exclusion: weight for {entity!r} must be numeric, got {type(w).__name__}"
            )
        if not math.isfinite(w) or w <= 0:
            raise ValueError(
                f"weighted_exclusion: weight for {entity!r} must be finite and > 0, got {w}"
            )
    if isinstance(budget, bool) or not isinstance(budget, (int, float)):
        raise TypeError(
            f"weighted_exclusion: 'budget' must be numeric, got {type(budget).__name__}"
        )
    if not math.isfinite(budget) or budget < 0:
        raise ValueError(
            f"weighted_exclusion: 'budget' must be finite and >= 0, got {budget}"
        )


def _validate_spec_schema(spec: dict) -> None:
    """Validate minimal schema and types for weighted_exclusion.solve()."""
    if not isinstance(spec, dict):
        raise TypeError(f"weighted_exclusion: spec must be a dict, got {type(spec).__name__}")
    missing = {"entities", "conflicts", "weights", "budget"} - set(spec.keys())
    if missing:
        raise KeyError(
            f"weighted_exclusion: spec missing required keys {sorted(missing)}"
        )
    entity_set = _validate_entities(spec["entities"])
    _validate_conflicts(spec["conflicts"], entity_set)
    _validate_weights_and_budget(spec["weights"], spec["budget"], entity_set)
    validate_semantics(spec)


def _spec_valid(spec: dict) -> bool:
    """Return True iff spec passes schema validation and has a bipartite conflict graph."""
    try:
        _validate_spec_schema(spec)
        G = nx.Graph()
        G.add_nodes_from(spec["entities"])
        G.add_edges_from(spec["conflicts"])
        nx.bipartite.color(G)
    except (KeyError, TypeError, ValueError, nx.NetworkXError):
        return False
    return True


def equivalence_check(spec_orig: dict, spec_extr: dict) -> bool:
    """Structural and metric equivalence check for weighted_exclusion specs."""
    if not _spec_valid(spec_orig) or not _spec_valid(spec_extr):
        return False
    if set(spec_orig["entities"]) != set(spec_extr["entities"]):
        return False
    edges_orig = frozenset(frozenset(e) for e in spec_orig["conflicts"])
    edges_extr = frozenset(frozenset(e) for e in spec_extr["conflicts"])
    if edges_orig != edges_extr:
        return False
    for v in spec_orig["entities"]:
        w1 = float(spec_orig["weights"][v])
        w2 = float(spec_extr["weights"][v])
        if not math.isclose(w1, w2, rel_tol=1e-9, abs_tol=1e-9):
            return False
    b1 = float(spec_orig["budget"])
    b2 = float(spec_extr["budget"])
    return math.isclose(b1, b2, rel_tol=1e-9, abs_tol=1e-9)


def _parse_positive_deficit(deficit: int | float) -> float:
    """Validate and normalize deficit as a finite positive float (> 0, non-bool)."""
    if (
        isinstance(deficit, bool)
        or not isinstance(deficit, (int, float))
        or not math.isfinite(deficit)
    ):
        raise ValueError(
            f"weighted_exclusion.make_twin: deficit must be a finite number > 0 "
            f"(not bool), got {deficit!r}"
        )
    deficit_val = float(deficit)
    if deficit_val <= 0.0:
        raise ValueError(
            f"weighted_exclusion.make_twin: deficit must be > 0, got {deficit!r}"
        )
    return deficit_val


def _build_bipartite_graph(spec: dict, context: str) -> nx.Graph:
    """Build the undirected conflict graph and verify bipartiteness."""
    G = nx.Graph()
    G.add_nodes_from(spec["entities"])
    G.add_edges_from(spec["conflicts"])
    try:
        nx.bipartite.color(G)
    except nx.NetworkXError as exc:
        raise SpecContractError(
            f"weighted_exclusion.{context}: graph is not bipartite"
        ) from exc
    return G


class WeightedExclusionTheory(TheoryBase):

    def __init__(self) -> None:
        self._cut_weight: float | None = None

    def prefilter(self, spec: dict) -> bool:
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
        self._cut_weight = None
        _validate_spec_schema(spec)
        G = nx.Graph()
        G.add_nodes_from(spec["entities"])
        G.add_edges_from(spec["conflicts"])

        # Empty conflict graph: tau_w = 0, always SAT (budget >= 0 by spec contract)
        if G.number_of_edges() == 0:
            self._cut_weight = 0.0
            return SolveResult(
                sat=True,
                model={"cover": []},
                formal_record={
                    "cut_weight": 0.0,
                    "Cut_weight": 0.0,
                    "cover": [],
                    "bipartition": [sorted(spec["entities"], key=str), []],
                    "flow_dict": {},
                    "sat_certificate": "SAT",
                    "unsat_certificate": None,
                },
            )

        try:
            color = nx.bipartite.color(G)
        except nx.NetworkXError as exc:
            raise SpecContractError(
                "weighted_exclusion.solve: graph is not bipartite"
            ) from exc

        v_left = {n for n, c in color.items() if c == 0}
        v_right = set(G.nodes()) - v_left
        weights = spec["weights"]

        s = object()
        t = object()
        N = nx.DiGraph()
        for u in sorted(v_left, key=str):
            N.add_edge(s, u, capacity=float(weights[u]))
        for v in sorted(v_right, key=str):
            N.add_edge(v, t, capacity=float(weights[v]))
        for u, v in G.edges():
            if u in v_left and v in v_right:
                N.add_edge(u, v, capacity=float("inf"))
            else:
                N.add_edge(v, u, capacity=float("inf"))

        cut_value, (S, T) = nx.minimum_cut(N, s, t)
        self._cut_weight = cut_value

        _, flow_dict_raw = nx.maximum_flow(N, s, t)
        entity_set = set(spec["entities"])
        flow_dict = _strip_flow_sentinels(flow_dict_raw, entity_set)

        bipartition = [sorted(v_left, key=str), sorted(v_right, key=str)]

        if cut_value <= spec["budget"]:
            # C* = {u in V_L : u in T} union {v in V_R : v in S}
            # S is source-side (contains s), T is sink-side (contains t)
            cover = {u for u in v_left if u in T} | {v for v in v_right if v in S}
            sorted_cover = sorted(cover, key=str)
            return SolveResult(
                sat=True,
                model={"cover": sorted_cover},
                formal_record={
                    "cut_weight": cut_value,
                    "Cut_weight": cut_value,
                    "cover": sorted_cover,
                    "bipartition": bipartition,
                    "flow_dict": flow_dict,
                    "sat_certificate": "SAT",
                    "unsat_certificate": None,
                },
            )

        # UNSAT: cut_value > budget
        s_entities = sorted(S - {s}, key=str)
        t_entities = sorted(T - {t}, key=str)

        return SolveResult(
            sat=False,
            model=None,
            formal_record={
                "cut_weight": cut_value,
                "Cut_weight": None,
                "cover": None,
                "bipartition": bipartition,
                "flow_dict": flow_dict,
                "sat_certificate": None,
                "unsat_certificate": {
                    "type": "min_cut",
                    "cut_weight": cut_value,
                    "bipartition": bipartition,
                    "cut_partition": [s_entities, t_entities],
                    "flow_dict": flow_dict,
                    "proof": (
                        f"Max-Flow Min-Cut: tau_w(G) = {cut_value} > budget = {spec['budget']}"
                    ),
                    "argument": (
                        f"The minimum weighted vertex cover has weight {cut_value}, "
                        f"which exceeds the budget {spec['budget']}. "
                        f"By Max-Flow Min-Cut duality on the flow network, "
                        f"no weighted cover of total weight <= {spec['budget']} exists."
                    ),
                },
            },
        )

    def _compute_cut_weight_from_spec(self, spec: dict) -> float:
        G = nx.Graph()
        G.add_nodes_from(spec["entities"])
        G.add_edges_from(spec["conflicts"])
        try:
            return _compute_cut_weight(G, spec["weights"])
        except nx.NetworkXError as exc:
            raise SpecContractError(
                "weighted_exclusion.make_twin: graph is not bipartite"
            ) from exc

    def make_twin(self, spec: dict, *, deficit: int | float = 1.0) -> dict:
        deficit_val = _parse_positive_deficit(deficit)
        _validate_spec_schema(spec)
        cut_weight = self._compute_cut_weight_from_spec(spec)
        if cut_weight == 0.0:
            raise ValueError(
                "weighted_exclusion.make_twin: empty conflict graph (tau_w=0); cannot construct UNSAT twin"
            )
        twin_budget = cut_weight - deficit_val
        if twin_budget < 0.0:
            raise ValueError(
                f"weighted_exclusion.make_twin: deficit={deficit_val} exceeds "
                f"cut_weight={cut_weight} (would produce negative budget {twin_budget})"
            )
        if not (twin_budget < cut_weight):
            raise ValueError(
                f"weighted_exclusion.make_twin: deficit={deficit_val} is too small "
                f"relative to cut_weight={cut_weight} to strictly reduce budget"
            )
        twin = copy.deepcopy(spec)
        twin["budget"] = float(twin_budget)
        return twin

    def make_unconstrained(self, spec: dict) -> dict:
        _validate_spec_schema(spec)
        twin = copy.deepcopy(spec)
        twin["budget"] = sum(spec["weights"].values())
        return twin

    def equivalence_check(self, spec_orig: dict, spec_extr: dict) -> bool:
        return equivalence_check(spec_orig, spec_extr)

    def valid_state(self, spec: dict, state: dict) -> bool:
        return _valid_state(spec, state)

    def validate_witness(self, spec: dict, model: dict) -> bool:
        return _validate_witness(spec, model)

    def has_scalar_bound(self) -> bool:
        return True

    def required_fields(self) -> frozenset:
        return frozenset({"entities", "conflicts", "weights", "budget"})

    def out_port_keys(self) -> frozenset:
        return frozenset({"Cut_weight"})

    def target_threshold(self, in_port: str) -> float:
        if in_port != "budget":
            raise NotImplementedError(
                f"target_threshold not defined for in_port={in_port!r}"
            )
        if self._cut_weight is None:
            raise ValueError("solve() must be called before target_threshold()")
        return self._cut_weight

    def scalar_bound(self, spec: dict) -> float:
        _validate_spec_schema(spec)
        return float(spec["budget"])

    def trivial_sat_bound(self, spec: dict) -> float:
        _validate_spec_schema(spec)
        G = _build_bipartite_graph(spec, "trivial_sat_bound")
        weights = spec["weights"]
        total = 0.0
        for comp in nx.connected_components(G):
            sub = G.subgraph(comp)
            color = nx.bipartite.color(sub)
            w_left = sum(float(weights[v]) for v, c in color.items() if c == 0)
            w_right = sum(float(weights[v]) for v, c in color.items() if c == 1)
            total += min(w_left, w_right)
        return total

    def trivial_unsat_bound(self, spec: dict) -> float:
        _validate_spec_schema(spec)
        G = _build_bipartite_graph(spec, "trivial_unsat_bound")
        if G.number_of_edges() == 0:
            raise ValueError(
                "weighted_exclusion.trivial_unsat_bound: empty conflict graph has no edges"
            )
        weights = spec["weights"]
        return max(
            min(float(weights[u]), float(weights[v])) for u, v in G.edges()
        )

    def extractor_schema(self) -> type:
        """Return Pydantic model for structured extraction."""
        return _WeightedExclusionExtractedSpec

    def diagnose(self, spec_orig: dict, spec_extr: dict) -> str:
        """Return an actionable error code explaining why equivalence_check failed."""
        if not isinstance(spec_extr, dict) or not {
            "entities",
            "conflicts",
            "weights",
            "budget",
        }.issubset(spec_extr.keys()):
            return "missing_fields"
        try:
            _validate_spec_schema(spec_extr)
        except (KeyError, TypeError, ValueError) as exc:
            return f"invalid_spec: {exc}"

        G = nx.Graph()
        G.add_nodes_from(spec_extr["entities"])
        G.add_edges_from(spec_extr["conflicts"])
        try:
            nx.bipartite.color(G)
        except nx.NetworkXError:
            return "non_bipartite_conflicts"

        orig_entities = set(spec_orig["entities"])
        extr_entities = set(spec_extr["entities"])
        if orig_entities != extr_entities:
            missing = sorted(orig_entities - extr_entities, key=str)
            extra = sorted(extr_entities - orig_entities, key=str)
            return f"entity_set_mismatch: missing={missing}, extra={extra}"

        edges_orig = frozenset(frozenset(e) for e in spec_orig["conflicts"])
        edges_extr = frozenset(frozenset(e) for e in spec_extr["conflicts"])
        if edges_orig != edges_extr:
            return "conflict_set_mismatch"

        for v in spec_orig["entities"]:
            w1 = float(spec_orig["weights"][v])
            w2 = float(spec_extr["weights"][v])
            if not math.isclose(w1, w2, rel_tol=1e-9, abs_tol=1e-9):
                return "weight_value_mismatch"

        b1 = float(spec_orig["budget"])
        b2 = float(spec_extr["budget"])
        if not math.isclose(b1, b2, rel_tol=1e-9, abs_tol=1e-9):
            return "budget_mismatch"

        return "equivalence_check_passed_but_diagnose_called"

    def constraint_leak_patterns(self) -> list[tuple[str, str]]:
        """Patterns for explicit constraint jargon that breaks narrative encoding."""
        return [
            (r"\bforbidden\b", "forbidden"),
            (r"\bprohibited\b", "prohibited"),
            (r"\bconstraint\b", "constraint"),
            (r"budget\s*:", "budget:"),
        ]
