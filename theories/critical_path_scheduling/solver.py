"""
Solver for critical_path_scheduling puzzles (T2.2a).

A critical_path_scheduling puzzle is a DAG G = (V, E) with a duration function
w: V -> Z+ and a deadline D >= 1. The puzzle is SAT iff G is a DAG and
CP(G, w) <= D, where CP(G, w) is the longest weighted path by vertex-sum.

Three outcome paths:
  SAT              -- G is a DAG and CP(G, w) <= D
  UNSAT-deadline   -- G is a DAG but CP(G, w) > D
  UNSAT-structural -- G contains a directed cycle (CP undefined)

No Z3, no BFS -- pure NetworkX + a custom topological DP:
  nx.topological_sort  -> iteration order for the DP; one valid ordering (SAT)
  nx.find_cycle        -> directed cycle certificate (structural UNSAT)
  _compute_critical_path -> vertex-weight longest-path DP (cannot use
                            nx.dag_longest_path because it reads edge weights,
                            not node weights)
"""

import copy
import math

import networkx as nx

from theories.base import SolveResult, SpecContractError, TheoryBase
from theories.critical_path_scheduling.prefilter import check_dag_equivalence, prefilter
from theories.critical_path_scheduling.valid_state import (
    valid_state,
    validate_semantics,
)
from theories.graph_utils import build_dependency_graph

_SPEC_REQUIRED = frozenset({"entities", "dependencies", "durations", "deadline"})


def _validate_spec_schema(spec: dict) -> None:
    """Validate spec boundary schema, relational integrity, and domain constraints."""
    if not isinstance(spec, dict):
        raise TypeError(f"spec must be a dict, got {type(spec).__name__}")
    missing = _SPEC_REQUIRED - spec.keys()
    if missing:
        raise KeyError(f"spec missing required keys {sorted(missing, key=str)}")
    validate_semantics(spec)

    entities = spec["entities"]
    if not isinstance(entities, (list, tuple, set, frozenset)):
        raise TypeError(f"entities must be a collection, got {type(entities).__name__}")
    try:
        entity_set = set(entities)
    except TypeError as err:
        raise ValueError(f"all entities must be hashable identifiers: {err}") from err
    if len(entity_set) != len(entities):
        raise ValueError("duplicate entries found in 'entities'")

    dependencies = spec["dependencies"]
    if not isinstance(dependencies, (list, tuple, set, frozenset)):
        raise TypeError(f"dependencies must be a collection, got {type(dependencies).__name__}")
    for dep in dependencies:
        if not isinstance(dep, (list, tuple)) or len(dep) != 2:
            raise ValueError(f"dependency must be an ordered pair (u, v), got {dep!r}")
        u, v = dep
        try:
            is_u_missing = u not in entity_set
            is_v_missing = v not in entity_set
        except TypeError as err:
            raise ValueError(f"dependency endpoints must be hashable identifiers: {err}") from err
        if is_u_missing or is_v_missing:
            raise ValueError(
                f"dependency pair ({u!r}, {v!r}) references unknown entity outside {entity_set}"
            )

    durations = spec["durations"]
    if not isinstance(durations, dict):
        raise TypeError(f"durations must be a dict, got {type(durations).__name__}")
    if set(durations.keys()) != entity_set:
        raise ValueError(
            f"durations domain does not match entities: "
            f"missing {sorted(entity_set - set(durations.keys()), key=str)}, "
            f"extra {sorted(set(durations.keys()) - entity_set, key=str)}"
        )
    for v, d in durations.items():
        if isinstance(d, bool) or not isinstance(d, int):
            raise TypeError(f"duration for entity {v!r} must be an integer, not {type(d).__name__}")
        if d < 1:
            raise ValueError(f"duration for entity {v!r} must be >= 1, got {d}")

    deadline = spec["deadline"]
    if isinstance(deadline, bool) or not isinstance(deadline, int):
        raise TypeError(f"deadline must be an integer, not {type(deadline).__name__}")
    if deadline < 1:
        raise ValueError(f"deadline must be >= 1, got {deadline}")


def _compute_critical_path(G: nx.DiGraph, durations: dict) -> tuple[int, list, dict]:
    """
    Vertex-weight longest-path DP on a DAG.

    Returns (critical_path_length, critical_path, schedule) where:
      critical_path_length == sum(durations[v] for v in critical_path)
      critical_path   == ordered vertices on the critical path
      schedule  == {v: earliest_start_time} (CPM forward-pass: best_len[v] - durations[v])

    Earliest start S[v] satisfies S[v] >= 0 and S[v] >= S[u] + w(u) for all
    predecessors u -- a certifiable SAT witness for any deadline >= critical_path_length.

    Requires G to be a DAG. Returns (0, [], {}) for an empty graph.
    """
    assert nx.is_directed_acyclic_graph(G), "_compute_critical_path requires G to be a DAG"
    if G.number_of_nodes() == 0:
        return (0, [], {})
    best_len: dict[str, int] = {}
    parent: dict[str, str | None] = {}
    for v in nx.topological_sort(G):
        best_dur = durations[v]
        best_pred: str | None = None
        for pred in G.predecessors(v):
            candidate = best_len[pred] + durations[v]
            if candidate <= best_dur:
                continue
            best_dur = candidate
            best_pred = pred
        best_len[v] = best_dur
        parent[v] = best_pred
    end_node = max(best_len, key=best_len.__getitem__)
    critical_path_length = best_len[end_node]
    critical_path: list[str] = []
    cur: str | None = end_node
    while cur is not None:
        critical_path.append(cur)
        cur = parent[cur]
    critical_path.reverse()
    schedule = {v: best_len[v] - durations[v] for v in G.nodes()}
    return (critical_path_length, critical_path, schedule)


compute_critical_path = _compute_critical_path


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
        raise ValueError(
            f"make_twin: deficit must be >= 1, got {deficit!r}"
        )
    return deficit_int


class CriticalPathTheory(TheoryBase):

    _critical_path_length: int | None = None  # cached after solve(); read by target_threshold()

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
        self._critical_path_length = None
        _validate_spec_schema(spec)

        G = build_dependency_graph(spec)

        # Structural UNSAT: cycle detected -- CP is undefined on cyclic input
        if not nx.is_directed_acyclic_graph(G):
            cycle = nx.find_cycle(G)
            cycle_edges = [[u, v] for u, v in cycle]
            formal_record = {
                "sat": False,
                "critical_path_length": None,
                "critical_path": None,
                "Order": None,
                "sat_certificate": None,
                "unsat_certificate": {
                    "type": "cycle",
                    "cycle": cycle_edges,
                    "proof": (
                        f"directed cycle of length {len(cycle_edges)} -- "
                        f"no linear ordering can satisfy all {len(cycle_edges)} "
                        "edges simultaneously"
                    ),
                },
            }
            return SolveResult(sat=False, model=None, formal_record=formal_record)

        critical_path_length, critical_path, schedule = _compute_critical_path(G, spec["durations"])
        self._critical_path_length = critical_path_length
        deadline = spec["deadline"]

        if critical_path_length <= deadline:
            ordering = list(nx.topological_sort(G))
            formal_record = {
                "sat": True,
                "critical_path_length": critical_path_length,
                "critical_path": critical_path,
                "Order": ordering,
                "sat_certificate": {
                    "type": "schedule",
                    "schedule": schedule,
                    "makespan": critical_path_length,
                },
                "unsat_certificate": None,
            }
            return SolveResult(
                sat=True,
                model={"Order": ordering, "critical_path_length": critical_path_length, "critical_path": critical_path},
                formal_record=formal_record,
            )

        # UNSAT: deadline exceeded
        formal_record = {
            "sat": False,
            "critical_path_length": critical_path_length,
            "critical_path": critical_path,
            "Order": None,
            "sat_certificate": None,
            "unsat_certificate": {
                "type": "deadline_exceeded",
                "critical_path": critical_path,
                "critical_path_duration": critical_path_length,
                "proof": (
                    f"critical path duration {critical_path_length} exceeds deadline "
                    f"{deadline} -- no schedule can complete on time"
                ),
            },
        }
        return SolveResult(sat=False, model=None, formal_record=formal_record)

    def has_scalar_bound(self) -> bool:
        return True

    def make_twin(self, spec: dict, *, deficit: int | float = 1) -> dict:
        deficit_int = _parse_integer_deficit(deficit)
        _validate_spec_schema(spec)
        G = build_dependency_graph(spec)
        if not nx.is_directed_acyclic_graph(G):
            raise ValueError("make_twin requires an acyclic specification")
        critical_path_length, *_ = _compute_critical_path(G, spec["durations"])
        twin_deadline = critical_path_length - deficit_int
        if twin_deadline < 1:
            raise ValueError(
                f"critical_path_length(G,w) = {critical_path_length}; UNSAT twin with "
                f"deficit={deficit_int} requires deadline = critical_path_length - deficit >= 1, "
                f"but {critical_path_length} - {deficit_int} = {twin_deadline} <= 0 violates "
                "the deadline >= 1 constraint. "
                "Use a spec with higher critical path length or smaller deficit."
            )
        twin = copy.deepcopy(spec)
        twin["deadline"] = twin_deadline
        return twin

    def make_unconstrained(self, spec: dict) -> dict:
        _validate_spec_schema(spec)
        twin = copy.deepcopy(spec)
        total_duration = sum(spec["durations"].values())
        twin["deadline"] = max(1, total_duration)
        return twin

    def validate_witness(self, spec: dict, model: dict) -> bool:
        _validate_spec_schema(spec)
        from theories.critical_path_scheduling.replay_validator import replay_validator
        return replay_validator(spec, model)

    def equivalence_check(self, spec_orig: dict, spec_extr: dict) -> bool:
        try:
            _validate_spec_schema(spec_orig)
            _validate_spec_schema(spec_extr)
        except (KeyError, TypeError, ValueError):
            return False

        # Check 1 (entity-set) and 2 (reduced edge-set) via shared helper
        if not check_dag_equivalence(spec_orig, spec_extr):
            return False

        dur_orig = spec_orig.get("durations")
        dur_extr = spec_extr.get("durations")
        if not isinstance(dur_orig, dict) or not isinstance(dur_extr, dict):
            return False
        if dur_orig.keys() != dur_extr.keys():
            return False

        # Check 3: duration type and value equality per step (prevent bool coercion)
        for v in dur_orig:
            d_o = dur_orig[v]
            d_e = dur_extr[v]
            if isinstance(d_o, bool) or isinstance(d_e, bool):
                return False
            if d_o != d_e:
                return False

        # Check 4: deadline presence, type, and equality (prevent None==None and bool coercion)
        dl_orig = spec_orig.get("deadline")
        dl_extr = spec_extr.get("deadline")
        if dl_orig is None or dl_extr is None:
            return False
        if isinstance(dl_orig, bool) or isinstance(dl_extr, bool):
            return False
        return dl_orig == dl_extr

    def diagnose(self, spec_orig: dict, spec_extr: dict) -> str:
        from theories.critical_path_scheduling.prefilter import check_dag_equivalence

        if set(spec_orig.get("entities", [])) != set(spec_extr.get("entities", [])):
            return "entity_set_mismatch"
        if not check_dag_equivalence(spec_orig, spec_extr):
            return "dependency_mismatch"
        dur_orig = spec_orig.get("durations", {})
        dur_extr = spec_extr.get("durations", {})
        if dur_orig.keys() != dur_extr.keys():
            return "duration_keys_mismatch"
        for v in dur_orig:
            if dur_orig[v] != dur_extr.get(v):
                return "duration_value_mismatch"
        return "deadline_mismatch"

    def required_fields(self) -> frozenset:
        return frozenset({"entities", "dependencies", "durations", "deadline"})

    def out_port_keys(self) -> frozenset:
        return frozenset({"Critical_path_length", "Critical_path", "Order"})

    def target_threshold(self, in_port: str) -> int:
        if in_port != "deadline":
            raise NotImplementedError(
                f"CriticalPathTheory has no threshold for in_port={in_port!r}"
            )
        if self._critical_path_length is None:
            raise ValueError(
                "target_threshold() requires solve() to have been called on a DAG spec first"
            )
        return self._critical_path_length

    def scalar_bound(self, spec: dict) -> int:
        _validate_spec_schema(spec)
        return spec["deadline"]

    def trivial_sat_bound(self, spec: dict) -> int:
        _validate_spec_schema(spec)
        return sum(spec["durations"].values())

    def trivial_unsat_bound(self, spec: dict) -> int:
        _validate_spec_schema(spec)
        durations = spec["durations"]
        if not durations:
            raise ValueError("trivial_unsat_bound requires at least one entity")
        return max(durations.values())

    def solve_required_fields(self) -> frozenset:
        return self.required_fields()

    def extractor_schema(self) -> type:
        """Return Pydantic model for structured extraction."""
        from pydantic import BaseModel

        class _CriticalPathSchedulingExtractedSpec(BaseModel):
            theory: str
            entities: list[str]
            dependencies: list[list[str]]
            durations: dict[str, int]
            deadline: int

        return _CriticalPathSchedulingExtractedSpec

    def constraint_leak_patterns(self) -> list[tuple[str, str]]:
        """Patterns for explicit constraint jargon that breaks narrative encoding."""
        return [
            (r"\bforbidden\b", "forbidden"),
            (r"\bprohibited\b", "prohibited"),
            (r"\bconstraint\b", "constraint"),
            (r"deadline\s*:", "deadline:"),
        ]
