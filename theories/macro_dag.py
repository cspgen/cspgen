"""
Macro-DAG orchestrator: topological execution of multi-theory CSP pipeline.

MacroDAG connects certified puzzle units via inject edges. Each unit is a theory
solver (identified by slug "u{id}:T{axis}.{level}") whose formal_record output
feeds parameter slots of downstream units via InjectContract transfer functions.

Execution:
  MacroDAG.from_edge_list() validates topology and builds the directed graph.
  MacroDAG.run() executes units in topological order, threading inject values.
  MacroDAG.backward_targets() computes required source-unit targets via reverse
    topological sweep (ThresholdProtocol), enabling backward synthesizer calibration.

Exception hierarchy (this module):
  MacroDAGValidationError (topology errors - cycle detection, defined here)
  Structural edge-list errors from validate_inline_edge_list() propagate unchanged
    through from_edge_list() as subclasses of theories.interlock.MacroDAGValidationError.

See docs/guides/macro_dag_guide.md for topology motifs and ThresholdProtocol.
"""

import copy
import math
import re
import warnings
from typing import Any

import networkx as nx

from theories.dimensions import Dimension
from theories.interlock import (
    InjectContract,
    inject,
    validate_inline_edge_list,
    validate_unit_id,
)
from theories.interlock_registry import INTERLOCK_REGISTRY

__all__ = ["MacroDAG", "MacroDAGValidationError", "validate_spec_dict"]

_SCALAR_DIMENSIONS: frozenset[Dimension] = frozenset({
    Dimension.TEMPORAL_BUDGET,
    Dimension.SPATIAL_CAPACITY,
    Dimension.STEP_COUNT,
    Dimension.CARDINALITY,
    Dimension.MULTIPLICITY,
})


# ---------------------------------------------------------------------------
# Exception (topology-level - distinct from edge-list structural errors)
# ---------------------------------------------------------------------------


class MacroDAGValidationError(Exception):
    """Raised when the unit graph has a directed cycle or other topology violation.

    This is a DAG-topology error (cycle among units). It is distinct from the
    MacroDAGValidationError in theories.interlock, which covers edge-list structural
    errors (type consistency, port casing, dimension mismatches). Both may be raised
    from from_edge_list(); their inheritance roots differ intentionally.
    """



def validate_spec_dict(spec_dict: dict) -> None:
    """Check that unit_specs and formal_records share exactly the same key set.

    Raises:
        ValueError: if the key sets diverge, with a precise diff in the message.
    """
    unit_keys = set(spec_dict.get("unit_specs", {}).keys())
    record_keys = set(spec_dict.get("formal_records", {}).keys())
    if unit_keys != record_keys:
        missing = unit_keys - record_keys
        extra = record_keys - unit_keys
        reasons = []
        if missing:
            reasons.append(f"units with no formal record: {sorted(missing)}")
        if extra:
            reasons.append(f"formal records with no unit spec: {sorted(extra)}")
        raise ValueError(
            f"unit_specs and formal_records key sets must match: {'; '.join(reasons)}"
        )


# ---------------------------------------------------------------------------
# Slug helpers
# ---------------------------------------------------------------------------

_BARE_TYPE_NORM_RE = re.compile(r"T(\d+)(?:_[a-z]{3,6})?\.(\d+)([a-z]?)")


def _bare_type_from_unit_id(unit_id: str) -> str:
    """Extract normalised bare theory type from a unit ID slug.

    Examples:
      "u1:T1.2"       -> "T1.2"
      "u2:T2.2a"      -> "T2.2a"
      "u1:T1_excl.2"  -> "T1.2"  (mnemonic tag stripped)
    """
    colon_idx = unit_id.index(":")
    type_part = unit_id[colon_idx + 1:]
    m = _BARE_TYPE_NORM_RE.match(type_part)
    if m:
        return f"T{m.group(1)}.{m.group(2)}{m.group(3)}"
    return type_part


def _unit_id_from_slug(slug: str) -> str:
    """Extract unit ID (no port) from a slug.

    Examples:
      "u1:T1.2.L_min"      -> "u1:T1.2"
      "u2:T2.2a.deadline"  -> "u2:T2.2a"
      "u1:T1.2"            -> "u1:T1.2"

    Relies on the SLUG_REGEX structure: the slug splits on "." as
      [u{id}:T{axis}[_mnemonic], {level}[variant], port?].
    """
    parts = slug.split(".")
    if len(parts) >= 2:
        return parts[0] + "." + parts[1]
    return slug


def _port_from_slug(slug: str) -> str | None:
    """Extract port name from a slug, or None if no port."""
    parts = slug.split(".")
    if len(parts) >= 3:
        return parts[2]
    return None


def _edge_to_dim(edge: dict) -> Dimension | None:
    """Resolve destination port Dimension from INTERLOCK_REGISTRY, or None."""
    to_port = _port_from_slug(edge["to"])
    if to_port is None:
        return None
    to_bare = _bare_type_from_unit_id(_unit_id_from_slug(edge["to"]))
    return (
        INTERLOCK_REGISTRY.get(to_bare, {})
        .get("ports_in", {})
        .get(to_port, {})
        .get("dim")
    )


# ---------------------------------------------------------------------------
# MacroDAG
# ---------------------------------------------------------------------------


def _solve_for_x(k: int | float, scale: int, offset: int) -> int:
    """Invert y = scale*x + offset to find the critical integer x.

    scale > 0: returns min x where scale*x + offset >= k  (ceiling division)
    scale < 0: returns max x where scale*x + offset >= k  (floor division)

    Uses exact integer division when k is an int (avoiding float precision loss
    for large integers), and math.ceil / math.floor when k is a float.
    """
    if isinstance(k, int) and not isinstance(k, bool):
        if scale > 0:
            return (k - offset + scale - 1) // scale
        return (k - offset) // scale
    if scale > 0:
        return math.ceil((k - offset) / scale)
    return math.floor((k - offset) / scale)


def _resolve_unit_bounds(
    unit_id: str,
    lower_bounds: dict[str, int],
    upper_bounds: dict[str, int],
) -> int | None:
    """Resolve lower and upper outgoing bounds for a unit, raising on contradiction."""
    lo = lower_bounds.get(unit_id)
    hi = upper_bounds.get(unit_id)
    if lo is None and hi is None:
        return None
    if lo is not None and hi is not None:
        if lo > hi:
            raise ValueError(
                f"backward_bounds: contradictory outgoing bounds for unit {unit_id!r}: "
                f"lower_bound={lo} > upper_bound={hi}"
            )
        return lo
    return lo if lo is not None else hi


class MacroDAG:
    """Multi-theory CSP pipeline as a directed acyclic graph of solver units.

    Nodes are unit IDs (e.g. "u1:T1.2", "u2:T2.2a").
    Edges are inject contracts: certified output of upstream unit feeds a
    parameter slot of the downstream unit via a linear transform.
    """

    def __init__(
        self,
        edges: list[dict],
        unit_specs: dict[str, Any],
        graph: "nx.DiGraph[str]",
    ) -> None:
        self._edges = edges
        self._unit_specs = unit_specs
        self._graph = graph

    @classmethod
    def from_edge_list(
        cls,
        edges: list[dict],
        unit_specs: dict[str, Any],
    ) -> "MacroDAG":
        """Build and validate a MacroDAG from an edge list and unit spec map.

        Args:
            edges: List of edge dicts. Each must have "from" and "to" slug strings.
                   Optional integer fields: "scale" (default 1), "offset" (default 0).
                   Optional string field: "from_record_key" (default "").
                   Optional string field: "causal_primitive" (default "").
            unit_specs: Dict mapping unit_id (e.g. "u1:T1.2") to spec dict.

        Returns:
            Validated MacroDAG instance.

        Raises:
            MacroDAGValidationError: if the unit graph contains a directed cycle.
            theories.interlock.MacroDAGValidationError (or subclass): if the edge list
                fails structural validation (type consistency, port casing, etc.).
            theories.dimensions.DimensionMismatchError: if an edge binds incompatible
                dimensional ports.
        """
        if not isinstance(unit_specs, dict):
            raise MacroDAGValidationError(
                f"unit_specs must be a dict, got {type(unit_specs).__name__}"
            )

        # Step 1: validate edge list and all unit_specs entries (including orphans)
        instance_registry = validate_inline_edge_list(edges)
        seen_spec_ids: dict[str, str] = {}
        for unit_id, unit_spec in unit_specs.items():
            parsed = validate_unit_id(unit_id, instance_registry)
            u_id = parsed["id"]
            if u_id in seen_spec_ids:
                raise MacroDAGValidationError(
                    f"Duplicate unit instance u{u_id} in unit_specs: "
                    f"{seen_spec_ids[u_id]!r} and {unit_id!r}"
                )
            seen_spec_ids[u_id] = unit_id
            if not isinstance(unit_spec, dict):
                raise MacroDAGValidationError(
                    f"unit_specs[{unit_id!r}] must be a dict, "
                    f"got {type(unit_spec).__name__}"
                )

        referenced_unit_ids: set[str] = set()
        for edge in edges:
            referenced_unit_ids.add(_unit_id_from_slug(edge["from"]))
            referenced_unit_ids.add(_unit_id_from_slug(edge["to"]))
        missing_units = referenced_unit_ids - set(unit_specs.keys())
        if missing_units:
            raise MacroDAGValidationError(
                f"Edge list references unit IDs not in unit_specs: {sorted(missing_units)}"
            )

        unregistered_types: set[str] = set()
        for uid in referenced_unit_ids:
            bare_type = _bare_type_from_unit_id(uid)
            if bare_type not in INTERLOCK_REGISTRY:
                unregistered_types.add(bare_type)
        if unregistered_types:
            raise MacroDAGValidationError(
                f"Edge list references bare types not in INTERLOCK_REGISTRY: {sorted(unregistered_types)}"
            )

        # Step 2: build DiGraph over unit IDs
        graph: nx.DiGraph[str] = nx.DiGraph()

        # Add all unit IDs from unit_specs as nodes first
        for unit_id in unit_specs:
            graph.add_node(unit_id)

        # Add edges (unit-ID level, not slug level)
        for edge in edges:
            from_unit = _unit_id_from_slug(edge["from"])
            to_unit = _unit_id_from_slug(edge["to"])
            graph.add_node(from_unit)
            graph.add_node(to_unit)
            graph.add_edge(from_unit, to_unit)

        # Step 3: check acyclicity
        if not nx.is_directed_acyclic_graph(graph):
            cycle = nx.find_cycle(graph)
            cycle_str = " -> ".join(u for u, _ in cycle) + " -> " + cycle[0][0]
            raise MacroDAGValidationError(
                f"Macro-DAG contains a directed cycle: {cycle_str}"
            )

        return cls(edges=edges, unit_specs=unit_specs, graph=graph)

    def _build_incoming_index(self) -> dict[str, list[dict]]:
        incoming: dict[str, list[dict]] = {uid: [] for uid in self._graph.nodes()}
        for edge in self._edges:
            to_unit = _unit_id_from_slug(edge["to"])
            incoming[to_unit].append(edge)
        return incoming

    def _propagate_edge_backward(
        self,
        edge: dict,
        k_star: int | float,
        lower_bounds: dict[str, int],
        upper_bounds: dict[str, int],
    ) -> None:
        from_unit = _unit_id_from_slug(edge["from"])
        scale = edge.get("scale", 1)
        offset = edge.get("offset", 0)
        x_star = _solve_for_x(k_star, scale, offset)
        if scale > 0:
            # x is a lower bound (source must output at least x_star) - take max
            if from_unit in lower_bounds:
                lower_bounds[from_unit] = max(lower_bounds[from_unit], x_star)
            else:
                lower_bounds[from_unit] = x_star
        else:
            # x is an upper bound (source must output at most x_star) - take min
            if from_unit in upper_bounds:
                upper_bounds[from_unit] = min(upper_bounds[from_unit], x_star)
            else:
                upper_bounds[from_unit] = x_star

    def run(self) -> dict[str, dict]:
        """Execute all units in topological order, threading inject values.

        For each unit in topological order:
          1. Look up theory class in INTERLOCK_REGISTRY.
          2. Start with a copy of the unit spec.
          3. For each incoming inject edge: apply InjectContract to inject the
             upstream unit's certified output into the spec.
          4. Solve with the (possibly enriched) spec.
          5. Store the formal_record.

        Returns:
            Dict mapping unit_id -> formal_record for all units.

        Raises:
            UpstreamUnsatError: propagated when an upstream unit's inject port is
                None (i.e. the upstream unit was UNSAT).
        """
        incoming = self._build_incoming_index()

        formal_records: dict[str, dict] = {}

        for unit_id in nx.topological_sort(self._graph):
            bare_type = _bare_type_from_unit_id(unit_id)
            theory_cls = INTERLOCK_REGISTRY[bare_type]["class"]

            spec = copy.deepcopy(self._unit_specs[unit_id])

            # Apply inject contracts from upstream units
            for edge in incoming[unit_id]:
                from_unit = _unit_id_from_slug(edge["from"])
                from_port_name = _port_from_slug(edge["from"])
                from_bare = _bare_type_from_unit_id(from_unit)
                registry_frk = ""
                if from_port_name is not None:
                    registry_frk = (
                        INTERLOCK_REGISTRY.get(from_bare, {})
                        .get("ports_out", {})
                        .get(from_port_name, {})
                        .get("formal_record_key", "")
                    )
                to_dim = _edge_to_dim(edge)
                contract = InjectContract(
                    from_port=edge["from"],
                    to_port=edge["to"],
                    scale=edge.get("scale", 1),
                    offset=edge.get("offset", 0),
                    causal_primitive=edge.get("causal_primitive", ""),
                    from_record_key=edge.get("from_record_key", "") or registry_frk or from_port_name or "",
                    to_dim=to_dim,
                )
                spec = inject(formal_records[from_unit], contract, spec)

            result = theory_cls().solve(spec)
            if result.formal_record is None:
                raise RuntimeError(
                    f"unit {unit_id!r}: solver returned no formal record"
                )
            formal_records[unit_id] = result.formal_record

        return formal_records

    def _validate_sink_slack(
        self,
        sink_slack: dict[str, int] | None,
        incoming: dict[str, list[dict]],
    ) -> dict[str, int]:
        """Validate optional per-sink SAT slack overrides and return a clean copy."""
        if sink_slack is None:
            return {}
        if not isinstance(sink_slack, dict):
            raise TypeError(
                f"sink_slack must be a dict[str, int] or None, got {type(sink_slack).__name__}"
            )
        validated: dict[str, int] = {}
        for uid, val in sink_slack.items():
            if not isinstance(uid, str) or uid not in self._graph:
                raise ValueError(f"unknown unit_id {uid!r} in sink_slack")
            if self._graph.out_degree[uid] != 0:
                raise ValueError(f"sink_slack unit {uid!r} is not a terminal sink")
            if isinstance(val, bool) or not isinstance(val, int):
                raise TypeError(
                    f"sink_slack[{uid!r}] must be int, got {type(val).__name__}"
                )
            if val < 0:
                raise ValueError(f"sink_slack[{uid!r}] must be >= 0, got {val}")
            if val > 0:
                bare_type = _bare_type_from_unit_id(uid)
                theory_cls = INTERLOCK_REGISTRY[bare_type]["class"]
                if not theory_cls().has_scalar_bound():
                    raise ValueError(
                        f"sink_slack > 0 is unsupported for structural sink {uid!r}"
                    )
                has_scalar_in = any(
                    _edge_to_dim(e) in _SCALAR_DIMENSIONS
                    and _port_from_slug(e["to"]) is not None
                    for e in incoming[uid]
                )
                if not has_scalar_in:
                    raise ValueError(
                        f"sink_slack > 0 requires a scalar incoming edge on sink {uid!r}"
                    )
            validated[uid] = val
        return validated

    def _check_non_passive_t12_intermediates(
        self, validated_slack: dict[str, int]
    ) -> None:
        """Reject positive sink slack downstream of a scalar-emitting T1.2 intermediate."""
        positive_sinks = [uid for uid, val in validated_slack.items() if val > 0]
        if not positive_sinks:
            return
        outgoing: dict[str, list[dict]] = {uid: [] for uid in self._graph.nodes()}
        for edge in self._edges:
            outgoing[_unit_id_from_slug(edge["from"])].append(edge)
        for uid in self._graph.nodes():
            if (
                self._graph.in_degree[uid] > 0
                and self._graph.out_degree[uid] > 0
                and _bare_type_from_unit_id(uid) == "T1.2"
            ):
                emits_scalar = any(
                    _edge_to_dim(e) != Dimension.ENTITY_SET for e in outgoing[uid]
                )
                if emits_scalar and any(
                    nx.has_path(self._graph, uid, sink) for sink in positive_sinks
                ):
                    raise ValueError(
                        f"sink_slack > 0 is unsupported for non-passive T1.2 intermediate {uid!r}"
                    )

    def _solve_sink_backward(
        self,
        unit_id: str,
        scalar_in_edges: list[dict],
        slack_val: int,
        lower_bounds: dict[str, int],
        upper_bounds: dict[str, int],
    ) -> None:
        """Solve a terminal sink with non-binding placeholders and propagate backward."""
        bare_type = _bare_type_from_unit_id(unit_id)
        theory_cls = INTERLOCK_REGISTRY[bare_type]["class"]
        solver = theory_cls()

        # Add a large non-binding dummy value for any injected in_port absent now.
        spec = copy.deepcopy(self._unit_specs[unit_id])
        ports_in = INTERLOCK_REGISTRY.get(bare_type, {}).get("ports_in", {})
        for edge in scalar_in_edges:
            in_port = _port_from_slug(edge["to"])
            if in_port is not None and in_port not in spec:
                port_type = ports_in.get(in_port, {}).get("type")
                if port_type is int:
                    spec[in_port] = 10 ** 9
                elif port_type is float:
                    spec[in_port] = float(10 ** 9)

        solver.solve(spec)

        for edge in scalar_in_edges:
            in_port = _port_from_slug(edge["to"])
            if in_port is None:
                continue
            try:
                k_star = solver.target_threshold(in_port)
            except (NotImplementedError, ValueError) as exc:
                warnings.warn(  # noqa: B028  # stacklevel irrelevant: message names unit_id/port
                    f"backward_targets: unit {unit_id!r} port {in_port!r}: {repr(exc)}"
                )
                continue

            k_eff: int | float = k_star + slack_val if slack_val > 0 else k_star
            self._propagate_edge_backward(edge, k_eff, lower_bounds, upper_bounds)

    def _compute_backward_bounds(
        self, sink_slack: dict[str, int] | None = None
    ) -> tuple[dict[str, int], dict[str, int]]:
        """Run reverse topological sweep and return (lower_bounds, upper_bounds)."""
        incoming = self._build_incoming_index()
        validated_slack = self._validate_sink_slack(sink_slack, incoming)
        self._check_non_passive_t12_intermediates(validated_slack)
        lower_bounds: dict[str, int] = {}
        upper_bounds: dict[str, int] = {}

        for unit_id in reversed(list(nx.topological_sort(self._graph))):
            out_degree = self._graph.out_degree[unit_id]

            if out_degree == 0:
                scalar_in_edges = [
                    e for e in incoming[unit_id] if _edge_to_dim(e) != Dimension.ENTITY_SET
                ]
                if not scalar_in_edges:
                    continue
                self._solve_sink_backward(
                    unit_id,
                    scalar_in_edges,
                    validated_slack.get(unit_id, 0),
                    lower_bounds,
                    upper_bounds,
                )
            else:
                resolved = _resolve_unit_bounds(unit_id, lower_bounds, upper_bounds)
                if resolved is not None:
                    for edge in incoming[unit_id]:
                        if _edge_to_dim(edge) == Dimension.ENTITY_SET:
                            continue
                        in_port = _port_from_slug(edge["to"])
                        if in_port is None:
                            continue
                        self._propagate_edge_backward(edge, resolved, lower_bounds, upper_bounds)

        return lower_bounds, upper_bounds

    def backward_bounds(
        self,
        include_intermediates: bool = False,
        sink_slack: dict[str, int] | None = None,
    ) -> dict[str, tuple[int | None, int | None]]:
        """Return (lower_bound, upper_bound) output intervals for calibrated units.

        For fan-out (multiple outgoing edges from unit u):
          - positive-scale outgoing edges tighten lower_bound via max;
          - negative-scale outgoing edges tighten upper_bound via min;
          - contradictory mixed-sign intervals (lower_bound > upper_bound) raise ValueError.

        Args:
            include_intermediates: When True, include intermediate units alongside sources.
            sink_slack: Optional dict mapping terminal sink unit_id -> non-negative integer
                SAT slack added to k_star before _solve_for_x().
        """
        lower_bounds, upper_bounds = self._compute_backward_bounds(sink_slack=sink_slack)
        nodes = [
            uid
            for uid in self._graph.nodes()
            if (self._graph.out_degree[uid] > 0 if include_intermediates else self._graph.in_degree[uid] == 0)
            and (uid in lower_bounds or uid in upper_bounds)
        ]
        return {
            uid: (lower_bounds.get(uid), upper_bounds.get(uid))
            for uid in nodes
        }

    def backward_targets(
        self,
        include_intermediates: bool = False,
        sink_slack: dict[str, int] | None = None,
    ) -> dict[str, int]:
        """Return required out-port target for each source unit (in-degree=0).

        Implements the reverse topological sweep described in
        docs/guides/macro_dag_guide.md.
        Valid only for passive metric relay nodes (critical_path_scheduling,
        step_precedence) and metric-overlay sources (pair_exclusion,
        parallel_workflow_cover).

        Algorithm (pure integer arithmetic, no floats):
          1. For terminal sinks (out-degree=0): call target_threshold(in_port)
             after solving with non-binding placeholder ports to populate the cached value,
             and add any non-negative sink_slack[unit_id] to k_star before _solve_for_x.
          2. Walk backward: for each inject edge (u->v), compute required out-port
             of u via _solve_for_x(k_eff, scale, offset): ceiling division for
             scale > 0 (lower-bound convention), floor division for scale < 0
             (upper-bound convention, e.g. BUDGET_CONSUMPTION).
          3. For fan-out across multiple outgoing edges of u: take max over
             positive-scale edges (strictest lower bound) and min over
             negative-scale edges (strictest upper bound); raise ValueError if
             lower_bound > upper_bound.
          4. For passive relay intermediates: required_in = required_out.
          5. Return {unit_id: required_out} for source units (in-degree=0).

        Args:
            include_intermediates: When True, also return required targets for
                intermediate nodes (in-degree > 0, out-degree > 0) in addition
                to source nodes. Default False preserves existing behaviour.
            sink_slack: Optional dict mapping terminal sink unit_id -> non-negative integer
                SAT slack added to k_star before _solve_for_x().

        Returns:
            Dict mapping source unit_id -> required integer target.
        """
        bounds = self.backward_bounds(
            include_intermediates=include_intermediates, sink_slack=sink_slack
        )
        targets: dict[str, int] = {}
        for unit_id, (lo, hi) in bounds.items():
            if lo is not None:
                targets[unit_id] = lo
            elif hi is not None:
                targets[unit_id] = hi
        return targets
