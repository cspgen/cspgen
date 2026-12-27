"""
Stage 1 Macro-DAG interlock: typed value transfer between theory units.

InjectContract declares one directed edge in the Macro-DAG: which output port of an
upstream unit feeds which input port of a downstream unit, and by what linear transform.
inject() applies the contract - it reads the certified output from the upstream
formal_record and writes the transformed value into the downstream spec.

Key extraction: defaults to last segment of from_port (e.g. "u1:T1.2.L_min" -> "L_min"),
or uses contract.from_record_key if an explicit alias override is provided.
MacroDAG.run() auto-populates from_record_key from INTERLOCK_REGISTRY["ports_out"][port]
["formal_record_key"] when the port declares one (e.g. T2.1.Longest_path_hops stores under
"longest_path_hops" while T2.2a.Critical_path_length stores under "critical_path_length" in
formal_record). inject() itself
remains pure - it reads whatever from_record_key the contract carries.

Contract boundaries:
- inject() raises UpstreamUnsatError (subclass of ValueError) when source_record[from_key]
  is None. This is the UNSAT path: solvers set certified outputs to None when sat=False.
  Caller must check result.sat before calling inject, or catch UpstreamUnsatError.
  Future intent: orchestrator checks sat before calling inject; None guard removed or
  demoted to assertion.
- inject() raises ValueError when source_record[from_key] is a bool, not an (int, float),
  or not finite (NaN/inf). bool is a subclass of int in Python; True/False would otherwise
  pass the isinstance check and silently compute scale * True + offset. The linear
  transform y = scale * x + offset is defined over finite numbers (int or float).
- inject() does not enforce downstream validity. scale=0 produces offset (0 by default),
  and large negative offset can produce values outside the downstream spec's domain (e.g.
  deadline=0, which critical_path_scheduling rejects). The transform is the caller's responsibility.
- inject() is pure: source_record and target_spec are not mutated.

validate_inline_edge_list() is the parse-time structural validator for Macro-DAG edge
lists. It runs before any solver instantiation and checks edge-list/edge-dict types,
slug syntax, type consistency across instance IDs, port direction casing, mnemonic-axis
consistency, registry membership, port existence, dimension compatibility, scalar
float-to-int compatibility, distinct destination input ports, and duplicate portless
edges.
"""
import copy
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from theories.dimensions import (
    DIMENSION_COMPATIBILITY,
    Dimension,
    DimensionMismatchError,
)
from theories.interlock_registry import INTERLOCK_REGISTRY

# ---------------------------------------------------------------------------
# Slug parsing
# ---------------------------------------------------------------------------

SLUG_REGEX = re.compile(
    r"\Au(?P<id>\d+):"                             # Instance ID  (e.g. u1)
    r"T(?P<axis>\d+)"                              # Axis index   (e.g. 1, 2, 3)
    r"(?:_(?P<axis_name>[a-z]{3,6}))?\."           # Optional mnemonic tag (_excl, _prec, _impl)
    r"(?P<level>\d+)"                              # Level ordinal (e.g. 1, 2)
    r"(?P<variant>[a-z])?"                         # Optional variant suffix (a, b, ...)
    r"(?:\.(?P<port>[A-Za-z0-9_]+))?\Z",           # Optional port
    re.ASCII,
)

# Maps axis index -> set of valid mnemonic tags for that axis.
# T4-T5 (Visual Suite) entries are added when those theories are built.
AXIS_MNEMONIC_MAP: dict[int, frozenset] = {
    1: frozenset({"excl"}),
    2: frozenset({"prec"}),
    3: frozenset({"impl"}),
}


def _parse_slug(slug: str, edge_idx: int, role: str) -> dict:
    m = SLUG_REGEX.match(slug)
    if m is None:
        raise MacroDAGValidationError(
            f"Malformed slug {slug!r} on edge {edge_idx} ({role}): "
            f"does not match SLUG_REGEX"
        )
    variant = m.group("variant") or ""
    return {
        "id":        m.group("id"),
        "axis":      m.group("axis"),
        "axis_name": m.group("axis_name"),
        "port":      m.group("port"),
        "bare_type": f"T{m.group('axis')}.{m.group('level')}{variant}",
    }


# ---------------------------------------------------------------------------
# Exception hierarchy
# ---------------------------------------------------------------------------

class MacroDAGValidationError(ValueError):
    """Base for all parse-time Macro-DAG edge-list validation errors."""


class ConflictingTypeError(MacroDAGValidationError):
    """Same instance ID declared with two different bare theory types."""


class PortDirectionError(MacroDAGValidationError):
    """Port casing violates the out-port (uppercase) / in-port (lowercase) convention."""


class UnregisteredTheoryError(MacroDAGValidationError):
    """Bare theory type not found in INTERLOCK_REGISTRY."""


class MnemonicAxisMismatchError(MacroDAGValidationError):
    """Mnemonic tag present in slug contradicts the axis index."""


class ScaleConstraintError(MacroDAGValidationError):
    """scale=0 on an inject edge; severs causal dependency (y = offset regardless of x)."""


class UnregisteredPortError(MacroDAGValidationError):
    """Port name not declared in the theory's ports_out or ports_in registry entry."""


class DuplicateInputPortError(MacroDAGValidationError):
    """Two edges would write the same parameter of a destination unit."""


class PortTypeMismatchError(MacroDAGValidationError):
    """Incompatible scalar port types (e.g. float out-port bound to int in-port)."""


def validate_unit_id(
    unit_id: object,
    instance_registry: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Validate a portless unit ID slug and optionally register its bare theory type."""
    if not isinstance(unit_id, str):
        raise MacroDAGValidationError(
            f"Unit ID must be a str, got {type(unit_id).__name__}"
        )
    m = SLUG_REGEX.match(unit_id)
    if m is None:
        raise MacroDAGValidationError(
            f"Malformed unit ID {unit_id!r}: does not match SLUG_REGEX"
        )
    if m.group("port") is not None:
        raise MacroDAGValidationError(
            f"Unit ID {unit_id!r} must not include a port suffix"
        )
    u_id = m.group("id")
    axis = int(m.group("axis"))
    axis_name = m.group("axis_name")
    variant = m.group("variant") or ""
    bare_type = f"T{m.group('axis')}.{m.group('level')}{variant}"
    if axis_name is not None and axis in AXIS_MNEMONIC_MAP:
        if axis_name not in AXIS_MNEMONIC_MAP[axis]:
            valid = ", ".join(sorted(AXIS_MNEMONIC_MAP[axis]))
            raise MnemonicAxisMismatchError(
                f"Mnemonic '{axis_name}' contradicts axis {axis} for unit ID "
                f"{unit_id!r}: valid mnemonics for T{axis} are {{{valid}}}"
            )
    if bare_type not in INTERLOCK_REGISTRY:
        raise UnregisteredTheoryError(
            f"Theory '{bare_type}' for unit ID {unit_id!r} is not in "
            f"INTERLOCK_REGISTRY"
        )
    if instance_registry is not None:
        if u_id in instance_registry and instance_registry[u_id] != bare_type:
            raise ConflictingTypeError(
                f"Conflicting type for instance u{u_id}: previously "
                f"'{instance_registry[u_id]}', now '{bare_type}' "
                f"(unit_id={unit_id!r})"
            )
        instance_registry[u_id] = bare_type
    return {
        "id": u_id,
        "axis": m.group("axis"),
        "axis_name": axis_name,
        "port": None,
        "bare_type": bare_type,
    }


# ---------------------------------------------------------------------------
# InjectContract + inject()
# ---------------------------------------------------------------------------

class UpstreamUnsatError(ValueError):
    """Raised when inject() is called with a None-valued port from an UNSAT upstream unit."""


@dataclass
class InjectContract:
    from_port: str             # e.g. "u1:T1.2.L_min"
    to_port:   str             # e.g. "u2:T2.2a.deadline"
    scale:  int = 1            # y = scale * x + offset
    offset: int = 0            # identity default
    causal_primitive: str = "" # Stage 2 prose lookup key; empty valid at Stage 1
    from_record_key:  str = "" # Override when formal_record key != port name; auto-populated from registry by MacroDAG.run()
    to_dim: Dimension | None = None


def _resolve_to_dim(contract: InjectContract) -> Dimension | None:
    if contract.to_dim is not None:
        return contract.to_dim
    m = SLUG_REGEX.match(contract.to_port)
    if m is None:
        return None
    port = m.group("port")
    if not port:
        return None
    variant = m.group("variant") or ""
    bare_type = f"T{m.group('axis')}.{m.group('level')}{variant}"
    return (
        INTERLOCK_REGISTRY.get(bare_type, {})
        .get("ports_in", {})
        .get(port, {})
        .get("dim")
    )


def _inject_entity_set(
    value: object,
    contract: InjectContract,
    to_key: str,
    target_spec: dict,
) -> dict:
    """Project target_spec onto the active entity subset S without mutating inputs."""
    if contract.scale != 1 or contract.offset != 0:
        raise ScaleConstraintError(
            f"inject: ENTITY_SET port {contract.to_port!r} requires scale=1 and offset=0, "
            f"got scale={contract.scale}, offset={contract.offset}"
        )
    if not isinstance(value, list) or len(value) == 0 or not all(
        isinstance(x, str) and bool(x) for x in value
    ):
        raise ValueError(
            f"inject: ENTITY_SET source value must be a non-empty list[str], got {value!r}"
        )
    if (
        to_key not in ("entities", "objects")
        or to_key not in target_spec
        or not isinstance(target_spec[to_key], list)
    ):
        raise ValueError(
            f"inject: target_spec must define list field {to_key!r} for ENTITY_SET injection"
        )

    active_order = list(dict.fromkeys(value))
    supergraph_set = set(target_spec[to_key])
    unknown = [x for x in active_order if x not in supergraph_set]
    if unknown:
        raise ValueError(
            f"inject: active set contains unknown entity ID(s) {unknown!r} "
            f"not in target_spec[{to_key!r}]"
        )

    active_set = set(active_order)
    if to_key == "objects" and "escort" in target_spec:
        active_set.add(target_spec["escort"])

    projected = copy.deepcopy(target_spec)
    projected[to_key] = [x for x in target_spec[to_key] if x in active_set]
    for rel_key in ("dependencies", "edges", "conflicts", "predation"):
        rel_val = projected.get(rel_key)
        if isinstance(rel_val, list):
            projected[rel_key] = [
                [pair[0], pair[1]]
                for pair in rel_val
                if isinstance(pair, (list, tuple))
                and len(pair) == 2
                and pair[0] in active_set
                and pair[1] in active_set
            ]
    for map_key in ("durations", "weights", "start", "goal"):
        map_val = projected.get(map_key)
        if isinstance(map_val, dict):
            projected[map_key] = {
                k: v for k, v in map_val.items() if k in active_set
            }
    return projected


def inject(source_record: dict, contract: InjectContract, target_spec: dict) -> dict:
    if isinstance(contract.scale, bool) or not isinstance(contract.scale, int):
        raise ScaleConstraintError(
            f"inject: contract.scale must be an int, got {contract.scale!r}"
        )
    if isinstance(contract.offset, bool) or not isinstance(contract.offset, int):
        raise ScaleConstraintError(
            f"inject: contract.offset must be an int, got {contract.offset!r}"
        )
    if not contract.from_record_key:
        raise ValueError(
            f"inject: from_record_key is empty (from_port={contract.from_port!r}); "
            f"set explicitly or route through MacroDAG.run()"
        )
    from_key = contract.from_record_key
    to_key   = contract.to_port.split(".")[-1]
    if from_key not in source_record:
        raise KeyError(
            f"inject: '{from_key}' not in source_record "
            f"(from_port={contract.from_port!r})"
        )
    value = source_record[from_key]
    if value is None:
        raise UpstreamUnsatError(
            f"inject: source_record['{from_key}'] is None - upstream unit produced "
            f"an UNSAT result (from_port={contract.from_port!r}); "
            f"inject requires a SAT formal_record"
        )
    if _resolve_to_dim(contract) == Dimension.ENTITY_SET:
        return _inject_entity_set(value, contract, to_key, target_spec)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(
            f"inject: source_record['{from_key}'] = {value!r} is not a finite int or float "
            f"(from_port={contract.from_port!r}); inject is defined only over finite numbers"
        )
    return {**target_spec, to_key: contract.scale * value + contract.offset}


# ---------------------------------------------------------------------------
# validate_inline_edge_list()
# ---------------------------------------------------------------------------

def validate_inline_edge_list(edges: Sequence[dict[str, Any]]) -> dict[str, str]:  # noqa: C901  # Sequential boundary checks preserve error ordering.
    """Parse-time structural validator for a Macro-DAG edge list.

    The edge list must be a list or tuple of dicts. Each edge dict must have
    "from" and "to" string slugs. Optional "scale" (non-zero int, default 1) and
    "offset" (int, default 0) are enforced when present. Optional
    "causal_primitive" and "from_record_key" fields must be strings or None when
    present.

    Returns the instance registry: {u_id -> bare_type} for all slugs seen.

    Raises MacroDAGValidationError (or a subclass) on the first violation found.

    Checks in order per edge:
      0. Edge dict validation, scale/offset constraints, optional string-field
         type checks, and required "from"/"to" string key checks
      1. SLUG_REGEX syntax on both endpoints
      2. Type consistency - same u_id must always map to the same bare_type
      3. Port casing - from-port must start uppercase; to-port must start lowercase
      4. Mnemonic-axis consistency - mnemonic tag must match the axis in AXIS_MNEMONIC_MAP
      5. Registry membership - bare_type must be a key in INTERLOCK_REGISTRY
      5b. Port existence - port name must be declared in ports_out (from) or ports_in (to)
      6. Dimension compatibility - (from_dim, to_dim) must be in DIMENSION_COMPATIBILITY
         (skipped when either port is absent or either dim is None), plus unit
         transform (scale=1, offset=0) for ENTITY_SET targets
      6b. Scalar port type compatibility - reject float out-port -> int in-port
          bindings (raises PortTypeMismatchError)
      7. Each named input port can be bound only once per destination instance;
         duplicate portless edges (same directed (from_id, to_id) pair) are also
         rejected.
    Scale constraint (checked before slug parsing):
      - scale=0: severs causal dependency (y = offset regardless of x); raises ScaleConstraintError.
      - scale<0: upper-bound convention; permitted for BUDGET_CONSUMPTION and other
        negating primitives. backward_targets() uses _solve_for_x() which handles the
        sign inversion correctly.
    """
    if not isinstance(edges, (list, tuple)):
        raise MacroDAGValidationError(
            f"Edge list must be a list or tuple, got {type(edges).__name__}"
        )

    instance_registry: dict[str, str] = {}
    bound_inputs: dict[tuple[str, str], int] = {}
    seen_portless_edges: dict[tuple[str, str], int] = {}

    for edge_idx, edge in enumerate(edges):
        if not isinstance(edge, dict):
            raise MacroDAGValidationError(
                f"Edge {edge_idx}: expected dict, got {type(edge).__name__}"
            )

        # Scale constraint
        scale = edge.get("scale", 1)
        if not isinstance(scale, int) or isinstance(scale, bool):
            raise ScaleConstraintError(
                f"Edge {edge_idx}: scale must be a non-zero int, got {scale!r}"
            )
        if scale == 0:
            raise ScaleConstraintError(
                f"Edge {edge_idx}: scale=0 severs causal dependency "
                f"(y = offset regardless of x); scale must be non-zero"
            )
        offset = edge.get("offset", 0)
        if not isinstance(offset, int) or isinstance(offset, bool):
            raise ScaleConstraintError(
                f"Edge {edge_idx}: offset must be an int, got {offset!r}"
            )

        for field_name in ("causal_primitive", "from_record_key"):
            if (
                field_name in edge
                and edge[field_name] is not None
                and not isinstance(edge[field_name], str)
            ):
                raise MacroDAGValidationError(
                    f"Edge {edge_idx}: {field_name!r} must be a string or None, "
                    f"got {type(edge[field_name]).__name__}"
                )

        for role in ("from", "to"):
            if role not in edge:
                raise MacroDAGValidationError(
                    f"Edge {edge_idx}: missing required key {role!r}"
                )
            if not isinstance(edge[role], str):
                raise MacroDAGValidationError(
                    f"Edge {edge_idx} ({role}): slug must be a str, "
                    f"got {type(edge[role]).__name__}"
                )

        # Check 1: slug syntax
        from_parsed = _parse_slug(edge["from"], edge_idx, "from")
        to_parsed   = _parse_slug(edge["to"],   edge_idx, "to")

        for role, parsed, slug in [
            ("from", from_parsed, edge["from"]),
            ("to",   to_parsed,   edge["to"]),
        ]:
            u_id      = parsed["id"]
            bare_type = parsed["bare_type"]
            axis_name = parsed["axis_name"]
            port      = parsed["port"]
            axis      = int(parsed["axis"])

            # Check 2: type consistency
            if u_id in instance_registry:
                if instance_registry[u_id] != bare_type:
                    raise ConflictingTypeError(
                        f"Conflicting type for instance u{u_id} on edge {edge_idx} ({role}): "
                        f"previously '{instance_registry[u_id]}', now '{bare_type}' "
                        f"(slug={slug!r})"
                    )
            else:
                instance_registry[u_id] = bare_type

            # Check 3: port casing (skip when no port in slug)
            if port is not None:
                if role == "from" and not port[0].isupper():
                    raise PortDirectionError(
                        f"Out-port '{port}' on edge {edge_idx} (from) must start uppercase "
                        f"(slug={slug!r})"
                    )
                if role == "to" and not port[0].islower():
                    raise PortDirectionError(
                        f"In-port '{port}' on edge {edge_idx} (to) must start lowercase "
                        f"(slug={slug!r})"
                    )

            # Check 4: mnemonic-axis consistency (skip axes not yet in map)
            if axis_name is not None and axis in AXIS_MNEMONIC_MAP:
                if axis_name not in AXIS_MNEMONIC_MAP[axis]:
                    valid = ", ".join(sorted(AXIS_MNEMONIC_MAP[axis]))
                    raise MnemonicAxisMismatchError(
                        f"Mnemonic '{axis_name}' contradicts axis {axis} on edge {edge_idx} "
                        f"({role}): valid mnemonics for T{axis} are {{{valid}}} "
                        f"(slug={slug!r})"
                    )

            # Check 5: registry membership
            if bare_type not in INTERLOCK_REGISTRY:
                raise UnregisteredTheoryError(
                    f"Theory '{bare_type}' on edge {edge_idx} ({role}) is not in "
                    f"INTERLOCK_REGISTRY (slug={slug!r})"
                )

            # Check 5b: port existence within the registered theory
            if port is not None:
                if role == "from":
                    valid_ports = INTERLOCK_REGISTRY[bare_type].get("ports_out", {})
                    if port not in valid_ports:
                        raise UnregisteredPortError(
                            f"Out-port '{port}' on edge {edge_idx} (from) is not declared in "
                            f"INTERLOCK_REGISTRY['{bare_type}']['ports_out'] "
                            f"(slug={slug!r}). Valid out-ports: {sorted(valid_ports)}"
                        )
                else:
                    valid_ports = INTERLOCK_REGISTRY[bare_type].get("ports_in", {})
                    if port not in valid_ports:
                        raise UnregisteredPortError(
                            f"In-port '{port}' on edge {edge_idx} (to) is not declared in "
                            f"INTERLOCK_REGISTRY['{bare_type}']['ports_in'] "
                            f"(slug={slug!r}). Valid in-ports: {sorted(valid_ports)}"
                        )

        # Check 6: dimension compatibility (requires both ports present)
        from_port = from_parsed["port"]
        to_port   = to_parsed["port"]
        if from_port is not None and to_port is not None:
            from_bare = from_parsed["bare_type"]
            to_bare   = to_parsed["bare_type"]
            from_dim = (
                INTERLOCK_REGISTRY[from_bare]["ports_out"]
                .get(from_port, {})
                .get("dim")
            )
            to_dim = (
                INTERLOCK_REGISTRY[to_bare]["ports_in"]
                .get(to_port, {})
                .get("dim")
            )
            if from_dim is not None and to_dim is not None:
                if (from_dim, to_dim) not in DIMENSION_COMPATIBILITY:
                    raise DimensionMismatchError(
                        f"Dimension mismatch on edge {edge_idx}: "
                        f"{from_bare}.{from_port} has dim={from_dim.value!r}, "
                        f"{to_bare}.{to_port} has dim={to_dim.value!r}; "
                        f"this pair is not in DIMENSION_COMPATIBILITY"
                    )
                if to_dim == Dimension.ENTITY_SET and (
                    scale != 1 or edge.get("offset", 0) != 0
                ):
                    raise ScaleConstraintError(
                        f"Edge {edge_idx}: ENTITY_SET target port {to_bare}.{to_port} "
                        f"requires scale=1 and offset=0, got scale={scale}, "
                        f"offset={edge.get('offset', 0)}"
                    )

            # Check 6b: scalar float -> int rejection
            from_type = (
                INTERLOCK_REGISTRY[from_bare]["ports_out"]
                .get(from_port, {})
                .get("type")
            )
            to_type = (
                INTERLOCK_REGISTRY[to_bare]["ports_in"]
                .get(to_port, {})
                .get("type")
            )
            if from_type is float and to_type is int:
                raise PortTypeMismatchError(
                    f"Port type mismatch on edge {edge_idx}: "
                    f"{from_bare}.{from_port} outputs float, but "
                    f"{to_bare}.{to_port} requires int"
                )

        if to_port is not None:
            target = (to_parsed["id"], to_port)
            if target in bound_inputs:
                raise DuplicateInputPortError(
                    f"Duplicate input port {edge['to']!r} on edges "
                    f"{bound_inputs[target]} and {edge_idx}; use distinct destination ports"
                )
            bound_inputs[target] = edge_idx
        else:
            pair = (from_parsed["id"], to_parsed["id"])
            if pair in seen_portless_edges:
                raise MacroDAGValidationError(
                    f"Duplicate portless edge {edge['from']!r} -> {edge['to']!r} on edges "
                    f"{seen_portless_edges[pair]} and {edge_idx}"
                )
            seen_portless_edges[pair] = edge_idx

    return instance_registry
