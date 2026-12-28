"""
Post-execution audit model for MacroDAG spec files.

Three validation passes:
  Pass 1 - Theory record dispatch: validates each unit's formal_record against
    the theory's registered certified model. For critical_path_scheduling, the
    merged doc (unit_specs | formal_records) is validated against the full
    CertifiedCriticalPathSchedulingSpec. For all other theories, the formal_record
    is validated against a bare UnitResult model that exactly matches solver output.
  Pass 2 - Port linkage: for each inject edge whose source port type is int or
    float, asserts that the source unit's formal_record has a non-null integer
    or finite numeric value at the resolved formal_record key; for
    ENTITY_SET / ORDERED_SEQUENCE source ports, asserts a non-empty list[str]
    (and scale=1, offset=0 on ENTITY_SET targets).
  Pass 3 - Supergraph projection: when ENTITY_SET edges exist, requires
    supergraph_unit_specs to cover every ENTITY_SET target unit and verifies that
    projecting supergraph_unit_specs[dst] via inject() reproduces unit_specs[dst];
    rejects supergraph_unit_specs when no ENTITY_SET edges are present.

Usage:
    CertifiedMacroDAGSpec.model_validate(json.loads(path.read_text()))
    python3 -m theories.macro_dag_certified --write
"""
from __future__ import annotations

import copy
import math
from typing import Any, Literal, TypeGuard

import networkx as nx
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    model_validator,
)

from theories.binary_clause_logic.spec_models import BinaryClauseLogicUnitResult
from theories.bipartite_vertex_cover.spec_models import BipartiteVertexCoverUnitResult
from theories.critical_path_scheduling.spec_models import (
    CertifiedCriticalPathSchedulingSpec,
)
from theories.dimensions import Dimension
from theories.interlock import (
    ConflictingTypeError,
    InjectContract,
    inject,
    validate_inline_edge_list,
    validate_unit_id,
)
from theories.interlock_registry import INTERLOCK_REGISTRY
from theories.macro_dag import (
    _bare_type_from_unit_id,
    _port_from_slug,
    _unit_id_from_slug,
)
from theories.pair_exclusion.prefilter import (
    build_predation_graph,
    compute_tau,
    is_alcuin_deadlocked,
    min_split_capacity,
)
from theories.pair_exclusion.spec_models import PairExclusionUnitResult
from theories.parallel_workflow_cover.spec_models import ParallelWorkflowCoverUnitResult
from theories.step_precedence.spec_models import StepPrecedenceUnitResult
from theories.temporal_clause_logic.spec_models import TemporalClauseLogicUnitResult
from theories.temporal_clause_logic.valid_state import (
    MAX_HORIZON as MAX_TEMPORAL_HORIZON,
)
from theories.weighted_exclusion.spec_models import WeightedExclusionUnitResult

# critical_path_scheduling: formal_record contains `sat`, so merged doc validates
# against the full certified spec (deep structural + certificate checks).
_MERGED_MODELS: dict[str, type[BaseModel]] = {
    "critical_path_scheduling": CertifiedCriticalPathSchedulingSpec,
}

# Other theories: formal_record alone validates against a bare UnitResult model.
# pair_exclusion: no `sat` in formal_record (always SAT source unit).
# step_precedence: uses `is_dag` instead of `sat`; no `sat` in formal_record.
# parallel_workflow_cover: uses `unsat_reason`; no `sat` in formal_record.
_RECORD_ONLY_MODELS: dict[str, type[BaseModel]] = {
    # bipartite_vertex_cover: no bare `sat` in formal_record; uses sat_certificate/unsat_certificate.
    "bipartite_vertex_cover": BipartiteVertexCoverUnitResult,
    "binary_clause_logic": BinaryClauseLogicUnitResult,
    "pair_exclusion": PairExclusionUnitResult,
    "step_precedence": StepPrecedenceUnitResult,
    "parallel_workflow_cover": ParallelWorkflowCoverUnitResult,
    "temporal_clause_logic": TemporalClauseLogicUnitResult,
    "weighted_exclusion": WeightedExclusionUnitResult,
}

_UNIT_COUNT_KEYS: dict[str, tuple[str, int]] = {
    "bipartite_vertex_cover": ("vertices", 0),
    "pair_exclusion": ("objects", -1),
    "binary_clause_logic": ("propositions", 0),
    "temporal_clause_logic": ("propositions", 0),
    "weighted_exclusion": ("entities", 0),
    "critical_path_scheduling": ("entities", 0),
    "parallel_workflow_cover": ("entities", 0),
    "step_precedence": ("entities", 0),
}


def _is_strict_int(val: object, minimum: int = 0) -> TypeGuard[int]:
    """Return True iff val is an int (excluding bool) >= minimum."""
    return not isinstance(val, bool) and isinstance(val, int) and val >= minimum


def _derive_record_sat(theory: str, raw_record: dict[str, Any]) -> bool | None:
    """Derive boolean SAT polarity from a MacroDAG unit formal_record."""
    if theory == "critical_path_scheduling":
        val = raw_record.get("sat")
        return val if isinstance(val, bool) else None
    if theory == "step_precedence":
        val = raw_record.get("is_dag")
        return val if isinstance(val, bool) else None
    return (
        raw_record.get("sat_certificate") is not None
        and raw_record.get("unsat_certificate") is None
    )


def _validate_unit_n_and_sat(
    unit_id: str,
    theory: str,
    spec: dict[str, Any],
    raw_record: dict[str, Any] | None,
) -> None:
    """Validate optional 'n' and 'sat' fields on a MacroDAG unit spec."""
    if theory in _UNIT_COUNT_KEYS and "n" in spec and spec["n"] is not None:
        items_key, delta = _UNIT_COUNT_KEYS[theory]
        items = spec.get(items_key)
        if not isinstance(items, (list, tuple)):
            raise ValueError(
                f"unit {unit_id!r}: '{items_key}' must be a list or tuple when 'n' is set"
            )
        if theory == "pair_exclusion" and len(items) < 2:
            raise ValueError(
                f"unit {unit_id!r}: 'objects' must contain at least 2 entries, got {len(items)}"
            )
        n_val = spec["n"]
        if not _is_strict_int(n_val, minimum=1):
            raise ValueError(
                f"unit {unit_id!r}: metadata 'n' must be a positive integer (bool excluded), got {n_val!r}"
            )
        expected_n = len(items) + delta
        if n_val != expected_n:
            raise ValueError(
                f"unit {unit_id!r}: metadata 'n' ({n_val}) does not match expected {expected_n} for '{items_key}'"
            )

    if "sat" not in spec:
        return
    sat_val = spec["sat"]
    if theory == "pair_exclusion":
        if sat_val is not None and not isinstance(sat_val, bool):
            raise ValueError(
                f"unit {unit_id!r}: 'sat' must be a bool or None, got {sat_val!r}"
            )
    elif not isinstance(sat_val, bool):
        raise ValueError(f"unit {unit_id!r}: 'sat' must be a bool, got {sat_val!r}")
    if raw_record is not None and sat_val is not None:
        record_sat = _derive_record_sat(theory, raw_record)
        if isinstance(record_sat, bool) and sat_val is not record_sat:
            raise ValueError(
                f"unit {unit_id!r}: stored sat={sat_val!r} disagrees with formal_record sat={record_sat!r}"
            )


def _validate_pair_exclusion_predation(
    unit_id: str,
    predation: object,
    obj_set: set[Any],
    escort: Any,
) -> None:
    """Validate predation list elements exclude escort, unknowns, and self-loops."""
    if not isinstance(predation, (list, tuple)):
        raise ValueError(
            f"unit {unit_id!r}: 'predation' must be a list or tuple, got {type(predation).__name__}"
        )
    for i, pair in enumerate(predation):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(
                f"unit {unit_id!r}: predation pair at index {i} must be a 2-element sequence, got {pair!r}"
            )
        u, v = pair
        try:
            u_in = u in obj_set
            v_in = v in obj_set
        except TypeError as err:
            raise ValueError(
                f"unit {unit_id!r}: predation endpoints must be hashable: {pair!r}"
            ) from err
        if not u_in or not v_in:
            raise ValueError(
                f"unit {unit_id!r}: predation pair ({u!r}, {v!r}) references unknown object"
            )
        if u == escort or v == escort:
            raise ValueError(
                f"unit {unit_id!r}: predation pair ({u!r}, {v!r}) must not include escort {escort!r}"
            )
        if u == v:
            raise ValueError(
                f"unit {unit_id!r}: predation pair ({u!r}, {v!r}) cannot be a self-loop"
            )


def _prepare_pair_exclusion_graph(
    unit_id: str,
    spec: dict[str, Any],
) -> tuple[nx.Graph, int, bool]:
    """Validate structural prerequisites and return (graph, tau, is_standard)."""
    objects = spec.get("objects")
    if not isinstance(objects, (list, tuple)) or len(objects) < 2:
        raise ValueError(
            f"unit {unit_id!r}: 'objects' must be a sequence with at least 2 entries"
        )
    try:
        obj_set = set(objects)
    except TypeError as err:
        raise ValueError(
            f"unit {unit_id!r}: 'objects' contains unhashable element: {err}"
        ) from err
    if len(obj_set) != len(objects):
        raise ValueError(f"unit {unit_id!r}: duplicate entries found in 'objects'")
    if "escort" not in spec:
        raise ValueError(f"unit {unit_id!r}: missing 'escort'")
    try:
        escort_in = spec["escort"] in obj_set
    except TypeError as err:
        raise ValueError(f"unit {unit_id!r}: 'escort' must be hashable: {err}") from err
    if not escort_in:
        raise ValueError(f"unit {unit_id!r}: escort {spec['escort']!r} not in 'objects'")

    start_banks: set[str] = set()
    goal_banks: set[str] = set()
    for field_name, target_set in (("start", start_banks), ("goal", goal_banks)):
        mapping = spec.get(field_name)
        if not isinstance(mapping, dict) or set(mapping.keys()) != obj_set:
            raise ValueError(
                f"unit {unit_id!r}: '{field_name}' must be a dict covering all 'objects'"
            )
        for obj, bank in mapping.items():
            if not isinstance(bank, str) or bank not in ("L", "R"):
                raise ValueError(
                    f"unit {unit_id!r}: '{field_name}' location for {obj!r} must be 'L' or 'R', got {bank!r}"
                )
            target_set.add(bank)

    if spec["start"] == spec["goal"]:
        raise ValueError(f"unit {unit_id!r}: 'start' and 'goal' states must differ")

    _validate_pair_exclusion_predation(unit_id, spec.get("predation"), obj_set, spec["escort"])
    try:
        graph = build_predation_graph(spec)
        if not nx.is_bipartite(graph):
            raise ValueError("Predation graph is not bipartite; tau is undefined.")
        tau = compute_tau(graph)
    except (KeyError, TypeError, ValueError) as err:
        raise ValueError(
            f"unit {unit_id!r}: invalid pair_exclusion predation graph: {err}"
        ) from err
    is_standard = (start_banks == {"L"} and goal_banks == {"R"}) or (
        start_banks == {"R"} and goal_banks == {"L"}
    )
    return graph, tau, is_standard


def _check_pair_exclusion_standard_metadata(
    unit_id: str,
    spec: dict[str, Any],
    graph: nx.Graph,
    tau: int,
    record_sat: bool | None,
    *,
    has_alcuin: bool,
    has_solvable: bool,
    has_regime: bool,
) -> None:
    """Validate alcuin, solvable_at_tau, and regime for standard-boundary tau >= 1 units."""
    cap = spec.get("capacity")
    cap_int = cap if _is_strict_int(cap, minimum=0) else None
    deadlocked = is_alcuin_deadlocked(spec["predation"], tau)
    expected_alcuin = tau + 1 if deadlocked else tau
    expected_solvable = not deadlocked
    if has_alcuin and spec["alcuin"] != expected_alcuin:
        raise ValueError(
            f"unit {unit_id!r}: stored alcuin={spec['alcuin']} != expected {expected_alcuin}"
        )
    if has_solvable and spec["solvable_at_tau"] is not expected_solvable:
        raise ValueError(
            f"unit {unit_id!r}: stored solvable_at_tau={spec['solvable_at_tau']} != expected {expected_solvable}"
        )
    if not has_regime:
        return
    split_cap = min_split_capacity(graph)
    if record_sat is True and cap_int is not None:
        expected_regime = "split" if split_cap <= cap_int else "shuttle"
        if spec["regime"] != expected_regime:
            raise ValueError(
                f"unit {unit_id!r}: stored regime={spec['regime']!r} != expected {expected_regime!r}"
            )
    elif record_sat is False:
        expected_regime = (
            "split" if split_cap <= tau else ("unsolvable" if deadlocked else "shuttle")
        )
        if spec["regime"] != expected_regime:
            raise ValueError(
                f"unit {unit_id!r}: stored regime={spec['regime']!r} != expected {expected_regime!r}"
            )
    elif cap_int is not None:
        if cap_int < tau:
            expected_regime = (
                "split" if split_cap <= tau else ("unsolvable" if deadlocked else "shuttle")
            )
        elif cap_int == tau and deadlocked:
            expected_regime = "split" if split_cap <= tau else "unsolvable"
        else:
            expected_regime = "split" if split_cap <= cap_int else "shuttle"
        if spec["regime"] != expected_regime:
            raise ValueError(
                f"unit {unit_id!r}: stored regime={spec['regime']!r} != expected {expected_regime!r}"
            )
    elif record_sat is True and spec["regime"] == "unsolvable":
        raise ValueError(
            f"unit {unit_id!r}: stored regime='unsolvable' on SAT unit"
        )
    elif not deadlocked and spec["regime"] == "unsolvable":
        raise ValueError(
            f"unit {unit_id!r}: stored regime='unsolvable' on non-deadlocked graph"
        )


def _check_pair_exclusion_non_standard_metadata(
    unit_id: str,
    spec: dict[str, Any],
    tau: int,
    record_sat: bool | None,
    *,
    has_alcuin: bool,
    has_solvable: bool,
    has_regime: bool,
) -> None:
    """Validate alcuin, solvable_at_tau, and regime for non-standard-boundary tau >= 1 units."""
    if has_alcuin and has_solvable and spec["solvable_at_tau"] is not (spec["alcuin"] <= tau):
        raise ValueError(
            f"unit {unit_id!r}: stored solvable_at_tau={spec['solvable_at_tau']} conflicts with alcuin={spec['alcuin']}"
        )
    if has_regime and record_sat is True and spec["regime"] == "unsolvable":
        raise ValueError(
            f"unit {unit_id!r}: stored regime='unsolvable' on SAT unit"
        )
    cap = spec.get("capacity")
    if record_sat is None or not _is_strict_int(cap, minimum=0):
        return
    if has_alcuin:
        if record_sat and spec["alcuin"] > cap:
            raise ValueError(
                f"unit {unit_id!r}: stored alcuin={spec['alcuin']} > capacity={cap} on SAT unit"
            )
        if not record_sat and spec["alcuin"] <= cap:
            raise ValueError(
                f"unit {unit_id!r}: stored alcuin={spec['alcuin']} <= capacity={cap} on UNSAT unit"
            )
    if has_solvable:
        if record_sat and cap <= tau and spec["solvable_at_tau"] is not True:
            raise ValueError(
                f"unit {unit_id!r}: stored solvable_at_tau must be True when SAT at capacity={cap} <= tau={tau}"
            )
        if not record_sat and cap >= tau and spec["solvable_at_tau"] is not False:
            raise ValueError(
                f"unit {unit_id!r}: stored solvable_at_tau must be False when UNSAT at capacity={cap} >= tau={tau}"
            )


def _check_pair_exclusion_zero_tau_metadata(
    unit_id: str,
    spec: dict[str, Any],
    graph: nx.Graph,
    record_sat: bool | None,
    *,
    is_standard: bool,
    has_alcuin: bool,
    has_solvable: bool,
    has_regime: bool,
) -> None:
    """Validate alcuin, solvable_at_tau, and regime for tau == 0 pair_exclusion units."""
    cap = spec.get("capacity")
    if has_alcuin and spec["alcuin"] != 1:
        raise ValueError(
            f"unit {unit_id!r}: stored alcuin={spec['alcuin']} != expected 1"
        )
    if has_solvable and spec["solvable_at_tau"] is not True:
        raise ValueError(
            f"unit {unit_id!r}: stored solvable_at_tau={spec['solvable_at_tau']} != expected True"
        )
    if not has_regime:
        return
    if spec["regime"] == "unsolvable":
        raise ValueError(
            f"unit {unit_id!r}: metadata 'regime' cannot be 'unsolvable' when tau == 0"
        )
    if is_standard:
        cap_eval = (
            cap
            if (record_sat is not False and _is_strict_int(cap, minimum=1))
            else 1
        )
        expected_regime = "split" if min_split_capacity(graph) <= cap_eval else "shuttle"
        if spec["regime"] != expected_regime:
            raise ValueError(
                f"unit {unit_id!r}: stored regime={spec['regime']!r} != expected {expected_regime!r}"
            )


def _validate_pair_exclusion_unit_metadata(
    unit_id: str,
    spec: dict[str, Any],
    raw_record: dict[str, Any] | None,
) -> None:
    """Validate optional N, alcuin, solvable_at_tau, and regime on a pair_exclusion unit."""
    if "N" in spec and spec["N"] is not None:
        total_val = spec["N"]
        if not _is_strict_int(total_val, minimum=2):
            raise ValueError(
                f"unit {unit_id!r}: metadata 'N' must be an integer >= 2 (bool excluded), got {total_val!r}"
            )
        objects = spec.get("objects")
        if not isinstance(objects, (list, tuple)):
            raise ValueError(
                f"unit {unit_id!r}: 'objects' must be a list or tuple when 'N' is set"
            )
        if total_val != len(objects):
            raise ValueError(
                f"unit {unit_id!r}: metadata 'N' ({total_val}) does not match len(objects) ({len(objects)})"
            )

    has_alcuin = "alcuin" in spec and spec["alcuin"] is not None
    if has_alcuin and not _is_strict_int(spec["alcuin"], minimum=1):
        raise ValueError(
            f"unit {unit_id!r}: metadata 'alcuin' must be an integer >= 1 (bool excluded), got {spec['alcuin']!r}"
        )
    has_solvable = "solvable_at_tau" in spec and spec["solvable_at_tau"] is not None
    if has_solvable and not isinstance(spec["solvable_at_tau"], bool):
        raise ValueError(
            f"unit {unit_id!r}: metadata 'solvable_at_tau' must be a bool, got {spec['solvable_at_tau']!r}"
        )
    has_regime = "regime" in spec and spec["regime"] is not None
    if has_regime:
        regime_val = spec["regime"]
        if not isinstance(regime_val, str) or regime_val not in ("split", "shuttle", "unsolvable"):
            raise ValueError(
                f"unit {unit_id!r}: metadata 'regime' must be one of ('split', 'shuttle', 'unsolvable'), got {regime_val!r}"
            )
    if (
        isinstance(spec.get("start"), dict)
        and isinstance(spec.get("goal"), dict)
        and spec["start"] == spec["goal"]
    ):
        raise ValueError(f"unit {unit_id!r}: 'start' and 'goal' states must differ")
    if not (has_alcuin or has_solvable or has_regime):
        return

    graph, tau, is_standard = _prepare_pair_exclusion_graph(unit_id, spec)
    record_sat = _derive_record_sat("pair_exclusion", raw_record) if raw_record is not None else None
    if tau == 0:
        _check_pair_exclusion_zero_tau_metadata(
            unit_id,
            spec,
            graph,
            record_sat,
            is_standard=is_standard,
            has_alcuin=has_alcuin,
            has_solvable=has_solvable,
            has_regime=has_regime,
        )
        return

    if is_standard:
        _check_pair_exclusion_standard_metadata(
            unit_id,
            spec,
            graph,
            tau,
            record_sat,
            has_alcuin=has_alcuin,
            has_solvable=has_solvable,
            has_regime=has_regime,
        )
        return

    _check_pair_exclusion_non_standard_metadata(
        unit_id,
        spec,
        tau,
        record_sat,
        has_alcuin=has_alcuin,
        has_solvable=has_solvable,
        has_regime=has_regime,
    )


def _validate_temporal_clause_logic_unit_metadata(
    unit_id: str,
    spec: dict[str, Any],
) -> None:
    """Validate horizon bounds on a temporal_clause_logic unit spec."""
    if "horizon" not in spec:
        return
    horizon = spec["horizon"]
    if not _is_strict_int(horizon, minimum=1) or horizon > MAX_TEMPORAL_HORIZON:
        raise ValueError(
            f"unit {unit_id!r}: 'horizon' must be an int in 1..{MAX_TEMPORAL_HORIZON} "
            f"(bool excluded), got {horizon!r}"
        )


def _validate_temporal_clause_logic_record_against_horizon(
    unit_id: str,
    horizon: int,
    record: TemporalClauseLogicUnitResult,
) -> None:
    """Validate a coerced TemporalClauseLogicUnitResult against the unit spec horizon."""
    expected_len = horizon + 1
    if record.Model is not None:
        for prop, vals in record.Model.items():
            if len(vals) != expected_len:
                raise ValueError(
                    f"unit {unit_id!r}: Model[{prop!r}] length {len(vals)} "
                    f"does not match horizon + 1 ({expected_len})"
                )
    if record.sat_certificate is not None:
        for prop, vals in record.sat_certificate.assignment.items():
            if len(vals) != expected_len:
                raise ValueError(
                    f"unit {unit_id!r}: sat_certificate.assignment[{prop!r}] length {len(vals)} "
                    f"does not match horizon + 1 ({expected_len})"
                )
    if record.contradiction_step is not None and record.contradiction_step > horizon:
        raise ValueError(
            f"unit {unit_id!r}: contradiction_step {record.contradiction_step} "
            f"exceeds horizon ({horizon})"
        )
    if record.contradiction_scc is not None:
        for idx, lit in enumerate(record.contradiction_scc):
            if lit.step > horizon:
                raise ValueError(
                    f"unit {unit_id!r}: contradiction_scc[{idx}].step {lit.step} "
                    f"exceeds horizon ({horizon})"
                )
    if record.unsat_certificate is not None:
        if record.unsat_certificate.step > horizon:
            raise ValueError(
                f"unit {unit_id!r}: unsat_certificate.step {record.unsat_certificate.step} "
                f"exceeds horizon ({horizon})"
            )
        for idx, lit in enumerate(record.unsat_certificate.scc):
            if lit.step > horizon:
                raise ValueError(
                    f"unit {unit_id!r}: unsat_certificate.scc[{idx}].step {lit.step} "
                    f"exceeds horizon ({horizon})"
                )


def _validate_unit_spec_metadata(
    unit_id: str,
    theory: str,
    spec: dict[str, Any],
    raw_record: dict[str, Any] | None = None,
) -> None:
    """Validate optional stored metadata fields on a MacroDAG unit spec."""
    if not isinstance(spec, dict):
        raise ValueError(f"unit {unit_id!r}: unit spec must be a dict")
    _validate_unit_n_and_sat(unit_id, theory, spec, raw_record)
    if theory == "pair_exclusion":
        _validate_pair_exclusion_unit_metadata(unit_id, spec, raw_record)
    if theory == "temporal_clause_logic":
        _validate_temporal_clause_logic_unit_metadata(unit_id, spec)


class MacroDAGEdge(BaseModel):
    """Single directed port binding between two MacroDAG units."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    from_slug: str = Field(
        alias="from",
        min_length=1,
        description="Source port slug, e.g. 'u1:T1.2.Min_solution_steps'.",
    )
    to_slug: str = Field(
        alias="to",
        min_length=1,
        description="Destination port slug, e.g. 'u2:T2.2a.deadline'.",
    )
    scale: StrictInt = Field(
        default=1,
        description="Non-zero integer multiplier applied to the source value before injection.",
    )
    offset: StrictInt = Field(
        default=0,
        description="Integer offset added after scaling.",
    )
    causal_primitive: str | None = Field(
        default=None,
        min_length=1,
        description="Semantic label for the causal relationship, e.g. 'TIME_CONSUMPTION'.",
    )
    from_record_key: str | None = Field(
        default=None,
        description="Optional override for which key in the source formal_record to read.",
    )

    @model_validator(mode="after")
    def _check_nonzero_scale(self) -> MacroDAGEdge:
        if self.scale == 0:
            raise ValueError("edge 'scale' must be non-zero")
        return self


class CertifiedMacroDAGSpec(BaseModel):
    """Post-execution audit model for a MacroDAG spec file.

    Validates each unit's formal_record against its theory's certified model,
    then checks scalar (int/float) and set (ENTITY_SET / ORDERED_SEQUENCE,
    non-empty list[str] with scale=1, offset=0) inject edge linkage, with
    optional supergraph_unit_specs for pre-projection ENTITY_SET targets.
    """

    model_config = ConfigDict(extra="allow")

    format: Literal["macro_dag", "macro_dag_v1"] = "macro_dag"
    sat: StrictBool
    twin_path: str | None = None
    edges: list[MacroDAGEdge] = Field(default_factory=list)
    unit_specs: dict[str, dict[str, Any]]
    formal_records: dict[str, dict[str, Any]]
    supergraph_unit_specs: dict[str, dict[str, Any]] | None = None
    curriculum_metadata: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _validate_records_and_ports(self) -> CertifiedMacroDAGSpec:
        self._pass1_theory_dispatch()
        self._pass2_port_linkage()
        self._pass3_supergraph_projection()
        return self

    def _validate_unit_specs_ids(self) -> dict[str, str]:
        instance_registry: dict[str, str] = {}
        seen_spec_ids: dict[str, str] = {}
        for unit_id in self.unit_specs:
            parsed = validate_unit_id(unit_id, instance_registry)
            u_id = parsed["id"]
            if u_id in seen_spec_ids:
                raise ValueError(
                    f"Duplicate unit instance u{u_id} in unit_specs: "
                    f"{seen_spec_ids[u_id]!r} and {unit_id!r}"
                )
            seen_spec_ids[u_id] = unit_id
        return instance_registry

    def _pass1_theory_dispatch(self) -> None:
        unit_keys = set(self.unit_specs)
        record_keys = set(self.formal_records)
        if unit_keys != record_keys:
            raise ValueError(
                f"unit_specs and formal_records key mismatch: "
                f"missing_records={sorted(unit_keys - record_keys)}, "
                f"extra_records={sorted(record_keys - unit_keys)}"
            )
        self._validate_unit_specs_ids()

        for unit_id, raw_record in self.formal_records.items():
            spec = self.unit_specs.get(unit_id, {})
            theory = spec.get("theory")
            if theory is None:
                raise ValueError(f"unit {unit_id!r}: missing 'theory' in unit_specs")
            if not isinstance(theory, str):
                raise ValueError(
                    f"unit {unit_id!r}: 'theory' must be a string, got {type(theory).__name__}"
                )

            if theory in _MERGED_MODELS:
                _validate_unit_spec_metadata(unit_id, theory, spec, raw_record=raw_record)
                merged = {**spec, **raw_record}
                _MERGED_MODELS[theory].model_validate(merged)
            elif theory in _RECORD_ONLY_MODELS:
                _validate_unit_spec_metadata(unit_id, theory, spec, raw_record=raw_record)
                validated_record = _RECORD_ONLY_MODELS[theory].model_validate(raw_record)
                if (
                    isinstance(validated_record, TemporalClauseLogicUnitResult)
                    and "horizon" in spec
                ):
                    _validate_temporal_clause_logic_record_against_horizon(
                        unit_id, spec["horizon"], validated_record
                    )
            else:
                raise ValueError(
                    f"unit {unit_id!r}: theory {theory!r} has no registered certified model"
                )

    @staticmethod
    def _check_scalar_materialization(
        dst_uid: str,
        to_port: str,
        to_type: type,
        expected: int | float,
        materialized: Any,
    ) -> None:
        invalid = (
            isinstance(materialized, bool)
            or not isinstance(materialized, (int, float))
            or not math.isfinite(materialized)
        )
        if not invalid:
            if to_type is int:
                invalid = not (isinstance(materialized, int) and materialized == expected)
            else:
                invalid = not math.isclose(
                    float(materialized), float(expected), rel_tol=0.0, abs_tol=1e-9
                )
        if invalid:
            raise ValueError(
                f"scalar materialization mismatch for {dst_uid!r}.{to_port}: "
                f"expected {expected!r}, got {materialized!r}"
            )

    @staticmethod
    def _validate_set_edge_linkage(
        edge: MacroDAGEdge,
        unit_id: str,
        frk: str,
        value: Any,
        to_dim: Dimension | None,
    ) -> None:
        if not isinstance(value, list) or len(value) == 0 or not all(
            isinstance(x, str) and bool(x) for x in value
        ):
            raise ValueError(
                f"edge from={edge.from_slug!r}: expected non-empty list[str] at "
                f"formal_records[{unit_id!r}][{frk!r}], got {value!r}"
            )
        if to_dim == Dimension.ENTITY_SET and (edge.scale != 1 or edge.offset != 0):
            raise ValueError(
                f"edge from={edge.from_slug!r} to={edge.to_slug!r}: ENTITY_SET edge "
                f"requires scale=1 and offset=0, got scale={edge.scale}, offset={edge.offset}"
            )

    def _pass2_port_linkage(self) -> None:
        instance_registry = self._validate_unit_specs_ids()
        edge_registry = validate_inline_edge_list(
            [e.model_dump(by_alias=True, exclude_none=True) for e in self.edges]
        )
        for u_id, bare_type in edge_registry.items():
            if u_id in instance_registry and instance_registry[u_id] != bare_type:
                raise ConflictingTypeError(
                    f"Conflicting type for instance u{u_id}: "
                    f"unit_specs has '{instance_registry[u_id]}', "
                    f"edges have '{bare_type}'"
                )

        for edge in self.edges:
            from_slug = edge.from_slug
            unit_id = _unit_id_from_slug(from_slug)
            port_name = _port_from_slug(from_slug)
            if port_name is None:
                continue

            bare_type = _bare_type_from_unit_id(unit_id)
            port_entry = (
                INTERLOCK_REGISTRY.get(bare_type, {})
                .get("ports_out", {})
                .get(port_name, {})
            )
            port_type = port_entry.get("type")
            from_dim = port_entry.get("dim")

            to_port = _port_from_slug(edge.to_slug)
            to_dim = None
            to_type = None
            dst_uid = _unit_id_from_slug(edge.to_slug)
            if to_port is not None:
                to_bare = _bare_type_from_unit_id(dst_uid)
                to_entry = (
                    INTERLOCK_REGISTRY.get(to_bare, {})
                    .get("ports_in", {})
                    .get(to_port, {})
                )
                to_dim = to_entry.get("dim")
                to_type = to_entry.get("type")

            # Resolve formal_record_key: per-edge override > registry entry > port name fallback
            frk: str = (
                edge.from_record_key
                or port_entry.get("formal_record_key")
                or port_name
            )
            record = self.formal_records.get(unit_id, {})
            value = record.get(frk)

            if from_dim in (Dimension.ENTITY_SET, Dimension.ORDERED_SEQUENCE):
                self._validate_set_edge_linkage(edge, unit_id, frk, value, to_dim)
                continue

            if port_type not in (int, float):
                continue

            if port_type is int and (not isinstance(value, int) or isinstance(value, bool)):
                raise ValueError(
                    f"edge from={from_slug!r}: expected non-null integer at "
                    f"formal_records[{unit_id!r}][{frk!r}], got {value!r}"
                )
            if port_type is float and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(
                    f"edge from={from_slug!r}: expected finite numeric value at "
                    f"formal_records[{unit_id!r}][{frk!r}], got {value!r}"
                )

            if to_port is not None and to_dim != Dimension.ENTITY_SET:
                if dst_uid not in self.unit_specs:
                    raise ValueError(
                        f"edge to={edge.to_slug!r}: destination unit {dst_uid!r} "
                        f"missing from unit_specs"
                    )
                if to_type in (int, float):
                    if isinstance(value, bool) or not isinstance(value, (int, float)):
                        raise ValueError(
                            f"edge from={from_slug!r}: expected numeric value at "
                            f"formal_records[{unit_id!r}][{frk!r}], got {value!r}"
                        )
                    expected = edge.scale * value + edge.offset
                    materialized = self.unit_specs[dst_uid].get(to_port)
                    self._check_scalar_materialization(
                        dst_uid, to_port, to_type, expected, materialized
                    )

    @staticmethod
    def _build_contract(
        edge: MacroDAGEdge,
    ) -> tuple[str, str, Dimension | None, InjectContract | None]:
        src_uid = _unit_id_from_slug(edge.from_slug)
        src_port = _port_from_slug(edge.from_slug)
        dst_uid = _unit_id_from_slug(edge.to_slug)
        dst_port = _port_from_slug(edge.to_slug)
        if src_port is None or dst_port is None:
            return src_uid, dst_uid, None, None

        src_bare = _bare_type_from_unit_id(src_uid)
        port_entry = (
            INTERLOCK_REGISTRY.get(src_bare, {})
            .get("ports_out", {})
            .get(src_port, {})
        )
        dst_bare = _bare_type_from_unit_id(dst_uid)
        to_dim_raw = (
            INTERLOCK_REGISTRY.get(dst_bare, {})
            .get("ports_in", {})
            .get(dst_port, {})
            .get("dim")
        )
        to_dim = to_dim_raw if isinstance(to_dim_raw, Dimension) else None
        frk: str = (
            edge.from_record_key
            or port_entry.get("formal_record_key")
            or src_port
        )
        contract = InjectContract(
            from_port=edge.from_slug,
            to_port=edge.to_slug,
            scale=edge.scale,
            offset=edge.offset,
            causal_primitive=edge.causal_primitive or "",
            from_record_key=frk,
            to_dim=to_dim,
        )
        return src_uid, dst_uid, to_dim, contract

    def _partition_edge_contracts(
        self,
    ) -> tuple[
        dict[str, list[tuple[str, InjectContract]]],
        dict[str, list[tuple[str, InjectContract]]],
    ]:
        entity_set_by_dst: dict[str, list[tuple[str, InjectContract]]] = {}
        scalar_by_dst: dict[str, list[tuple[str, InjectContract]]] = {}
        for edge in self.edges:
            src_uid, dst_uid, to_dim, contract = self._build_contract(edge)
            if contract is None:
                continue
            bucket = (
                entity_set_by_dst
                if to_dim == Dimension.ENTITY_SET
                else scalar_by_dst
            )
            bucket.setdefault(dst_uid, []).append((src_uid, contract))
        return entity_set_by_dst, scalar_by_dst

    def _pass3_supergraph_projection(self) -> None:
        entity_set_by_dst, scalar_by_dst = self._partition_edge_contracts()
        if not entity_set_by_dst:
            if self.supergraph_unit_specs is not None:
                raise ValueError(
                    "supergraph_unit_specs is only permitted when ENTITY_SET edges are present"
                )
            return
        if self.supergraph_unit_specs is None:
            raise ValueError(
                f"ENTITY_SET target(s) {sorted(entity_set_by_dst)} require 'supergraph_unit_specs'"
            )

        missing = set(entity_set_by_dst) - set(self.supergraph_unit_specs)
        if missing:
            raise ValueError(
                f"supergraph_unit_specs missing ENTITY_SET target(s): {sorted(missing)}"
            )
        extra = set(self.supergraph_unit_specs) - set(entity_set_by_dst)
        if extra:
            raise ValueError(
                f"supergraph_unit_specs contains non-ENTITY_SET unit(s): {sorted(extra)}"
            )

        for dst_uid in sorted(entity_set_by_dst):
            if dst_uid not in self.unit_specs:
                raise ValueError(
                    f"supergraph_unit_specs target {dst_uid!r} missing from unit_specs"
                )
            sup_spec = self.supergraph_unit_specs[dst_uid]
            if not isinstance(sup_spec, dict):
                raise ValueError(
                    f"supergraph_unit_specs[{dst_uid!r}] must be a dict"
                )
            if sup_spec.get("theory") != self.unit_specs[dst_uid].get("theory"):
                raise ValueError(
                    f"supergraph_unit_specs[{dst_uid!r}] theory mismatch against unit_specs"
                )
            _validate_unit_spec_metadata(
                dst_uid, str(sup_spec.get("theory")), sup_spec, raw_record=None
            )

            projected = copy.deepcopy(sup_spec)
            for src_uid, contract in entity_set_by_dst[dst_uid] + scalar_by_dst.get(
                dst_uid, []
            ):
                if src_uid not in self.formal_records:
                    raise ValueError(
                        f"formal_records missing source unit {src_uid!r} for {dst_uid!r}"
                    )
                try:
                    projected = inject(self.formal_records[src_uid], contract, projected)
                except (KeyError, TypeError) as exc:
                    raise ValueError(
                        f"supergraph projection failed for {dst_uid!r}: {exc}"
                    ) from exc

            if projected != self.unit_specs[dst_uid]:
                raise ValueError(
                    f"supergraph_unit_specs[{dst_uid!r}] projection mismatch against unit_specs[{dst_uid!r}]"
                )


if __name__ == "__main__":
    import argparse
    import json
    import sys
    from pathlib import Path

    parser = argparse.ArgumentParser(
        description="Generate JSON schema for certified MacroDAG puzzle specs."
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="Write schema directly to schemas/macro_dag/certified_puzzle_spec.json",
    )
    args = parser.parse_args()

    schemas_dir = Path(__file__).parent.parent / "schemas" / "macro_dag"
    out = schemas_dir / "certified_puzzle_spec.json"
    formatted = json.dumps(
        CertifiedMacroDAGSpec.model_json_schema(),
        indent=2,
        ensure_ascii=True,
    )

    if args.write:
        schemas_dir.mkdir(parents=True, exist_ok=True)
        out.write_text(formatted + "\n", encoding="utf-8")
        print(f"Schema written to {out}", file=sys.stderr)
    else:
        print(formatted)
        print(
            "\n# To write to disk: "
            "python3 -m theories.macro_dag_certified --write",
            file=sys.stderr,
        )
