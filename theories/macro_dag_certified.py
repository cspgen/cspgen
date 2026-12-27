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
from typing import Any, Literal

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
from theories.pair_exclusion.spec_models import PairExclusionUnitResult
from theories.parallel_workflow_cover.spec_models import ParallelWorkflowCoverUnitResult
from theories.step_precedence.spec_models import StepPrecedenceUnitResult
from theories.temporal_clause_logic.spec_models import TemporalClauseLogicUnitResult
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

            if theory in _MERGED_MODELS:
                merged = {**spec, **raw_record}
                _MERGED_MODELS[theory].model_validate(merged)
            elif theory in _RECORD_ONLY_MODELS:
                _RECORD_ONLY_MODELS[theory].model_validate(raw_record)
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
