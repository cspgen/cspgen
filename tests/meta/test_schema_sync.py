"""
Meta-test: exported JSON schemas under schemas/ must match spec_models.py output.

Checks every JSON file under schemas/ against the corresponding Pydantic model's
model_json_schema() output, and guards against untracked schema files or stale
registry entries.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from theories.binary_clause_logic.spec_models import (
    BinaryClauseLogicSpec,
    CertifiedBinaryClauseLogicSpec,
)
from theories.bipartite_vertex_cover.spec_models import (
    BipartiteVertexCoverSpec,
    CertifiedBipartiteVertexCoverSpec,
)
from theories.critical_path_scheduling.spec_models import (
    CertifiedCriticalPathSchedulingSpec,
    CriticalPathSchedulingSpec,
)
from theories.macro_dag_certified import CertifiedMacroDAGSpec
from theories.pair_exclusion.spec_models import (
    CertifiedPuzzleSpec,
    PairExclusionSpec,
)
from theories.parallel_workflow_cover.spec_models import (
    CertifiedParallelWorkflowCoverSpec,
    ParallelWorkflowCoverSpec,
)
from theories.step_precedence.spec_models import (
    CertifiedStepPrecedenceSpec,
    StepPrecedenceSpec,
)
from theories.temporal_clause_logic.spec_models import (
    CertifiedTemporalClauseLogicSpec,
    TemporalClauseLogicSpec,
)
from theories.weighted_exclusion.spec_models import (
    CertifiedWeightedExclusionSpec,
    WeightedExclusionSpec,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCHEMAS_DIR = _REPO_ROOT / "schemas"

_SCHEMA_MODELS: dict[str, tuple[type[BaseModel], str]] = {
    "binary_clause_logic/binary_clause_logic_spec.json": (
        BinaryClauseLogicSpec,
        "python3 -m theories.binary_clause_logic.spec_models authoring --write",
    ),
    "binary_clause_logic/certified_puzzle_spec.json": (
        CertifiedBinaryClauseLogicSpec,
        "python3 -m theories.binary_clause_logic.spec_models certified --write",
    ),
    "bipartite_vertex_cover/bipartite_vertex_cover_spec.json": (
        BipartiteVertexCoverSpec,
        "python3 -m theories.bipartite_vertex_cover.spec_models authoring --write",
    ),
    "bipartite_vertex_cover/certified_puzzle_spec.json": (
        CertifiedBipartiteVertexCoverSpec,
        "python3 -m theories.bipartite_vertex_cover.spec_models certified --write",
    ),
    "critical_path_scheduling/critical_path_scheduling_spec.json": (
        CriticalPathSchedulingSpec,
        "python3 -m theories.critical_path_scheduling.spec_models authoring --write",
    ),
    "critical_path_scheduling/certified_puzzle_spec.json": (
        CertifiedCriticalPathSchedulingSpec,
        "python3 -m theories.critical_path_scheduling.spec_models certified --write",
    ),
    "macro_dag/certified_puzzle_spec.json": (
        CertifiedMacroDAGSpec,
        "python3 -m theories.macro_dag_certified --write",
    ),
    "pair_exclusion/pair_exclusion_spec.json": (
        PairExclusionSpec,
        "python3 -m theories.pair_exclusion.spec_models authoring --write",
    ),
    "pair_exclusion/certified_puzzle_spec.json": (
        CertifiedPuzzleSpec,
        "python3 -m theories.pair_exclusion.spec_models certified --write",
    ),
    "parallel_workflow_cover/parallel_workflow_cover_spec.json": (
        ParallelWorkflowCoverSpec,
        "python3 -m theories.parallel_workflow_cover.spec_models authoring --write",
    ),
    "parallel_workflow_cover/certified_puzzle_spec.json": (
        CertifiedParallelWorkflowCoverSpec,
        "python3 -m theories.parallel_workflow_cover.spec_models certified --write",
    ),
    "step_precedence/step_precedence_spec.json": (
        StepPrecedenceSpec,
        "python3 -m theories.step_precedence.spec_models authoring --write",
    ),
    "step_precedence/certified_puzzle_spec.json": (
        CertifiedStepPrecedenceSpec,
        "python3 -m theories.step_precedence.spec_models certified --write",
    ),
    "temporal_clause_logic/temporal_clause_logic_spec.json": (
        TemporalClauseLogicSpec,
        "python3 -m theories.temporal_clause_logic.spec_models authoring --write",
    ),
    "temporal_clause_logic/certified_puzzle_spec.json": (
        CertifiedTemporalClauseLogicSpec,
        "python3 -m theories.temporal_clause_logic.spec_models certified --write",
    ),
    "weighted_exclusion/weighted_exclusion_spec.json": (
        WeightedExclusionSpec,
        "python3 -m theories.weighted_exclusion.spec_models authoring --write",
    ),
    "weighted_exclusion/certified_puzzle_spec.json": (
        CertifiedWeightedExclusionSpec,
        "python3 -m theories.weighted_exclusion.spec_models certified --write",
    ),
}


def _discover_schema_paths() -> list[str]:
    return sorted(
        p.relative_to(_SCHEMAS_DIR).as_posix()
        for p in _SCHEMAS_DIR.rglob("*.json")
    )


def _schema_diff_summary(
    expected: dict[str, Any], actual: dict[str, Any]
) -> str:
    exp_props = set(expected.get("properties", {}))
    act_props = set(actual.get("properties", {}))
    parts: list[str] = []
    if exp_props != act_props:
        missing = sorted(exp_props - act_props)
        extra = sorted(act_props - exp_props)
        if missing:
            parts.append(f"missing properties: {missing}")
        if extra:
            parts.append(f"extra properties: {extra}")
    exp_req = expected.get("required", [])
    act_req = actual.get("required", [])
    if exp_req != act_req:
        parts.append(f"required mismatch: expected {exp_req}, got {act_req}")
    if not parts:
        exp_keys = sorted(set(expected) | set(actual))
        changed = [k for k in exp_keys if expected.get(k) != actual.get(k)]
        parts.append(f"changed top-level keys: {changed}")
    return "; ".join(parts)


def test_schema_registry_covers_all_exported_files() -> None:
    """Every JSON file under schemas/ must be mapped (and vice versa)."""
    discovered = set(_discover_schema_paths())
    assert discovered, f"No schema files discovered under {_SCHEMAS_DIR}"
    mapped = set(_SCHEMA_MODELS.keys())
    assert discovered == mapped, (
        "Schema sync registry drift:\n"
        f"  unmapped files: {sorted(discovered - mapped)}\n"
        f"  missing files:  {sorted(mapped - discovered)}"
    )


@pytest.mark.parametrize(
    "rel_path",
    sorted(_SCHEMA_MODELS.keys()),
)
def test_exported_schema_matches_model(rel_path: str) -> None:
    """Exported JSON schema must equal model_json_schema() for its Pydantic model."""
    model_cls, regen_cmd = _SCHEMA_MODELS[rel_path]
    schema_path = _SCHEMAS_DIR / rel_path
    actual = json.loads(schema_path.read_text(encoding="utf-8"))
    expected = model_cls.model_json_schema()
    assert actual == expected, (
        f"schemas/{rel_path} is out of sync with {model_cls.__name__} "
        f"({_schema_diff_summary(expected, actual)}). "
        f"Regenerate with: {regen_cmd}"
    )
