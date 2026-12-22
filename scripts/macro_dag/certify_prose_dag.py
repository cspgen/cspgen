"""
MacroDAG Template-First Cascade prose certification script.

Composes arbitrary N-unit MacroDAG SAT specs deterministically via
prose.macro_dag_render.render_macro_dag() (L0-L2) with optional L3 adapt()
elevation, then verifies semantic equivalence via greedy extraction and
per-unit equivalence_gate.check().
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from prose import equivalence_gate, prose_checks, prose_to_spec
from prose._optional_llm import LazyLiteLLM, load_dotenv_if_available
from prose._spec_remap import remap_spec_entities
from prose.adapt_invariants import run_pre_extract_invariants
from prose.adapt_prompts import (
    build_macro_dag_adapt_prompt,
    build_semantic_repair_summary,
)
from prose.certify_prose import (
    _PHASE_HANDLED_ERRORS,
    PhaseRecord,
    _atomic_write_json,
    _sha256_prefix,
    _validate_max_adapt_attempts,
)
from prose.llm_endpoint import endpoint_kwargs
from prose.macro_dag_render import (
    build_macro_dag_unit_themes,
    collect_macro_dag_leak_patterns,
    render_macro_dag,
    topological_unit_order,
    validate_macro_dag_spec,
)
from prose.prose_params import (
    L0_PRESET,
    L0_THEMED_PRESET,
    L1_PRESET,
    L2_PRESET,
    L3_PRESET,
)
from theories.base import load_theory
from theories.macro_dag_certified import CertifiedMacroDAGSpec

litellm: Any = LazyLiteLLM("MacroDAG prose certification")

_PROMPTS_DIR = Path(__file__).resolve().parent.parent.parent / "prose" / "prompts" / "macro_dag"
_DEFAULT_OUT_DIR = Path(__file__).resolve().parent.parent.parent / "generated" / "prose_dag"
_LEVEL_TO_PRESET = {0: L0_PRESET, 1: L1_PRESET, 2: L2_PRESET}


@dataclass
class MacroDAGCascadeResult:
    """CascadeResult-compatible certification output for an N-unit MacroDAG spec."""

    certified: bool
    winning_mode: str | None
    output_level: int
    target_level: int
    target_level_met: bool
    degraded: bool
    draft_sha256: str
    attempt_count: int
    total_cascade_attempts: int
    prose_params: dict[str, Any]
    prose: str | None
    extracted_unit_specs: dict[str, Any] | None
    cascade_log: list[PhaseRecord]
    unit_order: list[str]
    causal_primitives: list[str]
    spec: dict[str, Any]
    adapt_model: str | None = None
    extract_model: str | None = None
    phase_count: int = 0

    def to_certificate(
        self,
        spec_path: str | None = None,
        include_extracted_spec: bool = True,
    ) -> dict[str, Any]:
        cert: dict[str, Any] = {
            "schema_version": "1",
            "format": "macro_dag",
            "spec_path": spec_path,
            "adapt_model": self.adapt_model,
            "extract_model": self.extract_model,
            "certified": self.certified,
            "winning_mode": self.winning_mode,
            "output_level": self.output_level,
            "target_level": self.target_level,
            "target_level_met": self.target_level_met,
            "degraded": self.degraded,
            "draft_sha256": self.draft_sha256,
            "attempt_count": self.attempt_count,
            "phase_count": self.phase_count,
            "total_cascade_attempts": self.total_cascade_attempts,
            "unit_order": self.unit_order,
            "causal_primitives": self.causal_primitives,
            "prose_params": self.prose_params,
            "prose": self.prose,
            "cascade_log": [
                {
                    "phase": r.phase,
                    "phase_attempt": r.phase_attempt,
                    "gate_passed": r.gate_passed,
                    "gate_reason": r.gate_reason,
                    "draft_sha256": r.draft_sha256,
                }
                for r in self.cascade_log
            ],
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }
        if include_extracted_spec:
            cert["extracted_unit_specs"] = self.extracted_unit_specs
        return cert

    def to_training_pair(self) -> dict[str, Any]:
        """Return a minimal (spec, prose) pair for training datasets (P8 [prose-cert-loop])."""
        if not self.certified or not self.prose:
            raise ValueError("to_training_pair() requires a certified result with prose.")
        return {
            "format": "macro_dag",
            "level": self.output_level,
            "spec": self.spec,
            "prose": self.prose,
        }

    def to_eval_record(self) -> dict[str, Any]:
        """Return structured pass/fail telemetry for batch evaluation."""
        return {
            "schema_version": "1",
            "format": "macro_dag",
            "certified": self.certified,
            "winning_mode": self.winning_mode,
            "output_level": self.output_level,
            "target_level": self.target_level,
            "target_level_met": self.target_level_met,
            "degraded": self.degraded,
            "draft_sha256": self.draft_sha256,
            "attempt_count": self.attempt_count,
            "phase_count": self.phase_count,
            "total_cascade_attempts": self.total_cascade_attempts,
            "unit_count": len(self.unit_order),
            "error_reasons": [
                r.gate_reason for r in self.cascade_log if not r.gate_passed and r.gate_reason
            ],
        }


def _load_extractor_template() -> str:
    path = _PROMPTS_DIR / "extractor.txt"
    if not path.is_file():
        raise FileNotFoundError(f"Extractor template not found. Expected: {path}")
    return path.read_text(encoding="utf-8")


_UNIT_EXTRACTION_RULES: dict[str, tuple[str, ...]] = {
    "pair_exclusion": (
        '"objects" MUST include the escort alongside all non-escort travelers (["<escort>", "<traveler_1>", ...]).',
        '"escort" must exactly match an entry in "objects".',
        '"start" and "goal" must map EVERY entry in "objects" (including the escort) to "L" or "R" (never "left"/"right"; default all "L" at start and all "R" at goal unless explicitly stated otherwise).',
        '"capacity" is the positive integer max number of non-escort passengers per crossing.',
    ),
    "step_precedence": (
        '"entities" must list all distinct tasks; "dependencies" lists every [before, after] pair.',
    ),
    "critical_path_scheduling": (
        '"entities" must list all distinct tasks; "durations" maps each task to its integer duration; "dependencies" lists [before, after] pairs; "deadline" is the inclusive completion bound.',
    ),
    "bipartite_vertex_cover": (
        '"vertices" lists all distinct vertices; "edges" lists unique [u, v] undirected links; "k" is the non-negative inclusive cover size limit.',
    ),
    "weighted_exclusion": (
        '"entities" lists all items; "weights" maps every entity to its positive number weight; "conflicts" lists [u, v] conflicting pairs; "budget" is the inclusive total weight limit.',
    ),
    "parallel_workflow_cover": (
        '"entities" lists all distinct tasks; "dependencies" lists [before, after] ordering pairs; "workers" is the positive integer number of available workers.',
    ),
    "binary_clause_logic": (
        '"propositions" lists every tracked proposition; each literal has "var" and "negated" (bool).',
    ),
    "temporal_clause_logic": (
        '"horizon" is the positive integer maximum step index T >= 1 over discrete steps 0..T inclusive (e.g., steps 0..2 means horizon=2, NOT 3).',
        'Stepless clauses apply at every step: OMIT the "step" key completely from every literal in that clause (never emit "step": null). Never mix stepped and stepless literals in one clause.',
    ),
}


def _build_unit_instructions(
    validated: CertifiedMacroDAGSpec,
    unit_order: list[str],
) -> str:
    sections: list[str] = []
    for idx, uid in enumerate(unit_order, start=1):
        unit_spec = validated.unit_specs[uid]
        theory_name = str(unit_spec["theory"])
        theory = load_theory(theory_name)
        schema = theory.extractor_schema()
        if not issubclass(schema, BaseModel):
            raise TypeError(
                f"{theory_name}.extractor_schema() must return a BaseModel subclass"
            )
        schema_json = json.dumps(schema.model_json_schema(), indent=2)
        rules = _UNIT_EXTRACTION_RULES.get(theory_name, ())
        rules_block = (
            "Theory-specific extraction rules:\n"
            + "\n".join(f"- {rule}" for rule in rules)
            + "\n"
            if rules
            else ""
        )
        sections.append(
            f"Phase {idx} key {uid!r} (theory {theory_name!r}):\n"
            f"{rules_block}"
            f"JSON schema:\n{schema_json}"
        )
    return "\n\n".join(sections)


def _extract_dag_units(
    prose: str,
    validated: CertifiedMacroDAGSpec,
    unit_order: list[str],
    extract_model: str,
) -> dict[str, Any]:
    template = _load_extractor_template()
    unit_instructions = _build_unit_instructions(validated, unit_order)
    prompt = template.replace("{unit_instructions}", unit_instructions).replace("{prose}", prose)
    resp = litellm.completion(
        model=extract_model,
        temperature=0.0,
        max_tokens=4096,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a constraint extractor. Identify every unit specification "
                    "from the narrative and output ONLY a valid JSON object."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        num_retries=3,
        **endpoint_kwargs(),
    )
    finish = getattr(resp.choices[0], "finish_reason", None) or ""
    if finish in ("length", "max_tokens", "MAX_TOKENS"):
        raise prose_to_spec.TokenBudgetExhaustedError(
            f"extract: finish_reason={finish!r} - token budget exhausted"
        )
    content = resp.choices[0].message.content or ""
    if not content:
        raise ValueError("extract: model returned empty content")
    return prose_to_spec._parse(content)


def adapt_macro_dag(
    l0_draft: str,
    validated: CertifiedMacroDAGSpec,
    unit_order: list[str],
    model: str,
    temperature: float = 0.4,
    repair_summary: str | None = None,
) -> str:
    """Adapt a deterministic MacroDAG L0_THEMED draft into an elevated L3 narrative."""
    del validated
    user_prompt = build_macro_dag_adapt_prompt(
        l0_draft, unit_order, repair_summary=repair_summary
    )
    resp = litellm.completion(
        model=model,
        temperature=temperature,
        max_tokens=4096,
        messages=[
            {
                "role": "system",
                "content": "You are a novelist. Rewrite the multi-phase scene as continuous prose.",
            },
            {"role": "user", "content": user_prompt},
        ],
        **endpoint_kwargs(),
    )
    finish = getattr(resp.choices[0], "finish_reason", None) or ""
    if finish in ("length", "max_tokens", "MAX_TOKENS"):
        raise prose_to_spec.TokenBudgetExhaustedError(
            f"adapt_macro_dag: finish_reason={finish!r} - token budget exhausted"
        )
    content = resp.choices[0].message.content
    if not content:
        raise ValueError("adapt_macro_dag: model returned empty content")
    return content.strip()


def _run_unit_gates(
    validated: CertifiedMacroDAGSpec,
    unit_order: list[str],
    extracted: dict[str, Any],
    *,
    unit_themes: dict[str, dict[str, Any]] | None = None,
    thematic_naming: bool = False,
) -> tuple[bool, str | None]:
    for uid in unit_order:
        if uid not in extracted or not isinstance(extracted[uid], dict):
            return False, f"missing_unit:{uid}"
        orig_spec = validated.unit_specs[uid]
        if thematic_naming and unit_themes:
            name_map = (unit_themes.get(uid) or {}).get("name_map")
            if isinstance(name_map, dict) and name_map:
                orig_spec = remap_spec_entities(orig_spec, name_map)
        theory = load_theory(str(orig_spec["theory"]))
        passed, error_reason = equivalence_gate.check(theory, orig_spec, extracted[uid])
        if not passed:
            return False, f"{uid}:{error_reason}"
    return True, None


def run_macro_dag_template_phase(
    prose: str,
    validated: CertifiedMacroDAGSpec,
    unit_order: list[str],
    leak_patterns: list[tuple[str, str]],
    extract_model: str,
    phase_label: str,
    draft_sha: str,
    cascade_log: list[PhaseRecord],
    *,
    unit_themes: dict[str, dict[str, Any]] | None = None,
    thematic_naming: bool = False,
) -> tuple[bool, dict[str, Any] | None]:
    """Run deterministic prose_checks, greedy extraction, and per-unit equivalence gates."""
    findings = prose_checks.check(prose, constraint_leak_patterns=leak_patterns)
    critical = [f for f in findings if f.severity == "CRITICAL"]
    if critical:
        reason = "; ".join(f.message for f in critical)
        cascade_log.append(
            PhaseRecord(
                phase=phase_label,
                phase_attempt=1,
                gate_passed=False,
                gate_reason=f"prose_check: {reason}",
                draft_sha256=draft_sha,
                llm_call_count=0,
            )
        )
        return False, None

    try:
        extracted = _extract_dag_units(prose, validated, unit_order, extract_model)
    except _PHASE_HANDLED_ERRORS as err:
        cascade_log.append(
            PhaseRecord(
                phase=phase_label,
                phase_attempt=1,
                gate_passed=False,
                gate_reason=f"extract_error: {type(err).__name__}: {err}",
                draft_sha256=draft_sha,
                llm_call_count=1,
            )
        )
        return False, None

    passed, gate_reason = _run_unit_gates(
        validated,
        unit_order,
        extracted,
        unit_themes=unit_themes,
        thematic_naming=thematic_naming,
    )
    cascade_log.append(
        PhaseRecord(
            phase=phase_label,
            phase_attempt=1,
            gate_passed=passed,
            gate_reason=gate_reason,
            draft_sha256=draft_sha,
            llm_call_count=1,
        )
    )
    return passed, extracted if passed else None


def _expected_unit_spec(
    orig_spec: dict[str, Any],
    uid: str,
    unit_themes: dict[str, dict[str, Any]] | None,
    *,
    thematic_naming: bool,
) -> dict[str, Any]:
    if thematic_naming and unit_themes:
        name_map = (unit_themes.get(uid) or {}).get("name_map")
        if isinstance(name_map, dict) and name_map:
            return remap_spec_entities(orig_spec, name_map)
    return orig_spec


def _build_dag_repair_summary(
    validated: CertifiedMacroDAGSpec,
    unit_order: list[str],
    extracted: dict[str, Any],
    unit_themes: dict[str, dict[str, Any]] | None,
) -> str | None:
    sections: list[str] = []
    for uid in unit_order:
        expected_u = _expected_unit_spec(
            validated.unit_specs[uid], uid, unit_themes, thematic_naming=True
        )
        theory_name = str(expected_u["theory"])
        ext_u = extracted.get(uid)
        if not isinstance(ext_u, dict):
            sections.append(f"Unit {uid} ({theory_name}): missing extracted unit object")
            continue
        theory = load_theory(theory_name)
        ok, reason = equivalence_gate.check(theory, expected_u, ext_u)
        if ok:
            continue
        if reason == "equivalence_undecidable":
            return None
        unit_diff = build_semantic_repair_summary(
            theory_name, expected_u, ext_u, reason or "semantic_mismatch"
        )
        if unit_diff is None:
            return None
        sections.append(f"Unit {uid} ({theory_name}):\n{unit_diff}")
    return "\n\n".join(sections) if sections else None


def _run_single_dag_adapt_attempt(
    l0_draft: str,
    validated: CertifiedMacroDAGSpec,
    unit_order: list[str],
    leak_patterns: list[tuple[str, str]],
    adapt_model: str,
    extract_model: str,
    cascade_log: list[PhaseRecord],
    adapt_temperature: float,
    unit_themes: dict[str, dict[str, Any]] | None,
    attempt: int,
    repair_summary: str | None,
) -> tuple[str, str | None, dict[str, Any] | None, str | None]:
    draft_sha = _sha256_prefix(l0_draft)
    try:
        if repair_summary is None:
            adapted = adapt_macro_dag(
                l0_draft, validated, unit_order, adapt_model, temperature=adapt_temperature
            )
        else:
            adapted = adapt_macro_dag(
                l0_draft,
                validated,
                unit_order,
                adapt_model,
                temperature=adapt_temperature,
                repair_summary=repair_summary,
            )
    except _PHASE_HANDLED_ERRORS as err:
        cascade_log.append(
            PhaseRecord(
                phase="adapt-L3",
                phase_attempt=attempt,
                gate_passed=False,
                gate_reason=f"adapt_error: {type(err).__name__}: {err}",
                draft_sha256=draft_sha,
                llm_call_count=1,
            )
        )
        return "stop", None, None, None

    adapted_sha = _sha256_prefix(adapted)
    findings = prose_checks.check(adapted, constraint_leak_patterns=leak_patterns)
    critical = [
        f for f in findings if f.severity == "CRITICAL" or f.rule_id == "resource_drift"
    ]
    if critical:
        reason = "; ".join(f.message for f in critical)
        cascade_log.append(
            PhaseRecord(
                phase="adapt-L3",
                phase_attempt=attempt,
                gate_passed=False,
                gate_reason=f"prose_check: {reason}",
                draft_sha256=adapted_sha,
                llm_call_count=1,
            )
        )
        return "stop", None, None, None

    try:
        for uid in unit_order:
            unit_spec = validated.unit_specs[uid]
            run_pre_extract_invariants(
                adapted,
                unit_spec,
                (unit_themes or {}).get(uid, {}),
                theory_name=str(unit_spec["theory"]),
            )
    except AssertionError as err:
        cascade_log.append(
            PhaseRecord(
                phase="adapt-L3",
                phase_attempt=attempt,
                gate_passed=False,
                gate_reason=f"invariant_fail: {err}",
                draft_sha256=adapted_sha,
                llm_call_count=1,
            )
        )
        return "stop", None, None, None

    try:
        extracted = _extract_dag_units(adapted, validated, unit_order, extract_model)
    except _PHASE_HANDLED_ERRORS as err:
        cascade_log.append(
            PhaseRecord(
                phase="adapt-L3",
                phase_attempt=attempt,
                gate_passed=False,
                gate_reason=f"extract_error: {type(err).__name__}: {err}",
                draft_sha256=adapted_sha,
                llm_call_count=2,
            )
        )
        return "stop", None, None, None

    passed, gate_reason = _run_unit_gates(
        validated,
        unit_order,
        extracted,
        unit_themes=unit_themes,
        thematic_naming=True,
    )
    cascade_log.append(
        PhaseRecord(
            phase="adapt-L3",
            phase_attempt=attempt,
            gate_passed=passed,
            gate_reason=gate_reason,
            draft_sha256=adapted_sha,
            llm_call_count=2,
        )
    )
    if passed:
        return "passed", adapted, extracted, gate_reason
    if gate_reason and gate_reason.endswith(":equivalence_undecidable"):
        return "stop", None, None, gate_reason
    return "retryable_mismatch", adapted, extracted, gate_reason


def run_macro_dag_adapt_phase(
    l0_draft: str,
    validated: CertifiedMacroDAGSpec,
    unit_order: list[str],
    leak_patterns: list[tuple[str, str]],
    adapt_model: str,
    extract_model: str,
    cascade_log: list[PhaseRecord],
    adapt_temperature: float = 0.4,
    unit_themes: dict[str, dict[str, Any]] | None = None,
    *,
    max_adapt_attempts: int = 2,
) -> tuple[bool, str | None, dict[str, Any] | None]:
    """Run optional L3 LLM adaptation with bounded P8 semantic repair retries."""
    attempts_limit = _validate_max_adapt_attempts(max_adapt_attempts)
    repair_summary: str | None = None
    for attempt in range(1, attempts_limit + 1):
        outcome, adapted, extracted, _ = _run_single_dag_adapt_attempt(
            l0_draft,
            validated,
            unit_order,
            leak_patterns,
            adapt_model,
            extract_model,
            cascade_log,
            adapt_temperature,
            unit_themes,
            attempt,
            repair_summary,
        )
        if outcome == "passed":
            return True, adapted, extracted
        if outcome == "stop" or attempt >= attempts_limit or extracted is None:
            return False, None, None
        repair_summary = _build_dag_repair_summary(
            validated, unit_order, extracted, unit_themes
        )
        if repair_summary is None:
            return False, None, None
    return False, None, None


def _build_dag_cascade_result(
    certified: bool,
    winning_mode: str | None,
    output_level: int,
    target_level: int,
    draft_sha256: str,
    winning_prose: str | None,
    winning_extracted: dict[str, Any] | None,
    cascade_log: list[PhaseRecord],
    unit_order: list[str],
    causal_primitives: list[str],
    spec: dict[str, Any],
    extract_model: str,
    adapt_model: str | None,
) -> MacroDAGCascadeResult:
    level_to_preset = {0: L0_PRESET, 1: L1_PRESET, 2: L2_PRESET, 3: L3_PRESET}
    winning_preset = level_to_preset.get(output_level, L0_PRESET)
    return MacroDAGCascadeResult(
        certified=certified,
        winning_mode=winning_mode,
        output_level=output_level,
        target_level=target_level,
        target_level_met=(certified and output_level >= target_level),
        degraded=(not certified) or (output_level < target_level),
        draft_sha256=draft_sha256,
        attempt_count=len(cascade_log),
        phase_count=len(cascade_log),
        total_cascade_attempts=sum(p.llm_call_count for p in cascade_log),
        prose_params={
            "distribution_level": winning_preset.distribution_level,
            "lexical_mask": winning_preset.lexical_mask,
            "thematic_naming": winning_preset.thematic_naming,
            "embedding": winning_preset.embedding,
        },
        prose=winning_prose,
        extracted_unit_specs=winning_extracted,
        cascade_log=cascade_log,
        unit_order=unit_order,
        causal_primitives=causal_primitives,
        spec=spec,
        adapt_model=adapt_model,
        extract_model=extract_model,
    )


def _validate_certified_sat_dag(spec: dict[str, Any]) -> CertifiedMacroDAGSpec:
    validated = validate_macro_dag_spec(spec)
    if validated.sat is not True:
        raise ValueError(
            f"MacroDAG spec['sat'] must be True for prose certification; got {validated.sat!r}"
        )
    return validated


def run_macro_dag_cascade(
    spec: dict[str, Any],
    target_level: int,
    extract_model: str,
    wrap_mode: str = "cascade",
    adapt_model: str | None = None,
    adapt_temperature: float = 0.4,
    theme: str | None = None,
    *,
    max_adapt_attempts: int = 2,
) -> MacroDAGCascadeResult:
    """Execute Template-First Cascade for an N-unit MacroDAG SAT spec."""
    if wrap_mode not in ("cascade", "template", "adapt"):
        raise ValueError(f"Unsupported wrap_mode={wrap_mode!r}")
    if target_level not in (0, 1, 2, 3):
        raise ValueError(f"Unsupported target_level={target_level!r}; expected 0..3")
    if wrap_mode == "template" and target_level == 3:
        raise ValueError("--wrap-mode 'template' only supports levels 0..2")
    if (wrap_mode == "adapt" or target_level == 3) and not adapt_model:
        raise ValueError("adapt_model is required for adapt / L3 cascade")

    validated = _validate_certified_sat_dag(spec)
    unit_order = topological_unit_order(validated)
    causal_primitives = [
        e.causal_primitive for e in validated.edges if e.causal_primitive
    ]
    leak_patterns = collect_macro_dag_leak_patterns(validated)
    unit_themes = build_macro_dag_unit_themes(spec, theme, strict=True) if theme else None
    cascade_log: list[PhaseRecord] = []

    l0_floor = render_macro_dag(spec, L0_PRESET)
    floor_sha = _sha256_prefix(l0_floor)
    winning_prose: str | None = None
    winning_extracted: dict[str, Any] | None = None
    winning_mode: str | None = None
    winning_sha = floor_sha
    output_level = 0

    if wrap_mode == "adapt" or (wrap_mode == "cascade" and target_level == 3):
        assert adapt_model is not None  # noqa: S101 - guarded above
        l0_themed = render_macro_dag(spec, L0_THEMED_PRESET, unit_themes=unit_themes)
        passed, adapted_prose, extracted = run_macro_dag_adapt_phase(
            l0_themed,
            validated,
            unit_order,
            leak_patterns,
            adapt_model,
            extract_model,
            cascade_log,
            adapt_temperature=adapt_temperature,
            unit_themes=unit_themes,
            max_adapt_attempts=max_adapt_attempts,
        )
        if passed and adapted_prose is not None:
            winning_prose = adapted_prose
            winning_extracted = extracted
            winning_mode = "adapt"
            winning_sha = _sha256_prefix(adapted_prose)
            output_level = 3

    if wrap_mode == "template":
        preset = (
            L0_THEMED_PRESET
            if target_level == 0 and unit_themes
            else _LEVEL_TO_PRESET[target_level]
        )
        rendered = render_macro_dag(spec, preset, unit_themes=unit_themes)
        sha = _sha256_prefix(rendered)
        passed, extracted = run_macro_dag_template_phase(
            rendered,
            validated,
            unit_order,
            leak_patterns,
            extract_model,
            f"template-L{target_level}",
            sha,
            cascade_log,
            unit_themes=unit_themes,
            thematic_naming=preset.thematic_naming,
        )
        return _build_dag_cascade_result(
            certified=passed,
            winning_mode="template" if passed else None,
            output_level=target_level if passed else 0,
            target_level=target_level,
            draft_sha256=sha,
            winning_prose=rendered if passed else None,
            winning_extracted=extracted if passed else None,
            cascade_log=cascade_log,
            unit_order=unit_order,
            causal_primitives=causal_primitives,
            spec=spec,
            extract_model=extract_model,
            adapt_model=adapt_model,
        )

    if wrap_mode == "cascade":
        for lvl, preset in ((2, L2_PRESET), (1, L1_PRESET)):
            if winning_mode is None and target_level >= lvl:
                rendered = render_macro_dag(spec, preset, unit_themes=unit_themes)
                sha = _sha256_prefix(rendered)
                passed, extracted = run_macro_dag_template_phase(
                    rendered,
                    validated,
                    unit_order,
                    leak_patterns,
                    extract_model,
                    f"template-L{lvl}",
                    sha,
                    cascade_log,
                    unit_themes=unit_themes,
                    thematic_naming=preset.thematic_naming,
                )
                if passed:
                    winning_prose = rendered
                    winning_extracted = extracted
                    winning_mode = "template"
                    winning_sha = sha
                    output_level = lvl

        if winning_mode is None:
            passed, floor_extracted = run_macro_dag_template_phase(
                l0_floor,
                validated,
                unit_order,
                leak_patterns,
                extract_model,
                "template-L0",
                floor_sha,
                cascade_log,
            )
            winning_prose = l0_floor if passed else None
            winning_extracted = floor_extracted if passed else None
            winning_mode = "template" if passed else None
            winning_sha = floor_sha
            output_level = 0

    return _build_dag_cascade_result(
        certified=winning_mode is not None,
        winning_mode=winning_mode,
        output_level=output_level,
        target_level=target_level,
        draft_sha256=winning_sha,
        winning_prose=winning_prose,
        winning_extracted=winning_extracted,
        cascade_log=cascade_log,
        unit_order=unit_order,
        causal_primitives=causal_primitives,
        spec=spec,
        extract_model=extract_model,
        adapt_model=adapt_model,
    )


def certify_prose_dag(
    spec_path: str,
    extract_model: str,
    *,
    target_level: int = 0,
    wrap_mode: str = "cascade",
    adapt_model: str | None = None,
    adapt_temperature: float = 0.4,
    theme: str | None = None,
    output_path: str | None = None,
    max_adapt_attempts: int = 2,
) -> MacroDAGCascadeResult:
    """Certify a MacroDAG SAT spec JSON from disk and write certificate JSON on pass."""
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    result = run_macro_dag_cascade(
        spec=spec,
        target_level=target_level,
        extract_model=extract_model,
        wrap_mode=wrap_mode,
        adapt_model=adapt_model,
        adapt_temperature=adapt_temperature,
        theme=theme,
        max_adapt_attempts=max_adapt_attempts,
    )
    if result.certified:
        dest = output_path
        if dest is None:
            stem = Path(spec_path).stem.removesuffix("_sat").removesuffix("_unsat")
            dest = str(_DEFAULT_OUT_DIR / f"{stem}_cert.json")
        _atomic_write_json(dest, result.to_certificate(spec_path=spec_path))
    return result


def _run_no_gate_preview(
    spec: dict[str, Any],
    target_level: int,
    wrap_mode: str,
    adapt_model: str | None,
    adapt_temperature: float,
    theme: str | None = None,
) -> str:
    validated = _validate_certified_sat_dag(spec)
    unit_order = topological_unit_order(validated)
    unit_themes = build_macro_dag_unit_themes(spec, theme, strict=True) if theme else None
    if target_level == 3 or wrap_mode == "adapt":
        if not adapt_model:
            raise ValueError(
                "Set --adapt-model, --model, ADAPT_MODEL, or PROSE_MODEL for L3 adapt."
            )
        l0_themed = render_macro_dag(spec, L0_THEMED_PRESET, unit_themes=unit_themes)
        return adapt_macro_dag(
            l0_themed, validated, unit_order, adapt_model, temperature=adapt_temperature
        )
    preset = (
        L0_THEMED_PRESET
        if target_level == 0 and unit_themes
        else _LEVEL_TO_PRESET.get(target_level, L0_PRESET)
    )
    return render_macro_dag(spec, preset, unit_themes=unit_themes)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Template-First Cascade MacroDAG prose wrapper and certifier"
    )
    parser.add_argument(
        "spec_path",
        help="Path to the MacroDAG SAT spec JSON (e.g. generated/macro_dag/linear_min_t12_t22a_sat.json).",
    )
    parser.add_argument("--level", type=int, default=0, choices=[0, 1, 2, 3])
    parser.add_argument(
        "--target-level",
        type=int,
        default=None,
        choices=[0, 1, 2, 3],
        help="Target extraction difficulty level (overrides --level when set).",
    )
    parser.add_argument(
        "--wrap-mode",
        default="cascade",
        choices=["cascade", "template", "adapt"],
        help="Prose generation mode (default: cascade).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="litellm model default for extract and adapt steps (overrides PROSE_MODEL).",
    )
    parser.add_argument(
        "--extract-model",
        default=None,
        help="litellm model for extraction (overrides --model / EXTRACT_MODEL / PROSE_MODEL).",
    )
    parser.add_argument(
        "--adapt-model",
        default=None,
        help="litellm model for L3 adapt (overrides --model / ADAPT_MODEL / PROSE_MODEL).",
    )
    parser.add_argument(
        "--adapt-temperature",
        type=float,
        default=0.4,
        help="Sampling temperature for L3 adapt (default: 0.4).",
    )
    parser.add_argument(
        "--max-adapt-attempts",
        type=int,
        default=2,
        help="Max L3 adapt attempts with P8 semantic repair diffs (1..3, default: 2).",
    )
    parser.add_argument(
        "--theme",
        default=None,
        help="Optional shared theme slug partitioned disjointly across all MacroDAG units.",
    )
    parser.add_argument(
        "--format",
        default="cert",
        choices=["cert", "training", "eval"],
        help="Output format: cert, training, or eval.",
    )
    parser.add_argument(
        "--no-gate",
        action="store_true",
        default=False,
        help="Skip prose checks and equivalence gate; print raw generated prose to stdout.",
    )
    parser.add_argument(
        "--no-extracted-spec",
        action="store_true",
        default=False,
        help="[cert format only] Omit extracted_unit_specs from the certificate.",
    )
    parser.add_argument(
        "--accept-degraded",
        action="store_true",
        default=False,
        help="Exit 0 even when cascade degrades below --target-level (default: exit 2).",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Explicit output path for JSON output (default: stdout, or generated/prose_dag/{name}_cert.json).",
    )
    return parser


build_parser = _build_arg_parser


def _emit_output(result: MacroDAGCascadeResult, args: argparse.Namespace) -> int:
    if args.format == "training":
        try:
            data = result.to_training_pair()
        except ValueError as err:
            print(f"FAILED: {err}", file=sys.stderr)
            return 1
    elif args.format == "eval":
        data = result.to_eval_record()
    else:
        data = result.to_certificate(
            spec_path=args.spec_path,
            include_extracted_spec=not args.no_extracted_spec,
        )

    if args.output:
        _atomic_write_json(args.output, data)
        print(f"Output written to {args.output}", file=sys.stderr)
    else:
        print(json.dumps(data, indent=2))

    if args.format == "eval":
        return 0
    if not result.certified:
        return 1
    if result.degraded and not args.accept_degraded:
        return 2
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for certify-prose-dag."""
    load_dotenv_if_available()
    args = _build_arg_parser().parse_args(argv)

    try:
        spec = json.loads(Path(args.spec_path).read_text(encoding="utf-8"))
        _validate_certified_sat_dag(spec)
    except (OSError, json.JSONDecodeError, ValueError) as err:
        print(f"Error loading MacroDAG spec '{args.spec_path}': {err}", file=sys.stderr)
        return 1

    target_level = args.target_level if args.target_level is not None else args.level
    prose_env = os.environ.get("PROSE_MODEL")
    adapt_model = args.adapt_model or args.model or os.environ.get("ADAPT_MODEL") or prose_env

    if args.no_gate:
        try:
            preview = _run_no_gate_preview(
                spec,
                target_level,
                args.wrap_mode,
                adapt_model,
                args.adapt_temperature,
                theme=args.theme,
            )
        except (ValueError, ImportError, NotImplementedError) as err:
            print(f"Error: {err}", file=sys.stderr)
            return 1
        print(preview)
        return 0

    extract_model = args.extract_model or args.model or os.environ.get("EXTRACT_MODEL") or prose_env
    if not extract_model or not extract_model.strip():
        print(
            "Error: set --extract-model, --model, EXTRACT_MODEL, or PROSE_MODEL.",
            file=sys.stderr,
        )
        return 1

    needs_adapt = args.wrap_mode == "adapt" or (
        args.wrap_mode == "cascade" and target_level == 3
    )
    if needs_adapt and (not adapt_model or not adapt_model.strip()):
        print(
            "Error: set --adapt-model, --model, ADAPT_MODEL, or PROSE_MODEL for L3 adapt.",
            file=sys.stderr,
        )
        return 1

    try:
        result = run_macro_dag_cascade(
            spec=spec,
            target_level=target_level,
            extract_model=extract_model.strip(),
            wrap_mode=args.wrap_mode,
            adapt_model=adapt_model.strip() if adapt_model else None,
            adapt_temperature=args.adapt_temperature,
            theme=args.theme,
            max_adapt_attempts=args.max_adapt_attempts,
        )
    except ValueError as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1
    return _emit_output(result, args)


if __name__ == "__main__":
    sys.exit(main())
