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

from cspgen._paths import output_root, prompts_dir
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
    _is_entity_set_edge,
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
from theories.macro_dag import _port_from_slug, _unit_id_from_slug
from theories.macro_dag_certified import CertifiedMacroDAGSpec

litellm: Any = LazyLiteLLM("MacroDAG prose certification")

_PROMPTS_DIR = prompts_dir() / "macro_dag"
_DEFAULT_OUT_DIR = output_root() / "generated" / "prose_dag"
_LEVEL_TO_PRESET = {0: L0_PRESET, 1: L1_PRESET, 2: L2_PRESET}
VALID_BRIDGE_MODES: frozenset[str] = frozenset({"explicit", "latent"})


def _validate_bridge_mode(bridge_mode: object) -> str:
    """Validate MacroDAG bridge_mode at every entry point (R7)."""
    if not isinstance(bridge_mode, str) or bridge_mode not in VALID_BRIDGE_MODES:
        raise ValueError(
            f"bridge_mode must be one of {sorted(VALID_BRIDGE_MODES)}, got {bridge_mode!r}"
        )
    return bridge_mode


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
    bridge_mode: str = "explicit"

    def __post_init__(self) -> None:
        _validate_bridge_mode(self.bridge_mode)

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
            "bridge_mode": self.bridge_mode,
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
        """Return a minimal (spec, prose) pair for training datasets."""
        if not self.certified or not self.prose:
            raise ValueError("to_training_pair() requires a certified result with prose.")
        return {
            "format": "macro_dag",
            "level": self.output_level,
            "bridge_mode": self.bridge_mode,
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
            "bridge_mode": self.bridge_mode,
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


def _unit_surface_spec_and_hidden_ports(
    spec: dict[str, Any] | None,
    validated: CertifiedMacroDAGSpec,
    uid: str,
    *,
    hide_bridge_values: bool,
) -> tuple[dict[str, Any], frozenset[str]]:
    """Return (surface_unit_spec, hidden_scalar_ports) rendered in prose for uid."""
    unit_spec = validated.unit_specs[uid]
    if not hide_bridge_values:
        return unit_spec, frozenset()
    incoming = [e for e in validated.edges if _unit_id_from_slug(e.to_slug) == uid]
    if not incoming:
        return unit_spec, frozenset()
    has_entity_set_in = any(_is_entity_set_edge(e) for e in incoming)
    super_specs = spec.get("supergraph_unit_specs") if isinstance(spec, dict) else None
    base_spec = (
        super_specs[uid]
        if has_entity_set_in
        and isinstance(super_specs, dict)
        and isinstance(super_specs.get(uid), dict)
        else unit_spec
    )
    hidden_scalar_ports = frozenset(
        dst_port
        for edge in incoming
        if not _is_entity_set_edge(edge)
        for dst_port in (_port_from_slug(edge.to_slug),)
        if dst_port is not None
    )
    return base_spec, hidden_scalar_ports


def _relax_schema_for_hidden_ports(
    schema_dict: dict[str, Any],
    hidden_scalar_ports: frozenset[str],
) -> dict[str, Any]:
    """Return a copy of a unit JSON schema making hidden latent scalar ports optional/nullable."""
    relaxed = dict(schema_dict)
    req = relaxed.get("required")
    if isinstance(req, list):
        relaxed["required"] = [k for k in req if k not in hidden_scalar_ports]
    props = relaxed.get("properties")
    if isinstance(props, dict):
        new_props = dict(props)
        for port in sorted(hidden_scalar_ports):
            if port not in new_props or not isinstance(new_props[port], dict):
                continue
            prop_def = dict(new_props[port])
            if isinstance(prop_def.get("anyOf"), list):
                any_of = list(prop_def["anyOf"])
                if {"type": "null"} not in any_of:
                    any_of.append({"type": "null"})
                prop_def["anyOf"] = any_of
                new_props[port] = prop_def
            else:
                new_props[port] = {"anyOf": [prop_def, {"type": "null"}]}
        relaxed["properties"] = new_props
    return relaxed


def _build_unit_instructions(
    validated: CertifiedMacroDAGSpec,
    unit_order: list[str],
    *,
    spec: dict[str, Any] | None = None,
    hide_bridge_values: bool = False,
) -> str:
    sections: list[str] = []
    for idx, uid in enumerate(unit_order, start=1):
        base_spec, hidden_scalar_ports = _unit_surface_spec_and_hidden_ports(
            spec,
            validated,
            uid,
            hide_bridge_values=hide_bridge_values,
        )
        using_supergraph = hide_bridge_values and base_spec is not validated.unit_specs[uid]
        theory_name = str(base_spec["theory"])
        theory = load_theory(theory_name)
        schema = theory.extractor_schema()
        if not issubclass(schema, BaseModel):
            raise TypeError(
                f"{theory_name}.extractor_schema() must return a BaseModel subclass"
            )
        schema_dict = schema.model_json_schema()
        if hidden_scalar_ports:
            schema_dict = _relax_schema_for_hidden_ports(schema_dict, hidden_scalar_ports)
        schema_json = json.dumps(schema_dict, indent=2)
        rules = list(_UNIT_EXTRACTION_RULES.get(theory_name, ()))
        if hidden_scalar_ports:
            ports_csv = ", ".join(f'"{p}"' for p in sorted(hidden_scalar_ports))
            rules.append(
                f"Latent bridge parameter(s) {ports_csv} are withheld from this phase's prose: "
                f"OMIT {ports_csv} (or set to null) unless a concrete numeric value is explicitly stated in the prose."
            )
        if using_supergraph:
            rules.append(
                "This phase describes a candidate supergraph whose active subset is determined upstream: "
                "extract ALL candidate entities and relations stated in this phase's prose."
            )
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
    *,
    spec: dict[str, Any] | None = None,
    hide_bridge_values: bool = False,
) -> dict[str, Any]:
    template = _load_extractor_template()
    unit_instructions = _build_unit_instructions(
        validated,
        unit_order,
        spec=spec,
        hide_bridge_values=hide_bridge_values,
    )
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
    spec: dict[str, Any] | None = None,
    hide_bridge_values: bool = False,
) -> tuple[bool, str | None]:
    for uid in unit_order:
        if uid not in extracted or not isinstance(extracted[uid], dict):
            return False, f"missing_unit:{uid}"
        base_spec, hidden_scalar_ports = _unit_surface_spec_and_hidden_ports(
            spec,
            validated,
            uid,
            hide_bridge_values=hide_bridge_values,
        )
        expected_u = _expected_unit_spec(
            base_spec, uid, unit_themes, thematic_naming=thematic_naming
        )
        ext_u = extracted[uid]
        eval_ext = ext_u
        if hidden_scalar_ports:
            for port in sorted(hidden_scalar_ports):
                if port in ext_u and ext_u[port] is not None:
                    return False, f"{uid}:latent_bridge_leaked:{port}"
            eval_ext = {
                **ext_u,
                **{p: expected_u[p] for p in hidden_scalar_ports if p in expected_u},
            }
        theory = load_theory(str(expected_u["theory"]))
        passed, error_reason = equivalence_gate.check(theory, expected_u, eval_ext)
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
    spec: dict[str, Any] | None = None,
    hide_bridge_values: bool = False,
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
        extracted = _extract_dag_units(
            prose,
            validated,
            unit_order,
            extract_model,
            spec=spec,
            hide_bridge_values=hide_bridge_values,
        )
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
        spec=spec,
        hide_bridge_values=hide_bridge_values,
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
    *,
    spec: dict[str, Any] | None = None,
    hide_bridge_values: bool = False,
) -> str | None:
    sections: list[str] = []
    for uid in unit_order:
        base_spec, hidden_scalar_ports = _unit_surface_spec_and_hidden_ports(
            spec,
            validated,
            uid,
            hide_bridge_values=hide_bridge_values,
        )
        expected_u = _expected_unit_spec(
            base_spec, uid, unit_themes, thematic_naming=True
        )
        theory_name = str(expected_u["theory"])
        ext_u = extracted.get(uid)
        if not isinstance(ext_u, dict):
            sections.append(f"Unit {uid} ({theory_name}): missing extracted unit object")
            continue

        unit_notes: list[str] = []
        eval_ext = ext_u
        if hidden_scalar_ports:
            leaked_ports = [
                p
                for p in sorted(hidden_scalar_ports)
                if p in ext_u and ext_u[p] is not None
            ]
            if leaked_ports:
                ports_csv = ", ".join(leaked_ports)
                unit_notes.append(
                    f"Latent bridge parameter(s) ({ports_csv}) must NOT state a concrete "
                    "numeric value; express them strictly as a reference to the upstream phase."
                )
            eval_ext = {
                **ext_u,
                **{p: expected_u[p] for p in hidden_scalar_ports if p in expected_u},
            }

        theory = load_theory(theory_name)
        ok, reason = equivalence_gate.check(theory, expected_u, eval_ext)
        if not ok:
            if reason == "equivalence_undecidable":
                return None
            unit_diff = build_semantic_repair_summary(
                theory_name, expected_u, eval_ext, reason or "semantic_mismatch"
            )
            if unit_diff is None:
                return None
            unit_notes.append(unit_diff)
        if unit_notes:
            sections.append(f"Unit {uid} ({theory_name}):\n" + "\n".join(unit_notes))
    return "\n\n".join(sections) if sections else None


def _build_invariant_check_spec(
    spec: dict[str, Any] | None,
    validated: CertifiedMacroDAGSpec,
    uid: str,
    *,
    hide_bridge_values: bool,
) -> dict[str, Any]:
    """Return unit spec for pre-extract invariants, omitting latent hidden scalar bounds."""
    base_spec, hidden_scalar_ports = _unit_surface_spec_and_hidden_ports(
        spec,
        validated,
        uid,
        hide_bridge_values=hide_bridge_values,
    )
    if not hidden_scalar_ports:
        return base_spec
    return {k: v for k, v in base_spec.items() if k not in hidden_scalar_ports}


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
    *,
    spec: dict[str, Any] | None = None,
    hide_bridge_values: bool = False,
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
            check_spec = _build_invariant_check_spec(
                spec,
                validated,
                uid,
                hide_bridge_values=hide_bridge_values,
            )
            run_pre_extract_invariants(
                adapted,
                check_spec,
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
        extracted = _extract_dag_units(
            adapted,
            validated,
            unit_order,
            extract_model,
            spec=spec,
            hide_bridge_values=hide_bridge_values,
        )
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
        spec=spec,
        hide_bridge_values=hide_bridge_values,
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
    spec: dict[str, Any] | None = None,
    hide_bridge_values: bool = False,
) -> tuple[bool, str | None, dict[str, Any] | None]:
    """Run optional L3 LLM adaptation with bounded semantic repair retries."""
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
            spec=spec,
            hide_bridge_values=hide_bridge_values,
        )
        if outcome == "passed":
            return True, adapted, extracted
        if outcome == "stop" or attempt >= attempts_limit or extracted is None:
            return False, None, None
        repair_summary = _build_dag_repair_summary(
            validated,
            unit_order,
            extracted,
            unit_themes,
            spec=spec,
            hide_bridge_values=hide_bridge_values,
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
    *,
    bridge_mode: str = "explicit",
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
        bridge_mode=bridge_mode,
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
    bridge_mode: str = "explicit",
) -> MacroDAGCascadeResult:
    """Execute Template-First Cascade for an N-unit MacroDAG SAT spec."""
    resolved_bridge_mode = _validate_bridge_mode(bridge_mode)
    hide_bridge_values = resolved_bridge_mode == "latent"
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

    l0_floor = render_macro_dag(spec, L0_PRESET, hide_bridge_values=hide_bridge_values)
    floor_sha = _sha256_prefix(l0_floor)
    winning_prose: str | None = None
    winning_extracted: dict[str, Any] | None = None
    winning_mode: str | None = None
    winning_sha = floor_sha
    output_level = 0

    if wrap_mode == "adapt" or (wrap_mode == "cascade" and target_level == 3):
        assert adapt_model is not None  # noqa: S101 - guarded above
        l0_themed = render_macro_dag(
            spec,
            L0_THEMED_PRESET,
            unit_themes=unit_themes,
            hide_bridge_values=hide_bridge_values,
        )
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
            spec=spec,
            hide_bridge_values=hide_bridge_values,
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
        rendered = render_macro_dag(
            spec,
            preset,
            unit_themes=unit_themes,
            hide_bridge_values=hide_bridge_values,
        )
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
            spec=spec,
            hide_bridge_values=hide_bridge_values,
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
            bridge_mode=resolved_bridge_mode,
        )

    if wrap_mode == "cascade":
        for lvl, preset in ((2, L2_PRESET), (1, L1_PRESET)):
            if winning_mode is None and target_level >= lvl:
                rendered = render_macro_dag(
                    spec,
                    preset,
                    unit_themes=unit_themes,
                    hide_bridge_values=hide_bridge_values,
                )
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
                    spec=spec,
                    hide_bridge_values=hide_bridge_values,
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
                spec=spec,
                hide_bridge_values=hide_bridge_values,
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
        bridge_mode=resolved_bridge_mode,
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
    bridge_mode: str = "explicit",
) -> MacroDAGCascadeResult:
    """Certify a MacroDAG SAT spec JSON from disk and write certificate JSON on pass."""
    resolved_bridge_mode = _validate_bridge_mode(bridge_mode)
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
        bridge_mode=resolved_bridge_mode,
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
    *,
    bridge_mode: str = "explicit",
) -> str:
    resolved_bridge_mode = _validate_bridge_mode(bridge_mode)
    hide_bridge_values = resolved_bridge_mode == "latent"
    validated = _validate_certified_sat_dag(spec)
    unit_order = topological_unit_order(validated)
    unit_themes = build_macro_dag_unit_themes(spec, theme, strict=True) if theme else None
    if target_level == 3 or wrap_mode == "adapt":
        if not adapt_model:
            raise ValueError(
                "Set --adapt-model, --model, ADAPT_MODEL, or PROSE_MODEL for L3 adapt."
            )
        l0_themed = render_macro_dag(
            spec,
            L0_THEMED_PRESET,
            unit_themes=unit_themes,
            hide_bridge_values=hide_bridge_values,
        )
        return adapt_macro_dag(
            l0_themed, validated, unit_order, adapt_model, temperature=adapt_temperature
        )
    preset = (
        L0_THEMED_PRESET
        if target_level == 0 and unit_themes
        else _LEVEL_TO_PRESET.get(target_level, L0_PRESET)
    )
    return render_macro_dag(
        spec,
        preset,
        unit_themes=unit_themes,
        hide_bridge_values=hide_bridge_values,
    )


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
        "--bridge-mode",
        default="explicit",
        choices=["explicit", "latent"],
        help=(
            "MacroDAG bridge rendering mode: explicit (states injected bound) "
            "or latent (withholds bound)."
        ),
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
        help="Max L3 adapt attempts with structured semantic repair diffs (1..3, default: 2).",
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
                bridge_mode=args.bridge_mode,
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
            bridge_mode=args.bridge_mode,
        )
    except ValueError as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1
    return _emit_output(result, args)


if __name__ == "__main__":
    sys.exit(main())
