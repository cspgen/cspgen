"""
Template-First Cascade prose certification pipeline.

Generates natural-language prose from a certified formal spec and verifies
semantic equivalence via round-trip extraction:
  - template (L0-L2): deterministic $0 rendering -> prose_checks -> extract -> equivalence_gate
  - adapt (L3+):      deterministic L0_THEMED -> LLM adapt -> prose_checks -> invariants -> extract -> gate
  - cascade (default): tries highest capable phase and degrades down to template-L0 floor
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from prose import equivalence_gate, prose_checks, prose_to_spec
from prose._optional_llm import LazyLiteLLM, load_dotenv_if_available
from prose._spec_remap import remap_spec_entities
from prose.adapt_invariants import run_pre_extract_invariants
from prose.adapt_prompts import build_adapt_prompt, build_semantic_repair_summary
from prose.llm_endpoint import endpoint_kwargs
from prose.prose_params import (
    L0_PRESET,
    L0_THEMED_PRESET,
    L1_PRESET,
    L2_PRESET,
    L3_PRESET,
)
from prose.template_render import render_deterministic
from theories.base import load_theory

litellm: Any = LazyLiteLLM("adapt()")

try:
    from litellm.exceptions import APIError as _LiteLLMAPIError
    # AttributeError guards against version-skew: litellm present but exceptions.APIError absent
    _API_ERRORS: tuple[type[Exception], ...] = (
        _LiteLLMAPIError,
        TimeoutError,
        ConnectionError,
        OSError,
    )
except (ImportError, AttributeError):
    _API_ERRORS = (TimeoutError, ConnectionError, OSError)

_OPERATIONAL_ERRORS = _API_ERRORS + (json.JSONDecodeError,)
_PHASE_HANDLED_ERRORS = _OPERATIONAL_ERRORS + (
    ValueError,
    KeyError,
    prose_to_spec.TokenBudgetExhaustedError,
)

_PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"


class UnsupportedLevelError(ValueError):
    """Raised when (theory, target_level, wrap_mode) is not supported."""


SUPPORTED_CONFIGS: dict[tuple[str, int], set[str]] = {
    ("pair_exclusion", 3): {"adapt", "cascade"},
    ("pair_exclusion", 2): {"template", "adapt", "cascade"},
    ("pair_exclusion", 1): {"template", "adapt", "cascade"},
    ("pair_exclusion", 0): {"template", "adapt", "cascade"},
    ("step_precedence", 3): {"adapt", "cascade"},
    ("step_precedence", 2): {"template", "cascade"},
    ("step_precedence", 1): {"template", "cascade"},
    ("step_precedence", 0): {"template", "cascade"},
    ("critical_path_scheduling", 3): {"adapt", "cascade"},
    ("critical_path_scheduling", 2): {"template", "cascade"},
    ("critical_path_scheduling", 1): {"template", "cascade"},
    ("critical_path_scheduling", 0): {"template", "cascade"},
    ("bipartite_vertex_cover", 3): {"adapt", "cascade"},
    ("bipartite_vertex_cover", 2): {"template", "cascade"},
    ("bipartite_vertex_cover", 1): {"template", "cascade"},
    ("bipartite_vertex_cover", 0): {"template", "cascade"},
    ("weighted_exclusion", 3): {"adapt", "cascade"},
    ("weighted_exclusion", 2): {"template", "cascade"},
    ("weighted_exclusion", 1): {"template", "cascade"},
    ("weighted_exclusion", 0): {"template", "cascade"},
    ("parallel_workflow_cover", 3): {"adapt", "cascade"},
    ("parallel_workflow_cover", 2): {"template", "cascade"},
    ("parallel_workflow_cover", 1): {"template", "cascade"},
    ("parallel_workflow_cover", 0): {"template", "cascade"},
    ("binary_clause_logic", 3): {"adapt", "cascade"},
    ("binary_clause_logic", 2): {"template", "cascade"},
    ("binary_clause_logic", 1): {"template", "cascade"},
    ("binary_clause_logic", 0): {"template", "cascade"},
    ("temporal_clause_logic", 3): {"adapt", "cascade"},
    ("temporal_clause_logic", 2): {"template", "cascade"},
    ("temporal_clause_logic", 1): {"template", "cascade"},
    ("temporal_clause_logic", 0): {"template", "cascade"},
}


def _check_supported_config(theory_name: str, target_level: int, wrap_mode: str) -> None:
    key = (theory_name, target_level)
    if key not in SUPPORTED_CONFIGS:
        supported_levels = [lvl for (th, lvl) in SUPPORTED_CONFIGS if th == theory_name]
        raise UnsupportedLevelError(
            f"Level {target_level} for theory '{theory_name}' is not supported in v1. "
            f"Supported: {sorted(supported_levels)}"
        )
    if wrap_mode not in SUPPORTED_CONFIGS[key]:
        raise UnsupportedLevelError(
            f"--wrap-mode {wrap_mode!r} does not support level {target_level} "
            f"for theory '{theory_name}'. Supported: {sorted(SUPPORTED_CONFIGS[key])}"
        )


_ENTITY_LIST_KEYS: tuple[str, ...] = (
    "objects",
    "entities",
    "vertices",
    "tasks",
    "steps",
    "propositions",
    "items",
)


def _extract_spec_entities(spec: dict[str, Any]) -> list[str]:
    """Extract ordered, deduplicated entity identifiers across supported spec schemas."""
    raw_items: list[Any] | None = None
    for key in _ENTITY_LIST_KEYS:
        val = spec.get(key)
        if isinstance(val, list):
            raw_items = val
            break
        if key == "vertices" and (
            isinstance(spec.get("left"), list) or isinstance(spec.get("right"), list)
        ):
            raw_left = spec.get("left")
            raw_right = spec.get("right")
            left: list[Any] = raw_left if isinstance(raw_left, list) else []
            right: list[Any] = raw_right if isinstance(raw_right, list) else []
            raw_items = [*left, *right]
            break
    if not raw_items:
        return []
    return list(dict.fromkeys(str(item) for item in raw_items))


def _next_unused_name(base: str, used: set[str]) -> str:
    """Return a deterministic collision-free identifier derived from base."""
    if base not in used:
        return base
    suffix = 2
    while f"{base}_{suffix}" in used:
        suffix += 1
    return f"{base}_{suffix}"


def _build_name_map_from_explicit(
    raw_map: dict[Any, Any],
    used: set[str],
) -> dict[str, str]:
    name_map = {str(k): str(v) for k, v in raw_map.items()}
    targets = list(name_map.values())
    if len(set(targets)) != len(targets):
        raise ValueError("Theme name_map must be a 1-to-1 bijection")
    overlap = used & set(targets)
    if overlap:
        raise ValueError(
            f"Theme name_map collides with excluded_names: {sorted(overlap)}"
        )
    return name_map


def _build_name_map_from_pool(
    raw: dict[str, Any],
    spec: dict[str, Any],
    used: set[str],
) -> dict[str, str]:
    pool = [str(x) for x in raw["entity_names"]]
    if any(not name for name in pool):
        raise ValueError("Theme 'entity_names' must not contain empty strings")
    if len(set(pool)) != len(pool):
        raise ValueError("Theme 'entity_names' must contain unique entries")

    name_map: dict[str, str] = {}
    local_used = set(used)
    escort = spec.get("escort")
    escort_key = str(escort) if escort else None
    escort_mapped_explicit = False
    raw_escort_name = raw.get("escort_name")
    if escort_key and isinstance(raw_escort_name, str) and raw_escort_name:
        if raw_escort_name not in local_used:
            escort_mapped = raw_escort_name
        else:
            escort_mapped = next(
                (cand for cand in pool if cand not in local_used),
                _next_unused_name(raw_escort_name, local_used),
            )
        name_map[escort_key] = escort_mapped
        local_used.add(escort_mapped)
        escort_mapped_explicit = True

    all_entities = _extract_spec_entities(spec)
    entities = (
        [e for e in all_entities if e != escort_key]
        if escort_mapped_explicit
        else all_entities
    )
    available = [name for name in pool if name not in local_used]
    avail_idx = 0
    for ent in entities:
        if avail_idx < len(available):
            mapped = available[avail_idx]
        elif pool:
            overflow_base = pool[(avail_idx - len(available)) % len(pool)]
            mapped = _next_unused_name(overflow_base, local_used)
        else:
            mapped = _next_unused_name(ent, local_used)
        avail_idx += 1
        name_map[ent] = mapped
        local_used.add(mapped)

    values = list(name_map.values())
    if len(set(values)) != len(values):
        raise ValueError("Constructed theme name_map violates 1-to-1 bijection")
    return name_map


def load_theme_data(
    theory_name: str,
    theme: str | None,
    spec: dict[str, Any],
    *,
    excluded_names: set[str] | frozenset[str] | None = None,
    strict: bool = False,
) -> dict[str, Any]:
    """Load thematic naming configuration for a theory and build a deterministic name_map."""
    if not theme:
        return {}
    if Path(theme).name != theme or theme in (".", ".."):
        raise ValueError(f"Invalid theme identifier: {theme!r}")
    theme_path = _PROMPTS_DIR / theory_name / "themes" / f"{theme}.json"
    if not theme_path.is_file():
        if strict:
            raise ValueError(
                f"Theme {theme!r} not found for theory {theory_name!r} (expected {theme_path})"
            )
        return {}

    raw = json.loads(theme_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        if strict:
            raise ValueError(f"Theme file {theme_path} must contain a JSON object")
        return {}

    used: set[str] = set(excluded_names or ())
    name_map: dict[str, str] = {}
    if isinstance(raw.get("name_map"), dict):
        name_map = _build_name_map_from_explicit(raw["name_map"], used)
    elif isinstance(raw.get("entity_names"), list):
        name_map = _build_name_map_from_pool(raw, spec, used)

    return {
        "theme": theme,
        "transport_noun": raw.get("transport_noun", ""),
        "name_map": name_map,
    }


@dataclass
class PhaseRecord:
    phase: str
    phase_attempt: int
    gate_passed: bool
    gate_reason: str | None
    draft_sha256: str
    llm_call_count: int = 0
    warnings: list[str] = field(default_factory=list)


@dataclass
class CascadeResult:
    certified: bool
    winning_mode: str | None
    output_level: int
    target_level: int
    target_level_met: bool
    degraded: bool
    attempt_count: int
    total_cascade_attempts: int
    prose_params: dict[str, Any]
    prose: str | None
    extracted_spec: dict[str, Any] | None
    cascade_log: list[PhaseRecord]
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
            "spec_path": spec_path,
            "adapt_model": self.adapt_model,
            "extract_model": self.extract_model,
            "certified": self.certified,
            "winning_mode": self.winning_mode,
            "output_level": self.output_level,
            "target_level": self.target_level,
            "target_level_met": self.target_level_met,
            "degraded": self.degraded,
            "attempt_count": self.attempt_count,
            "total_cascade_attempts": self.total_cascade_attempts,
            "phase_count": self.phase_count,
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
            cert["extracted_spec"] = self.extracted_spec
        return cert

    def to_training_pair(self) -> dict[str, Any]:
        """Return a minimal (spec, prose) pair for training datasets (P8 [prose-cert-loop]).

        Raises ValueError if the run was not certified or prose is absent.
        """
        if not self.certified or not self.prose:
            raise ValueError("to_training_pair() requires a certified result with prose.")
        return {
            "level": self.output_level,
            "spec": self.spec,
            "prose": self.prose,
        }

    def to_eval_record(self) -> dict[str, Any]:
        """Return structured pass/fail metrics for batch evaluation."""
        return {
            "schema_version": "1",
            "certified": self.certified,
            "winning_mode": self.winning_mode,
            "output_level": self.output_level,
            "target_level": self.target_level,
            "target_level_met": self.target_level_met,
            "degraded": self.degraded,
            "attempt_count": self.attempt_count,
            "phase_count": self.phase_count,
            "total_cascade_attempts": self.total_cascade_attempts,
            "error_reasons": [
                r.gate_reason for r in self.cascade_log if not r.gate_passed and r.gate_reason
            ],
        }


def adapt(
    l0_prose: str,
    model: str,
    temperature: float = 0.4,
    theory_name: str = "pair_exclusion",
    repair_summary: str | None = None,
) -> str:
    """Adapt an L0_THEMED deterministic draft into an L3 three-paragraph narrative."""
    system_prompt = "You are a novelist. Rewrite the scene below as a continuous narrative."
    user_prompt = build_adapt_prompt(
        l0_prose, theory_name=theory_name, repair_summary=repair_summary
    )
    resp = litellm.completion(
        model=model,
        temperature=temperature,
        max_tokens=4096,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        **endpoint_kwargs(),
    )
    finish = getattr(resp.choices[0], "finish_reason", None) or ""
    if finish in ("length", "max_tokens", "MAX_TOKENS"):
        raise prose_to_spec.TokenBudgetExhaustedError(
            f"adapt: finish_reason={finish!r} - token budget exhausted"
        )
    content = resp.choices[0].message.content
    if not content:
        raise ValueError("adapt: model returned empty content")
    return content.strip()


def _run_pre_extract_invariants(
    adapted_text: str,
    spec: dict[str, Any],
    theme_data: dict[str, Any],
    theory_name: str | None = None,
) -> None:
    run_pre_extract_invariants(
        adapted_text, spec, theme_data, theory_name=theory_name
    )


def _sha256_prefix(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _expected_spec_for_gate(
    spec: dict[str, Any],
    theme_data: dict[str, Any] | None,
    *,
    thematic_naming: bool,
) -> dict[str, Any]:
    if not thematic_naming or not theme_data:
        return spec
    name_map = theme_data.get("name_map")
    if isinstance(name_map, dict) and name_map:
        return remap_spec_entities(spec, name_map)
    return spec


def run_template_phase(
    prose: str,
    spec: dict[str, Any],
    theory_name: str,
    extract_model: str,
    phase_label: str,
    draft_sha: str,
    cascade_log: list[PhaseRecord],
    theme_data: dict[str, Any] | None = None,
    *,
    thematic_naming: bool = False,
) -> tuple[bool, dict[str, Any] | None]:
    """Run deterministic template prose checks, extraction, and equivalence gate."""
    theory = load_theory(theory_name)
    leak_patterns = theory.constraint_leak_patterns()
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
        extracted = prose_to_spec.extract(prose, extract_model, theory_name=theory_name)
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

    expected_spec = _expected_spec_for_gate(
        spec, theme_data, thematic_naming=thematic_naming
    )
    passed, gate_reason = equivalence_gate.check(theory, expected_spec, extracted)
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
    return passed, extracted


def _paragraph_count(text: str) -> int:
    """Count blank-line separated paragraphs."""
    return len([p for p in re.split(r"\n\s*\n", text.strip()) if p.strip()])


def _validate_max_adapt_attempts(max_adapt_attempts: int) -> int:
    if isinstance(max_adapt_attempts, bool) or not isinstance(max_adapt_attempts, int):
        raise ValueError(
            f"max_adapt_attempts must be an int in 1..3, got {max_adapt_attempts!r}"
        )
    if max_adapt_attempts < 1 or max_adapt_attempts > 3:
        raise ValueError(
            f"max_adapt_attempts must be in 1..3, got {max_adapt_attempts}"
        )
    return max_adapt_attempts


def _call_adapt_compat(
    l0_themed: str,
    adapt_model: str,
    adapt_temperature: float,
    theory_name: str,
    repair_summary: str | None,
) -> str:
    if repair_summary is None and theory_name == "pair_exclusion":
        return adapt(l0_themed, adapt_model, temperature=adapt_temperature)
    try:
        return adapt(
            l0_themed,
            adapt_model,
            temperature=adapt_temperature,
            theory_name=theory_name,
            repair_summary=repair_summary,
        )
    except TypeError:
        if repair_summary is not None:
            raise
        return adapt(l0_themed, adapt_model, temperature=adapt_temperature)


def _run_single_adapt_attempt(
    l0_themed: str,
    spec: dict[str, Any],
    expected_spec: dict[str, Any],
    theory_name: str,
    theme_data: dict[str, Any],
    adapt_model: str,
    extract_model: str,
    cascade_log: list[PhaseRecord],
    adapt_temperature: float,
    attempt: int,
    repair_summary: str | None,
) -> tuple[str, str | None, dict[str, Any] | None, str | None]:
    """Execute one adapt->checks->invariants->extract->gate attempt.

    Returns (outcome, adapted_prose, extracted_spec, gate_reason) where outcome is
    'passed', 'retryable_mismatch', or 'stop'.
    """
    draft_sha = _sha256_prefix(l0_themed)
    try:
        adapted = _call_adapt_compat(
            l0_themed, adapt_model, adapt_temperature, theory_name, repair_summary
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
    adapt_warnings: list[str] = []
    paragraphs = _paragraph_count(adapted)
    if paragraphs != 3:
        adapt_warnings.append(f"paragraph_count: expected 3, found {paragraphs}")

    theory = load_theory(theory_name)
    findings = prose_checks.check(
        adapted, constraint_leak_patterns=theory.constraint_leak_patterns()
    )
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
                warnings=adapt_warnings,
            )
        )
        return "stop", None, None, None

    try:
        _run_pre_extract_invariants(adapted, spec, theme_data, theory_name=theory_name)
    except AssertionError as err:
        cascade_log.append(
            PhaseRecord(
                phase="adapt-L3",
                phase_attempt=attempt,
                gate_passed=False,
                gate_reason=f"invariant_fail: {err}",
                draft_sha256=adapted_sha,
                llm_call_count=1,
                warnings=adapt_warnings,
            )
        )
        return "stop", None, None, None

    try:
        extracted = prose_to_spec.extract(adapted, extract_model, theory_name=theory_name)
    except _PHASE_HANDLED_ERRORS as err:
        cascade_log.append(
            PhaseRecord(
                phase="adapt-L3",
                phase_attempt=attempt,
                gate_passed=False,
                gate_reason=f"extract_error: {type(err).__name__}: {err}",
                draft_sha256=adapted_sha,
                llm_call_count=2,
                warnings=adapt_warnings,
            )
        )
        return "stop", None, None, None

    passed, gate_reason = equivalence_gate.check(theory, expected_spec, extracted)
    cascade_log.append(
        PhaseRecord(
            phase="adapt-L3",
            phase_attempt=attempt,
            gate_passed=passed,
            gate_reason=gate_reason,
            draft_sha256=adapted_sha,
            llm_call_count=2,
            warnings=adapt_warnings,
        )
    )
    if passed:
        return "passed", adapted, extracted, gate_reason
    if gate_reason == "equivalence_undecidable":
        return "stop", None, None, gate_reason
    return "retryable_mismatch", adapted, extracted, gate_reason


def run_adapt_phase(
    l0_themed: str,
    spec: dict[str, Any],
    theory_name: str,
    theme_data: dict[str, Any],
    adapt_model: str,
    extract_model: str,
    cascade_log: list[PhaseRecord],
    adapt_temperature: float = 0.4,
    *,
    max_adapt_attempts: int = 2,
) -> tuple[bool, str | None, dict[str, Any] | None]:
    """Run LLM adaptation from L0_THEMED draft to L3 prose with bounded P8 semantic repair."""
    attempts_limit = _validate_max_adapt_attempts(max_adapt_attempts)
    expected_spec = _expected_spec_for_gate(spec, theme_data, thematic_naming=True)
    repair_summary: str | None = None

    for attempt in range(1, attempts_limit + 1):
        outcome, adapted, extracted, gate_reason = _run_single_adapt_attempt(
            l0_themed,
            spec,
            expected_spec,
            theory_name,
            theme_data,
            adapt_model,
            extract_model,
            cascade_log,
            adapt_temperature,
            attempt,
            repair_summary,
        )
        if outcome == "passed":
            return True, adapted, extracted
        if outcome == "stop" or attempt >= attempts_limit or extracted is None:
            return False, None, None
        repair_summary = build_semantic_repair_summary(
            theory_name,
            expected_spec,
            extracted,
            gate_reason or "semantic_mismatch",
        )
        if repair_summary is None:
            return False, None, None

    return False, None, None


def _build_cascade_result(
    certified: bool,
    winning_mode: str | None,
    output_level: int,
    target_level: int,
    winning_prose: str | None,
    winning_extracted: dict[str, Any] | None,
    cascade_log: list[PhaseRecord],
    spec: dict[str, Any],
    extract_model: str,
    adapt_model: str | None,
) -> CascadeResult:
    level_to_preset = {0: L0_PRESET, 1: L1_PRESET, 2: L2_PRESET, 3: L3_PRESET}
    winning_preset = level_to_preset.get(output_level, L0_PRESET)
    return CascadeResult(
        certified=certified,
        winning_mode=winning_mode,
        output_level=output_level,
        target_level=target_level,
        target_level_met=(certified and output_level >= target_level),
        degraded=(not certified) or (output_level < target_level),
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
        extracted_spec=winning_extracted,
        cascade_log=cascade_log,
        spec=spec,
        adapt_model=adapt_model,
        extract_model=extract_model,
    )


def run_cascade(
    spec: dict[str, Any],
    target_level: int,
    theory_name: str,
    theme_data: dict[str, Any],
    extract_model: str,
    adapt_model: str | None = None,
    adapt_temperature: float = 0.4,
    *,
    max_adapt_attempts: int = 2,
) -> CascadeResult:
    """Execute Template-First Cascade from target_level down to template-L0 floor."""
    cascade_log: list[PhaseRecord] = []

    l0_floor = render_deterministic(spec, L0_PRESET, theory_name, theme_data)
    floor_sha = _sha256_prefix(l0_floor)

    winning_prose: str | None = None
    winning_extracted: dict[str, Any] | None = None
    winning_mode: str | None = None
    output_level = 0

    if target_level == 3 and "adapt" in SUPPORTED_CONFIGS.get((theory_name, 3), set()):
        if not adapt_model:
            raise ValueError("adapt_model is required for adapt-L3 cascade")
        l0_themed = render_deterministic(spec, L0_THEMED_PRESET, theory_name, theme_data)
        passed, adapted_prose, extracted = run_adapt_phase(
            l0_themed,
            spec,
            theory_name,
            theme_data,
            adapt_model,
            extract_model,
            cascade_log,
            adapt_temperature=adapt_temperature,
            max_adapt_attempts=max_adapt_attempts,
        )
        if passed:
            winning_prose = adapted_prose
            winning_extracted = extracted
            winning_mode = "adapt"
            output_level = 3

    for lvl, preset in ((2, L2_PRESET), (1, L1_PRESET)):
        if winning_mode is None and target_level >= lvl:
            rendered = render_deterministic(spec, preset, theory_name, theme_data)
            sha = _sha256_prefix(rendered)
            passed, extracted = run_template_phase(
                rendered,
                spec,
                theory_name,
                extract_model,
                f"template-L{lvl}",
                sha,
                cascade_log,
                theme_data=theme_data,
                thematic_naming=preset.thematic_naming,
            )
            if passed:
                winning_prose = rendered
                winning_extracted = extracted
                winning_mode = "template"
                output_level = lvl

    if winning_mode is None:
        passed, floor_extracted = run_template_phase(
            l0_floor,
            spec,
            theory_name,
            extract_model,
            "template-L0",
            floor_sha,
            cascade_log,
        )
        winning_prose = l0_floor if passed else None
        winning_extracted = floor_extracted if passed else None
        winning_mode = "template" if passed else None
        output_level = 0

    return _build_cascade_result(
        certified=winning_mode is not None,
        winning_mode=winning_mode,
        output_level=output_level,
        target_level=target_level,
        winning_prose=winning_prose,
        winning_extracted=winning_extracted,
        cascade_log=cascade_log,
        spec=spec,
        extract_model=extract_model,
        adapt_model=adapt_model,
    )


def _atomic_write_json(path_str: str, data: dict[str, Any]) -> None:
    content = json.dumps(data, indent=2)
    dest = Path(os.path.abspath(path_str))
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + f".tmp.{os.getpid()}")
    try:
        tmp.write_text(content, encoding="utf-8")
        tmp.replace(dest)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def _load_and_preprocess_spec(spec_path: str, vocab: str | None) -> dict[str, Any]:
    with open(spec_path, encoding="utf-8") as f:
        spec = json.load(f)
    if not isinstance(spec, dict):
        raise ValueError(f"spec file must contain a JSON object, got {type(spec).__name__}")
    if "theory" not in spec or not isinstance(spec["theory"], str) or not spec["theory"]:
        raise ValueError("spec must contain a non-empty string field 'theory'")
    theory = load_theory(spec["theory"])
    return theory.preprocess_spec(spec, {"vocab": vocab})


def _run_no_gate_preview(
    spec: dict[str, Any],
    target_level: int,
    wrap_mode: str,
    theme_data: dict[str, Any],
    adapt_model: str | None,
    adapt_temperature: float,
) -> str:
    """Preview prose using the exact generation path used in certified runs (P8.4)."""
    theory_name = spec["theory"]
    if target_level == 3 or wrap_mode == "adapt":
        if not adapt_model:
            raise ValueError("Set --adapt-model, --model, ADAPT_MODEL, or PROSE_MODEL for L3 adapt.")
        l0_themed = render_deterministic(spec, L0_THEMED_PRESET, theory_name, theme_data)
        if theory_name == "pair_exclusion":
            return adapt(l0_themed, adapt_model, temperature=adapt_temperature)
        return adapt(
            l0_themed,
            adapt_model,
            temperature=adapt_temperature,
            theory_name=theory_name,
        )

    level_to_preset = {0: L0_PRESET, 1: L1_PRESET, 2: L2_PRESET}
    preset = level_to_preset.get(target_level, L0_PRESET)
    return render_deterministic(spec, preset, theory_name, theme_data)


def _run_single_template(
    spec: dict[str, Any],
    target_level: int,
    theme_data: dict[str, Any],
    extract_model: str,
    adapt_model: str | None,
) -> CascadeResult:
    level_to_preset = {0: L0_PRESET, 1: L1_PRESET, 2: L2_PRESET}
    preset = level_to_preset.get(target_level, L0_PRESET)
    cascade_log: list[PhaseRecord] = []
    rendered = render_deterministic(spec, preset, spec["theory"], theme_data)
    sha = _sha256_prefix(rendered)
    passed, extracted = run_template_phase(
        rendered,
        spec,
        spec["theory"],
        extract_model,
        f"template-L{target_level}",
        sha,
        cascade_log,
        theme_data=theme_data,
        thematic_naming=preset.thematic_naming,
    )
    return _build_cascade_result(
        certified=passed,
        winning_mode="template" if passed else None,
        output_level=target_level if passed else 0,
        target_level=target_level,
        winning_prose=rendered if passed else None,
        winning_extracted=extracted if passed else None,
        cascade_log=cascade_log,
        spec=spec,
        extract_model=extract_model,
        adapt_model=adapt_model,
    )


def _run_single_adapt(
    spec: dict[str, Any],
    target_level: int,
    theme_data: dict[str, Any],
    extract_model: str,
    adapt_model: str,
    adapt_temperature: float,
    *,
    max_adapt_attempts: int = 2,
) -> CascadeResult:
    cascade_log: list[PhaseRecord] = []
    l0_themed = render_deterministic(spec, L0_THEMED_PRESET, spec["theory"], theme_data)
    passed, adapted_prose, extracted = run_adapt_phase(
        l0_themed,
        spec,
        spec["theory"],
        theme_data,
        adapt_model,
        extract_model,
        cascade_log,
        adapt_temperature=adapt_temperature,
        max_adapt_attempts=max_adapt_attempts,
    )
    return _build_cascade_result(
        certified=passed,
        winning_mode="adapt" if passed else None,
        output_level=target_level if passed else 0,
        target_level=target_level,
        winning_prose=adapted_prose if passed else None,
        winning_extracted=extracted if passed else None,
        cascade_log=cascade_log,
        spec=spec,
        extract_model=extract_model,
        adapt_model=adapt_model,
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Template-First Cascade prose wrapper and certifier"
    )
    parser.add_argument("spec", help="Path to certified spec JSON")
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
        help="Prose generation mode (default: cascade). "
        "'template' = deterministic L0-L2 only; 'adapt' = LLM adapt L3 only; "
        "'cascade' = try highest capable level and degrade to template-L0 floor.",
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
        "--output",
        default=None,
        help="Write JSON output to this path. Omit to print JSON to stdout.",
    )
    parser.add_argument(
        "--format",
        default="cert",
        choices=["cert", "training", "eval"],
        help="Output format: cert (full provenance), training ({level,spec,prose}), or eval.",
    )
    parser.add_argument(
        "--theme",
        default="river",
        help="Theme config under prose/prompts/{theory}/themes/{theme}.json (default: river).",
    )
    parser.add_argument(
        "--vocab",
        default=None,
        metavar="DOMAIN",
        help="Apply a domain vocab to a step_precedence spec before rendering.",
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
        help="[cert format only] Omit extracted_spec from the certificate.",
    )
    parser.add_argument(
        "--accept-degraded",
        action="store_true",
        default=False,
        help="Exit 0 even when cascade degrades below --target-level (default: exit 2).",
    )
    return parser


build_parser = _build_arg_parser


def _emit_output(
    cascade_result: CascadeResult,
    args: argparse.Namespace,
) -> int:
    if args.format == "training":
        try:
            data = cascade_result.to_training_pair()
        except ValueError as err:
            print(f"FAILED: {err}", file=sys.stderr)
            return 1
        if args.vocab:
            data["vocab_domain"] = args.vocab
    elif args.format == "eval":
        data = cascade_result.to_eval_record()
        if args.vocab:
            data["vocab_domain"] = args.vocab
    else:
        data = cascade_result.to_certificate(
            spec_path=args.spec,
            include_extracted_spec=not args.no_extracted_spec,
        )
        if args.vocab:
            data["vocab_domain"] = args.vocab

    if args.output:
        _atomic_write_json(args.output, data)
        print(f"Output written to {args.output}", file=sys.stderr)
    else:
        print(json.dumps(data, indent=2))

    if args.format == "eval":
        return 0
    if not cascade_result.certified:
        return 1
    if cascade_result.degraded and not args.accept_degraded:
        return 2
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for certify-prose."""
    load_dotenv_if_available()
    args = _build_arg_parser().parse_args(argv)

    try:
        spec = _load_and_preprocess_spec(args.spec, args.vocab)
    except (OSError, json.JSONDecodeError, ImportError, ValueError) as err:
        print(f"Error loading spec '{args.spec}': {err}", file=sys.stderr)
        return 1

    target_level = args.target_level if args.target_level is not None else args.level
    try:
        _check_supported_config(spec["theory"], target_level, args.wrap_mode)
    except UnsupportedLevelError as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1

    theme_data = load_theme_data(spec["theory"], args.theme, spec)
    prose_env = os.environ.get("PROSE_MODEL")
    adapt_model = args.adapt_model or args.model or os.environ.get("ADAPT_MODEL") or prose_env

    if args.no_gate:
        try:
            preview = _run_no_gate_preview(
                spec,
                target_level,
                args.wrap_mode,
                theme_data,
                adapt_model,
                args.adapt_temperature,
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
    resolved_extract = extract_model.strip()

    needs_adapt = args.wrap_mode == "adapt" or (
        args.wrap_mode == "cascade"
        and target_level == 3
        and "adapt" in SUPPORTED_CONFIGS.get((spec["theory"], 3), set())
    )
    if needs_adapt and (not adapt_model or not adapt_model.strip()):
        print(
            "Error: set --adapt-model, --model, ADAPT_MODEL, or PROSE_MODEL for L3 adapt.",
            file=sys.stderr,
        )
        return 1
    resolved_adapt = adapt_model.strip() if adapt_model else None

    if args.wrap_mode == "template":
        cascade_result = _run_single_template(
            spec, target_level, theme_data, resolved_extract, resolved_adapt
        )
    elif args.wrap_mode == "adapt":
        assert resolved_adapt is not None  # noqa: S101 - guarded above
        cascade_result = _run_single_adapt(
            spec,
            target_level,
            theme_data,
            resolved_extract,
            resolved_adapt,
            args.adapt_temperature,
            max_adapt_attempts=args.max_adapt_attempts,
        )
    else:
        cascade_result = run_cascade(
            spec,
            target_level,
            spec["theory"],
            theme_data,
            resolved_extract,
            resolved_adapt,
            adapt_temperature=args.adapt_temperature,
            max_adapt_attempts=args.max_adapt_attempts,
        )

    return _emit_output(cascade_result, args)


if __name__ == "__main__":
    sys.exit(main())
