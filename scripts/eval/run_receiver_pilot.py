"""
Empirical receiver pilot evaluation harness.

Evaluates target receiver models (or --oracle offline verification) on certified
single-theory (L0-L3) and MacroDAG (L0-L2) prose, grades witnesses
deterministically via Core Suite validate_witness() / replay_validator() (zero LLM
judge), and reports pass rate, token cost, and composed p^k yield vs.
single-theory baselines.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import sys
import time
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cspgen._cli_envelope import emit_json, make_error_envelope, parse_args_json_aware
from cspgen._paths import data_root
from prose._optional_llm import LazyLiteLLM, load_dotenv_if_available
from prose.certify_prose import load_theme_data
from prose.llm_endpoint import endpoint_kwargs
from prose.macro_dag_render import (
    build_macro_dag_unit_themes,
    render_macro_dag,
    topological_unit_order,
    validate_macro_dag_spec,
)
from prose.prose_params import (
    L0_PRESET,
    L0_THEMED_PRESET,
    L1_PRESET,
    L2_PRESET,
    ProseParameters,
)
from prose.template_render import render_deterministic
from theories.base import load_theory
from verifiers.rlvr_reward import (
    _WITNESS_SCHEMA_HINTS as _WITNESS_SCHEMA_HINTS,
)
from verifiers.rlvr_reward import (
    DEFAULT_SYSTEM_PROMPT as DEFAULT_SYSTEM_PROMPT,
)
from verifiers.rlvr_reward import (
    PROMPT_STYLE_SYSTEM_PROMPTS as PROMPT_STYLE_SYSTEM_PROMPTS,
)
from verifiers.rlvr_reward import (
    EvalItem as EvalItem,
)
from verifiers.rlvr_reward import (
    GradeResult as GradeResult,
)
from verifiers.rlvr_reward import (
    _analyze_diagnostic_trace as _analyze_diagnostic_trace,
)
from verifiers.rlvr_reward import (
    _build_macro_dag_oracle as _build_macro_dag_oracle,
)
from verifiers.rlvr_reward import (
    _build_macro_dag_prompt as _build_macro_dag_prompt,
)
from verifiers.rlvr_reward import (
    _build_single_theory_oracle as _build_single_theory_oracle,
)
from verifiers.rlvr_reward import (
    _build_single_theory_prompt as _build_single_theory_prompt,
)
from verifiers.rlvr_reward import (
    _classify_trace_attribution as _classify_trace_attribution,
)
from verifiers.rlvr_reward import (
    _expected_unit_sat_map as _expected_unit_sat_map,
)
from verifiers.rlvr_reward import (
    _grade_macro_dag_sat_units as _grade_macro_dag_sat_units,
)
from verifiers.rlvr_reward import (
    _grade_macro_dag_unsat as _grade_macro_dag_unsat,
)
from verifiers.rlvr_reward import (
    _grade_macro_dag_unsat_upstream as _grade_macro_dag_unsat_upstream,
)
from verifiers.rlvr_reward import (
    _grade_unit_unsat_cert as _grade_unit_unsat_cert,
)
from verifiers.rlvr_reward import (
    _grade_unit_witness as _grade_unit_witness,
)
from verifiers.rlvr_reward import (
    _invert_name_map as _invert_name_map,
)
from verifiers.rlvr_reward import (
    _is_matching_bridge_value as _is_matching_bridge_value,
)
from verifiers.rlvr_reward import (
    _is_matching_number as _is_matching_number,
)
from verifiers.rlvr_reward import (
    _macro_dag_edge_labels as _macro_dag_edge_labels,
)
from verifiers.rlvr_reward import (
    _normalize_witness as _normalize_witness,
)
from verifiers.rlvr_reward import (
    _serialize_model_for_json as _serialize_model_for_json,
)
from verifiers.rlvr_reward import (
    _solve_and_translate_unit_witness as _solve_and_translate_unit_witness,
)
from verifiers.rlvr_reward import (
    _translate_dict_keys as _translate_dict_keys,
)
from verifiers.rlvr_reward import (
    _translate_list_fields as _translate_list_fields,
)
from verifiers.rlvr_reward import (
    _translate_parallel_witness as _translate_parallel_witness,
)
from verifiers.rlvr_reward import (
    _translate_token as _translate_token,
)
from verifiers.rlvr_reward import (
    _translate_token_list as _translate_token_list,
)
from verifiers.rlvr_reward import (
    _translate_witness as _translate_witness,
)
from verifiers.rlvr_reward import (
    _upstream_unit_ids as _upstream_unit_ids,
)
from verifiers.rlvr_reward import (
    build_oracle_response as build_oracle_response,
)
from verifiers.rlvr_reward import (
    build_receiver_prompt as build_receiver_prompt,
)
from verifiers.rlvr_reward import (
    classify_macro_dag_motif as classify_macro_dag_motif,
)
from verifiers.rlvr_reward import (
    grade_macro_dag_response as grade_macro_dag_response,
)
from verifiers.rlvr_reward import (
    grade_response as grade_response,
)
from verifiers.rlvr_reward import (
    grade_single_theory_response as grade_single_theory_response,
)

litellm: Any = LazyLiteLLM("live receiver evaluation")

_LEVEL_TO_PRESET = {0: L0_PRESET, 1: L1_PRESET, 2: L2_PRESET}
_REPO_ROOT = data_root()
_CATALOG_THEORIES: tuple[str, ...] = (
    "bipartite_vertex_cover",
    "weighted_exclusion",
    "step_precedence",
    "critical_path_scheduling",
    "parallel_workflow_cover",
    "binary_clause_logic",
    "temporal_clause_logic",
)

_CANONICAL_MACRO_DAG_STEMS: frozenset[str] = frozenset({
    "antichain_cover_t22b_t11_t12_synth",
    "antichain_t22b_t12",
    "budget_t12_t22a",
    "budget_t21_t22a",
    "budget_t31_t22b",
    "linear_min_t12_t22a",
    "linear_t11_t12b",
    "linear_t21_t22a",
    "linear_t31_t11",
    "linear_t31_t12",
    "linear_t32_t11",
    "proposition_count_t31_t22b",
})


def _macro_dag_skeleton_stem(path: Path) -> str:
    stem = path.stem
    if stem.endswith("_unsat"):
        return stem[:-6]
    if stem.endswith("_sat"):
        return stem[:-4]
    return stem

def _resolve_preset(level: int, theme: str | None) -> ProseParameters:
    if level not in _LEVEL_TO_PRESET:
        raise ValueError(
            f"Raw spec cannot render level={level}; supply a certified L3 JSON or level 0..2."
        )
    if level == 0 and theme:
        return L0_THEMED_PRESET
    return _LEVEL_TO_PRESET[level]


@dataclass
class TrialRecord:
    """Structured per-item telemetry for accuracy, token cost, and p^k yield."""

    item_id: str
    kind: str
    theory: str
    level: int
    model: str
    expected_sat: bool
    predicted_sat: bool | None
    passed: bool
    reason: str | None
    unit_theories: dict[str, str]
    unit_results: dict[str, bool]
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0
    reasoning_tokens: int = 0
    finish_reason: str | None = None
    diagnostic_trace: dict[str, Any] | None = None
    motif: str | None = None
    unsat_cert_status: str | None = None


def _resolve_macro_dag_spec_from_cert(
    raw: dict[str, Any],
    cert_path: Path,
) -> dict[str, Any]:
    if isinstance(raw.get("spec"), dict):
        return raw["spec"]
    spec_path_raw = raw.get("spec_path")
    if isinstance(spec_path_raw, str) and spec_path_raw:
        candidate = Path(spec_path_raw)
        if not candidate.is_file():
            candidate = cert_path.parent / spec_path_raw
        if candidate.is_file():
            return json.loads(candidate.read_text(encoding="utf-8"))
    raise ValueError(
        f"Certified MacroDAG file {cert_path} lacks inline 'spec' and readable 'spec_path'"
    )


def _load_certified_item(raw: dict[str, Any], path: Path) -> EvalItem:
    if raw.get("certified") is not True:
        raise ValueError(f"Refusing uncertified prose file {path} (certified={raw.get('certified')!r})")
    prose = raw.get("prose")
    if not isinstance(prose, str) or not prose.strip():
        raise ValueError(f"Certified prose file {path} has empty 'prose'")
    out_level = raw.get("output_level", raw.get("target_level", 0))
    if isinstance(out_level, bool) or not isinstance(out_level, int):
        raise ValueError(f"Certified prose file {path} has invalid 'output_level': {out_level!r}")

    if raw.get("format") in ("macro_dag", "macro_dag_v1"):
        dag_spec = _resolve_macro_dag_spec_from_cert(raw, path)
        validated = validate_macro_dag_spec(dag_spec)
        order = raw.get("unit_order") or topological_unit_order(validated)
        unit_theories = {
            uid: str(validated.unit_specs[uid]["theory"]) for uid in order
        }
        return EvalItem(
            item_id=path.stem,
            kind="macro_dag",
            theory="macro_dag",
            level=out_level,
            prose=prose,
            spec=dag_spec,
            expected_sat=validated.sat,
            unit_theories=unit_theories,
            unit_order=list(order),
            motif=classify_macro_dag_motif(dag_spec),
        )

    spec = raw.get("spec")
    if not isinstance(spec, dict) or not isinstance(spec.get("theory"), str):
        raise ValueError(f"Certified prose file {path} missing valid 'spec'")
    theory_name = spec["theory"]
    expected_sat = (
        spec["sat"]
        if type(spec.get("sat")) is bool
        else load_theory(theory_name).solve(spec).sat
    )
    return EvalItem(
        item_id=path.stem,
        kind="single_theory",
        theory=theory_name,
        level=out_level,
        prose=prose,
        spec=spec,
        expected_sat=expected_sat,
    )


def load_eval_item(
    path: Path,
    level: int = 0,
    *,
    bridge_mode: str = "explicit",
    theme: str | None = None,
) -> EvalItem:
    """Load a certified prose file or raw spec JSON and render L0-L2 prose if raw."""
    if bridge_mode not in ("explicit", "latent"):
        raise ValueError(f"bridge_mode must be 'explicit' or 'latent', got {bridge_mode!r}")

    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must contain a JSON object")

    if "certified" in raw:
        return _load_certified_item(raw, path)

    if level not in _LEVEL_TO_PRESET:
        raise ValueError(
            f"Raw spec {path} cannot render level={level}; supply a certified L3 JSON or level 0..2."
        )
    preset = _resolve_preset(level, theme)

    if raw.get("format") in ("macro_dag", "macro_dag_v1"):
        validated = validate_macro_dag_spec(raw)
        order = topological_unit_order(validated)
        unit_themes = build_macro_dag_unit_themes(raw, theme, strict=True) if theme else None
        prose = render_macro_dag(
            raw,
            preset,
            unit_themes=unit_themes,
            hide_bridge_values=(bridge_mode == "latent"),
        )
        unit_theories = {
            uid: str(validated.unit_specs[uid]["theory"]) for uid in order
        }
        unit_name_maps = {
            uid: dict(td.get("name_map", {}))
            for uid, td in (unit_themes or {}).items()
        }
        return EvalItem(
            item_id=path.stem,
            kind="macro_dag",
            theory="macro_dag",
            level=level,
            prose=prose,
            spec=raw,
            expected_sat=validated.sat,
            unit_theories=unit_theories,
            unit_order=order,
            theme=theme,
            unit_name_maps=unit_name_maps,
            motif=classify_macro_dag_motif(raw),
        )

    theory_name = raw.get("theory")
    if not isinstance(theory_name, str) or not theory_name:
        raise ValueError(f"Spec {path} must define 'theory' or 'format': 'macro_dag'")
    theme_data = load_theme_data(theory_name, theme, raw, strict=True) if theme else None
    prose = render_deterministic(raw, preset, theory_name, theme_data=theme_data)
    expected_sat = (
        raw["sat"]
        if type(raw.get("sat")) is bool
        else load_theory(theory_name).solve(raw).sat
    )
    return EvalItem(
        item_id=path.stem,
        kind="single_theory",
        theory=theory_name,
        level=level,
        prose=prose,
        spec=raw,
        expected_sat=expected_sat,
        theme=theme,
        name_map=dict((theme_data or {}).get("name_map", {})),
    )


def _make_single_theory_eval_item(
    item_id: str,
    theory_name: str,
    spec: dict[str, Any],
    level: int,
    expected_sat: bool,
    *,
    theme: str | None = None,
) -> EvalItem:
    preset = _resolve_preset(level, theme)
    normalized = {**spec, "theory": theory_name}
    theme_data = (
        load_theme_data(theory_name, theme, normalized, strict=True) if theme else None
    )
    prose = render_deterministic(normalized, preset, theory_name, theme_data=theme_data)
    return EvalItem(
        item_id=item_id,
        kind="single_theory",
        theory=theory_name,
        level=level,
        prose=prose,
        spec=normalized,
        expected_sat=expected_sat,
        theme=theme,
        name_map=dict((theme_data or {}).get("name_map", {})),
    )


def _load_pair_exclusion_pairs(
    repo_root: Path,
    level: int,
    per_theory_pairs: int,
    *,
    theme: str | None = None,
) -> list[EvalItem]:
    theory = load_theory("pair_exclusion")
    spec_files = sorted((repo_root / "specs" / "pair_exclusion").glob("*.json"))
    items: list[EvalItem] = []
    pair_count = 0
    for path in spec_files:
        if pair_count >= per_theory_pairs:
            break
        raw = json.loads(path.read_text(encoding="utf-8"))
        if raw.get("_prose_evaluation") is False:
            continue
        if not theory.solve(raw).sat:
            continue
        twin = theory.make_twin(raw)
        items.append(
            _make_single_theory_eval_item(
                f"{path.stem}_sat", "pair_exclusion", raw, level, True, theme=theme
            )
        )
        items.append(
            _make_single_theory_eval_item(
                f"{path.stem}_unsat", "pair_exclusion", twin, level, False, theme=theme
            )
        )
        pair_count += 1
    return items


def _resolve_unsat_counterpart(
    theory: Any,
    sat_entry: dict[str, Any],
    unsat_pool: list[dict[str, Any]],
    pair_idx: int,
) -> dict[str, Any] | None:
    if pair_idx < len(unsat_pool):
        return unsat_pool[pair_idx]
    twin = sat_entry.get("unsat_twin")
    if isinstance(twin, dict):
        return twin
    try:
        return theory.make_twin(sat_entry)
    except ValueError:
        return None


def _load_catalog_theory_pairs(
    theory_name: str,
    repo_root: Path,
    level: int,
    per_theory_pairs: int,
    *,
    theme: str | None = None,
) -> list[EvalItem]:
    catalog_path = repo_root / "catalogs" / theory_name / "canonical.json"
    entries = json.loads(catalog_path.read_text(encoding="utf-8"))
    theory = load_theory(theory_name)
    sat_entries = [e for e in entries if theory.solve(e).sat]
    unsat_entries = [e for e in entries if not theory.solve(e).sat]

    items: list[EvalItem] = []
    pair_count = 0
    for sat_entry in sat_entries:
        if pair_count >= per_theory_pairs:
            break
        unsat_entry = _resolve_unsat_counterpart(theory, sat_entry, unsat_entries, pair_count)
        if unsat_entry is None:
            continue
        stem = str(sat_entry.get("name") or f"{theory_name}_{pair_count}")
        items.append(
            _make_single_theory_eval_item(
                f"{theory_name}_{stem}_sat", theory_name, sat_entry, level, True, theme=theme
            )
        )
        items.append(
            _make_single_theory_eval_item(
                f"{theory_name}_{stem}_unsat",
                theory_name,
                unsat_entry,
                level,
                False,
                theme=theme,
            )
        )
        pair_count += 1
    return items


def load_canonical_suite(
    level: int = 0,
    *,
    bridge_mode: str = "explicit",
    include_macro_dag: bool = True,
    eval_suite: str = "canonical",
    per_theory_pairs: int = 1,
    allow_shortfall: bool = False,
    theme: str | None = None,
    repo_root: Path | None = None,
) -> list[EvalItem]:
    """Load non-memorized SAT/UNSAT pairs across Core Suite theories and/or MacroDAGs."""
    if level not in _LEVEL_TO_PRESET:
        raise ValueError(f"Canonical suite requires level in 0..2, got {level}")
    if bridge_mode not in ("explicit", "latent"):
        raise ValueError(f"bridge_mode must be 'explicit' or 'latent', got {bridge_mode!r}")
    if eval_suite not in ("canonical", "advanced_motifs", "all"):
        raise ValueError(
            f"eval_suite must be 'canonical', 'advanced_motifs', or 'all', got {eval_suite!r}"
        )
    if isinstance(per_theory_pairs, bool) or per_theory_pairs < 1:
        raise ValueError(f"per_theory_pairs must be >= 1, got {per_theory_pairs}")

    root = repo_root or _REPO_ROOT
    items: list[EvalItem] = []

    if eval_suite in ("canonical", "all"):
        shortfalls: list[str] = []

        pair_excl_items = _load_pair_exclusion_pairs(
            root, level, per_theory_pairs, theme=theme
        )
        pair_excl_count = len(pair_excl_items) // 2
        if pair_excl_count < per_theory_pairs:
            shortfalls.append(f"pair_exclusion ({pair_excl_count}/{per_theory_pairs})")
        items.extend(pair_excl_items)

        for theory_name in _CATALOG_THEORIES:
            theory_items = _load_catalog_theory_pairs(
                theory_name, root, level, per_theory_pairs, theme=theme
            )
            theory_count = len(theory_items) // 2
            if theory_count < per_theory_pairs:
                shortfalls.append(f"{theory_name} ({theory_count}/{per_theory_pairs})")
            items.extend(theory_items)

        if shortfalls:
            msg = (
                f"Canonical suite shortfall for per_theory_pairs={per_theory_pairs}: "
                f"{', '.join(shortfalls)}. Pass --allow-shortfall to proceed with available pairs."
            )
            if not allow_shortfall:
                raise ValueError(msg)
            warnings.warn(msg, UserWarning, stacklevel=2)

    if include_macro_dag:
        macro_dir = root / "generated" / "macro_dag"
        for path in sorted(macro_dir.glob("*.json")):
            stem = _macro_dag_skeleton_stem(path)
            if eval_suite == "canonical" and stem not in _CANONICAL_MACRO_DAG_STEMS:
                continue
            if eval_suite == "advanced_motifs" and stem in _CANONICAL_MACRO_DAG_STEMS:
                continue
            items.append(
                load_eval_item(path, level=level, bridge_mode=bridge_mode, theme=theme)
            )
    return items


def discover_input_paths(inputs: Sequence[str]) -> list[Path]:
    """Expand file and directory paths into a deterministic sorted list of JSON files."""
    paths: list[Path] = []
    for raw in inputs:
        p = Path(raw)
        if p.is_dir():
            paths.extend(sorted(p.glob("*.json")))
        elif p.is_file():
            paths.append(p)
        else:
            raise FileNotFoundError(f"Input path does not exist: {raw}")
    if not paths:
        raise ValueError("No JSON input files found")
    return paths


def _as_nonneg_int(val: Any) -> int:
    if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
        return val
    return 0


def _as_nonneg_float(val: Any) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return 0.0
    fval = float(val)
    if not math.isfinite(fval) or fval < 0.0:
        return 0.0
    return fval


@dataclass
class _PrecollectedTelemetry:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    reasoning_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0
    finish_reason: str | None = None


def _read_field(obj: Any, name: str) -> Any:
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


def _extract_reasoning_tokens(usage: Any) -> int:
    direct = _as_nonneg_int(_read_field(usage, "reasoning_tokens"))
    if direct > 0:
        return direct
    for details_key in ("completion_tokens_details", "output_tokens_details"):
        details = _read_field(usage, details_key)
        nested = _as_nonneg_int(_read_field(details, "reasoning_tokens"))
        if nested > 0:
            return nested
    return 0


def _extract_finish_reason(resp: Any) -> str | None:
    choices = getattr(resp, "choices", None)
    if not isinstance(choices, Sequence) or isinstance(choices, (str, bytes)) or not choices:
        return None
    reason = getattr(choices[0], "finish_reason", None)
    return reason if isinstance(reason, str) and reason else None


def _extract_usage_and_cost(resp: Any) -> tuple[int, int, int, int, float, str | None]:
    usage = getattr(resp, "usage", None)
    prompt_tok = _as_nonneg_int(_read_field(usage, "prompt_tokens"))
    completion_tok = _as_nonneg_int(_read_field(usage, "completion_tokens"))
    raw_total = _as_nonneg_int(_read_field(usage, "total_tokens"))
    total_tok = raw_total if raw_total > 0 else prompt_tok + completion_tok
    reasoning_tok = _extract_reasoning_tokens(usage)
    finish_reason = _extract_finish_reason(resp)
    cost = 0.0
    try:
        cost = float(litellm.completion_cost(completion_response=resp) or 0.0)
    except Exception:  # noqa: BLE001 - optional pricing metadata fallback
        cost = 0.0
    return prompt_tok, completion_tok, total_tok, reasoning_tok, cost, finish_reason


def call_receiver_model(
    prompt: str,
    model: str,
    temperature: float = 0.0,
    max_tokens: int = 2048,
    *,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> tuple[str, int, int, int, int, float, float, str | None]:
    """Query a litellm receiver model and return text, token counts, cost, latency, finish_reason."""
    start = time.monotonic()
    resp = litellm.completion(
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        messages=[
            {
                "role": "system",
                "content": system_prompt,
            },
            {"role": "user", "content": prompt},
        ],
        **endpoint_kwargs(),
    )
    latency = time.monotonic() - start
    content = resp.choices[0].message.content or ""
    prompt_tok, completion_tok, total_tok, reasoning_tok, cost, finish_reason = (
        _extract_usage_and_cost(resp)
    )
    return (
        content,
        prompt_tok,
        completion_tok,
        total_tok,
        reasoning_tok,
        cost,
        latency,
        finish_reason,
    )


def _wilson_ci(
    passed: int,
    total: int,
    z: float = 1.959963984540054,
) -> list[float] | None:
    """Return 95% Wilson score confidence interval [low, high], or None if total <= 0."""
    if total <= 0:
        return None
    p = passed / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half_width = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)
    lo = max(0.0, center - half_width)
    hi = min(1.0, center + half_width)
    return [round(lo, 6), round(hi, 6)]


def _aggregate_bucket(trials: Sequence[TrialRecord]) -> dict[str, Any]:
    total = len(trials)
    passed = sum(1 for t in trials if t.passed)
    prompt_tok = sum(t.prompt_tokens for t in trials)
    completion_tok = sum(t.completion_tokens for t in trials)
    total_tok = sum(t.total_tokens for t in trials)
    reasoning_tok = sum(t.reasoning_tokens for t in trials)
    cost = sum(t.cost_usd for t in trials)
    finish_counts: dict[str, int] = {}
    for tr in trials:
        if tr.finish_reason:
            finish_counts[tr.finish_reason] = finish_counts.get(tr.finish_reason, 0) + 1
    return {
        "total_trials": total,
        "passed_trials": passed,
        "pass_rate": (passed / total) if total else 0.0,
        "pass_rate_ci95": _wilson_ci(passed, total),
        "total_prompt_tokens": prompt_tok,
        "total_completion_tokens": completion_tok,
        "total_tokens": total_tok,
        "total_reasoning_tokens": reasoning_tok,
        "finish_reason_counts": dict(sorted(finish_counts.items())),
        "total_cost_usd": round(cost, 8),
        "mean_tokens_per_trial": (total_tok / total) if total else 0.0,
        "cost_per_passed_trial_usd": round(cost / passed, 8) if passed else None,
    }


def _baseline_pass_rate(
    theory_name: str,
    level: int,
    by_theory_level: dict[tuple[str, int], float],
    by_theory_all: dict[str, float],
    overall_single_rate: float | None,
) -> float | None:
    if (theory_name, level) in by_theory_level:
        return by_theory_level[(theory_name, level)]
    if theory_name in by_theory_all:
        return by_theory_all[theory_name]
    return overall_single_rate


def _build_baseline_maps(
    single_trials: Sequence[TrialRecord],
) -> tuple[dict[tuple[str, int], float], dict[str, float], float | None]:
    grouped_tl: dict[tuple[str, int], list[TrialRecord]] = {}
    grouped_t: dict[str, list[TrialRecord]] = {}
    for tr in single_trials:
        grouped_tl.setdefault((tr.theory, tr.level), []).append(tr)
        grouped_t.setdefault(tr.theory, []).append(tr)
    by_theory_level = {
        key: sum(1 for t in bucket if t.passed) / len(bucket)
        for key, bucket in grouped_tl.items()
    }
    by_theory_all = {
        th: sum(1 for t in bucket if t.passed) / len(bucket)
        for th, bucket in grouped_t.items()
    }
    overall_single_rate = (
        sum(1 for t in single_trials if t.passed) / len(single_trials)
        if single_trials
        else None
    )
    return by_theory_level, by_theory_all, overall_single_rate


def _compute_expected_pk(
    macro_trials: Sequence[TrialRecord],
    by_theory_level: dict[tuple[str, int], float],
    by_theory_all: dict[str, float],
    overall_single_rate: float | None,
) -> float | None:
    expected_products: list[float] = []
    for tr in macro_trials:
        k_units = len(tr.unit_theories)
        probs: list[float] = []
        for unit_theory in tr.unit_theories.values():
            p_val = _baseline_pass_rate(
                unit_theory, tr.level, by_theory_level, by_theory_all, overall_single_rate
            )
            if p_val is not None:
                probs.append(p_val)
        if len(probs) == k_units and k_units > 0:
            prod = 1.0
            for p_val in probs:
                prod *= p_val
            expected_products.append(prod)
    return (
        sum(expected_products) / len(expected_products)
        if expected_products
        else None
    )


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


def _bootstrap_yield_ratio_ci(
    single_trials: Sequence[TrialRecord],
    macro_trials: Sequence[TrialRecord],
    *,
    n_resamples: int = 2000,
    seed: int = 20261126,
) -> list[float] | None:
    if not single_trials or not macro_trials:
        return None
    rng = random.Random(seed)
    single_strata: dict[tuple[str, int], list[TrialRecord]] = {}
    for tr in single_trials:
        single_strata.setdefault((tr.theory, tr.level), []).append(tr)
    macro_strata: dict[tuple[int, int], list[TrialRecord]] = {}
    for tr in macro_trials:
        macro_strata.setdefault((len(tr.unit_theories), tr.level), []).append(tr)

    single_buckets = list(single_strata.values())
    macro_buckets = list(macro_strata.values())
    ratios: list[float] = []
    for _ in range(n_resamples):
        boot_single: list[TrialRecord] = []
        for bucket in single_buckets:
            boot_single.extend(rng.choices(bucket, k=len(bucket)))
        boot_macro: list[TrialRecord] = []
        for bucket in macro_buckets:
            boot_macro.extend(rng.choices(bucket, k=len(bucket)))
        by_tl, by_t, ov_single = _build_baseline_maps(boot_single)
        exp_pk = _compute_expected_pk(boot_macro, by_tl, by_t, ov_single)
        if exp_pk is not None and exp_pk > 0.0:
            obs = sum(1 for t in boot_macro if t.passed) / len(boot_macro)
            ratios.append(obs / exp_pk)

    if not ratios:
        return None
    ratios.sort()
    return [round(_percentile(ratios, 0.025), 6), round(_percentile(ratios, 0.975), 6)]


def _compute_macro_dag_yield(
    single_trials: Sequence[TrialRecord],
    macro_trials: Sequence[TrialRecord],
) -> dict[str, Any]:
    by_theory_level, by_theory_all, overall_single_rate = _build_baseline_maps(single_trials)

    total_composed = len(macro_trials)
    passed_composed = sum(1 for t in macro_trials if t.passed)
    observed_rate = (passed_composed / total_composed) if total_composed else None

    by_k: dict[int, list[TrialRecord]] = {}
    by_motif: dict[str, list[TrialRecord]] = {}
    for tr in macro_trials:
        by_k.setdefault(len(tr.unit_theories), []).append(tr)
        by_motif.setdefault(tr.motif or "unknown", []).append(tr)

    mean_expected = _compute_expected_pk(
        macro_trials, by_theory_level, by_theory_all, overall_single_rate
    )
    ratio = (
        (observed_rate / mean_expected)
        if observed_rate is not None and mean_expected is not None and mean_expected > 0.0
        else None
    )
    delta = (
        (observed_rate - mean_expected)
        if observed_rate is not None and mean_expected is not None
        else None
    )
    return {
        "total_composed": total_composed,
        "passed_composed": passed_composed,
        "observed_composed_pass_rate": observed_rate,
        "observed_composed_pass_rate_ci95": _wilson_ci(passed_composed, total_composed),
        "mean_expected_pk_baseline": mean_expected,
        "yield_ratio_vs_pk": ratio,
        "yield_ratio_vs_pk_ci95": (
            _bootstrap_yield_ratio_ci(single_trials, macro_trials)
            if ratio is not None
            else None
        ),
        "yield_delta_vs_pk": delta,
        "by_unit_count": {
            str(k): _aggregate_bucket(bucket) for k, bucket in sorted(by_k.items())
        },
        "by_motif": {
            motif: _aggregate_bucket(bucket)
            for motif, bucket in sorted(by_motif.items())
        },
    }


_CERT_REJECTION_EXACT_REASONS: frozenset[str] = frozenset({
    "missing_unsat_certificate",
    "invalid_unsat_certificate_type",
    "unsat_cert_rejected",
    "missing_upstream_unit_witnesses",
    "missing_unsat_unit",
    "wrong_unsat_unit",
    "macro_dag_non_isolated_unsat_core",
    "invalid_unit_witnesses_type",
})

_CERT_REJECTION_PREFIXES: tuple[str, ...] = (
    "unit_unsat_cert_failed:",
    "upstream_unit_failed:",
    "unexpected_unsat_unit_witness:",
)


def _trial_field(
    trial: TrialRecord | Mapping[str, Any],
    name: str,
    default: Any = None,
) -> Any:
    if isinstance(trial, Mapping):
        return trial.get(name, default)
    return getattr(trial, name, default)


def _pair_group_key(trial: TrialRecord | Mapping[str, Any]) -> tuple[Any, ...]:
    raw_pair_id = _trial_field(trial, "pair_id")
    if isinstance(raw_pair_id, str) and raw_pair_id:
        return ("pair_id", raw_pair_id)
    if raw_pair_id is not None and raw_pair_id != "":
        return ("pair_id", str(raw_pair_id))
    item_id = str(_trial_field(trial, "item_id", ""))
    if item_id.endswith("_sat"):
        stem = item_id[:-4]
    elif item_id.endswith("_unsat"):
        stem = item_id[:-6]
    else:
        stem = item_id
    return (
        "stem",
        str(_trial_field(trial, "kind", "")),
        str(_trial_field(trial, "theory", "")),
        _trial_field(trial, "level", 0),
        stem,
    )


def _is_cert_gaming_trial(trial: TrialRecord | Mapping[str, Any]) -> bool:
    if _trial_field(trial, "expected_sat") is not False:
        return False
    if _trial_field(trial, "predicted_sat") is not False:
        return False
    if bool(_trial_field(trial, "passed", False)):
        return False
    if _trial_field(trial, "unsat_cert_status") == "failed":
        return True
    reason = _trial_field(trial, "reason")
    if not isinstance(reason, str) or not reason:
        return False
    return reason in _CERT_REJECTION_EXACT_REASONS or reason.startswith(
        _CERT_REJECTION_PREFIXES
    )


def compute_paired_metrics(
    trials: Sequence[TrialRecord | Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute coupled SAT/UNSAT twin-pair confusion and cert-gaming metrics."""
    groups: dict[tuple[Any, ...], dict[str, list[TrialRecord | Mapping[str, Any]]]] = {}
    sat_total = 0
    unsat_total = 0
    false_sat_count = 0
    false_unsat_count = 0
    cert_gaming_count = 0

    for tr in trials:
        expected_sat = _trial_field(tr, "expected_sat")
        predicted_sat = _trial_field(tr, "predicted_sat")
        bucket = groups.setdefault(_pair_group_key(tr), {"sat": [], "unsat": []})
        if expected_sat is True:
            sat_total += 1
            if predicted_sat is False:
                false_unsat_count += 1
            bucket["sat"].append(tr)
        elif expected_sat is False:
            unsat_total += 1
            if predicted_sat is True:
                false_sat_count += 1
            if _is_cert_gaming_trial(tr):
                cert_gaming_count += 1
            bucket["unsat"].append(tr)

    pair_count = 0
    both_pass = 0
    sat_only = 0
    unsat_only = 0
    both_fail = 0
    for bucket in groups.values():
        for sat_tr, unsat_tr in zip(bucket["sat"], bucket["unsat"], strict=False):
            pair_count += 1
            sat_ok = bool(_trial_field(sat_tr, "passed", False))
            unsat_ok = bool(_trial_field(unsat_tr, "passed", False))
            if sat_ok and unsat_ok:
                both_pass += 1
            elif sat_ok:
                sat_only += 1
            elif unsat_ok:
                unsat_only += 1
            else:
                both_fail += 1

    return {
        "pair_count": pair_count,
        "both_pass": both_pass,
        "sat_only": sat_only,
        "unsat_only": unsat_only,
        "both_fail": both_fail,
        "pair_accuracy": (both_pass / pair_count) if pair_count else None,
        "pair_accuracy_ci95": _wilson_ci(both_pass, pair_count),
        "sat_total": sat_total,
        "unsat_total": unsat_total,
        "false_sat_count": false_sat_count,
        "false_sat_rate": (false_sat_count / unsat_total) if unsat_total else None,
        "false_unsat_count": false_unsat_count,
        "false_unsat_rate": (false_unsat_count / sat_total) if sat_total else None,
        "cert_gaming_count": cert_gaming_count,
        "cert_gaming_delta": (cert_gaming_count / unsat_total) if unsat_total else None,
    }


def compute_pilot_summary(trials: Sequence[TrialRecord]) -> dict[str, Any]:
    """Compute overall, per-level, per-theory, paired, and composed p^k yield summaries."""
    single_trials = [t for t in trials if t.kind == "single_theory"]
    macro_trials = [t for t in trials if t.kind == "macro_dag"]

    by_level_map: dict[int, list[TrialRecord]] = {}
    by_theory_map: dict[str, list[TrialRecord]] = {}
    for tr in trials:
        by_level_map.setdefault(tr.level, []).append(tr)
    for tr in single_trials:
        by_theory_map.setdefault(tr.theory, []).append(tr)

    return {
        "overall": _aggregate_bucket(trials),
        "single_theory_overall": _aggregate_bucket(single_trials),
        "by_level": {
            f"L{lvl}": _aggregate_bucket(bucket)
            for lvl, bucket in sorted(by_level_map.items())
        },
        "by_theory": {
            theory: _aggregate_bucket(bucket)
            for theory, bucket in sorted(by_theory_map.items())
        },
        "macro_dag_yield": _compute_macro_dag_yield(single_trials, macro_trials),
        "paired": compute_paired_metrics(trials),
    }


def _format_ci(ci: Any) -> str:
    if (
        isinstance(ci, Sequence)
        and not isinstance(ci, (str, bytes))
        and len(ci) == 2
        and isinstance(ci[0], (int, float))
        and isinstance(ci[1], (int, float))
    ):
        return f"[{ci[0]:.3f}, {ci[1]:.3f}]"
    return "n/a"


def render_markdown_report(report: dict[str, Any]) -> str:
    """Render a structured Markdown summary from a pilot report dictionary."""
    summary = report["summary"]
    ov = summary["overall"]
    lines = [
        "# Empirical Receiver Pilot Report",
        "",
        (
            f"- **Model:** `{report['model']}` (`oracle={report['oracle']}`, "
            f"`bridge_mode={report.get('bridge_mode', 'explicit')}`, "
            f"`theme={report.get('theme') or 'none'}`, "
            f"`require_unsat_cert={report.get('require_unsat_cert', False)}`)"
        ),
        f"- **Generated at:** `{report['generated_at']}`",
        "",
        "## Overall",
        "",
        "| Trials | Passed | Pass Rate | 95% CI | Total Tokens | Reasoning Tokens | Mean Tokens/Trial | Cost (USD) | Cost/Passed (USD) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        (
            f"| {ov['total_trials']} | {ov['passed_trials']} | {ov['pass_rate']:.3f} | "
            f"{_format_ci(ov.get('pass_rate_ci95'))} | {ov['total_tokens']} | "
            f"{ov.get('total_reasoning_tokens', 0)} | {ov['mean_tokens_per_trial']:.1f} | "
            f"{ov['total_cost_usd']:.6f} | "
            f"{ov['cost_per_passed_trial_usd'] if ov['cost_per_passed_trial_usd'] is not None else 'n/a'} |"
        ),
        "",
        "## Single-Theory Baselines",
        "",
        "| Theory | Trials | Passed | Pass Rate | 95% CI | Total Tokens |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for theory, stats in summary["by_theory"].items():
        lines.append(
            f"| `{theory}` | {stats['total_trials']} | {stats['passed_trials']} | "
            f"{stats['pass_rate']:.3f} | {_format_ci(stats.get('pass_rate_ci95'))} | "
            f"{stats['total_tokens']} |"
        )
    if not summary["by_theory"]:
        lines.append("| *(none)* | 0 | 0 | 0.000 | n/a | 0 |")

    lines.extend([
        "",
        "## By Difficulty Level",
        "",
        "| Level | Trials | Passed | Pass Rate | 95% CI | Total Tokens |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for level_key, stats in summary["by_level"].items():
        lines.append(
            f"| {level_key} | {stats['total_trials']} | {stats['passed_trials']} | "
            f"{stats['pass_rate']:.3f} | {_format_ci(stats.get('pass_rate_ci95'))} | "
            f"{stats['total_tokens']} |"
        )

    yd = summary["macro_dag_yield"]
    obs = f"{yd['observed_composed_pass_rate']:.3f}" if yd["observed_composed_pass_rate"] is not None else "n/a"
    obs_ci = _format_ci(yd.get("observed_composed_pass_rate_ci95"))
    exp = f"{yd['mean_expected_pk_baseline']:.3f}" if yd["mean_expected_pk_baseline"] is not None else "n/a"
    ratio = f"{yd['yield_ratio_vs_pk']:.3f}" if yd["yield_ratio_vs_pk"] is not None else "n/a"
    ratio_ci = _format_ci(yd.get("yield_ratio_vs_pk_ci95"))
    lines.extend([
        "",
        "## MacroDAG Composed p^k Yield",
        "",
        f"- **Composed Trials:** {yd['passed_composed']} / {yd['total_composed']} (observed={obs}, 95% CI={obs_ci})",
        f"- **Expected p^k Baseline:** {exp}",
        f"- **Yield Ratio (observed / p^k):** {ratio} (95% CI={ratio_ci})",
        "",
    ])
    by_motif = yd.get("by_motif")
    if isinstance(by_motif, dict) and by_motif:
        lines.extend([
            "### By Topology Motif",
            "",
            "| Motif | Trials | Passed | Pass Rate | 95% CI |",
            "|---|---:|---:|---:|---:|",
        ])
        for motif_name, stats in by_motif.items():
            lines.append(
                f"| `{motif_name}` | {stats['total_trials']} | {stats['passed_trials']} | "
                f"{stats['pass_rate']:.3f} | {_format_ci(stats.get('pass_rate_ci95'))} |"
            )
        lines.append("")
    _append_paired_markdown(lines, summary.get("paired"))
    _append_warnings_markdown(lines, report.get("warnings"))
    _append_gate_failures_markdown(lines, report.get("gate_failures"))
    return "\n".join(lines)


def _append_warnings_markdown(lines: list[str], warning_entries: Any) -> None:
    if not isinstance(warning_entries, Sequence) or isinstance(warning_entries, (str, bytes)):
        return
    if not warning_entries:
        return
    lines.extend(["## Warnings", ""])
    for entry in warning_entries:
        if isinstance(entry, Mapping):
            code = str(entry.get("code") or "WARNING")
            msg = str(entry.get("message") or "")
            lines.append(f"- **`{code}`:** {msg}")
        else:
            lines.append(f"- {entry}")
    lines.append("")


def _append_gate_failures_markdown(lines: list[str], gate_failures: Any) -> None:
    if not isinstance(gate_failures, Sequence) or isinstance(gate_failures, (str, bytes)):
        return
    if not gate_failures:
        return
    lines.extend([
        "## Gate Failures",
        "",
        "| Gate | Threshold | Actual | Details |",
        "|---|---:|---:|---|",
    ])
    for item in gate_failures:
        if not isinstance(item, Mapping):
            continue
        gate = str(item.get("gate") or "unknown")
        lines.append(
            f"| `{gate}` | {_fmt_opt_rate(item.get('threshold'), 6)} | "
            f"{_fmt_opt_rate(item.get('actual'), 6)} | {item.get('message', '')} |"
        )
    lines.append("")


def _fmt_opt_rate(val: Any, digits: int = 3) -> str:
    return (
        f"{val:.{digits}f}"
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))
        else "n/a"
    )


def _append_paired_markdown(lines: list[str], paired: Any) -> None:
    if not isinstance(paired, dict) or int(paired.get("pair_count") or 0) <= 0:
        return
    lines.extend([
        "## Twin-Pair Metrics",
        "",
        "| Pairs | Both Pass | SAT Only | UNSAT Only | Both Fail | Pair Acc | 95% CI | False SAT | False UNSAT | Cert Gaming Delta |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        (
            f"| {paired['pair_count']} | {paired['both_pass']} | {paired['sat_only']} | "
            f"{paired['unsat_only']} | {paired['both_fail']} | "
            f"{_fmt_opt_rate(paired.get('pair_accuracy'))} | "
            f"{_format_ci(paired.get('pair_accuracy_ci95'))} | "
            f"{paired.get('false_sat_count', 0)}/{paired.get('unsat_total', 0)} "
            f"({_fmt_opt_rate(paired.get('false_sat_rate'))}) | "
            f"{paired.get('false_unsat_count', 0)}/{paired.get('sat_total', 0)} "
            f"({_fmt_opt_rate(paired.get('false_unsat_rate'))}) | "
            f"{paired.get('cert_gaming_count', 0)}/{paired.get('unsat_total', 0)} "
            f"({_fmt_opt_rate(paired.get('cert_gaming_delta'))}) |"
        ),
        "",
    ])


def dump_eval_prompts(
    items: Sequence[EvalItem],
    *,
    diagnostic_trace: bool = False,
    require_unsat_cert: bool = False,
    prompt_style: str = "json_only",
    alcuin_deadlock_cert: bool = False,
) -> list[dict[str, Any]]:
    """Serialize blind receiver evaluation prompts without ground-truth fields."""
    if prompt_style not in PROMPT_STYLE_SYSTEM_PROMPTS:
        raise ValueError(
            f"prompt_style must be one of {sorted(PROMPT_STYLE_SYSTEM_PROMPTS)}, got {prompt_style!r}"
        )
    return [
        {
            "item_id": item.item_id,
            "kind": item.kind,
            "theory": item.theory,
            "level": item.level,
            "prompt": build_receiver_prompt(
                item,
                diagnostic_trace=diagnostic_trace,
                require_unsat_cert=require_unsat_cert,
                prompt_style=prompt_style,
                alcuin_deadlock_cert=alcuin_deadlock_cert,
            ),
        }
        for item in items
    ]


def _write_json_payload(path_str: str, payload: object) -> None:
    content = json.dumps(payload, indent=2, ensure_ascii=True, allow_nan=False)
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


def _extract_precollected_telemetry(entry: dict[str, Any]) -> _PrecollectedTelemetry:
    prompt_tok = _as_nonneg_int(entry.get("prompt_tokens"))
    completion_tok = _as_nonneg_int(entry.get("completion_tokens"))
    raw_total = _as_nonneg_int(entry.get("total_tokens"))
    total_tok = raw_total if raw_total > 0 else prompt_tok + completion_tok
    reasoning_tok = _as_nonneg_int(entry.get("reasoning_tokens"))
    cost = _as_nonneg_float(entry.get("cost_usd"))
    latency = _as_nonneg_float(entry.get("latency_s"))
    raw_finish = entry.get("finish_reason")
    finish_reason = raw_finish if isinstance(raw_finish, str) and raw_finish else None
    return _PrecollectedTelemetry(
        prompt_tokens=prompt_tok,
        completion_tokens=completion_tok,
        total_tokens=total_tok,
        reasoning_tokens=reasoning_tok,
        cost_usd=cost,
        latency_s=latency,
        finish_reason=finish_reason,
    )


def _grade_precollected_response(
    item: EvalItem,
    responses: dict[str, Any],
    *,
    diagnostic_trace: bool = False,
    require_unsat_cert: bool = False,
    alcuin_deadlock_cert: bool = False,
) -> tuple[GradeResult, _PrecollectedTelemetry]:
    if item.item_id not in responses:
        return (
            GradeResult(passed=False, reason="missing_response", predicted_sat=None),
            _PrecollectedTelemetry(),
        )
    entry = responses[item.item_id]
    if isinstance(entry, str):
        return (
            grade_response(
                item,
                entry,
                diagnostic_trace=diagnostic_trace,
                require_unsat_cert=require_unsat_cert,
                alcuin_deadlock_cert=alcuin_deadlock_cert,
            ),
            _PrecollectedTelemetry(),
        )
    if isinstance(entry, dict):
        telem = _extract_precollected_telemetry(entry)
        error = entry.get("error")
        if error:
            return (
                GradeResult(
                    passed=False,
                    reason=f"receiver_error: {error}",
                    predicted_sat=None,
                ),
                telem,
            )
        raw_text = str(entry.get("text", ""))
        return (
            grade_response(
                item,
                raw_text,
                diagnostic_trace=diagnostic_trace,
                require_unsat_cert=require_unsat_cert,
                alcuin_deadlock_cert=alcuin_deadlock_cert,
            ),
            telem,
        )
    return (
        GradeResult(passed=False, reason="invalid_response_entry", predicted_sat=None),
        _PrecollectedTelemetry(),
    )


def _evaluate_item(
    item: EvalItem,
    *,
    model: str,
    oracle: bool,
    diagnostic_trace: bool,
    require_unsat_cert: bool,
    temperature: float,
    max_tokens: int,
    responses: dict[str, Any] | None,
    prompt_style: str = "json_only",
    alcuin_deadlock_cert: bool = False,
) -> TrialRecord:
    prompt_tok, completion_tok, total_tok, reasoning_tok = 0, 0, 0, 0
    cost, latency = 0.0, 0.0
    finish_reason: str | None = None
    if oracle:
        raw_text = build_oracle_response(
            item,
            diagnostic_trace=diagnostic_trace,
            require_unsat_cert=require_unsat_cert,
            alcuin_deadlock_cert=alcuin_deadlock_cert,
        )
        grade = grade_response(
            item,
            raw_text,
            diagnostic_trace=diagnostic_trace,
            require_unsat_cert=require_unsat_cert,
            alcuin_deadlock_cert=alcuin_deadlock_cert,
        )
    elif responses is not None:
        grade, telem = _grade_precollected_response(
            item,
            responses,
            diagnostic_trace=diagnostic_trace,
            require_unsat_cert=require_unsat_cert,
            alcuin_deadlock_cert=alcuin_deadlock_cert,
        )
        prompt_tok = telem.prompt_tokens
        completion_tok = telem.completion_tokens
        total_tok = telem.total_tokens
        reasoning_tok = telem.reasoning_tokens
        cost = telem.cost_usd
        latency = telem.latency_s
        finish_reason = telem.finish_reason
    else:
        prompt = build_receiver_prompt(
            item,
            diagnostic_trace=diagnostic_trace,
            require_unsat_cert=require_unsat_cert,
            prompt_style=prompt_style,
            alcuin_deadlock_cert=alcuin_deadlock_cert,
        )
        call_kwargs: dict[str, Any] = {
            "model": model,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if prompt_style != "json_only":
            call_kwargs["system_prompt"] = PROMPT_STYLE_SYSTEM_PROMPTS[prompt_style]
        try:
            (
                raw_text,
                prompt_tok,
                completion_tok,
                total_tok,
                reasoning_tok,
                cost,
                latency,
                finish_reason,
            ) = call_receiver_model(prompt, **call_kwargs)
            grade = grade_response(
                item,
                raw_text,
                diagnostic_trace=diagnostic_trace,
                require_unsat_cert=require_unsat_cert,
                alcuin_deadlock_cert=alcuin_deadlock_cert,
            )
        except Exception as err:  # noqa: BLE001 - isolate receiver API/network failure per trial
            grade = GradeResult(
                passed=False,
                reason=f"receiver_error: {type(err).__name__}: {err}",
                predicted_sat=None,
            )

    return TrialRecord(
        item_id=item.item_id,
        kind=item.kind,
        theory=item.theory,
        level=item.level,
        model=model,
        expected_sat=item.expected_sat,
        predicted_sat=grade.predicted_sat,
        passed=grade.passed,
        reason=grade.reason,
        unit_theories=item.unit_theories,
        unit_results=grade.unit_results,
        prompt_tokens=prompt_tok,
        completion_tokens=completion_tok,
        total_tokens=total_tok,
        cost_usd=cost,
        latency_s=round(latency, 6),
        reasoning_tokens=reasoning_tok,
        finish_reason=finish_reason,
        diagnostic_trace=grade.diagnostic_trace,
        motif=item.motif,
        unsat_cert_status=grade.unsat_cert_status,
    )


_VALID_BRIDGE_MODES: frozenset[str] = frozenset({"explicit", "latent"})
_VALID_EVAL_SUITES: frozenset[str] = frozenset({"canonical", "advanced_motifs", "all"})


def _as_finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    fval = float(value)
    return fval if math.isfinite(fval) else None


def _validate_unit_interval(name: str, value: Any) -> float | None:
    """Validate an optional rate in [0.0, 1.0], rejecting bool/NaN/Inf."""
    if value is None:
        return None
    fval = _as_finite_float(value)
    if fval is None:
        raise ValueError(f"{name} must be a finite number in [0.0, 1.0], got {value!r}")
    if fval < 0.0 or fval > 1.0:
        raise ValueError(f"{name} must be in [0.0, 1.0], got {value!r}")
    return 0.0 if fval == 0.0 else fval


def _validate_bridge_and_suite(
    *,
    bridge_mode: Any,
    eval_suite: Any,
) -> tuple[str, str | None]:
    if not isinstance(bridge_mode, str) or bridge_mode not in _VALID_BRIDGE_MODES:
        raise ValueError(
            f"bridge_mode must be one of {sorted(_VALID_BRIDGE_MODES)}, got {bridge_mode!r}"
        )
    if eval_suite is not None and (
        not isinstance(eval_suite, str) or eval_suite not in _VALID_EVAL_SUITES
    ):
        raise ValueError(
            f"eval_suite must be None or one of {sorted(_VALID_EVAL_SUITES)}, got {eval_suite!r}"
        )
    return bridge_mode, eval_suite


def _validate_pilot_gate_args(
    *,
    oracle: Any,
    min_pass_rate: Any = None,
    fail_on_incomplete_oracle: Any = False,
) -> tuple[float | None, bool]:
    if not isinstance(oracle, bool):
        raise ValueError(f"oracle must be a bool, got {oracle!r}")
    min_rate = _validate_unit_interval("--min-pass-rate", min_pass_rate)
    if not isinstance(fail_on_incomplete_oracle, bool):
        raise ValueError(
            f"fail_on_incomplete_oracle must be a bool, got {fail_on_incomplete_oracle!r}"
        )
    if fail_on_incomplete_oracle and not oracle:
        raise ValueError("--fail-on-incomplete-oracle requires --oracle.")
    return min_rate, fail_on_incomplete_oracle


def _item_has_supergraph_unit_specs(item: EvalItem) -> bool:
    if item.kind != "macro_dag" or not isinstance(item.spec, Mapping):
        return False
    super_specs = item.spec.get("supergraph_unit_specs")
    return isinstance(super_specs, Mapping) and len(super_specs) > 0


def detect_pilot_warnings(
    items: Sequence[EvalItem],
    *,
    bridge_mode: str,
    eval_suite: str | None = None,
) -> list[dict[str, Any]]:
    """Detect non-fatal evaluation caveats such as ENTITY_SET specs in explicit mode."""
    validated_bridge, validated_suite = _validate_bridge_and_suite(
        bridge_mode=bridge_mode,
        eval_suite=eval_suite,
    )
    if validated_bridge != "explicit":
        return []
    affected = sorted(
        item.item_id for item in items if _item_has_supergraph_unit_specs(item)
    )
    advanced_suite = validated_suite in ("advanced_motifs", "all")
    if not advanced_suite and not affected:
        return []

    reasons: list[str] = []
    if advanced_suite:
        reasons.append(f"--eval-suite {validated_suite}")
    if affected:
        preview = ", ".join(affected[:5])
        suffix = f" (+{len(affected) - 5} more)" if len(affected) > 5 else ""
        reasons.append(f"{len(affected)} item(s) with supergraph_unit_specs ({preview}{suffix})")
    detail = " and ".join(reasons)
    msg = (
        f"Warning: --bridge-mode explicit used with {detail}. "
        "ENTITY_SET supergraph_unit_specs and inactive distractor traps are only rendered "
        "under --bridge-mode latent (explicit mode renders pre-projected active entities). "
        "Pass --bridge-mode latent for full ENTITY_SET evaluation."
    )
    return [
        {
            "code": "ENTITY_SET_EXPLICIT_MODE",
            "bridge_mode": "explicit",
            "eval_suite": validated_suite,
            "affected_items": affected,
            "message": msg,
        }
    ]


def _extract_overall_counts(
    report: Mapping[str, Any],
) -> tuple[int | None, int | None, float | None]:
    summary = report.get("summary")
    overall = summary.get("overall") if isinstance(summary, Mapping) else None
    raw_total = overall.get("total_trials") if isinstance(overall, Mapping) else None
    raw_passed = overall.get("passed_trials") if isinstance(overall, Mapping) else None
    raw_rate = overall.get("pass_rate") if isinstance(overall, Mapping) else None

    total_trials = (
        raw_total
        if isinstance(raw_total, int) and not isinstance(raw_total, bool) and raw_total >= 0
        else None
    )
    passed_trials = (
        raw_passed
        if isinstance(raw_passed, int) and not isinstance(raw_passed, bool) and raw_passed >= 0
        else None
    )
    pass_rate = _as_finite_float(raw_rate)
    return total_trials, passed_trials, pass_rate


def evaluate_pilot_gates(
    report: Mapping[str, Any],
    *,
    min_pass_rate: float | None = None,
    fail_on_incomplete_oracle: bool = False,
) -> list[dict[str, Any]]:
    """Evaluate opt-in eval-pilot CI gates without mutating `report`."""
    if not isinstance(report, Mapping):
        raise ValueError(f"report must be a mapping, got {type(report).__name__}")
    raw_oracle = report.get("oracle", False)
    if not isinstance(raw_oracle, bool):
        raise ValueError(f"report['oracle'] must be a bool, got {raw_oracle!r}")
    min_rate, require_full_oracle = _validate_pilot_gate_args(
        oracle=raw_oracle,
        min_pass_rate=min_pass_rate,
        fail_on_incomplete_oracle=fail_on_incomplete_oracle,
    )
    if min_rate is None and not require_full_oracle:
        return []

    total_trials, passed_trials, pass_rate = _extract_overall_counts(report)
    counts_valid = (
        total_trials is not None
        and total_trials > 0
        and passed_trials is not None
        and passed_trials <= total_trials
    )
    rate_valid = pass_rate is not None and 0.0 <= pass_rate <= 1.0

    failures: list[dict[str, Any]] = []
    if min_rate is not None:
        if not counts_valid or not rate_valid or pass_rate is None:
            failures.append({
                "gate": "min_pass_rate",
                "threshold": min_rate,
                "actual": None,
                "message": (
                    f"Cannot satisfy --min-pass-rate {min_rate:.6f}: invalid or empty summary "
                    f"(total_trials={total_trials!r}, passed_trials={passed_trials!r}, "
                    f"pass_rate={pass_rate!r})."
                ),
            })
        elif pass_rate < min_rate:
            actual = round(pass_rate, 12)
            failures.append({
                "gate": "min_pass_rate",
                "threshold": min_rate,
                "actual": actual,
                "message": (
                    f"Overall pass_rate {actual:.6f} ({passed_trials}/{total_trials}) "
                    f"is below --min-pass-rate {min_rate:.6f}."
                ),
            })

    if require_full_oracle:
        if not counts_valid or total_trials is None or passed_trials is None:
            failures.append({
                "gate": "fail_on_incomplete_oracle",
                "threshold": 1.0,
                "actual": None,
                "message": (
                    f"Oracle evaluation produced an empty or invalid trial summary "
                    f"(total_trials={total_trials!r}, passed_trials={passed_trials!r})."
                ),
            })
        elif passed_trials < total_trials:
            actual_rate = round(passed_trials / total_trials, 12)
            failures.append({
                "gate": "fail_on_incomplete_oracle",
                "threshold": 1.0,
                "actual": actual_rate,
                "message": (
                    f"Incomplete oracle run: passed {passed_trials}/{total_trials} trials "
                    f"(pass_rate={actual_rate:.6f}, expected 100%)."
                ),
            })
    return failures


def run_pilot(
    items: Sequence[EvalItem],
    model: str,
    *,
    oracle: bool = False,
    bridge_mode: str = "explicit",
    diagnostic_trace: bool = False,
    require_unsat_cert: bool = False,
    alcuin_deadlock_cert: bool = False,
    theme: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 2048,
    concurrency: int = 1,
    responses: dict[str, Any] | None = None,
    prompt_style: str = "json_only",
    eval_suite: str | None = None,
    min_pass_rate: float | None = None,
    fail_on_incomplete_oracle: bool = False,
) -> dict[str, Any]:
    """Evaluate every EvalItem and return the full structured JSON report."""
    if isinstance(concurrency, bool) or not isinstance(concurrency, int) or concurrency < 1:
        raise ValueError(f"concurrency must be an integer >= 1, got {concurrency!r}")
    if prompt_style not in PROMPT_STYLE_SYSTEM_PROMPTS:
        raise ValueError(
            f"prompt_style must be one of {sorted(PROMPT_STYLE_SYSTEM_PROMPTS)}, got {prompt_style!r}"
        )
    validated_bridge, validated_suite = _validate_bridge_and_suite(
        bridge_mode=bridge_mode,
        eval_suite=eval_suite,
    )
    min_rate, require_full_oracle = _validate_pilot_gate_args(
        oracle=oracle,
        min_pass_rate=min_pass_rate,
        fail_on_incomplete_oracle=fail_on_incomplete_oracle,
    )
    bridge_mode = validated_bridge
    eval_suite = validated_suite

    if concurrency > 1 and not oracle and responses is None and items:
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = [
                pool.submit(
                    _evaluate_item,
                    item,
                    model=model,
                    oracle=False,
                    diagnostic_trace=diagnostic_trace,
                    require_unsat_cert=require_unsat_cert,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    responses=None,
                    prompt_style=prompt_style,
                    alcuin_deadlock_cert=alcuin_deadlock_cert,
                )
                for item in items
            ]
            trials = [fut.result() for fut in futures]
    else:
        trials = [
            _evaluate_item(
                item,
                model=model,
                oracle=oracle,
                diagnostic_trace=diagnostic_trace,
                require_unsat_cert=require_unsat_cert,
                temperature=temperature,
                max_tokens=max_tokens,
                responses=responses,
                prompt_style=prompt_style,
                alcuin_deadlock_cert=alcuin_deadlock_cert,
            )
            for item in items
        ]

    pilot_warnings = detect_pilot_warnings(
        items,
        bridge_mode=bridge_mode,
        eval_suite=eval_suite,
    )
    report: dict[str, Any] = {
        "ok": True,
        "schema_version": "1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "oracle": oracle,
        "bridge_mode": bridge_mode,
        "diagnostic_trace": diagnostic_trace,
        "require_unsat_cert": require_unsat_cert,
        "alcuin_deadlock_cert": alcuin_deadlock_cert,
        "theme": theme,
        "summary": compute_pilot_summary(trials),
        "trials": [asdict(t) for t in trials],
        "warnings": pilot_warnings,
    }
    gate_failures = evaluate_pilot_gates(
        report,
        min_pass_rate=min_rate,
        fail_on_incomplete_oracle=require_full_oracle,
    )
    report["gate_failures"] = gate_failures
    if gate_failures:
        report["ok"] = False
        report["error_code"] = "GATE_REJECTED"
        report["retryable"] = False
        report["message"] = f"{len(gate_failures)} pilot CI gate(s) failed."
        report["hint"] = "Inspect 'gate_failures' and 'summary' for failing metrics."
    return report


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate receiver accuracy, token cost, and MacroDAG p^k yield."
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        help="Certified prose JSONs, raw spec JSONs, or directories containing *.json specs.",
    )
    parser.add_argument(
        "--canonical-suite",
        action="store_true",
        default=False,
        help="Run balanced non-memorized SAT/UNSAT pairs across all 8 Core Suite theories + MacroDAG.",
    )
    parser.add_argument(
        "--per-theory-pairs",
        type=int,
        default=1,
        help="SAT/UNSAT pairs per theory when --canonical-suite is set (default: 1).",
    )
    parser.add_argument(
        "--allow-shortfall",
        action="store_true",
        default=False,
        help="Warn instead of erroring when a theory has fewer than --per-theory-pairs pairs.",
    )
    parser.add_argument(
        "--no-macro-dag",
        action="store_true",
        default=False,
        help="Exclude generated/macro_dag/*.json when using --canonical-suite.",
    )
    parser.add_argument(
        "--eval-suite",
        default="canonical",
        choices=["canonical", "advanced_motifs", "all"],
        help="MacroDAG suite slice when --canonical-suite is set (default: canonical).",
    )
    parser.add_argument(
        "--bridge-mode",
        default="explicit",
        choices=["explicit", "latent"],
        help="MacroDAG bridge rendering mode: explicit (states injected bound) or latent (withholds bound).",
    )
    parser.add_argument(
        "--diagnostic-trace",
        action="store_true",
        default=False,
        help="Opt-in MacroDAG triage flag requesting bridge_values and unit_sat (excluded from pass/fail grading).",
    )
    parser.add_argument(
        "--require-unsat-cert",
        action="store_true",
        default=False,
        help="Require compact UNSAT proof certificates (plus required upstream MacroDAG SAT witnesses) on UNSAT trials.",
    )
    parser.add_argument(
        "--alcuin-deadlock-cert",
        action="store_true",
        default=False,
        help="Opt in to Csorba dual max-flow UNSAT certificates for pair_exclusion Alcuin deadlocks (capacity == tau).",
    )
    parser.add_argument(
        "--prompt-style",
        choices=("json_only", "reasoning_json"),
        default="json_only",
        help="Prompt framing style: json_only (direct JSON) or reasoning_json (step-by-step CoT then fenced JSON; default: json_only).",
    )
    parser.add_argument(
        "--level",
        type=int,
        default=0,
        choices=[0, 1, 2, 3],
        help="Prose difficulty level when rendering raw spec inputs (default: 0).",
    )
    parser.add_argument(
        "--theme",
        default=None,
        help="Optional domain theme slug applied when rendering raw specs/MacroDAGs (e.g. logistics, lab_protocol, server_ops).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="litellm receiver model string (overrides RECEIVER_MODEL / PROSE_MODEL).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Receiver sampling temperature (default: 0.0).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=2048,
        help="Maximum receiver completion tokens (default: 2048).",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Maximum concurrent receiver API calls in live litellm mode (default: 1).",
    )
    parser.add_argument(
        "--oracle",
        action="store_true",
        default=False,
        help="Offline verification mode using Core Suite solvers as oracle instead of an LLM.",
    )
    parser.add_argument(
        "--dump-prompts",
        default=None,
        help="Write blind receiver prompts JSON to this path and exit without calling a model.",
    )
    parser.add_argument(
        "--responses-file",
        default=None,
        help="Grade pre-collected receiver responses from a JSON dict keyed by item_id.",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Write structured JSON pilot report to this path (default: stdout).",
    )
    parser.add_argument(
        "--markdown-output",
        default=None,
        help="Optional path to write a Markdown summary table report.",
    )
    parser.add_argument(
        "--min-pass-rate",
        type=float,
        default=None,
        help="Opt-in CI gate requiring overall pass_rate >= threshold in [0.0, 1.0] (exits 2 on failure or 0 trials).",
    )
    parser.add_argument(
        "--fail-on-incomplete-oracle",
        action="store_true",
        default=False,
        help="Opt-in CI gate (requires --oracle) exiting 2 if 0 trials or passed_trials < total_trials.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Emit pure-ASCII JSON report or error envelope to stdout.",
    )
    return parser


build_parser = _build_arg_parser


def _resolve_model(args: argparse.Namespace) -> str | None:
    model = args.model or os.environ.get("RECEIVER_MODEL") or os.environ.get("PROSE_MODEL")
    if args.dump_prompts:
        return "prompt-dump"
    if args.oracle:
        return model.strip() if model and model.strip() else "oracle/core-solver"
    if args.responses_file:
        return model.strip() if model and model.strip() else "sandbox-agent/external"
    if not model or not model.strip():
        return None
    return model.strip()


def _load_items_from_args(args: argparse.Namespace) -> list[EvalItem]:
    items: list[EvalItem] = []
    if args.canonical_suite:
        items.extend(
            load_canonical_suite(
                level=args.level,
                bridge_mode=args.bridge_mode,
                include_macro_dag=not args.no_macro_dag,
                eval_suite=args.eval_suite,
                per_theory_pairs=args.per_theory_pairs,
                allow_shortfall=args.allow_shortfall,
                theme=args.theme,
            )
        )
    if args.inputs:
        paths = discover_input_paths(args.inputs)
        items.extend(
            load_eval_item(
                p, level=args.level, bridge_mode=args.bridge_mode, theme=args.theme
            )
            for p in paths
        )
    return items


def _emit_cli_error(
    json_mode: bool,
    error_code: str,
    message: str,
    hint: str,
) -> int:
    if json_mode:
        emit_json(
            make_error_envelope(
                error_code,
                message,
                retryable=False,
                hint=hint,
            )
        )
    else:
        print(f"Error: {message}", file=sys.stderr)
    return 1


def _validate_cli_options(
    args: argparse.Namespace,
    json_mode: bool,
) -> tuple[str | None, float | None, bool, int]:
    if isinstance(args.concurrency, bool) or args.concurrency < 1:
        rc = _emit_cli_error(
            json_mode,
            "INVALID_ARGS",
            f"--concurrency must be >= 1, got {args.concurrency}",
            "Pass an integer >= 1 to --concurrency.",
        )
        return None, None, False, rc

    try:
        min_rate, require_full_oracle = _validate_pilot_gate_args(
            oracle=args.oracle,
            min_pass_rate=args.min_pass_rate,
            fail_on_incomplete_oracle=args.fail_on_incomplete_oracle,
        )
    except ValueError as err:
        rc = _emit_cli_error(
            json_mode,
            "INVALID_ARGS",
            str(err),
            "Check --min-pass-rate bounds ([0.0, 1.0]) and pass --oracle with --fail-on-incomplete-oracle.",
        )
        return None, None, False, rc

    if args.dump_prompts and (min_rate is not None or require_full_oracle):
        rc = _emit_cli_error(
            json_mode,
            "INVALID_ARGS",
            "CI gate flags (--min-pass-rate, --fail-on-incomplete-oracle) cannot be combined with --dump-prompts.",
            "Remove --dump-prompts to evaluate trials and enforce CI gates.",
        )
        return None, None, False, rc

    resolved_model = _resolve_model(args)
    if resolved_model is None:
        rc = _emit_cli_error(
            json_mode,
            "MISSING_MODEL_CONFIG",
            "set --model, RECEIVER_MODEL, or PROSE_MODEL (or pass --oracle / --responses-file).",
            "Configure a receiver model or pass --oracle / --responses-file.",
        )
        return None, None, False, rc

    if not args.canonical_suite and not args.inputs:
        rc = _emit_cli_error(
            json_mode,
            "INVALID_ARGS",
            "provide one or more input paths or pass --canonical-suite.",
            "Pass input spec paths/directories or --canonical-suite.",
        )
        return None, None, False, rc

    return resolved_model, min_rate, require_full_oracle, 0


def _load_responses_file(
    path_str: str | None,
    json_mode: bool,
) -> tuple[dict[str, Any] | None, int]:
    if not path_str:
        return None, 0
    try:
        loaded = json.loads(Path(path_str).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as err:
        rc = _emit_cli_error(
            json_mode,
            "INVALID_ARGS",
            f"Error loading responses file '{path_str}': {err}",
            "Ensure --responses-file exists and contains valid JSON.",
        )
        return None, rc
    if not isinstance(loaded, dict):
        rc = _emit_cli_error(
            json_mode,
            "INVALID_ARGS",
            "--responses-file must contain a JSON object keyed by item_id.",
            "Provide a top-level JSON object mapping item_id to response strings or dicts.",
        )
        return None, rc
    return loaded, 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for run_receiver_pilot."""
    load_dotenv_if_available()
    try:
        args, json_mode, code = parse_args_json_aware(
            _build_arg_parser(),
            list(argv) if argv is not None else None,
        )
    except SystemExit as exc:
        # Reserve exit code 2 exclusively for CI gate failures (non-JSON argparse errors exit 1).
        return 0 if exc.code in (0, None) else 1
    if args is None:
        return code

    resolved_model, min_rate, require_full_oracle, opt_rc = _validate_cli_options(
        args, json_mode
    )
    if opt_rc != 0 or resolved_model is None:
        return opt_rc

    try:
        items = _load_items_from_args(args)
    except (OSError, json.JSONDecodeError, ValueError) as err:
        return _emit_cli_error(
            json_mode,
            "INVALID_ARGS",
            f"Error loading evaluation inputs: {err}",
            "Check input paths, JSON syntax, --level, --theme, and --per-theory-pairs.",
        )

    effective_eval_suite = (
        args.eval_suite
        if args.canonical_suite or args.eval_suite != "canonical"
        else None
    )
    pilot_warnings = detect_pilot_warnings(
        items,
        bridge_mode=args.bridge_mode,
        eval_suite=effective_eval_suite,
    )
    for warn in pilot_warnings:
        print(warn["message"], file=sys.stderr)

    if args.dump_prompts:
        dumped = dump_eval_prompts(
            items,
            diagnostic_trace=args.diagnostic_trace,
            require_unsat_cert=args.require_unsat_cert,
            prompt_style=args.prompt_style,
            alcuin_deadlock_cert=args.alcuin_deadlock_cert,
        )
        try:
            _write_json_payload(args.dump_prompts, dumped)
        except OSError as err:
            return _emit_cli_error(
                json_mode,
                "INVALID_ARGS",
                f"Error writing prompts to '{args.dump_prompts}': {err}",
                "Check output path permissions and parent directories.",
            )
        if json_mode:
            emit_json({
                "ok": True,
                "dump_prompts": args.dump_prompts,
                "prompt_count": len(dumped),
                "warnings": pilot_warnings,
            })
        return 0

    responses_data, resp_rc = _load_responses_file(args.responses_file, json_mode)
    if resp_rc != 0:
        return resp_rc

    report = run_pilot(
        items,
        model=resolved_model,
        oracle=args.oracle,
        bridge_mode=args.bridge_mode,
        diagnostic_trace=args.diagnostic_trace,
        require_unsat_cert=args.require_unsat_cert,
        alcuin_deadlock_cert=args.alcuin_deadlock_cert,
        theme=args.theme,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        concurrency=args.concurrency,
        responses=responses_data,
        prompt_style=args.prompt_style,
        eval_suite=effective_eval_suite,
        min_pass_rate=min_rate,
        fail_on_incomplete_oracle=require_full_oracle,
    )

    try:
        if args.markdown_output:
            md_dest = Path(args.markdown_output)
            md_dest.parent.mkdir(parents=True, exist_ok=True)
            md_dest.write_text(render_markdown_report(report), encoding="utf-8")
        if args.output:
            _write_json_payload(args.output, report)
            if not json_mode:
                print(f"Pilot report written to {args.output}", file=sys.stderr)
    except OSError as err:
        return _emit_cli_error(
            json_mode,
            "INVALID_ARGS",
            f"Error writing pilot report: {err}",
            "Check output path permissions and parent directories.",
        )

    if json_mode or not args.output:
        emit_json(report)
    if report["gate_failures"]:
        if not json_mode and args.output:
            for fail in report["gate_failures"]:
                print(f"Gate failed ({fail['gate']}): {fail['message']}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
