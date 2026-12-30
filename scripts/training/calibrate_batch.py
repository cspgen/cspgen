"""Deterministic next-batch calibration from an eval-pilot report.

Maps per-theory and per-motif pass rates to `build-training-batch` configurations
aimed at the 30%-70% pass-rate band. Difficulty is adjusted through problem-side
knobs only (instance size, bound tightness, bridge dependency). Prose levels and
prompt style belong to a separate axis and are carried through unchanged.
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, TypeGuard

from cspgen._cli_envelope import emit_json, make_error_envelope, parse_args_json_aware
from scripts.eval.run_receiver_pilot import _wilson_ci, _write_json_payload
from scripts.training.build_curriculum_dataset import (
    ALL_SINGLE_THEORIES,
    DEFAULT_DEFICIT_RANGE,
    DEFAULT_SLACK_RANGE,
    MACRO_DAG_MOTIFS,
    PROMPT_STYLE_SYSTEM_PROMPTS,
    _parse_csv_tuple,
    _parse_int_range,
    _parse_int_tuple,
    _validate_numeric_and_render_options,
)
from scripts.training.build_curriculum_dataset import build_parser as _builder_parser

SCHEMA_VERSION = "1"
FRONTIER_SIZE_PROFILE = "frontier"
# Easiest to hardest.
SIZE_PROFILE_LADDER: tuple[str, ...] = ("eval_matched", "default", FRONTIER_SIZE_PROFILE)
BRIDGE_MODE_LADDER: tuple[tuple[str, ...], ...] = (
    ("explicit",),
    ("explicit", "latent"),
    ("latent",),
)

# Below 10 trials the "< 10%" band can only mean "zero passes".
DEFAULT_MIN_TRIALS = 10
DEFAULT_OUTPUT_ROOT = "generated/training_next"

_HARDER = 1
_EASIER = -1

# band -> (direction, rungs)
_BAND_MOVES: dict[str, tuple[int, int]] = {
    "collapsed": (_EASIER, 2),
    "below_band": (_EASIER, 1),
    "in_band": (0, 0),
    "above_band": (_HARDER, 1),
    "saturated": (_HARDER, 2),
    "insufficient_data": (0, 0),
}

# These theories draw the same sizes under eval_matched and default.
_SAME_SIZE_BELOW_FRONTIER: frozenset[str] = frozenset(
    {"pair_exclusion", "binary_clause_logic", "temporal_clause_logic"}
)

# A bound range is a rung only where tightening it leaves the sampled size targets
# alone. For the other scalar theories the builder derives instance size from the
# same slack/deficit draw, so a tighter bound also yields a smaller puzzle and the
# net direction is not known.
_THEORY_RANGE_KNOBS: dict[str, tuple[str, ...]] = {
    "bipartite_vertex_cover": ("slack_range",),
    "critical_path_scheduling": ("slack_range", "deficit_range"),
}

# Largest deficit each skeleton honours, in builder skeleton order (None: no cap).
# Only motifs with a critical_path_scheduling sink are listed: there the deficit
# moves the UNSAT deadline without changing the graph.
_MOTIF_DEFICIT_CAPS: dict[str, tuple[int | None, ...]] = {
    "linear_2": (1, None, 2, 1, 1, 1, 1, 1),
    "fan_in": (2,),
    "negative_scale": (None, 2, 1),
}

_RANGE_EASIEST_HI: dict[str, int] = {
    "slack_range": DEFAULT_SLACK_RANGE[1],
    "deficit_range": DEFAULT_DEFICIT_RANGE[1],
}
_RANGE_MINIMUM: dict[str, int] = {"slack_range": 0, "deficit_range": 1}

_INFRA_REASONS: frozenset[str] = frozenset(
    {"receiver_error", "missing_response", "invalid_response_entry"}
)
_FORMAT_REASONS: frozenset[str] = frozenset({"parse_error", "invalid_sat_flag"})

_LIST_SETTINGS: frozenset[str] = frozenset({"levels", "themes", "bridge_modes"})
_BOOL_SETTINGS: frozenset[str] = frozenset(
    {"check_nontriviality", "include_rlvr_fields", "require_unsat_cert"}
)
_INT_SETTINGS: frozenset[str] = frozenset(
    {"seed", "pairs_per_theory", "pairs_per_motif", "shard_size", "max_attempts_per_pair"}
)
_MANIFEST_SETTINGS: tuple[str, ...] = (
    "seed",
    "slack_range",
    "deficit_range",
    "levels",
    "themes",
    "bridge_modes",
    "shard_size",
    "format",
    "check_nontriviality",
    "include_rlvr_fields",
    "export_format",
    "twin_split",
    "require_unsat_cert",
    "prompt_style",
    "size_profile",
    "max_prompt_chars",
)


class CalibrationError(ValueError):
    """Report or settings that cannot be calibrated from safely."""


# ---------------------------------------------------------------------------
# Builder settings
# ---------------------------------------------------------------------------


def default_settings() -> dict[str, Any]:
    """Return build-training-batch's own defaults as normalized Python values."""
    ns = vars(_builder_parser().parse_args([]))
    settings = {
        key: val for key, val in ns.items() if key not in ("theories", "motifs", "output_dir")
    }
    settings["levels"] = _parse_int_tuple(settings["levels"], "--levels")
    settings["themes"] = _parse_csv_tuple(settings["themes"], "--themes")
    settings["bridge_modes"] = _parse_csv_tuple(settings["bridge_modes"], "--bridge-modes")
    return settings


def _is_int(val: Any) -> TypeGuard[int]:
    return isinstance(val, int) and not isinstance(val, bool)


def _check_setting_type(key: str, val: Any) -> Any:
    """Type-check one builder setting and normalize sequences to tuples."""
    if key in ("slack_range", "deficit_range"):
        if not isinstance(val, (list, tuple)) or len(val) != 2 or not all(map(_is_int, val)):
            raise CalibrationError(f"{key} must be two integers, got {val!r}")
        return tuple(val)
    if key in _LIST_SETTINGS:
        ok = _is_int if key == "levels" else lambda item: isinstance(item, str)
        if not isinstance(val, (list, tuple)) or not all(ok(item) for item in val):
            raise CalibrationError(f"{key} must be a list of valid entries, got {val!r}")
        return tuple(val)
    if key in _BOOL_SETTINGS:
        if not isinstance(val, bool):
            raise CalibrationError(f"{key} must be a boolean, got {val!r}")
    elif key in _INT_SETTINGS:
        if not _is_int(val):
            raise CalibrationError(f"{key} must be an integer, got {val!r}")
    elif key == "max_prompt_chars":
        if val is not None and (not _is_int(val) or val <= 0):
            raise CalibrationError(f"{key} must be a positive integer or null, got {val!r}")
    elif not isinstance(val, str):
        raise CalibrationError(f"{key} must be a string, got {val!r}")
    return val


def resolve_settings(overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Merge overrides onto the builder defaults and validate the result."""
    settings = default_settings()
    for key, val in (overrides or {}).items():
        if key not in settings:
            raise CalibrationError(f"Unknown build-training-batch setting: {key!r}")
        settings[key] = _check_setting_type(key, val)
    if settings["size_profile"] not in SIZE_PROFILE_LADDER:
        raise CalibrationError(
            f"size_profile must be one of {list(SIZE_PROFILE_LADDER)}, "
            f"got {settings['size_profile']!r}"
        )
    if settings["pairs_per_theory"] < 1 or settings["pairs_per_motif"] < 1:
        raise CalibrationError("pairs_per_theory and pairs_per_motif must be >= 1")
    try:
        _validate_numeric_and_render_options(
            output_format=settings["format"],
            **{
                key: settings[key]
                for key in (
                    "pairs_per_theory",
                    "pairs_per_motif",
                    "slack_range",
                    "deficit_range",
                    "levels",
                    "themes",
                    "bridge_modes",
                    "shard_size",
                    "max_attempts_per_pair",
                    "export_format",
                    "twin_split",
                    "prompt_style",
                )
            },
        )
    except ValueError as err:
        raise CalibrationError(str(err)) from err
    return settings


def settings_from_manifest(manifest: Any) -> dict[str, Any]:
    """Recover builder settings from a build-training-batch manifest.json payload."""
    if not isinstance(manifest, dict) or manifest.get("mode") != "training":
        raise CalibrationError(
            "build manifest must be a manifest.json object written by build-training-batch"
        )
    missing = [key for key in _MANIFEST_SETTINGS if key not in manifest]
    if missing:
        raise CalibrationError(f"build manifest is missing settings: {', '.join(missing)}")
    settings = {key: manifest[key] for key in _MANIFEST_SETTINGS}

    counts = manifest.get("counts_by_slice")
    if not isinstance(counts, dict):
        raise CalibrationError("build manifest is missing 'counts_by_slice'")
    for prefix, key in (("single_theory:", "pairs_per_theory"), ("macro_dag:", "pairs_per_motif")):
        records = {val for name, val in counts.items() if name.startswith(prefix)}
        if not records:
            continue
        count = records.pop()
        if records or not _is_int(count) or count < 2 or count % 2:
            raise CalibrationError(f"build manifest has inconsistent {prefix}* counts")
        settings[key] = count // 2
    return settings


def _csv(val: Sequence[Any]) -> str:
    return ",".join(str(item) for item in val)


def _build_config(
    settings: Mapping[str, Any],
    theories: Sequence[str],
    motifs: Sequence[str],
    output_dir: str,
) -> dict[str, Any]:
    """Render settings as a build-training-batch input_schema object."""
    values = {
        **settings,
        "pairs_per_theory": settings["pairs_per_theory"] if theories else 0,
        "pairs_per_motif": settings["pairs_per_motif"] if motifs else 0,
        "theories": tuple(theories) or None,
        "motifs": tuple(motifs) or None,
        "output_dir": output_dir,
    }
    if motifs:
        # The builder rejects a prompt cap together with MacroDAG slices.
        values["max_prompt_chars"] = None
    return {
        key: _csv(values[key]) if isinstance(values[key], tuple) else values[key]
        for key in vars(_builder_parser().parse_args([]))
        if values[key] is not None
    }


def _config_argv(config: Mapping[str, Any]) -> list[str]:
    argv = ["python3", "-m", "cspgen", "build-training-batch"]
    for key, val in config.items():
        flag = key.replace("_", "-")
        if isinstance(val, bool):
            argv.append(f"--{flag}" if val else f"--no-{flag}")
        else:
            argv.append(f"--{flag}={val}")
    return argv


# ---------------------------------------------------------------------------
# Difficulty ladder
# ---------------------------------------------------------------------------


def _size_rung_differs(name: str, old: str, new: str, settings: Mapping[str, Any]) -> bool:
    """Return True iff the two size profiles sample different sizes for this theory."""
    if old == new:
        return False
    if FRONTIER_SIZE_PROFILE in (old, new):
        return True
    if name in _SAME_SIZE_BELOW_FRONTIER:
        return False
    if name == "bipartite_vertex_cover":
        # Both profiles start at target_tau = 2 * deficit once deficit >= 2.
        return settings["deficit_range"][0] == 1
    if name == "parallel_workflow_cover":
        # With slack >= 1, Gate 4 headroom sets the size under both profiles.
        return settings["slack_range"][0] == 0
    return True


def _next_size_profile(name: str, settings: Mapping[str, Any], direction: int) -> str | None:
    current = settings["size_profile"]
    idx = SIZE_PROFILE_LADDER.index(current) + direction
    while 0 <= idx < len(SIZE_PROFILE_LADDER):
        if _size_rung_differs(name, current, SIZE_PROFILE_LADDER[idx], settings):
            return SIZE_PROFILE_LADDER[idx]
        idx += direction
    return None


def _next_bridge_modes(settings: Mapping[str, Any], direction: int) -> tuple[str, ...] | None:
    current = tuple(sorted(set(settings["bridge_modes"])))
    idx = BRIDGE_MODE_LADDER.index(current) + direction
    if 0 < idx < len(BRIDGE_MODE_LADDER) - 1 and settings["pairs_per_motif"] < 2:
        # A single pair renders one bridge mode, so the mixed rung may change nothing.
        idx += direction
    return BRIDGE_MODE_LADDER[idx] if 0 <= idx < len(BRIDGE_MODE_LADDER) else None


def _step_range(knob: str, current: tuple[int, int], direction: int) -> tuple[int, int] | None:
    """Move an inclusive range one rung; smaller slack or deficit is tighter (harder)."""
    lo, hi = current
    if direction == _HARDER:
        if lo < hi:
            return lo, hi - 1
        return (lo - 1, hi - 1) if lo > _RANGE_MINIMUM[knob] else None
    if lo < hi:
        return lo + 1, hi
    return (lo + 1, hi + 1) if hi < _RANGE_EASIEST_HI[knob] else None


def _effective_ranges(
    kind: str, name: str, value: tuple[int, int], pairs: int
) -> tuple[tuple[int, int], ...]:
    """Return the ranges the builder really samples from after per-skeleton clamping."""
    if kind == "single_theory":
        return (value,)
    caps = _MOTIF_DEFICIT_CAPS[name][:pairs]
    return tuple(
        value if cap is None else (min(value[0], cap), min(value[1], cap)) for cap in caps
    )


def _next_range(
    kind: str, name: str, knob: str, settings: Mapping[str, Any], direction: int
) -> tuple[int, int] | None:
    pairs = settings["pairs_per_motif"]
    current: tuple[int, int] = settings[knob]
    baseline = _effective_ranges(kind, name, current, pairs)
    candidate = _step_range(knob, current, direction)
    while candidate is not None:
        if _effective_ranges(kind, name, candidate, pairs) != baseline:
            return candidate
        candidate = _step_range(knob, candidate, direction)
    return None


def _slice_knobs(kind: str, name: str) -> tuple[str, ...]:
    """Ordered ladder knobs that really affect this slice, coarsest first."""
    if kind == "single_theory":
        return ("size_profile", *_THEORY_RANGE_KNOBS.get(name, ()))
    return ("bridge_modes", *(("deficit_range",) if name in _MOTIF_DEFICIT_CAPS else ()))


def _next_value(
    kind: str, name: str, knob: str, settings: Mapping[str, Any], direction: int
) -> Any:
    if knob == "size_profile":
        return _next_size_profile(name, settings, direction)
    if knob == "bridge_modes":
        return _next_bridge_modes(settings, direction)
    return _next_range(kind, name, knob, settings, direction)


def climb_ladder(
    kind: str, name: str, settings: Mapping[str, Any], direction: int, rungs: int
) -> tuple[dict[str, Any], int]:
    """Apply up to `rungs` effective moves, one per knob before revisiting a knob."""
    moved = dict(settings)
    applied = 0
    knobs = _slice_knobs(kind, name)
    while applied < rungs:
        progressed = False
        for knob in knobs:
            if applied == rungs:
                break
            nxt = _next_value(kind, name, knob, moved, direction)
            if nxt is not None:
                moved[knob] = nxt
                applied += 1
                progressed = True
        if not progressed:
            break
    return moved, applied


# ---------------------------------------------------------------------------
# Report validation
# ---------------------------------------------------------------------------


def _is_infra_reason(reason: str | None) -> bool:
    return reason is not None and reason.split(":", 1)[0] in _INFRA_REASONS


def _read_trials(report: Mapping[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    """Recount the per-trial records by slice, separating infrastructure failures."""
    trials = report.get("trials")
    if not isinstance(trials, list):
        raise CalibrationError(
            "report has no 'trials' list, so API and infrastructure errors cannot be "
            "told apart from model failures"
        )
    tallies: dict[tuple[str, str], dict[str, Any]] = {}
    for idx, trial in enumerate(trials):
        where = f"trials[{idx}]"
        if not isinstance(trial, dict):
            raise CalibrationError(f"{where} must be an object")
        kind = trial.get("kind")
        if kind not in ("single_theory", "macro_dag"):
            raise CalibrationError(f"{where}.kind is invalid: {kind!r}")
        # eval-pilot files MacroDAG trials without a motif under "unknown".
        name = trial.get("theory") if kind == "single_theory" else trial.get("motif") or "unknown"
        passed, reason, level = trial.get("passed"), trial.get("reason"), trial.get("level")
        if not isinstance(name, str) or not isinstance(passed, bool) or not _is_int(level):
            raise CalibrationError(f"{where} has an invalid theory/motif, passed or level field")
        if reason is not None and not isinstance(reason, str):
            raise CalibrationError(f"{where}.reason must be a string or null")
        infra = _is_infra_reason(reason)
        if infra and passed:
            raise CalibrationError(f"{where} is marked passed but failed with {reason!r}")
        tally = tallies.setdefault(
            (kind, name),
            {"total": 0, "passed": 0, "infra": 0, "format": 0, "truncated": 0, "levels": set()},
        )
        tally["total"] += 1
        tally["passed"] += passed
        tally["infra"] += infra
        tally["format"] += reason in _FORMAT_REASONS
        tally["truncated"] += not passed and trial.get("finish_reason") == "length"
        tally["levels"].add(level)
    return tallies


def _is_rate(val: Any) -> TypeGuard[float]:
    # The range test is also False for NaN and infinities.
    return isinstance(val, (int, float)) and not isinstance(val, bool) and 0 <= val <= 1


def _read_bucket(where: str, bucket: Any) -> tuple[int, int, list[float] | None]:
    """Validate one summary bucket and return (total, passed, ci95)."""
    if not isinstance(bucket, dict):
        raise CalibrationError(f"{where} must be an object")
    total, passed = bucket.get("total_trials"), bucket.get("passed_trials")
    if not _is_int(total) or not _is_int(passed) or not 0 <= passed <= total:
        raise CalibrationError(
            f"{where} has invalid counts: passed_trials={passed!r}, total_trials={total!r}"
        )
    rate = bucket.get("pass_rate")
    if not _is_rate(rate):
        raise CalibrationError(f"{where}.pass_rate must be a number in [0, 1], got {rate!r}")
    if abs(rate - (passed / total if total else 0.0)) > 1e-6:
        raise CalibrationError(f"{where}.pass_rate={rate!r} does not match {passed}/{total}")
    ci = bucket.get("pass_rate_ci95")
    if ci is None:
        return total, passed, None
    if (
        not isinstance(ci, list)
        or len(ci) != 2
        or not all(_is_rate(bound) for bound in ci)
        or not ci[0] - 1e-6 <= rate <= ci[1] + 1e-6
    ):
        raise CalibrationError(f"{where}.pass_rate_ci95 is invalid: {ci!r}")
    return total, passed, [float(ci[0]), float(ci[1])]


def _read_summary(report: Mapping[str, Any]) -> dict[tuple[str, str], Any]:
    """Collect validated by_theory and by_motif buckets keyed by (kind, name)."""
    summary = report.get("summary")
    if not isinstance(summary, dict):
        raise CalibrationError("not an eval-pilot report: missing 'summary' object")
    yields = summary.get("macro_dag_yield")
    by_motif = yields.get("by_motif") if isinstance(yields, dict) else None
    slices: dict[tuple[str, str], Any] = {}
    for kind, label, buckets, known in (
        ("single_theory", "summary.by_theory", summary.get("by_theory"), ALL_SINGLE_THEORIES),
        ("macro_dag", "summary.macro_dag_yield.by_motif", by_motif, MACRO_DAG_MOTIFS),
    ):
        if not isinstance(buckets, dict):
            raise CalibrationError(f"report is missing the '{label}' object")
        unknown = sorted(set(buckets) - set(known), key=str)
        if unknown:
            raise CalibrationError(
                f"{label} contains names build-training-batch cannot generate: {unknown}"
            )
        for name in known:
            if name in buckets:
                slices[kind, name] = _read_bucket(f"{label}.{name}", buckets[name])
    return slices


def _read_report(report: Any) -> dict[tuple[str, str], dict[str, Any]]:
    """Validate the whole report and return per-slice tallies in builder order."""
    if not isinstance(report, dict):
        raise CalibrationError("report must be a JSON object")
    buckets = _read_summary(report)
    if report.get("oracle") is not False:
        raise CalibrationError(
            "report must come from a model run ('oracle': false); oracle pass rates "
            "measure the solver, not a receiver"
        )
    if report.get("bridge_mode") not in ("explicit", "latent"):
        raise CalibrationError(f"report has an invalid bridge_mode: {report.get('bridge_mode')!r}")
    tallies = _read_trials(report)
    extra = sorted(f"{kind}:{name}" for kind, name in set(tallies) - set(buckets))
    if extra:
        raise CalibrationError(f"trials contain slices absent from the summary: {extra}")
    result: dict[tuple[str, str], dict[str, Any]] = {}
    for key, (total, passed, ci) in buckets.items():
        tally = tallies.get(
            key, {"total": 0, "passed": 0, "infra": 0, "format": 0, "truncated": 0, "levels": set()}
        )
        if (tally["total"], tally["passed"]) != (total, passed):
            raise CalibrationError(
                f"summary for {key[0]}:{key[1]} reports {passed}/{total} passed but its "
                f"trials show {tally['passed']}/{tally['total']}"
            )
        result[key] = {**tally, "ci": ci}
    if all(tally["total"] == tally["infra"] for tally in result.values()):
        raise CalibrationError(
            "report has no usable slices: every trial is missing or is an infrastructure error"
        )
    return result


# ---------------------------------------------------------------------------
# Recommendations
# ---------------------------------------------------------------------------


def classify_band(passed: int, valid: int, min_trials: int) -> str:
    """Classify a pass count using exact integer arithmetic at the band edges."""
    if valid < min_trials:
        return "insufficient_data"
    tenths = 10 * passed
    if tenths < valid:
        return "collapsed"
    if tenths < 3 * valid:
        return "below_band"
    if tenths <= 7 * valid:
        return "in_band"
    if tenths <= 9 * valid:
        return "above_band"
    return "saturated"


def _rate_direction(rate: float) -> int:
    return _HARDER if rate > 0.7 else _EASIER if rate < 0.3 else 0


def _slice_notes(
    kind: str,
    name: str,
    tally: Mapping[str, Any],
    *,
    band: str,
    min_trials: int,
    applied: int,
    requested: int,
) -> list[str]:
    """Build deterministic advisory text for one slice."""
    direction = _BAND_MOVES[band][0]
    failed = tally["total"] - tally["infra"] - tally["passed"]
    notes: list[str] = []
    if tally["infra"]:
        notes.append(
            f"{tally['infra']} infrastructure-error trial(s) excluded from the pass rate."
        )
    if band == "insufficient_data":
        notes.append(f"Fewer than {min_trials} valid trials; settings held.")
    if applied < requested:
        end = "hardest" if direction == _HARDER else "easiest"
        advice = (
            "Use harder MacroDAG motifs, or generate larger instances directly."
            if direction == _HARDER
            else "Give this slice less weight, or pretrain on slices that are in band."
        )
        notes.append(
            f"Problem-side ladder exhausted at its {end} end for {kind}:{name} "
            f"({applied} of {requested} rungs applied). {advice}"
        )
    levels = sorted(tally["levels"])
    if direction == _EASIER and (applied < requested or len(levels) > 1):
        if levels == [0]:
            notes.append(
                "Diagnostic: trials already used prose level 0, so reading load is minimal; "
                "failures point to reasoning or answer format."
            )
        else:
            notes.append(
                f"Diagnostic: trials used prose level(s) {_csv(levels)}. Rerun eval-pilot at "
                "the single level 0 to tell reading failures from reasoning failures. "
                "Advisory only; levels are unchanged."
            )
    if failed and 2 * tally["format"] >= failed:
        notes.append(
            f"{tally['format']} of {failed} failures are unparseable answers; fix output "
            "format before trusting this pass rate as difficulty."
        )
    if failed and 2 * tally["truncated"] >= failed:
        notes.append(
            f"{tally['truncated']} of {failed} failures hit the completion token limit; "
            "raise eval-pilot --max-tokens and re-measure."
        )
    return notes


def _json_value(val: Any) -> Any:
    return list(val) if isinstance(val, tuple) else val


def _recommend_slice(
    kind: str,
    name: str,
    tally: Mapping[str, Any],
    settings: Mapping[str, Any],
    min_trials: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return (slice record, recommended settings) for one evaluated slice."""
    passed, valid = tally["passed"], tally["total"] - tally["infra"]
    band = classify_band(passed, valid, min_trials)
    direction, requested = _BAND_MOVES[band]
    moved, applied = climb_ladder(kind, name, settings, direction, requested)

    from_report = tally["infra"] == 0 and tally["ci"] is not None
    ci = tally["ci"] if from_report else _wilson_ci(passed, valid)
    confidence = "low"
    if ci is not None and band != "insufficient_data":
        same_verdict = _rate_direction(ci[0]) == _rate_direction(ci[1])
        confidence = "ok" if same_verdict else "low"

    if direction == 0:
        action = "hold"
    elif applied == 0:
        action = "exhausted"
    else:
        action = "harden" if direction == _HARDER else "ease"
    record = {
        "slice": f"{kind}:{name}",
        "kind": kind,
        "name": name,
        "band": band,
        "action": action,
        "confidence": confidence,
        "total_trials": tally["total"],
        "infra_error_trials": tally["infra"],
        "valid_trials": valid,
        "passed_trials": passed,
        "pass_rate": round(passed / valid, 6) if valid else None,
        "pass_rate_ci95": ci,
        "evaluated_levels": sorted(tally["levels"]),
        "changes": [
            {
                "knob": knob,
                "from": _json_value(settings[knob]),
                "to": _json_value(moved[knob]),
            }
            for knob in _slice_knobs(kind, name)
            if moved[knob] != settings[knob]
        ],
        "rungs_requested": requested,
        "rungs_applied": applied,
        "ladder_exhausted": applied < requested,
        "notes": _slice_notes(
            kind,
            name,
            tally,
            band=band,
            min_trials=min_trials,
            applied=applied,
            requested=requested,
        ),
    }
    return record, moved


def _report_warnings(
    report: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    settings: Mapping[str, Any],
) -> list[str]:
    """Flag mismatches between what was measured and what will be built."""
    warnings: list[str] = []
    if all(rec["band"] == "insufficient_data" for rec in records):
        warnings.append(
            "No slice has enough valid trials; every setting is held. Rerun eval-pilot "
            "with a larger --per-theory-pairs, or lower --min-trials."
        )
    levels = sorted({lvl for rec in records for lvl in rec["evaluated_levels"]})
    if set(levels) != set(settings["levels"]):
        warnings.append(
            f"Pass rates were measured at prose level(s) {_csv(levels)} but batches use "
            f"levels {_csv(settings['levels'])}."
        )
    has_motifs = any(rec["kind"] == "macro_dag" for rec in records)
    if has_motifs and set(settings["bridge_modes"]) != {report["bridge_mode"]}:
        warnings.append(
            f"MacroDAG pass rates were measured with bridge_mode {report['bridge_mode']} but "
            f"the current settings use {_csv(settings['bridge_modes'])}."
        )
    if settings["require_unsat_cert"] and report.get("require_unsat_cert") is not True:
        warnings.append(
            "Pass rates were measured without --require-unsat-cert but batches require UNSAT "
            "certificates, so training pass rates may be lower."
        )
    if has_motifs and settings["max_prompt_chars"] is not None:
        warnings.append("max_prompt_chars is dropped from MacroDAG batches (not supported there).")
    return warnings


def calibrate_batch(
    report: Any,
    current: Mapping[str, Any] | None = None,
    *,
    min_trials: int = DEFAULT_MIN_TRIALS,
    output_root: str = DEFAULT_OUTPUT_ROOT,
) -> dict[str, Any]:
    """Map an eval-pilot report plus current builder settings to next-batch configs.

    `current` overrides build-training-batch defaults by input_schema key, with ranges
    and lists given as Python sequences. Raises CalibrationError on unusable input.
    """
    if not _is_int(min_trials) or min_trials < 1:
        raise CalibrationError(f"min_trials must be an integer >= 1, got {min_trials!r}")
    if not isinstance(output_root, str) or not output_root.strip():
        raise CalibrationError("output_root must be a non-empty path")
    settings = resolve_settings(current)
    tallies = _read_report(report)

    records: list[dict[str, Any]] = []
    groups: dict[tuple[Any, ...], tuple[dict[str, Any], list[dict[str, Any]]]] = {}
    for (kind, name), tally in tallies.items():
        record, moved = _recommend_slice(kind, name, tally, settings, min_trials)
        records.append(record)
        # A prompt cap cannot be combined with MacroDAG slices, so split by kind.
        split = kind if settings["max_prompt_chars"] is not None else ""
        groups.setdefault((split, *moved.values()), (moved, []))[1].append(record)

    batches: list[dict[str, Any]] = []
    for idx, (moved, members) in enumerate(groups.values(), start=1):
        batch_id = f"batch_{idx:02d}"
        for record in members:
            record["batch_id"] = batch_id
        config = _build_config(
            moved,
            [rec["name"] for rec in members if rec["kind"] == "single_theory"],
            [rec["name"] for rec in members if rec["kind"] == "macro_dag"],
            (Path(output_root) / batch_id).as_posix(),
        )
        batches.append(
            {
                "batch_id": batch_id,
                "slices": [rec["slice"] for rec in members],
                "config": config,
                "argv": _config_argv(config),
            }
        )

    model = report.get("model")
    return {
        "ok": True,
        "schema_version": SCHEMA_VERSION,
        "target_band": [0.3, 0.7],
        "min_trials": min_trials,
        "source": {
            "model": model if isinstance(model, str) else None,
            "bridge_mode": report["bridge_mode"],
            "total_trials": sum(rec["total_trials"] for rec in records),
            "infra_error_trials": sum(rec["infra_error_trials"] for rec in records),
        },
        "current_settings": {key: _json_value(val) for key, val in settings.items()},
        "slices": records,
        "batches": batches,
        "warnings": _report_warnings(report, records, settings),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def render_text(result: Mapping[str, Any]) -> str:
    """Render a short pure-ASCII summary with one runnable command per batch."""
    lines: list[str] = []
    for rec in result["slices"]:
        rate = "n/a" if rec["pass_rate"] is None else f"{rec['pass_rate']:.3f}"
        moves = "; ".join(
            f"{chg['knob']} {_text(chg['from'])} -> {_text(chg['to'])}" for chg in rec["changes"]
        )
        lines.append(
            f"{rec['slice']}: {rec['passed_trials']}/{rec['valid_trials']} ({rate}) "
            f"{rec['band']}, {rec['action']}{f' [{moves}]' if moves else ''}, "
            f"confidence={rec['confidence']}, {rec['batch_id']}"
        )
        lines.extend(f"  - {note}" for note in rec["notes"])
    for batch in result["batches"]:
        lines.extend(["", f"{batch['batch_id']}:", f"  {shlex.join(batch['argv'])}"])
    if result["warnings"]:
        lines.extend(["", *(f"Warning: {msg}" for msg in result["warnings"])])
    return "\n".join(lines).encode("ascii", "backslashreplace").decode("ascii")


def _text(val: Any) -> str:
    return _csv(val) if isinstance(val, list) else str(val)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for calibrate-batch."""
    parser = argparse.ArgumentParser(
        description=(
            "Recommend next build-training-batch configurations from an eval-pilot report, "
            "targeting the 30%%-70%% pass-rate band."
        )
    )
    parser.add_argument("report", help="eval-pilot JSON report path.")
    parser.add_argument(
        "--build-manifest",
        default=None,
        help="Read current settings from this build-training-batch manifest.json (flags override it).",
    )
    parser.add_argument(
        "--size-profile",
        choices=list(SIZE_PROFILE_LADDER),
        default=None,
        help="Current size profile (default: eval_matched).",
    )
    parser.add_argument(
        "--slack-range",
        type=lambda raw: _parse_int_range(raw, minimum=0),
        default=None,
        metavar="MIN,MAX",
        help="Current SAT slack range (default: 0,2).",
    )
    parser.add_argument(
        "--deficit-range",
        type=lambda raw: _parse_int_range(raw, minimum=1),
        default=None,
        metavar="MIN,MAX",
        help="Current UNSAT deficit range (default: 1,2).",
    )
    parser.add_argument(
        "--levels",
        default=None,
        help="Prose levels to carry through; never changed by calibration (default: 0,1,2).",
    )
    parser.add_argument(
        "--bridge-modes",
        default=None,
        help="Current MacroDAG bridge modes (default: explicit,latent).",
    )
    parser.add_argument(
        "--prompt-style",
        choices=list(PROMPT_STYLE_SYSTEM_PROMPTS),
        default=None,
        help="Prompt style to carry through; never changed by calibration (default: json_only).",
    )
    parser.add_argument(
        "--pairs-per-theory",
        type=int,
        default=None,
        help="Pairs per single theory in the emitted configs (default: 2).",
    )
    parser.add_argument(
        "--pairs-per-motif",
        type=int,
        default=None,
        help="Pairs per MacroDAG motif in the emitted configs (default: 2).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Seed for the emitted configs (default: 42, or the build manifest's seed).",
    )
    parser.add_argument(
        "--output-root",
        default=DEFAULT_OUTPUT_ROOT,
        help=f"Parent of the emitted per-batch output_dir values (default: {DEFAULT_OUTPUT_ROOT}).",
    )
    parser.add_argument(
        "--min-trials",
        type=int,
        default=DEFAULT_MIN_TRIALS,
        help=f"Minimum valid trials before a slice is moved (default: {DEFAULT_MIN_TRIALS}).",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Write the pure-ASCII JSON result to this path.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Emit the pure-ASCII JSON result or error envelope to stdout.",
    )
    return parser


def _reject_constant(token: str) -> Any:
    raise ValueError(f"non-finite number {token} is not allowed")


def _load_json(path: str, label: str) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=_reject_constant)
    except (OSError, ValueError, RecursionError) as err:
        raise CalibrationError(f"cannot read {label} {path!r}: {err}") from err


def _current_from_args(args: argparse.Namespace) -> dict[str, Any]:
    """Combine optional build-manifest settings with explicit CLI flags."""
    current: dict[str, Any] = {}
    if args.build_manifest is not None:
        current = settings_from_manifest(_load_json(args.build_manifest, "build manifest"))
    try:
        flags: dict[str, Any] = {
            "levels": _parse_int_tuple(args.levels, "--levels") if args.levels is not None else None,
            "bridge_modes": _parse_csv_tuple(args.bridge_modes, "--bridge-modes"),
        }
    except ValueError as err:
        raise CalibrationError(str(err)) from err
    for key in (
        "size_profile",
        "slack_range",
        "deficit_range",
        "prompt_style",
        "pairs_per_theory",
        "pairs_per_motif",
        "seed",
    ):
        flags[key] = getattr(args, key)
    current.update({key: val for key, val in flags.items() if val is not None})
    return current


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for cspgen calibrate-batch."""
    args, json_mode, code = parse_args_json_aware(
        build_parser(),
        list(argv) if argv is not None else None,
    )
    if args is None:
        return code
    try:
        result = calibrate_batch(
            _load_json(args.report, "report"),
            _current_from_args(args),
            min_trials=args.min_trials,
            output_root=args.output_root,
        )
        if args.build_manifest is not None and args.seed is None:
            result["warnings"].append(
                "The seed comes from the build manifest; pass a new --seed so held slices do "
                "not regenerate the previous batch."
            )
        if args.output:
            _write_json_payload(args.output, result)
    except (CalibrationError, OSError) as err:
        if json_mode:
            emit_json(
                make_error_envelope(
                    "INVALID_ARGS",
                    str(err),
                    retryable=False,
                    hint="Pass a JSON report written by a non-oracle eval-pilot run and valid settings.",
                )
            )
        else:
            message = str(err).encode("ascii", "backslashreplace").decode("ascii")
            print(f"Error: {message}", file=sys.stderr)
        return 1

    if json_mode:
        emit_json(result)
    else:
        print(render_text(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
