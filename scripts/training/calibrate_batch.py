"""Deterministic next-batch calibration from an eval-pilot report.

Maps per-theory and per-motif pass rates to `build-training-batch` configurations
aimed at the 30%-70% pass-rate band. Difficulty is adjusted through problem-side
knobs only. Prose levels and prompt style belong to a separate axis and are carried
through unchanged.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, TypeGuard

from cspgen._cli_envelope import emit_json, make_error_envelope, parse_args_json_aware
from cspgen._paths import output_root as builder_output_root
from scripts.eval.run_receiver_pilot import _wilson_ci, _write_json_payload
from scripts.training.build_curriculum_dataset import (
    ALL_SINGLE_THEORIES,
    DEFAULT_DEFICIT_RANGE,
    DEFAULT_SLACK_RANGE,
    LEGACY_MACRO_DAG_MOTIFS,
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
# Both ladders run from easiest to hardest.
SIZE_PROFILE_LADDER: tuple[str, ...] = ("eval_matched", "default", FRONTIER_SIZE_PROFILE)
BRIDGE_MODE_LADDER: tuple[tuple[str, ...], ...] = (
    ("explicit",), ("explicit", "latent"), ("latent",)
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

# Slack and deficit are rungs for critical_path_scheduling only. The other scalar
# synthesizers grow or shrink the instance with the same draw, so tightening a bound
# there also yields a smaller puzzle.
_RANGE_THEORY = "critical_path_scheduling"
# knob -> (tightest value, loosest upper bound that easing slides to)
_RANGE_LIMITS: dict[str, tuple[int, int]] = {
    "slack_range": (0, DEFAULT_SLACK_RANGE[1]),
    "deficit_range": (1, DEFAULT_DEFICIT_RANGE[1]),
}

# Settings the builder's own validator checks, besides `format`.
_BUILDER_CHECKED = (
    "pairs_per_theory", "pairs_per_motif", "slack_range", "deficit_range", "levels", "themes",
    "bridge_modes", "shard_size", "max_attempts_per_pair", "export_format", "twin_split",
    "prompt_style",
)
_INFRA_REASONS = frozenset({"receiver_error", "missing_response", "invalid_response_entry"})
_FORMAT_REASONS = frozenset({"parse_error", "invalid_sat_flag"})
_TRUNCATED_FINISH_REASONS = frozenset({"length", "max_tokens", "MAX_TOKENS"})
# eval-pilot motif labels for topologies that match no named motif.
_UNCLASSIFIED_MOTIFS = ("other", "unknown")
_REPORT_MOTIFS = (*MACRO_DAG_MOTIFS, *_UNCLASSIFIED_MOTIFS)
# eval-pilot labels motifs by topology, which counts this one as linear_2.
_UNREPORTED_MOTIF = "negative_scale"
# Every slice the builder can build, in its own order.
_BUILDER_SLICES = (
    *(("single_theory", name) for name in ALL_SINGLE_THEORIES),
    *(("macro_dag", name) for name in (*MACRO_DAG_MOTIFS, *LEGACY_MACRO_DAG_MOTIFS)),
)

_REUSE_WARNING = (
    "Apply one recommendation per re-evaluated checkpoint. eval-pilot --canonical-suite "
    "scores a fixed held-out set, so its pass rates do not respond to these settings and "
    "feeding the same report back only climbs the ladder further. Where possible, evaluate "
    "specs built at the current settings (see the training dataset guide)."
)


_KNOBS = ("size_profile", *_RANGE_LIMITS, "bridge_modes")
_CARRIED_NOTE = "Built last time but not in this report; carried over at its current settings."
_UNCOVERED_NOTE = (
    "No build manifest covers this slice, so its current settings are unknown; it is held and "
    "left out of the batches. Add the manifest it was built with as another --build-manifest."
)


class CalibrationError(ValueError):
    """Report or settings that cannot be calibrated from safely."""


def _is_int(val: Any) -> TypeGuard[int]:
    return isinstance(val, int) and not isinstance(val, bool)


def default_settings() -> dict[str, Any]:
    """Return build-training-batch's own defaults as normalized Python values."""
    settings = vars(_builder_parser().parse_args([]))
    for key in ("theories", "motifs", "output_dir"):
        del settings[key]
    settings["levels"] = _parse_int_tuple(settings["levels"], "--levels")
    settings["themes"] = _parse_csv_tuple(settings["themes"], "--themes")
    settings["bridge_modes"] = _parse_csv_tuple(settings["bridge_modes"], "--bridge-modes")
    return settings


def _check_setting(key: str, val: Any, default: Any) -> Any:
    """Check one setting against the type of its default; sequences become tuples."""
    if key == "max_prompt_chars":
        ok = val is None or (_is_int(val) and val > 0)
    elif isinstance(default, tuple):
        ok = (
            isinstance(val, (list, tuple))
            and all(type(item) is type(default[0]) for item in val)
            and (key not in _RANGE_LIMITS or len(val) == 2)
        )
    else:
        ok = type(val) is type(default)
    if not ok:
        raise CalibrationError(f"{key} has an invalid value: {val!r}")
    return tuple(val) if isinstance(default, tuple) else val


def resolve_settings(overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Merge overrides onto the builder defaults and validate the result."""
    settings = default_settings()
    for key, val in (overrides or {}).items():
        if key not in settings:
            raise CalibrationError(f"Unknown build-training-batch setting: {key!r}")
        settings[key] = _check_setting(key, val, settings[key])
    if settings["size_profile"] not in SIZE_PROFILE_LADDER:
        raise CalibrationError(
            f"size_profile must be one of {list(SIZE_PROFILE_LADDER)}, "
            f"got {settings['size_profile']!r}"
        )
    if settings["pairs_per_theory"] < 1 or settings["pairs_per_motif"] < 1:
        raise CalibrationError("pairs_per_theory and pairs_per_motif must be >= 1")
    try:
        _validate_numeric_and_render_options(
            output_format=settings["format"], **{key: settings[key] for key in _BUILDER_CHECKED}
        )
    except ValueError as err:
        raise CalibrationError(str(err)) from err
    return settings


def settings_from_manifest(manifest: Any) -> dict[str, Any]:
    """Recover the settings that a build-training-batch manifest.json records.

    `max_attempts_per_pair` is never recorded, and a pair count is only recoverable
    when the manifest has slices of that kind, so those keys may be absent.
    """
    if not isinstance(manifest, dict) or manifest.get("mode") != "training":
        raise CalibrationError(
            "build manifest must be a manifest.json object written by build-training-batch"
        )
    derived = {"max_attempts_per_pair", "pairs_per_theory", "pairs_per_motif"}
    recorded = [key for key in default_settings() if key not in derived]
    missing = [key for key in (*recorded, "counts_by_slice") if key not in manifest]
    if missing:
        raise CalibrationError(f"build manifest is missing: {', '.join(missing)}")
    settings = {key: manifest[key] for key in recorded}

    counts = manifest["counts_by_slice"]
    if not isinstance(counts, dict):
        raise CalibrationError("build manifest has an invalid 'counts_by_slice'")
    for prefix, key in (("single_theory:", "pairs_per_theory"), ("macro_dag:", "pairs_per_motif")):
        records = [val for name, val in counts.items() if name.startswith(prefix)]
        if any(not _is_int(val) or val < 2 or val % 2 or val != records[0] for val in records):
            raise CalibrationError(f"build manifest has invalid or unequal {prefix}* counts")
        if records:
            settings[key] = records[0] // 2
    return settings


def settings_by_slice(
    manifests: Sequence[Any], flags: Mapping[str, Any] | None = None
) -> dict[str, dict[str, Any]]:
    """Map every slice that the manifests built to the settings it was built with.

    `flags` override every manifest. A pair count that one manifest cannot record, because
    it has no slices of that kind, is copied from the other manifests when they all agree
    on one value.
    """
    recorded = [settings_from_manifest(manifest) for manifest in manifests]
    pair_counts: dict[str, Any] = {}
    for key in ("pairs_per_theory", "pairs_per_motif"):
        values = {settings[key] for settings in recorded if key in settings}
        if len(values) == 1:
            pair_counts[key] = next(iter(values))
    known = {f"{kind}:{name}" for kind, name in _BUILDER_SLICES}
    built: dict[str, dict[str, Any]] = {}
    for manifest, settings in zip(manifests, recorded, strict=True):
        for name in manifest["counts_by_slice"]:
            if name not in known:
                raise CalibrationError(f"build manifest has an unknown slice: {name!r}")
            if name in built:
                raise CalibrationError(
                    f"{name} is in more than one build manifest, so its current settings are "
                    "ambiguous; pass only the manifest that its evaluated specs came from"
                )
            built[name] = {**pair_counts, **settings, **(flags or {})}
    return built


def _csv(val: Sequence[Any]) -> str:
    return ",".join(str(item) for item in val)


def _build_config(
    settings: Mapping[str, Any], members: Sequence[Mapping[str, Any]], output_dir: str
) -> dict[str, Any]:
    """Render settings as a build-training-batch input_schema object."""
    theories = tuple(rec["name"] for rec in members if rec["kind"] == "single_theory")
    motifs = tuple(rec["name"] for rec in members if rec["kind"] == "macro_dag")
    values = {
        **settings,
        "pairs_per_theory": settings["pairs_per_theory"] if theories else 0,
        "pairs_per_motif": settings["pairs_per_motif"] if motifs else 0,
        "theories": theories or None,
        "motifs": motifs or None,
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


def _size_rung_differs(name: str, profile: str, settings: Mapping[str, Any]) -> bool:
    """Return True iff `profile` builds larger instances here than the rung below it."""
    if profile == FRONTIER_SIZE_PROFILE:
        # Search cost caps pair_exclusion, which leaves no room to grow at these bounds.
        deficit, slack = settings["deficit_range"][0], settings["slack_range"][0]
        return name != "pair_exclusion" or not (deficit >= 3 or (deficit == 2 and slack >= 2))
    if name in ("pair_exclusion", "binary_clause_logic", "temporal_clause_logic"):
        return False
    if name == "bipartite_vertex_cover":
        # Both profiles start at target_tau = 2 * deficit once deficit >= 2.
        return settings["deficit_range"][0] == 1
    if name == "parallel_workflow_cover":
        # With slack >= 1, Gate 4 headroom sets the size under both profiles.
        return settings["slack_range"] == (0, 0)
    return True


def _next_value(name: str, knob: str, settings: Mapping[str, Any], direction: int) -> Any:
    """Return the knob's next setting that changes this slice, or None at the end."""
    if knob in _RANGE_LIMITS:
        lo, hi = settings[knob]
        tightest, loosest = _RANGE_LIMITS[knob]
        if lo < hi:
            return (lo, hi - 1) if direction == _HARDER else (lo + 1, hi)
        at_end = lo <= tightest if direction == _HARDER else hi >= loosest
        return None if at_end else (lo - direction, hi - direction)

    if knob == "size_profile":
        profiles = SIZE_PROFILE_LADDER
        idx = profiles.index(settings[knob])
        while 0 <= idx + direction < len(profiles):
            upper = profiles[max(idx, idx + direction)]
            idx += direction
            if _size_rung_differs(name, upper, settings):
                return profiles[idx]
        return None

    modes = BRIDGE_MODE_LADDER
    idx = modes.index(tuple(sorted(set(settings[knob])))) + direction
    if idx == 1 and settings["pairs_per_motif"] < 2:
        # One pair renders a single bridge mode, so the mixed rung may change nothing.
        idx += direction
    return modes[idx] if 0 <= idx < len(modes) else None


def _slice_knobs(kind: str, name: str) -> tuple[str, ...]:
    if kind == "macro_dag":
        return ("bridge_modes",)
    return ("size_profile", *(_RANGE_LIMITS if name == _RANGE_THEORY else ()))


def climb_ladder(
    kind: str, name: str, settings: Mapping[str, Any], direction: int, rungs: int
) -> tuple[dict[str, Any], int]:
    """Apply up to `rungs` effective moves, one per knob before revisiting a knob."""
    moved = dict(settings)
    applied = 0
    while applied < rungs:
        before = applied
        for knob in _slice_knobs(kind, name):
            nxt = _next_value(name, knob, moved, direction) if applied < rungs else None
            if nxt is not None:
                moved[knob] = nxt
                applied += 1
        if applied == before:
            break
    return moved, applied


def _new_tally() -> dict[str, Any]:
    counts = dict.fromkeys(("total", "passed", "infra", "format", "truncated", "bad_output"), 0)
    return {**counts, "levels": set()}


def _tally_trials(trials: Any) -> dict[tuple[str, str], dict[str, Any]]:
    """Recount the per-trial records by slice, separating infrastructure failures."""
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
        if kind == "single_theory":
            name = trial.get("theory")
        else:
            raw_motif = trial.get("motif")
            if raw_motif is not None and not isinstance(raw_motif, str):
                raise CalibrationError(f"{where}.motif must be a string or null")
            name = raw_motif or "unknown"
        passed, reason, level = trial.get("passed"), trial.get("reason"), trial.get("level")
        if not isinstance(name, str) or not isinstance(passed, bool) or not _is_int(level):
            raise CalibrationError(f"{where} has an invalid theory/motif, passed or level field")
        if reason is not None and not isinstance(reason, str):
            raise CalibrationError(f"{where}.reason must be a string or null")
        infra = reason is not None and reason.split(":", 1)[0] in _INFRA_REASONS
        if infra and passed:
            raise CalibrationError(f"{where} is marked passed but failed with {reason!r}")
        failed = not passed and not infra
        bad_format = failed and reason in _FORMAT_REASONS
        truncated = failed and trial.get("finish_reason") in _TRUNCATED_FINISH_REASONS
        tally = tallies.setdefault((kind, name), _new_tally())
        tally["levels"].add(level)
        for key, hit in (
            ("total", True), ("passed", passed), ("infra", infra), ("format", bad_format),
            ("truncated", truncated), ("bad_output", bad_format or truncated),
        ):
            tally[key] += hit
    return tallies


def _check_bucket(where: str, bucket: Any, tally: Mapping[str, Any]) -> None:
    """Check one summary bucket for consistency with its own trials."""
    if not isinstance(bucket, dict):
        raise CalibrationError(f"{where} must be an object")
    total, passed, rate = (
        bucket.get(key) for key in ("total_trials", "passed_trials", "pass_rate")
    )
    if not _is_int(total) or not _is_int(passed) or not 0 <= passed <= total:
        raise CalibrationError(
            f"{where} has invalid counts: passed_trials={passed!r}, total_trials={total!r}"
        )
    expected = passed / total if total else 0.0
    # The range check also refuses NaN and infinities.
    if (
        isinstance(rate, bool)
        or not isinstance(rate, (int, float))
        or not 0 <= rate <= 1
        or abs(rate - expected) > 1e-6
    ):
        raise CalibrationError(f"{where}.pass_rate={rate!r} does not match {passed}/{total}")
    if (tally["total"], tally["passed"]) != (total, passed):
        raise CalibrationError(
            f"{where} reports {passed}/{total} passed but its trials show "
            f"{tally['passed']}/{tally['total']}"
        )


def _read_report(report: Any) -> dict[tuple[str, str], dict[str, Any]]:
    """Validate the whole report and return per-slice tallies in builder order."""
    if not isinstance(report, dict):
        raise CalibrationError("report must be a JSON object")
    summary = report.get("summary")
    if not isinstance(summary, dict):
        raise CalibrationError("not an eval-pilot report: missing 'summary' object")
    if report.get("oracle") is not False:
        raise CalibrationError(
            "report must come from a model run ('oracle': false); oracle pass rates "
            "measure the solver, not a receiver"
        )
    if report.get("bridge_mode") not in ("explicit", "latent"):
        raise CalibrationError(f"report has an invalid bridge_mode: {report.get('bridge_mode')!r}")

    tallies = _tally_trials(report.get("trials"))
    yields = summary.get("macro_dag_yield")
    by_motif = yields.get("by_motif") if isinstance(yields, dict) else None
    result: dict[tuple[str, str], dict[str, Any]] = {}
    for kind, label, buckets, known in (
        ("single_theory", "summary.by_theory", summary.get("by_theory"), ALL_SINGLE_THEORIES),
        ("macro_dag", "summary.macro_dag_yield.by_motif", by_motif, _REPORT_MOTIFS),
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
                tally = tallies.pop((kind, name), None) or _new_tally()
                _check_bucket(f"{label}.{name}", buckets[name], tally)
                result[kind, name] = tally
    if tallies:
        extra = sorted(f"{kind}:{name}" for kind, name in tallies)
        raise CalibrationError(f"trials contain slices absent from the summary: {extra}")
    return result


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


def _data_notes(
    kind: str, tally: Mapping[str, Any], min_trials: int, *, output_unreliable: bool
) -> list[str]:
    """Describe the limits of one slice's measurement."""
    notes: list[str] = []
    valid = tally["total"] - tally["infra"]
    if tally["infra"]:
        notes.append(f"{tally['infra']} infrastructure-error trial(s) excluded from the pass rate.")
    if valid < min_trials:
        advice = (
            "Rerun eval-pilot with a larger --per-theory-pairs (at most 10)."
            if kind == "single_theory"
            else "--per-theory-pairs adds no MacroDAG trials; pass extra MacroDAG spec files "
            "to eval-pilot (see the training dataset guide)."
        )
        notes.append(f"Fewer than {min_trials} valid trials; settings held. {advice}")
    failed = valid - tally["passed"]
    if output_unreliable:
        notes.append(
            f"{tally['bad_output']} of {failed} failures are output problems "
            f"({tally['truncated']} hit the completion token limit, {tally['format']} did not "
            "parse), so this pass rate says little about difficulty. Raise eval-pilot "
            "--max-tokens or fix the answer format, then re-measure."
        )
    return notes


def _shortfall_note(
    kind: str, name: str, moved: Mapping[str, Any], direction: int, exhausted: bool
) -> str:
    """Explain why fewer rungs than requested were applied."""
    end = "hardest" if direction == _HARDER else "easiest"
    if not exhausted:
        if kind == "single_theory":
            return (
                f"Reached the {end} rung for {kind}:{name}; re-evaluate at the new settings "
                "before deciding whether the ladder is exhausted."
            )
        return (
            f"The ladder ends at bridge_modes {_csv(moved['bridge_modes'])}, which this report "
            "did not measure. Rerun eval-pilot with that --bridge-mode before moving further."
        )
    advice = (
        "Use harder MacroDAG motifs, or generate larger instances directly."
        if direction == _HARDER
        else "Give this slice less weight, or pretrain on slices that are in band."
    )
    return f"Problem-side ladder exhausted at its {end} end for {kind}:{name}. {advice}"


def _recommend_slice(
    kind: str,
    name: str,
    tally: Mapping[str, Any],
    settings: Mapping[str, Any],
    min_trials: int,
    measured_bridge_mode: str,
    *,
    movable: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return (slice record, recommended settings) for one slice."""
    passed, valid = tally["passed"], tally["total"] - tally["infra"]
    band = classify_band(passed, valid, min_trials)
    band_direction, requested = _BAND_MOVES[band]
    failed = valid - passed
    mostly_output_failures = failed > 0 and 2 * tally["bad_output"] >= failed
    # Output failures strictly bias pass rates downward, so they undermine in-band and
    # below-band readings, while above-band/saturated pass rates remain valid.
    output_unreliable = mostly_output_failures and band_direction != _HARDER
    # Mostly truncated or unparseable failures call for an output fix, not an easier puzzle.
    output_blocked = band_direction == _EASIER and mostly_output_failures
    direction = band_direction
    if output_blocked or not movable:
        direction, requested = 0, 0
    moved, applied = climb_ladder(kind, name, settings, direction, requested)

    ci = _wilson_ci(passed, valid)
    confident = (
        ci is not None
        and band != "insufficient_data"
        and not output_unreliable
        and _rate_direction(ci[0]) == _rate_direction(ci[1])
    )
    # A ladder end says something about the model only if that end was measured.
    exhausted = applied < requested and (
        (kind == "single_theory" and applied == 0)
        or (kind == "macro_dag" and set(moved["bridge_modes"]) == {measured_bridge_mode})
    )
    if applied:
        action = "harden" if direction == _HARDER else "ease"
    else:
        action = "exhausted" if exhausted else "hold"

    notes = _data_notes(kind, tally, min_trials, output_unreliable=output_unreliable)
    if applied < requested:
        notes.append(_shortfall_note(kind, name, moved, direction, exhausted))
    levels = sorted(tally["levels"])
    if direction == _EASIER and levels != [0] and (applied < requested or len(levels) > 1):
        notes.append(
            f"Diagnostic: trials used prose level(s) {_csv(levels)}. Rerun eval-pilot at the "
            "single level 0 to tell reading failures from reasoning failures. Advisory only; "
            "levels are unchanged."
        )
    record = {
        "slice": f"{kind}:{name}",
        "kind": kind,
        "name": name,
        "band": band,
        "action": action,
        "confidence": "ok" if confident else "low",
        "total_trials": tally["total"],
        "infra_error_trials": tally["infra"],
        "valid_trials": valid,
        "passed_trials": passed,
        "pass_rate": round(passed / valid, 6) if valid else None,
        "pass_rate_ci95": ci,
        "evaluated_levels": levels,
        "changes": [
            {"knob": knob, "from": _json_value(settings[knob]), "to": _json_value(moved[knob])}
            for knob in _slice_knobs(kind, name)
            if moved[knob] != settings[knob]
        ],
        "rungs_requested": requested,
        "rungs_applied": applied,
        "ladder_exhausted": exhausted,
        "notes": notes,
    }
    return record, moved


def _json_value(val: Any) -> Any:
    return list(val) if isinstance(val, tuple) else val


def _report_warnings(
    report: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    settings: Mapping[str, Mapping[str, Any]],
) -> list[str]:
    """Flag mismatches between what was measured and what will be built.

    `settings` maps each slice that goes into a batch to its current settings.
    """
    warnings = [_REUSE_WARNING]
    batched = [rec for rec in records if rec["slice"] in settings]
    if batched and all(rec["band"] == "insufficient_data" for rec in batched):
        warnings.append("No slice has enough valid trials; every setting is held.")
    measured = [rec for rec in batched if rec["total_trials"]]
    levels = sorted({lvl for rec in measured for lvl in rec["evaluated_levels"]})
    built_levels = _union(settings[rec["slice"]]["levels"] for rec in measured)
    level_mismatches = [
        rec
        for rec in measured
        if set(rec["evaluated_levels"]) != set(settings[rec["slice"]]["levels"])
    ]
    if level_mismatches:
        if set(levels) != set(built_levels):
            warnings.append(
                f"Pass rates were measured at prose level(s) {_csv(levels)} but batches use "
                f"levels {_csv(built_levels)}."
            )
        else:
            details = ", ".join(
                f"{rec['slice']} (measured {_csv(rec['evaluated_levels'])}, "
                f"batch {_csv(settings[rec['slice']]['levels'])})"
                for rec in level_mismatches
            )
            warnings.append(f"Prose levels differ between report and batch for {details}.")
    modes = _union(
        settings[rec["slice"]]["bridge_modes"] for rec in measured if rec["kind"] == "macro_dag"
    )
    if modes and set(modes) != {report["bridge_mode"]}:
        warnings.append(
            f"MacroDAG pass rates were measured with bridge_mode {report['bridge_mode']} but "
            f"the current settings use {_csv(modes)}."
        )
    if report.get("require_unsat_cert") is not True and any(
        settings[rec["slice"]]["require_unsat_cert"] for rec in measured
    ):
        warnings.append(
            "Pass rates were measured without --require-unsat-cert but batches require UNSAT "
            "certificates, so training pass rates may be lower."
        )
    if any(
        rec["kind"] == "macro_dag" and settings[rec["slice"]]["max_prompt_chars"] is not None
        for rec in batched
    ):
        warnings.append("max_prompt_chars is dropped from MacroDAG batches (not supported there).")
    return warnings


def _union(groups: Iterable[Sequence[Any]]) -> tuple[Any, ...]:
    """Merge sequences, keeping the first position of each item."""
    return tuple(dict.fromkeys(item for group in groups for item in group))


def _shared_settings(settings: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Return the settings that every slice agrees on."""
    first = settings[0]
    return {key: val for key, val in first.items() if all(other[key] == val for other in settings)}


def _slice_current_settings(
    now: Mapping[str, Any], shared: Mapping[str, Any]
) -> dict[str, Any]:
    """Return the calibration knobs plus any setting that differs across manifests."""
    keys = (*_KNOBS, *(key for key in now if key not in shared and key not in _KNOBS))
    return {key: _json_value(now[key]) for key in keys}


def calibrate_batch(
    report: Any,
    current: Mapping[str, Any] | None = None,
    *,
    min_trials: int = DEFAULT_MIN_TRIALS,
    output_root: str = DEFAULT_OUTPUT_ROOT,
    built: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Map an eval-pilot report plus current builder settings to next-batch configs.

    `current` overrides build-training-batch defaults by input_schema key, with ranges
    and lists given as Python sequences. `built` replaces it with settings per slice (see
    settings_by_slice): a built slice without trials is carried over unchanged, and an
    evaluated slice that was not built is held and left out of the batches, because its
    current settings are unknown. Raises CalibrationError on unusable input.
    """
    if not _is_int(min_trials) or min_trials < 1:
        raise CalibrationError(f"min_trials must be an integer >= 1, got {min_trials!r}")
    if not isinstance(output_root, str) or not output_root.strip():
        raise CalibrationError("output_root must be a non-empty path")
    if built is not None and current:
        raise CalibrationError("pass either current or built settings, not both")
    defaults = resolve_settings(current)
    tallies = _read_report(report)
    skipped = {
        name: tallies.pop(("macro_dag", name))["total"]
        for name in _UNCLASSIFIED_MOTIFS
        if ("macro_dag", name) in tallies
    }
    if all(tally["total"] == tally["infra"] for tally in tallies.values()):
        raise CalibrationError(
            "report has no usable slices: every trial is missing, unclassified or an "
            "infrastructure error"
        )

    evaluated = {f"{kind}:{name}" for kind, name in tallies}
    if built is None:
        settings = dict.fromkeys(evaluated, defaults)
    else:
        known_slices = {f"{kind}:{name}" for kind, name in _BUILDER_SLICES}
        unknown_slices = sorted(set(built) - known_slices, key=str)
        if unknown_slices:
            raise CalibrationError(f"built contains unknown slice(s): {unknown_slices}")
        settings = {name: resolve_settings(known) for name, known in built.items()}
        if not evaluated & settings.keys():
            raise CalibrationError("the build manifests cover none of the slices in the report")

    shared = _shared_settings(list(settings.values()))
    records: list[dict[str, Any]] = []
    groups: dict[tuple[Any, ...], tuple[dict[str, Any], list[dict[str, Any]]]] = {}
    for kind, name in _BUILDER_SLICES:
        key = f"{kind}:{name}"
        if key not in evaluated and key not in settings:
            continue
        now = settings.get(key)
        record, moved = _recommend_slice(
            kind,
            name,
            tallies.get((kind, name)) or _new_tally(),
            now or defaults,
            min_trials,
            report["bridge_mode"],
            movable=now is not None,
        )
        record["current_settings"] = None if now is None else _slice_current_settings(now, shared)
        records.append(record)
        if now is None:
            record["batch_id"] = None
            record["notes"].append(_UNCOVERED_NOTE)
            continue
        if key not in evaluated:
            record["notes"] = [_CARRIED_NOTE]
            if name == _UNREPORTED_MOTIF:
                record["notes"].append("eval-pilot counts this motif's trials as linear_2.")
        # A prompt cap cannot be combined with MacroDAG slices, so split by kind.
        split = kind if now["max_prompt_chars"] is not None else ""
        groups.setdefault((split, *moved.values()), (moved, []))[1].append(record)

    batches: list[dict[str, Any]] = []
    for idx, (moved, members) in enumerate(groups.values(), start=1):
        batch_id = f"batch_{idx:02d}"
        for record in members:
            record["batch_id"] = batch_id
        config = _build_config(moved, members, (Path(output_root) / batch_id).as_posix())
        batches.append(
            {
                "batch_id": batch_id,
                "slices": [rec["slice"] for rec in members],
                "config": config,
                "argv": _config_argv(config),
            }
        )

    warnings = _report_warnings(report, records, settings)
    warnings.extend(
        f"Skipped {total} MacroDAG trial(s) that eval-pilot labelled '{name}'; "
        "build-training-batch has no such motif."
        for name, total in skipped.items()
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
        "current_settings": {key: _json_value(val) for key, val in shared.items()},
        "slices": records,
        "batches": batches,
        "warnings": warnings,
    }


def _text(val: Any) -> str:
    return _csv(val) if isinstance(val, list) else str(val)


def render_text(result: Mapping[str, Any]) -> str:
    """Render a short summary with one runnable, shell-quoted command per batch."""
    lines: list[str] = []
    for rec in result["slices"]:
        rate = "n/a" if rec["pass_rate"] is None else f"{rec['pass_rate']:.3f}"
        moves = "; ".join(
            f"{chg['knob']} {_text(chg['from'])} -> {_text(chg['to'])}" for chg in rec["changes"]
        )
        lines.append(
            f"{rec['slice']}: {rec['passed_trials']}/{rec['valid_trials']} ({rate}) "
            f"{rec['band']}, {rec['action']}{f' [{moves}]' if moves else ''}, "
            f"confidence={rec['confidence']}, {rec['batch_id'] or 'not in a batch'}"
        )
        lines.extend(f"  - {note}" for note in rec["notes"])
    for batch in result["batches"]:
        lines.extend(["", f"{batch['batch_id']}:", f"  {shlex.join(batch['argv'])}"])
    lines.extend(["", *(f"Warning: {msg}" for msg in result["warnings"])])
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for calibrate-batch."""
    parser = argparse.ArgumentParser(
        description="Recommend next build-training-batch configurations from an eval-pilot "
        "report, targeting the 30%-70% pass-rate band."
    )
    add = parser.add_argument
    add("report", help="eval-pilot JSON report path.")
    add("--build-manifest", action="append", metavar="MANIFEST",
        help="Read current settings from this build-training-batch manifest.json (flags "
        "override it). Repeat it once per batch; each slice uses its own manifest.")
    add("--size-profile", choices=list(SIZE_PROFILE_LADDER),
        help="Current size profile (default: eval_matched).")
    add("--slack-range", type=lambda raw: _parse_int_range(raw, minimum=0), metavar="MIN,MAX",
        help="Current SAT slack range (default: 0,2).")
    add("--deficit-range", type=lambda raw: _parse_int_range(raw, minimum=1), metavar="MIN,MAX",
        help="Current UNSAT deficit range (default: 1,2).")
    add("--levels",
        help="Prose levels to carry through; never changed by calibration (default: 0,1,2).")
    add("--bridge-modes", help="Current MacroDAG bridge modes (default: explicit,latent).")
    add("--prompt-style", choices=list(PROMPT_STYLE_SYSTEM_PROMPTS),
        help="Prompt style to carry through; never changed by calibration (default: json_only).")
    add("--pairs-per-theory", type=int,
        help="Pairs per single theory in the emitted configs (default: 2).")
    add("--pairs-per-motif", type=int,
        help="Pairs per MacroDAG motif in the emitted configs (default: 2).")
    add("--seed", type=int,
        help="Seed for the emitted configs (default: 42, or the build manifest's seed).")
    add("--output-root", default=DEFAULT_OUTPUT_ROOT,
        help=f"Parent of the emitted per-batch output_dir values (default: {DEFAULT_OUTPUT_ROOT}).")
    add("--min-trials", type=int, default=DEFAULT_MIN_TRIALS,
        help=f"Minimum valid trials before a slice is moved (default: {DEFAULT_MIN_TRIALS}).")
    add("-o", "--output", help="Write the pure-ASCII JSON result to this path.")
    add("--json", action="store_true",
        help="Emit the pure-ASCII JSON result or error envelope to stdout.")
    return parser


def _reject_constant(token: str) -> Any:
    raise ValueError(f"non-finite number {token} is not allowed")


def _load_json(path: str, label: str) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=_reject_constant)
    except (OSError, ValueError, RecursionError) as err:
        raise CalibrationError(f"cannot read {label} {path!r}: {err}") from err


def _settings_from_flags(args: argparse.Namespace) -> dict[str, Any]:
    """Collect the current settings given explicitly on the command line."""
    keys = (
        "size_profile", "slack_range", "deficit_range", "prompt_style", "pairs_per_theory",
        "pairs_per_motif", "seed",
    )
    flags = {key: getattr(args, key) for key in keys if getattr(args, key) is not None}
    try:
        if args.levels is not None:
            flags["levels"] = _parse_int_tuple(args.levels, "--levels")
        if args.bridge_modes is not None:
            flags["bridge_modes"] = _parse_csv_tuple(args.bridge_modes, "--bridge-modes")
    except ValueError as err:
        raise CalibrationError(str(err)) from err
    return flags


def _manifest_warnings(
    result: Mapping[str, Any], built: Mapping[str, Mapping[str, Any]]
) -> list[str]:
    """Flag settings and slices that the build manifests or the report say nothing about."""
    warnings: list[str] = []
    lost = [
        f"{key}={_text(val)}"
        for key, val in result["current_settings"].items()
        if any(key not in slice_recorded for slice_recorded in built.values())
    ]
    if lost:
        warnings.append(
            f"The build manifest does not record {', '.join(lost)}; builder defaults are used."
        )
    records = result["slices"]
    absent = [rec["slice"] for rec in records if rec["batch_id"] is None]
    if absent:
        warnings.append(
            f"The build manifest has no records for {', '.join(absent)}, so their current "
            "settings are unknown and they are not in any batch. Pass one --build-manifest "
            "per batch that was evaluated."
        )
    carried = [rec["slice"] for rec in records if rec["batch_id"] and not rec["total_trials"]]
    if carried:
        warnings.append(
            f"The report has no trials for {', '.join(carried)}; carried over unchanged."
        )
    return warnings


def _run(args: argparse.Namespace) -> dict[str, Any]:
    """Load the inputs, calibrate, and add warnings that need the filesystem."""
    report = _load_json(args.report, "report")
    flags = _settings_from_flags(args)
    manifest_paths = args.build_manifest or []
    if manifest_paths:
        manifests = [_load_json(path, "build manifest") for path in manifest_paths]
        built = settings_by_slice(manifests, flags)
        result = calibrate_batch(
            report, min_trials=args.min_trials, output_root=args.output_root, built=built
        )
        result["warnings"].extend(_manifest_warnings(result, built))
        if "seed" not in flags:
            result["warnings"].append(
                "The seed comes from the build manifest; pass a new --seed so held slices do "
                "not regenerate the previous batch."
            )
    else:
        result = calibrate_batch(
            report, flags, min_trials=args.min_trials, output_root=args.output_root
        )
        if any(rec["kind"] == "macro_dag" for rec in result["slices"]):
            result["warnings"].append(
                f"eval-pilot never reports {_UNREPORTED_MOTIF} (it counts as linear_2), so no "
                "batch includes it. Pass --build-manifest to carry it over."
            )
    dirs = [batch["config"]["output_dir"] for batch in result["batches"]]
    existing = [path for path in dirs if (builder_output_root() / path).exists()]
    if existing:
        result["warnings"].append(
            f"Output already exists at {', '.join(existing)}; building there overwrites its "
            "manifest and may leave old shards behind. Pass a new --output-root."
        )
    if args.output is not None:
        if not args.output.strip():
            raise CalibrationError("--output must be a non-empty path")
        for path in (args.report, *manifest_paths):
            if os.path.exists(args.output) and os.path.samefile(args.output, path):
                raise CalibrationError(f"--output would overwrite the input file {path!r}")
        _write_json_payload(args.output, result)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for cspgen calibrate-batch."""
    args, json_mode, code = parse_args_json_aware(
        build_parser(),
        list(argv) if argv is not None else None,
    )
    if args is None:
        return code
    try:
        result = _run(args)
        if json_mode:
            emit_json(result)
        else:
            # Paths are printed verbatim: escaping them would change the commands.
            print(render_text(result))
    except (CalibrationError, OSError, UnicodeEncodeError) as err:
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
            print(f"Error: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
