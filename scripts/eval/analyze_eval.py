"""
Evaluation forensics and multi-report statistical comparison.

Reads one or more `run_receiver_pilot.py` JSON reports (including archived
reports missing newer telemetry fields), computes twin-pair confusion matrices,
canonical failure-reason taxonomies, MacroDAG first-failing-hop breakdowns,
latency/token percentiles, paired McNemar tests, seeded paired bootstrap
confidence intervals, explicit-vs-latent comparisons, and Pareto optimality.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from cspgen._cli_envelope import emit_json, make_error_envelope, parse_args_json_aware
from cspgen._paths import data_root
from scripts.eval.run_receiver_pilot import (
    TrialRecord,
    _aggregate_bucket,
    _as_nonneg_float,
    _as_nonneg_int,
    _compute_macro_dag_yield,
    _percentile,
    _write_json_payload,
    compute_paired_metrics,
)
from verifiers.rlvr_reward import classify_macro_dag_motif

_REPO_ROOT = data_root()
_MACRO_DAG_DIR = _REPO_ROOT / "generated" / "macro_dag"

_REASON_TAXONOMY_BUCKETS: tuple[str, ...] = (
    "parse_error",
    "sat_mismatch",
    "witness_rejected",
    "unsat_cert_rejected",
    "unit_failed",
    "missing_response",
    "receiver_error",
    "other",
)

_PARSE_ERROR_REASONS: frozenset[str] = frozenset({
    "parse_error",
    "invalid_sat_flag",
    "invalid_response_entry",
})

_WITNESS_REJECTED_REASONS: frozenset[str] = frozenset({
    "witness_rejected",
    "invalid_witness_type",
    "invalid_step_key",
    "invalid_entity_token",
    "unknown_themed_entity",
    "invalid_witness_list",
    "invalid_witness_dict",
    "duplicate_translated_entity",
    "missing_unit_witnesses",
})

_WITNESS_REJECTED_PREFIXES: tuple[str, ...] = (
    "missing_key:",
    "missing_unit_witness:",
)

_UNSAT_CERT_REJECTED_REASONS: frozenset[str] = frozenset({
    "missing_unsat_certificate",
    "invalid_unsat_certificate_type",
    "unsat_cert_rejected",
    "missing_upstream_unit_witnesses",
    "missing_unsat_unit",
    "wrong_unsat_unit",
    "macro_dag_non_isolated_unsat_core",
    "invalid_unit_witnesses_type",
})

_UNSAT_CERT_REJECTED_PREFIXES: tuple[str, ...] = (
    "unit_unsat_cert_failed:",
    "upstream_unit_failed:",
    "unexpected_unsat_unit_witness:",
)

_UNIT_INDEX_RE = re.compile(r"^u(\d+)(?::|$)")


def _infer_macro_dag_motif(
    item_id: str,
    motif_cache: dict[str, str],
) -> str:
    if item_id in motif_cache:
        return motif_cache[item_id]
    spec_path = _MACRO_DAG_DIR / f"{item_id}.json"
    motif = "unknown"
    if spec_path.is_file():
        try:
            spec = json.loads(spec_path.read_text(encoding="utf-8"))
            if isinstance(spec, dict):
                motif = classify_macro_dag_motif(spec)
        except (OSError, json.JSONDecodeError, ValueError):
            motif = "unknown"
    motif_cache[item_id] = motif
    return motif


def _normalize_trial(
    raw_trial: Mapping[str, Any],
    default_model: str,
    motif_cache: dict[str, str],
) -> tuple[TrialRecord, dict[str, Any]]:
    item_id = str(raw_trial.get("item_id", ""))
    kind = str(raw_trial.get("kind", ""))
    theory = str(raw_trial.get("theory", ""))
    raw_level = raw_trial.get("level", 0)
    level = raw_level if isinstance(raw_level, int) and not isinstance(raw_level, bool) else 0
    model = str(raw_trial.get("model") or default_model)
    raw_expected = raw_trial.get("expected_sat")
    if not isinstance(raw_expected, bool):
        raise ValueError(f"Trial {item_id!r} missing boolean 'expected_sat'")
    expected_sat = raw_expected
    raw_pred = raw_trial.get("predicted_sat")
    predicted_sat = raw_pred if isinstance(raw_pred, bool) else None
    passed = bool(raw_trial.get("passed"))
    raw_reason = raw_trial.get("reason")
    reason = raw_reason if isinstance(raw_reason, str) and raw_reason else None

    raw_ut = raw_trial.get("unit_theories")
    unit_theories = (
        {str(k): str(v) for k, v in raw_ut.items()} if isinstance(raw_ut, Mapping) else {}
    )
    raw_ur = raw_trial.get("unit_results")
    unit_results = (
        {str(k): bool(v) for k, v in raw_ur.items()} if isinstance(raw_ur, Mapping) else {}
    )

    prompt_tok = _as_nonneg_int(raw_trial.get("prompt_tokens"))
    completion_tok = _as_nonneg_int(raw_trial.get("completion_tokens"))
    raw_total = _as_nonneg_int(raw_trial.get("total_tokens"))
    total_tok = raw_total if raw_total > 0 else prompt_tok + completion_tok
    reasoning_tok = _as_nonneg_int(raw_trial.get("reasoning_tokens"))
    cost_usd = _as_nonneg_float(raw_trial.get("cost_usd"))
    latency_s = _as_nonneg_float(raw_trial.get("latency_s"))

    raw_finish = raw_trial.get("finish_reason")
    finish_reason = raw_finish if isinstance(raw_finish, str) and raw_finish else None
    raw_trace = raw_trial.get("diagnostic_trace")
    diagnostic_trace = dict(raw_trace) if isinstance(raw_trace, Mapping) else None

    raw_motif = raw_trial.get("motif")
    if isinstance(raw_motif, str) and raw_motif.strip():
        motif: str | None = raw_motif.strip()
    elif kind == "macro_dag":
        motif = _infer_macro_dag_motif(item_id, motif_cache)
    else:
        motif = None

    raw_cert_status = raw_trial.get("unsat_cert_status")
    unsat_cert_status = (
        raw_cert_status if isinstance(raw_cert_status, str) and raw_cert_status else None
    )

    record = TrialRecord(
        item_id=item_id,
        kind=kind,
        theory=theory,
        level=level,
        model=model,
        expected_sat=expected_sat,
        predicted_sat=predicted_sat,
        passed=passed,
        reason=reason,
        unit_theories=unit_theories,
        unit_results=unit_results,
        prompt_tokens=prompt_tok,
        completion_tokens=completion_tok,
        total_tokens=total_tok,
        cost_usd=cost_usd,
        latency_s=latency_s,
        reasoning_tokens=reasoning_tok,
        finish_reason=finish_reason,
        diagnostic_trace=diagnostic_trace,
        motif=motif,
        unsat_cert_status=unsat_cert_status,
    )
    pair_dict: dict[str, Any] = {
        "item_id": item_id,
        "kind": kind,
        "theory": theory,
        "level": level,
        "expected_sat": expected_sat,
        "predicted_sat": predicted_sat,
        "passed": passed,
        "reason": reason,
        "unsat_cert_status": unsat_cert_status,
    }
    if "pair_id" in raw_trial and raw_trial["pair_id"] is not None:
        pair_dict["pair_id"] = raw_trial["pair_id"]
    return record, pair_dict


def _classify_failure_reason(trial: TrialRecord) -> str:
    reason = trial.reason or ""
    if reason in _PARSE_ERROR_REASONS:
        return "parse_error"
    if reason == "sat_mismatch":
        return "sat_mismatch"
    if reason == "missing_response":
        return "missing_response"
    if reason == "receiver_error" or reason.startswith("receiver_error:"):
        return "receiver_error"
    if (
        trial.unsat_cert_status == "failed"
        or reason in _UNSAT_CERT_REJECTED_REASONS
        or reason.startswith(_UNSAT_CERT_REJECTED_PREFIXES)
    ):
        return "unsat_cert_rejected"
    if reason == "unit_failed" or reason.startswith("unit_failed:"):
        return "unit_failed"
    if reason in _WITNESS_REJECTED_REASONS or reason.startswith(_WITNESS_REJECTED_PREFIXES):
        return "witness_rejected"
    return "other"


def _extract_unit_failed_prefix(trial: TrialRecord) -> str:
    reason = trial.reason or "unit_failed"
    if not reason.startswith("unit_failed:"):
        return reason
    known_uids = list(dict.fromkeys([*trial.unit_theories.keys(), *trial.unit_results.keys()]))
    for uid in known_uids:
        if reason == f"unit_failed:{uid}" or reason.startswith(f"unit_failed:{uid}:"):
            return f"unit_failed:{uid}"
    rest = reason[len("unit_failed:") :]
    if ":" in rest:
        return f"unit_failed:{rest.rsplit(':', 1)[0]}"
    return reason


def _compute_reason_forensics(trials: Sequence[TrialRecord]) -> dict[str, Any]:
    taxonomy: dict[str, int] = {bucket: 0 for bucket in _REASON_TAXONOMY_BUCKETS}
    raw_counts: dict[str, int] = {}
    by_unit_failed: dict[str, int] = {}
    failed_count = 0

    for tr in trials:
        if tr.passed:
            continue
        failed_count += 1
        raw_key = tr.reason if tr.reason else "<none>"
        raw_counts[raw_key] = raw_counts.get(raw_key, 0) + 1
        bucket = _classify_failure_reason(tr)
        taxonomy[bucket] += 1
        if bucket == "unit_failed":
            prefix = _extract_unit_failed_prefix(tr)
            by_unit_failed[prefix] = by_unit_failed.get(prefix, 0) + 1

    sorted_raw = dict(sorted(raw_counts.items(), key=lambda kv: (-kv[1], kv[0])))
    return {
        "failed_trials": failed_count,
        "reason_taxonomy": taxonomy,
        "raw_reason_counts": sorted_raw,
        "by_unit_failed_reason": dict(sorted(by_unit_failed.items())),
    }


def _ordered_unit_ids(trial: TrialRecord) -> list[str]:
    uids = list(dict.fromkeys([*trial.unit_theories.keys(), *trial.unit_results.keys()]))
    if uids and all(_UNIT_INDEX_RE.match(uid) for uid in uids):
        return sorted(
            uids,
            key=lambda uid: (
                int(_UNIT_INDEX_RE.match(uid).group(1)),  # type: ignore[union-attr]
                uid,
            ),
        )
    return uids


def _extract_reason_unit_id(reason: str | None, ordered_uids: Sequence[str]) -> str | None:
    if not reason:
        return None
    for prefix in ("unit_failed:", "unit_unsat_cert_failed:", "upstream_unit_failed:"):
        if reason.startswith(prefix):
            rest = reason[len(prefix) :]
            for uid in ordered_uids:
                if rest == uid or rest.startswith(f"{uid}:"):
                    return uid
            if ":" in rest:
                return rest.rsplit(":", 1)[0]
            return rest or None
    return None


def _hop_bucket_for_unit(uid: str, ordered_uids: Sequence[str]) -> str:
    match = _UNIT_INDEX_RE.match(uid)
    if match:
        idx = int(match.group(1))
        if idx == 1:
            return "u1"
        if idx == 2:
            return "u2"
        return "u3+"
    if uid in ordered_uids:
        pos = ordered_uids.index(uid) + 1
        if pos == 1:
            return "u1"
        if pos == 2:
            return "u2"
        return "u3+"
    return "unknown"


def _compute_first_failing_hop(macro_trials: Sequence[TrialRecord]) -> dict[str, Any]:
    buckets = {"u1": 0, "u2": 0, "u3+": 0, "unknown": 0}
    by_unit_id: dict[str, int] = {}
    total_failing = 0
    evaluated = 0

    for tr in macro_trials:
        if tr.passed:
            continue
        total_failing += 1
        if not tr.unit_results:
            continue
        evaluated += 1
        ordered_uids = _ordered_unit_ids(tr)
        failing_uid = next(
            (uid for uid in ordered_uids if tr.unit_results.get(uid) is False),
            None,
        )
        if failing_uid is None:
            failing_uid = _extract_reason_unit_id(tr.reason, ordered_uids)
        if failing_uid is None:
            buckets["unknown"] += 1
            continue
        by_unit_id[failing_uid] = by_unit_id.get(failing_uid, 0) + 1
        hop = _hop_bucket_for_unit(failing_uid, ordered_uids)
        buckets[hop] += 1

    return {
        "total_failing_macro_dag": total_failing,
        "evaluated_trials": evaluated,
        "u1": buckets["u1"],
        "u2": buckets["u2"],
        "u3+": buckets["u3+"],
        "unknown": buckets["unknown"],
        "by_unit_id": dict(sorted(by_unit_id.items())),
    }


def _compute_distribution_stats(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {
            "count": 0,
            "mean": 0.0,
            "min": 0.0,
            "p50": 0.0,
            "p90": 0.0,
            "p95": 0.0,
            "max": 0.0,
        }
    ordered = sorted(values)
    return {
        "count": len(ordered),
        "mean": round(sum(ordered) / len(ordered), 6),
        "min": round(ordered[0], 6),
        "p50": round(_percentile(ordered, 0.50), 6),
        "p90": round(_percentile(ordered, 0.90), 6),
        "p95": round(_percentile(ordered, 0.95), 6),
        "max": round(ordered[-1], 6),
    }


def _assign_labels(paths: Sequence[Path]) -> list[str]:
    stems = [p.stem for p in paths]
    counts: dict[str, int] = {}
    for stem in stems:
        counts[stem] = counts.get(stem, 0) + 1
    seen: dict[str, int] = {}
    labels: list[str] = []
    for p, stem in zip(paths, stems, strict=True):
        if counts[stem] == 1:
            labels.append(stem)
        else:
            seen[stem] = seen.get(stem, 0) + 1
            parent = p.parent.name
            candidate = f"{parent}/{stem}" if parent else f"{stem}_{seen[stem]}"
            labels.append(candidate if candidate not in labels else f"{stem}_{seen[stem]}")
    return labels


def _analyze_single_report(
    path: Path,
    label: str,
    motif_cache: dict[str, str],
) -> tuple[dict[str, Any], list[TrialRecord]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("trials"), list):
        raise ValueError(f"Eval report {path} must be a JSON object with a 'trials' list")

    default_model = str(raw.get("model") or "")
    trials: list[TrialRecord] = []
    pair_dicts: list[dict[str, Any]] = []
    for idx, entry in enumerate(raw["trials"]):
        if not isinstance(entry, Mapping):
            raise ValueError(f"Eval report {path} trial[{idx}] must be a JSON object")
        rec, pdict = _normalize_trial(entry, default_model, motif_cache)
        trials.append(rec)
        pair_dicts.append(pdict)

    single_trials = [t for t in trials if t.kind == "single_theory"]
    macro_trials = [t for t in trials if t.kind == "macro_dag"]

    by_level_map: dict[int, list[TrialRecord]] = {}
    by_theory_map: dict[str, list[TrialRecord]] = {}
    by_motif_map: dict[str, list[TrialRecord]] = {}
    for tr in trials:
        by_level_map.setdefault(tr.level, []).append(tr)
    for tr in single_trials:
        by_theory_map.setdefault(tr.theory, []).append(tr)
    for tr in macro_trials:
        by_motif_map.setdefault(tr.motif or "unknown", []).append(tr)

    overall = _aggregate_bucket(trials)
    reason_forensics = _compute_reason_forensics(trials)
    latency_stats = _compute_distribution_stats([t.latency_s for t in trials])
    token_stats = _compute_distribution_stats([float(t.total_tokens) for t in trials])

    raw_bridge = raw.get("bridge_mode")
    bridge_mode = raw_bridge if raw_bridge in ("explicit", "latent") else None
    raw_model = raw.get("model")
    model = str(raw_model) if isinstance(raw_model, str) and raw_model else None

    forensics: dict[str, Any] = {
        "label": label,
        "path": str(path),
        "model": model,
        "oracle": bool(raw.get("oracle", False)),
        "bridge_mode": bridge_mode,
        "require_unsat_cert": bool(raw.get("require_unsat_cert", False)),
        "theme": raw.get("theme"),
        "generated_at": raw.get("generated_at"),
        "overall": overall,
        "single_theory_overall": _aggregate_bucket(single_trials),
        "macro_dag_overall": _aggregate_bucket(macro_trials),
        "by_level": {
            f"L{lvl}": _aggregate_bucket(bucket)
            for lvl, bucket in sorted(by_level_map.items())
        },
        "by_theory": {
            th: _aggregate_bucket(bucket)
            for th, bucket in sorted(by_theory_map.items())
        },
        "by_motif": {
            motif: _aggregate_bucket(bucket)
            for motif, bucket in sorted(by_motif_map.items())
        },
        "macro_dag_yield": _compute_macro_dag_yield(single_trials, macro_trials),
        "paired": compute_paired_metrics(pair_dicts),
        "failed_trials": reason_forensics["failed_trials"],
        "reason_taxonomy": reason_forensics["reason_taxonomy"],
        "raw_reason_counts": reason_forensics["raw_reason_counts"],
        "by_unit_failed_reason": reason_forensics["by_unit_failed_reason"],
        "first_failing_hop": _compute_first_failing_hop(macro_trials),
        "percentiles": {
            "latency_s": latency_stats,
            "total_tokens": token_stats,
        },
        "latency_s": latency_stats,
        "total_tokens": overall["total_tokens"],
        "total_prompt_tokens": overall["total_prompt_tokens"],
        "total_completion_tokens": overall["total_completion_tokens"],
        "total_reasoning_tokens": overall["total_reasoning_tokens"],
        "total_cost_usd": overall["total_cost_usd"],
    }
    return forensics, trials


def _mcnemar_exact_p(baseline_only: int, candidate_only: int) -> float:
    n = baseline_only + candidate_only
    if n == 0:
        return 1.0
    k_max = min(baseline_only, candidate_only)
    if n <= 1000:
        tail = sum(math.comb(n, k) for k in range(k_max + 1))
        return min(1.0, (2.0 * tail) / float(1 << n))
    log_two_n = n * math.log(2.0)
    log_n_fact = math.lgamma(n + 1)
    prob = 0.0
    for k in range(k_max + 1):
        log_term = log_n_fact - math.lgamma(k + 1) - math.lgamma(n - k + 1) - log_two_n
        prob += math.exp(log_term)
    return min(1.0, 2.0 * prob)


def _compute_mcnemar(
    aligned_base: Sequence[bool],
    aligned_cand: Sequence[bool],
) -> dict[str, Any]:
    both_pass = 0
    baseline_only = 0
    candidate_only = 0
    both_fail = 0
    for b_ok, c_ok in zip(aligned_base, aligned_cand, strict=True):
        if b_ok and c_ok:
            both_pass += 1
        elif b_ok:
            baseline_only += 1
        elif c_ok:
            candidate_only += 1
        else:
            both_fail += 1

    n_disc = baseline_only + candidate_only
    diff = abs(baseline_only - candidate_only)
    if n_disc > 0 and diff >= 1:
        chi2 = ((diff - 1) ** 2) / n_disc
    else:
        chi2 = 0.0
    asym_p = math.erfc(math.sqrt(chi2 / 2.0))
    exact_p = _mcnemar_exact_p(baseline_only, candidate_only)
    return {
        "both_pass": both_pass,
        "baseline_only": baseline_only,
        "candidate_only": candidate_only,
        "both_fail": both_fail,
        "discordant_count": n_disc,
        "exact_p_value": round(exact_p, 8),
        "asymptotic_chi2": round(chi2, 8),
        "asymptotic_p_value": round(asym_p, 8),
    }


def _paired_bootstrap_delta_ci(
    aligned_base: Sequence[bool],
    aligned_cand: Sequence[bool],
    *,
    bootstrap_samples: int,
    seed: int,
) -> list[float] | None:
    n = len(aligned_base)
    if n == 0:
        return None
    rng = random.Random(seed)
    deltas: list[float] = []
    indices_pop = range(n)
    for _ in range(bootstrap_samples):
        sampled = rng.choices(indices_pop, k=n)
        base_hits = sum(1 for idx in sampled if aligned_base[idx])
        cand_hits = sum(1 for idx in sampled if aligned_cand[idx])
        deltas.append((cand_hits - base_hits) / n)
    deltas.sort()
    return [round(_percentile(deltas, 0.025), 6), round(_percentile(deltas, 0.975), 6)]


def _opt_diff(cand: float | None, base: float | None) -> float | None:
    if cand is None or base is None:
        return None
    return round(cand - base, 6)


def _compare_slice_map(
    base_map: Mapping[str, Mapping[str, Any]],
    cand_map: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    all_keys = sorted(set(base_map.keys()) | set(cand_map.keys()))
    out: dict[str, Any] = {}
    for key in all_keys:
        b = base_map.get(key)
        c = cand_map.get(key)
        b_rate = b["pass_rate"] if b and b["total_trials"] > 0 else None
        c_rate = c["pass_rate"] if c and c["total_trials"] > 0 else None
        out[key] = {
            "baseline": b,
            "candidate": c,
            "accuracy_delta": _opt_diff(c_rate, b_rate),
        }
    return out


def _compare_two_reports(
    base_report: Mapping[str, Any],
    cand_report: Mapping[str, Any],
    base_trials: Sequence[TrialRecord],
    cand_trials: Sequence[TrialRecord],
    *,
    bootstrap_samples: int,
    seed: int,
) -> dict[str, Any]:
    base_by_id: dict[str, TrialRecord] = {}
    for tr in base_trials:
        base_by_id.setdefault(tr.item_id, tr)
    cand_by_id: dict[str, TrialRecord] = {}
    for tr in cand_trials:
        cand_by_id.setdefault(tr.item_id, tr)

    aligned_ids = [iid for iid in base_by_id if iid in cand_by_id]
    aligned_base = [base_by_id[iid].passed for iid in aligned_ids]
    aligned_cand = [cand_by_id[iid].passed for iid in aligned_ids]

    n_aligned = len(aligned_ids)
    aligned_base_rate = (sum(aligned_base) / n_aligned) if n_aligned else None
    aligned_cand_rate = (sum(aligned_cand) / n_aligned) if n_aligned else None

    base_ov = base_report["overall"]
    cand_ov = cand_report["overall"]
    base_paired = base_report["paired"]
    cand_paired = cand_report["paired"]
    base_yd = base_report["macro_dag_yield"]
    cand_yd = cand_report["macro_dag_yield"]

    return {
        "baseline_label": base_report["label"],
        "candidate_label": cand_report["label"],
        "baseline_model": base_report["model"],
        "candidate_model": cand_report["model"],
        "baseline_bridge_mode": base_report["bridge_mode"],
        "candidate_bridge_mode": cand_report["bridge_mode"],
        "aligned_item_count": n_aligned,
        "only_in_baseline_count": sum(1 for iid in base_by_id if iid not in cand_by_id),
        "only_in_candidate_count": sum(1 for iid in cand_by_id if iid not in base_by_id),
        "baseline_overall": {
            "total_trials": base_ov["total_trials"],
            "passed_trials": base_ov["passed_trials"],
            "pass_rate": base_ov["pass_rate"],
            "pass_rate_ci95": base_ov["pass_rate_ci95"],
        },
        "candidate_overall": {
            "total_trials": cand_ov["total_trials"],
            "passed_trials": cand_ov["passed_trials"],
            "pass_rate": cand_ov["pass_rate"],
            "pass_rate_ci95": cand_ov["pass_rate_ci95"],
        },
        "accuracy_delta": round(cand_ov["pass_rate"] - base_ov["pass_rate"], 6),
        "aligned_accuracy_baseline": aligned_base_rate,
        "aligned_accuracy_candidate": aligned_cand_rate,
        "aligned_accuracy_delta": _opt_diff(aligned_cand_rate, aligned_base_rate),
        "delta_ci95": _paired_bootstrap_delta_ci(
            aligned_base,
            aligned_cand,
            bootstrap_samples=bootstrap_samples,
            seed=seed,
        ),
        "mcnemar": _compute_mcnemar(aligned_base, aligned_cand),
        "slices": {
            "single_theory": {
                "baseline": base_report["single_theory_overall"],
                "candidate": cand_report["single_theory_overall"],
                "accuracy_delta": _opt_diff(
                    cand_report["single_theory_overall"]["pass_rate"]
                    if cand_report["single_theory_overall"]["total_trials"] > 0
                    else None,
                    base_report["single_theory_overall"]["pass_rate"]
                    if base_report["single_theory_overall"]["total_trials"] > 0
                    else None,
                ),
            },
            "macro_dag": {
                "baseline": base_report["macro_dag_overall"],
                "candidate": cand_report["macro_dag_overall"],
                "accuracy_delta": _opt_diff(
                    cand_report["macro_dag_overall"]["pass_rate"]
                    if cand_report["macro_dag_overall"]["total_trials"] > 0
                    else None,
                    base_report["macro_dag_overall"]["pass_rate"]
                    if base_report["macro_dag_overall"]["total_trials"] > 0
                    else None,
                ),
            },
            "by_theory": _compare_slice_map(
                base_report["by_theory"], cand_report["by_theory"]
            ),
            "by_motif": _compare_slice_map(
                base_report["by_motif"], cand_report["by_motif"]
            ),
        },
        "pair_accuracy_baseline": base_paired["pair_accuracy"],
        "pair_accuracy_candidate": cand_paired["pair_accuracy"],
        "pair_accuracy_delta": _opt_diff(
            cand_paired["pair_accuracy"], base_paired["pair_accuracy"]
        ),
        "cert_gaming_delta_baseline": base_paired["cert_gaming_delta"],
        "cert_gaming_delta_candidate": cand_paired["cert_gaming_delta"],
        "cert_gaming_delta_shift": _opt_diff(
            cand_paired["cert_gaming_delta"], base_paired["cert_gaming_delta"]
        ),
        "macro_dag_yield": {
            "observed_composed_pass_rate_baseline": base_yd["observed_composed_pass_rate"],
            "observed_composed_pass_rate_candidate": cand_yd["observed_composed_pass_rate"],
            "observed_composed_pass_rate_delta": _opt_diff(
                cand_yd["observed_composed_pass_rate"],
                base_yd["observed_composed_pass_rate"],
            ),
            "mean_expected_pk_baseline": base_yd["mean_expected_pk_baseline"],
            "mean_expected_pk_candidate": cand_yd["mean_expected_pk_baseline"],
            "mean_expected_pk_delta": _opt_diff(
                cand_yd["mean_expected_pk_baseline"],
                base_yd["mean_expected_pk_baseline"],
            ),
            "yield_ratio_vs_pk_baseline": base_yd["yield_ratio_vs_pk"],
            "yield_ratio_vs_pk_candidate": cand_yd["yield_ratio_vs_pk"],
            "yield_ratio_vs_pk_delta": _opt_diff(
                cand_yd["yield_ratio_vs_pk"], base_yd["yield_ratio_vs_pk"]
            ),
            "yield_delta_vs_pk_baseline": base_yd["yield_delta_vs_pk"],
            "yield_delta_vs_pk_candidate": cand_yd["yield_delta_vs_pk"],
            "yield_delta_vs_pk_shift": _opt_diff(
                cand_yd["yield_delta_vs_pk"], base_yd["yield_delta_vs_pk"]
            ),
        },
    }


def _strictly_dominates(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    no_worse = (
        a["pass_rate"] >= b["pass_rate"]
        and a["mean_tokens_per_trial"] <= b["mean_tokens_per_trial"]
        and a["total_cost_usd"] <= b["total_cost_usd"]
    )
    strictly_better = (
        a["pass_rate"] > b["pass_rate"]
        or a["mean_tokens_per_trial"] < b["mean_tokens_per_trial"]
        or a["total_cost_usd"] < b["total_cost_usd"]
    )
    return no_worse and strictly_better


def _build_pareto_table(reports: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for rep in reports:
        ov = rep["overall"]
        rows.append({
            "label": rep["label"],
            "path": rep["path"],
            "model": rep["model"],
            "bridge_mode": rep["bridge_mode"],
            "total_trials": ov["total_trials"],
            "pass_rate": ov["pass_rate"],
            "pass_rate_ci95": ov["pass_rate_ci95"],
            "pair_accuracy": rep["paired"]["pair_accuracy"],
            "mean_tokens_per_trial": ov["mean_tokens_per_trial"],
            "total_tokens": ov["total_tokens"],
            "total_cost_usd": ov["total_cost_usd"],
            "pareto_optimal": False,
        })
    for idx, row in enumerate(rows):
        if row["total_trials"] == 0:
            row["pareto_optimal"] = False
            continue
        dominated = any(
            _strictly_dominates(other, row)
            for jdx, other in enumerate(rows)
            if jdx != idx and other["total_trials"] > 0
        )
        row["pareto_optimal"] = not dominated
    return rows


def _build_explicit_vs_latent(
    reports: Sequence[Mapping[str, Any]],
    trials_by_idx: Sequence[Sequence[TrialRecord]],
    *,
    bootstrap_samples: int,
    seed: int,
) -> dict[str, Any] | None:
    explicit_indices = [i for i, r in enumerate(reports) if r["bridge_mode"] == "explicit"]
    latent_indices = [i for i, r in enumerate(reports) if r["bridge_mode"] == "latent"]
    if not explicit_indices or not latent_indices:
        return None
    ei = explicit_indices[0]
    li = latent_indices[0]
    exp_rep = reports[ei]
    lat_rep = reports[li]
    comp = _compare_two_reports(
        exp_rep,
        lat_rep,
        trials_by_idx[ei],
        trials_by_idx[li],
        bootstrap_samples=bootstrap_samples,
        seed=seed,
    )
    exp_macro = exp_rep["macro_dag_overall"]
    lat_macro = lat_rep["macro_dag_overall"]
    exp_macro_rate = exp_macro["pass_rate"] if exp_macro["total_trials"] > 0 else None
    lat_macro_rate = lat_macro["pass_rate"] if lat_macro["total_trials"] > 0 else None
    return {
        "explicit_label": exp_rep["label"],
        "latent_label": lat_rep["label"],
        "explicit_reports": [reports[i]["label"] for i in explicit_indices],
        "latent_reports": [reports[i]["label"] for i in latent_indices],
        "overall_pass_rate_explicit": exp_rep["overall"]["pass_rate"],
        "overall_pass_rate_latent": lat_rep["overall"]["pass_rate"],
        "overall_pass_rate_delta": comp["accuracy_delta"],
        "macro_dag_pass_rate_explicit": exp_macro_rate,
        "macro_dag_pass_rate_latent": lat_macro_rate,
        "macro_dag_pass_rate_delta": _opt_diff(lat_macro_rate, exp_macro_rate),
        "pair_accuracy_explicit": exp_rep["paired"]["pair_accuracy"],
        "pair_accuracy_latent": lat_rep["paired"]["pair_accuracy"],
        "pair_accuracy_delta": comp["pair_accuracy_delta"],
        "yield_ratio_vs_pk_explicit": exp_rep["macro_dag_yield"]["yield_ratio_vs_pk"],
        "yield_ratio_vs_pk_latent": lat_rep["macro_dag_yield"]["yield_ratio_vs_pk"],
        "yield_ratio_vs_pk_delta": comp["macro_dag_yield"]["yield_ratio_vs_pk_delta"],
        "delta_ci95": comp["delta_ci95"],
        "mcnemar": comp["mcnemar"],
    }


_GATE_FLOAT_EPS = 1e-12


def _as_finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    fval = float(value)
    return fval if math.isfinite(fval) else None


def _validate_unit_interval(name: str, value: Any) -> float | None:
    """Validate an optional threshold in [0.0, 1.0], rejecting bool/NaN/Inf."""
    if value is None:
        return None
    fval = _as_finite_float(value)
    if fval is None:
        raise ValueError(f"{name} must be a finite number in [0.0, 1.0], got {value!r}")
    if fval < 0.0 or fval > 1.0:
        raise ValueError(f"{name} must be in [0.0, 1.0], got {value!r}")
    return 0.0 if fval == 0.0 else fval


def _validate_mcnemar_alpha(value: Any) -> float | None:
    """Validate optional McNemar alpha in (0.0, 1.0], rejecting bool/NaN/Inf/<=0."""
    if value is None:
        return None
    fval = _as_finite_float(value)
    if fval is None:
        raise ValueError(f"--mcnemar-alpha must be a finite number in (0.0, 1.0], got {value!r}")
    if fval <= 0.0 or fval > 1.0:
        raise ValueError(f"--mcnemar-alpha must be in (0.0, 1.0], got {value!r}")
    return fval


def _validate_gate_args(
    report_count: int,
    *,
    max_accuracy_drop: Any = None,
    max_pair_accuracy_drop: Any = None,
    max_false_sat_rate: Any = None,
    max_cert_gaming_delta: Any = None,
    mcnemar_alpha: Any = None,
) -> tuple[float | None, float | None, float | None, float | None, float | None]:
    acc_drop = _validate_unit_interval("--max-accuracy-drop", max_accuracy_drop)
    pair_drop = _validate_unit_interval("--max-pair-accuracy-drop", max_pair_accuracy_drop)
    false_sat = _validate_unit_interval("--max-false-sat-rate", max_false_sat_rate)
    cert_gaming = _validate_unit_interval("--max-cert-gaming-delta", max_cert_gaming_delta)
    alpha = _validate_mcnemar_alpha(mcnemar_alpha)

    if report_count < 2:
        comparison_flags: list[str] = []
        if acc_drop is not None:
            comparison_flags.append("--max-accuracy-drop")
        if pair_drop is not None:
            comparison_flags.append("--max-pair-accuracy-drop")
        if alpha is not None:
            comparison_flags.append("--mcnemar-alpha")
        if comparison_flags:
            joined = ", ".join(comparison_flags)
            raise ValueError(
                f"Comparison-only gate flag(s) {joined} require at least 2 reports "
                f"(baseline and candidate); got {report_count}."
            )
    return acc_drop, pair_drop, false_sat, cert_gaming, alpha


def _extract_unrounded_drop(
    comp: Mapping[str, Any],
    *,
    base_key: str,
    cand_key: str,
    delta_key: str,
) -> tuple[float, float] | None:
    """Return (drop, delta) using unrounded rates when available, else -delta."""
    base_rate = _as_finite_float(comp.get(base_key))
    cand_rate = _as_finite_float(comp.get(cand_key))
    if base_rate is not None and cand_rate is not None:
        if 0.0 <= base_rate <= 1.0 and 0.0 <= cand_rate <= 1.0:
            return base_rate - cand_rate, cand_rate - base_rate
        return None
    delta = _as_finite_float(comp.get(delta_key))
    if delta is None or delta < -1.0 or delta > 1.0:
        return None
    return -delta, delta


def _check_accuracy_drop_gate(
    comp: Mapping[str, Any],
    threshold: float,
) -> dict[str, Any] | None:
    base_label = str(comp.get("baseline_label") or "baseline")
    cand_label = str(comp.get("candidate_label") or "candidate")
    aligned = comp.get("aligned_item_count")
    has_aligned = isinstance(aligned, int) and not isinstance(aligned, bool) and aligned > 0
    extracted = _extract_unrounded_drop(
        comp,
        base_key="aligned_accuracy_baseline",
        cand_key="aligned_accuracy_candidate",
        delta_key="aligned_accuracy_delta",
    )
    if not has_aligned or extracted is None:
        return {
            "gate": "max_accuracy_drop",
            "baseline": base_label,
            "candidate": cand_label,
            "threshold": threshold,
            "actual": None,
            "message": (
                f"Candidate '{cand_label}' vs '{base_label}': aligned_accuracy_delta is "
                f"unavailable (aligned_item_count={aligned!r})."
            ),
        }
    drop, delta = extracted
    if drop > threshold + _GATE_FLOAT_EPS:
        actual = round(drop, 12)
        return {
            "gate": "max_accuracy_drop",
            "baseline": base_label,
            "candidate": cand_label,
            "threshold": threshold,
            "actual": actual,
            "message": (
                f"Candidate '{cand_label}' vs '{base_label}': aligned accuracy dropped by "
                f"{actual:.6f} (delta={delta:+.6f}), exceeding --max-accuracy-drop {threshold:.6f}."
            ),
        }
    return None


def _check_pair_accuracy_drop_gate(
    comp: Mapping[str, Any],
    threshold: float,
) -> dict[str, Any] | None:
    base_label = str(comp.get("baseline_label") or "baseline")
    cand_label = str(comp.get("candidate_label") or "candidate")
    extracted = _extract_unrounded_drop(
        comp,
        base_key="pair_accuracy_baseline",
        cand_key="pair_accuracy_candidate",
        delta_key="pair_accuracy_delta",
    )
    if extracted is None:
        return {
            "gate": "max_pair_accuracy_drop",
            "baseline": base_label,
            "candidate": cand_label,
            "threshold": threshold,
            "actual": None,
            "message": (
                f"Candidate '{cand_label}' vs '{base_label}': pair_accuracy_delta is unavailable."
            ),
        }
    drop, delta = extracted
    if drop > threshold + _GATE_FLOAT_EPS:
        actual = round(drop, 12)
        return {
            "gate": "max_pair_accuracy_drop",
            "baseline": base_label,
            "candidate": cand_label,
            "threshold": threshold,
            "actual": actual,
            "message": (
                f"Candidate '{cand_label}' vs '{base_label}': pair accuracy dropped by "
                f"{actual:.6f} (delta={delta:+.6f}), exceeding --max-pair-accuracy-drop {threshold:.6f}."
            ),
        }
    return None


def _check_mcnemar_gate(
    comp: Mapping[str, Any],
    alpha: float,
) -> dict[str, Any] | None:
    base_label = str(comp.get("baseline_label") or "baseline")
    cand_label = str(comp.get("candidate_label") or "candidate")
    aligned = comp.get("aligned_item_count")
    has_aligned = isinstance(aligned, int) and not isinstance(aligned, bool) and aligned > 0
    mc = comp.get("mcnemar")
    if not has_aligned or not isinstance(mc, Mapping):
        return {
            "gate": "mcnemar_alpha",
            "baseline": base_label,
            "candidate": cand_label,
            "threshold": alpha,
            "actual": None,
            "message": (
                f"Candidate '{cand_label}' vs '{base_label}': McNemar test unavailable "
                f"(aligned_item_count={aligned!r})."
            ),
        }

    base_only = mc.get("baseline_only")
    cand_only = mc.get("candidate_only")
    if (
        not isinstance(base_only, int)
        or isinstance(base_only, bool)
        or base_only < 0
        or not isinstance(cand_only, int)
        or isinstance(cand_only, bool)
        or cand_only < 0
    ):
        return {
            "gate": "mcnemar_alpha",
            "baseline": base_label,
            "candidate": cand_label,
            "threshold": alpha,
            "actual": None,
            "message": (
                f"Candidate '{cand_label}' vs '{base_label}': McNemar discordant counts "
                f"are unavailable."
            ),
        }

    # Only regressions (baseline_only > candidate_only) can fail --mcnemar-alpha.
    # Ties and statistically significant improvements must always pass.
    if base_only <= cand_only:
        return None

    p_val = _as_finite_float(mc.get("exact_p_value"))
    if p_val is None or p_val < 0.0 or p_val > 1.0:
        return {
            "gate": "mcnemar_alpha",
            "baseline": base_label,
            "candidate": cand_label,
            "threshold": alpha,
            "actual": None,
            "message": (
                f"Candidate '{cand_label}' vs '{base_label}': McNemar exact_p_value is "
                f"unavailable or out of [0.0, 1.0] despite regression "
                f"(baseline_only={base_only}, candidate_only={cand_only})."
            ),
        }

    if p_val <= alpha:
        return {
            "gate": "mcnemar_alpha",
            "baseline": base_label,
            "candidate": cand_label,
            "threshold": alpha,
            "actual": p_val,
            "message": (
                f"Candidate '{cand_label}' vs '{base_label}': statistically significant "
                f"regression (baseline_only={base_only} > candidate_only={cand_only}, "
                f"exact_p={p_val:.8f} <= --mcnemar-alpha {alpha:.8f})."
            ),
        }
    return None


def _check_paired_upper_bound_gate(
    rep: Mapping[str, Any],
    *,
    gate: str,
    field: str,
    flag: str,
    threshold: float,
) -> dict[str, Any] | None:
    label = str(rep.get("label") or "report")
    paired = rep.get("paired")
    val = _as_finite_float(paired.get(field)) if isinstance(paired, Mapping) else None
    if val is None or val < 0.0 or val > 1.0:
        return {
            "gate": gate,
            "target": label,
            "threshold": threshold,
            "actual": None,
            "message": f"Report '{label}': paired.{field} is unavailable (missing, invalid, or 0 UNSAT trials).",
        }
    if val > threshold + _GATE_FLOAT_EPS:
        actual = round(val, 12)
        return {
            "gate": gate,
            "target": label,
            "threshold": threshold,
            "actual": actual,
            "message": (
                f"Report '{label}': paired.{field} is {actual:.6f}, "
                f"exceeding {flag} {threshold:.6f}."
            ),
        }
    return None


def _extract_validated_comparisons(
    analysis: Mapping[str, Any],
    expected_count: int,
) -> list[Mapping[str, Any]]:
    raw_comps = analysis.get("comparisons")
    if not isinstance(raw_comps, Sequence) or isinstance(raw_comps, (str, bytes)):
        raise ValueError("analysis['comparisons'] must be a sequence of comparison mappings")
    comps = [c for c in raw_comps if isinstance(c, Mapping)]
    if len(comps) != len(raw_comps):
        raise ValueError("analysis['comparisons'] entries must be mappings")
    if len(comps) != expected_count:
        raise ValueError(
            f"analysis['comparisons'] length mismatch: expected {expected_count} "
            f"for {expected_count + 1} reports, got {len(comps)}."
        )
    return comps


def _evaluate_comparison_gates(
    comparisons: Sequence[Mapping[str, Any]],
    *,
    acc_drop: float | None,
    pair_drop: float | None,
    alpha: float | None,
) -> list[dict[str, Any]]:
    failures: list[dict[str, Any]] = []
    for comp in comparisons:
        if acc_drop is not None:
            fail = _check_accuracy_drop_gate(comp, acc_drop)
            if fail is not None:
                failures.append(fail)
        if pair_drop is not None:
            fail = _check_pair_accuracy_drop_gate(comp, pair_drop)
            if fail is not None:
                failures.append(fail)
        if alpha is not None:
            fail = _check_mcnemar_gate(comp, alpha)
            if fail is not None:
                failures.append(fail)
    return failures


def evaluate_eval_gates(
    analysis: Mapping[str, Any],
    *,
    max_accuracy_drop: float | None = None,
    max_pair_accuracy_drop: float | None = None,
    max_false_sat_rate: float | None = None,
    max_cert_gaming_delta: float | None = None,
    mcnemar_alpha: float | None = None,
) -> list[dict[str, Any]]:
    """Evaluate opt-in reasoning-regression CI gates without mutating `analysis`."""
    if not isinstance(analysis, Mapping):
        raise ValueError(f"analysis must be a mapping, got {type(analysis).__name__}")
    reports_raw = analysis.get("reports")
    if not isinstance(reports_raw, Sequence) or isinstance(reports_raw, (str, bytes)) or not reports_raw:
        raise ValueError("analysis must contain a non-empty 'reports' list")
    reports = [r for r in reports_raw if isinstance(r, Mapping)]
    if len(reports) != len(reports_raw):
        raise ValueError("analysis['reports'] entries must be mappings")

    acc_drop, pair_drop, false_sat, cert_gaming, alpha = _validate_gate_args(
        len(reports),
        max_accuracy_drop=max_accuracy_drop,
        max_pair_accuracy_drop=max_pair_accuracy_drop,
        max_false_sat_rate=max_false_sat_rate,
        max_cert_gaming_delta=max_cert_gaming_delta,
        mcnemar_alpha=mcnemar_alpha,
    )

    failures: list[dict[str, Any]] = []
    if acc_drop is not None or pair_drop is not None or alpha is not None:
        comps = _extract_validated_comparisons(analysis, len(reports) - 1)
        failures.extend(
            _evaluate_comparison_gates(
                comps,
                acc_drop=acc_drop,
                pair_drop=pair_drop,
                alpha=alpha,
            )
        )

    target_reports = reports[:1] if len(reports) == 1 else reports[1:]
    for rep in target_reports:
        if false_sat is not None:
            fail = _check_paired_upper_bound_gate(
                rep,
                gate="max_false_sat_rate",
                field="false_sat_rate",
                flag="--max-false-sat-rate",
                threshold=false_sat,
            )
            if fail is not None:
                failures.append(fail)
        if cert_gaming is not None:
            fail = _check_paired_upper_bound_gate(
                rep,
                gate="max_cert_gaming_delta",
                field="cert_gaming_delta",
                flag="--max-cert-gaming-delta",
                threshold=cert_gaming,
            )
            if fail is not None:
                failures.append(fail)
    return failures


def analyze_eval_reports(
    report_paths: Sequence[str | Path],
    *,
    bootstrap_samples: int = 2000,
    seed: int = 0,
    max_accuracy_drop: float | None = None,
    max_pair_accuracy_drop: float | None = None,
    max_false_sat_rate: float | None = None,
    max_cert_gaming_delta: float | None = None,
    mcnemar_alpha: float | None = None,
) -> dict[str, Any]:
    """Run single-report forensics, multi-report comparisons, and opt-in CI gates."""
    if not report_paths:
        raise ValueError("At least one report path is required")
    if isinstance(bootstrap_samples, bool) or not isinstance(bootstrap_samples, int) or bootstrap_samples < 1:
        raise ValueError(f"bootstrap_samples must be >= 1, got {bootstrap_samples!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}")

    acc_drop, pair_drop, false_sat, cert_gaming, alpha = _validate_gate_args(
        len(report_paths),
        max_accuracy_drop=max_accuracy_drop,
        max_pair_accuracy_drop=max_pair_accuracy_drop,
        max_false_sat_rate=max_false_sat_rate,
        max_cert_gaming_delta=max_cert_gaming_delta,
        mcnemar_alpha=mcnemar_alpha,
    )

    paths = [Path(p) for p in report_paths]
    labels = _assign_labels(paths)
    motif_cache: dict[str, str] = {}

    reports: list[dict[str, Any]] = []
    trials_by_idx: list[list[TrialRecord]] = []
    for path, label in zip(paths, labels, strict=True):
        rep, trials = _analyze_single_report(path, label, motif_cache)
        reports.append(rep)
        trials_by_idx.append(trials)

    comparisons: list[dict[str, Any]] = []
    if len(reports) >= 2:
        base_rep = reports[0]
        base_trials = trials_by_idx[0]
        for idx in range(1, len(reports)):
            comparisons.append(
                _compare_two_reports(
                    base_rep,
                    reports[idx],
                    base_trials,
                    trials_by_idx[idx],
                    bootstrap_samples=bootstrap_samples,
                    seed=seed,
                )
            )

    explicit_vs_latent = _build_explicit_vs_latent(
        reports,
        trials_by_idx,
        bootstrap_samples=bootstrap_samples,
        seed=seed,
    )
    pareto_table = _build_pareto_table(reports)

    analysis: dict[str, Any] = {
        "ok": True,
        "schema_version": "1",
        "report_count": len(reports),
        "bootstrap_samples": bootstrap_samples,
        "seed": seed,
        "reports": reports,
        "primary": reports[0],
        "comparisons": comparisons,
        "explicit_vs_latent": explicit_vs_latent,
        "pareto_table": pareto_table,
    }
    if len(reports) == 1:
        primary = reports[0]
        for key in (
            "model",
            "bridge_mode",
            "require_unsat_cert",
            "overall",
            "single_theory_overall",
            "macro_dag_overall",
            "by_level",
            "by_theory",
            "by_motif",
            "macro_dag_yield",
            "paired",
            "failed_trials",
            "reason_taxonomy",
            "raw_reason_counts",
            "by_unit_failed_reason",
            "first_failing_hop",
            "percentiles",
            "latency_s",
            "total_tokens",
            "total_prompt_tokens",
            "total_completion_tokens",
            "total_reasoning_tokens",
            "total_cost_usd",
        ):
            analysis[key] = primary[key]

    gate_failures = evaluate_eval_gates(
        analysis,
        max_accuracy_drop=acc_drop,
        max_pair_accuracy_drop=pair_drop,
        max_false_sat_rate=false_sat,
        max_cert_gaming_delta=cert_gaming,
        mcnemar_alpha=alpha,
    )
    analysis["gate_failures"] = gate_failures
    if gate_failures:
        analysis["ok"] = False
        analysis["error_code"] = "GATE_REJECTED"
        analysis["retryable"] = False
        analysis["message"] = f"{len(gate_failures)} evaluation CI gate(s) failed."
        analysis["hint"] = "Inspect 'gate_failures' for threshold violations or missing metrics."
    return analysis


def _fmt_num(val: Any, digits: int = 3) -> str:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return f"{val:.{digits}f}"
    return "n/a"


def _fmt_signed_num(val: Any, digits: int = 3) -> str:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return f"{val:+.{digits}f}"
    return "n/a"


def _fmt_ci(ci: Any) -> str:
    if (
        isinstance(ci, Sequence)
        and not isinstance(ci, (str, bytes))
        and len(ci) == 2
        and isinstance(ci[0], (int, float))
        and isinstance(ci[1], (int, float))
    ):
        return f"[{ci[0]:.3f}, {ci[1]:.3f}]"
    return "n/a"


def _append_report_markdown(lines: list[str], rep: Mapping[str, Any]) -> None:
    ov = rep["overall"]
    paired = rep["paired"]
    yd = rep["macro_dag_yield"]
    hop = rep["first_failing_hop"]
    lines.extend([
        f"## Report: `{rep['label']}`",
        "",
        (
            f"- **Model:** `{rep['model'] or 'unknown'}` (`bridge_mode={rep['bridge_mode'] or 'none'}`, "
            f"`require_unsat_cert={rep['require_unsat_cert']}`, `oracle={rep['oracle']}`)"
        ),
        (
            f"- **Overall:** {ov['passed_trials']}/{ov['total_trials']} "
            f"({ov['pass_rate']:.3f}, 95% CI={_fmt_ci(ov['pass_rate_ci95'])})"
        ),
        (
            f"- **Twin Pairs:** pairs={paired['pair_count']} "
            f"(both_pass={paired['both_pass']}, sat_only={paired['sat_only']}, "
            f"unsat_only={paired['unsat_only']}, both_fail={paired['both_fail']}), "
            f"pair_acc={_fmt_num(paired['pair_accuracy'])}, "
            f"false_sat={paired['false_sat_count']}/{paired['unsat_total']} ({_fmt_num(paired['false_sat_rate'])}), "
            f"false_unsat={paired['false_unsat_count']}/{paired['sat_total']} ({_fmt_num(paired['false_unsat_rate'])}), "
            f"cert_gaming={paired['cert_gaming_count']}/{paired['unsat_total']} ({_fmt_num(paired['cert_gaming_delta'])})"
        ),
        (
            f"- **MacroDAG Yield:** observed={_fmt_num(yd['observed_composed_pass_rate'])}, "
            f"expected_pk={_fmt_num(yd['mean_expected_pk_baseline'])}, "
            f"ratio={_fmt_num(yd['yield_ratio_vs_pk'])}, delta={_fmt_num(yd['yield_delta_vs_pk'])}"
        ),
        (
            f"- **First Failing Hop:** evaluated={hop['evaluated_trials']}, "
            f"u1={hop['u1']}, u2={hop['u2']}, u3+={hop['u3+']}, unknown={hop['unknown']}"
        ),
        "",
        "| Failure Bucket | Count |",
        "|---|---:|",
    ])
    for bucket, cnt in rep["reason_taxonomy"].items():
        lines.append(f"| `{bucket}` | {cnt} |")
    lines.append("")

    lat = rep["percentiles"]["latency_s"]
    tok = rep["percentiles"]["total_tokens"]
    lines.extend([
        "| Metric | Count | Mean | Min | p50 | p90 | p95 | Max |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        (
            f"| `latency_s` | {lat['count']} | {lat['mean']:.3f} | {lat['min']:.3f} | "
            f"{lat['p50']:.3f} | {lat['p90']:.3f} | {lat['p95']:.3f} | {lat['max']:.3f} |"
        ),
        (
            f"| `total_tokens` | {tok['count']} | {tok['mean']:.1f} | {tok['min']:.1f} | "
            f"{tok['p50']:.1f} | {tok['p90']:.1f} | {tok['p95']:.1f} | {tok['max']:.1f} |"
        ),
        "",
    ])


def _append_gate_failures_markdown(
    lines: list[str],
    gate_failures: Any,
) -> None:
    if not isinstance(gate_failures, Sequence) or isinstance(gate_failures, (str, bytes)):
        return
    if not gate_failures:
        return
    lines.extend([
        "## Gate Failures",
        "",
        "| Gate | Target | Threshold | Actual | Details |",
        "|---|---|---:|---:|---|",
    ])
    for item in gate_failures:
        if not isinstance(item, Mapping):
            continue
        gate = str(item.get("gate") or "unknown")
        if "candidate" in item and "baseline" in item:
            target = f"{item['candidate']} vs {item['baseline']}"
        else:
            target = str(item.get("target") or "report")
        lines.append(
            f"| `{gate}` | `{target}` | {_fmt_num(item.get('threshold'), 6)} | "
            f"{_fmt_num(item.get('actual'), 6)} | {item.get('message', '')} |"
        )
    lines.append("")


def render_markdown_analysis(analysis: dict[str, Any]) -> str:
    """Render structured forensics and multi-report comparisons as Markdown."""
    lines = ["# Evaluation Forensics Report", ""]
    _append_gate_failures_markdown(lines, analysis.get("gate_failures"))
    pareto = analysis.get("pareto_table") or []
    if pareto:
        lines.extend([
            "## Summary & Pareto Frontier",
            "",
            "| Label | Model | Bridge | Trials | Pass Rate | 95% CI | Pair Acc | Mean Tokens | Cost (USD) | Pareto |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---|",
        ])
        for row in pareto:
            lines.append(
                f"| `{row['label']}` | `{row['model'] or 'unknown'}` | "
                f"`{row['bridge_mode'] or 'none'}` | {row['total_trials']} | "
                f"{row['pass_rate']:.3f} | {_fmt_ci(row['pass_rate_ci95'])} | "
                f"{_fmt_num(row['pair_accuracy'])} | {row['mean_tokens_per_trial']:.1f} | "
                f"{row['total_cost_usd']:.6f} | {row['pareto_optimal']} |"
            )
        lines.append("")

    comparisons = analysis.get("comparisons") or []
    if comparisons:
        lines.extend([
            "## Baseline vs Candidate Comparisons",
            "",
            "| Baseline | Candidate | Aligned | McNemar (a/b/c/d) | Exact p | Asym p | Aligned Delta | Overall Delta | Bootstrap 95% CI | Pair Acc Delta |",
            "|---|---|---:|---|---:|---:|---:|---:|---|---:|",
        ])
        for comp in comparisons:
            mc = comp["mcnemar"]
            mc_str = f"{mc['both_pass']}/{mc['baseline_only']}/{mc['candidate_only']}/{mc['both_fail']}"
            lines.append(
                f"| `{comp['baseline_label']}` | `{comp['candidate_label']}` | "
                f"{comp['aligned_item_count']} | {mc_str} | {mc['exact_p_value']:.4f} | "
                f"{mc['asymptotic_p_value']:.4f} | {_fmt_signed_num(comp.get('aligned_accuracy_delta'))} | "
                f"{_fmt_signed_num(comp.get('accuracy_delta'))} | "
                f"{_fmt_ci(comp['delta_ci95'])} | {_fmt_num(comp['pair_accuracy_delta'])} |"
            )
        lines.append("")

    evl = analysis.get("explicit_vs_latent")
    if isinstance(evl, dict):
        lines.extend([
            "## Explicit vs Latent Bridge Summary",
            "",
            (
                f"- **Explicit (`{evl['explicit_label']}`) vs Latent (`{evl['latent_label']}`):** "
                f"overall={evl['overall_pass_rate_explicit']:.3f} -> {evl['overall_pass_rate_latent']:.3f} "
                f"(delta={evl['overall_pass_rate_delta']:+.3f}, 95% CI={_fmt_ci(evl['delta_ci95'])}), "
                f"macro_dag={_fmt_num(evl['macro_dag_pass_rate_explicit'])} -> "
                f"{_fmt_num(evl['macro_dag_pass_rate_latent'])}, "
                f"pair_acc={_fmt_num(evl['pair_accuracy_explicit'])} -> "
                f"{_fmt_num(evl['pair_accuracy_latent'])}"
            ),
            "",
        ])

    for rep in analysis.get("reports", []):
        _append_report_markdown(lines, rep)

    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for cspgen analyze-eval."""
    parser = argparse.ArgumentParser(
        description="Run evaluation forensics and statistical comparisons across eval-pilot JSON reports."
    )
    parser.add_argument(
        "reports",
        nargs="+",
        help="One or more eval-pilot JSON report paths (first report acts as baseline in multi-report mode).",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Optional path to write pure-ASCII JSON forensics summary.",
    )
    parser.add_argument(
        "--markdown-output",
        default=None,
        help="Optional path to write Markdown forensics report.",
    )
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=2000,
        help="Number of paired bootstrap resamples for delta 95%% CIs (default: 2000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="PRNG seed for paired bootstrap resampling (default: 0).",
    )
    parser.add_argument(
        "--max-accuracy-drop",
        type=float,
        default=None,
        help="Opt-in CI gate (multi-report only): max allowed aligned accuracy drop (baseline - candidate) in [0.0, 1.0].",
    )
    parser.add_argument(
        "--max-pair-accuracy-drop",
        type=float,
        default=None,
        help="Opt-in CI gate (multi-report only): max allowed twin-pair accuracy drop (baseline - candidate) in [0.0, 1.0].",
    )
    parser.add_argument(
        "--max-false-sat-rate",
        type=float,
        default=None,
        help="Opt-in CI gate: max allowed paired false_sat_rate in [0.0, 1.0].",
    )
    parser.add_argument(
        "--max-cert-gaming-delta",
        type=float,
        default=None,
        help="Opt-in CI gate: max allowed paired cert_gaming_delta in [0.0, 1.0].",
    )
    parser.add_argument(
        "--mcnemar-alpha",
        type=float,
        default=None,
        help="Opt-in CI gate (multi-report only): McNemar regression significance threshold alpha in (0.0, 1.0].",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Print pure-ASCII JSON analysis to stdout.",
    )
    return parser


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


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for cspgen analyze-eval."""
    try:
        args, json_mode, code = parse_args_json_aware(
            build_parser(),
            list(argv) if argv is not None else None,
        )
    except SystemExit as exc:
        # Reserve exit code 2 exclusively for CI gate failures (non-JSON argparse errors exit 1).
        return 0 if exc.code in (0, None) else 1
    if args is None:
        return code

    if isinstance(args.bootstrap_samples, bool) or args.bootstrap_samples < 1:
        return _emit_cli_error(
            json_mode,
            "INVALID_ARGS",
            f"--bootstrap-samples must be >= 1, got {args.bootstrap_samples}",
            "Pass a positive integer >= 1 to --bootstrap-samples.",
        )

    try:
        acc_drop, pair_drop, false_sat, cert_gaming, alpha = _validate_gate_args(
            len(args.reports),
            max_accuracy_drop=args.max_accuracy_drop,
            max_pair_accuracy_drop=args.max_pair_accuracy_drop,
            max_false_sat_rate=args.max_false_sat_rate,
            max_cert_gaming_delta=args.max_cert_gaming_delta,
            mcnemar_alpha=args.mcnemar_alpha,
        )
    except ValueError as err:
        return _emit_cli_error(
            json_mode,
            "INVALID_ARGS",
            str(err),
            "Check CI gate threshold bounds and pass at least 2 reports for comparison-only gates.",
        )

    try:
        analysis = analyze_eval_reports(
            args.reports,
            bootstrap_samples=args.bootstrap_samples,
            seed=args.seed,
            max_accuracy_drop=acc_drop,
            max_pair_accuracy_drop=pair_drop,
            max_false_sat_rate=false_sat,
            max_cert_gaming_delta=cert_gaming,
            mcnemar_alpha=alpha,
        )
    except (OSError, json.JSONDecodeError, ValueError) as err:
        return _emit_cli_error(
            json_mode,
            "AUDIT_FAILED",
            f"Error analyzing eval reports: {err}",
            "Check that every report path exists and contains valid eval-pilot JSON.",
        )

    try:
        if args.output:
            _write_json_payload(args.output, analysis)
        if args.markdown_output:
            md_dest = Path(args.markdown_output)
            md_dest.parent.mkdir(parents=True, exist_ok=True)
            md_dest.write_text(render_markdown_analysis(analysis), encoding="utf-8")
    except OSError as err:
        return _emit_cli_error(
            json_mode,
            "INVALID_ARGS",
            f"Error writing analysis output: {err}",
            "Check output path permissions and parent directories.",
        )

    if args.json:
        emit_json(analysis)
    else:
        print(render_markdown_analysis(analysis))
    return 2 if analysis["gate_failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
