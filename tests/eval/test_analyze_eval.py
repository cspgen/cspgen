"""Tests for coupled twin-pair metrics, live concurrency, and cspgen analyze-eval."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from scripts.eval.analyze_eval import (
    _mcnemar_exact_p,
    analyze_eval_reports,
    build_parser,
    evaluate_eval_gates,
    render_markdown_analysis,
)
from scripts.eval.analyze_eval import main as analyze_main
from scripts.eval.run_receiver_pilot import (
    EvalItem,
    TrialRecord,
    _wilson_ci,
    compute_paired_metrics,
    compute_pilot_summary,
    load_eval_item,
    render_markdown_report,
    run_pilot,
)
from scripts.eval.run_receiver_pilot import build_parser as pilot_build_parser
from scripts.eval.run_receiver_pilot import main as pilot_main

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_synthetic_pilot_reports(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Create coupled synthetic explicit/latent/oracle pilot reports for forensics tests."""
    # 6 twin pairs (12 trials) covering linear_2 and chain_deep motifs.
    # Explicit outcomes: 6/12 pass (50%), both_pass=2, sat_only=1, unsat_only=1, both_fail=2.
    # Explicit failures (6): 2 sat_mismatch, 1 witness_rejected, 3 unit_failed (u1, u2, u3+).
    explicit_trials = [
        # pair 1: both_pass (linear_2)
        _make_trial_dict(
            "p1_sat", kind="macro_dag", theory="macro_dag", pair_id="p1", motif="linear_2",
            expected_sat=True, predicted_sat=True, passed=True,
            latency_s=0.4, total_tokens=120, cost_usd=0.001,
        ),
        _make_trial_dict(
            "p1_unsat", kind="macro_dag", theory="macro_dag", pair_id="p1", motif="linear_2",
            expected_sat=False, predicted_sat=False, passed=True,
            latency_s=0.5, total_tokens=130, cost_usd=0.001,
        ),
        # pair 2: both_pass (single_theory)
        _make_trial_dict(
            "p2_sat", kind="single_theory", theory="step_precedence", pair_id="p2",
            expected_sat=True, predicted_sat=True, passed=True,
            latency_s=0.3, total_tokens=100, cost_usd=0.0008,
        ),
        _make_trial_dict(
            "p2_unsat", kind="single_theory", theory="step_precedence", pair_id="p2",
            expected_sat=False, predicted_sat=False, passed=True,
            latency_s=0.35, total_tokens=110, cost_usd=0.0008,
        ),
        # pair 3: sat_only (linear_2; UNSAT fails with sat_mismatch)
        _make_trial_dict(
            "p3_sat", kind="macro_dag", theory="macro_dag", pair_id="p3", motif="linear_2",
            expected_sat=True, predicted_sat=True, passed=True,
            latency_s=0.6, total_tokens=140, cost_usd=0.0012,
        ),
        _make_trial_dict(
            "p3_unsat", kind="macro_dag", theory="macro_dag", pair_id="p3", motif="linear_2",
            expected_sat=False, predicted_sat=True, passed=False, reason="sat_mismatch",
            latency_s=0.7, total_tokens=150, cost_usd=0.0012,
        ),
        # pair 4: unsat_only (single_theory; SAT fails with witness_rejected)
        _make_trial_dict(
            "p4_sat", kind="single_theory", theory="pair_exclusion", pair_id="p4",
            expected_sat=True, predicted_sat=True, passed=False, reason="witness_rejected",
            latency_s=0.55, total_tokens=135, cost_usd=0.001,
        ),
        _make_trial_dict(
            "p4_unsat", kind="single_theory", theory="pair_exclusion", pair_id="p4",
            expected_sat=False, predicted_sat=False, passed=True,
            latency_s=0.45, total_tokens=125, cost_usd=0.001,
        ),
        # pair 5: both_fail (chain_deep; u1 and u2 unit failures)
        _make_trial_dict(
            "p5_sat", kind="macro_dag", theory="macro_dag", pair_id="p5", motif="chain_deep",
            expected_sat=True, predicted_sat=True, passed=False, reason="unit_failed:u1:T1.2",
            unit_theories={"u1": "T1.2", "u2": "T2.1", "u3": "T2.2a"},
            unit_results={"u1": False, "u2": True, "u3": True},
            latency_s=0.8, total_tokens=200, cost_usd=0.002,
        ),
        _make_trial_dict(
            "p5_unsat", kind="macro_dag", theory="macro_dag", pair_id="p5", motif="chain_deep",
            expected_sat=False, predicted_sat=True, passed=False, reason="unit_failed:u2:T2.1",
            unit_theories={"u1": "T1.2", "u2": "T2.1", "u3": "T2.2a"},
            unit_results={"u1": True, "u2": False, "u3": True},
            latency_s=0.9, total_tokens=210, cost_usd=0.002,
        ),
        # pair 6: both_fail (chain_deep; u3+ unit failure and sat_mismatch)
        _make_trial_dict(
            "p6_sat", kind="macro_dag", theory="macro_dag", pair_id="p6", motif="chain_deep",
            expected_sat=True, predicted_sat=True, passed=False, reason="unit_failed:u3:T2.2a",
            unit_theories={"u1": "T1.2", "u2": "T2.1", "u3": "T2.2a"},
            unit_results={"u1": True, "u2": True, "u3": False},
            latency_s=1.0, total_tokens=220, cost_usd=0.0022,
        ),
        _make_trial_dict(
            "p6_unsat", kind="macro_dag", theory="macro_dag", pair_id="p6", motif="chain_deep",
            expected_sat=False, predicted_sat=True, passed=False, reason="sat_mismatch",
            latency_s=0.85, total_tokens=190, cost_usd=0.0018,
        ),
    ]

    # Latent outcomes: 4/12 pass (delta = -2/12 vs explicit).
    latent_trials = [dict(t) for t in explicit_trials]
    latent_trials[1] = {**latent_trials[1], "predicted_sat": True, "passed": False, "reason": "sat_mismatch"}
    latent_trials[4] = {**latent_trials[4], "predicted_sat": False, "passed": False, "reason": "sat_mismatch"}

    # Oracle outcomes: 12/12 pass, zero cost.
    oracle_trials = [
        {
            **t,
            "predicted_sat": t["expected_sat"],
            "passed": True,
            "reason": None,
            "unit_results": {k: True for k in t["unit_theories"]},
            "cost_usd": 0.0,
            "total_tokens": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "latency_s": 0.01,
        }
        for t in explicit_trials
    ]

    exp_path = _write_report(
        tmp_path / "report_l2_explicit.json",
        explicit_trials,
        bridge_mode="explicit",
    )
    lat_path = _write_report(
        tmp_path / "report_l2_latent.json",
        latent_trials,
        bridge_mode="latent",
    )
    ora_path = _write_report(
        tmp_path / "oracle_l2_explicit.json",
        oracle_trials,
        model="oracle",
        bridge_mode="explicit",
        oracle=True,
    )
    return exp_path, lat_path, ora_path


def _make_trial_dict(
    item_id: str,
    *,
    kind: str = "single_theory",
    theory: str = "step_precedence",
    level: int = 2,
    expected_sat: bool = True,
    predicted_sat: bool | None = True,
    passed: bool = True,
    reason: str | None = None,
    unit_theories: dict[str, str] | None = None,
    unit_results: dict[str, bool] | None = None,
    total_tokens: int = 100,
    cost_usd: float = 0.001,
    latency_s: float = 0.5,
    unsat_cert_status: str | None = None,
    pair_id: str | None = None,
    motif: str | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "item_id": item_id,
        "kind": kind,
        "theory": theory,
        "level": level,
        "model": "mock/model",
        "expected_sat": expected_sat,
        "predicted_sat": predicted_sat,
        "passed": passed,
        "reason": reason,
        "unit_theories": unit_theories or {},
        "unit_results": unit_results or {},
        "prompt_tokens": total_tokens // 2,
        "completion_tokens": total_tokens - (total_tokens // 2),
        "total_tokens": total_tokens,
        "cost_usd": cost_usd,
        "latency_s": latency_s,
    }
    if unsat_cert_status is not None:
        out["unsat_cert_status"] = unsat_cert_status
    if pair_id is not None:
        out["pair_id"] = pair_id
    if motif is not None:
        out["motif"] = motif
    return out


def _write_report(
    path: Path,
    trials: list[dict[str, Any]],
    *,
    model: str = "mock/model",
    bridge_mode: str | None = "explicit",
    oracle: bool = False,
    require_unsat_cert: bool = False,
) -> Path:
    payload = {
        "schema_version": "1",
        "generated_at": "2026-12-06T00:00:00+00:00",
        "model": model,
        "oracle": oracle,
        "bridge_mode": bridge_mode,
        "require_unsat_cert": require_unsat_cert,
        "summary": {},
        "trials": trials,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def test_single_report_forensics_on_synthetic_pilot_reports(tmp_path: Path) -> None:
    exp_report, lat_report, _ = _write_synthetic_pilot_reports(tmp_path)
    exp_analysis = analyze_eval_reports([exp_report], bootstrap_samples=200, seed=0)
    assert exp_analysis["report_count"] == 1
    assert exp_analysis["primary"]["label"] == "report_l2_explicit"
    assert exp_analysis["overall"]["total_trials"] == 12
    assert exp_analysis["overall"]["passed_trials"] == 6
    assert exp_analysis["overall"]["pass_rate"] == pytest.approx(0.5)
    assert exp_analysis["overall"]["pass_rate_ci95"] == _wilson_ci(6, 12)

    paired = exp_analysis["paired"]
    assert paired["pair_count"] == 6
    assert paired["sat_total"] == 6
    assert paired["unsat_total"] == 6
    assert (
        paired["both_pass"] + paired["sat_only"] + paired["unsat_only"] + paired["both_fail"]
        == 6
    )
    assert paired["both_pass"] == 2
    assert paired["sat_only"] == 1
    assert paired["unsat_only"] == 1
    assert paired["both_fail"] == 2
    assert paired["pair_accuracy"] == pytest.approx(2 / 6)
    assert paired["false_sat_count"] == 3
    assert paired["false_sat_rate"] == pytest.approx(3 / 6)
    assert paired["false_unsat_count"] == 0
    assert paired["false_unsat_rate"] == pytest.approx(0.0)
    assert paired["cert_gaming_count"] == 0
    assert paired["cert_gaming_delta"] == pytest.approx(0.0)

    tax = exp_analysis["reason_taxonomy"]
    assert sum(tax.values()) == exp_analysis["failed_trials"] == 6
    assert tax["sat_mismatch"] == 2
    assert tax["witness_rejected"] == 1
    assert tax["unit_failed"] == 3
    assert sum(exp_analysis["by_unit_failed_reason"].values()) == 3
    assert "unit_failed:u1" in exp_analysis["by_unit_failed_reason"]

    hop = exp_analysis["first_failing_hop"]
    assert hop["evaluated_trials"] == 3
    assert hop["u1"] + hop["u2"] + hop["u3+"] + hop["unknown"] == 3
    assert hop["u1"] == 1
    assert hop["u2"] == 1
    assert hop["u3+"] == 1

    assert set(exp_analysis["by_motif"].keys()) == {"chain_deep", "linear_2"}
    lat = exp_analysis["percentiles"]["latency_s"]
    assert lat["count"] == 12
    assert lat["min"] <= lat["p50"] <= lat["p90"] <= lat["p95"] <= lat["max"]

    lat_analysis = analyze_eval_reports([lat_report], bootstrap_samples=200, seed=0)
    assert lat_analysis["overall"]["passed_trials"] == 4
    assert lat_analysis["paired"]["pair_count"] == 6
    assert lat_analysis["reason_taxonomy"]["sat_mismatch"] == 4

    md = render_markdown_analysis(exp_analysis)
    assert "Evaluation Forensics Report" in md
    assert "report_l2_explicit" in md


def test_multi_report_comparison_on_synthetic_explicit_latent_oracle(tmp_path: Path) -> None:
    exp_report, lat_report, ora_report = _write_synthetic_pilot_reports(tmp_path)
    a1 = analyze_eval_reports(
        [exp_report, lat_report, ora_report],
        bootstrap_samples=500,
        seed=42,
    )
    a2 = analyze_eval_reports(
        [exp_report, lat_report, ora_report],
        bootstrap_samples=500,
        seed=42,
    )
    assert a1["report_count"] == 3
    assert len(a1["comparisons"]) == 2
    assert a1["comparisons"][0]["delta_ci95"] == a2["comparisons"][0]["delta_ci95"]

    lat_comp = a1["comparisons"][0]
    assert lat_comp["baseline_label"] == "report_l2_explicit"
    assert lat_comp["candidate_label"] == "report_l2_latent"
    assert lat_comp["aligned_item_count"] == 12
    assert lat_comp["only_in_baseline_count"] == 0
    assert lat_comp["only_in_candidate_count"] == 0
    mc = lat_comp["mcnemar"]
    assert mc["both_pass"] + mc["baseline_only"] + mc["candidate_only"] + mc["both_fail"] == 12
    assert 0.0 <= mc["exact_p_value"] <= 1.0
    assert 0.0 <= mc["asymptotic_p_value"] <= 1.0
    assert lat_comp["accuracy_delta"] == pytest.approx(-2 / 12, abs=1e-6)

    ora_comp = a1["comparisons"][1]
    assert ora_comp["candidate_label"] == "oracle_l2_explicit"
    assert ora_comp["accuracy_delta"] == pytest.approx(0.5)
    assert ora_comp["mcnemar"]["baseline_only"] == 0
    assert ora_comp["mcnemar"]["candidate_only"] == 6

    evl = a1["explicit_vs_latent"]
    assert evl is not None
    assert evl["explicit_label"] == "report_l2_explicit"
    assert evl["latent_label"] == "report_l2_latent"
    assert evl["overall_pass_rate_delta"] == pytest.approx(-2 / 12, abs=1e-6)

    pareto = {row["label"]: row for row in a1["pareto_table"]}
    assert pareto["oracle_l2_explicit"]["pareto_optimal"] is True
    assert pareto["report_l2_explicit"]["pareto_optimal"] is False
    assert pareto["report_l2_latent"]["pareto_optimal"] is False

    md = render_markdown_analysis(a1)
    assert "Baseline vs Candidate Comparisons" in md
    assert "Explicit vs Latent Bridge Summary" in md


def test_paired_metrics_and_cert_gaming_delta_with_synthetic_fixtures() -> None:
    trials = [
        # Pair 1 via explicit pair_id: both pass
        _make_trial_dict("custom_a", pair_id="p1", expected_sat=True, predicted_sat=True, passed=True),
        _make_trial_dict("custom_b", pair_id="p1", expected_sat=False, predicted_sat=False, passed=True),
        # Pair 2 via _sat/_unsat suffix: SAT passes, UNSAT fails due to cert gaming
        _make_trial_dict("item2_sat", expected_sat=True, predicted_sat=True, passed=True),
        _make_trial_dict(
            "item2_unsat",
            expected_sat=False,
            predicted_sat=False,
            passed=False,
            reason="missing_unsat_certificate",
            unsat_cert_status="failed",
        ),
        # Pair 3: false UNSAT on SAT, false SAT on UNSAT
        _make_trial_dict(
            "item3_sat",
            expected_sat=True,
            predicted_sat=False,
            passed=False,
            reason="sat_mismatch",
        ),
        _make_trial_dict(
            "item3_unsat",
            expected_sat=False,
            predicted_sat=True,
            passed=False,
            reason="sat_mismatch",
        ),
        # Pair 4: SAT fails witness, UNSAT passes
        _make_trial_dict(
            "item4_sat",
            expected_sat=True,
            predicted_sat=True,
            passed=False,
            reason="witness_rejected",
        ),
        _make_trial_dict(
            "item4_unsat",
            expected_sat=False,
            predicted_sat=False,
            passed=True,
        ),
        # Pair 5 (MacroDAG): SAT passes, UNSAT fails missing_upstream_unit_witnesses (no unsat_cert_status)
        _make_trial_dict(
            "dag5_sat",
            kind="macro_dag",
            theory="macro_dag",
            expected_sat=True,
            predicted_sat=True,
            passed=True,
        ),
        _make_trial_dict(
            "dag5_unsat",
            kind="macro_dag",
            theory="macro_dag",
            expected_sat=False,
            predicted_sat=False,
            passed=False,
            reason="missing_upstream_unit_witnesses",
        ),
        # Unpaired singleton: excluded from pair_count, included in sat_total/false_unsat_count
        _make_trial_dict(
            "singleton_sat",
            expected_sat=True,
            predicted_sat=False,
            passed=False,
            reason="sat_mismatch",
        ),
    ]
    paired = compute_paired_metrics(trials)
    assert paired["pair_count"] == 5
    assert paired["both_pass"] == 1
    assert paired["sat_only"] == 2
    assert paired["unsat_only"] == 1
    assert paired["both_fail"] == 1
    assert paired["pair_accuracy"] == pytest.approx(0.2)
    assert paired["pair_accuracy_ci95"] == _wilson_ci(1, 5)
    assert paired["sat_total"] == 6
    assert paired["unsat_total"] == 5
    assert paired["false_sat_count"] == 1
    assert paired["false_sat_rate"] == pytest.approx(0.2)
    assert paired["false_unsat_count"] == 2
    assert paired["false_unsat_rate"] == pytest.approx(2 / 6)
    assert paired["cert_gaming_count"] == 2
    assert paired["cert_gaming_delta"] == pytest.approx(0.4)

    # Check TrialRecord compatibility + render_markdown_report Twin-Pair section
    rec_trials = [
        TrialRecord(
            item_id="t_sat", kind="single_theory", theory="step_precedence", level=2,
            model="m", expected_sat=True, predicted_sat=True, passed=True,
            reason=None, unit_theories={}, unit_results={},
        ),
        TrialRecord(
            item_id="t_unsat", kind="single_theory", theory="step_precedence", level=2,
            model="m", expected_sat=False, predicted_sat=False, passed=False,
            reason="wrong_unsat_unit", unit_theories={}, unit_results={},
            unsat_cert_status="failed",
        ),
    ]
    summary = compute_pilot_summary(rec_trials)
    assert summary["paired"]["pair_count"] == 1
    assert summary["paired"]["cert_gaming_delta"] == pytest.approx(1.0)
    md = render_markdown_report({
        "model": "m",
        "oracle": False,
        "generated_at": "2026-12-06T00:00:00Z",
        "summary": summary,
    })
    assert "## Twin-Pair Metrics" in md


def test_synthetic_mcnemar_first_hop_taxonomy_and_pareto(tmp_path: Path) -> None:
    # 8 aligned items: a=1, b=0, c=6, d=1 -> exact_p = 2 * C(6,0) / 2^6 = 2/64 = 0.03125
    base_trials = [
        _make_trial_dict("x0", passed=True, total_tokens=200, cost_usd=0.002),
        _make_trial_dict("x1", passed=False, reason="parse_error", total_tokens=200, cost_usd=0.002),
        _make_trial_dict("x2", passed=False, reason="sat_mismatch", total_tokens=200, cost_usd=0.002),
        _make_trial_dict("x3", passed=False, reason="missing_key:Order", total_tokens=200, cost_usd=0.002),
        _make_trial_dict("x4", passed=False, reason="missing_response", total_tokens=200, cost_usd=0.002),
        _make_trial_dict("x5", passed=False, reason="receiver_error: timeout", total_tokens=200, cost_usd=0.002),
        _make_trial_dict("x6", passed=False, reason="weird_unknown_reason", total_tokens=200, cost_usd=0.002),
        _make_trial_dict(
            "x7",
            kind="macro_dag",
            theory="macro_dag",
            passed=False,
            reason="unit_failed:u10:T2.1:witness_rejected",
            unit_theories={"u1:T1.1": "bipartite_vertex_cover", "u2:T1.2": "pair_exclusion", "u10:T2.1": "step_precedence"},
            unit_results={"u10:T2.1": False, "u2:T1.2": True, "u1:T1.1": True},
            total_tokens=200,
            cost_usd=0.002,
        ),
        _make_trial_dict(
            "only_base_dag",
            kind="macro_dag",
            theory="macro_dag",
            passed=False,
            reason="unit_unsat_cert_failed:u2:T2.1:bad",
            unit_theories={"u1:T1.1": "bipartite_vertex_cover", "u2:T2.1": "step_precedence"},
            unit_results={"u1:T1.1": True, "u2:T2.1": True},
            unsat_cert_status="failed",
            total_tokens=200,
            cost_usd=0.002,
        ),
    ]
    cand_trials = [
        _make_trial_dict("x0", passed=True, total_tokens=300, cost_usd=0.003),
        _make_trial_dict("x1", passed=True, total_tokens=300, cost_usd=0.003),
        _make_trial_dict("x2", passed=True, total_tokens=300, cost_usd=0.003),
        _make_trial_dict("x3", passed=True, total_tokens=300, cost_usd=0.003),
        _make_trial_dict("x4", passed=True, total_tokens=300, cost_usd=0.003),
        _make_trial_dict("x5", passed=True, total_tokens=300, cost_usd=0.003),
        _make_trial_dict("x6", passed=True, total_tokens=300, cost_usd=0.003),
        _make_trial_dict(
            "x7",
            kind="macro_dag",
            theory="macro_dag",
            passed=False,
            reason="unit_failed:u1:T1.1:witness_rejected",
            unit_theories={"u1:T1.1": "bipartite_vertex_cover", "u2:T1.2": "pair_exclusion"},
            unit_results={"u1:T1.1": False, "u2:T1.2": True},
            total_tokens=300,
            cost_usd=0.003,
        ),
    ]
    # Dominated report: lower pass_rate than cand, higher cost/tokens than both
    dom_trials = [
        _make_trial_dict(f"x{i}", passed=(i == 0), reason=None if i == 0 else "sat_mismatch", total_tokens=500, cost_usd=0.01)
        for i in range(8)
    ]

    p_base = _write_report(tmp_path / "base.json", base_trials, bridge_mode="explicit")
    p_cand = _write_report(tmp_path / "cand.json", cand_trials, bridge_mode="latent")
    p_dom = _write_report(tmp_path / "dom.json", dom_trials, bridge_mode="explicit")

    res = analyze_eval_reports([p_base, p_cand, p_dom], bootstrap_samples=400, seed=123)
    base_tax = res["reports"][0]["reason_taxonomy"]
    assert base_tax == {
        "parse_error": 1,
        "sat_mismatch": 1,
        "witness_rejected": 1,
        "unsat_cert_rejected": 1,
        "unit_failed": 1,
        "missing_response": 1,
        "receiver_error": 1,
        "other": 1,
    }
    base_hop = res["reports"][0]["first_failing_hop"]
    assert base_hop["u1"] == 0
    assert base_hop["u2"] == 1
    assert base_hop["u3+"] == 1
    assert base_hop["by_unit_id"] == {"u10:T2.1": 1, "u2:T2.1": 1}

    comp = res["comparisons"][0]
    assert comp["aligned_item_count"] == 8
    assert comp["only_in_baseline_count"] == 1
    assert comp["only_in_candidate_count"] == 0
    mc = comp["mcnemar"]
    assert mc["both_pass"] == 1
    assert mc["baseline_only"] == 0
    assert mc["candidate_only"] == 6
    assert mc["both_fail"] == 1
    assert mc["exact_p_value"] == pytest.approx(2.0 / 64.0)
    expected_chi2 = ((6 - 1) ** 2) / 6.0
    assert mc["asymptotic_chi2"] == pytest.approx(expected_chi2)
    assert mc["asymptotic_p_value"] == pytest.approx(math.erfc(math.sqrt(expected_chi2 / 2.0)))

    pareto = {r["label"]: r["pareto_optimal"] for r in res["pareto_table"]}
    assert pareto == {"base": True, "cand": True, "dom": False}


def test_run_pilot_concurrency_preserves_order_and_validates(tmp_path: Path) -> None:
    items: list[EvalItem] = []
    for i in range(4):
        spec_path = tmp_path / f"step_{i}.json"
        spec_path.write_text(
            json.dumps({
                "theory": "step_precedence",
                "entities": [f"A{i}", f"B{i}", f"C{i}"],
                "dependencies": [[f"A{i}", f"B{i}"], [f"B{i}", f"C{i}"]],
            }),
            encoding="utf-8",
        )
        items.append(load_eval_item(spec_path, level=0))

    def fake_call(
        prompt: str,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> tuple[str, int, int, int, int, float, float, str | None]:
        # Reverse sleep durations so later items finish earlier without index sorting
        idx = next(i for i in range(4) if f"A{i}" in prompt)
        time.sleep(0.03 * (4 - idx))
        if idx == 2:
            return ('{"sat": true, "witness": {"Order": ["C2", "B2", "A2"]}}', 10, 5, 15, 0, 0.001, 0.01, "stop")
        return (
            json.dumps({"sat": True, "witness": {"Order": [f"A{idx}", f"B{idx}", f"C{idx}"]}}),
            10,
            5,
            15,
            0,
            0.001,
            0.01,
            "stop",
        )

    with patch("scripts.eval.run_receiver_pilot.call_receiver_model", side_effect=fake_call):
        report = run_pilot(items, model="mock/concurrent", concurrency=4)

    assert [tr["item_id"] for tr in report["trials"]] == ["step_0", "step_1", "step_2", "step_3"]
    assert [tr["passed"] for tr in report["trials"]] == [True, True, False, True]
    assert report["summary"]["overall"]["passed_trials"] == 3

    for bad_conc in (0, -2, True):
        with pytest.raises(ValueError, match="concurrency"):
            run_pilot(items, model="mock/bad", concurrency=bad_conc)

    assert pilot_main(["--canonical-suite", "--oracle", "--concurrency", "0"]) == 1
    assert pilot_build_parser().parse_args(["--canonical-suite", "--oracle", "--concurrency", "4"]).concurrency == 4


def test_analyze_eval_cli_and_validation(tmp_path: Path) -> None:
    exp_report, lat_report, _ = _write_synthetic_pilot_reports(tmp_path)
    out_json = tmp_path / "analysis.json"
    out_md = tmp_path / "analysis.md"

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "cspgen",
            "analyze-eval",
            str(exp_report),
            str(lat_report),
            "--bootstrap-samples",
            "100",
            "--seed",
            "7",
            "--json",
            "--output",
            str(out_json),
            "--markdown-output",
            str(out_md),
        ],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    stdout_data = json.loads(proc.stdout)
    file_data = json.loads(out_json.read_text(encoding="utf-8"))
    assert stdout_data == file_data
    assert stdout_data["report_count"] == 2
    assert out_md.is_file()
    assert "Evaluation Forensics Report" in out_md.read_text(encoding="utf-8")

    assert analyze_main([str(exp_report), "--bootstrap-samples", "0"]) == 1
    assert build_parser().parse_args([str(exp_report), "--seed", "5"]).seed == 5


def test_analyze_eval_edge_cases_disjoint_large_n_empty_pareto_and_errors(tmp_path: Path) -> None:
    # 1. Disjoint item_ids across two reports + invalid_unit_witnesses_type without unsat_cert_status
    r1 = _write_report(
        tmp_path / "r1.json",
        [
            _make_trial_dict(
                "alpha_unsat",
                expected_sat=False,
                predicted_sat=False,
                passed=False,
                reason="invalid_unit_witnesses_type",
            ),
        ],
    )
    r2 = _write_report(
        tmp_path / "r2.json",
        [
            _make_trial_dict("beta_sat", expected_sat=True, predicted_sat=True, passed=True),
        ],
    )
    r_empty = _write_report(tmp_path / "empty.json", [])

    disjoint = analyze_eval_reports([r1, r2, r_empty], bootstrap_samples=100, seed=0)
    assert disjoint["reports"][0]["reason_taxonomy"]["unsat_cert_rejected"] == 1
    comp = disjoint["comparisons"][0]
    assert comp["aligned_item_count"] == 0
    assert comp["only_in_baseline_count"] == 1
    assert comp["only_in_candidate_count"] == 1
    assert comp["aligned_accuracy_delta"] is None
    assert comp["delta_ci95"] is None
    assert comp["mcnemar"]["exact_p_value"] == 1.0

    # Markdown rendering must handle None aligned_accuracy_delta / delta_ci95 cleanly
    md = render_markdown_analysis(disjoint)
    assert "Aligned Delta" in md
    assert "n/a" in md

    # Empty report must never be marked pareto_optimal
    pareto = {row["label"]: row["pareto_optimal"] for row in disjoint["pareto_table"]}
    assert pareto["empty"] is False
    assert pareto["r2"] is True

    # 2. Large-n log-gamma branch in _mcnemar_exact_p (n = b + c > 1000)
    p_asym = _mcnemar_exact_p(600, 500)
    assert 0.0 < p_asym < 0.01
    assert _mcnemar_exact_p(501, 501) == 1.0

    # 3. Multi-level pairing guard: same stem at level=0 vs level=2 must NOT pair
    multi_lvl = compute_paired_metrics([
        _make_trial_dict("same_stem_sat", level=0, expected_sat=True, predicted_sat=True, passed=True),
        _make_trial_dict("same_stem_unsat", level=2, expected_sat=False, predicted_sat=False, passed=True),
    ])
    assert multi_lvl["pair_count"] == 0
    assert multi_lvl["pair_accuracy"] is None

    # 4. Non-boolean expected_sat raises ValueError / CLI exits 1
    bad_expected = _write_report(
        tmp_path / "bad_expected.json",
        [{"item_id": "x", "kind": "single_theory", "theory": "step_precedence", "level": 0, "passed": True}],
    )
    with pytest.raises(ValueError, match="expected_sat"):
        analyze_eval_reports([bad_expected])
    assert analyze_main([str(bad_expected)]) == 1

    # 5. Missing report file and malformed JSON return exit code 1 via CLI
    missing_path = tmp_path / "does_not_exist.json"
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    assert analyze_main([str(missing_path)]) == 1
    assert analyze_main([str(bad_json)]) == 1
    proc_missing = subprocess.run(
        [sys.executable, "-m", "cspgen", "analyze-eval", str(missing_path)],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert proc_missing.returncode == 1


def _write_paired_regression_reports(
    tmp_path: Path,
) -> tuple[Path, Path, Path]:
    """Write baseline, regressed candidate, and improved candidate reports (10 pairs = 20 items)."""
    # Baseline: 16/20 pass (0.80), 6/10 pairs both_pass (0.60), false_sat=2/10 (0.20), cert_gaming=1/10 (0.10)
    # Pairs 0..5: both pass (12 pass)
    # Pair 6: sat pass, unsat fail (false_sat)
    # Pair 7: sat pass, unsat fail (false_sat)
    # Pair 8: sat pass, unsat fail (cert_gaming)
    # Pair 9: sat pass, unsat fail (parse_error)
    base_trials: list[dict[str, Any]] = []
    for idx in range(10):
        base_trials.append(
            _make_trial_dict(
                f"pair{idx}_sat",
                pair_id=f"pair{idx}",
                expected_sat=True,
                predicted_sat=True,
                passed=True,
            )
        )
        if idx < 6:
            base_trials.append(
                _make_trial_dict(
                    f"pair{idx}_unsat",
                    pair_id=f"pair{idx}",
                    expected_sat=False,
                    predicted_sat=False,
                    passed=True,
                )
            )
        elif idx in (6, 7):
            base_trials.append(
                _make_trial_dict(
                    f"pair{idx}_unsat",
                    pair_id=f"pair{idx}",
                    expected_sat=False,
                    predicted_sat=True,
                    passed=False,
                    reason="sat_mismatch",
                )
            )
        elif idx == 8:
            base_trials.append(
                _make_trial_dict(
                    f"pair{idx}_unsat",
                    pair_id=f"pair{idx}",
                    expected_sat=False,
                    predicted_sat=False,
                    passed=False,
                    reason="missing_unsat_certificate",
                    unsat_cert_status="failed",
                )
            )
        else:
            base_trials.append(
                _make_trial_dict(
                    f"pair{idx}_unsat",
                    pair_id=f"pair{idx}",
                    expected_sat=False,
                    predicted_sat=None,
                    passed=False,
                    reason="parse_error",
                )
            )

    # Regressed candidate: flips pairs 0..5 UNSAT (6 items) from pass -> fail (sat_mismatch on 0..2, cert_gaming on 3..5)
    # Passes 10/20 (0.50 -> aligned delta = -0.30), pair_acc = 0/10 (0.0 -> delta = -0.60)
    # baseline_only = 6, candidate_only = 0 -> exact_p = 2 / 64 = 0.03125
    # false_sat = 5/10 (0.50), cert_gaming = 4/10 (0.40)
    reg_trials = [dict(t) for t in base_trials]
    for idx in range(6):
        pos = 2 * idx + 1
        if idx < 3:
            reg_trials[pos] = {
                **reg_trials[pos],
                "predicted_sat": True,
                "passed": False,
                "reason": "sat_mismatch",
            }
        else:
            reg_trials[pos] = {
                **reg_trials[pos],
                "predicted_sat": False,
                "passed": False,
                "reason": "missing_unsat_certificate",
                "unsat_cert_status": "failed",
            }

    # Improved candidate: passes all 20/20 (1.00 -> aligned delta = +0.20), pair_acc = 1.0 (+0.40)
    # baseline_only = 0, candidate_only = 4 -> exact_p = 2 / 16 = 0.125
    # Also construct a 6-flip improvement by using reg_trials as baseline when testing significant improvement
    imp_trials = [
        {
            **t,
            "predicted_sat": t["expected_sat"],
            "passed": True,
            "reason": None,
            "unsat_cert_status": None,
        }
        for t in base_trials
    ]

    p_base = _write_report(tmp_path / "base.json", base_trials)
    p_reg = _write_report(tmp_path / "regressed.json", reg_trials)
    p_imp = _write_report(tmp_path / "improved.json", imp_trials)
    return p_base, p_reg, p_imp


def test_analyze_eval_ci_gates_pass_fail_boundaries_and_direction(tmp_path: Path) -> None:
    p_base, p_reg, p_imp = _write_paired_regression_reports(tmp_path)

    # 1. Default unchanged behavior with no gate flags -> exit 0, gate_failures == []
    default_res = analyze_eval_reports([p_base, p_reg], bootstrap_samples=50, seed=0)
    assert default_res["ok"] is True
    assert default_res["gate_failures"] == []
    assert "## Gate Failures" not in render_markdown_analysis(default_res)

    # 2. Exact boundary equality passes for drop/rate/cert_gaming gates
    exact_pass = analyze_eval_reports(
        [p_base, p_reg],
        bootstrap_samples=50,
        seed=0,
        max_accuracy_drop=0.30,
        max_pair_accuracy_drop=0.60,
        max_false_sat_rate=0.50,
        max_cert_gaming_delta=0.40,
        mcnemar_alpha=0.01,  # exact_p=0.03125 > 0.01 -> passes
    )
    assert exact_pass["ok"] is True
    assert exact_pass["gate_failures"] == []

    # 3. Tightening every threshold trips all 5 gates with structured gate_failures & GATE_REJECTED
    # Also verify exact boundary equality on mcnemar_alpha (exact_p == 0.03125 <= 0.03125 fails)
    fail_res = analyze_eval_reports(
        [p_base, p_reg],
        bootstrap_samples=50,
        seed=0,
        max_accuracy_drop=0.29,
        max_pair_accuracy_drop=0.59,
        max_false_sat_rate=0.49,
        max_cert_gaming_delta=0.39,
        mcnemar_alpha=0.03125,
    )
    assert fail_res["ok"] is False
    assert fail_res["error_code"] == "GATE_REJECTED"
    assert fail_res["retryable"] is False
    failed_gates = {f["gate"]: f for f in fail_res["gate_failures"]}
    assert set(failed_gates) == {
        "max_accuracy_drop",
        "max_pair_accuracy_drop",
        "max_false_sat_rate",
        "max_cert_gaming_delta",
        "mcnemar_alpha",
    }
    assert failed_gates["max_accuracy_drop"]["actual"] == pytest.approx(0.30)
    assert failed_gates["max_pair_accuracy_drop"]["actual"] == pytest.approx(0.60)
    assert failed_gates["max_false_sat_rate"]["actual"] == pytest.approx(0.50)
    assert failed_gates["max_cert_gaming_delta"]["actual"] == pytest.approx(0.40)
    assert failed_gates["mcnemar_alpha"]["actual"] == pytest.approx(0.03125)

    md_fail = render_markdown_analysis(fail_res)
    assert "## Gate Failures" in md_fail
    assert "`max_accuracy_drop`" in md_fail
    assert "`mcnemar_alpha`" in md_fail

    # 4. Statistically significant IMPROVEMENT (reg -> base: 6 flips in candidate's favor, exact_p=0.03125 <= 0.05)
    # MUST NEVER fail --max-accuracy-drop 0.0, --max-pair-accuracy-drop 0.0, or --mcnemar-alpha 0.05!
    imp_res = analyze_eval_reports(
        [p_reg, p_base],
        bootstrap_samples=50,
        seed=0,
        max_accuracy_drop=0.0,
        max_pair_accuracy_drop=0.0,
        max_false_sat_rate=0.20,
        max_cert_gaming_delta=0.10,
        mcnemar_alpha=0.05,
    )
    assert imp_res["ok"] is True
    assert imp_res["gate_failures"] == []
    assert imp_res["comparisons"][0]["mcnemar"]["exact_p_value"] == pytest.approx(0.03125)
    assert imp_res["comparisons"][0]["mcnemar"]["candidate_only"] == 6
    assert imp_res["comparisons"][0]["mcnemar"]["baseline_only"] == 0

    # Also test tie (base vs base) passes strict 0.0 drop and alpha=1.0
    tie_res = analyze_eval_reports(
        [p_base, p_base],
        bootstrap_samples=50,
        seed=0,
        max_accuracy_drop=0.0,
        max_pair_accuracy_drop=0.0,
        mcnemar_alpha=1.0,
    )
    assert tie_res["ok"] is True
    assert tie_res["gate_failures"] == []

    # 5. Single-report mode supports --max-false-sat-rate and --max-cert-gaming-delta
    single_pass = analyze_eval_reports(
        [p_base],
        bootstrap_samples=50,
        max_false_sat_rate=0.20,
        max_cert_gaming_delta=0.10,
    )
    assert single_pass["ok"] is True
    assert single_pass["gate_failures"] == []

    single_fail = analyze_eval_reports(
        [p_base],
        bootstrap_samples=50,
        max_false_sat_rate=0.15,
        max_cert_gaming_delta=0.05,
    )
    assert single_fail["ok"] is False
    assert single_fail["error_code"] == "GATE_REJECTED"
    assert {f["gate"] for f in single_fail["gate_failures"]} == {
        "max_false_sat_rate",
        "max_cert_gaming_delta",
    }

    # 6. Multi-report checks CANDIDATE paired metrics, not baseline
    # p_reg has false_sat=0.50, p_imp has false_sat=0.00 -> must pass max_false_sat_rate=0.05
    cand_only_pass = analyze_eval_reports(
        [p_reg, p_imp],
        bootstrap_samples=50,
        max_false_sat_rate=0.05,
        max_cert_gaming_delta=0.05,
    )
    assert cand_only_pass["ok"] is True
    assert cand_only_pass["gate_failures"] == []


def test_analyze_eval_ci_gates_cli_exit_codes_and_artifacts(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    p_base, p_reg, p_imp = _write_paired_regression_reports(tmp_path)
    out_json = tmp_path / "gate_fail.json"
    out_md = tmp_path / "gate_fail.md"

    # Gate failure returns exit code 2, writes artifacts, and emits pure-ASCII GATE_REJECTED JSON
    rc_fail = analyze_main([
        str(p_base),
        str(p_reg),
        "--bootstrap-samples",
        "50",
        "--max-accuracy-drop",
        "0.05",
        "--mcnemar-alpha",
        "0.05",
        "--output",
        str(out_json),
        "--markdown-output",
        str(out_md),
        "--json",
    ])
    assert rc_fail == 2
    captured = capsys.readouterr()
    assert captured.err == ""
    assert captured.out.isascii()
    payload = json.loads(captured.out)
    assert payload["ok"] is False
    assert payload["error_code"] == "GATE_REJECTED"
    assert len(payload["gate_failures"]) == 2
    assert out_json.is_file()
    assert json.loads(out_json.read_text(encoding="utf-8")) == payload
    assert out_md.is_file()
    assert "## Gate Failures" in out_md.read_text(encoding="utf-8")

    # Passing gate returns exit code 0 via subprocess CLI
    proc_pass = subprocess.run(
        [
            sys.executable,
            "-m",
            "cspgen",
            "analyze-eval",
            str(p_reg),
            str(p_imp),
            "--bootstrap-samples",
            "50",
            "--max-accuracy-drop",
            "0.0",
            "--max-pair-accuracy-drop",
            "0.0",
            "--max-false-sat-rate",
            "0.0",
            "--max-cert-gaming-delta",
            "0.0",
            "--mcnemar-alpha",
            "0.05",
            "--json",
        ],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert proc_pass.returncode == 0, proc_pass.stderr
    assert proc_pass.stdout.isascii()
    pass_payload = json.loads(proc_pass.stdout)
    assert pass_payload["ok"] is True
    assert pass_payload["gate_failures"] == []


@pytest.mark.parametrize(
    ("kwarg", "bad_value"),
    [
        ("max_accuracy_drop", True),
        ("max_accuracy_drop", False),
        ("max_accuracy_drop", float("nan")),
        ("max_accuracy_drop", float("inf")),
        ("max_accuracy_drop", float("-inf")),
        ("max_accuracy_drop", -0.01),
        ("max_accuracy_drop", 1.01),
        ("max_pair_accuracy_drop", True),
        ("max_pair_accuracy_drop", -0.1),
        ("max_pair_accuracy_drop", 1.5),
        ("max_false_sat_rate", float("nan")),
        ("max_false_sat_rate", -0.001),
        ("max_false_sat_rate", 1.2),
        ("max_cert_gaming_delta", False),
        ("max_cert_gaming_delta", float("inf")),
        ("max_cert_gaming_delta", -1.0),
        ("mcnemar_alpha", True),
        ("mcnemar_alpha", False),
        ("mcnemar_alpha", 0.0),
        ("mcnemar_alpha", -0.05),
        ("mcnemar_alpha", 1.01),
        ("mcnemar_alpha", float("nan")),
        ("mcnemar_alpha", float("inf")),
        ("mcnemar_alpha", float("-inf")),
    ],
)
def test_analyze_eval_gates_r7_invalid_thresholds_rejected(
    tmp_path: Path,
    kwarg: str,
    bad_value: Any,
) -> None:
    p_base, p_reg, _ = _write_paired_regression_reports(tmp_path)
    with pytest.raises(ValueError):
        analyze_eval_reports([p_base, p_reg], bootstrap_samples=20, **{kwarg: bad_value})

    # Also verify CLI rejects numeric strings for non-bool invalid values with exit 1 & INVALID_ARGS
    if not isinstance(bad_value, bool):
        flag = "--" + kwarg.replace("_", "-")
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "cspgen",
                "analyze-eval",
                str(p_base),
                str(p_reg),
                flag,
                str(bad_value),
                "--json",
            ],
            cwd=_REPO_ROOT,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 1
        err_payload = json.loads(proc.stdout)
        assert err_payload["ok"] is False
        assert err_payload["error_code"] == "INVALID_ARGS"


@pytest.mark.parametrize(
    ("flag", "kwarg"),
    [
        ("--max-accuracy-drop", "max_accuracy_drop"),
        ("--max-pair-accuracy-drop", "max_pair_accuracy_drop"),
        ("--mcnemar-alpha", "mcnemar_alpha"),
    ],
)
def test_analyze_eval_comparison_only_gates_fail_closed_on_single_report(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    flag: str,
    kwarg: str,
) -> None:
    p_base, _, _ = _write_paired_regression_reports(tmp_path)
    gate_kwargs: dict[str, Any] = {kwarg: 0.05}
    with pytest.raises(ValueError, match="require at least 2 reports"):
        analyze_eval_reports([p_base], bootstrap_samples=20, **gate_kwargs)

    rc = analyze_main([str(p_base), flag, "0.05", "--json"])
    assert rc == 1
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["ok"] is False
    assert payload["error_code"] == "INVALID_ARGS"


def test_analyze_eval_gates_fail_closed_on_missing_metrics_and_no_mutation(
    tmp_path: Path,
) -> None:
    # Disjoint single-SAT reports: aligned_item_count=0, pair_count=0, unsat_total=0
    r1 = _write_report(
        tmp_path / "sat_only_a.json",
        [_make_trial_dict("only_a_sat", expected_sat=True, predicted_sat=True, passed=True)],
    )
    r2 = _write_report(
        tmp_path / "sat_only_b.json",
        [_make_trial_dict("only_b_sat", expected_sat=True, predicted_sat=True, passed=True)],
    )

    res = analyze_eval_reports(
        [r1, r2],
        bootstrap_samples=20,
        max_accuracy_drop=0.5,
        max_pair_accuracy_drop=0.5,
        max_false_sat_rate=0.5,
        max_cert_gaming_delta=0.5,
        mcnemar_alpha=0.05,
    )
    assert res["ok"] is False
    assert res["error_code"] == "GATE_REJECTED"
    failed_by_gate = {f["gate"]: f for f in res["gate_failures"]}
    assert set(failed_by_gate) == {
        "max_accuracy_drop",
        "max_pair_accuracy_drop",
        "max_false_sat_rate",
        "max_cert_gaming_delta",
        "mcnemar_alpha",
    }
    assert all(f["actual"] is None for f in failed_by_gate.values())

    # Regression with exact_p_value=None must fail closed; input dict must not be mutated (R11)
    synthetic_analysis: dict[str, Any] = {
        "reports": [
            {"label": "b", "paired": {"false_sat_rate": 0.0, "cert_gaming_delta": 0.0}},
            {"label": "c", "paired": {"false_sat_rate": 0.0, "cert_gaming_delta": 0.0}},
        ],
        "comparisons": [
            {
                "baseline_label": "b",
                "candidate_label": "c",
                "aligned_item_count": 10,
                "aligned_accuracy_delta": -0.2,
                "pair_accuracy_delta": 0.0,
                "mcnemar": {
                    "baseline_only": 2,
                    "candidate_only": 0,
                    "exact_p_value": None,
                },
            }
        ],
    }
    snapshot = json.loads(json.dumps(synthetic_analysis))
    failures = evaluate_eval_gates(synthetic_analysis, mcnemar_alpha=0.05)
    assert len(failures) == 1
    assert failures[0]["gate"] == "mcnemar_alpha"
    assert failures[0]["actual"] is None
    assert synthetic_analysis == snapshot


def test_analyze_eval_non_json_argparse_exits_1_and_help_exits_0(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # M1: non-JSON argparse errors must return 1 (never colliding with CI gate exit 2)
    r = _write_report(
        tmp_path / "r.json",
        [_make_trial_dict("x1", expected_sat=True, predicted_sat=True, passed=True)],
    )
    assert analyze_main(["--bogus"]) == 1
    assert analyze_main([str(r), "--max-accuracy-drop", "abc"]) == 1
    assert analyze_main([str(r), "--max-accuracy-drop", "-inf"]) == 1
    assert analyze_main(["--help"]) == 0
    _ = capsys.readouterr()


def test_analyze_eval_unrounded_drop_precision_and_neg_zero_and_mcnemar_bounds(
    tmp_path: Path,
) -> None:
    # M2 repro 1: n=3, baseline 3/3 (1.0), candidate 2/3 -> true drop 1/3 = 0.3333333333... > 0.333333 -> FAIL
    base_3 = _write_report(
        tmp_path / "base3.json",
        [_make_trial_dict(f"i{i}", passed=True) for i in range(3)],
    )
    cand_2 = _write_report(
        tmp_path / "cand2.json",
        [_make_trial_dict(f"i{i}", passed=(i < 2)) for i in range(3)],
    )
    cand_0 = _write_report(
        tmp_path / "cand0.json",
        [_make_trial_dict(f"i{i}", passed=False, reason="sat_mismatch") for i in range(3)],
    )

    fail_third = analyze_eval_reports([base_3, cand_2], bootstrap_samples=20, max_accuracy_drop=0.333333)
    assert fail_third["ok"] is False
    assert fail_third["gate_failures"][0]["gate"] == "max_accuracy_drop"
    assert fail_third["gate_failures"][0]["actual"] > 0.333333
    assert analyze_main([str(base_3), str(cand_2), "--max-accuracy-drop", "0.333333"]) == 2

    # M2 repro 2: n=3, baseline 2/3, candidate 0/3 -> true drop 2/3 = 0.6666666666... < 0.6666667 -> PASS
    pass_twothird = analyze_eval_reports(
        [cand_2, cand_0], bootstrap_samples=20, max_accuracy_drop=0.6666667
    )
    assert pass_twothird["ok"] is True
    assert pass_twothird["gate_failures"] == []
    assert analyze_main([str(cand_2), str(cand_0), "--max-accuracy-drop", "0.6666667"]) == 0

    # M2 repro 3: delta-only fallback without 6-decimal rounding (-0.0500004 vs 0.05 -> FAIL)
    delta_only: dict[str, Any] = {
        "reports": [{"label": "b"}, {"label": "c"}],
        "comparisons": [
            {
                "baseline_label": "b",
                "candidate_label": "c",
                "aligned_item_count": 100,
                "aligned_accuracy_delta": -0.0500004,
            }
        ],
    }
    delta_fails = evaluate_eval_gates(delta_only, max_accuracy_drop=0.05)
    assert len(delta_fails) == 1
    assert delta_fails[0]["actual"] == pytest.approx(0.0500004)

    # M2 repro 4: exact decimal 0.8 - 0.7 = 0.10000000000000009 passes threshold 0.1 via 1e-12 eps
    exact_dec: dict[str, Any] = {
        "reports": [{"label": "b"}, {"label": "c"}],
        "comparisons": [
            {
                "baseline_label": "b",
                "candidate_label": "c",
                "aligned_item_count": 10,
                "aligned_accuracy_baseline": 0.8,
                "aligned_accuracy_candidate": 0.7,
                "aligned_accuracy_delta": -0.1,
            }
        ],
    }
    assert evaluate_eval_gates(exact_dec, max_accuracy_drop=0.1) == []

    # m1: -0.0 canonicalizes to +0.0 (positive sign bit)
    neg_zero_fails = evaluate_eval_gates(delta_only, max_accuracy_drop=-0.0)
    assert len(neg_zero_fails) == 1
    assert neg_zero_fails[0]["threshold"] == 0.0
    assert math.copysign(1.0, neg_zero_fails[0]["threshold"]) == 1.0

    # m2: out-of-range exact_p_value (2.0 or -0.5) on regression fails closed with actual=None
    for bad_p in (2.0, -0.5):
        bad_mc: dict[str, Any] = {
            "reports": [{"label": "b"}, {"label": "c"}],
            "comparisons": [
                {
                    "baseline_label": "b",
                    "candidate_label": "c",
                    "aligned_item_count": 10,
                    "mcnemar": {
                        "baseline_only": 3,
                        "candidate_only": 0,
                        "exact_p_value": bad_p,
                    },
                }
            ],
        }
        mc_fails = evaluate_eval_gates(bad_mc, mcnemar_alpha=0.05)
        assert len(mc_fails) == 1
        assert mc_fails[0]["gate"] == "mcnemar_alpha"
        assert mc_fails[0]["actual"] is None


def test_evaluate_eval_gates_r7_malformed_analysis_and_comparisons() -> None:
    # M3: non-Mapping analysis raises ValueError (never AttributeError)
    for bad_analysis in (None, [], "bad", 123):
        with pytest.raises(ValueError, match="mapping"):
            evaluate_eval_gates(bad_analysis)  # type: ignore[arg-type]

    # M3: malformed or length-mismatched comparisons raises ValueError when comparison gates enabled
    bad_comp_entry: dict[str, Any] = {
        "reports": [{"label": "b"}, {"label": "c"}],
        "comparisons": ["not-a-dict"],
    }
    with pytest.raises(ValueError, match="mappings"):
        evaluate_eval_gates(bad_comp_entry, max_accuracy_drop=0.1)

    missing_comp: dict[str, Any] = {
        "reports": [{"label": "b"}, {"label": "c1"}, {"label": "c2"}],
        "comparisons": [{"baseline_label": "b", "candidate_label": "c1"}],
    }
    with pytest.raises(ValueError, match="length mismatch"):
        evaluate_eval_gates(missing_comp, max_accuracy_drop=0.1)


