"""
Offline tests for scripts/eval/run_receiver_pilot.py:
zero-LLM-judge replay grading across all 8 Core Suite theories + MacroDAG,
malformed candidate immunity, p^k composed yield math, and mocked LLM telemetry.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from prose.prose_params import L0_PRESET
from prose.template_render import render_deterministic
from scripts.eval.run_receiver_pilot import (
    EvalItem,
    GradeResult,
    TrialRecord,
    _extract_reasoning_tokens,
    _wilson_ci,
    build_oracle_response,
    build_receiver_prompt,
    compute_pilot_summary,
    detect_pilot_warnings,
    evaluate_pilot_gates,
    grade_response,
    load_canonical_suite,
    load_eval_item,
    main,
    render_markdown_report,
    run_pilot,
)
from theories.base import load_theory

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MACRO_DAG_DIR = _REPO_ROOT / "generated" / "macro_dag"

_SINGLE_THEORY_CASES: list[tuple[str, dict[str, Any], bool]] = [
    (
        "pair_exclusion",
        {
            "theory": "pair_exclusion",
            "objects": ["farmer", "fox", "goat"],
            "escort": "farmer",
            "start": {"farmer": "L", "fox": "L", "goat": "L"},
            "goal": {"farmer": "R", "fox": "R", "goat": "R"},
            "predation": [["fox", "goat"]],
            "capacity": 1,
        },
        True,
    ),
    (
        "step_precedence",
        {
            "theory": "step_precedence",
            "entities": ["A", "B", "C"],
            "dependencies": [["A", "B"], ["B", "C"]],
        },
        True,
    ),
    (
        "critical_path_scheduling",
        {
            "theory": "critical_path_scheduling",
            "entities": ["A", "B", "C"],
            "dependencies": [["A", "B"], ["B", "C"]],
            "durations": {"A": 2, "B": 3, "C": 1},
            "deadline": 6,
        },
        True,
    ),
    (
        "bipartite_vertex_cover",
        {
            "theory": "bipartite_vertex_cover",
            "vertices": ["A", "B", "C", "D"],
            "edges": [["A", "B"], ["A", "C"], ["A", "D"]],
            "k": 1,
        },
        True,
    ),
    (
        "weighted_exclusion",
        {
            "theory": "weighted_exclusion",
            "entities": ["A", "B", "C"],
            "conflicts": [["A", "B"], ["A", "C"]],
            "weights": {"A": 2, "B": 2, "C": 2},
            "budget": 2,
        },
        True,
    ),
    (
        "parallel_workflow_cover",
        {
            "theory": "parallel_workflow_cover",
            "entities": ["A", "B", "C", "D"],
            "dependencies": [["A", "B"], ["A", "C"], ["B", "D"]],
            "workers": 2,
        },
        True,
    ),
    (
        "binary_clause_logic",
        {
            "theory": "binary_clause_logic",
            "propositions": ["P", "Q"],
            "clauses": [
                {"type": "assertion", "lit": {"var": "P", "negated": False}},
                {
                    "type": "implication",
                    "ante": {"var": "P", "negated": False},
                    "cons": {"var": "Q", "negated": False},
                },
            ],
        },
        True,
    ),
    (
        "temporal_clause_logic",
        {
            "theory": "temporal_clause_logic",
            "propositions": ["P", "Q"],
            "horizon": 1,
            "clauses": [
                {"type": "assertion", "lit": {"var": "P", "negated": False, "step": 0}},
                {
                    "type": "implication",
                    "ante": {"var": "P", "negated": False},
                    "cons": {"var": "Q", "negated": False},
                },
            ],
        },
        True,
    ),
]


@pytest.mark.parametrize(
    "theory_name,spec,expected_sat",
    _SINGLE_THEORY_CASES,
    ids=[t for t, _, _ in _SINGLE_THEORY_CASES],
)
def test_oracle_grades_all_eight_core_suite_theories(
    theory_name: str,
    spec: dict,
    expected_sat: bool,
    tmp_path: Path,
) -> None:
    spec_path = tmp_path / f"{theory_name}.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    item = load_eval_item(spec_path, level=2)
    assert item.expected_sat is expected_sat

    oracle_json = build_oracle_response(item)
    grade = grade_response(item, oracle_json)
    assert grade.passed is True, f"{theory_name} oracle failed: {grade}"
    assert grade.predicted_sat is expected_sat


def test_oracle_grades_unsat_single_theory_twin(tmp_path: Path) -> None:
    sat_spec = _SINGLE_THEORY_CASES[3][1]
    unsat_spec = load_theory("bipartite_vertex_cover").make_twin(sat_spec)
    spec_path = tmp_path / "bipartite_unsat.json"
    spec_path.write_text(json.dumps(unsat_spec), encoding="utf-8")

    item = load_eval_item(spec_path, level=1)
    assert item.expected_sat is False
    grade = grade_response(item, build_oracle_response(item))
    assert grade.passed is True
    assert grade.predicted_sat is False


@pytest.mark.parametrize(
    "filename,expected_sat",
    [
        ("linear_min_t12_t22a_sat.json", True),
        ("antichain_cover_t22b_t11_t12_synth_sat.json", True),
        ("linear_t11_t12b_unsat.json", False),
    ],
)
def test_oracle_grades_macro_dag_sat_and_unsat(filename: str, expected_sat: bool) -> None:
    item = load_eval_item(_MACRO_DAG_DIR / filename, level=2)
    assert item.expected_sat is expected_sat
    oracle_json = build_oracle_response(item)
    grade = grade_response(item, oracle_json)
    assert grade.passed is True, f"{filename} failed: {grade}"
    assert grade.predicted_sat is expected_sat
    assert all(grade.unit_results.values())


def test_malformed_and_wrong_candidates_rejected_without_raising(tmp_path: Path) -> None:
    pair_spec = _SINGLE_THEORY_CASES[0][1]
    pair_item = EvalItem(
        item_id="pair",
        kind="single_theory",
        theory="pair_exclusion",
        level=0,
        prose=render_deterministic(pair_spec, L0_PRESET, "pair_exclusion"),
        spec=pair_spec,
        expected_sat=True,
    )
    assert grade_response(pair_item, "not json").reason == "parse_error"
    assert grade_response(pair_item, '{"sat": "yes", "witness": {}}').reason == "invalid_sat_flag"
    assert grade_response(pair_item, '{"sat": false, "witness": null}').reason == "sat_mismatch"
    assert grade_response(pair_item, '{"sat": true, "witness": []}').reason == "invalid_witness_type"
    assert grade_response(pair_item, '{"sat": true, "witness": {"bad": {}}}').reason == "invalid_step_key"
    assert grade_response(pair_item, '{"sat": true, "witness": {"0": {}}}').reason == "witness_rejected"

    step_spec = _SINGLE_THEORY_CASES[1][1]
    step_item = EvalItem(
        item_id="step",
        kind="single_theory",
        theory="step_precedence",
        level=0,
        prose=render_deterministic(step_spec, L0_PRESET, "step_precedence"),
        spec=step_spec,
        expected_sat=True,
    )
    assert grade_response(step_item, '{"sat": true, "witness": {"bad": []}}').reason == "missing_key:order"
    assert grade_response(step_item, '{"sat": true, "witness": {"order": ["C", "B", "A"]}}').reason == "witness_rejected"
    assert grade_response(step_item, '{"sat": true, "witness": {"Order": ["C", "B", "A"]}}').reason == "witness_rejected"
    assert grade_response(
        step_item,
        '{"sat": true, "witness": {"order": ["A", "B", "C"], "Order": ["A", "B", "C"]}}',
    ).reason == "conflicting_key:order"

    dag_item = load_eval_item(_MACRO_DAG_DIR / "linear_min_t12_t22a_sat.json", level=0)
    assert grade_response(dag_item, '{"sat": true, "unit_witnesses": null}').reason == "missing_unit_witnesses"
    u1_model = load_theory("pair_exclusion").solve(dag_item.spec["unit_specs"]["u1:T1.2"]).model
    partial_payload = json.dumps({
        "sat": True,
        "unit_witnesses": {
            "u1:T1.2": {str(k): v for k, v in (u1_model or {}).items()},
            "u2:T2.2a": {"Order": []},
        },
    })
    partial_grade = grade_response(dag_item, partial_payload)
    assert partial_grade.passed is False
    assert partial_grade.unit_results == {"u1:T1.2": True, "u2:T2.2a": False}
    assert (partial_grade.reason or "").startswith("unit_failed:u2:T2.2a:")


def test_load_certified_prose_json_accepts_certified_and_rejects_failed(tmp_path: Path) -> None:
    step_spec = _SINGLE_THEORY_CASES[1][1]
    cert_path = tmp_path / "cert_l3.json"
    cert_path.write_text(
        json.dumps({
            "certified": True,
            "output_level": 3,
            "prose": "Narrative L3 prose.",
            "spec": step_spec,
        }),
        encoding="utf-8",
    )
    item = load_eval_item(cert_path)
    assert item.level == 3
    assert item.prose == "Narrative L3 prose."

    uncert_path = tmp_path / "uncert.json"
    uncert_path.write_text(
        json.dumps({"certified": False, "output_level": 0, "prose": None, "spec": step_spec}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="uncertified"):
        load_eval_item(uncert_path)


def test_composed_pk_yield_and_telemetry_math() -> None:
    trials = [
        # Theory A at L2: 4/5 = 0.80
        *[
            TrialRecord(
                item_id=f"a{i}", kind="single_theory", theory="pair_exclusion", level=2,
                model="m", expected_sat=True, predicted_sat=True, passed=(i < 4),
                reason=None if i < 4 else "witness_rejected",
                unit_theories={}, unit_results={},
                prompt_tokens=100, completion_tokens=50, total_tokens=150, cost_usd=0.001,
            )
            for i in range(5)
        ],
        # Theory B at L2: 1/2 = 0.50
        *[
            TrialRecord(
                item_id=f"b{i}", kind="single_theory", theory="critical_path_scheduling", level=2,
                model="m", expected_sat=True, predicted_sat=True, passed=(i == 0),
                reason=None if i == 0 else "witness_rejected",
                unit_theories={}, unit_results={},
                prompt_tokens=100, completion_tokens=50, total_tokens=150, cost_usd=0.001,
            )
            for i in range(2)
        ],
        # Composed MacroDAG (pair_exclusion + critical_path_scheduling) at L2: 1/2 = 0.50
        # Expected p^k = 0.8 * 0.5 = 0.40 => ratio = 1.25, delta = +0.10
        *[
            TrialRecord(
                item_id=f"dag{i}", kind="macro_dag", theory="macro_dag", level=2,
                model="m", expected_sat=True, predicted_sat=True, passed=(i == 0),
                reason=None if i == 0 else "unit_failed",
                unit_theories={"u1:T1.2": "pair_exclusion", "u2:T2.2a": "critical_path_scheduling"},
                unit_results={"u1:T1.2": True, "u2:T2.2a": (i == 0)},
                prompt_tokens=200, completion_tokens=100, total_tokens=300, cost_usd=0.002,
            )
            for i in range(2)
        ],
    ]
    summary = compute_pilot_summary(trials)
    assert summary["overall"]["total_trials"] == 9
    assert summary["overall"]["passed_trials"] == 6
    assert summary["overall"]["total_tokens"] == 1650
    assert summary["overall"]["total_cost_usd"] == pytest.approx(0.011)
    assert summary["by_theory"]["pair_exclusion"]["pass_rate"] == pytest.approx(0.8)
    assert summary["by_theory"]["critical_path_scheduling"]["pass_rate"] == pytest.approx(0.5)

    yd = summary["macro_dag_yield"]
    assert yd["observed_composed_pass_rate"] == pytest.approx(0.5)
    assert yd["mean_expected_pk_baseline"] == pytest.approx(0.4)
    assert yd["yield_ratio_vs_pk"] == pytest.approx(1.25)
    assert yd["yield_delta_vs_pk"] == pytest.approx(0.10)
    assert "2" in yd["by_unit_count"]

    md = render_markdown_report({
        "model": "mock-model",
        "oracle": False,
        "generated_at": "2026-11-26T00:00:00Z",
        "summary": summary,
    })
    assert "MacroDAG Composed p^k Yield" in md
    assert "Single-Theory Baselines" in md


def test_live_receiver_mock_telemetry_and_cli_oracle(tmp_path: Path) -> None:
    step_spec = _SINGLE_THEORY_CASES[1][1]
    step_path = tmp_path / "step_precedence.json"
    step_path.write_text(json.dumps(step_spec), encoding="utf-8")
    item = load_eval_item(step_path, level=0)

    mock_usage = MagicMock(prompt_tokens=120, completion_tokens=30, total_tokens=150)
    mock_choice = MagicMock()
    mock_choice.message.content = json.dumps({"sat": True, "witness": {"Order": ["A", "B", "C"]}})
    mock_resp = MagicMock(choices=[mock_choice], usage=mock_usage)

    with patch("scripts.eval.run_receiver_pilot.litellm.completion", side_effect=[mock_resp, TimeoutError("timeout")]), \
         patch("scripts.eval.run_receiver_pilot.litellm.completion_cost", return_value=0.0005):
        report = run_pilot([item, item], model="mock/receiver")

    assert report["summary"]["overall"]["total_trials"] == 2
    assert report["summary"]["overall"]["passed_trials"] == 1
    assert report["summary"]["overall"]["total_tokens"] == 150
    assert report["summary"]["overall"]["total_cost_usd"] == pytest.approx(0.0005)
    assert "TimeoutError" in (report["trials"][1]["reason"] or "")

    out_json = tmp_path / "pilot.json"
    out_md = tmp_path / "pilot.md"
    rc = main([
        str(step_path),
        str(_MACRO_DAG_DIR / "linear_min_t12_t22a_sat.json"),
        "--level", "2",
        "--oracle",
        "--output", str(out_json),
        "--markdown-output", str(out_md),
    ])
    assert rc == 0
    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert saved["summary"]["overall"]["passed_trials"] == 2
    assert saved["summary"]["macro_dag_yield"]["observed_composed_pass_rate"] == pytest.approx(1.0)
    assert "Empirical Receiver Pilot Report" in out_md.read_text(encoding="utf-8")


def test_canonical_suite_and_latent_oracle_cli(tmp_path: Path) -> None:
    single_only = load_canonical_suite(level=2, bridge_mode="latent", include_macro_dag=False)
    assert len(single_only) == 16
    assert len({item.theory for item in single_only}) == 8
    assert all("wolf_goat_cabbage" not in item.item_id for item in single_only)

    full_suite = load_canonical_suite(level=2, bridge_mode="latent", include_macro_dag=True)
    assert len(full_suite) == 40

    out_json = tmp_path / "canonical_latent_l2.json"
    out_md = tmp_path / "canonical_latent_l2.md"
    rc = main([
        "--canonical-suite",
        "--level", "2",
        "--bridge-mode", "latent",
        "--oracle",
        "--output", str(out_json),
        "--markdown-output", str(out_md),
    ])
    assert rc == 0
    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert saved["bridge_mode"] == "latent"
    assert saved["summary"]["overall"]["total_trials"] == 40
    assert saved["summary"]["overall"]["passed_trials"] == 40
    assert saved["summary"]["macro_dag_yield"]["yield_ratio_vs_pk"] == pytest.approx(1.0)
    assert "bridge_mode=latent" in out_md.read_text(encoding="utf-8")


def test_dump_prompts_and_responses_file_round_trip(tmp_path: Path) -> None:
    step_spec = _SINGLE_THEORY_CASES[1][1]
    step_path = tmp_path / "step_item.json"
    step_path.write_text(json.dumps(step_spec), encoding="utf-8")
    prompts_path = tmp_path / "prompts.json"
    responses_path = tmp_path / "responses.json"
    out_report = tmp_path / "report.json"

    assert main([str(step_path), "--level", "0", "--dump-prompts", str(prompts_path)]) == 0
    dumped = json.loads(prompts_path.read_text(encoding="utf-8"))
    assert len(dumped) == 1
    assert dumped[0]["item_id"] == "step_item"
    assert "witness" in dumped[0]["prompt"]
    assert '"order"' in dumped[0]["prompt"]
    assert '"Order"' not in dumped[0]["prompt"]

    responses_path.write_text(
        json.dumps({
            "step_item": {
                "text": json.dumps({"sat": True, "witness": {"Order": ["A", "B", "C"]}}),
                "latency_s": 0.42,
            }
        }),
        encoding="utf-8",
    )
    rc = main([
        str(step_path),
        "--level", "0",
        "--responses-file", str(responses_path),
        "--model", "sandbox-agent/flash_lite",
        "--output", str(out_report),
    ])
    assert rc == 0
    saved = json.loads(out_report.read_text(encoding="utf-8"))
    assert saved["model"] == "sandbox-agent/flash_lite"
    assert saved["summary"]["overall"]["passed_trials"] == 1
    assert saved["trials"][0]["latency_s"] == pytest.approx(0.42)


def test_canonical_suite_balanced_per_theory_pairs_5_and_shortfall() -> None:
    single_5 = load_canonical_suite(level=0, include_macro_dag=False, per_theory_pairs=5)
    assert len(single_5) == 80
    assert single_5[0].item_id == "n6_tau2_lmin7_sat"
    assert all("wolf_goat_cabbage" not in item.item_id for item in single_5)
    counts: dict[str, int] = {}
    for item in single_5:
        counts[item.theory] = counts.get(item.theory, 0) + 1
    assert len(counts) == 8
    assert all(count == 10 for count in counts.values())

    full_5 = load_canonical_suite(level=2, bridge_mode="latent", include_macro_dag=True, per_theory_pairs=5)
    assert len(full_5) == 104

    single_10 = load_canonical_suite(level=0, include_macro_dag=False, per_theory_pairs=10)
    assert len(single_10) == 160
    counts_10: dict[str, tuple[int, int]] = {}
    for item in single_10:
        sat_cnt, unsat_cnt = counts_10.get(item.theory, (0, 0))
        if item.expected_sat:
            counts_10[item.theory] = (sat_cnt + 1, unsat_cnt)
        else:
            counts_10[item.theory] = (sat_cnt, unsat_cnt + 1)
    assert len(counts_10) == 8
    assert all(sat_cnt == 10 and unsat_cnt == 10 for sat_cnt, unsat_cnt in counts_10.values())

    full_10 = load_canonical_suite(
        level=2, bridge_mode="latent", include_macro_dag=True, per_theory_pairs=10
    )
    assert len(full_10) == 184

    with pytest.raises(ValueError, match="shortfall"):
        load_canonical_suite(level=0, include_macro_dag=False, per_theory_pairs=11)

    with pytest.warns(UserWarning, match="pair_exclusion \\(10/11\\)"):
        short_items = load_canonical_suite(
            level=0,
            include_macro_dag=False,
            per_theory_pairs=11,
            allow_shortfall=True,
        )
    assert len(short_items) >= 160


def test_wilson_and_bootstrap_ci_and_markdown_legacy_safety() -> None:
    assert _wilson_ci(0, 0) is None
    ci_zero = _wilson_ci(0, 10)
    assert ci_zero is not None and ci_zero[0] == 0.0 and 0.0 < ci_zero[1] < 0.5
    ci_one = _wilson_ci(10, 10)
    assert ci_one is not None and 0.5 < ci_one[0] < 1.0 and ci_one[1] == 1.0
    ci_half = _wilson_ci(5, 10)
    assert ci_half is not None and ci_half[0] == pytest.approx(1.0 - ci_half[1], abs=1e-6)

    trials = [
        *[
            TrialRecord(
                item_id=f"a{i}", kind="single_theory", theory="pair_exclusion", level=2,
                model="m", expected_sat=True, predicted_sat=True, passed=(i < 4),
                reason=None if i < 4 else "witness_rejected",
                unit_theories={}, unit_results={},
            )
            for i in range(5)
        ],
        *[
            TrialRecord(
                item_id=f"b{i}", kind="single_theory", theory="step_precedence", level=2,
                model="m", expected_sat=True, predicted_sat=True, passed=(i < 3),
                reason=None if i < 3 else "witness_rejected",
                unit_theories={}, unit_results={},
            )
            for i in range(5)
        ],
        *[
            TrialRecord(
                item_id=f"dag{i}", kind="macro_dag", theory="macro_dag", level=2,
                model="m", expected_sat=True, predicted_sat=True, passed=(i < 2),
                reason=None if i < 2 else "unit_failed",
                unit_theories={"u1:T1.2": "pair_exclusion", "u2:T2.1": "step_precedence"},
                unit_results={"u1:T1.2": True, "u2:T2.1": (i < 2)},
            )
            for i in range(4)
        ],
    ]
    s1 = compute_pilot_summary(trials)
    s2 = compute_pilot_summary(trials)
    assert s1["overall"]["pass_rate_ci95"] == _wilson_ci(9, 14)
    assert s1["single_theory_overall"]["pass_rate_ci95"] == _wilson_ci(7, 10)
    assert s1["by_level"]["L2"]["pass_rate_ci95"] == _wilson_ci(9, 14)
    assert s1["by_theory"]["pair_exclusion"]["pass_rate_ci95"] == _wilson_ci(4, 5)
    yd = s1["macro_dag_yield"]
    assert yd["observed_composed_pass_rate_ci95"] == _wilson_ci(2, 4)
    assert yd["yield_ratio_vs_pk_ci95"] is not None
    assert len(yd["yield_ratio_vs_pk_ci95"]) == 2
    assert yd["yield_ratio_vs_pk_ci95"][0] <= yd["yield_ratio_vs_pk"] <= yd["yield_ratio_vs_pk_ci95"][1]
    assert yd["yield_ratio_vs_pk_ci95"] == s2["macro_dag_yield"]["yield_ratio_vs_pk_ci95"]

    md = render_markdown_report({
        "model": "mock-model",
        "oracle": False,
        "generated_at": "2026-11-26T00:00:00Z",
        "summary": s1,
    })
    assert "95% CI" in md

    # Legacy summary without CI/reasoning fields must still render without raising
    legacy_summary = json.loads(json.dumps(s1))
    legacy_summary["overall"].pop("pass_rate_ci95", None)
    legacy_summary["overall"].pop("total_reasoning_tokens", None)
    legacy_summary["macro_dag_yield"].pop("yield_ratio_vs_pk_ci95", None)
    legacy_md = render_markdown_report({
        "model": "legacy-model",
        "oracle": False,
        "generated_at": "2026-11-26T00:00:00Z",
        "summary": legacy_summary,
    })
    assert "n/a" in legacy_md


def test_reasoning_tokens_and_finish_reason_telemetry(tmp_path: Path) -> None:
    assert _extract_reasoning_tokens({"reasoning_tokens": True}) == 0
    assert _extract_reasoning_tokens({"reasoning_tokens": 17}) == 17
    assert _extract_reasoning_tokens({"output_tokens_details": {"reasoning_tokens": 23}}) == 23

    step_path = tmp_path / "step.json"
    step_path.write_text(json.dumps(_SINGLE_THEORY_CASES[1][1]), encoding="utf-8")
    item = load_eval_item(step_path, level=0)

    usage1 = MagicMock(prompt_tokens=100, completion_tokens=40, total_tokens=140, reasoning_tokens=25)
    choice1 = MagicMock(finish_reason="stop")
    choice1.message.content = json.dumps({"sat": True, "witness": {"Order": ["A", "B", "C"]}})
    resp1 = MagicMock(choices=[choice1], usage=usage1)

    details2 = MagicMock(reasoning_tokens=12)
    usage2 = MagicMock(
        prompt_tokens=90,
        completion_tokens=30,
        total_tokens=120,
        reasoning_tokens=None,
        completion_tokens_details=details2,
    )
    choice2 = MagicMock(finish_reason="length")
    choice2.message.content = '{"sat": true, "witness": {"Order":'
    resp2 = MagicMock(choices=[choice2], usage=usage2)

    with patch("scripts.eval.run_receiver_pilot.litellm.completion", side_effect=[resp1, resp2]), \
         patch("scripts.eval.run_receiver_pilot.litellm.completion_cost", return_value=0.001):
        report = run_pilot([item, item], model="mock/reasoning")

    assert report["trials"][0]["reasoning_tokens"] == 25
    assert report["trials"][0]["finish_reason"] == "stop"
    assert report["trials"][1]["reasoning_tokens"] == 12
    assert report["trials"][1]["finish_reason"] == "length"
    assert report["summary"]["overall"]["total_reasoning_tokens"] == 37
    assert report["summary"]["overall"]["finish_reason_counts"] == {"length": 1, "stop": 1}

    resp_file = tmp_path / "responses.json"
    resp_file.write_text(
        json.dumps({
            "step": {
                "text": json.dumps({"sat": True, "witness": {"Order": ["A", "B", "C"]}}),
                "latency_s": 0.5,
                "prompt_tokens": 110,
                "completion_tokens": 45,
                "reasoning_tokens": 9,
                "cost_usd": 0.002,
                "finish_reason": "stop",
            }
        }),
        encoding="utf-8",
    )
    rep_from_file = run_pilot(
        [item],
        model="external/m",
        responses=json.loads(resp_file.read_text(encoding="utf-8")),
    )
    assert rep_from_file["trials"][0]["prompt_tokens"] == 110
    assert rep_from_file["trials"][0]["completion_tokens"] == 45
    assert rep_from_file["trials"][0]["total_tokens"] == 155
    assert rep_from_file["trials"][0]["reasoning_tokens"] == 9
    assert rep_from_file["trials"][0]["cost_usd"] == pytest.approx(0.002)
    assert rep_from_file["trials"][0]["finish_reason"] == "stop"

    # Explicit total_tokens and bool/negative telemetry guards
    rep_bool_guard = run_pilot(
        [item],
        model="external/m",
        responses={
            "step": {
                "text": json.dumps({"sat": True, "witness": {"Order": ["A", "B", "C"]}}),
                "prompt_tokens": True,
                "completion_tokens": -5,
                "total_tokens": 250,
                "cost_usd": True,
                "latency_s": False,
            }
        },
    )
    assert rep_bool_guard["trials"][0]["prompt_tokens"] == 0
    assert rep_bool_guard["trials"][0]["completion_tokens"] == 0
    assert rep_bool_guard["trials"][0]["total_tokens"] == 250
    assert rep_bool_guard["trials"][0]["cost_usd"] == 0.0
    assert rep_bool_guard["trials"][0]["latency_s"] == 0.0


def test_diagnostic_trace_opt_in_and_grading_isolation() -> None:
    sat_item = load_eval_item(_MACRO_DAG_DIR / "budget_t21_t22a_sat.json", level=0, bridge_mode="latent")
    unsat_item = load_eval_item(_MACRO_DAG_DIR / "budget_t21_t22a_unsat.json", level=0, bridge_mode="latent")

    default_prompt = build_receiver_prompt(sat_item)
    assert "bridge_values" not in default_prompt
    assert "unit_sat" not in default_prompt

    diag_prompt = build_receiver_prompt(sat_item, diagnostic_trace=True)
    assert "bridge_values" in diag_prompt
    assert "unit_sat" in diag_prompt
    assert "u1:T2.1.Longest_path_hops -> u2:T2.2a.deadline" in diag_prompt

    # Oracle with diagnostic_trace passes both SAT and UNSAT with exact bridge values
    for item in (sat_item, unsat_item):
        oracle_raw = build_oracle_response(item, diagnostic_trace=True)
        grade = grade_response(item, oracle_raw, diagnostic_trace=True)
        assert grade.passed is True
        assert grade.diagnostic_trace is not None
        assert grade.diagnostic_trace["all_bridges_correct"] is True
        assert grade.diagnostic_trace["attribution"] == "ok"

    # Grading isolation: valid witnesses with wrong bridge_values still PASS
    u1_model = load_theory("step_precedence").solve(sat_item.spec["unit_specs"]["u1:T2.1"]).model
    u2_model = load_theory("critical_path_scheduling").solve(sat_item.spec["unit_specs"]["u2:T2.2a"]).model
    wrong_bridge_valid_witness = json.dumps({
        "sat": True,
        "unit_witnesses": {"u1:T2.1": u1_model, "u2:T2.2a": u2_model},
        "bridge_values": {"u1:T2.1.Longest_path_hops -> u2:T2.2a.deadline": 999},
        "unit_sat": {"u1:T2.1": True, "u2:T2.2a": True},
    })
    assert grade_response(sat_item, wrong_bridge_valid_witness, diagnostic_trace=False).diagnostic_trace is None
    isolated_grade = grade_response(sat_item, wrong_bridge_valid_witness, diagnostic_trace=True)
    assert isolated_grade.passed is True
    assert isolated_grade.diagnostic_trace is not None
    assert isolated_grade.diagnostic_trace["all_bridges_correct"] is False
    assert isolated_grade.diagnostic_trace["attribution"] == "ok"

    # Attribution classes: phase_1_error, bridge_arithmetic_error, phase_2_error
    p1_fail = json.dumps({
        "sat": True,
        "unit_witnesses": {"u1:T2.1": {"Order": []}, "u2:T2.2a": u2_model},
        "bridge_values": {"u1:T2.1.Longest_path_hops -> u2:T2.2a.deadline": 7},
        "unit_sat": {"u1:T2.1": False, "u2:T2.2a": True},
    })
    p1_trace = grade_response(sat_item, p1_fail, diagnostic_trace=True).diagnostic_trace
    assert p1_trace is not None and p1_trace["attribution"] == "phase_1_error"

    bridge_fail = json.dumps({
        "sat": True,
        "unit_witnesses": {"u1:T2.1": u1_model, "u2:T2.2a": {"Order": []}},
        "bridge_values": {"u1:T2.1.Longest_path_hops -> u2:T2.2a.deadline": 8},
        "unit_sat": {"u1:T2.1": True, "u2:T2.2a": False},
    })
    bridge_trace = grade_response(sat_item, bridge_fail, diagnostic_trace=True).diagnostic_trace
    assert bridge_trace is not None and bridge_trace["attribution"] == "bridge_arithmetic_error"

    p2_fail = json.dumps({
        "sat": True,
        "unit_witnesses": {"u1:T2.1": u1_model, "u2:T2.2a": {"Order": []}},
        "bridge_values": {"u1:T2.1.Longest_path_hops -> u2:T2.2a.deadline": 7},
        "unit_sat": {"u1:T2.1": True, "u2:T2.2a": False},
    })
    p2_trace = grade_response(sat_item, p2_fail, diagnostic_trace=True).diagnostic_trace
    assert p2_trace is not None and p2_trace["attribution"] == "phase_2_error"


@pytest.mark.parametrize("level,bridge_mode", [(1, "explicit"), (2, "explicit"), (2, "latent")])
def test_themed_canonical_suite_oracle_and_strict_grading(
    tmp_path: Path,
    level: int,
    bridge_mode: str,
) -> None:
    out_json = tmp_path / f"oracle_themed_l{level}_{bridge_mode}.json"
    out_md = tmp_path / f"oracle_themed_l{level}_{bridge_mode}.md"
    rc = main([
        "--canonical-suite",
        "--per-theory-pairs", "1",
        "--level", str(level),
        "--bridge-mode", bridge_mode,
        "--theme", "logistics",
        "--oracle",
        "--output", str(out_json),
        "--markdown-output", str(out_md),
    ])
    assert rc == 0
    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert saved["theme"] == "logistics"
    assert saved["summary"]["overall"]["total_trials"] == 40
    assert saved["summary"]["overall"]["passed_trials"] == 40
    assert saved["summary"]["macro_dag_yield"]["yield_ratio_vs_pk"] == pytest.approx(1.0)
    assert "theme=logistics" in out_md.read_text(encoding="utf-8")

    # Balanced 5-pair canonical suite (104 items) passes 100% under --theme
    suite_5 = load_canonical_suite(
        level=level,
        bridge_mode=bridge_mode,
        include_macro_dag=True,
        per_theory_pairs=5,
        theme="logistics",
    )
    assert len(suite_5) == 104
    rep_5 = run_pilot(
        suite_5, model="oracle/core-solver", oracle=True, bridge_mode=bridge_mode, theme="logistics"
    )
    assert rep_5["summary"]["overall"]["passed_trials"] == 104

    # Unknown theme must fail fast (non-zero CLI exit + ValueError in loader)
    assert main(["--canonical-suite", "--level", "2", "--theme", "missing_theme", "--oracle"]) == 1
    with pytest.raises(ValueError, match="not found"):
        load_canonical_suite(level=2, theme="missing_theme", include_macro_dag=False)


def test_themed_witness_translation_rejects_raw_or_unknown_names(tmp_path: Path) -> None:
    suite = load_canonical_suite(
        level=2,
        bridge_mode="latent",
        include_macro_dag=True,
        per_theory_pairs=1,
        theme="server_ops",
    )
    single_sat = [it for it in suite if it.kind == "single_theory" and it.expected_sat]
    assert len(single_sat) == 8
    for item in single_sat:
        # Must carry full theme mapping and not accept raw spec IDs as themed witness
        assert item.name_map
        raw_sol = load_theory(item.theory).solve(item.spec).model
        raw_payload = json.dumps({"sat": True, "witness": raw_sol})
        raw_grade = grade_response(item, raw_payload)
        assert raw_grade.passed is False
        assert raw_grade.reason in ("unknown_themed_entity", "witness_rejected")

        # Oracle translates witness into themed names and passes strict grading
        oracle_grade = grade_response(item, build_oracle_response(item))
        assert oracle_grade.passed is True

    # Unknown hallucinated entity returns deterministic error code
    step_spec = _SINGLE_THEORY_CASES[1][1]
    step_path = tmp_path / "step_themed.json"
    step_path.write_text(json.dumps(step_spec), encoding="utf-8")
    step_item = load_eval_item(step_path, level=2, theme="lab_protocol")
    bad_payload = json.dumps({"sat": True, "witness": {"Order": ["GlovePrep", "NotAThing", "BenchWipe"]}})
    bad_grade = grade_response(step_item, bad_payload)
    assert bad_grade.passed is False
    assert bad_grade.reason == "unknown_themed_entity"

    # MacroDAG SAT items also fail raw-ID witnesses and pass oracle themed witnesses
    dag_sat = [it for it in suite if it.kind == "macro_dag" and it.expected_sat]
    assert len(dag_sat) == 12
    for dag_item in dag_sat:
        oracle_grade = grade_response(dag_item, build_oracle_response(dag_item))
        assert oracle_grade.passed is True
        raw_unit_witnesses = {
            uid: load_theory(dag_item.unit_theories[uid]).solve(dag_item.spec["unit_specs"][uid]).model
            for uid in dag_item.unit_order
        }
        raw_dag_grade = grade_response(
            dag_item, json.dumps({"sat": True, "unit_witnesses": raw_unit_witnesses})
        )
        assert raw_dag_grade.passed is False


def test_eval_pilot_min_pass_rate_gate_pass_fail_zero_trials_and_artifacts(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    step_a = tmp_path / "step_a.json"
    step_b = tmp_path / "step_b.json"
    step_a.write_text(json.dumps(_SINGLE_THEORY_CASES[1][1]), encoding="utf-8")
    step_b.write_text(json.dumps(_SINGLE_THEORY_CASES[1][1]), encoding="utf-8")

    # Pre-collected responses: 1/2 pass -> pass_rate == 0.5
    resp_path = tmp_path / "responses.json"
    resp_path.write_text(
        json.dumps({
            "step_a": json.dumps({"sat": True, "witness": {"order": ["A", "B", "C"]}}),
            "step_b": json.dumps({"sat": False, "witness": None}),
        }),
        encoding="utf-8",
    )

    # 1. Exact boundary equality (0.5 >= 0.5) passes with exit 0
    rc_pass = main([
        str(step_a),
        str(step_b),
        "--responses-file",
        str(resp_path),
        "--min-pass-rate",
        "0.5",
        "--json",
    ])
    assert rc_pass == 0
    out_pass = capsys.readouterr()
    assert out_pass.err == ""
    assert out_pass.out.isascii()
    pass_payload = json.loads(out_pass.out)
    assert pass_payload["ok"] is True
    assert pass_payload["gate_failures"] == []

    # 2. Above actual pass_rate (0.5 < 0.75) fails with exit 2, GATE_REJECTED, AND still writes artifacts
    out_json = tmp_path / "failed_pilot.json"
    out_md = tmp_path / "failed_pilot.md"
    rc_fail = main([
        str(step_a),
        str(step_b),
        "--responses-file",
        str(resp_path),
        "--min-pass-rate",
        "0.75",
        "--output",
        str(out_json),
        "--markdown-output",
        str(out_md),
        "--json",
    ])
    assert rc_fail == 2
    out_fail = capsys.readouterr()
    assert out_fail.err == ""
    assert out_fail.out.isascii()
    fail_payload = json.loads(out_fail.out)
    assert fail_payload["ok"] is False
    assert fail_payload["error_code"] == "GATE_REJECTED"
    assert fail_payload["retryable"] is False
    assert len(fail_payload["gate_failures"]) == 1
    assert fail_payload["gate_failures"][0]["gate"] == "min_pass_rate"
    assert fail_payload["gate_failures"][0]["threshold"] == pytest.approx(0.75)
    assert fail_payload["gate_failures"][0]["actual"] == pytest.approx(0.5)
    assert out_json.is_file()
    assert json.loads(out_json.read_text(encoding="utf-8")) == fail_payload
    assert out_md.is_file()
    assert "## Gate Failures" in out_md.read_text(encoding="utf-8")

    # 3. Zero trials fails closed even when --min-pass-rate is 0.0
    zero_rep = run_pilot([], model="oracle/core-solver", oracle=True, min_pass_rate=0.0)
    assert zero_rep["ok"] is False
    assert zero_rep["error_code"] == "GATE_REJECTED"
    assert zero_rep["gate_failures"][0]["gate"] == "min_pass_rate"
    assert zero_rep["gate_failures"][0]["actual"] is None


def test_eval_pilot_fail_on_incomplete_oracle_and_non_mutation(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    step_a = tmp_path / "step_a.json"
    step_a.write_text(json.dumps(_SINGLE_THEORY_CASES[1][1]), encoding="utf-8")

    # 1. --fail-on-incomplete-oracle WITHOUT --oracle fails closed with exit 1 (INVALID_ARGS)
    with pytest.raises(ValueError, match="requires --oracle"):
        run_pilot([], model="mock/m", oracle=False, fail_on_incomplete_oracle=True)

    rc_no_oracle = main([
        str(step_a),
        "--model",
        "mock/m",
        "--fail-on-incomplete-oracle",
        "--json",
    ])
    assert rc_no_oracle == 1
    err_cap = capsys.readouterr()
    err_payload = json.loads(err_cap.out)
    assert err_payload["ok"] is False
    assert err_payload["error_code"] == "INVALID_ARGS"

    # 2. Complete oracle run passes (exit 0)
    rc_ok = main([
        str(step_a),
        "--oracle",
        "--fail-on-incomplete-oracle",
        "--json",
    ])
    assert rc_ok == 0
    ok_payload = json.loads(capsys.readouterr().out)
    assert ok_payload["ok"] is True
    assert ok_payload["gate_failures"] == []

    # 3. Incomplete oracle run fails (exit 2) and preserves --output artifact
    out_json = tmp_path / "incomplete_oracle.json"
    with patch(
        "scripts.eval.run_receiver_pilot.grade_response",
        return_value=GradeResult(passed=False, reason="witness_rejected", predicted_sat=True),
    ):
        rc_incomplete = main([
            str(step_a),
            "--oracle",
            "--fail-on-incomplete-oracle",
            "--output",
            str(out_json),
            "--json",
        ])
    assert rc_incomplete == 2
    inc_payload = json.loads(capsys.readouterr().out)
    assert inc_payload["ok"] is False
    assert inc_payload["error_code"] == "GATE_REJECTED"
    assert inc_payload["gate_failures"][0]["gate"] == "fail_on_incomplete_oracle"
    assert inc_payload["gate_failures"][0]["actual"] == pytest.approx(0.0)
    assert out_json.is_file()
    assert json.loads(out_json.read_text(encoding="utf-8")) == inc_payload

    # 4. Zero-trial oracle run fails closed
    zero_oracle = run_pilot([], model="oracle/core-solver", oracle=True, fail_on_incomplete_oracle=True)
    assert zero_oracle["ok"] is False
    assert zero_oracle["gate_failures"][0]["gate"] == "fail_on_incomplete_oracle"
    assert zero_oracle["gate_failures"][0]["actual"] is None

    # 5. evaluate_pilot_gates does not mutate input report (R11)
    snapshot = json.loads(json.dumps(zero_oracle))
    failures = evaluate_pilot_gates(zero_oracle, min_pass_rate=0.5, fail_on_incomplete_oracle=True)
    assert len(failures) == 2
    assert zero_oracle == snapshot


@pytest.mark.parametrize(
    "bad_rate",
    [True, False, float("nan"), float("inf"), float("-inf"), -0.01, 1.01],
)
def test_eval_pilot_r7_invalid_min_pass_rate_and_flag_combinations(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    bad_rate: Any,
) -> None:
    step_a = tmp_path / "step_a.json"
    step_a.write_text(json.dumps(_SINGLE_THEORY_CASES[1][1]), encoding="utf-8")

    with pytest.raises(ValueError):
        run_pilot([], model="oracle/core-solver", oracle=True, min_pass_rate=bad_rate)

    if not isinstance(bad_rate, bool):
        rc = main([str(step_a), "--oracle", "--min-pass-rate", str(bad_rate), "--json"])
        assert rc == 1
        payload = json.loads(capsys.readouterr().out)
        assert payload["ok"] is False
        assert payload["error_code"] == "INVALID_ARGS"


def test_eval_pilot_dump_prompts_rejects_gate_flags_and_missing_model_envelope(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    step_a = tmp_path / "step_a.json"
    step_a.write_text(json.dumps(_SINGLE_THEORY_CASES[1][1]), encoding="utf-8")

    rc_dump = main([
        str(step_a),
        "--dump-prompts",
        str(tmp_path / "p.json"),
        "--min-pass-rate",
        "0.5",
        "--json",
    ])
    assert rc_dump == 1
    assert json.loads(capsys.readouterr().out)["error_code"] == "INVALID_ARGS"

    monkeypatch.delenv("RECEIVER_MODEL", raising=False)
    monkeypatch.delenv("PROSE_MODEL", raising=False)
    rc_model = main([str(step_a), "--json"])
    assert rc_model == 1
    model_payload = json.loads(capsys.readouterr().out)
    assert model_payload["ok"] is False
    assert model_payload["error_code"] == "MISSING_MODEL_CONFIG"


def test_eval_pilot_entity_set_explicit_mode_warnings(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 1. --eval-suite advanced_motifs + --bridge-mode explicit -> stderr warning + JSON warnings[] (clean stdout!)
    out_adv = tmp_path / "adv_explicit.json"
    out_adv_md = tmp_path / "adv_explicit.md"
    rc_adv = main([
        "--canonical-suite",
        "--eval-suite",
        "advanced_motifs",
        "--level",
        "0",
        "--bridge-mode",
        "explicit",
        "--oracle",
        "--output",
        str(out_adv),
        "--markdown-output",
        str(out_adv_md),
        "--json",
    ])
    assert rc_adv == 0
    cap_adv = capsys.readouterr()
    assert "ENTITY_SET" in cap_adv.err
    assert "supergraph_unit_specs" in cap_adv.err
    assert cap_adv.out.isascii()
    adv_payload = json.loads(cap_adv.out)
    assert adv_payload["ok"] is True
    assert len(adv_payload["warnings"]) == 1
    assert adv_payload["warnings"][0]["code"] == "ENTITY_SET_EXPLICIT_MODE"
    assert len(adv_payload["warnings"][0]["affected_items"]) > 0
    assert json.loads(out_adv.read_text(encoding="utf-8")) == adv_payload
    assert "## Warnings" in out_adv_md.read_text(encoding="utf-8")

    # 2. --eval-suite all + --bridge-mode explicit -> emits warning (verified via detect_pilot_warnings & CLI)
    rc_all = main([
        "--canonical-suite",
        "--eval-suite",
        "all",
        "--no-macro-dag",
        "--level",
        "0",
        "--bridge-mode",
        "explicit",
        "--oracle",
        "--json",
    ])
    assert rc_all == 0
    cap_all = capsys.readouterr()
    assert "ENTITY_SET" in cap_all.err
    all_payload = json.loads(cap_all.out)
    assert len(all_payload["warnings"]) == 1
    assert all_payload["warnings"][0]["code"] == "ENTITY_SET_EXPLICIT_MODE"
    assert all_payload["warnings"][0]["eval_suite"] == "all"

    # 3. Custom positional MacroDAG spec containing supergraph_unit_specs + --bridge-mode explicit -> warns
    fan_in_path = _MACRO_DAG_DIR / "fan_in_t11_t21_t22a_sat.json"
    rc_custom = main([
        str(fan_in_path),
        "--level",
        "0",
        "--bridge-mode",
        "explicit",
        "--oracle",
        "--json",
    ])
    assert rc_custom == 0
    cap_custom = capsys.readouterr()
    assert "ENTITY_SET" in cap_custom.err
    custom_payload = json.loads(cap_custom.out)
    assert len(custom_payload["warnings"]) == 1
    assert custom_payload["warnings"][0]["affected_items"] == ["fan_in_t11_t21_t22a_sat"]

    # 4. Negative check: --bridge-mode latent with supergraph_unit_specs -> NO warning
    rc_latent = main([
        str(fan_in_path),
        "--level",
        "0",
        "--bridge-mode",
        "latent",
        "--oracle",
        "--json",
    ])
    assert rc_latent == 0
    cap_latent = capsys.readouterr()
    assert cap_latent.err == ""
    assert json.loads(cap_latent.out)["warnings"] == []

    # 5. Negative check: --bridge-mode explicit with non-ENTITY_SET MacroDAG -> NO warning
    linear_path = _MACRO_DAG_DIR / "linear_min_t12_t22a_sat.json"
    rc_linear = main([
        str(linear_path),
        "--level",
        "0",
        "--bridge-mode",
        "explicit",
        "--oracle",
        "--json",
    ])
    assert rc_linear == 0
    cap_linear = capsys.readouterr()
    assert cap_linear.err == ""
    assert json.loads(cap_linear.out)["warnings"] == []

    # 6. Direct helper check for latent mode with advanced_motifs -> empty warnings
    assert detect_pilot_warnings([], bridge_mode="latent", eval_suite="advanced_motifs") == []


def test_eval_pilot_non_json_argparse_exits_1_and_help_exits_0(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # M1: non-JSON argparse errors must return 1 (never colliding with CI gate exit 2)
    assert main(["--bogus"]) == 1
    assert main(["--min-pass-rate", "-inf"]) == 1
    assert main(["--min-pass-rate", "not-a-float"]) == 1
    assert main(["--help"]) == 0
    _ = capsys.readouterr()


def test_eval_pilot_r7_api_validation_corrupt_summary_neg_zero_and_markdown_precision() -> None:
    import math

    # M4: non-bool oracle rejected in run_pilot and evaluate_pilot_gates
    with pytest.raises(ValueError, match="oracle"):
        run_pilot([], model="m", oracle="false")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="oracle"):
        run_pilot([], model="m", oracle=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="oracle"):
        evaluate_pilot_gates({"oracle": "false"}, fail_on_incomplete_oracle=True)

    # M4: non-Mapping report rejected in evaluate_pilot_gates
    for bad_report in (None, [], "bad", 123):
        with pytest.raises(ValueError, match="mapping"):
            evaluate_pilot_gates(bad_report, min_pass_rate=0.5)  # type: ignore[arg-type]

    # M4: corrupt summary (passed_trials > total_trials or pass_rate outside [0, 1]) fails closed
    corrupt_report: dict[str, Any] = {
        "oracle": True,
        "summary": {
            "overall": {
                "total_trials": 2,
                "passed_trials": 5,
                "pass_rate": 2.5,
            }
        },
    }
    corrupt_fails = evaluate_pilot_gates(
        corrupt_report, min_pass_rate=0.5, fail_on_incomplete_oracle=True
    )
    assert {f["gate"] for f in corrupt_fails} == {"min_pass_rate", "fail_on_incomplete_oracle"}
    assert all(f["actual"] is None for f in corrupt_fails)

    # M4: invalid bridge_mode or eval_suite rejected in detect_pilot_warnings and run_pilot
    with pytest.raises(ValueError, match="bridge_mode"):
        detect_pilot_warnings([], bridge_mode="unknown")
    with pytest.raises(ValueError, match="eval_suite"):
        detect_pilot_warnings([], bridge_mode="explicit", eval_suite="bogus_suite")
    with pytest.raises(ValueError, match="bridge_mode"):
        run_pilot([], model="m", bridge_mode="unknown")
    with pytest.raises(ValueError, match="eval_suite"):
        run_pilot([], model="m", eval_suite="bogus_suite")

    # m1: -0.0 canonicalizes to +0.0 (positive sign bit)
    neg_zero_fails = evaluate_pilot_gates(
        {"oracle": False, "summary": {"overall": {"total_trials": 0, "passed_trials": 0, "pass_rate": 0.0}}},
        min_pass_rate=-0.0,
    )
    assert len(neg_zero_fails) == 1
    assert neg_zero_fails[0]["threshold"] == 0.0
    assert math.copysign(1.0, neg_zero_fails[0]["threshold"]) == 1.0

    # m3: Markdown Gate Failures table formats threshold and actual to 6 decimal places
    md = render_markdown_report({
        "model": "m",
        "oracle": False,
        "generated_at": "2026-12-29T00:00:00Z",
        "summary": compute_pilot_summary([]),
        "gate_failures": [
            {
                "gate": "min_pass_rate",
                "threshold": 0.75,
                "actual": 0.5,
                "message": "Overall pass_rate 0.500000 is below --min-pass-rate 0.750000.",
            }
        ],
    })
    assert "| `min_pass_rate` | 0.750000 | 0.500000 |" in md


