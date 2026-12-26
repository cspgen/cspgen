"""Offline tests for receiver-facing UNSAT proof certificate grading (Tiers 1-4 + CLI)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from prose.prose_params import L0_PRESET
from prose.template_render import render_deterministic
from scripts.eval.run_receiver_pilot import (
    EvalItem,
    build_oracle_response,
    build_receiver_prompt,
    grade_response,
    load_canonical_suite,
    load_eval_item,
    main,
    run_pilot,
)
from theories.base import load_theory
from theories.pair_exclusion.prefilter import build_predation_graph, compute_tau
from theories.unsat_grading import (
    ALCUIN_DEADLOCK_CERT_SCHEMA_HINT,
    UNSAT_CERT_SCHEMA_HINTS,
    extract_oracle_unsat_certificate,
    supports_unsat_certificate,
    translate_unsat_certificate,
    verify_unsat_certificate,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MACRO_DAG_DIR = _REPO_ROOT / "generated" / "macro_dag"
_ALL_EIGHT_THEORIES: frozenset[str] = frozenset({
    "pair_exclusion",
    "bipartite_vertex_cover",
    "weighted_exclusion",
    "step_precedence",
    "critical_path_scheduling",
    "parallel_workflow_cover",
    "binary_clause_logic",
    "temporal_clause_logic",
})


def _make_unsat_eval_item(theory_name: str, spec: dict[str, Any]) -> EvalItem:
    normalized = {**spec, "theory": theory_name}
    return EvalItem(
        item_id=f"{theory_name}_unsat_unit_test",
        kind="single_theory",
        theory=theory_name,
        level=0,
        prose=render_deterministic(normalized, L0_PRESET, theory_name),
        spec=normalized,
        expected_sat=False,
    )


def _assert_single_cert_rejected(
    item: EvalItem,
    cert: object,
    expected_reason: str | None = None,
) -> None:
    payload = json.dumps({"sat": False, "witness": None, "unsat_certificate": cert})
    grade = grade_response(item, payload, require_unsat_cert=True)
    assert grade.passed is False, f"Expected rejection for {item.theory} cert={cert!r}"
    assert grade.predicted_sat is False
    assert grade.unsat_cert_status == "failed"
    if expected_reason is not None:
        assert grade.reason == expected_reason


def _assert_single_cert_accepted(
    item: EvalItem,
    cert: dict[str, Any],
) -> None:
    payload = json.dumps({"sat": False, "witness": None, "unsat_certificate": cert})
    grade = grade_response(item, payload, require_unsat_cert=True)
    assert grade.passed is True, f"Expected pass for {item.theory} cert={cert!r}, got {grade}"
    assert grade.predicted_sat is False
    assert grade.reason is None
    assert grade.unsat_cert_status == "verified"


# ---------------------------------------------------------------------------
# 1. Oracle 100% pass across Core Suite, MacroDAGs, and CLI
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("theme", [None, "logistics"])
def test_oracle_single_theory_unsat_twins_pass_with_verified_certs(
    theme: str | None,
) -> None:
    suite = load_canonical_suite(
        level=2,
        include_macro_dag=False,
        per_theory_pairs=1,
        theme=theme,
    )
    unsat_items = [item for item in suite if not item.expected_sat]
    assert len(unsat_items) == 8
    assert {item.theory for item in unsat_items} == _ALL_EIGHT_THEORIES

    for item in unsat_items:
        oracle_raw = build_oracle_response(item, require_unsat_cert=True)
        grade = grade_response(item, oracle_raw, require_unsat_cert=True)
        assert grade.passed is True, f"{item.item_id} failed: {grade}"
        assert grade.predicted_sat is False
        assert grade.reason is None
        assert grade.unsat_cert_status == "verified"


@pytest.mark.parametrize("theme", [None, "logistics"])
def test_oracle_all_44_macro_dag_twins_pass_with_diagnostic_trace(
    theme: str | None,
) -> None:
    suite = load_canonical_suite(
        level=2,
        bridge_mode="latent",
        eval_suite="all",
        include_macro_dag=True,
        theme=theme,
    )
    macro_items = [item for item in suite if item.kind == "macro_dag"]
    assert len(macro_items) == 44

    report = run_pilot(
        macro_items,
        model="oracle/core-solver",
        oracle=True,
        bridge_mode="latent",
        diagnostic_trace=True,
        require_unsat_cert=True,
        theme=theme,
    )
    assert report["require_unsat_cert"] is True
    assert report["summary"]["overall"]["total_trials"] == 44
    assert report["summary"]["overall"]["passed_trials"] == 44
    assert report["summary"]["overall"]["pass_rate"] == pytest.approx(1.0)

    for trial in report["trials"]:
        assert trial["passed"] is True, f"{trial['item_id']} failed: {trial}"
        assert trial["unit_results"] and all(trial["unit_results"].values())
        expected_status = None if trial["expected_sat"] else "verified"
        assert trial["unsat_cert_status"] == expected_status
        assert trial["diagnostic_trace"] is not None
        assert trial["diagnostic_trace"]["all_bridges_correct"] is True


def test_oracle_full_canonical_suite_60_and_cli(tmp_path: Path) -> None:
    full_suite = load_canonical_suite(
        level=2,
        bridge_mode="latent",
        eval_suite="all",
        include_macro_dag=True,
    )
    assert len(full_suite) == 60

    report = run_pilot(
        full_suite,
        model="oracle/core-solver",
        oracle=True,
        bridge_mode="latent",
        require_unsat_cert=True,
    )
    assert report["require_unsat_cert"] is True
    assert report["summary"]["overall"]["total_trials"] == 60
    assert report["summary"]["overall"]["passed_trials"] == 60
    assert report["summary"]["overall"]["pass_rate"] == pytest.approx(1.0)

    out_json = tmp_path / "canonical_60_unsat_cert.json"
    out_md = tmp_path / "canonical_60_unsat_cert.md"
    rc = main([
        "--canonical-suite",
        "--eval-suite", "all",
        "--level", "2",
        "--bridge-mode", "latent",
        "--oracle",
        "--require-unsat-cert",
        "--output", str(out_json),
        "--markdown-output", str(out_md),
    ])
    assert rc == 0

    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert saved["require_unsat_cert"] is True
    assert saved["summary"]["overall"]["total_trials"] == 60
    assert saved["summary"]["overall"]["passed_trials"] == 60
    assert saved["summary"]["overall"]["pass_rate"] == pytest.approx(1.0)
    assert "require_unsat_cert=True" in out_md.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 2. Anti-gaming bare UNSAT rejection
# ---------------------------------------------------------------------------


def test_bare_unsat_rejected_when_require_unsat_cert_across_all_8_theories() -> None:
    suite = load_canonical_suite(level=0, include_macro_dag=False, per_theory_pairs=1)
    unsat_items = [item for item in suite if not item.expected_sat]
    assert len(unsat_items) == 8

    pair_items = [it for it in unsat_items if it.theory == "pair_exclusion"]
    assert len(pair_items) == 1
    pair_spec = pair_items[0].spec
    assert pair_spec["capacity"] < compute_tau(build_predation_graph(pair_spec))

    bare_payload = json.dumps({"sat": False, "witness": None})
    for item in unsat_items:
        assert supports_unsat_certificate(item.theory, item.spec) is True

        strict_grade = grade_response(item, bare_payload, require_unsat_cert=True)
        assert strict_grade.passed is False
        assert strict_grade.predicted_sat is False
        assert strict_grade.reason == "missing_unsat_certificate"
        assert strict_grade.unsat_cert_status == "failed"

        lenient_grade = grade_response(item, bare_payload, require_unsat_cert=False)
        assert lenient_grade.passed is True
        assert lenient_grade.predicted_sat is False
        assert lenient_grade.reason is None
        assert lenient_grade.unsat_cert_status is None


def test_bare_macro_dag_unsat_rejected_when_require_unsat_cert() -> None:
    dag_item = load_eval_item(
        _MACRO_DAG_DIR / "linear_t11_t12b_unsat.json",
        level=0,
        bridge_mode="latent",
    )
    bare_payload = json.dumps({"sat": False, "unit_witnesses": None})

    strict_grade = grade_response(dag_item, bare_payload, require_unsat_cert=True)
    assert strict_grade.passed is False
    assert strict_grade.predicted_sat is False
    assert strict_grade.reason == "missing_unsat_unit"
    assert strict_grade.unsat_cert_status == "failed"

    lenient_grade = grade_response(dag_item, bare_payload, require_unsat_cert=False)
    assert lenient_grade.passed is True
    assert lenient_grade.predicted_sat is False
    assert lenient_grade.reason is None
    assert lenient_grade.unsat_cert_status is None


# ---------------------------------------------------------------------------
# 3. Forged / malformed certificate rejection across all 8 theories
# ---------------------------------------------------------------------------


def test_bipartite_vertex_cover_forged_certificates() -> None:
    spec = {
        "theory": "bipartite_vertex_cover",
        "vertices": ["A", "B", "C", "D"],
        "edges": [["A", "B"], ["C", "D"]],
        "k": 1,
    }
    item = _make_unsat_eval_item("bipartite_vertex_cover", spec)

    _assert_single_cert_accepted(item, {"matching": [["A", "B"], ["C", "D"]]})
    _assert_single_cert_rejected(
        item, {"matching": [["A", "C"], ["B", "D"]]}, "matching_edge_not_in_graph"
    )
    _assert_single_cert_rejected(
        item, {"matching": [["A", "B"], ["A", "B"]]}, "matching_not_vertex_disjoint"
    )
    _assert_single_cert_rejected(item, {"matching": [["A", "B"]]}, "matching_too_small")
    _assert_single_cert_rejected(
        item, {"matching": [["A", "Z"], ["C", "D"]]}, "matching_unknown_vertex"
    )


def test_step_precedence_forged_certificates() -> None:
    spec = {
        "theory": "step_precedence",
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "B"], ["B", "C"], ["C", "A"], ["B", "A"]],
    }
    item = _make_unsat_eval_item("step_precedence", spec)

    _assert_single_cert_accepted(
        item, {"cycle": [["A", "B"], ["B", "C"], ["C", "A"]]}
    )
    _assert_single_cert_rejected(
        item, {"cycle": [["A", "C"], ["C", "A"]]}, "cycle_not_in_dependencies"
    )
    _assert_single_cert_rejected(
        item, {"cycle": [["A", "B"], ["C", "A"]]}, "cycle_not_continuous"
    )
    _assert_single_cert_rejected(
        item,
        {"cycle": [["A", "B"], ["B", "A"], ["A", "B"], ["B", "A"]]},
        "cycle_not_simple",
    )
    _assert_single_cert_rejected(item, {"cycle": []}, "invalid_cycle")


def test_critical_path_scheduling_forged_and_cyclic_certificates() -> None:
    acyclic_spec = {
        "theory": "critical_path_scheduling",
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "B"], ["B", "C"]],
        "durations": {"A": 2, "B": 3, "C": 2},
        "deadline": 6,
    }
    acyclic_item = _make_unsat_eval_item("critical_path_scheduling", acyclic_spec)

    _assert_single_cert_accepted(
        acyclic_item,
        {"critical_path": ["A", "B", "C"], "critical_path_duration": 7},
    )
    _assert_single_cert_rejected(
        acyclic_item,
        {"critical_path": ["A", "C"]},
        "critical_path_edge_not_in_dependencies",
    )
    _assert_single_cert_rejected(
        acyclic_item,
        {"critical_path": ["A", "B", "A"]},
        "critical_path_not_simple",
    )
    _assert_single_cert_rejected(
        acyclic_item,
        {"critical_path": ["A", "B"]},
        "critical_path_within_deadline",
    )
    _assert_single_cert_rejected(
        acyclic_item,
        {"critical_path": ["A", "B", "C"], "critical_path_duration": 8},
        "invalid_critical_path_duration",
    )
    _assert_single_cert_rejected(
        acyclic_item,
        {"critical_path": ["A", "B", "C"], "critical_path_duration": True},
        "invalid_critical_path_duration",
    )
    _assert_single_cert_rejected(
        acyclic_item,
        {"cycle": [["A", "C"], ["C", "A"]]},
        "cycle_not_in_dependencies",
    )

    cyclic_spec = {
        "theory": "critical_path_scheduling",
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "B"], ["B", "A"]],
        "durations": {"A": 2, "B": 2, "C": 1},
        "deadline": 10,
    }
    cyclic_item = _make_unsat_eval_item("critical_path_scheduling", cyclic_spec)
    oracle_cycle_cert = extract_oracle_unsat_certificate(
        "critical_path_scheduling", cyclic_spec
    )
    assert oracle_cycle_cert == {"cycle": [["A", "B"], ["B", "A"]]}
    _assert_single_cert_accepted(cyclic_item, oracle_cycle_cert)


def test_parallel_workflow_cover_forged_and_cyclic_certificates() -> None:
    acyclic_spec = {
        "theory": "parallel_workflow_cover",
        "entities": ["A", "B", "C", "D"],
        "dependencies": [["A", "B"], ["A", "C"]],
        "workers": 2,
    }
    acyclic_item = _make_unsat_eval_item("parallel_workflow_cover", acyclic_spec)

    _assert_single_cert_accepted(acyclic_item, {"antichain": ["B", "C", "D"]})
    _assert_single_cert_rejected(
        acyclic_item, {"antichain": ["A", "B", "D"]}, "antichain_not_incomparable"
    )
    _assert_single_cert_rejected(
        acyclic_item, {"antichain": ["B", "C"]}, "antichain_not_larger_than_workers"
    )
    _assert_single_cert_rejected(
        acyclic_item, {"antichain": ["B", "C", "B"]}, "antichain_has_duplicates"
    )
    _assert_single_cert_rejected(
        acyclic_item, {"cycle": [["B", "C"], ["C", "B"]]}, "cycle_not_in_dependencies"
    )

    cyclic_spec = {
        "theory": "parallel_workflow_cover",
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "B"], ["B", "A"]],
        "workers": 3,
    }
    cyclic_item = _make_unsat_eval_item("parallel_workflow_cover", cyclic_spec)
    _assert_single_cert_rejected(
        cyclic_item,
        {"antichain": ["A", "C"]},
        "cyclic_dependencies_without_cycle_cert",
    )
    oracle_cycle_cert = extract_oracle_unsat_certificate(
        "parallel_workflow_cover", cyclic_spec
    )
    assert oracle_cycle_cert == {"cycle": [["A", "B"], ["B", "A"]]}
    _assert_single_cert_accepted(cyclic_item, oracle_cycle_cert)


def test_weighted_exclusion_forged_and_valid_certificates() -> None:
    spec = {
        "theory": "weighted_exclusion",
        "entities": ["A", "B", "C", "D"],
        "conflicts": [["A", "B"], ["C", "D"]],
        "weights": {"A": 2, "B": 2, "C": 2, "D": 2},
        "budget": 3,
    }
    item = _make_unsat_eval_item("weighted_exclusion", spec)
    solve_res = load_theory("weighted_exclusion").solve(spec)
    assert solve_res.sat is False and solve_res.formal_record is not None
    raw_cert = solve_res.formal_record["unsat_certificate"]

    _assert_single_cert_accepted(item, {"edge_flows": [["A", "B", 2], ["C", "D", 2]]})
    _assert_single_cert_accepted(item, {"matching": [["A", "B"], ["C", "D"]]})
    _assert_single_cert_accepted(
        item,
        {
            "cut_partition": raw_cert["cut_partition"],
            "flow_dict": raw_cert["flow_dict"],
            "cut_weight": raw_cert["cut_weight"],
            "bipartition": raw_cert["bipartition"],
        },
    )

    _assert_single_cert_rejected(
        item, {"cut_partition": raw_cert["cut_partition"]}, "unsat_cert_rejected"
    )
    _assert_single_cert_rejected(
        item,
        {"edge_flows": [["A", "B", 2.5], ["C", "D", 2]]},
        "edge_flow_exceeds_vertex_weight",
    )
    _assert_single_cert_rejected(
        item,
        {"edge_flows": [["A", "B", 1.5], ["C", "D", 1.5]]},
        "edge_flow_does_not_exceed_budget",
    )
    _assert_single_cert_rejected(
        item,
        {"edge_flows": [["A", "C", 2], ["B", "D", 2]]},
        "edge_flow_not_in_conflicts",
    )
    _assert_single_cert_rejected(
        item,
        {"edge_flows": [["A", "B", -1], ["C", "D", 5]]},
        "invalid_edge_flow_value",
    )
    _assert_single_cert_rejected(
        item,
        {"edge_flows": [["A", "B", True], ["C", "D", 3]]},
        "invalid_edge_flow_value",
    )
    ok_nan, err_nan = verify_unsat_certificate(
        "weighted_exclusion",
        spec,
        {"edge_flows": [["A", "B", float("nan")], ["C", "D", 4]]},
    )
    assert ok_nan is False and err_nan == "invalid_edge_flow_value"

    _assert_single_cert_rejected(
        item,
        {"edge_flows": [["A", "B", 2], ["C", "D", 2], ["B", "C", 0]]},
        "edge_flow_not_in_conflicts",
    )
    _assert_single_cert_rejected(
        item,
        {"edge_flows": [["A", "B", 0], ["C", "D", 0]]},
        "edge_flow_does_not_exceed_budget",
    )
    three_edge_spec = {
        "theory": "weighted_exclusion",
        "entities": ["A", "B", "C", "D"],
        "conflicts": [["A", "B"], ["C", "D"], ["B", "C"]],
        "weights": {"A": 2, "B": 2, "C": 2, "D": 2},
        "budget": 3,
    }
    three_edge_item = _make_unsat_eval_item("weighted_exclusion", three_edge_spec)
    _assert_single_cert_accepted(
        three_edge_item,
        {"edge_flows": [["A", "B", 2], ["C", "D", 2], ["B", "C", 0]]},
    )
    _assert_single_cert_rejected(
        item,
        {"edge_flows": [["A", "B", 1], ["B", "A", 1], ["C", "D", 2]]},
        "duplicate_edge_flow",
    )


def test_binary_clause_logic_forged_and_valid_formats() -> None:
    spec = {
        "theory": "binary_clause_logic",
        "propositions": ["P", "Q", "R"],
        "clauses": [
            {"type": "assertion", "lit": {"var": "P", "negated": False}},
            {
                "type": "implication",
                "ante": {"var": "P", "negated": False},
                "cons": {"var": "Q", "negated": False},
            },
            {
                "type": "implication",
                "ante": {"var": "Q", "negated": False},
                "cons": {"var": "P", "negated": True},
            },
        ],
    }
    item = _make_unsat_eval_item("binary_clause_logic", spec)

    _assert_single_cert_accepted(
        item,
        {
            "contradiction_var": "P",
            "path_to_neg": ["P", "Q", "~P"],
            "path_to_pos": ["~P", "P"],
        },
    )
    _assert_single_cert_accepted(
        item,
        {
            "contradiction_var": "P",
            "path_to_neg": [
                {"var": "P", "negated": False},
                {"var": "Q", "negated": False},
                {"var": "P", "negated": True},
            ],
            "path_to_pos": [
                {"var": "P", "negated": True},
                {"var": "P", "negated": False},
            ],
        },
    )

    _assert_single_cert_rejected(
        item, {"contradiction_var": "P"}, "invalid_implication_path"
    )
    _assert_single_cert_rejected(
        item,
        {"contradiction_var": "P", "path_to_neg": ["P", "Q", "~P"]},
        "invalid_implication_path",
    )
    _assert_single_cert_rejected(
        item,
        {"contradiction_var": "P", "path_to_pos": ["~P", "P"]},
        "invalid_implication_path",
    )
    _assert_single_cert_rejected(
        item,
        {
            "contradiction_var": "P",
            "path_to_neg": ["P", "R", "~P"],
            "path_to_pos": ["~P", "P"],
        },
        "path_edge_not_in_implication_graph",
    )
    _assert_single_cert_rejected(
        item,
        {
            "contradiction_var": "P",
            "path_to_neg": ["P", "Q"],
            "path_to_pos": ["~P", "P"],
        },
        "path_endpoints_mismatch",
    )


def test_temporal_clause_logic_forged_and_valid_formats() -> None:
    spec = {
        "theory": "temporal_clause_logic",
        "propositions": ["P", "Q"],
        "horizon": 1,
        "clauses": [
            {"type": "assertion", "lit": {"var": "P", "negated": False, "step": 0}},
            {
                "type": "implication",
                "ante": {"var": "P", "negated": False, "step": 0},
                "cons": {"var": "Q", "negated": False, "step": 1},
            },
            {
                "type": "implication",
                "ante": {"var": "Q", "negated": False, "step": 1},
                "cons": {"var": "P", "negated": True, "step": 0},
            },
        ],
    }
    item = _make_unsat_eval_item("temporal_clause_logic", spec)

    _assert_single_cert_accepted(
        item,
        {
            "contradiction_var": "P",
            "step": 0,
            "path_to_neg": [
                {"var": "P", "step": 0, "negated": False},
                {"var": "Q", "step": 1, "negated": False},
                {"var": "P", "step": 0, "negated": True},
            ],
            "path_to_pos": [
                {"var": "P", "step": 0, "negated": True},
                {"var": "P", "step": 0, "negated": False},
            ],
        },
    )
    _assert_single_cert_accepted(
        item,
        {
            "contradiction_var": "P",
            "step": 0,
            "path_to_neg": ["P@0", "Q@1", "~P@0"],
            "path_to_pos": ["~P@0", "P@0"],
        },
    )

    _assert_single_cert_rejected(
        item,
        {
            "contradiction_var": "P",
            "step": 2,
            "path_to_neg": ["P@0", "Q@1", "~P@0"],
            "path_to_pos": ["~P@0", "P@0"],
        },
        "invalid_contradiction_step",
    )
    _assert_single_cert_rejected(
        item,
        {
            "contradiction_var": "P",
            "step": 0,
            "path_to_neg": [
                {"var": "P", "step": 0, "negated": False},
                {"var": "Q", "step": 2, "negated": False},
                {"var": "P", "step": 0, "negated": True},
            ],
            "path_to_pos": ["~P@0", "P@0"],
        },
        "invalid_temporal_literal_dict",
    )
    _assert_single_cert_rejected(
        item,
        {
            "contradiction_var": "P",
            "step": True,
            "path_to_neg": ["P@0", "Q@1", "~P@0"],
            "path_to_pos": ["~P@0", "P@0"],
        },
        "invalid_contradiction_step",
    )
    _assert_single_cert_rejected(
        item,
        {
            "contradiction_var": "P",
            "step": 0,
            "path_to_neg": [
                {"var": "P", "step": 0, "negated": False},
                {"var": "Q", "step": True, "negated": False},
                {"var": "P", "step": 0, "negated": True},
            ],
            "path_to_pos": ["~P@0", "P@0"],
        },
        "invalid_temporal_literal_dict",
    )
    _assert_single_cert_rejected(
        item,
        {
            "contradiction_var": "P",
            "step": 0,
            "path_to_neg": ["P@0", "Q@0", "~P@0"],
            "path_to_pos": ["~P@0", "P@0"],
        },
        "path_edge_not_in_implication_graph",
    )
    _assert_single_cert_rejected(
        item,
        {
            "contradiction_var": "P",
            "step": 0,
            "path_to_neg": ["P@0", "Q@1", "~P@0"],
        },
        "invalid_implication_path",
    )


def test_pair_exclusion_forged_koenig_and_alcuin_deadlock_scope() -> None:
    koenig_spec = {
        "theory": "pair_exclusion",
        "objects": ["Farmer", "A", "B", "C", "D"],
        "escort": "Farmer",
        "start": {"Farmer": "L", "A": "L", "B": "L", "C": "L", "D": "L"},
        "goal": {"Farmer": "R", "A": "R", "B": "R", "C": "R", "D": "R"},
        "predation": [["A", "B"], ["C", "D"]],
        "capacity": 1,
    }
    assert supports_unsat_certificate("pair_exclusion", koenig_spec) is True
    koenig_item = _make_unsat_eval_item("pair_exclusion", koenig_spec)

    _assert_single_cert_accepted(koenig_item, {"matching": [["A", "B"], ["C", "D"]]})
    _assert_single_cert_rejected(
        koenig_item, {"matching": [["A", "B"]]}, "matching_too_small"
    )
    _assert_single_cert_rejected(
        koenig_item,
        {"matching": [["Farmer", "A"], ["C", "D"]]},
        "matching_unknown_vertex",
    )
    _assert_single_cert_rejected(
        koenig_item,
        {"matching": [["A", "C"], ["B", "D"]]},
        "matching_edge_not_in_graph",
    )
    _assert_single_cert_rejected(
        koenig_item,
        {"matching": [["A", "B"], ["A", "B"]]},
        "matching_not_vertex_disjoint",
    )

    alcuin_spec = {
        "theory": "pair_exclusion",
        "objects": ["Farmer", "A", "B", "C", "D"],
        "escort": "Farmer",
        "start": {"Farmer": "L", "A": "L", "B": "L", "C": "L", "D": "L"},
        "goal": {"Farmer": "R", "A": "R", "B": "R", "C": "R", "D": "R"},
        "predation": [["A", "B"], ["A", "C"], ["A", "D"]],
        "capacity": 1,
    }
    assert load_theory("pair_exclusion").solve(alcuin_spec).sat is False
    assert supports_unsat_certificate("pair_exclusion", alcuin_spec) is False
    alcuin_item = _make_unsat_eval_item("pair_exclusion", alcuin_spec)

    verdict_only = json.dumps({"sat": False, "witness": None, "unsat_certificate": None})
    out_of_scope_grade = grade_response(alcuin_item, verdict_only, require_unsat_cert=True)
    assert out_of_scope_grade.passed is True
    assert out_of_scope_grade.predicted_sat is False
    assert out_of_scope_grade.reason is None
    assert out_of_scope_grade.unsat_cert_status == "out_of_scope"

    _assert_single_cert_rejected(
        alcuin_item,
        {"matching": [["A", "B"], ["A", "C"]]},
        "matching_not_vertex_disjoint",
    )
    _assert_single_cert_rejected(
        alcuin_item, {"matching": [["A", "B"]]}, "matching_too_small"
    )


# ---------------------------------------------------------------------------
# 4. Tier 4 MacroDAG anti-gaming + CLI prompt/response round-trip
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "filename,wrong_sat_unit,unsat_uid",
    [
        ("linear_t11_t12b_unsat.json", "u1:T1.1", "u2:T1.2b"),
        ("fan_in_t11_t21_t22a_unsat.json", "u1:T1.1", "u3:T2.2a"),
    ],
)
def test_macro_dag_unsat_unit_and_upstream_witness_anti_gaming(
    filename: str,
    wrong_sat_unit: str,
    unsat_uid: str,
) -> None:
    item = load_eval_item(_MACRO_DAG_DIR / filename, level=2, bridge_mode="latent")
    oracle_payload = json.loads(build_oracle_response(item, require_unsat_cert=True))
    assert oracle_payload["unsat_unit"] == unsat_uid
    assert wrong_sat_unit in oracle_payload["unit_witnesses"]

    # Missing unsat_unit
    missing_unit = dict(oracle_payload)
    missing_unit.pop("unsat_unit")
    g_missing = grade_response(item, json.dumps(missing_unit), require_unsat_cert=True)
    assert g_missing.passed is False
    assert g_missing.reason == "missing_unsat_unit"
    assert g_missing.unsat_cert_status == "failed"

    # Wrong unsat_unit pointing to a SAT unit
    wrong_unit = {**oracle_payload, "unsat_unit": wrong_sat_unit}
    g_wrong = grade_response(item, json.dumps(wrong_unit), require_unsat_cert=True)
    assert g_wrong.passed is False
    assert g_wrong.reason == "wrong_unsat_unit"
    assert g_wrong.unsat_cert_status == "failed"

    # Null unit_witnesses along scale > 0 or ENTITY_SET path
    null_witnesses = {**oracle_payload, "unit_witnesses": None}
    g_null = grade_response(item, json.dumps(null_witnesses), require_unsat_cert=True)
    assert g_null.passed is False
    assert g_null.reason == "missing_upstream_unit_witnesses"
    assert g_null.unsat_cert_status == "failed"

    # Empty unit_witnesses along scale > 0 or ENTITY_SET path
    empty_witnesses = {**oracle_payload, "unit_witnesses": {}}
    g_empty = grade_response(item, json.dumps(empty_witnesses), require_unsat_cert=True)
    assert g_empty.passed is False
    assert (g_empty.reason or "").startswith("upstream_unit_failed:")
    assert g_empty.unsat_cert_status == "failed"

    # Forged upstream SAT witness
    forged_upstream = json.loads(json.dumps(oracle_payload))
    forged_upstream["unit_witnesses"][wrong_sat_unit] = {"cover": []}
    g_forged = grade_response(item, json.dumps(forged_upstream), require_unsat_cert=True)
    assert g_forged.passed is False
    assert (g_forged.reason or "").startswith(f"upstream_unit_failed:{wrong_sat_unit}:")
    assert g_forged.unsat_cert_status == "failed"

    # Unexpected witness on unsat_unit itself
    unexpected_unsat = json.loads(json.dumps(oracle_payload))
    unexpected_unsat["unit_witnesses"][unsat_uid] = {"cover": []}
    g_unexpected = grade_response(item, json.dumps(unexpected_unsat), require_unsat_cert=True)
    assert g_unexpected.passed is False
    assert g_unexpected.reason == f"unexpected_unsat_unit_witness:{unsat_uid}"
    assert g_unexpected.unsat_cert_status == "failed"


@pytest.mark.parametrize(
    "filename",
    [
        "budget_t12_t22a_unsat.json",
        "budget_t21_t22a_unsat.json",
        "budget_t31_t22b_unsat.json",
    ],
)
def test_macro_dag_negative_scale_passes_without_upstream_witnesses(
    filename: str,
) -> None:
    item = load_eval_item(_MACRO_DAG_DIR / filename, level=2, bridge_mode="latent")
    oracle_payload = json.loads(build_oracle_response(item, require_unsat_cert=True))
    assert oracle_payload["unit_witnesses"] == {}

    for unit_witnesses in ({}, None):
        payload = {**oracle_payload, "unit_witnesses": unit_witnesses}
        grade = grade_response(item, json.dumps(payload), require_unsat_cert=True)
        assert grade.passed is True, f"{filename} failed with {unit_witnesses!r}: {grade}"
        assert grade.predicted_sat is False
        assert grade.unsat_cert_status == "verified"
        assert all(grade.unit_results.values())


def test_macro_dag_non_isolated_unsat_core_rejected() -> None:
    u1_spec = {
        "theory": "step_precedence",
        "entities": ["A", "B"],
        "dependencies": [["A", "B"], ["B", "A"]],
    }
    u2_spec = {
        "theory": "bipartite_vertex_cover",
        "vertices": ["X", "Y", "Z", "W"],
        "edges": [["X", "Y"], ["Z", "W"]],
        "k": 1,
    }
    synthetic_item = EvalItem(
        item_id="synthetic_two_unsat_units",
        kind="macro_dag",
        theory="macro_dag",
        level=0,
        prose="Synthetic two-unit UNSAT DAG.",
        spec={
            "format": "macro_dag",
            "unit_specs": {"u1:T2.1": u1_spec, "u2:T1.1": u2_spec},
            "edges": [
                {
                    "from": "u1:T2.1.Longest_path_hops",
                    "to": "u2:T1.1.k",
                    "scale": 1,
                    "offset": 0,
                }
            ],
        },
        expected_sat=False,
        unit_theories={
            "u1:T2.1": "step_precedence",
            "u2:T1.1": "bipartite_vertex_cover",
        },
        unit_order=["u1:T2.1", "u2:T1.1"],
    )
    payload = json.dumps({
        "sat": False,
        "unit_witnesses": {},
        "unsat_unit": "u2:T1.1",
        "unsat_certificate": {"matching": [["X", "Y"], ["Z", "W"]]},
    })
    grade = grade_response(synthetic_item, payload, require_unsat_cert=True)
    assert grade.passed is False
    assert grade.reason == "macro_dag_non_isolated_unsat_core"
    assert grade.unsat_cert_status == "failed"


def test_dump_prompts_and_responses_file_round_trip_with_require_unsat_cert(
    tmp_path: Path,
) -> None:
    default_prompts_path = tmp_path / "default_prompts.json"
    cert_prompts_path = tmp_path / "unsat_cert_prompts.json"
    responses_path = tmp_path / "oracle_responses.json"
    report_path = tmp_path / "responses_report.json"

    assert (
        main([
            "--canonical-suite",
            "--eval-suite", "all",
            "--level", "2",
            "--bridge-mode", "latent",
            "--dump-prompts", str(default_prompts_path),
        ])
        == 0
    )
    default_prompts = json.loads(default_prompts_path.read_text(encoding="utf-8"))
    assert len(default_prompts) == 60
    assert all("unsat_certificate" not in entry["prompt"] for entry in default_prompts)
    assert all("unsat_unit" not in entry["prompt"] for entry in default_prompts)

    assert (
        main([
            "--canonical-suite",
            "--eval-suite", "all",
            "--level", "2",
            "--bridge-mode", "latent",
            "--require-unsat-cert",
            "--dump-prompts", str(cert_prompts_path),
        ])
        == 0
    )
    cert_prompts = json.loads(cert_prompts_path.read_text(encoding="utf-8"))
    assert len(cert_prompts) == 60
    for entry in cert_prompts:
        assert set(entry.keys()) == {"item_id", "kind", "theory", "level", "prompt"}
        assert "expected_sat" not in entry
        assert "unsat_certificate" in entry["prompt"]
        if entry["kind"] == "single_theory":
            assert UNSAT_CERT_SCHEMA_HINTS[entry["theory"]] in entry["prompt"]
        else:
            assert "unsat_unit" in entry["prompt"]
            assert "required upstream SAT units" in entry["prompt"]

    suite = load_canonical_suite(
        level=2,
        bridge_mode="latent",
        eval_suite="all",
        include_macro_dag=True,
    )
    oracle_responses = {
        item.item_id: {
            "text": build_oracle_response(item, require_unsat_cert=True),
            "latency_s": 0.1,
        }
        for item in suite
    }
    responses_path.write_text(json.dumps(oracle_responses), encoding="utf-8")

    rc = main([
        "--canonical-suite",
        "--eval-suite", "all",
        "--level", "2",
        "--bridge-mode", "latent",
        "--responses-file", str(responses_path),
        "--require-unsat-cert",
        "--output", str(report_path),
    ])
    assert rc == 0

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["require_unsat_cert"] is True
    assert report["summary"]["overall"]["total_trials"] == 60
    assert report["summary"]["overall"]["passed_trials"] == 60
    assert report["summary"]["overall"]["pass_rate"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 5. Opt-in Alcuin deadlock UNSAT certificates
# ---------------------------------------------------------------------------


def _alcuin_k13_spec(capacity: int = 1) -> dict[str, Any]:
    return {
        "theory": "pair_exclusion",
        "objects": ["Farmer", "A", "B", "C", "D"],
        "escort": "Farmer",
        "start": {"Farmer": "L", "A": "L", "B": "L", "C": "L", "D": "L"},
        "goal": {"Farmer": "R", "A": "R", "B": "R", "C": "R", "D": "R"},
        "predation": [["A", "B"], ["A", "C"], ["A", "D"]],
        "capacity": capacity,
    }


def _alcuin_tau2_spec(capacity: int = 2) -> dict[str, Any]:
    # From annotated_n7.json (graph6=F?BvO, tau=2, deadlocked at capacity=2)
    objects = ["Farmer", "A", "B", "C", "D", "F", "G", "H"]
    return {
        "theory": "pair_exclusion",
        "objects": objects,
        "escort": "Farmer",
        "start": {o: "L" for o in objects},
        "goal": {o: "R" for o in objects},
        "predation": [
            ["A", "G"],
            ["A", "H"],
            ["B", "G"],
            ["B", "H"],
            ["C", "G"],
            ["C", "H"],
            ["D", "G"],
            ["F", "H"],
        ],
        "capacity": capacity,
    }


@pytest.mark.parametrize("spec_fn", [_alcuin_k13_spec, _alcuin_tau2_spec])
@pytest.mark.parametrize("themed", [False, True])
def test_alcuin_deadlock_default_vs_opt_in_parity(
    spec_fn: Any,
    themed: bool,
) -> None:
    spec = spec_fn()
    name_map = (
        {obj: f"themed_{obj}" for obj in spec["objects"]} if themed else {}
    )
    item = EvalItem(
        item_id=f"alcuin_{spec['capacity']}_{themed}",
        kind="single_theory",
        theory="pair_exclusion",
        level=0,
        prose=render_deterministic(spec, L0_PRESET, "pair_exclusion"),
        spec=spec,
        expected_sat=False,
        name_map=name_map,
    )

    assert supports_unsat_certificate("pair_exclusion", spec) is False
    assert (
        supports_unsat_certificate(
            "pair_exclusion", spec, alcuin_deadlock_cert=True
        )
        is True
    )

    default_prompt = build_receiver_prompt(item, require_unsat_cert=True)
    opt_in_prompt = build_receiver_prompt(
        item, require_unsat_cert=True, alcuin_deadlock_cert=True
    )
    assert UNSAT_CERT_SCHEMA_HINTS["pair_exclusion"] in default_prompt
    assert "csorba_bipartite_mincut" not in default_prompt
    assert ALCUIN_DEADLOCK_CERT_SCHEMA_HINT in opt_in_prompt

    # Default mode: null cert passes as out_of_scope; Alcuin cert is rejected.
    null_payload = json.dumps(
        {"sat": False, "witness": None, "unsat_certificate": None}
    )
    default_null = grade_response(item, null_payload, require_unsat_cert=True)
    assert default_null.passed is True
    assert default_null.unsat_cert_status == "out_of_scope"

    default_oracle = build_oracle_response(item, require_unsat_cert=True)
    assert json.loads(default_oracle)["unsat_certificate"] is None

    opt_in_oracle = build_oracle_response(
        item, require_unsat_cert=True, alcuin_deadlock_cert=True
    )
    opt_in_oracle_cert = json.loads(opt_in_oracle)["unsat_certificate"]
    assert isinstance(opt_in_oracle_cert, dict)
    assert opt_in_oracle_cert["algorithm"] == "csorba_bipartite_mincut"

    default_with_alcuin = grade_response(item, opt_in_oracle, require_unsat_cert=True)
    assert default_with_alcuin.passed is False
    assert default_with_alcuin.unsat_cert_status == "failed"

    # Opt-in mode: null/missing fails; oracle cert verifies.
    opt_in_null = grade_response(
        item, null_payload, require_unsat_cert=True, alcuin_deadlock_cert=True
    )
    assert opt_in_null.passed is False
    assert opt_in_null.reason == "missing_unsat_certificate"
    assert opt_in_null.unsat_cert_status == "failed"

    opt_in_grade = grade_response(
        item, opt_in_oracle, require_unsat_cert=True, alcuin_deadlock_cert=True
    )
    assert opt_in_grade.passed is True
    assert opt_in_grade.reason is None
    assert opt_in_grade.unsat_cert_status == "verified"


def test_alcuin_deadlock_tamper_forgery_and_soundness_guards() -> None:
    spec = _alcuin_tau2_spec()
    cert = extract_oracle_unsat_certificate(
        "pair_exclusion", spec, alcuin_deadlock_cert=True
    )
    assert cert is not None
    assert (
        verify_unsat_certificate(
            "pair_exclusion", spec, cert, alcuin_deadlock_cert=True
        )
        == (True, None)
    )

    # Empty cert and hybrid matching + Alcuin cert
    assert verify_unsat_certificate(
        "pair_exclusion", spec, {}, alcuin_deadlock_cert=True
    ) == (False, "missing_alcuin_deadlock_certificate")

    hybrid = copy.deepcopy(cert)
    hybrid["matching"] = [["A", "G"], ["B", "H"]]
    assert verify_unsat_certificate(
        "pair_exclusion", spec, hybrid, alcuin_deadlock_cert=True
    ) == (False, "ambiguous_pair_exclusion_certificate")

    # Malformed non-dict inputs never raise
    for bad_cert in (None, [], "bad", 42, True):
        assert verify_unsat_certificate(
            "pair_exclusion", spec, bad_cert, alcuin_deadlock_cert=True
        ) == (False, "invalid_unsat_certificate_type")

    # Tampered top-level and pair-certificate fields
    bad_alg = copy.deepcopy(cert)
    bad_alg["algorithm"] = "bogus"
    bad_tau = copy.deepcopy(cert)
    bad_tau["tau"] = 1
    bad_tau_bool = copy.deepcopy(cert)
    bad_tau_bool["tau"] = True
    bad_threshold = copy.deepcopy(cert)
    bad_threshold["threshold"] = 4
    bad_mvc = copy.deepcopy(cert)
    bad_mvc["unique_mvc"] = ["Farmer", bad_mvc["unique_mvc"][1]]
    dropped_pair = copy.deepcopy(cert)
    dropped_pair["pair_certificates"] = dropped_pair["pair_certificates"][:-1]
    dup_pair = copy.deepcopy(cert)
    dup_pair["pair_certificates"][1] = copy.deepcopy(dup_pair["pair_certificates"][0])
    low_flow = copy.deepcopy(cert)
    low_flow["pair_certificates"][0]["flow_value"] -= 1
    cap_violation = copy.deepcopy(cert)
    cap_violation["pair_certificates"][0]["flow_edges"][0][2] += 10
    conservation_violation = copy.deepcopy(cert)
    conservation_violation["pair_certificates"][0]["flow_edges"] = (
        conservation_violation["pair_certificates"][0]["flow_edges"][:-1]
    )
    escort_y1 = copy.deepcopy(cert)
    escort_y1["pair_certificates"][0]["y1"] = "Farmer"
    unknown_y2 = copy.deepcopy(cert)
    unknown_y2["pair_certificates"][0]["y2"] = "Ghost"
    bad_terminal_payload = copy.deepcopy(cert)
    for edge in bad_terminal_payload["pair_certificates"][0]["flow_edges"]:
        if edge[0][0] == "__S__":
            edge[0][1] = "A"
            break
    bad_role = copy.deepcopy(cert)
    bad_role["pair_certificates"][0]["flow_edges"][0][0][0] = "Z"

    for tampered in (
        bad_alg,
        bad_tau,
        bad_tau_bool,
        bad_threshold,
        bad_mvc,
        dropped_pair,
        dup_pair,
        low_flow,
        cap_violation,
        conservation_violation,
        escort_y1,
        unknown_y2,
        bad_terminal_payload,
        bad_role,
    ):
        ok, err = verify_unsat_certificate(
            "pair_exclusion", spec, tampered, alcuin_deadlock_cert=True
        )
        assert ok is False
        assert err == "invalid_alcuin_deadlock_certificate"

    # Soundness guards: capacity > tau (SAT), non-standard boundary, K_{1,2} (SAT at tau), Koenig (capacity < tau)
    sat_high_cap = _alcuin_tau2_spec(capacity=3)
    assert supports_unsat_certificate(
        "pair_exclusion", sat_high_cap, alcuin_deadlock_cert=True
    ) is False
    assert verify_unsat_certificate(
        "pair_exclusion", sat_high_cap, cert, alcuin_deadlock_cert=True
    ) == (False, "alcuin_deadlock_cert_not_applicable")

    non_std_boundary = _alcuin_tau2_spec(capacity=2)
    non_std_boundary["start"]["A"] = "R"
    assert supports_unsat_certificate(
        "pair_exclusion", non_std_boundary, alcuin_deadlock_cert=True
    ) is False
    assert verify_unsat_certificate(
        "pair_exclusion", non_std_boundary, cert, alcuin_deadlock_cert=True
    ) == (False, "alcuin_deadlock_cert_not_applicable")

    k12_sat = {
        "theory": "pair_exclusion",
        "objects": ["Farmer", "A", "B", "C"],
        "escort": "Farmer",
        "start": {"Farmer": "L", "A": "L", "B": "L", "C": "L"},
        "goal": {"Farmer": "R", "A": "R", "B": "R", "C": "R"},
        "predation": [["A", "B"], ["A", "C"]],
        "capacity": 1,
    }
    assert supports_unsat_certificate(
        "pair_exclusion", k12_sat, alcuin_deadlock_cert=True
    ) is False
    assert (
        extract_oracle_unsat_certificate(
            "pair_exclusion", k12_sat, alcuin_deadlock_cert=True
        )
        is None
    )

    koenig_spec = _alcuin_tau2_spec(capacity=1)
    assert verify_unsat_certificate(
        "pair_exclusion", koenig_spec, cert, alcuin_deadlock_cert=True
    ) == (False, "alcuin_deadlock_cert_not_applicable")
    koenig_cert = extract_oracle_unsat_certificate(
        "pair_exclusion", koenig_spec, alcuin_deadlock_cert=True
    )
    assert koenig_cert is not None and "matching" in koenig_cert
    assert verify_unsat_certificate(
        "pair_exclusion", koenig_spec, koenig_cert, alcuin_deadlock_cert=True
    ) == (True, None)

    # Non-mutation check on translate_unsat_certificate
    original = copy.deepcopy(cert)
    mapping = {obj: f"renamed_{obj}" for obj in spec["objects"]}
    translated, err = translate_unsat_certificate(
        "pair_exclusion", cert, mapping, strict_keys=True
    )
    assert err is None and translated is not None
    assert cert == original
    assert translated["unique_mvc"] != cert["unique_mvc"]
    # Invalid terminal payload and unknown role rejected cleanly during translation
    assert translate_unsat_certificate(
        "pair_exclusion", bad_terminal_payload, mapping, strict_keys=True
    ) == (None, "invalid_unsat_certificate_type")
    assert translate_unsat_certificate(
        "pair_exclusion", bad_role, mapping, strict_keys=True
    ) == (None, "invalid_unsat_certificate_type")


def test_alcuin_deadlock_bundled_catalog_parity() -> None:
    catalog_dir = _REPO_ROOT / "catalogs" / "pair_exclusion"
    deadlocked_checked = 0
    solvable_checked = 0
    for n in range(4, 9):
        entries = json.loads((catalog_dir / f"annotated_n{n}.json").read_text(encoding="utf-8"))
        for entry in entries:
            tau = entry["tau"]
            if tau < 1:
                continue
            nodes = sorted({v for edge in entry["predation"] for v in edge})
            objects = ["Farmer", *nodes]
            spec = {
                "theory": "pair_exclusion",
                "objects": objects,
                "escort": "Farmer",
                "start": {o: "L" for o in objects},
                "goal": {o: "R" for o in objects},
                "predation": entry["predation"],
                "capacity": tau,
            }
            if entry["solvable_at_tau"]:
                solvable_checked += 1
                assert supports_unsat_certificate(
                    "pair_exclusion", spec, alcuin_deadlock_cert=True
                ) is False
                assert (
                    extract_oracle_unsat_certificate(
                        "pair_exclusion", spec, alcuin_deadlock_cert=True
                    )
                    is None
                )
            else:
                deadlocked_checked += 1
                assert supports_unsat_certificate(
                    "pair_exclusion", spec, alcuin_deadlock_cert=True
                ) is True
                cert = extract_oracle_unsat_certificate(
                    "pair_exclusion", spec, alcuin_deadlock_cert=True
                )
                assert cert is not None
                assert verify_unsat_certificate(
                    "pair_exclusion", spec, cert, alcuin_deadlock_cert=True
                ) == (True, None)
    assert deadlocked_checked == 26
    assert solvable_checked == 415


def test_eval_pilot_cli_alcuin_deadlock_cert_flag(tmp_path: Path) -> None:
    spec_path = tmp_path / "alcuin_k13.json"
    prompts_path = tmp_path / "prompts.json"
    report_path = tmp_path / "report.json"
    spec_path.write_text(json.dumps(_alcuin_k13_spec()), encoding="utf-8")

    assert (
        main([
            str(spec_path),
            "--require-unsat-cert",
            "--alcuin-deadlock-cert",
            "--dump-prompts",
            str(prompts_path),
        ])
        == 0
    )
    prompts = json.loads(prompts_path.read_text(encoding="utf-8"))
    assert len(prompts) == 1
    assert "csorba_bipartite_mincut" in prompts[0]["prompt"]

    assert (
        main([
            str(spec_path),
            "--oracle",
            "--require-unsat-cert",
            "--alcuin-deadlock-cert",
            "--output",
            str(report_path),
        ])
        == 0
    )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["require_unsat_cert"] is True
    assert report["alcuin_deadlock_cert"] is True
    assert report["summary"]["overall"]["passed_trials"] == 1
    assert report["trials"][0]["unsat_cert_status"] == "verified"


@pytest.mark.parametrize(
    "spec_override",
    [
        "missing_capacity",
        {"capacity": True},
        {"capacity": False},
        {"capacity": -1},
        {"capacity": 0.5},
        {"capacity": float("nan")},
        {"capacity": float("inf")},
        {"capacity": float("-inf")},
        {"capacity": "1"},
        {"capacity": None},
        {"predation": "not-a-list"},
        {"predation": [["A"]]},
        {"predation": [["A", "A"]]},
        {"predation": [["A", "Ghost"]]},
        {"predation": [["A", "B"], ["B", "C"], ["C", "A"]]},
        {"semantics": {"capacity_excludes_escort": False}},
        "missing_objects",
        "missing_escort",
    ],
)
@pytest.mark.parametrize("alcuin_deadlock_cert", [False, True])
def test_pair_exclusion_unsat_grading_fails_closed_on_malformed_specs(
    spec_override: str | dict[str, Any],
    alcuin_deadlock_cert: bool,
) -> None:
    base_spec: dict[str, Any] = {
        "theory": "pair_exclusion",
        "objects": ["Farmer", "A", "B", "C", "D"],
        "escort": "Farmer",
        "start": {"Farmer": "L", "A": "L", "B": "L", "C": "L", "D": "L"},
        "goal": {"Farmer": "R", "A": "R", "B": "R", "C": "R", "D": "R"},
        # Bipartite graph with tau = 2 so both False (0 < 2) and True (1 < 2)
        # previously bypassed supports/extract via cap < tau.
        "predation": [["A", "C"], ["B", "D"]],
        "capacity": 1,
    }
    valid_matching_cert = {"matching": [["A", "C"], ["B", "D"]]}
    # Confirm unmodified base_spec is genuinely certifiable before mutation.
    assert (
        supports_unsat_certificate(
            "pair_exclusion", base_spec, alcuin_deadlock_cert=alcuin_deadlock_cert
        )
        is True
    )
    assert verify_unsat_certificate(
        "pair_exclusion",
        base_spec,
        valid_matching_cert,
        alcuin_deadlock_cert=alcuin_deadlock_cert,
    ) == (True, None)

    bad_spec = copy.deepcopy(base_spec)
    if spec_override == "missing_capacity":
        bad_spec.pop("capacity")
    elif spec_override == "missing_objects":
        bad_spec.pop("objects")
    elif spec_override == "missing_escort":
        bad_spec.pop("escort")
    else:
        assert isinstance(spec_override, dict)
        bad_spec.update(spec_override)

    assert (
        supports_unsat_certificate(
            "pair_exclusion", bad_spec, alcuin_deadlock_cert=alcuin_deadlock_cert
        )
        is False
    )
    assert (
        extract_oracle_unsat_certificate(
            "pair_exclusion", bad_spec, alcuin_deadlock_cert=alcuin_deadlock_cert
        )
        is None
    )
    for cert in ({"matching": []}, valid_matching_cert, {}):
        ok, reason = verify_unsat_certificate(
            "pair_exclusion",
            bad_spec,
            cert,
            alcuin_deadlock_cert=alcuin_deadlock_cert,
        )
        assert ok is False
        if spec_override == {"predation": [["A", "B"], ["B", "C"], ["C", "A"]]}:
            # Non-bipartite graphs have undefined tau (supports/extract fail closed),
            # while the matching verifier rejects both empty and mismatched matchings.
            assert reason in {
                "missing_matching",
                "matching_too_small",
                "matching_edge_not_in_graph",
                "invalid_pair_exclusion_spec",
            }
        else:
            assert reason == "invalid_pair_exclusion_spec"

    if alcuin_deadlock_cert:
        alcuin_cert = extract_oracle_unsat_certificate(
            "pair_exclusion", _alcuin_k13_spec(), alcuin_deadlock_cert=True
        )
        assert alcuin_cert is not None
        assert verify_unsat_certificate(
            "pair_exclusion",
            bad_spec,
            alcuin_cert,
            alcuin_deadlock_cert=True,
        ) == (False, "invalid_alcuin_deadlock_spec")


@pytest.mark.parametrize("bad_spec", [None, "not-a-dict", ["objects"]])
@pytest.mark.parametrize("alcuin_deadlock_cert", [False, True])
def test_pair_exclusion_unsat_grading_rejects_non_dict_spec(
    bad_spec: Any,
    alcuin_deadlock_cert: bool,
) -> None:
    assert (
        supports_unsat_certificate(
            "pair_exclusion", bad_spec, alcuin_deadlock_cert=alcuin_deadlock_cert
        )
        is False
    )
    assert (
        extract_oracle_unsat_certificate(
            "pair_exclusion", bad_spec, alcuin_deadlock_cert=alcuin_deadlock_cert
        )
        is None
    )
    assert verify_unsat_certificate(
        "pair_exclusion",
        bad_spec,
        {"matching": []},
        alcuin_deadlock_cert=alcuin_deadlock_cert,
    ) == (False, "invalid_pair_exclusion_spec")
    assert verify_unsat_certificate(
        "pair_exclusion",
        bad_spec,
        {},
        alcuin_deadlock_cert=alcuin_deadlock_cert,
    ) == (False, "invalid_pair_exclusion_spec")


def test_pair_exclusion_unhashable_start_and_non_standard_sat_boundary_fail_closed() -> None:
    # 1. Genuinely Alcuin-deadlocked K_{1,3}: certifiable before mutating start["A"] = ["L"].
    k13_valid = _alcuin_k13_spec()
    assert supports_unsat_certificate(
        "pair_exclusion", k13_valid, alcuin_deadlock_cert=True
    ) is True
    valid_alcuin_cert = extract_oracle_unsat_certificate(
        "pair_exclusion", k13_valid, alcuin_deadlock_cert=True
    )
    assert valid_alcuin_cert is not None
    assert verify_unsat_certificate(
        "pair_exclusion", k13_valid, valid_alcuin_cert, alcuin_deadlock_cert=True
    ) == (True, None)

    k13_unhashable = copy.deepcopy(k13_valid)
    k13_unhashable["start"]["A"] = ["L"]
    assert supports_unsat_certificate(
        "pair_exclusion", k13_unhashable, alcuin_deadlock_cert=True
    ) is False
    assert (
        extract_oracle_unsat_certificate(
            "pair_exclusion", k13_unhashable, alcuin_deadlock_cert=True
        )
        is None
    )
    assert verify_unsat_certificate(
        "pair_exclusion", k13_unhashable, valid_alcuin_cert, alcuin_deadlock_cert=True
    ) == (False, "alcuin_deadlock_cert_not_applicable")

    # 2. Non-standard boundary where capacity < tau yet the puzzle is SAT (Farmer crosses alone).
    sat_non_std = {
        "theory": "pair_exclusion",
        "objects": ["Farmer", "A", "B", "C", "D"],
        "escort": "Farmer",
        "start": {"Farmer": "L", "A": "L", "B": "L", "C": "R", "D": "R"},
        "goal": {"Farmer": "R", "A": "L", "B": "L", "C": "R", "D": "R"},
        "predation": [["A", "C"], ["B", "D"]],
        "capacity": 1,
    }
    assert load_theory("pair_exclusion").solve(sat_non_std).sat is True
    assert supports_unsat_certificate("pair_exclusion", sat_non_std) is False
    assert extract_oracle_unsat_certificate("pair_exclusion", sat_non_std) is None
    assert verify_unsat_certificate(
        "pair_exclusion",
        sat_non_std,
        {"matching": [["A", "C"], ["B", "D"]]},
    ) == (False, "invalid_pair_exclusion_spec")


def test_pair_exclusion_negative_capacity_on_tau_zero_fails_closed() -> None:
    spec: dict[str, Any] = {
        "theory": "pair_exclusion",
        "objects": ["Farmer", "A"],
        "escort": "Farmer",
        "start": {"Farmer": "L", "A": "L"},
        "goal": {"Farmer": "R", "A": "R"},
        "predation": [],
        "capacity": -1,
    }
    assert supports_unsat_certificate("pair_exclusion", spec) is False
    assert extract_oracle_unsat_certificate("pair_exclusion", spec) is None
    assert verify_unsat_certificate("pair_exclusion", spec, {"matching": []}) == (
        False,
        "invalid_pair_exclusion_spec",
    )
