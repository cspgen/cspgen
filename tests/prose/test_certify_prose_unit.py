"""
P8.1, P8.2, P8.4, P8.5 [prose-cert-loop] - Template-First Cascade unit tests.

These tests use mock-based LLM interception to verify internal argument routing
and error isolation inside prose/.

P8.3 [prose-cert-loop] (training data negative leakage) lives in
tests/adversarial/test_prose_cert_loop.py.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from prose import equivalence_gate
from prose.certify_prose import (
    load_theme_data,
    main,
    run_adapt_phase,
    run_cascade,
    run_template_phase,
)

_SPEC = {
    "theory": "pair_exclusion",
    "objects": ["farmer", "wolf", "goat", "cabbage"],
    "escort": "farmer",
    "start": {"farmer": "L", "wolf": "L", "goat": "L", "cabbage": "L"},
    "goal": {"farmer": "R", "wolf": "R", "goat": "R", "cabbage": "R"},
    "predation": [["wolf", "goat"], ["goat", "cabbage"]],
    "capacity": 1,
}


def _mock_theory(leak_patterns=()):
    t = MagicMock()
    t.constraint_leak_patterns.return_value = list(leak_patterns)
    t.required_fields.return_value = frozenset({"objects", "escort", "predation", "capacity"})
    return t


# ===========================================================================
# P8.1 / P8.2 [prose-cert-loop]: Escalation & operational fault isolation
# ===========================================================================

def test_cascade_escalates_from_l3_adapt_to_l2_template_without_leaking_error():
    """Failed L3 adapt extract must escalate to template-L2; no error leaks to prompts."""
    with patch("prose.certify_prose.load_theory", return_value=_mock_theory()), \
         patch("prose.certify_prose.adapt", return_value="P1\n\nP2\n\nP3") as mock_adapt, \
         patch("prose.certify_prose._run_pre_extract_invariants"), \
         patch("prose.certify_prose.prose_checks.check", return_value=[]), \
         patch("prose.certify_prose.prose_to_spec.extract") as mock_extract, \
         patch("prose.certify_prose.equivalence_gate.check") as mock_gate:
        mock_extract.side_effect = [
            json.JSONDecodeError("Expecting value", "raw_llm_garbage", 0),
            {"extracted": "from_l2"},
        ]
        mock_gate.return_value = (True, None)

        result = run_cascade(
            spec=_SPEC,
            target_level=3,
            theory_name="pair_exclusion",
            theme_data={},
            extract_model="mock-extract",
            adapt_model="mock-adapt",
        )

    assert result.certified is True
    assert result.winning_mode == "template"
    assert result.output_level == 2
    assert result.degraded is True
    assert len(result.cascade_log) == 2
    assert result.cascade_log[0].phase == "adapt-L3"
    assert "JSONDecodeError" in (result.cascade_log[0].gate_reason or "")
    assert result.cascade_log[1].phase == "template-L2"
    mock_adapt.assert_called_once()


def test_adapt_operational_fault_never_reaches_extract():
    """TimeoutError in adapt() must fail adapt-L3 immediately without calling extract()."""
    cascade_log = []
    with patch("prose.certify_prose.adapt", side_effect=TimeoutError("gateway timed out")), \
         patch("prose.certify_prose.prose_to_spec.extract") as mock_extract:
        passed, adapted, extracted = run_adapt_phase(
            "l0 themed draft",
            _SPEC,
            "pair_exclusion",
            {},
            adapt_model="mock-adapt",
            extract_model="mock-extract",
            cascade_log=cascade_log,
        )

    assert passed is False
    assert adapted is None
    assert extracted is None
    mock_extract.assert_not_called()
    assert cascade_log[0].gate_reason == "adapt_error: TimeoutError: gateway timed out"


def test_template_phase_short_circuits_on_critical_prose_check():
    """CRITICAL prose_check must block extract() and record 0 LLM calls."""
    mock_finding = MagicMock(severity="CRITICAL", message="explicit rule leaked")
    cascade_log = []
    with patch("prose.certify_prose.load_theory", return_value=_mock_theory()), \
         patch("prose.certify_prose.prose_checks.check", return_value=[mock_finding]), \
         patch("prose.certify_prose.prose_to_spec.extract") as mock_extract:
        passed, extracted = run_template_phase(
            "bad prose",
            _SPEC,
            "pair_exclusion",
            "mock-extract",
            "template-L2",
            "0123456789abcdef",
            cascade_log,
        )

    assert passed is False
    assert extracted is None
    mock_extract.assert_not_called()
    assert cascade_log[0].llm_call_count == 0
    assert "prose_check" in (cascade_log[0].gate_reason or "")


# ===========================================================================
# P8.4 [prose-cert-loop]: Bypass preview fidelity (--no-gate via main())
# ===========================================================================

def test_no_gate_preview_uses_render_deterministic_for_l2(tmp_path, capsys):
    spec_file = tmp_path / "spec.json"
    spec_file.write_text(json.dumps(_SPEC), encoding="utf-8")

    rc = main([str(spec_file), "--no-gate", "--level", "2", "--theme", "river"])
    assert rc == 0
    out = capsys.readouterr().out.strip()
    assert "Eldrin" in out
    assert "Bram" in out


def test_no_gate_l3_forwards_adapt_model_temperature_and_theme(tmp_path, capsys):
    spec_file = tmp_path / "spec.json"
    spec_file.write_text(json.dumps(_SPEC), encoding="utf-8")

    with patch("prose.certify_prose.adapt", return_value="adapted l3 prose") as mock_adapt:
        rc = main([
            str(spec_file),
            "--no-gate",
            "--level", "3",
            "--adapt-model", "mock/adapt",
            "--adapt-temperature", "0.42",
            "--theme", "space_station",
        ])

    assert rc == 0
    assert capsys.readouterr().out.strip() == "adapted l3 prose"
    mock_adapt.assert_called_once()
    l0_draft = mock_adapt.call_args.args[0]
    assert "Solara" in l0_draft
    assert mock_adapt.call_args.kwargs.get("temperature") == 0.42


# ===========================================================================
# Greedy decoding - temperature=0.0 at provider boundary
# ===========================================================================

def test_extract_calls_completion_with_temperature_zero():
    """extract() must pass temperature=0.0 to litellm.completion."""
    from prose.prose_to_spec import extract

    mock_choice = MagicMock()
    mock_choice.message.content = '{"theory": "pair_exclusion"}'
    mock_resp = MagicMock()
    mock_resp.choices = [mock_choice]

    mock_theory = _mock_theory()
    mock_theory.extractor_schema.return_value = None
    mock_theory.required_fields.return_value = []

    with patch("prose.prose_to_spec.litellm.completion", return_value=mock_resp) as mock_completion, \
         patch("prose.prose_to_spec.load_theory", return_value=mock_theory), \
         patch("prose.prose_to_spec._load_prompt_template", return_value="Extract from: {prose}"):
        extract("A farmer wants to cross a river.", "mock-model", "pair_exclusion")

    assert mock_completion.called
    assert mock_completion.call_args.kwargs.get("temperature") == 0.0


# ===========================================================================
# Theme loading, CLI formats & tri-state equivalence_gate
# ===========================================================================

def test_load_theme_data_builds_deterministic_name_map():
    theme_data = load_theme_data("pair_exclusion", "river", _SPEC)
    assert theme_data["transport_noun"] == "Boat"
    assert theme_data["name_map"] == {
        "farmer": "Eldrin",
        "wolf": "Bram",
        "goat": "Aurelia",
        "cabbage": "Della",
    }


def test_cli_format_training_exits_1_when_uncertified(tmp_path, capsys):
    spec_file = tmp_path / "spec.json"
    spec_file.write_text(json.dumps(_SPEC), encoding="utf-8")

    with patch("prose.certify_prose.prose_checks.check", return_value=[]), \
         patch("prose.certify_prose.prose_to_spec.extract", return_value={"wrong": 1}), \
         patch("prose.certify_prose.equivalence_gate.check", return_value=(False, "mismatch")):
        rc = main([
            str(spec_file),
            "--level", "0",
            "--format", "training",
            "--extract-model", "mock-extract",
        ])

    assert rc == 1
    assert "FAILED" in capsys.readouterr().err


def test_equivalence_gate_propagates_undecidable_none():
    mock_theory = _mock_theory()
    mock_theory.required_fields.return_value = frozenset({"propositions"})
    mock_theory.equivalence_check.return_value = None

    passed, reason = equivalence_gate.check(
        mock_theory, {"propositions": ["a"]}, {"propositions": ["a"]}
    )
    assert passed is False
    assert reason == "equivalence_undecidable"
    mock_theory.diagnose.assert_not_called()


@pytest.mark.parametrize(
    "theory_name,spec,expected_keys",
    [
        (
            "pair_exclusion",
            {
                "objects": ["farmer", "fox", "goat"],
                "escort": "farmer",
            },
            {"farmer", "fox", "goat"},
        ),
        ("step_precedence", {"entities": ["S1", "S2", "S3"]}, {"S1", "S2", "S3"}),
        ("bipartite_vertex_cover", {"vertices": ["V1", "V2", "V3"]}, {"V1", "V2", "V3"}),
        (
            "bipartite_vertex_cover",
            {"left": ["L1", "L2"], "right": ["R1", "L2"]},
            {"L1", "L2", "R1"},
        ),
        ("step_precedence", {"tasks": ["T1", "T2"]}, {"T1", "T2"}),
        ("step_precedence", {"steps": ["P1", "P2"]}, {"P1", "P2"}),
        ("binary_clause_logic", {"propositions": ["P", "Q", "R"]}, {"P", "Q", "R"}),
        ("weighted_exclusion", {"items": ["I1", "I2"]}, {"I1", "I2"}),
    ],
)
def test_load_theme_data_generalizes_entity_keys_and_preserves_bijection(
    theory_name: str,
    spec: dict[str, object],
    expected_keys: set[str],
) -> None:
    td = load_theme_data(theory_name, "logistics", spec, strict=True)
    name_map = td["name_map"]
    assert set(name_map.keys()) == expected_keys
    assert len(set(name_map.values())) == len(name_map)


def test_load_theme_data_strict_bijection_disjointness_and_fallbacks(tmp_path) -> None:
    import prose.certify_prose as certify_mod

    spec_26 = {"entities": [f"E{i}" for i in range(26)]}
    first_td = load_theme_data("step_precedence", "logistics", {"entities": ["A", "B"]}, strict=True)
    used_first = set(first_td["name_map"].values())
    second_td = load_theme_data(
        "step_precedence",
        "logistics",
        spec_26,
        excluded_names=used_first,
        strict=True,
    )
    assert set(second_td["name_map"].keys()) == set(spec_26["entities"])
    assert len(set(second_td["name_map"].values())) == 26
    assert not (used_first & set(second_td["name_map"].values()))

    # Strict missing theme and path traversal checks
    with pytest.raises(ValueError, match="not found"):
        load_theme_data("step_precedence", "nonexistent_theme", {"entities": ["A"]}, strict=True)
    with pytest.raises(ValueError, match="Invalid theme"):
        load_theme_data("step_precedence", "../evil", {"entities": ["A"]}, strict=True)

    # Duplicate explicit name_map / duplicate pool must raise ValueError
    dup_dir = tmp_path / "step_precedence" / "themes"
    dup_dir.mkdir(parents=True)
    (dup_dir / "dup_map.json").write_text(
        json.dumps({"name_map": {"A": "Same", "B": "Same"}}),
        encoding="utf-8",
    )
    (dup_dir / "dup_pool.json").write_text(
        json.dumps({"entity_names": ["Dup", "Dup"]}),
        encoding="utf-8",
    )
    with patch.object(certify_mod, "_PROMPTS_DIR", tmp_path):
        with pytest.raises(ValueError, match="bijection"):
            load_theme_data("step_precedence", "dup_map", {"entities": ["A", "B"]}, strict=True)
        with pytest.raises(ValueError, match="unique"):
            load_theme_data("step_precedence", "dup_pool", {"entities": ["A", "B"]}, strict=True)


@pytest.mark.parametrize(
    "theory_name,spec",
    [
        ("pair_exclusion", _SPEC),
        (
            "bipartite_vertex_cover",
            {"theory": "bipartite_vertex_cover", "vertices": ["v0", "v1", "v2"], "edges": [["v0", "v1"], ["v1", "v2"]], "k": 1},
        ),
        (
            "weighted_exclusion",
            {"theory": "weighted_exclusion", "entities": ["e0", "e1", "e2"], "conflicts": [["e0", "e1"]], "weights": {"e0": 2, "e1": 1, "e2": 1}, "budget": 2},
        ),
        (
            "step_precedence",
            {"theory": "step_precedence", "entities": ["s0", "s1", "s2"], "dependencies": [["s0", "s1"], ["s1", "s2"]]},
        ),
        (
            "critical_path_scheduling",
            {"theory": "critical_path_scheduling", "entities": ["t0", "t1"], "dependencies": [["t0", "t1"]], "durations": {"t0": 2, "t1": 3}, "deadline": 5},
        ),
        (
            "parallel_workflow_cover",
            {"theory": "parallel_workflow_cover", "entities": ["w0", "w1", "w2"], "dependencies": [["w0", "w1"]], "workers": 2},
        ),
        (
            "binary_clause_logic",
            {
                "theory": "binary_clause_logic",
                "propositions": ["p0", "p1"],
                "clauses": [
                    {"type": "assertion", "lit": {"var": "p0", "negated": False}},
                    {"type": "implication", "ante": {"var": "p0", "negated": False}, "cons": {"var": "p1", "negated": False}},
                ],
            },
        ),
        (
            "temporal_clause_logic",
            {
                "theory": "temporal_clause_logic",
                "propositions": ["p0", "p1"],
                "horizon": 1,
                "clauses": [
                    {"type": "assertion", "lit": {"var": "p0", "negated": False, "step": 0}},
                    {"type": "disjunction", "literals": [{"var": "p0", "negated": True}, {"var": "p1", "negated": False}]},
                ],
            },
        ),
    ],
)
def test_themed_cascade_remaps_expected_spec_for_equivalence_gate(
    theory_name: str,
    spec: dict[str, object],
) -> None:
    from prose._spec_remap import remap_spec_entities

    theme_data = load_theme_data(theory_name, "logistics", dict(spec), strict=True)
    remapped_extr = remap_spec_entities(dict(spec), theme_data["name_map"])
    assert remapped_extr != spec

    with patch("prose.certify_prose.prose_to_spec.extract", return_value=remapped_extr):
        result = run_cascade(
            spec=dict(spec),
            target_level=2,
            theory_name=theory_name,
            theme_data=theme_data,
            extract_model="mock-extract",
        )

    assert result.certified is True
    assert result.winning_mode == "template"
    assert result.output_level == 2
    assert result.spec == spec

    # Hallucinated or unmapped entity name must fail equivalence_gate for exact-name theories
    if theory_name not in ("pair_exclusion", "binary_clause_logic"):
        cascade_log = []
        with patch("prose.certify_prose.prose_to_spec.extract", return_value=dict(spec)):
            passed, _ = run_template_phase(
                "themed prose",
                dict(spec),
                theory_name,
                "mock-extract",
                "template-L2",
                "0123456789abcdef",
                cascade_log,
                theme_data=theme_data,
                thematic_naming=True,
            )
        assert passed is False
        assert cascade_log[0].gate_reason is not None


def test_build_semantic_repair_summary_across_all_eight_theories() -> None:
    from prose.adapt_prompts import build_semantic_repair_summary

    assert (
        build_semantic_repair_summary(
            "binary_clause_logic", {"propositions": ["p0"]}, {"propositions": ["p0"]}, "equivalence_undecidable"
        )
        is None
    )
    pe_diff = build_semantic_repair_summary(
        "pair_exclusion",
        {"objects": ["E", "A", "B"], "escort": "E", "predation": [["A", "B"]], "capacity": 1},
        {"objects": ["E", "A"], "escort": "E", "predation": [], "capacity": 2},
        "capacity_mismatch",
    )
    assert pe_diff is not None and "Missing objects: B" in pe_diff and "(A -- B)" in pe_diff and "capacity mismatch" in pe_diff

    cps_diff = build_semantic_repair_summary(
        "critical_path_scheduling",
        {"entities": ["t0", "t1"], "dependencies": [["t0", "t1"]], "durations": {"t0": 2, "t1": 3}, "deadline": 5},
        {"entities": ["t0", "t1"], "dependencies": [], "durations": {"t0": 2, "t1": 4}, "deadline": 6},
        "deadline_mismatch",
    )
    assert cps_diff is not None and "(t0 -> t1)" in cps_diff and "durations mismatches" in cps_diff and "Scalar deadline mismatch" in cps_diff

    we_diff = build_semantic_repair_summary(
        "weighted_exclusion",
        {"entities": ["w0", "w1"], "conflicts": [["w0", "w1"]], "weights": {"w0": 3, "w1": 1}, "budget": 3},
        {"entities": ["w0", "w1"], "conflicts": [], "weights": {"w0": 2, "w1": 1}, "budget": 4},
        "budget_mismatch",
    )
    assert we_diff is not None and "(w0 -- w1)" in we_diff and "weights mismatches" in we_diff and "Scalar budget mismatch" in we_diff

    sp_diff = build_semantic_repair_summary(
        "step_precedence",
        {"entities": ["s0", "s1"], "dependencies": [["s0", "s1"]]},
        {"entities": ["s0", "s1"], "dependencies": []},
        "edge_mismatch",
    )
    assert sp_diff is not None and "(s0 -> s1)" in sp_diff

    pwc_diff = build_semantic_repair_summary(
        "parallel_workflow_cover",
        {"entities": ["a", "b"], "dependencies": [["a", "b"]], "workers": 2},
        {"entities": ["a", "b"], "dependencies": [], "workers": 1},
        "workers_mismatch",
    )
    assert pwc_diff is not None and "Scalar workers mismatch" in pwc_diff

    tcl_diff = build_semantic_repair_summary(
        "temporal_clause_logic",
        {"propositions": ["p0", "p1"], "horizon": 2, "clauses": [{"type": "assertion"}, {"type": "assertion"}]},
        {"propositions": ["p0"], "horizon": 1, "clauses": [{"type": "assertion"}]},
        "horizon_mismatch",
    )
    assert tcl_diff is not None and "Missing propositions: p1" in tcl_diff and "Scalar horizon mismatch" in tcl_diff and "Clause count mismatch" in tcl_diff


def test_operational_fault_never_triggers_semantic_repair_retry() -> None:
    from prose.prose_to_spec import TokenBudgetExhaustedError

    cascade_log = []
    with patch("prose.certify_prose.adapt", return_value="P1\n\nP2\n\nP3") as mock_adapt, \
         patch("prose.certify_prose._run_pre_extract_invariants"), \
         patch("prose.certify_prose.prose_checks.check", return_value=[]), \
         patch("prose.certify_prose.prose_to_spec.extract", side_effect=TokenBudgetExhaustedError("budget exhausted")):
        passed, adapted, extracted = run_adapt_phase(
            "l0 draft",
            _SPEC,
            "pair_exclusion",
            {},
            adapt_model="mock-adapt",
            extract_model="mock-extract",
            cascade_log=cascade_log,
            max_adapt_attempts=3,
        )
    assert passed is False
    assert adapted is None
    assert extracted is None
    assert mock_adapt.call_count == 1
    assert len(cascade_log) == 1
    assert "TokenBudgetExhaustedError" in (cascade_log[0].gate_reason or "")
