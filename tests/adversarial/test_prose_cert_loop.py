"""
P8.3 [prose-cert-loop] - Training data negative leakage (prose cert loop invariant).

CascadeResult.to_training_pair() must raise ValueError when certified=False or prose is None.
Unverified or failed prose must never be exported as training data.

P8.1, P8.2, P8.4, P8.5 [prose-cert-loop] (cascade escalation, fault isolation,
preview fidelity, greedy extraction) live in tests/prose/test_certify_prose_unit.py.

See docs/guides/code_audit_criteria.md P8 [prose-cert-loop].
"""

import pytest

from prose.certify_prose import CascadeResult, PhaseRecord

_SPEC = {
    "theory": "pair_exclusion",
    "objects": ["wolf", "goat", "cabbage"],
    "escort": "farmer",
}

_PARAMS = {
    "distribution_level": 2,
    "lexical_mask": "masked",
    "thematic_naming": True,
    "embedding": "naturalised",
}


# ===========================================================================
# P8.3 [prose-cert-loop]: Training data negative leakage
# ===========================================================================

def test_failed_cascade_result_raises_on_to_training_pair():
    failed = CascadeResult(
        certified=False,
        winning_mode=None,
        output_level=0,
        target_level=2,
        target_level_met=False,
        degraded=True,
        attempt_count=1,
        total_cascade_attempts=1,
        prose_params=_PARAMS,
        prose="Some prose that did not round-trip.",
        extracted_spec={"wrong": "graph"},
        cascade_log=[
            PhaseRecord(
                phase="template-L0",
                phase_attempt=1,
                gate_passed=False,
                gate_reason="capacity_mismatch",
                draft_sha256="0123456789abcdef",
                llm_call_count=1,
            )
        ],
        spec=_SPEC,
    )
    with pytest.raises(ValueError, match="requires a certified result"):
        failed.to_training_pair()


def test_none_prose_on_certified_result_also_raises():
    missing_prose = CascadeResult(
        certified=True,
        winning_mode="template",
        output_level=1,
        target_level=1,
        target_level_met=True,
        degraded=False,
        attempt_count=1,
        total_cascade_attempts=1,
        prose_params=_PARAMS,
        prose=None,
        extracted_spec=_SPEC,
        cascade_log=[],
        spec=_SPEC,
    )
    with pytest.raises(ValueError, match="requires a certified result"):
        missing_prose.to_training_pair()


def test_certified_result_exports_correct_training_pair():
    passing = CascadeResult(
        certified=True,
        winning_mode="template",
        output_level=2,
        target_level=2,
        target_level_met=True,
        degraded=False,
        attempt_count=1,
        total_cascade_attempts=1,
        prose_params=_PARAMS,
        prose="Certified narrative prose.",
        extracted_spec=_SPEC,
        cascade_log=[],
        spec=_SPEC,
    )
    pair = passing.to_training_pair()
    assert pair == {"level": 2, "spec": _SPEC, "prose": "Certified narrative prose."}


def test_semantic_repair_never_leaks_hints_into_extract_and_stops_on_undecidable():
    """Adversarial P8 [prose-cert-loop]: semantic repair diffs route ONLY to adapt(), never to extract()."""
    from unittest.mock import patch

    from prose.certify_prose import run_cascade

    spec_bvc = {
        "theory": "bipartite_vertex_cover",
        "vertices": ["v0", "v1", "v2"],
        "edges": [["v0", "v1"], ["v1", "v2"]],
        "k": 1,
    }
    wrong_extr = {
        "theory": "bipartite_vertex_cover",
        "vertices": ["v0", "v1", "v2"],
        "edges": [["v0", "v1"]],
        "k": 1,
    }
    adapt_prompts: list[str] = []
    extract_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def _fake_adapt(l0_prose: str, model: str, **kwargs):
        adapt_prompts.append(str(kwargs.get("repair_summary") or ""))
        return "Para one.\n\nPara two.\n\nPara three."

    def _fake_extract(prose: str, model: str, **kwargs):
        extract_calls.append(((prose, model), dict(kwargs)))
        return wrong_extr if len(extract_calls) == 1 else spec_bvc

    with patch("prose.certify_prose.adapt", side_effect=_fake_adapt), \
         patch("prose.certify_prose._run_pre_extract_invariants"), \
         patch("prose.certify_prose.prose_checks.check", return_value=[]), \
         patch("prose.certify_prose.prose_to_spec.extract", side_effect=_fake_extract):
        result = run_cascade(
            spec=spec_bvc,
            target_level=3,
            theory_name="bipartite_vertex_cover",
            theme_data={},
            extract_model="mock-extract",
            adapt_model="mock-adapt",
            max_adapt_attempts=2,
        )

    assert result.certified is True
    assert result.output_level == 3
    assert result.attempt_count == 2
    assert result.total_cascade_attempts == 4
    assert adapt_prompts[0] == ""
    assert "(v1 -- v2)" in adapt_prompts[1]
    assert extract_calls[1][0][0] == "Para one.\n\nPara two.\n\nPara three."
    assert set(extract_calls[1][1].keys()) == {"theory_name"}

    # equivalence_undecidable must stop adapt-L3 immediately after 1 attempt with zero retry
    with patch("prose.certify_prose.adapt", return_value="Para one.\n\nPara two.\n\nPara three.") as mock_adapt_u, \
         patch("prose.certify_prose._run_pre_extract_invariants"), \
         patch("prose.certify_prose.prose_checks.check", return_value=[]), \
         patch("prose.certify_prose.prose_to_spec.extract", return_value={"theory": "bipartite_vertex_cover"}), \
         patch("prose.certify_prose.equivalence_gate.check", side_effect=[(False, "equivalence_undecidable"), (True, None)]):
        undec_res = run_cascade(
            spec=spec_bvc,
            target_level=3,
            theory_name="bipartite_vertex_cover",
            theme_data={},
            extract_model="mock-extract",
            adapt_model="mock-adapt",
            max_adapt_attempts=2,
        )
    assert mock_adapt_u.call_count == 1
    assert undec_res.output_level == 2
    assert undec_res.cascade_log[0].gate_reason == "equivalence_undecidable"

    # Exhausted adapt attempts + failing floor -> certified=False -> to_training_pair() raises
    with patch("prose.certify_prose.adapt", return_value="Para one.\n\nPara two.\n\nPara three."), \
         patch("prose.certify_prose._run_pre_extract_invariants"), \
         patch("prose.certify_prose.prose_checks.check", return_value=[]), \
         patch("prose.certify_prose.prose_to_spec.extract", return_value=wrong_extr):
        fail_res = run_cascade(
            spec=spec_bvc,
            target_level=3,
            theory_name="bipartite_vertex_cover",
            theme_data={},
            extract_model="mock-extract",
            adapt_model="mock-adapt",
            max_adapt_attempts=2,
        )
    assert fail_res.certified is False
    with pytest.raises(ValueError, match="requires a certified result"):
        fail_res.to_training_pair()
