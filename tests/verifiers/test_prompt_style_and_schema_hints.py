"""Unit tests for prompt_style parity and UNSAT_CERT_SCHEMA_HINTS."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.eval.run_receiver_pilot import (
    load_canonical_suite,
    load_eval_item,
)
from scripts.eval.run_receiver_pilot import main as eval_pilot_main
from scripts.training.build_curriculum_dataset import build_curriculum_dataset
from theories.unsat_grading import (
    UNSAT_CERT_SCHEMA_HINTS,
    verify_unsat_certificate,
)
from verifiers.rlvr_reward import (
    DEFAULT_SYSTEM_PROMPT,
    PROMPT_STYLE_SYSTEM_PROMPTS,
    REASONING_JSON_SYSTEM_PROMPT,
    build_receiver_prompt,
    format_training_prompt,
    score_completion,
    to_rlvr_example,
    to_sft_chat_example,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MACRO_DAG_DIR = _REPO_ROOT / "generated" / "macro_dag"


def test_build_receiver_prompt_styles_single_and_macro_dag() -> None:
    single_item = load_canonical_suite(
        level=2, include_macro_dag=False, per_theory_pairs=1, theme="logistics"
    )[0]
    dag_item = load_eval_item(
        _MACRO_DAG_DIR / "linear_min_t12_t22a_unsat.json",
        level=2,
        bridge_mode="latent",
        theme="logistics",
    )

    for item in (single_item, dag_item):
        for req_cert in (False, True):
            diag_choices = (False,) if item.kind == "single_theory" else (False, True)
            for diag in diag_choices:
                json_prompt = build_receiver_prompt(
                    item,
                    diagnostic_trace=diag,
                    require_unsat_cert=req_cert,
                    prompt_style="json_only",
                )
                cot_prompt = build_receiver_prompt(
                    item,
                    diagnostic_trace=diag,
                    require_unsat_cert=req_cert,
                    prompt_style="reasoning_json",
                )
                assert "Return ONLY a single JSON object with keys" in json_prompt
                assert "Reason step by step, then output ONLY the final valid JSON object inside a ```json ... ``` code block with keys" in cot_prompt
                assert "Return ONLY a single JSON object" not in cot_prompt
                assert f"Problem:\n{item.prose}" in json_prompt
                assert f"Problem:\n{item.prose}" in cot_prompt

    with pytest.raises(ValueError, match="prompt_style"):
        build_receiver_prompt(single_item, prompt_style="invalid_style")


def test_format_training_prompt_cache_respects_prompt_style() -> None:
    item = load_canonical_suite(
        level=2, include_macro_dag=False, per_theory_pairs=1, theme="logistics"
    )[0]
    record_base = {
        "item_id": item.item_id,
        "kind": item.kind,
        "theory": item.theory,
        "level": item.level,
        "expected_sat": item.expected_sat,
        "spec": item.spec,
        "theme": item.theme,
        "prose": item.prose,
        "name_map": item.name_map,
        "require_unsat_cert": True,
    }
    json_cached = {
        **record_base,
        "prompt": build_receiver_prompt(item, require_unsat_cert=True, prompt_style="json_only"),
    }
    assert (
        format_training_prompt(
            json_cached, require_unsat_cert=True, prompt_style="json_only"
        )
        == json_cached["prompt"]
    )
    regenerated_cot = format_training_prompt(
        json_cached, require_unsat_cert=True, prompt_style="reasoning_json"
    )
    assert "Return ONLY a single JSON object" not in regenerated_cot
    assert "Reason step by step," in regenerated_cot

    cot_cached = {
        **record_base,
        "prompt": regenerated_cot,
    }
    assert (
        format_training_prompt(
            cot_cached, require_unsat_cert=True, prompt_style="reasoning_json"
        )
        == regenerated_cot
    )
    regenerated_json = format_training_prompt(
        cot_cached, require_unsat_cert=True, prompt_style="json_only"
    )
    assert "Return ONLY a single JSON object" in regenerated_json


def test_rlvr_and_sft_examples_reasoning_json_parity() -> None:
    assert PROMPT_STYLE_SYSTEM_PROMPTS["json_only"] == DEFAULT_SYSTEM_PROMPT
    assert PROMPT_STYLE_SYSTEM_PROMPTS["reasoning_json"] == REASONING_JSON_SYSTEM_PROMPT

    item = load_canonical_suite(
        level=2, include_macro_dag=False, per_theory_pairs=1, theme="logistics"
    )[0]
    rlvr_ex = to_rlvr_example(item, require_unsat_cert=True, prompt_style="reasoning_json")
    assert rlvr_ex["prompt"][0] == {"role": "system", "content": REASONING_JSON_SYSTEM_PROMPT}
    assert "Return ONLY a single JSON object" not in rlvr_ex["prompt"][1]["content"]
    assert "Reason step by step," in rlvr_ex["prompt"][1]["content"]
    assert (
        score_completion(
            rlvr_ex["ground_truth"],
            rlvr_ex["oracle_response"],
            require_unsat_cert=True,
            shaped=False,
        ).reward
        == 1.0
    )

    sft_ex = to_sft_chat_example(item, require_unsat_cert=True, prompt_style="reasoning_json")
    assert sft_ex["messages"][0] == {"role": "system", "content": REASONING_JSON_SYSTEM_PROMPT}
    assert sft_ex["messages"][1] == rlvr_ex["prompt"][1]


def test_weighted_exclusion_hint_and_verifier_compatibility() -> None:
    hint = UNSAT_CERT_SCHEMA_HINTS["weighted_exclusion"]
    assert hint.isascii()
    assert "edge_flows" in hint
    assert "matching" not in hint
    assert "3-element [u, v, flow]" in hint
    assert "total flow > budget" in hint
    assert '"cut_partition": ...' not in hint
    assert '"flow_dict": ...' not in hint

    spec = {
        "theory": "weighted_exclusion",
        "sat": False,
        "entities": ["a", "b"],
        "bipartition": [["a"], ["b"]],
        "conflicts": [["a", "b"]],
        "weights": {"a": 5, "b": 5},
        "budget": 4,
    }
    for cert in (
        {"edge_flows": [["a", "b", 5]]},
        {"matching": [["a", "b"]]},
        {"flow_dict": {"a": {"b": 5}}},
        {"cut_partition": [[], ["a", "b"]], "flow_dict": {"a": {"b": 5}}, "cut_weight": 5},
    ):
        ok, err = verify_unsat_certificate("weighted_exclusion", spec, cert)
        assert ok is True, f"cert {cert!r} failed: {err}"


def test_receiver_schema_hints_snake_case_anti_bare_list_and_cycle_clarity() -> None:
    from verifiers.rlvr_reward import _WITNESS_SCHEMA_HINTS

    for theory, hint in _WITNESS_SCHEMA_HINTS.items():
        assert hint.isascii(), f"non-ASCII witness hint for {theory}: {hint!r}"
        assert '"Order"' not in hint, f"legacy Order in hint for {theory}: {hint!r}"
        assert '"Model"' not in hint, f"legacy Model in hint for {theory}: {hint!r}"
        assert "JSON object" in hint, f"missing JSON object clarity for {theory}: {hint!r}"

    assert '"order"' in _WITNESS_SCHEMA_HINTS["step_precedence"]
    assert '"order"' in _WITNESS_SCHEMA_HINTS["critical_path_scheduling"]
    assert '"model"' in _WITNESS_SCHEMA_HINTS["binary_clause_logic"]
    assert '"model"' in _WITNESS_SCHEMA_HINTS["temporal_clause_logic"]
    for list_wrapped in (
        "step_precedence",
        "bipartite_vertex_cover",
        "weighted_exclusion",
        "parallel_workflow_cover",
    ):
        assert "not a bare list" in _WITNESS_SCHEMA_HINTS[list_wrapped]

    for theory, hint in UNSAT_CERT_SCHEMA_HINTS.items():
        assert hint.isascii(), f"non-ASCII UNSAT hint for {theory}: {hint!r}"
    for cycle_theory in (
        "step_precedence",
        "critical_path_scheduling",
        "parallel_workflow_cover",
    ):
        hint = UNSAT_CERT_SCHEMA_HINTS[cycle_theory]
        assert '["<task_k>", "<task_1>"]' in hint
        assert "closed directed cycle of >=2 dependency edges" in hint

    suite = load_canonical_suite(
        level=2, include_macro_dag=False, per_theory_pairs=1, theme="logistics"
    )
    for item in suite:
        for req_cert in (False, True):
            prompt = build_receiver_prompt(item, require_unsat_cert=req_cert)
            assert prompt.isascii()
            assert "NOT a bare JSON list" in prompt
            assert '"Order"' not in prompt
            assert '"Model"' not in prompt

    dag_item = load_eval_item(
        _MACRO_DAG_DIR / "linear_min_t12_t22a_unsat.json",
        level=2,
        bridge_mode="latent",
        theme="logistics",
    )
    for req_cert in (False, True):
        for diag in (False, True):
            dag_prompt = build_receiver_prompt(
                dag_item, diagnostic_trace=diag, require_unsat_cert=req_cert
            )
            assert dag_prompt.isascii()
            assert "NOT a bare JSON list" in dag_prompt
            assert '"Order"' not in dag_prompt
            assert '"Model"' not in dag_prompt


def test_build_curriculum_dataset_reasoning_json_no_contradiction(tmp_path: Path) -> None:
    out_dir = tmp_path / "rlvr_reasoning_json"
    build_curriculum_dataset(
        seed=42,
        pairs_per_theory=1,
        pairs_per_motif=0,
        theories=("weighted_exclusion", "step_precedence"),
        levels=(2,),
        bridge_modes=("latent",),
        export_format="rlvr",
        require_unsat_cert=True,
        prompt_style="reasoning_json",
        output_dir=out_dir,
    )
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["export_format"] == "rlvr"
    rows = [
        json.loads(line)
        for entry in manifest["shards"]
        for line in (out_dir / str(entry["filename"])).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 4
    for row in rows:
        assert row["prompt"][0]["content"] == REASONING_JSON_SYSTEM_PROMPT
        user_msg = row["prompt"][1]["content"]
        assert "Return ONLY a single JSON object" not in user_msg
        assert "Reason step by step," in user_msg
        assert (
            score_completion(
                row["ground_truth"],
                row["oracle_response"],
                require_unsat_cert=True,
                shaped=False,
            ).reward
            == 1.0
        )


def test_eval_pilot_dump_prompts_reasoning_json(tmp_path: Path) -> None:
    prompts_path = tmp_path / "prompts.json"
    rc = eval_pilot_main(
        [
            "--canonical-suite",
            "--per-theory-pairs",
            "1",
            "--no-macro-dag",
            "--level",
            "2",
            "--require-unsat-cert",
            "--prompt-style",
            "reasoning_json",
            "--dump-prompts",
            str(prompts_path),
        ]
    )
    assert rc == 0
    dumped = json.loads(prompts_path.read_text(encoding="utf-8"))
    assert len(dumped) == 16
    we_prompts = [e for e in dumped if e["theory"] == "weighted_exclusion"]
    assert len(we_prompts) == 2
    for entry in dumped:
        assert "Reason step by step" in entry["prompt"]
        assert "Return ONLY a single JSON object" not in entry["prompt"]
    for entry in we_prompts:
        assert UNSAT_CERT_SCHEMA_HINTS["weighted_exclusion"] in entry["prompt"]
        assert '"cut_partition": ...' not in entry["prompt"]
