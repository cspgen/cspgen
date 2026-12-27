"""Tests for verifiers.rlvr_reward: zero-LLM RLVR prompts, grading, shaping, and adapters."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from scripts.eval.run_receiver_pilot import load_canonical_suite, load_eval_item
from theories.base import load_theory
from verifiers.rlvr_reward import (
    DEFAULT_SYSTEM_PROMPT,
    EvalItem,
    RewardResult,
    build_oracle_response,
    build_receiver_prompt,
    classify_macro_dag_motif,
    format_training_prompt,
    score_completion,
    to_rlvr_example,
    to_sft_chat_example,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MACRO_DAG_DIR = _REPO_ROOT / "generated" / "macro_dag"

_ALL_EIGHT_THEORIES: frozenset[str] = frozenset(
    {
        "pair_exclusion",
        "bipartite_vertex_cover",
        "weighted_exclusion",
        "step_precedence",
        "critical_path_scheduling",
        "parallel_workflow_cover",
        "binary_clause_logic",
        "temporal_clause_logic",
    }
)

_ALL_NINE_MOTIFS: tuple[str, ...] = (
    "linear_2",
    "chain_deep",
    "fan_out",
    "parallel_chains",
    "fan_in",
    "diamond",
    "skip",
    "n_shape",
    "hourglass",
)


def _motif_macro_dag_paths() -> list[tuple[str, bool, Path]]:
    """Select one SAT and one UNSAT MacroDAG file per topology motif."""
    selected: dict[tuple[str, bool], Path] = {}
    for path in sorted(_MACRO_DAG_DIR.glob("*.json")):
        spec = json.loads(path.read_text(encoding="utf-8"))
        motif = classify_macro_dag_motif(spec)
        is_sat = bool(spec["sat"])
        if motif in _ALL_NINE_MOTIFS and (motif, is_sat) not in selected:
            selected[(motif, is_sat)] = path
    missing = [
        (motif, is_sat)
        for motif in _ALL_NINE_MOTIFS
        for is_sat in (True, False)
        if (motif, is_sat) not in selected
    ]
    assert not missing, f"Missing MacroDAG motif fixtures: {missing}"
    return [
        (motif, is_sat, selected[(motif, is_sat)])
        for motif in _ALL_NINE_MOTIFS
        for is_sat in (True, False)
    ]


def _training_record_from_item(
    item: EvalItem,
    *,
    bridge_mode: str | None = None,
    include_prose: bool = True,
    include_name_maps: bool = False,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "schema_version": "1",
        "record_id": item.item_id,
        "kind": item.kind,
        "theory": item.theory,
        "motif": item.motif,
        "sat": item.expected_sat,
        "level": item.level,
        "theme": item.theme,
        "bridge_mode": bridge_mode,
        "spec": copy.deepcopy(item.spec),
    }
    if include_prose:
        record["prose"] = item.prose
    if include_name_maps:
        if item.kind == "macro_dag":
            record["unit_name_maps"] = copy.deepcopy(item.unit_name_maps)
        else:
            record["name_map"] = copy.deepcopy(item.name_map)
    return record


def _assert_oracle_passes_both_modes(
    record: dict[str, Any] | EvalItem,
    oracle_json: str,
    *,
    is_macro_dag: bool,
    require_unsat_cert: bool = True,
) -> None:
    for shaped in (False, True):
        res = score_completion(
            record,
            oracle_json,
            require_unsat_cert=require_unsat_cert,
            shaped=shaped,
        )
        assert isinstance(res, RewardResult)
        assert res.reward == 1.0
        assert res.passed is True
        assert res.format_ok is True
        assert res.sat_ok is True
        assert res.witness_ok is True
        assert res.reason is None
        if is_macro_dag:
            assert res.unit_pass_fraction == 1.0
        else:
            assert res.unit_pass_fraction is None
        assert res.components == {"format": 0.1, "sat": 0.2, "proof": 0.7}


@pytest.mark.parametrize("level,theme", [(0, None), (2, "logistics")])
def test_oracle_round_trip_all_eight_single_theories(
    level: int,
    theme: str | None,
) -> None:
    suite = load_canonical_suite(
        level=level,
        include_macro_dag=False,
        per_theory_pairs=1,
        theme=theme,
    )
    assert len(suite) == 16
    assert {item.theory for item in suite} == _ALL_EIGHT_THEORIES

    for item in suite:
        oracle_json = build_oracle_response(item, require_unsat_cert=True)
        _assert_oracle_passes_both_modes(item, oracle_json, is_macro_dag=False)

        raw_record = _training_record_from_item(
            item, include_prose=True, include_name_maps=False
        )
        snapshot = copy.deepcopy(raw_record)
        _assert_oracle_passes_both_modes(raw_record, oracle_json, is_macro_dag=False)
        assert raw_record == snapshot

        minimal_record = _training_record_from_item(
            item, include_prose=False, include_name_maps=False
        )
        minimal_snapshot = copy.deepcopy(minimal_record)
        prompt = format_training_prompt(minimal_record, require_unsat_cert=True)
        assert prompt == build_receiver_prompt(item, require_unsat_cert=True)
        _assert_oracle_passes_both_modes(minimal_record, oracle_json, is_macro_dag=False)
        assert minimal_record == minimal_snapshot


@pytest.mark.parametrize("bridge_mode", ["explicit", "latent"])
@pytest.mark.parametrize("level,theme", [(0, None), (2, "logistics")])
def test_oracle_round_trip_all_nine_macro_dag_motifs(
    bridge_mode: str,
    level: int,
    theme: str | None,
) -> None:
    motif_cases = _motif_macro_dag_paths()
    assert len(motif_cases) == 18

    for motif, expected_sat, path in motif_cases:
        item = load_eval_item(path, level=level, bridge_mode=bridge_mode, theme=theme)
        assert item.motif == motif
        assert item.expected_sat is expected_sat

        oracle_json = build_oracle_response(item, require_unsat_cert=True)
        _assert_oracle_passes_both_modes(item, oracle_json, is_macro_dag=True)

        raw_record = _training_record_from_item(
            item,
            bridge_mode=bridge_mode,
            include_prose=True,
            include_name_maps=False,
        )
        snapshot = copy.deepcopy(raw_record)
        _assert_oracle_passes_both_modes(raw_record, oracle_json, is_macro_dag=True)
        assert raw_record == snapshot

        no_prose_record = _training_record_from_item(
            item,
            bridge_mode=bridge_mode,
            include_prose=False,
            include_name_maps=False,
        )
        prompt = format_training_prompt(no_prose_record, require_unsat_cert=True)
        assert prompt == build_receiver_prompt(item, require_unsat_cert=True)


def test_format_training_prompt_cache_compatibility_and_l0_themed() -> None:
    suite = load_canonical_suite(
        level=0,
        include_macro_dag=False,
        per_theory_pairs=1,
        theme="logistics",
    )
    themed_l0_item = suite[0]
    assert themed_l0_item.name_map
    oracle_json = build_oracle_response(themed_l0_item, require_unsat_cert=True)
    record_l0_themed = _training_record_from_item(
        themed_l0_item, include_prose=False, include_name_maps=False
    )
    prompt_l0 = format_training_prompt(record_l0_themed, require_unsat_cert=True)
    assert prompt_l0 == build_receiver_prompt(themed_l0_item, require_unsat_cert=True)
    assert score_completion(record_l0_themed, oracle_json, require_unsat_cert=True).reward == 1.0

    # Cached prompt reused only when compatible
    dag_item = load_eval_item(
        _MACRO_DAG_DIR / "linear_min_t12_t22a_sat.json",
        level=0,
        bridge_mode="latent",
    )
    cert_prompt = build_receiver_prompt(
        dag_item, require_unsat_cert=True, diagnostic_trace=False
    )
    no_cert_prompt = build_receiver_prompt(
        dag_item, require_unsat_cert=False, diagnostic_trace=False
    )
    diag_prompt = build_receiver_prompt(
        dag_item, require_unsat_cert=True, diagnostic_trace=True
    )

    rec_with_stale_flag = {
        **_training_record_from_item(dag_item, bridge_mode="latent"),
        "prompt": no_cert_prompt,
        "require_unsat_cert": False,
    }
    assert format_training_prompt(rec_with_stale_flag, require_unsat_cert=True) == cert_prompt

    # Even without explicit bool flag, marker mismatch prevents stale reuse
    rec_with_marker_mismatch = {
        **_training_record_from_item(dag_item, bridge_mode="latent"),
        "prompt": no_cert_prompt,
    }
    assert format_training_prompt(rec_with_marker_mismatch, require_unsat_cert=True) == cert_prompt

    rec_with_diag_mismatch = {
        **_training_record_from_item(dag_item, bridge_mode="latent"),
        "prompt": diag_prompt,
    }
    assert (
        format_training_prompt(
            rec_with_diag_mismatch, require_unsat_cert=True, diagnostic_trace=False
        )
        == cert_prompt
    )
    assert (
        format_training_prompt(
            rec_with_diag_mismatch, require_unsat_cert=True, diagnostic_trace=True
        )
        == diag_prompt
    )

    sentinel_prompt = (
        'Solve cached.\n"unsat_certificate": ... if sat is false\n'
        f"Problem:\n{dag_item.prose}"
    )
    rec_compatible = {
        **_training_record_from_item(dag_item, bridge_mode="latent"),
        "prompt": sentinel_prompt,
        "require_unsat_cert": True,
        "diagnostic_trace": False,
    }
    assert (
        format_training_prompt(
            rec_compatible, require_unsat_cert=True, diagnostic_trace=False
        )
        == sentinel_prompt
    )


def test_anti_gaming_single_theory_and_format_failures() -> None:
    single_suite = load_canonical_suite(
        level=2,
        include_macro_dag=False,
        per_theory_pairs=1,
        theme="logistics",
    )
    unsat_bipartite = next(
        it for it in single_suite if it.theory == "bipartite_vertex_cover" and not it.expected_sat
    )
    sat_step = next(
        it for it in single_suite if it.theory == "step_precedence" and it.expected_sat
    )

    # Bare {"sat": false, "witness": null} missing unsat_certificate key -> format_ok=False
    missing_cert_key = json.dumps({"sat": False, "witness": None})
    r_bin = score_completion(unsat_bipartite, missing_cert_key, require_unsat_cert=True, shaped=False)
    r_shp = score_completion(unsat_bipartite, missing_cert_key, require_unsat_cert=True, shaped=True)
    assert r_bin.reward == 0.0
    assert r_shp.reward == 0.0
    assert r_shp.format_ok is False
    assert r_shp.sat_ok is False

    # Bare {"sat": false, "witness": null, "unsat_certificate": null} -> shaped <= 0.30
    null_cert = json.dumps({"sat": False, "witness": None, "unsat_certificate": None})
    r_null_bin = score_completion(unsat_bipartite, null_cert, require_unsat_cert=True, shaped=False)
    r_null_shp = score_completion(unsat_bipartite, null_cert, require_unsat_cert=True, shaped=True)
    assert r_null_bin.reward == 0.0
    assert r_null_shp.reward == pytest.approx(0.30)
    assert r_null_shp.reward <= 0.30
    assert r_null_shp.format_ok is True
    assert r_null_shp.sat_ok is True
    assert r_null_shp.witness_ok is False
    assert r_null_shp.unsat_cert_status == "failed"

    # Malformed JSON and invalid sat flag
    for bad in ("not json", "", '{"sat": "yes", "witness": null}', '{"sat": true}'):
        res = score_completion(sat_step, bad, require_unsat_cert=True, shaped=True)
        assert res.reward == 0.0
        assert res.format_ok is False
        assert res.sat_ok is False
        assert res.witness_ok is False

    # SAT mismatch
    sat_mismatch = score_completion(
        sat_step,
        json.dumps({"sat": False, "witness": None, "unsat_certificate": None}),
        require_unsat_cert=True,
        shaped=True,
    )
    assert sat_mismatch.format_ok is True
    assert sat_mismatch.sat_ok is False
    assert sat_mismatch.reward == pytest.approx(0.10)

    # Corrupted themed entity name
    oracle_step = json.loads(build_oracle_response(sat_step, require_unsat_cert=True))
    corrupted_order = list(oracle_step["witness"]["order"])
    corrupted_order[0] = "UnknownEntityXYZ"
    oracle_step["witness"]["order"] = corrupted_order
    corrupted_res = score_completion(sat_step, json.dumps(oracle_step), require_unsat_cert=True, shaped=True)
    assert corrupted_res.passed is False
    assert corrupted_res.reason == "unknown_themed_entity"
    assert corrupted_res.reward == pytest.approx(0.30)

    # Single-theory out_of_scope pair_exclusion (Alcuin deadlock capacity >= tau)
    alcuin_item = EvalItem(
        item_id="alcuin_single_unsat",
        kind="single_theory",
        theory="pair_exclusion",
        level=0,
        prose="",
        spec={
            "theory": "pair_exclusion",
            "objects": ["Farmer", "A", "B", "C", "D"],
            "escort": "Farmer",
            "start": {"Farmer": "L", "A": "L", "B": "L", "C": "L", "D": "L"},
            "goal": {"Farmer": "R", "A": "R", "B": "R", "C": "R", "D": "R"},
            "predation": [["A", "B"], ["A", "C"], ["A", "D"]],
            "capacity": 1,
        },
        expected_sat=False,
    )
    oos_ok = score_completion(
        alcuin_item,
        json.dumps({"sat": False, "witness": None, "unsat_certificate": None}),
        require_unsat_cert=True,
        shaped=True,
    )
    assert oos_ok.passed is True
    assert oos_ok.unsat_cert_status == "out_of_scope"
    assert oos_ok.reward == 1.0

    # Omitted top-level keys must fail format_ok even on out_of_scope / require_unsat_cert=False
    for missing_keys_payload in ('{"sat": false, "witness": null}', '{"sat": false}'):
        oos_bad_bin = score_completion(
            alcuin_item, missing_keys_payload, require_unsat_cert=True, shaped=False
        )
        oos_bad_shp = score_completion(
            alcuin_item, missing_keys_payload, require_unsat_cert=True, shaped=True
        )
        assert oos_bad_bin.passed is False
        assert oos_bad_bin.format_ok is False
        assert oos_bad_bin.reward == 0.0
        assert oos_bad_shp.reward == 0.0


def test_anti_gaming_and_partial_credit_macro_dag_sat_and_unsat() -> None:
    # 1. Partial MacroDAG SAT credit
    sat_dag = load_eval_item(_MACRO_DAG_DIR / "fan_in_t11_t21_t22a_sat.json", level=0)
    oracle_sat = json.loads(build_oracle_response(sat_dag, require_unsat_cert=True))
    # Corrupt one of 3 units
    broken_sat = copy.deepcopy(oracle_sat)
    broken_sat["unit_witnesses"][sat_dag.unit_order[-1]] = {"Order": []}
    part_bin = score_completion(sat_dag, json.dumps(broken_sat), require_unsat_cert=True, shaped=False)
    part_shp = score_completion(sat_dag, json.dumps(broken_sat), require_unsat_cert=True, shaped=True)
    assert part_bin.reward == 0.0
    assert part_shp.unit_pass_fraction == pytest.approx(2.0 / 3.0)
    assert 0.30 < part_shp.reward < 1.0
    assert part_shp.components["proof"] == pytest.approx(0.70 * (2.0 / 3.0), abs=1e-6)

    # 2. MacroDAG UNSAT anti-gaming and partial credit (verified cert, 2 upstream SAT units)
    unsat_dag = load_eval_item(_MACRO_DAG_DIR / "fan_in_t11_t21_t22a_unsat.json", level=0)
    oracle_unsat = json.loads(build_oracle_response(unsat_dag, require_unsat_cert=True))
    unsat_uid = oracle_unsat["unsat_unit"]

    # Wrong unsat_unit -> shaped <= 0.30
    wrong_unit = copy.deepcopy(oracle_unsat)
    wrong_unit["unsat_unit"] = unsat_dag.unit_order[0]
    wrong_res = score_completion(unsat_dag, json.dumps(wrong_unit), require_unsat_cert=True, shaped=True)
    assert wrong_res.reason == "wrong_unsat_unit"
    assert wrong_res.unit_pass_fraction == 0.0
    assert wrong_res.reward <= 0.30

    # Invalid cert + valid upstream -> shaped <= 0.30
    bad_cert = copy.deepcopy(oracle_unsat)
    bad_cert["unsat_certificate"] = {"critical_path": ["nonexistent"]}
    bad_cert_res = score_completion(unsat_dag, json.dumps(bad_cert), require_unsat_cert=True, shaped=True)
    assert (bad_cert_res.reason or "").startswith("unit_unsat_cert_failed:")
    assert bad_cert_res.unit_pass_fraction == 0.0
    assert bad_cert_res.reward <= 0.30

    # Valid verified cert + 0 upstream witnesses -> (1 + 0)/(1 + 2) = 1/3 -> 0.30 < shaped < 1.0
    zero_up = copy.deepcopy(oracle_unsat)
    zero_up["unit_witnesses"] = None
    zero_up_bin = score_completion(unsat_dag, json.dumps(zero_up), require_unsat_cert=True, shaped=False)
    zero_up_shp = score_completion(unsat_dag, json.dumps(zero_up), require_unsat_cert=True, shaped=True)
    assert zero_up_bin.reward == 0.0
    assert zero_up_shp.unit_pass_fraction == pytest.approx(1.0 / 3.0)
    assert 0.30 < zero_up_shp.reward < 1.0

    # Valid verified cert + 1 of 2 upstream witnesses -> (1 + 1)/(1 + 2) = 2/3
    one_up = copy.deepcopy(oracle_unsat)
    first_up_uid = next(iter(one_up["unit_witnesses"]))
    one_up["unit_witnesses"][first_up_uid] = {"bad": []}
    one_up_shp = score_completion(unsat_dag, json.dumps(one_up), require_unsat_cert=True, shaped=True)
    assert one_up_shp.unit_pass_fraction == pytest.approx(2.0 / 3.0)
    assert 0.30 < one_up_shp.reward < 1.0

    # Unexpected witness on UNSAT unit itself caps fraction strictly < 1.0
    extra_unsat_wit = copy.deepcopy(oracle_unsat)
    extra_unsat_wit["unit_witnesses"][unsat_uid] = {"Order": []}
    extra_shp = score_completion(unsat_dag, json.dumps(extra_unsat_wit), require_unsat_cert=True, shaped=True)
    assert extra_shp.passed is False
    assert extra_shp.unit_pass_fraction == pytest.approx(2.0 / 3.0)
    assert extra_shp.reward < 1.0

    # 3. Out-of-scope pair_exclusion UNSAT unit in MacroDAG (bare null guess must score <= 0.30)
    alcuin_spec = {
        "theory": "pair_exclusion",
        "objects": ["Farmer", "A", "B", "C", "D"],
        "escort": "Farmer",
        "start": {"Farmer": "L", "A": "L", "B": "L", "C": "L", "D": "L"},
        "goal": {"Farmer": "R", "A": "R", "B": "R", "C": "R", "D": "R"},
        "predation": [["A", "B"], ["A", "C"], ["A", "D"]],
        "capacity": 1,
    }
    base_dag_spec = copy.deepcopy(
        json.loads((_MACRO_DAG_DIR / "antichain_t22b_t12_unsat.json").read_text(encoding="utf-8"))
    )
    base_dag_spec["unit_specs"]["u2:T1.2"] = alcuin_spec
    alcuin_dag = EvalItem(
        item_id="alcuin_macro_dag_unsat",
        kind="macro_dag",
        theory="macro_dag",
        level=0,
        prose="",
        spec=base_dag_spec,
        expected_sat=False,
        unit_theories={"u1:T2.2b": "parallel_workflow_cover", "u2:T1.2": "pair_exclusion"},
        unit_order=["u1:T2.2b", "u2:T1.2"],
    )
    bare_out_of_scope = json.dumps(
        {
            "sat": False,
            "unit_witnesses": None,
            "unsat_unit": "u2:T1.2",
            "unsat_certificate": None,
        }
    )
    oos_bin = score_completion(alcuin_dag, bare_out_of_scope, require_unsat_cert=True, shaped=False)
    oos_shp = score_completion(alcuin_dag, bare_out_of_scope, require_unsat_cert=True, shaped=True)
    assert oos_bin.reward == 0.0
    assert oos_shp.unit_pass_fraction == 0.0
    assert oos_shp.reward == pytest.approx(0.30)
    assert oos_shp.reward <= 0.30

    # With valid upstream SAT witness, out-of-scope MacroDAG UNSAT passes with 1.0
    u1_model = load_theory("parallel_workflow_cover").solve(base_dag_spec["unit_specs"]["u1:T2.2b"]).model
    full_oos = json.dumps(
        {
            "sat": False,
            "unit_witnesses": {"u1:T2.2b": u1_model},
            "unsat_unit": "u2:T1.2",
            "unsat_certificate": None,
        }
    )
    full_oos_res = score_completion(alcuin_dag, full_oos, require_unsat_cert=True, shaped=True)
    assert full_oos_res.passed is True
    assert full_oos_res.unsat_cert_status == "out_of_scope"
    assert full_oos_res.reward == 1.0

    # 4. Negative-scale MacroDAG UNSAT (required_upstream_sat_units is empty: n_req == 0)
    neg_unsat_dag = load_eval_item(_MACRO_DAG_DIR / "budget_t12_t22a_unsat.json", level=0)
    neg_oracle = json.loads(build_oracle_response(neg_unsat_dag, require_unsat_cert=True))
    assert neg_oracle["unit_witnesses"] == {}
    neg_unsat_uid = neg_oracle["unsat_unit"]

    neg_extra = copy.deepcopy(neg_oracle)
    neg_extra["unit_witnesses"][neg_unsat_uid] = {"Order": []}
    neg_extra_res = score_completion(
        neg_unsat_dag, json.dumps(neg_extra), require_unsat_cert=True, shaped=True
    )
    assert neg_extra_res.passed is False
    assert neg_extra_res.unit_pass_fraction == 0.0
    assert neg_extra_res.reward <= 0.30

    neg_bad_wit_type = copy.deepcopy(neg_oracle)
    neg_bad_wit_type["unit_witnesses"] = ["bad"]
    neg_bad_res = score_completion(
        neg_unsat_dag, json.dumps(neg_bad_wit_type), require_unsat_cert=True, shaped=True
    )
    assert neg_bad_res.passed is False
    assert neg_bad_res.unit_pass_fraction == 0.0
    assert neg_bad_res.reward <= 0.30

    # Invalid record unit_order permutation must raise ValueError cleanly
    bad_order_rec = _training_record_from_item(neg_unsat_dag)
    bad_order_rec["unit_order"] = ["u1:wrong"]
    with pytest.raises(ValueError, match="unit_order"):
        score_completion(bad_order_rec, json.dumps(neg_oracle), require_unsat_cert=True)


def test_framework_adapters_rlvr_and_sft_pure_ascii() -> None:
    single_item = load_canonical_suite(
        level=2, include_macro_dag=False, per_theory_pairs=1, theme="logistics"
    )[0]
    dag_item = load_eval_item(
        _MACRO_DAG_DIR / "linear_min_t12_t22a_unsat.json",
        level=2,
        bridge_mode="latent",
        theme="logistics",
    )

    for source in (single_item, _training_record_from_item(dag_item, bridge_mode="latent")):
        rlvr_ex = to_rlvr_example(source, require_unsat_cert=True)
        rlvr_json = json.dumps(rlvr_ex, ensure_ascii=True, allow_nan=False)
        assert rlvr_json.isascii()
        assert rlvr_ex["prompt"][0] == {"role": "system", "content": DEFAULT_SYSTEM_PROMPT}
        assert rlvr_ex["prompt"][1]["role"] == "user"
        assert (
            score_completion(
                rlvr_ex["ground_truth"],
                rlvr_ex["oracle_response"],
                require_unsat_cert=True,
                shaped=False,
            ).reward
            == 1.0
        )
        assert (
            score_completion(
                rlvr_ex["ground_truth"],
                rlvr_ex["oracle_response"],
                require_unsat_cert=True,
                shaped=True,
            ).reward
            == 1.0
        )

        sft_ex = to_sft_chat_example(source, require_unsat_cert=True)
        sft_json = json.dumps(sft_ex, ensure_ascii=True, allow_nan=False)
        assert sft_json.isascii()
        assert [m["role"] for m in sft_ex["messages"]] == ["system", "user", "assistant"]
        assert sft_ex["messages"][0] == rlvr_ex["prompt"][0]
        assert sft_ex["messages"][1] == rlvr_ex["prompt"][1]
        assert (
            score_completion(
                rlvr_ex["ground_truth"],
                sft_ex["messages"][2]["content"],
                require_unsat_cert=True,
                shaped=False,
            ).reward
            == 1.0
        )


def test_parse_fallback_and_require_unsat_cert_false() -> None:
    single_suite = load_canonical_suite(level=0, include_macro_dag=False, per_theory_pairs=1)
    sat_step = next(
        it for it in single_suite if it.theory == "step_precedence" and it.expected_sat
    )
    unsat_step = next(
        it for it in single_suite if it.theory == "step_precedence" and not it.expected_sat
    )
    oracle_sat = build_oracle_response(sat_step, require_unsat_cert=False)

    fenced = f"Here is the draft:\n```json\n{{\"sat\": false}}\n```\nFinal:\n```json\n{oracle_sat}\n```"
    assert score_completion(sat_step, fenced, require_unsat_cert=False).reward == 1.0

    brace_wrapped = f"Thinking... ignored {{not json}} then result: {oracle_sat}\n  "
    assert score_completion(sat_step, brace_wrapped, require_unsat_cert=False).reward == 1.0

    trailing_text = f"Thinking... ignored {{not json}} then result: {oracle_sat} done."
    trailing_res = score_completion(sat_step, trailing_text, require_unsat_cert=False)
    assert trailing_res.reward == 0.0 and trailing_res.reason == "parse_error"

    bare_unsat = '{"sat": false, "witness": null}'
    assert score_completion(unsat_step, bare_unsat, require_unsat_cert=False).reward == 1.0
    assert score_completion(unsat_step, bare_unsat, require_unsat_cert=True).reward == 0.0


def test_zero_litellm_import_hygiene_subprocess() -> None:
    single_item = load_canonical_suite(level=0, include_macro_dag=False, per_theory_pairs=1)[0]
    oracle_json = build_oracle_response(single_item, require_unsat_cert=True)
    record = _training_record_from_item(single_item, include_prose=True, include_name_maps=True)

    themed_item = load_canonical_suite(
        level=2, include_macro_dag=False, per_theory_pairs=1, theme="logistics"
    )[0]
    themed_oracle = build_oracle_response(themed_item, require_unsat_cert=True)
    themed_record = _training_record_from_item(
        themed_item, include_prose=True, include_name_maps=True
    )

    script = (
        "import json, sys\n"
        "import verifiers.rlvr_reward as r\n"
        "for mod in ('litellm', 'dotenv', 'prose.prose_to_spec', 'prose.certify_prose', 'prose.macro_dag_render'):\n"
        "    assert mod not in sys.modules, f'unexpected import: {mod}'\n"
        f"rec = json.loads({json.dumps(json.dumps(record))})\n"
        f"comp = {json.dumps(oracle_json)}\n"
        f"trec = json.loads({json.dumps(json.dumps(themed_record))})\n"
        f"tcomp = {json.dumps(themed_oracle)}\n"
        "prompt = r.format_training_prompt(rec, require_unsat_cert=True)\n"
        "res = r.score_completion(rec, comp, require_unsat_cert=True, shaped=True)\n"
        "assert res.reward == 1.0 and prompt\n"
        "tprompt = r.format_training_prompt(trec, require_unsat_cert=True)\n"
        "tres = r.score_completion(trec, tcomp, require_unsat_cert=True, shaped=True)\n"
        "assert tres.reward == 1.0 and tprompt\n"
        "assert 'litellm' not in sys.modules\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"


def test_concurrent_thread_pool_scoring_deterministic() -> None:
    single_items = load_canonical_suite(
        level=2, include_macro_dag=False, per_theory_pairs=1, theme="logistics"
    )
    dag_items = [
        load_eval_item(path, level=2, bridge_mode="latent", theme="logistics")
        for _, _, path in _motif_macro_dag_paths()[:6]
    ]
    all_items = list(single_items) + dag_items

    cases: list[tuple[EvalItem, str, bool]] = []
    for idx, item in enumerate(all_items):
        oracle = build_oracle_response(item, require_unsat_cert=True)
        cases.append((item, oracle, True))
        bad = '{"sat": false, "witness": null, "unsat_certificate": null}' if item.kind == "single_theory" else '{"sat": false, "unit_witnesses": null, "unsat_unit": null, "unsat_certificate": null}'
        cases.append((item, bad if idx % 2 == 0 else "invalid json", idx % 2 == 1))

    assert len(cases) >= 32

    sequential = [
        score_completion(item, text, require_unsat_cert=True, shaped=shaped)
        for item, text, shaped in cases
    ]

    with ThreadPoolExecutor(max_workers=8) as pool:
        concurrent = list(
            pool.map(
                lambda c: score_completion(c[0], c[1], require_unsat_cert=True, shaped=c[2]),
                cases,
            )
        )

    assert concurrent == sequential


def test_snake_case_witness_normalization_aliases_conflicts_and_oracle_parity() -> None:
    from verifiers.rlvr_reward import grade_response

    order_theories = {
        "step_precedence",
        "critical_path_scheduling",
        "parallel_workflow_cover",
    }
    model_theories = {
        "binary_clause_logic",
        "temporal_clause_logic",
    }

    for level, theme in ((0, None), (2, "logistics")):
        suite = load_canonical_suite(
            level=level,
            include_macro_dag=False,
            per_theory_pairs=1,
            theme=theme,
        )
        sat_items = [it for it in suite if it.expected_sat]
        assert {it.theory for it in sat_items} == _ALL_EIGHT_THEORIES

        for item in sat_items:
            oracle_raw = build_oracle_response(item, require_unsat_cert=True)
            oracle_obj = json.loads(oracle_raw)
            witness = oracle_obj["witness"]
            assert isinstance(witness, dict)

            # 1. Oracle emits snake_case ("order"/"model"), never legacy ("Order"/"Model"),
            # and passes strict grading across all 8 theories.
            assert "Order" not in witness
            assert "Model" not in witness
            if item.theory in order_theories:
                assert "order" in witness
            if item.theory in model_theories:
                assert "model" in witness

            oracle_grade = grade_response(item, oracle_raw, require_unsat_cert=True)
            assert oracle_grade.passed is True, f"{item.theory} oracle failed: {oracle_grade}"

            # 2. Bare list witness must be rejected cleanly with invalid_witness_type.
            bare_list_payload = json.dumps(
                {"sat": True, "witness": ["bare_item"], "unsat_certificate": None}
            )
            bare_grade = grade_response(item, bare_list_payload, require_unsat_cert=True)
            assert bare_grade.passed is False
            assert bare_grade.reason == "invalid_witness_type"

            # 3. Legacy capitalized alias ("Order"/"Model") remains accepted, while
            # supplying both snake_case and legacy keys is rejected cleanly.
            if item.theory in order_theories:
                legacy_wit = dict(witness)
                legacy_wit["Order"] = legacy_wit.pop("order")
                legacy_grade = grade_response(
                    item,
                    json.dumps({"sat": True, "witness": legacy_wit, "unsat_certificate": None}),
                    require_unsat_cert=True,
                )
                assert legacy_grade.passed is True, f"{item.theory} legacy Order failed: {legacy_grade}"

                conflict_wit = dict(witness)
                conflict_wit["Order"] = witness["order"]
                conflict_grade = grade_response(
                    item,
                    json.dumps({"sat": True, "witness": conflict_wit, "unsat_certificate": None}),
                    require_unsat_cert=True,
                )
                assert conflict_grade.passed is False
                assert conflict_grade.reason == "conflicting_key:order"

            if item.theory in model_theories:
                legacy_wit = dict(witness)
                legacy_wit["Model"] = legacy_wit.pop("model")
                legacy_grade = grade_response(
                    item,
                    json.dumps({"sat": True, "witness": legacy_wit, "unsat_certificate": None}),
                    require_unsat_cert=True,
                )
                assert legacy_grade.passed is True, f"{item.theory} legacy Model failed: {legacy_grade}"

                conflict_wit = dict(witness)
                conflict_wit["Model"] = witness["model"]
                conflict_grade = grade_response(
                    item,
                    json.dumps({"sat": True, "witness": conflict_wit, "unsat_certificate": None}),
                    require_unsat_cert=True,
                )
                assert conflict_grade.passed is False
                assert conflict_grade.reason == "conflicting_key:model"


@pytest.mark.parametrize("themed", [False, True])
def test_alcuin_deadlock_macro_dag_rlvr_and_shaping(themed: bool) -> None:
    alcuin_objects = ["Farmer", "A", "B", "C", "D"]
    alcuin_spec = {
        "theory": "pair_exclusion",
        "objects": alcuin_objects,
        "escort": "Farmer",
        "start": {"Farmer": "L", "A": "L", "B": "L", "C": "L", "D": "L"},
        "goal": {"Farmer": "R", "A": "R", "B": "R", "C": "R", "D": "R"},
        "predation": [["A", "B"], ["A", "C"], ["A", "D"]],
        "capacity": 1,
    }
    base_dag_spec = copy.deepcopy(
        json.loads((_MACRO_DAG_DIR / "antichain_t22b_t12_unsat.json").read_text(encoding="utf-8"))
    )
    base_dag_spec["unit_specs"]["u2:T1.2"] = alcuin_spec
    unit_name_maps = (
        {"u2:T1.2": {obj: f"th_{obj}" for obj in alcuin_objects}}
        if themed
        else {}
    )
    alcuin_dag = EvalItem(
        item_id=f"alcuin_macro_dag_{themed}",
        kind="macro_dag",
        theory="macro_dag",
        level=0,
        prose="Synthetic Alcuin MacroDAG.",
        spec=base_dag_spec,
        expected_sat=False,
        unit_theories={"u1:T2.2b": "parallel_workflow_cover", "u2:T1.2": "pair_exclusion"},
        unit_order=["u1:T2.2b", "u2:T1.2"],
        unit_name_maps=unit_name_maps,
    )
    u1_model = load_theory("parallel_workflow_cover").solve(
        base_dag_spec["unit_specs"]["u1:T2.2b"]
    ).model

    # Default mode (opt-in off): null cert + upstream witness passes as out_of_scope
    default_resp = json.dumps(
        {
            "sat": False,
            "unit_witnesses": {"u1:T2.2b": u1_model},
            "unsat_unit": "u2:T1.2",
            "unsat_certificate": None,
        }
    )
    default_res = score_completion(
        alcuin_dag, default_resp, require_unsat_cert=True, shaped=True
    )
    assert default_res.passed is True
    assert default_res.unsat_cert_status == "out_of_scope"
    assert default_res.reward == 1.0

    # Opt-in mode: null cert fails with shaped reward 0.30
    opt_null = score_completion(
        alcuin_dag,
        default_resp,
        require_unsat_cert=True,
        shaped=True,
        alcuin_deadlock_cert=True,
    )
    assert opt_null.passed is False
    assert opt_null.reason == "unit_unsat_cert_failed:u2:T1.2:missing_unsat_certificate"
    assert opt_null.reward == pytest.approx(0.30)

    # Opt-in oracle response passes with verified status and reward 1.0
    oracle_raw = build_oracle_response(
        alcuin_dag, require_unsat_cert=True, alcuin_deadlock_cert=True
    )
    oracle_res = score_completion(
        alcuin_dag,
        oracle_raw,
        require_unsat_cert=True,
        shaped=True,
        alcuin_deadlock_cert=True,
    )
    assert oracle_res.passed is True
    assert oracle_res.unsat_cert_status == "verified"
    assert oracle_res.reward == 1.0

    # Valid Alcuin cert without upstream witness gets shaped partial credit (0.65), binary 0.0
    oracle_obj = json.loads(oracle_raw)
    no_upstream = {**oracle_obj, "unit_witnesses": {}}
    no_up_shp = score_completion(
        alcuin_dag,
        json.dumps(no_upstream),
        require_unsat_cert=True,
        shaped=True,
        alcuin_deadlock_cert=True,
    )
    no_up_bin = score_completion(
        alcuin_dag,
        json.dumps(no_upstream),
        require_unsat_cert=True,
        shaped=False,
        alcuin_deadlock_cert=True,
    )
    assert no_up_shp.passed is False
    assert no_up_shp.unit_pass_fraction == pytest.approx(0.5)
    assert no_up_shp.reward == pytest.approx(0.65)
    assert no_up_bin.reward == 0.0

    # Tampered Alcuin cert fails with shaped reward 0.30
    tampered_obj = copy.deepcopy(oracle_obj)
    tampered_obj["unsat_certificate"]["pair_certificates"][0]["flow_value"] -= 1
    tampered_res = score_completion(
        alcuin_dag,
        json.dumps(tampered_obj),
        require_unsat_cert=True,
        shaped=True,
        alcuin_deadlock_cert=True,
    )
    assert tampered_res.passed is False
    assert tampered_res.reward == pytest.approx(0.30)


def test_alcuin_deadlock_prompt_cache_and_export_round_trip() -> None:
    alcuin_spec = {
        "theory": "pair_exclusion",
        "objects": ["Farmer", "A", "B", "C", "D"],
        "escort": "Farmer",
        "start": {"Farmer": "L", "A": "L", "B": "L", "C": "L", "D": "L"},
        "goal": {"Farmer": "R", "A": "R", "B": "R", "C": "R", "D": "R"},
        "predation": [["A", "B"], ["A", "C"], ["A", "D"]],
        "capacity": 1,
    }
    item = EvalItem(
        item_id="alcuin_cache_item",
        kind="single_theory",
        theory="pair_exclusion",
        level=0,
        prose="Synthetic Alcuin puzzle.",
        spec=alcuin_spec,
        expected_sat=False,
    )
    default_prompt = build_receiver_prompt(item, require_unsat_cert=True)
    alcuin_prompt = build_receiver_prompt(
        item, require_unsat_cert=True, alcuin_deadlock_cert=True
    )
    assert "csorba_bipartite_mincut" not in default_prompt
    assert "csorba_bipartite_mincut" in alcuin_prompt

    rec_with_default = _training_record_from_item(item)
    rec_with_default["prompt"] = default_prompt
    assert (
        format_training_prompt(
            rec_with_default, require_unsat_cert=True, alcuin_deadlock_cert=True
        )
        == alcuin_prompt
    )

    rec_with_alcuin = _training_record_from_item(item)
    rec_with_alcuin["prompt"] = alcuin_prompt
    assert (
        format_training_prompt(
            rec_with_alcuin, require_unsat_cert=True, alcuin_deadlock_cert=False
        )
        == default_prompt
    )

    rlvr_ex = to_rlvr_example(
        item, require_unsat_cert=True, alcuin_deadlock_cert=True
    )
    assert json.dumps(rlvr_ex, ensure_ascii=True, allow_nan=False).isascii()
    assert rlvr_ex["metadata"]["alcuin_deadlock_cert"] is True
    assert "csorba_bipartite_mincut" in rlvr_ex["prompt"][1]["content"]
    assert (
        score_completion(
            rlvr_ex["ground_truth"],
            rlvr_ex["oracle_response"],
            require_unsat_cert=True,
            alcuin_deadlock_cert=True,
        ).reward
        == 1.0
    )

    sft_ex = to_sft_chat_example(
        item, require_unsat_cert=True, alcuin_deadlock_cert=True
    )
    assert json.dumps(sft_ex, ensure_ascii=True, allow_nan=False).isascii()
    assert sft_ex["metadata"]["alcuin_deadlock_cert"] is True
    assert (
        score_completion(
            rlvr_ex["ground_truth"],
            sft_ex["messages"][2]["content"],
            require_unsat_cert=True,
            alcuin_deadlock_cert=True,
        ).reward
        == 1.0
    )


def test_pair_exclusion_non_ascii_digit_step_keys_rejected_cleanly() -> None:
    """Non-ASCII digit lookalikes must not crash or bypass pair_exclusion grading."""
    suite = load_canonical_suite(
        level=0, include_macro_dag=False, per_theory_pairs=1
    )
    item = next(
        it for it in suite if it.theory == "pair_exclusion" and it.expected_sat
    )
    oracle = json.loads(build_oracle_response(item, require_unsat_cert=True))
    witness = oracle["witness"]
    assert isinstance(witness, dict)

    # A superscript digit key used to raise ValueError from int("\u00b2").
    superscript = {"sat": True, "witness": {"\u00b2": {}}, "unsat_certificate": None}
    sup_res = score_completion(
        item,
        json.dumps(superscript, ensure_ascii=False),
        require_unsat_cert=True,
        shaped=True,
    )
    assert sup_res.passed is False
    assert sup_res.reward < 1.0
    assert sup_res.reason == "invalid_step_key"

    # Arabic-Indic digit keys used to convert through int() and pass grading.
    translate = str.maketrans(
        "0123456789", "\u0660\u0661\u0662\u0663\u0664\u0665\u0666\u0667\u0668\u0669"
    )
    arabic = {
        str(step).translate(translate): bank for step, bank in witness.items()
    }
    arabic_res = score_completion(
        item,
        json.dumps({**oracle, "witness": arabic}, ensure_ascii=False),
        require_unsat_cert=True,
        shaped=True,
    )
    assert arabic_res.passed is False
    assert arabic_res.reward < 1.0
    assert arabic_res.reason == "invalid_step_key"

    # ASCII digit-string step keys remain accepted.
    ascii_keys = {str(step): bank for step, bank in witness.items()}
    ascii_res = score_completion(
        item,
        json.dumps({**oracle, "witness": ascii_keys}),
        require_unsat_cert=True,
        shaped=True,
    )
    assert ascii_res.passed is True
    assert ascii_res.reward == 1.0
    assert ascii_res.reason is None
