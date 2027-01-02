"""Tests for scripts/training/build_curriculum_dataset.py."""

from __future__ import annotations

import hashlib
import json
import random
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import networkx as nx
import pytest

import scripts.training.build_curriculum_dataset as bcd
from cspgen._manifest import STAGES
from generators.binary_clause_logic.backward_synthesizer import (
    synthesize_pair as synthesize_binary_clause_logic_pair,
)
from generators.step_precedence.backward_synthesizer import (
    synthesize_pair as synthesize_step_precedence_pair,
)
from generators.temporal_clause_logic.backward_synthesizer import (
    synthesize_pair as synthesize_temporal_clause_logic_pair,
)
from prose.certify_prose import load_theme_data
from scripts.training._macro_dag_training_adapters import prepare_training_skeleton
from scripts.training.audit_dataset import audit_dataset
from scripts.training.build_curriculum_dataset import (
    _MOTIF_SKELETONS,
    ALL_SINGLE_THEORIES,
    LEGACY_MACRO_DAG_MOTIFS,
    MACRO_DAG_MOTIFS,
    PROMPT_STYLE_SYSTEM_PROMPTS,
    build_curriculum_dataset,
    build_parser,
)
from theories.base import load_theory
from theories.binary_clause_logic.certifying_verifier import (
    verify_candidate as verify_binary_clause_logic_candidate,
)
from theories.dedup import DedupIndex
from theories.step_precedence.solver import StepPrecedenceTheory
from theories.temporal_clause_logic.certifying_verifier import (
    verify_candidate as verify_temporal_clause_logic_candidate,
)
from verifiers.rlvr_reward import (
    DEFAULT_SYSTEM_PROMPT,
    classify_macro_dag_motif,
    format_training_prompt,
    score_completion,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
# Bound on frontier L2 user prompts at the default slack and deficit ranges.
_FRONTIER_PROMPT_CHARS = 5600
_FRONTIER_COVER_PROMPT_CHARS = 6800
_EXISTING_PROFILE_REQUESTS_SHA256 = (
    "b4741d45dfbc866e4e9f2586709ada4784313bff9487ca680b730771638c2193"
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _read_all_records(out_dir: Path, manifest: dict[str, Any]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for shard_info in manifest["shards"]:
        shard_path = out_dir / str(shard_info["filename"])
        if manifest["format"] == "jsonl":
            records.extend(_read_jsonl(shard_path))
        else:
            records.extend(json.loads(shard_path.read_text(encoding="utf-8")))
    return records


def _record_is_sat(rec: dict[str, Any]) -> bool:
    if isinstance(rec.get("sat"), bool):
        return bool(rec["sat"])
    return bool(rec["metadata"]["expected_sat"])


def _record_pair_id(rec: dict[str, Any]) -> str:
    if isinstance(rec.get("pair_id"), str):
        return str(rec["pair_id"])
    return str(rec["metadata"]["pair_id"])


def test_macro_dag_motif_and_skeleton_inventory() -> None:
    expected_motifs = {
        "linear_2",
        "chain_deep",
        "fan_out",
        "parallel_chains",
        "fan_in",
        "diamond",
        "skip",
        "n_shape",
        "hourglass",
        "negative_scale",
    }
    assert len(MACRO_DAG_MOTIFS) == 10
    assert set(MACRO_DAG_MOTIFS) == expected_motifs
    assert LEGACY_MACRO_DAG_MOTIFS == ("linear", "converging")
    assert set(_MOTIF_SKELETONS.keys()) == expected_motifs | set(LEGACY_MACRO_DAG_MOTIFS)

    disk_configs = {
        f"configs/macro_dag/{p.name}"
        for p in (_REPO_ROOT / "configs" / "macro_dag").glob("*.json")
    }
    assert len(disk_configs) == 22

    mapped_configs: set[str] = set()
    for motif in MACRO_DAG_MOTIFS:
        mapped_configs.update(_MOTIF_SKELETONS[motif])
    assert mapped_configs == disk_configs


def test_all_22_skeletons_synthesize_verify_dedup_and_score(tmp_path: Path) -> None:
    dedup = DedupIndex.from_repo_held_out(_REPO_ROOT)
    all_records: list[dict[str, Any]] = []
    seen_skeletons: set[str] = set()
    spec_paths: list[str] = []
    specs_dir = tmp_path / "verify_specs"
    specs_dir.mkdir(parents=True, exist_ok=True)

    for idx, motif in enumerate(MACRO_DAG_MOTIFS):
        skel_list = _MOTIF_SKELETONS[motif]
        motif_dir = tmp_path / f"motif_{motif}"
        manifest = build_curriculum_dataset(
            seed=200 + idx,
            pairs_per_theory=0,
            pairs_per_motif=len(skel_list),
            motifs=(motif,),
            include_rlvr_fields=True,
            output_dir=motif_dir,
        )
        assert manifest["total_pairs"] == len(skel_list)
        assert manifest["sat_records"] == len(skel_list)
        assert manifest["unsat_records"] == len(skel_list)
        recs = _read_all_records(motif_dir, manifest)
        all_records.extend(recs)

        expected_topo = "linear_2" if motif == "negative_scale" else motif
        for rec in recs:
            skel_name = rec["curriculum_metadata"]["skeleton"]
            seen_skeletons.add(skel_name)
            assert not dedup.is_held_out(rec["spec"], check_structure=True), (
                f"{skel_name} overlapped held-out DedupIndex"
            )
            assert classify_macro_dag_motif(rec["spec"]) == expected_topo
            reward_res = score_completion(
                rec, rec["oracle_response"], require_unsat_cert=True
            )
            assert reward_res.reward == 1.0 and reward_res.passed is True, (
                f"{skel_name} ({rec['record_id']}) failed oracle scoring: {reward_res}"
            )
            spec_file = specs_dir / f"{motif}_{rec['record_id']}.json"
            spec_file.write_text(json.dumps(rec["spec"], indent=2), encoding="utf-8")
            spec_paths.append(str(spec_file))

    expected_names = {p.name for p in (_REPO_ROOT / "configs" / "macro_dag").glob("*.json")}
    assert seen_skeletons == expected_names
    assert len(all_records) == 44
    assert len({r["dedup_hash"] for r in all_records}) == 44

    proc = subprocess.run(
        [
            sys.executable,
            str(_REPO_ROOT / "tools" / "verify_puzzle.py"),
            "--check-nontriviality",
            "--allow-unpaired",
            *spec_paths,
        ],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"verify_puzzle failed:\n{proc.stdout}\n{proc.stderr}"
    assert "All PASS." in proc.stdout


def test_legacy_motif_aliases(tmp_path: Path) -> None:
    out_dir = tmp_path / "legacy_motifs"
    manifest = build_curriculum_dataset(
        seed=55,
        pairs_per_theory=0,
        pairs_per_motif=1,
        motifs=("linear", "converging"),
        include_rlvr_fields=True,
        output_dir=out_dir,
    )
    assert manifest["total_records"] == 4
    assert manifest["sat_records"] == 2
    assert manifest["unsat_records"] == 2
    records = _read_all_records(out_dir, manifest)
    assert {r["motif"] for r in records} == {"linear", "converging"}
    for rec in records:
        res = score_completion(rec, rec["oracle_response"], require_unsat_cert=True)
        assert res.reward == 1.0 and res.passed is True


def test_include_rlvr_fields_across_all_theories_and_motifs(tmp_path: Path) -> None:
    out_dir = tmp_path / "raw_rlvr"
    manifest = build_curriculum_dataset(
        seed=42,
        pairs_per_theory=1,
        pairs_per_motif=1,
        include_rlvr_fields=True,
        output_dir=out_dir,
    )
    assert manifest["total_records"] == 36
    assert manifest["include_rlvr_fields"] is True
    assert manifest["export_format"] == "raw"
    assert manifest["twin_split"] == "paired"
    assert manifest["require_unsat_cert"] is True

    shard_text = (out_dir / manifest["shards"][0]["filename"]).read_text(encoding="utf-8")
    assert shard_text.isascii()

    records = _read_all_records(out_dir, manifest)
    assert len(records) == 36
    assert {r["theory"] for r in records if r["kind"] == "single_theory"} == set(
        ALL_SINGLE_THEORIES
    )
    assert {r["motif"] for r in records if r["kind"] == "macro_dag"} == set(
        MACRO_DAG_MOTIFS
    )
    assert {r["level"] for r in records} == {0, 1, 2}
    assert {r["bridge_mode"] for r in records if r["kind"] == "macro_dag"} == {
        "explicit",
        "latent",
    }

    for rec in records:
        if rec["kind"] == "single_theory":
            assert isinstance(rec["name_map"], dict)
            assert rec["unit_name_maps"] is None
        else:
            assert rec["name_map"] is None
            assert isinstance(rec["unit_name_maps"], dict)
        assert rec["require_unsat_cert"] is True
        assert isinstance(rec["prompt"], str) and rec["prompt"].strip()
        assert format_training_prompt(rec, require_unsat_cert=True) == rec["prompt"]
        reward_res = score_completion(rec, rec["oracle_response"], require_unsat_cert=True)
        assert reward_res.reward == 1.0 and reward_res.passed is True


@pytest.mark.parametrize("out_fmt", ("jsonl", "json"))
def test_export_format_rlvr_and_sft_chat(tmp_path: Path, out_fmt: str) -> None:
    rlvr_dir = tmp_path / f"rlvr_{out_fmt}"
    rlvr_manifest = build_curriculum_dataset(
        seed=71,
        pairs_per_theory=1,
        pairs_per_motif=1,
        theories=("bipartite_vertex_cover", "binary_clause_logic"),
        motifs=("linear_2", "diamond"),
        output_format=out_fmt,
        export_format="rlvr",
        output_dir=rlvr_dir,
    )
    assert rlvr_manifest["export_format"] == "rlvr"
    assert rlvr_manifest["sat_records"] == 4
    assert rlvr_manifest["unsat_records"] == 4

    for shard in rlvr_manifest["shards"]:
        assert (rlvr_dir / shard["filename"]).read_text(encoding="utf-8").isascii()

    rlvr_rows = _read_all_records(rlvr_dir, rlvr_manifest)
    assert len(rlvr_rows) == 8
    provenance_keys = (
        "pair_id",
        "bridge_mode",
        "dedup_hash",
        "structure_hash",
        "exact_hash",
        "skeleton",
    )
    for row in rlvr_rows:
        assert set(row.keys()) == {
            "item_id",
            "prompt",
            "ground_truth",
            "oracle_response",
            "metadata",
        }
        for pkey in provenance_keys:
            assert pkey in row["metadata"]
        res = score_completion(
            row["ground_truth"], row["oracle_response"], require_unsat_cert=True
        )
        assert res.reward == 1.0 and res.passed is True

    sft_dir = tmp_path / f"sft_{out_fmt}"
    sft_manifest = build_curriculum_dataset(
        seed=71,
        pairs_per_theory=1,
        pairs_per_motif=1,
        theories=("bipartite_vertex_cover", "binary_clause_logic"),
        motifs=("linear_2", "diamond"),
        output_format=out_fmt,
        export_format="sft_chat",
        output_dir=sft_dir,
    )
    assert sft_manifest["export_format"] == "sft_chat"
    assert sft_manifest["sat_records"] == 4
    assert sft_manifest["unsat_records"] == 4

    sft_rows = _read_all_records(sft_dir, sft_manifest)
    assert len(sft_rows) == 8
    for row in sft_rows:
        assert set(row.keys()) == {"item_id", "messages", "metadata"}
        assert [m["role"] for m in row["messages"]] == ["system", "user", "assistant"]
        for pkey in provenance_keys:
            assert pkey in row["metadata"]


def test_twin_split_paired_and_shuffled(tmp_path: Path) -> None:
    paired_dir = tmp_path / "paired"
    paired_manifest = build_curriculum_dataset(
        seed=88,
        pairs_per_theory=1,
        pairs_per_motif=1,
        theories=("bipartite_vertex_cover", "step_precedence"),
        motifs=("linear_2", "skip"),
        twin_split="paired",
        output_dir=paired_dir,
    )
    paired_recs = _read_all_records(paired_dir, paired_manifest)
    assert len(paired_recs) == 8
    for idx in range(0, len(paired_recs), 2):
        assert paired_recs[idx]["pair_id"] == paired_recs[idx + 1]["pair_id"]
        assert paired_recs[idx]["sat"] is True
        assert paired_recs[idx + 1]["sat"] is False

    shuf_a = tmp_path / "shuf_a"
    shuf_b = tmp_path / "shuf_b"
    man_a = build_curriculum_dataset(
        seed=88,
        pairs_per_theory=1,
        pairs_per_motif=1,
        theories=("bipartite_vertex_cover", "step_precedence"),
        motifs=("linear_2", "skip"),
        twin_split="shuffled",
        output_dir=shuf_a,
    )
    man_b = build_curriculum_dataset(
        seed=88,
        pairs_per_theory=1,
        pairs_per_motif=1,
        theories=("bipartite_vertex_cover", "step_precedence"),
        motifs=("linear_2", "skip"),
        twin_split="shuffled",
        output_dir=shuf_b,
    )
    assert man_a["twin_split"] == "shuffled"
    recs_a = _read_all_records(shuf_a, man_a)
    recs_b = _read_all_records(shuf_b, man_b)
    ids_paired = [r["record_id"] for r in paired_recs]
    ids_a = [r["record_id"] for r in recs_a]
    ids_b = [r["record_id"] for r in recs_b]
    assert ids_a == ids_b
    assert ids_a != ids_paired
    for idx in range(1, len(recs_a)):
        assert _record_pair_id(recs_a[idx]) != _record_pair_id(recs_a[idx - 1])

    # Single-pair edge case (len == 2) should succeed without error.
    one_pair_dir = tmp_path / "one_pair"
    one_man = build_curriculum_dataset(
        seed=88,
        pairs_per_theory=1,
        pairs_per_motif=0,
        theories=("step_precedence",),
        twin_split="shuffled",
        output_dir=one_pair_dir,
    )
    assert one_man["total_records"] == 2


@pytest.mark.parametrize("export_format", ("raw", "rlvr", "sft_chat"))
def test_twin_split_separate_shards_across_formats(
    tmp_path: Path, export_format: str
) -> None:
    out_dir = tmp_path / f"sep_{export_format}"
    manifest = build_curriculum_dataset(
        seed=91,
        pairs_per_theory=1,
        pairs_per_motif=1,
        theories=("bipartite_vertex_cover", "binary_clause_logic"),
        motifs=("linear_2", "fan_out"),
        shard_size=2,
        export_format=export_format,
        twin_split="separate_shards",
        output_dir=out_dir,
    )
    assert manifest["twin_split"] == "separate_shards"
    assert manifest["sat_records"] == 4
    assert manifest["unsat_records"] == 4

    sat_shards = [s for s in manifest["shards"] if s.get("split") == "sat"]
    unsat_shards = [s for s in manifest["shards"] if s.get("split") == "unsat"]
    assert len(sat_shards) == 2 and len(unsat_shards) == 2
    assert len(sat_shards) + len(unsat_shards) == len(manifest["shards"])

    for s_info in sat_shards:
        fname = str(s_info["filename"])
        assert fname.startswith("shard_sat_")
        shard_path = out_dir / fname
        assert hashlib.sha256(shard_path.read_bytes()).hexdigest() == s_info["sha256"]
        rows = _read_jsonl(shard_path)
        assert len(rows) == s_info["count"]
        assert all(_record_is_sat(r) is True for r in rows)

    for u_info in unsat_shards:
        fname = str(u_info["filename"])
        assert fname.startswith("shard_unsat_")
        shard_path = out_dir / fname
        assert hashlib.sha256(shard_path.read_bytes()).hexdigest() == u_info["sha256"]
        rows = _read_jsonl(shard_path)
        assert len(rows) == u_info["count"]
        assert all(_record_is_sat(r) is False for r in rows)


def test_determinism_with_rlvr_export_and_shuffled_split(tmp_path: Path) -> None:
    run_a = tmp_path / "det_a"
    run_b = tmp_path / "det_b"
    kwargs: dict[str, Any] = {
        "seed": 64,
        "pairs_per_theory": 1,
        "pairs_per_motif": 1,
        "theories": ("weighted_exclusion", "temporal_clause_logic"),
        "motifs": ("chain_deep", "negative_scale"),
        "include_rlvr_fields": True,
        "export_format": "rlvr",
        "twin_split": "shuffled",
    }
    build_curriculum_dataset(output_dir=run_a, **kwargs)
    build_curriculum_dataset(output_dir=run_b, **kwargs)

    files_a = sorted(p.name for p in run_a.iterdir())
    files_b = sorted(p.name for p in run_b.iterdir())
    assert files_a == files_b
    for name in files_a:
        assert (run_a / name).read_bytes() == (run_b / name).read_bytes()


def test_input_validation_errors(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="export_format"):
        build_curriculum_dataset(export_format="parquet", output_dir=tmp_path / "e1")
    with pytest.raises(ValueError, match="twin_split"):
        build_curriculum_dataset(twin_split="random", output_dir=tmp_path / "e2")
    with pytest.raises(ValueError, match="Unknown MacroDAG motifs"):
        build_curriculum_dataset(motifs=("unknown_motif",), output_dir=tmp_path / "e3")
    with pytest.raises(ValueError, match="Duplicate motifs"):
        build_curriculum_dataset(
            motifs=("linear_2", "linear_2"), output_dir=tmp_path / "e4"
        )


@pytest.mark.parametrize(
    ("flag", "value", "expected"),
    [
        ("--slack-range", "5,1", "0 <= MIN <= MAX"),
        ("--slack-range", "-1,2", "0 <= MIN <= MAX"),
        ("--deficit-range", "0,1", "1 <= MIN <= MAX"),
        ("--deficit-range", "3,2", "1 <= MIN <= MAX"),
        ("--slack-range", "1", "MIN,MAX"),
        ("--deficit-range", "1,x", "MIN,MAX"),
    ],
)
def test_cli_rejects_invalid_ranges(
    flag: str, value: str, expected: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args([f"{flag}={value}"])
    assert exc.value.code == 2
    error = capsys.readouterr().err
    assert f"argument {flag}:" in error
    assert expected in error


def test_cli_accepts_single_value_ranges_at_minimum() -> None:
    args = build_parser().parse_args(["--slack-range", "0,0", "--deficit-range", "1,1"])
    assert args.slack_range == (0, 0)
    assert args.deficit_range == (1, 1)


def test_cli_build_training_batch_new_flags(tmp_path: Path) -> None:
    out_sep = tmp_path / "cli_rlvr_sep"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "cspgen",
            "build-training-batch",
            "--seed",
            "105",
            "--pairs-per-theory",
            "1",
            "--pairs-per-motif",
            "1",
            "--theories",
            "bipartite_vertex_cover",
            "--motifs",
            "diamond",
            "--include-rlvr-fields",
            "--export-format",
            "rlvr",
            "--twin-split",
            "separate_shards",
            "--no-require-unsat-cert",
            "--output-dir",
            str(out_sep),
        ],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"CLI failed:\n{proc.stdout}\n{proc.stderr}"

    manifest = json.loads((out_sep / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["export_format"] == "rlvr"
    assert manifest["include_rlvr_fields"] is True
    assert manifest["twin_split"] == "separate_shards"
    assert manifest["require_unsat_cert"] is False
    assert manifest["sat_records"] == 2
    assert manifest["unsat_records"] == 2
    assert [s["split"] for s in manifest["shards"]] == ["sat", "unsat"]

    out_shuf = tmp_path / "cli_raw_shuf"
    proc2 = subprocess.run(
        [
            sys.executable,
            "-m",
            "cspgen",
            "build-training-batch",
            "--seed",
            "105",
            "--pairs-per-theory",
            "1",
            "--pairs-per-motif",
            "1",
            "--theories",
            "bipartite_vertex_cover",
            "--motifs",
            "skip",
            "--include-rlvr-fields",
            "--twin-split",
            "shuffled",
            "--output-dir",
            str(out_shuf),
        ],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc2.returncode == 0, f"CLI 2 failed:\n{proc2.stdout}\n{proc2.stderr}"
    recs = _read_jsonl(out_shuf / "shard_0000.jsonl")
    assert len(recs) == 4
    for idx in range(1, len(recs)):
        assert recs[idx]["pair_id"] != recs[idx - 1]["pair_id"]
    for rec in recs:
        res = score_completion(rec, rec["oracle_response"], require_unsat_cert=True)
        assert res.reward == 1.0 and res.passed is True


@pytest.mark.parametrize("twin_split", ("paired", "shuffled", "separate_shards"))
def test_empty_dataset_zero_pairs(tmp_path: Path, twin_split: str) -> None:
    out_dir = tmp_path / f"empty_{twin_split}"
    manifest = build_curriculum_dataset(
        seed=17,
        pairs_per_theory=0,
        pairs_per_motif=0,
        twin_split=twin_split,
        output_dir=out_dir,
    )
    assert manifest["total_records"] == 0
    assert manifest["total_pairs"] == 0
    assert manifest["sat_records"] == 0
    assert manifest["unsat_records"] == 0
    assert manifest["shards"] == []
    assert (out_dir / "manifest.json").is_file()


def test_include_rlvr_fields_without_unsat_cert(tmp_path: Path) -> None:
    out_dir = tmp_path / "raw_no_cert"
    manifest = build_curriculum_dataset(
        seed=53,
        pairs_per_theory=1,
        pairs_per_motif=1,
        theories=("bipartite_vertex_cover", "binary_clause_logic"),
        motifs=("linear_2", "diamond"),
        include_rlvr_fields=True,
        require_unsat_cert=False,
        output_dir=out_dir,
    )
    assert manifest["export_format"] == "raw"
    assert manifest["include_rlvr_fields"] is True
    assert manifest["require_unsat_cert"] is False
    recs = _read_all_records(out_dir, manifest)
    assert len(recs) == 8
    for rec in recs:
        assert rec["require_unsat_cert"] is False
        assert '"unsat_certificate"' not in rec["prompt"]
        assert (
            format_training_prompt(rec, require_unsat_cert=False) == rec["prompt"]
        )
        res = score_completion(rec, rec["oracle_response"], require_unsat_cert=False)
        assert res.reward == 1.0 and res.passed is True


def test_out_of_band_range_clamping(tmp_path: Path) -> None:
    for cfg_path in sorted((_REPO_ROOT / "configs" / "macro_dag").glob("*.json")):
        raw_sk = json.loads(cfg_path.read_text(encoding="utf-8"))
        adapted, eff_s, eff_d = prepare_training_skeleton(
            cfg_path,
            raw_sk,
            sub_seed=42,
            slack_range=(2, 3),
            deficit_range=(2, 3),
        )
        assert 0 <= eff_s[0] <= eff_s[1], f"{cfg_path.name}: invalid eff_slack={eff_s}"
        assert 1 <= eff_d[0] <= eff_d[1], f"{cfg_path.name}: invalid eff_deficit={eff_d}"
        assert adapted["edges"] and adapted["units"]

    out_dir = tmp_path / "clamped_constrained"
    manifest = build_curriculum_dataset(
        seed=42,
        pairs_per_theory=0,
        pairs_per_motif=1,
        motifs=("fan_out", "diamond", "hourglass"),
        slack_range=(2, 3),
        deficit_range=(2, 3),
        include_rlvr_fields=True,
        output_dir=out_dir,
    )
    assert manifest["total_records"] == 6
    assert manifest["sat_records"] == 3 and manifest["unsat_records"] == 3
    for rec in _read_all_records(out_dir, manifest):
        res = score_completion(rec, rec["oracle_response"], require_unsat_cert=True)
        assert res.reward == 1.0 and res.passed is True


def test_parallel_workflow_cover_scales_to_25_unique_pairs(tmp_path: Path) -> None:
    out_dir = tmp_path / "pwc_25"
    manifest = build_curriculum_dataset(
        seed=42,
        pairs_per_theory=25,
        pairs_per_motif=0,
        theories=("parallel_workflow_cover",),
        levels=(2,),
        export_format="rlvr",
        require_unsat_cert=True,
        output_dir=out_dir,
    )
    assert manifest["total_records"] == 50
    assert manifest["sat_records"] == 25 and manifest["unsat_records"] == 25
    recs = _read_all_records(out_dir, manifest)
    assert len({r["metadata"]["exact_hash"] for r in recs}) == 50
    for rec in recs:
        res = score_completion(
            rec["ground_truth"], rec["oracle_response"], require_unsat_cert=True
        )
        assert res.reward == 1.0 and res.passed is True


def test_prompt_style_system_prompts(tmp_path: Path) -> None:
    rlvr_dir = tmp_path / "rlvr_reasoning"
    manifest_rlvr = build_curriculum_dataset(
        seed=11,
        pairs_per_theory=1,
        pairs_per_motif=0,
        theories=("step_precedence",),
        levels=(2,),
        export_format="rlvr",
        prompt_style="reasoning_json",
        output_dir=rlvr_dir,
    )
    assert manifest_rlvr["prompt_style"] == "reasoning_json"
    for rec in _read_all_records(rlvr_dir, manifest_rlvr):
        assert rec["prompt"][0]["content"] == PROMPT_STYLE_SYSTEM_PROMPTS["reasoning_json"]
        assert rec["metadata"]["prompt_style"] == "reasoning_json"

    sft_dir = tmp_path / "sft_reasoning"
    manifest_sft = build_curriculum_dataset(
        seed=11,
        pairs_per_theory=1,
        pairs_per_motif=0,
        theories=("step_precedence",),
        levels=(2,),
        export_format="sft_chat",
        prompt_style="reasoning_json",
        output_dir=sft_dir,
    )
    assert manifest_sft["prompt_style"] == "reasoning_json"
    for rec in _read_all_records(sft_dir, manifest_sft):
        assert rec["messages"][0]["content"] == PROMPT_STYLE_SYSTEM_PROMPTS["reasoning_json"]
        assert rec["metadata"]["prompt_style"] == "reasoning_json"

    default_dir = tmp_path / "rlvr_default"
    manifest_def = build_curriculum_dataset(
        seed=11,
        pairs_per_theory=1,
        pairs_per_motif=0,
        theories=("step_precedence",),
        levels=(2,),
        export_format="rlvr",
        output_dir=default_dir,
    )
    assert manifest_def["prompt_style"] == "json_only"
    for rec in _read_all_records(default_dir, manifest_def):
        assert rec["prompt"][0]["content"] == DEFAULT_SYSTEM_PROMPT
        assert rec["metadata"]["prompt_style"] == "json_only"


def test_eval_matched_size_profile_and_audit(tmp_path: Path) -> None:
    theories = (
        "critical_path_scheduling",
        "step_precedence",
        "parallel_workflow_cover",
        "weighted_exclusion",
        "bipartite_vertex_cover",
    )
    out_dir = tmp_path / "eval_matched_5theory"
    manifest = build_curriculum_dataset(
        seed=42,
        pairs_per_theory=2,
        pairs_per_motif=0,
        theories=theories,
        levels=(2,),
        bridge_modes=("latent",),
        slack_range=(0, 0),
        deficit_range=(1, 1),
        size_profile="eval_matched",
        export_format="rlvr",
        prompt_style="reasoning_json",
        require_unsat_cert=True,
        output_dir=out_dir,
    )
    assert manifest["size_profile"] == "eval_matched"
    assert manifest["max_prompt_chars"] is None
    assert manifest["total_records"] == 20

    recs = _read_all_records(out_dir, manifest)
    for rec in recs:
        gt = rec["ground_truth"]
        spec = gt["spec"]
        theory = gt["theory"]
        if theory == "critical_path_scheduling":
            assert 5 <= len(spec["entities"]) <= 7
        elif theory == "step_precedence":
            assert len(spec["entities"]) == 14
        elif theory == "parallel_workflow_cover":
            assert 14 <= len(spec["entities"]) <= 17
        elif theory == "bipartite_vertex_cover":
            assert 20 <= len(spec["vertices"]) <= 22
            assert 5 <= spec["tau"] <= 10
        elif theory == "weighted_exclusion":
            assert 7 <= len(spec["entities"]) <= 9
            assert 4.0 <= spec["cut_weight"] <= 26.0

    audit = audit_dataset([out_dir], verify_oracles=True, strict=True)
    assert audit["ok"] is True


def test_max_prompt_chars_enforcement(tmp_path: Path) -> None:
    out_dir = tmp_path / "capped_prompts"
    cap = 3500  # About a fifth of eval_matched bipartite_vertex_cover prompts fit.
    manifest = build_curriculum_dataset(
        seed=42,
        pairs_per_theory=2,
        pairs_per_motif=0,
        theories=("bipartite_vertex_cover", "parallel_workflow_cover"),
        levels=(2,),
        slack_range=(0, 0),
        deficit_range=(1, 1),
        size_profile="eval_matched",
        max_prompt_chars=cap,
        max_attempts_per_pair=200,
        export_format="rlvr",
        prompt_style="reasoning_json",
        output_dir=out_dir,
    )
    assert manifest["max_prompt_chars"] == cap
    for rec in _read_all_records(out_dir, manifest):
        assert len(rec["prompt"][1]["content"]) <= cap

    # The message must name the limit and a value that would have let a pair through.
    with pytest.raises(
        RuntimeError, match=r"Failed to synthesize .* longer than max_prompt_chars=200\b"
    ) as failure:
        build_curriculum_dataset(
            seed=42,
            pairs_per_theory=1,
            pairs_per_motif=0,
            theories=("step_precedence",),
            levels=(2,),
            slack_range=(0, 0),
            deficit_range=(1, 1),
            size_profile="eval_matched",
            max_prompt_chars=200,
            max_attempts_per_pair=5,
            export_format="rlvr",
            prompt_style="reasoning_json",
            output_dir=tmp_path / "impossible_cap",
        )
    shortest = re.search(r"needs (\d+) characters", str(failure.value))
    assert shortest is not None
    manifest = build_curriculum_dataset(
        seed=42,
        pairs_per_theory=1,
        pairs_per_motif=0,
        theories=("step_precedence",),
        levels=(2,),
        slack_range=(0, 0),
        deficit_range=(1, 1),
        size_profile="eval_matched",
        max_prompt_chars=int(shortest[1]),
        max_attempts_per_pair=5,
        export_format="rlvr",
        prompt_style="reasoning_json",
        output_dir=tmp_path / "sufficient_cap",
    )
    lengths = [
        len(rec["prompt"][1]["content"])
        for rec in _read_all_records(tmp_path / "sufficient_cap", manifest)
    ]
    assert max(lengths) == int(shortest[1])


def test_failure_without_a_prompt_limit_does_not_mention_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(**_kwargs: Any) -> None:
        raise RuntimeError("no puzzle")

    monkeypatch.setattr(bcd, "synthesize_step_precedence_pair", fail)
    with pytest.raises(RuntimeError, match="max_attempts_per_pair=3$"):
        build_curriculum_dataset(
            seed=1,
            pairs_per_theory=1,
            pairs_per_motif=0,
            theories=("step_precedence",),
            max_prompt_chars=9000,
            max_attempts_per_pair=3,
            output_dir=tmp_path / "failed",
        )


def test_max_prompt_chars_rejects_macro_dag_slices(tmp_path: Path) -> None:
    out_dir = tmp_path / "capped_macro"
    with pytest.raises(ValueError, match="max_prompt_chars.*MacroDAG"):
        build_curriculum_dataset(
            pairs_per_theory=0,
            pairs_per_motif=1,
            motifs=("linear_2",),
            max_prompt_chars=2000,
            output_dir=out_dir,
        )
    assert not out_dir.exists()


def test_size_profile_and_max_prompt_chars_validation(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="size_profile"):
        build_curriculum_dataset(
            seed=42,
            pairs_per_theory=1,
            pairs_per_motif=0,
            theories=("step_precedence",),
            size_profile="invalid_profile",
            output_dir=tmp_path / "bad_profile",
        )
    for bad_cap in (0, -5, True):
        with pytest.raises(ValueError, match="max_prompt_chars"):
            build_curriculum_dataset(
                seed=42,
                pairs_per_theory=1,
                pairs_per_motif=0,
                theories=("step_precedence",),
                max_prompt_chars=bad_cap,
                output_dir=tmp_path / f"bad_cap_{bad_cap}",
            )


def _split_prose_sentences(prose: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", prose.strip()) if s.strip()]


def test_default_size_profile_is_eval_matched(tmp_path: Path) -> None:
    parsed = build_parser().parse_args([])
    assert parsed.size_profile == "eval_matched"

    stage = next(s for s in STAGES if s["name"] == "build-training-batch")
    assert stage["input_schema"]["properties"]["size_profile"]["default"] == "eval_matched"

    out_dir = tmp_path / "default_size_profile"
    manifest = build_curriculum_dataset(
        seed=42,
        pairs_per_theory=1,
        pairs_per_motif=0,
        theories=("step_precedence",),
        output_dir=out_dir,
    )
    assert manifest["size_profile"] == "eval_matched"


def test_balanced_structural_synthesizers_opt_in_and_default_compat() -> None:
    # Default balanced_twin=False preserves append-1 behavior.
    sp_sat_d, sp_unsat_d = synthesize_step_precedence_pair(
        target_n=5, target_N_ord=(2, 20), seed=3
    )
    assert len(sp_unsat_d["dependencies"]) == len(sp_sat_d["dependencies"]) + 1

    bcl_sat_d, bcl_unsat_d = synthesize_binary_clause_logic_pair(n=4, seed=3)
    assert len(bcl_unsat_d["clauses"]) == len(bcl_sat_d["clauses"]) + 1

    tcl_sat_d, tcl_unsat_d = synthesize_temporal_clause_logic_pair(n=3, horizon=2, seed=3)
    assert len(tcl_unsat_d["clauses"]) == len(tcl_sat_d["clauses"]) + 1

    # Opt-in balanced_twin=True guarantees exact edge/clause parity and certified UNSAT.
    sp_theory = StepPrecedenceTheory()
    for seed in range(3):
        sp_sat, sp_unsat = synthesize_step_precedence_pair(
            target_n=5, target_N_ord=(2, 30), seed=seed, balanced_twin=True
        )
        assert sp_sat["sat"] is True and sp_unsat["sat"] is False
        assert len(sp_unsat["dependencies"]) == len(sp_sat["dependencies"])
        assert sp_unsat["unsat_certificate"]["type"] == "cycle"
        assert sp_theory.solve(sp_sat).sat is True
        assert sp_theory.solve(sp_unsat).sat is False

        bcl_sat, bcl_unsat = synthesize_binary_clause_logic_pair(
            n=5, seed=seed, balanced_twin=True
        )
        assert verify_binary_clause_logic_candidate(bcl_sat) == (True, "")
        assert verify_binary_clause_logic_candidate(bcl_unsat) == (True, "")
        assert len(bcl_unsat["clauses"]) == len(bcl_sat["clauses"])
        assert Counter(c["type"] for c in bcl_unsat["clauses"]) == Counter(
            c["type"] for c in bcl_sat["clauses"]
        )

        tcl_sat, tcl_unsat = synthesize_temporal_clause_logic_pair(
            n=3, horizon=2, seed=seed, balanced_twin=True
        )
        assert verify_temporal_clause_logic_candidate(tcl_sat) == (True, "")
        assert verify_temporal_clause_logic_candidate(tcl_unsat) == (True, "")
        assert len(tcl_unsat["clauses"]) == len(tcl_sat["clauses"])
        assert Counter(c["type"] for c in tcl_unsat["clauses"]) == Counter(
            c["type"] for c in tcl_sat["clauses"]
        )
        assert len({item["step"] for item in tcl_unsat["contradiction_scc"]}) >= 2


def test_training_batch_structural_twins_balanced_sentences_and_oracles(
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "balanced_structural_batch"
    theories = ("step_precedence", "binary_clause_logic", "temporal_clause_logic")
    manifest = build_curriculum_dataset(
        seed=42,
        pairs_per_theory=4,
        pairs_per_motif=0,
        theories=theories,
        levels=(2,),
        include_rlvr_fields=True,
        require_unsat_cert=True,
        output_dir=out_dir,
    )
    assert manifest["total_records"] == 24
    assert manifest["size_profile"] == "eval_matched"

    records = _read_all_records(out_dir, manifest)
    pairs: dict[str, dict[bool, dict[str, Any]]] = {}
    for rec in records:
        pairs.setdefault(rec["pair_id"], {})[rec["sat"]] = rec
        reward_res = score_completion(rec, rec["oracle_response"], require_unsat_cert=True)
        assert reward_res.reward == 1.0 and reward_res.passed is True

    assert len(pairs) == 12
    for pair_id, pair in sorted(pairs.items()):
        sat_rec, unsat_rec = pair[True], pair[False]
        theory = sat_rec["theory"]
        sents_sat = _split_prose_sentences(sat_rec["prose"])
        sents_unsat = _split_prose_sentences(unsat_rec["prose"])
        assert len(sents_sat) == len(sents_unsat), (
            f"{pair_id} ({theory}): L2 sentence count mismatch "
            f"{len(sents_sat)} != {len(sents_unsat)}"
        )
        if theory == "step_precedence":
            assert len(sat_rec["spec"]["dependencies"]) == len(
                unsat_rec["spec"]["dependencies"]
            )
            assert unsat_rec["spec"]["unsat_certificate"]["type"] == "cycle"
        elif theory == "binary_clause_logic":
            assert len(sat_rec["spec"]["clauses"]) == len(unsat_rec["spec"]["clauses"])
            assert Counter(c["type"] for c in sat_rec["spec"]["clauses"]) == Counter(
                c["type"] for c in unsat_rec["spec"]["clauses"]
            )
            assert verify_binary_clause_logic_candidate(sat_rec["spec"]) == (True, "")
            assert verify_binary_clause_logic_candidate(unsat_rec["spec"]) == (True, "")
        else:
            assert len(sat_rec["spec"]["clauses"]) == len(unsat_rec["spec"]["clauses"])
            assert Counter(c["type"] for c in sat_rec["spec"]["clauses"]) == Counter(
                c["type"] for c in unsat_rec["spec"]["clauses"]
            )
            assert verify_temporal_clause_logic_candidate(sat_rec["spec"]) == (True, "")
            assert verify_temporal_clause_logic_candidate(unsat_rec["spec"]) == (True, "")

    audit = audit_dataset([out_dir], verify_oracles=True, strict=True)
    assert audit["ok"] is True
    assert audit["findings"] == []


# (synthesizer attribute patched in build_curriculum_dataset, requested-size keyword)
_SIZE_REQUEST: dict[str, tuple[str, str]] = {
    "critical_path_scheduling": ("synthesize_critical_path_scheduling_pair", "target_n"),
    "weighted_exclusion": ("synthesize_weighted_exclusion_pair", "n_entities"),
    "parallel_workflow_cover": ("synthesize_parallel_workflow_cover_pair", "n"),
    "bipartite_vertex_cover": ("synthesize_bipartite_vertex_cover_pair", "n_vertices"),
    "pair_exclusion": ("synthesize_pair_exclusion_pair", "target_tau"),
    "step_precedence": ("synthesize_step_precedence_pair", "target_n"),
    "binary_clause_logic": ("synthesize_binary_clause_logic_pair", "n"),
    "temporal_clause_logic": ("synthesize_temporal_clause_logic_pair", "n"),
}


class _RequestCapturedError(Exception):
    pass


@pytest.fixture
def capture_request(monkeypatch: pytest.MonkeyPatch) -> Callable[..., dict[str, Any]]:
    """Return a function giving the synthesizer kwargs a profile requests, without solving."""
    captured: dict[str, Any] = {}

    def _stub(**kwargs: Any) -> None:
        captured.clear()
        captured.update(kwargs)
        raise _RequestCapturedError

    for attr, _ in _SIZE_REQUEST.values():
        monkeypatch.setattr(bcd, attr, _stub)

    def _capture(
        theory: str,
        profile: str,
        seed: int,
        slack: int = 0,
        deficit: int = 1,
        check_nontriviality: bool = True,
    ) -> dict[str, Any]:
        rng = random.Random(seed)
        with pytest.raises(_RequestCapturedError):
            if theory in bcd.SCALAR_THEORIES:
                bcd._synthesize_scalar_theory_pair(
                    theory,
                    rng,
                    slack,
                    deficit,
                    check_nontriviality=check_nontriviality,
                    size_profile=profile,
                )
            else:
                bcd._synthesize_structural_theory_pair(theory, rng, size_profile=profile)
        return {**captured, "next_rng": rng.random()}

    return _capture


def _assert_gate4_clean(sat_spec: dict[str, Any], unsat_spec: dict[str, Any]) -> None:
    theory = load_theory(sat_spec["theory"])
    assert theory.scalar_bound(sat_spec) < theory.trivial_sat_bound(sat_spec)
    assert theory.scalar_bound(unsat_spec) >= theory.trivial_unsat_bound(unsat_spec)


def _assert_sat_unsat_twins(sat_spec: dict[str, Any], unsat_spec: dict[str, Any]) -> None:
    theory = load_theory(sat_spec["theory"])
    assert theory.solve(sat_spec).sat is True
    assert theory.solve(unsat_spec).sat is False


def _frontier_prompt_limit(theory: str) -> int:
    if theory == "bipartite_vertex_cover":
        return _FRONTIER_COVER_PROMPT_CHARS
    return _FRONTIER_PROMPT_CHARS


def _assert_frontier_shape(spec: dict[str, Any]) -> None:
    theory = spec["theory"]
    if theory == "bipartite_vertex_cover":
        assert 24 <= len(spec["vertices"]) <= 26
        assert 7 <= spec["tau"] <= 12
        degrees = Counter(v for edge in spec["edges"] for v in edge)
        assert min(degrees[v] for v in spec["vertices"]) >= 3
    elif theory == "weighted_exclusion":
        assert 16 <= len(spec["entities"]) <= 18
        assert 14.0 <= spec["cut_weight"] <= 53.0
        degrees = Counter(v for edge in spec["conflicts"] for v in edge)
        assert min(degrees[v] for v in spec["entities"]) >= 3
    elif theory == "critical_path_scheduling":
        assert 12 <= len(spec["entities"]) <= 16
        assert 20 <= spec["critical_path_length"] <= 36
        assert max(spec["durations"].values()) > 4
    elif theory == "parallel_workflow_cover":
        assert 22 <= len(spec["entities"]) <= 28
    elif theory == "pair_exclusion":
        tau = len(nx.max_weight_matching(nx.Graph(spec["predation"]), maxcardinality=True))
        assert 3 <= tau <= 6
        assert 14 <= len(spec["objects"]) <= 15
    elif theory == "step_precedence":
        assert 15 <= len(spec["entities"]) <= 16
    elif theory == "binary_clause_logic":
        assert 12 <= len(spec["propositions"]) <= 16
    else:
        assert theory == "temporal_clause_logic"
        assert 7 <= len(spec["propositions"]) <= 8
        assert spec["horizon"] == 4
        assert 35 <= len(spec["clauses"]) <= 60


def test_frontier_batch_all_theories(tmp_path: Path) -> None:
    kwargs: dict[str, Any] = {
        "seed": 5,
        "pairs_per_theory": 2,
        "pairs_per_motif": 0,
        "levels": (2,),
        "slack_range": (0, 1),
        "deficit_range": (1, 1),
        "size_profile": "frontier",
        "include_rlvr_fields": True,
        "prompt_style": "reasoning_json",
    }
    out_dir = tmp_path / "frontier"
    manifest = build_curriculum_dataset(output_dir=out_dir, **kwargs)
    assert manifest["size_profile"] == "frontier"
    assert manifest["counts_by_slice"] == {f"single_theory:{t}": 4 for t in ALL_SINGLE_THEORIES}

    records = _read_all_records(out_dir, manifest)
    pairs: dict[str, dict[bool, dict[str, Any]]] = {}
    for rec in records:
        pairs.setdefault(rec["pair_id"], {})[rec["sat"]] = rec
        _assert_frontier_shape(rec["spec"])
        assert len(rec["prompt"]) <= _frontier_prompt_limit(rec["theory"])
    assert len(pairs) == 16
    for pair in pairs.values():
        sat_spec, unsat_spec = pair[True]["spec"], pair[False]["spec"]
        _assert_sat_unsat_twins(sat_spec, unsat_spec)
        if pair[True]["theory"] in bcd.SCALAR_THEORIES:
            _assert_gate4_clean(sat_spec, unsat_spec)

    # Includes solver, certificate, prompt and oracle re-verification of every record.
    audit = audit_dataset([out_dir], verify_oracles=True, strict=True)
    assert audit["ok"] is True
    assert audit["findings"] == []

    rebuilt_dir = tmp_path / "rebuilt"
    rebuilt_manifest = build_curriculum_dataset(output_dir=rebuilt_dir, **kwargs)
    rebuilt = _read_all_records(rebuilt_dir, rebuilt_manifest)
    for rec in records + rebuilt:
        if rec["theory"] == "pair_exclusion":
            # Z3 may return a different valid plan on each call, for every size profile.
            del rec["oracle_response"]
    assert rebuilt == records


@pytest.mark.parametrize("theory", ALL_SINGLE_THEORIES)
def test_frontier_requests_larger_sizes_than_default(
    theory: str, capture_request: Callable[..., dict[str, Any]]
) -> None:
    size_key = _SIZE_REQUEST[theory][1]
    if theory == "step_precedence":
        # The default bound of 30 orderings would keep only near-total orders at these sizes.
        assert capture_request(theory, "frontier", 0)["target_N_ord"] == (2, 1000)
    for slack in range(4):
        for deficit in range(1, 5):
            default, frontier = (
                [capture_request(theory, p, s, slack, deficit)[size_key] for s in range(40)]
                for p in ("default", "frontier")
            )
            if theory == "parallel_workflow_cover":
                # Ranges overlap; both ends must move up.
                assert min(frontier) > min(default)
                assert max(frontier) > max(default)
            elif theory == "pair_exclusion":
                # tau + slack is capped at 6 (search cost) unless the lowest tau is already
                # above that. With slack every pair takes the highest value. Without, the
                # lowest two are spread, and the highest too at deficit 1.
                low = max(3, 2 * deficit)
                high = max(low, 6 - slack)
                allowed = {high}
                if slack == 0 and high > low:
                    allowed = {low, low + 1, high} if deficit == 1 else {low, low + 1}
                for taus in (default, frontier):
                    assert set(taus) == allowed
                objects = [
                    sum(capture_request(theory, p, s, slack, deficit)["n_objects"]
                        for s in range(40))
                    for p in ("default", "frontier")
                ]
                assert objects[1] > objects[0] or low + slack > 6 and objects[1] == objects[0]
            else:
                assert min(frontier) > max(default)
            if theory not in bcd.SCALAR_THEORIES:
                return


def test_small_size_profiles_keep_their_recorded_requests(
    capture_request: Callable[..., dict[str, Any]],
) -> None:
    # A change here changes the puzzles that a fixed seed gives in these two profiles. If
    # that is intended, document it and record the new digest.
    requests = [
        [theory, profile, seed, slack, deficit, check,
         capture_request(theory, profile, seed, slack, deficit, check)]
        for theory in ALL_SINGLE_THEORIES
        for profile in ("default", "eval_matched")
        for seed in range(5)
        for slack in range(3)
        for deficit in (1, 2, 3)
        for check in (True, False)
    ]
    payload = json.dumps(requests, sort_keys=True).encode("ascii")
    assert hashlib.sha256(payload).hexdigest() == _EXISTING_PROFILE_REQUESTS_SHA256


@pytest.mark.parametrize("check_nontriviality", [True, False])
@pytest.mark.parametrize(("slack", "deficit"), [(2, 2), (5, 1), (0, 6), (3, 4)])
def test_frontier_supports_larger_slack_and_deficit(
    slack: int, deficit: int, check_nontriviality: bool
) -> None:
    for theory in bcd.SCALAR_THEORIES:
        if theory == "pair_exclusion":  # Exponential here for every profile.
            continue
        for seed in range(2):
            sat_spec, unsat_spec = bcd._synthesize_scalar_theory_pair(
                theory,
                random.Random(seed),
                slack,
                deficit,
                check_nontriviality=check_nontriviality,
                size_profile="frontier",
            )
            _assert_sat_unsat_twins(sat_spec, unsat_spec)
            solver = load_theory(theory)
            assert solver.scalar_bound(sat_spec) - solver.scalar_bound(unsat_spec) == (
                slack + deficit
            )
            if check_nontriviality:
                _assert_gate4_clean(sat_spec, unsat_spec)


@pytest.mark.parametrize("profile", ["default", "eval_matched", "frontier"])
def test_pair_exclusion_object_count_does_not_reveal_the_verdict(
    profile: str, capture_request: Callable[..., dict[str, Any]]
) -> None:
    pairs = []
    for seed in range(400):
        for slack in range(3):
            for deficit in (1, 2):
                request = capture_request("pair_exclusion", profile, seed, slack, deficit)
                assert request["varied_degrees"] is True
                pairs.append((request["n_objects"], request["target_tau"], slack, deficit))
    # The object count is drawn alike for every slack and deficit.
    for slack in range(3):
        for deficit in (1, 2):
            counts = {n for n, _, s, d in pairs if (s, d) == (slack, deficit)}
            assert counts == ({14, 15} if profile == "frontier" else {14})
    # Without slack, the optimum varies for either deficit. A single value would let an
    # estimate of the optimum settle every puzzle.
    for deficit, taus in ((1, {3, 4, 6}), (2, {4, 5})):
        assert {tau for _, tau, s, d in pairs if (s, d) == (0, deficit)} == taus
    # Best cut-off on capacity - (n_objects - 2) // 2, which used to be right every time.
    # Gate 4 puts the lowest reachable accuracy at 14-15 objects and tau >= 3 at 0.83.
    # Spreading the optimum without slack adds about 0.03.
    sat = [tau + s - (n - 2) // 2 for n, tau, s, _ in pairs]
    unsat = [tau - d - (n - 2) // 2 for n, tau, _, d in pairs]
    best = max(
        (sum(x >= cut for x in sat) + sum(x < cut for x in unsat)) / (2 * len(pairs))
        for cut in range(-6, 2)
    )
    assert best <= 0.86


def test_frontier_pair_exclusion_without_nontriviality_needs_no_catalog() -> None:
    # Unchecked slack=0, deficit=1 must not look up the catalogs, which stop at 10 objects.
    for seed in range(2):
        sat_spec, unsat_spec = bcd._synthesize_scalar_theory_pair(
            "pair_exclusion",
            random.Random(seed),
            0,
            1,
            check_nontriviality=False,
            size_profile="frontier",
        )
        assert 3 <= sat_spec["tau"] <= 6
        assert load_theory("pair_exclusion").solve(sat_spec).sat is True
        assert unsat_spec["capacity"] == sat_spec["tau"] - 1


@pytest.mark.parametrize(
    ("theories", "pairs"),
    [
        (("bipartite_vertex_cover", "weighted_exclusion", "temporal_clause_logic"), 12),
        (("parallel_workflow_cover",), 3),
    ],
)
def test_frontier_caps_prompt_length_at_default_ranges(
    tmp_path: Path, theories: tuple[str, ...], pairs: int
) -> None:
    out_dir = tmp_path / "wide_slack"
    manifest = build_curriculum_dataset(
        seed=7,
        pairs_per_theory=pairs,
        pairs_per_motif=0,
        theories=theories,
        levels=(2,),
        slack_range=(2, 2),
        deficit_range=(1, 2),
        size_profile="frontier",
        include_rlvr_fields=True,
        prompt_style="reasoning_json",
        output_dir=out_dir,
    )
    for rec in _read_all_records(out_dir, manifest):
        assert len(rec["prompt"]) <= _frontier_prompt_limit(rec["theory"]), rec["record_id"]
        if rec["theory"] == "parallel_workflow_cover":
            assert 24 <= len(rec["spec"]["entities"]) <= 32


@pytest.mark.parametrize("profile", ["eval_matched", "default", "frontier"])
def test_parallel_workflow_cover_draws_width_and_task_count_independently(
    profile: str, capture_request: Callable[..., dict[str, Any]]
) -> None:
    for slack in range(5):
        for deficit in range(1, 5):
            tasks: dict[int, set[int]] = {}
            for seed in range(400):
                request = capture_request(
                    "parallel_workflow_cover", profile, seed, slack, deficit
                )
                assert request["randomize_trap_shape"] is True
                tasks.setdefault(request["target_antichain_size"], set()).add(request["n"])
            assert len(tasks) >= 2
            assert min(tasks) >= deficit + 2
            assert len({(min(ns), max(ns)) for ns in tasks.values()}) == 1


@pytest.mark.parametrize("profile", ["eval_matched", "default", "frontier"])
@pytest.mark.parametrize("theory", ALL_SINGLE_THEORIES)
def test_theme_names_cover_the_largest_puzzle_at_default_ranges(
    capture_request: Callable[..., dict[str, Any]], theory: str, profile: str
) -> None:
    # A theme that runs out of names repeats them with a suffix, as in OpticBench_2.
    size_key = "n_objects" if theory == "pair_exclusion" else _SIZE_REQUEST[theory][1]
    size = max(
        capture_request(theory, profile, seed, slack, deficit)[size_key]
        for seed in range(60)
        for slack in (0, 1, 2)
        for deficit in (1, 2)
    )
    spec = {"theory": theory, "entities": [f"e{i}" for i in range(size)]}
    for theme in ("lab_protocol", "logistics", "server_ops"):
        names = load_theme_data(theory, theme, spec, strict=True)["name_map"].values()
        assert len(names) == size
        assert not [name for name in names if "_" in name]


def test_staggered_optima_chain_sat_bounds_to_unsat_bounds() -> None:
    assert bcd._staggered_optima(2, 10, 2, 2) == [4, 8]
    assert bcd._staggered_optima(2, 9, 0, 2) == [4, 6, 8, 5, 7, 9]
    # The range grows when not even one step fits.
    assert bcd._staggered_optima(4, 6, 3, 4) == [8]
    for slack in range(4):
        for deficit in range(1, 5):
            optima = bcd._staggered_optima(2, 20, slack, deficit)
            assert min(optima) - deficit == 2 and max(optima) + slack == 20


@pytest.mark.parametrize(("slack", "pairs", "max_accuracy"), [(0, 50, 0.72), (1, 50, 0.76)])
def test_frontier_source_and_sink_counts_do_not_reveal_the_verdict(
    slack: int, pairs: int, max_accuracy: float
) -> None:
    # Best threshold on workers - max(sources, sinks). Plain random DAGs reach about 0.85 at
    # slack 0 and 0.96 at slack 1. The budget alone already gives about 0.58 and 0.63.
    rng = random.Random(11)
    margins: list[tuple[int, bool]] = []
    for i in range(pairs):
        for spec in bcd._synthesize_scalar_theory_pair(
            "parallel_workflow_cover",
            rng,
            slack,
            1 + i % 2,
            check_nontriviality=True,
            size_profile="frontier",
        ):
            deps = spec["dependencies"]
            sources = set(spec["entities"]) - {v for _, v in deps}
            sinks = set(spec["entities"]) - {u for u, _ in deps}
            margins.append((spec["workers"] - max(len(sources), len(sinks)), spec["sat"]))
    accuracy = max(
        sum((margin >= cut) == sat for margin, sat in margins) / len(margins)
        for cut in {margin for margin, _ in margins}
    )
    assert accuracy <= max_accuracy


def test_frontier_temporal_twins_name_the_same_slots() -> None:
    rng = random.Random(11)
    for _ in range(25):
        twins = bcd._synthesize_structural_theory_pair(
            "temporal_clause_logic", rng, size_profile="frontier"
        )
        _assert_sat_unsat_twins(*twins)
        mentions, shapes = [], []
        for spec in twins:
            literals = [
                [c["lit"]] if c["type"] == "assertion"
                else [c["ante"], c["cons"]] if c["type"] == "implication"
                else c["literals"]
                for c in spec["clauses"]
            ]
            # Same slots in the same places, so only polarity separates the twins.
            mentions.append([[(lit["var"], lit.get("step")) for lit in lits] for lits in literals])
            shapes.append([c["type"] for c in spec["clauses"]])
        assert mentions[0] == mentions[1]
        assert shapes[0] == shapes[1]
        named = {slot for lits in mentions[0] for slot in lits if slot[1] is not None}
        assert len(named) == len(twins[0]["propositions"]) * (twins[0]["horizon"] + 1)


def test_frontier_leaves_macro_dag_units_unchanged(tmp_path: Path) -> None:
    shards = [
        build_curriculum_dataset(
            seed=42,
            pairs_per_theory=0,
            pairs_per_motif=1,
            motifs=("linear_2", "negative_scale"),
            size_profile=profile,
            output_dir=tmp_path / profile,
        )["shards"]
        for profile in ("eval_matched", "frontier")
    ]
    assert shards[0] == shards[1]


def test_size_profile_choices_agree_across_cli_schema_and_builder(tmp_path: Path) -> None:
    action = next(a for a in build_parser()._actions if a.dest == "size_profile")
    assert action.choices is not None
    choices = list(action.choices)
    assert choices == ["default", "eval_matched", "frontier"]
    assert set(choices) == bcd._VALID_SIZE_PROFILES
    assert "MacroDAG" in str(action.help)

    stage = next(s for s in STAGES if s["name"] == "build-training-batch")
    schema_in = stage["input_schema"]["properties"]["size_profile"]
    assert schema_in["enum"] == choices
    assert "MacroDAG" in schema_in["description"]
    assert stage["output_schema"]["properties"]["size_profile"]["enum"] == choices

    out_dir = tmp_path / "cli_frontier"
    argv = ["--size-profile", "frontier", "--theories", "binary_clause_logic"]
    argv += ["--pairs-per-theory", "1", "--pairs-per-motif", "0", "--output-dir", str(out_dir)]
    assert bcd.main(argv) == 0
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["size_profile"] == "frontier"

