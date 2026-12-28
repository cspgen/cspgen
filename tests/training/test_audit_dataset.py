"""Tests for scripts/training/audit_dataset.py."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from scripts.training.audit_dataset import (
    audit_dataset,
    build_parser,
    render_markdown_audit,
)
from scripts.training.build_curriculum_dataset import build_curriculum_dataset
from theories.base import load_theory
from theories.dedup import fingerprint_spec

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _write_jsonl_and_update_manifest(
    batch_dir: Path,
    shard_filename: str,
    records: list[dict[str, Any]],
) -> None:
    shard_path = batch_dir / shard_filename
    content = "".join(json.dumps(rec, ensure_ascii=True) + "\n" for rec in records)
    shard_path.write_text(content, encoding="utf-8")

    manifest_path = batch_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for shard_info in manifest["shards"]:
        if shard_info["filename"] == shard_filename:
            shard_info["count"] = len(records)
            shard_info["sha256"] = hashlib.sha256(content.encode("utf-8")).hexdigest()
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "cspgen", "audit-dataset", *args],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def test_build_parser_side_effect_free() -> None:
    parser = build_parser()
    ns = parser.parse_args(["batch_dir", "--verify-oracles", "--strict", "--json"])
    assert ns.inputs == ["batch_dir"]
    assert ns.verify_oracles is True
    assert ns.strict is True
    assert ns.json is True


def test_fresh_raw_batch_with_rlvr_fields_passes_audit_and_cli(tmp_path: Path) -> None:
    batch_dir = tmp_path / "raw_batch"
    manifest = build_curriculum_dataset(
        seed=42,
        pairs_per_theory=1,
        pairs_per_motif=1,
        include_rlvr_fields=True,
        output_dir=batch_dir,
    )
    assert manifest["total_records"] == 36

    report = audit_dataset([batch_dir], verify_oracles=True, strict=True, repo_root=_REPO_ROOT)
    assert report["ok"] is True
    assert report["status"] == "PASS"
    assert report["error_code"] is None
    assert report["findings"] == []
    assert report["integrity"]["passed"] is True
    assert report["leakage"]["passed"] is True
    assert report["telemetry"]["total_records"] == 36
    assert report["telemetry"]["sat_count"] == 18
    assert report["telemetry"]["unsat_count"] == 18
    assert report["telemetry"]["sat_ratio"] == 0.5
    assert report["telemetry"]["cliff_margins"]["violation_count"] == 0
    assert report["oracle_verification"] is not None
    assert report["oracle_verification"]["specs_verified"] == 36
    assert report["oracle_verification"]["specs_failed"] == 0
    assert report["oracle_verification"]["oracles_verified"] == 36
    assert report["oracle_verification"]["oracles_failed"] == 0
    assert report["oracle_verification"]["oracles_skipped"] == 0
    assert report["oracle_verification"]["passed"] is True

    out_json = tmp_path / "audit_report.json"
    out_md = tmp_path / "audit_report.md"
    proc = _run_cli(
        str(batch_dir),
        "--verify-oracles",
        "--strict",
        "--json",
        "--output",
        str(out_json),
        "--markdown-output",
        str(out_md),
    )
    assert proc.returncode == 0, f"CLI failed:\n{proc.stdout}\n{proc.stderr}"
    assert proc.stdout.isascii()
    cli_report = json.loads(proc.stdout)
    assert cli_report["ok"] is True
    assert cli_report["findings"] == []
    assert out_json.read_text(encoding="utf-8").isascii()
    md_text = out_md.read_text(encoding="utf-8")
    assert md_text.isascii()
    assert "# Dataset Audit Report (PASS)" in md_text
    assert render_markdown_audit(report) == md_text


def test_rlvr_sft_chat_and_separate_shards_formats(tmp_path: Path) -> None:
    rlvr_dir = tmp_path / "rlvr_sep"
    build_curriculum_dataset(
        seed=71,
        pairs_per_theory=1,
        pairs_per_motif=1,
        theories=("bipartite_vertex_cover", "binary_clause_logic"),
        motifs=("linear_2", "diamond"),
        export_format="rlvr",
        twin_split="separate_shards",
        output_dir=rlvr_dir,
    )
    rlvr_report = audit_dataset([rlvr_dir], verify_oracles=True, strict=True, repo_root=_REPO_ROOT)
    assert rlvr_report["ok"] is True
    assert rlvr_report["integrity"]["detected_formats"] == {"rlvr": 8}
    assert rlvr_report["oracle_verification"]["specs_verified"] == 8
    assert rlvr_report["oracle_verification"]["oracles_verified"] == 8
    assert rlvr_report["oracle_verification"]["oracles_failed"] == 0

    sft_dir = tmp_path / "sft_sep"
    build_curriculum_dataset(
        seed=71,
        pairs_per_theory=1,
        pairs_per_motif=1,
        theories=("bipartite_vertex_cover", "binary_clause_logic"),
        motifs=("linear_2", "diamond"),
        export_format="sft_chat",
        twin_split="separate_shards",
        output_dir=sft_dir,
    )
    sft_report = audit_dataset([sft_dir], verify_oracles=False, strict=True, repo_root=_REPO_ROOT)
    assert sft_report["ok"] is True
    assert sft_report["integrity"]["detected_formats"] == {"sft_chat": 8}
    assert sft_report["leakage"]["passed"] is True
    assert sft_report["telemetry"]["prose_length"]["chars"]["count"] == 8

    # SFT chat omits oracle metadata by design; skipped scores are not warnings.
    sft_oracle_non_strict = audit_dataset([sft_dir], verify_oracles=True, strict=False, repo_root=_REPO_ROOT)
    assert sft_oracle_non_strict["ok"] is True
    assert sft_oracle_non_strict["oracle_verification"]["oracles_skipped"] == 8
    assert not any(f["code"] == "oracle_response_missing" for f in sft_oracle_non_strict["findings"])

    sft_oracle_strict = audit_dataset([sft_dir], verify_oracles=True, strict=True, repo_root=_REPO_ROOT)
    assert sft_oracle_strict["ok"] is True
    assert sft_oracle_strict["findings"] == []
    assert sft_oracle_strict["oracle_verification"]["oracles_skipped"] == 8
    assert sft_oracle_strict["oracle_verification"]["oracles_verified"] == 0

    proc = _run_cli(str(sft_dir), "--verify-oracles", "--strict", "--json")
    assert proc.returncode == 0, f"CLI failed:\n{proc.stdout}\n{proc.stderr}"
    assert json.loads(proc.stdout)["ok"] is True


def test_empty_manifest_and_loose_files_and_spec_dirs(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty_batch"
    build_curriculum_dataset(
        seed=17,
        pairs_per_theory=0,
        pairs_per_motif=0,
        output_dir=empty_dir,
    )
    empty_report = audit_dataset([empty_dir], verify_oracles=True, strict=True, repo_root=_REPO_ROOT)
    assert empty_report["ok"] is True
    assert empty_report["telemetry"]["total_records"] == 0
    assert empty_report["telemetry"]["sat_ratio"] is None
    assert empty_report["findings"] == []

    # Loose non-held-out specs extracted from a fresh raw batch into a directory without manifest.json
    src_dir = tmp_path / "src_batch"
    build_curriculum_dataset(
        seed=99,
        pairs_per_theory=1,
        pairs_per_motif=0,
        theories=("bipartite_vertex_cover",),
        output_dir=src_dir,
    )
    recs = _read_jsonl(src_dir / "shard_0000.jsonl")
    loose_dir = tmp_path / "loose_specs"
    loose_dir.mkdir()
    for idx, rec in enumerate(recs):
        (loose_dir / f"spec_{idx}.json").write_text(
            json.dumps(rec["spec"], indent=2, ensure_ascii=True),
            encoding="utf-8",
        )
    loose_report = audit_dataset([loose_dir], verify_oracles=True, strict=False, repo_root=_REPO_ROOT)
    assert loose_report["ok"] is True
    assert loose_report["telemetry"]["total_records"] == 2
    assert loose_report["oracle_verification"]["specs_verified"] == 2
    assert any(f["code"] == "oracle_response_missing" for f in loose_report["findings"])

    # Loose catalog file (catalogs/bipartite_vertex_cover/canonical.json) extracts main + unsat_twin specs
    catalog_report = audit_dataset(
        [_REPO_ROOT / "catalogs" / "bipartite_vertex_cover" / "canonical.json"],
        verify_oracles=False,
        strict=False,
        repo_root=_REPO_ROOT,
    )
    assert catalog_report["ok"] is False
    assert catalog_report["telemetry"]["total_records"] == 20
    assert catalog_report["leakage"]["held_out_leaks"] == 20
    assert sum(1 for f in catalog_report["findings"] if f["code"] == "held_out_leak") == 20


def test_canary_shard_sha256_mismatch(tmp_path: Path) -> None:
    batch_dir = tmp_path / "bad_sha"
    build_curriculum_dataset(
        seed=11,
        pairs_per_theory=1,
        pairs_per_motif=0,
        theories=("step_precedence",),
        output_dir=batch_dir,
    )
    shard_path = batch_dir / "shard_0000.jsonl"
    shard_path.write_text(
        shard_path.read_text(encoding="utf-8") + "\n",
        encoding="utf-8",
    )

    report = audit_dataset([batch_dir], repo_root=_REPO_ROOT)
    assert report["ok"] is False
    assert report["status"] == "FAIL"
    assert report["error_code"] == "AUDIT_FAILED"
    assert any(f["code"] == "shard_sha256_mismatch" for f in report["findings"])

    proc = _run_cli(str(batch_dir), "--json")
    assert proc.returncode == 1
    cli_json = json.loads(proc.stdout)
    assert cli_json["ok"] is False
    assert any(f["code"] == "shard_sha256_mismatch" for f in cli_json["findings"])


def test_canary_held_out_catalog_leak(tmp_path: Path) -> None:
    batch_dir = tmp_path / "catalog_leak"
    build_curriculum_dataset(
        seed=12,
        pairs_per_theory=1,
        pairs_per_motif=0,
        theories=("bipartite_vertex_cover",),
        output_dir=batch_dir,
    )
    records = _read_jsonl(batch_dir / "shard_0000.jsonl")
    leaked_spec = json.loads(
        (_REPO_ROOT / "catalogs" / "bipartite_vertex_cover" / "canonical.json").read_text(
            encoding="utf-8"
        )
    )[0]
    fp = fingerprint_spec(leaked_spec)
    records[0]["spec"] = leaked_spec
    records[0]["dedup_hash"] = fp.dedup_hash
    records[0]["structure_hash"] = fp.structure_hash
    records[0]["exact_hash"] = fp.exact_hash
    _write_jsonl_and_update_manifest(batch_dir, "shard_0000.jsonl", records)

    report = audit_dataset([batch_dir], repo_root=_REPO_ROOT)
    assert report["ok"] is False
    assert report["leakage"]["held_out_leaks"] >= 1
    leaks = [f for f in report["findings"] if f["code"] == "held_out_leak"]
    assert leaks
    assert "catalogs/bipartite_vertex_cover/canonical.json" in str(leaks[0]["held_out_source"])

    proc = _run_cli(str(batch_dir))
    assert proc.returncode == 1


def test_canary_held_out_macro_dag_leak(tmp_path: Path) -> None:
    batch_dir = tmp_path / "macro_leak"
    build_curriculum_dataset(
        seed=13,
        pairs_per_theory=0,
        pairs_per_motif=1,
        motifs=("linear_2",),
        output_dir=batch_dir,
    )
    records = _read_jsonl(batch_dir / "shard_0000.jsonl")
    leaked_spec = json.loads(
        (_REPO_ROOT / "generated" / "macro_dag" / "linear_t11_t12b_sat.json").read_text(
            encoding="utf-8"
        )
    )
    fp = fingerprint_spec(leaked_spec)
    records[0]["spec"] = leaked_spec
    records[0]["dedup_hash"] = fp.dedup_hash
    records[0]["structure_hash"] = fp.structure_hash
    records[0]["exact_hash"] = fp.exact_hash
    _write_jsonl_and_update_manifest(batch_dir, "shard_0000.jsonl", records)

    report = audit_dataset([batch_dir], repo_root=_REPO_ROOT)
    assert report["ok"] is False
    leaks = [f for f in report["findings"] if f["code"] == "held_out_leak"]
    assert leaks
    assert "generated/macro_dag/linear_t11_t12b_sat.json" in str(leaks[0]["held_out_source"])


def test_canary_intra_dataset_duplicate_and_hash_mismatch(tmp_path: Path) -> None:
    batch_dir = tmp_path / "dup_batch"
    build_curriculum_dataset(
        seed=14,
        pairs_per_theory=2,
        pairs_per_motif=0,
        theories=("bipartite_vertex_cover",),
        output_dir=batch_dir,
    )
    records = _read_jsonl(batch_dir / "shard_0000.jsonl")
    records[2]["spec"] = records[0]["spec"]
    records[2]["dedup_hash"] = records[0]["dedup_hash"]
    records[2]["structure_hash"] = records[0]["structure_hash"]
    records[2]["exact_hash"] = records[0]["exact_hash"]
    records[3]["dedup_hash"] = "0" * 64
    _write_jsonl_and_update_manifest(batch_dir, "shard_0000.jsonl", records)

    report = audit_dataset([batch_dir], repo_root=_REPO_ROOT)
    assert report["ok"] is False
    codes = {f["code"] for f in report["findings"]}
    assert "intra_dataset_duplicate" in codes
    assert "hash_mismatch" in codes


def test_canary_gate4_cliff_violation(tmp_path: Path) -> None:
    batch_dir = tmp_path / "cliff_batch"
    build_curriculum_dataset(
        seed=15,
        pairs_per_theory=1,
        pairs_per_motif=0,
        theories=("bipartite_vertex_cover",),
        output_dir=batch_dir,
    )
    records = _read_jsonl(batch_dir / "shard_0000.jsonl")
    th = load_theory("bipartite_vertex_cover")
    sat_rec = next(r for r in records if r["sat"] is True)
    sat_spec = sat_rec["spec"]
    u_triv = th.trivial_sat_bound(sat_spec)
    sat_spec["k"] = u_triv
    fp = fingerprint_spec(sat_spec)
    sat_rec["dedup_hash"] = fp.dedup_hash
    sat_rec["structure_hash"] = fp.structure_hash
    sat_rec["exact_hash"] = fp.exact_hash
    _write_jsonl_and_update_manifest(batch_dir, "shard_0000.jsonl", records)

    report = audit_dataset([batch_dir], verify_oracles=False, repo_root=_REPO_ROOT)
    assert report["ok"] is False
    assert report["telemetry"]["cliff_margins"]["violation_count"] == 1
    assert any(f["code"] == "gate4_cliff_violation" for f in report["findings"])

    proc = _run_cli(str(batch_dir))
    assert proc.returncode == 1


def test_canary_tampered_oracle_response(tmp_path: Path) -> None:
    batch_dir = tmp_path / "tampered_oracle"
    build_curriculum_dataset(
        seed=16,
        pairs_per_theory=1,
        pairs_per_motif=0,
        theories=("bipartite_vertex_cover",),
        include_rlvr_fields=True,
        output_dir=batch_dir,
    )
    records = _read_jsonl(batch_dir / "shard_0000.jsonl")
    records[0]["oracle_response"] = json.dumps(
        {"sat": False, "witness": None, "unsat_certificate": None}
    )
    _write_jsonl_and_update_manifest(batch_dir, "shard_0000.jsonl", records)

    report = audit_dataset([batch_dir], verify_oracles=True, repo_root=_REPO_ROOT)
    assert report["ok"] is False
    assert report["oracle_verification"]["oracles_failed"] == 1
    assert any(f["code"] == "oracle_verification_failed" for f in report["findings"])

    proc = _run_cli(str(batch_dir), "--verify-oracles")
    assert proc.returncode == 1


def test_canary_strict_fails_on_warnings(tmp_path: Path) -> None:
    # 1. unlisted_shard_file warning
    batch_unlisted = tmp_path / "unlisted"
    build_curriculum_dataset(
        seed=18,
        pairs_per_theory=1,
        pairs_per_motif=0,
        theories=("step_precedence",),
        output_dir=batch_unlisted,
    )
    (batch_unlisted / "shard_extra.jsonl").write_text("", encoding="utf-8")

    non_strict = audit_dataset([batch_unlisted], strict=False, repo_root=_REPO_ROOT)
    assert non_strict["ok"] is True
    assert any(
        f["code"] == "unlisted_shard_file" and f["severity"] == "warning"
        for f in non_strict["findings"]
    )

    strict_report = audit_dataset([batch_unlisted], strict=True, repo_root=_REPO_ROOT)
    assert strict_report["ok"] is False
    assert _run_cli(str(batch_unlisted), "--strict").returncode == 1

    # 2. sat_unsat_imbalance warning (separate_shards -> audit only shard_sat_0000.jsonl)
    batch_sep = tmp_path / "imbalanced"
    build_curriculum_dataset(
        seed=19,
        pairs_per_theory=1,
        pairs_per_motif=0,
        theories=("step_precedence",),
        twin_split="separate_shards",
        output_dir=batch_sep,
    )
    sat_only_shard = batch_sep / "shard_sat_0000.jsonl"
    assert audit_dataset([sat_only_shard], strict=False, repo_root=_REPO_ROOT)["ok"] is True
    imbal_strict = audit_dataset([sat_only_shard], strict=True, repo_root=_REPO_ROOT)
    assert imbal_strict["ok"] is False
    assert any(f["code"] == "sat_unsat_imbalance" for f in imbal_strict["findings"])


def test_shard_split_polarity_mismatch_and_duplicate_shard(tmp_path: Path) -> None:
    batch_dir = tmp_path / "split_mismatch"
    build_curriculum_dataset(
        seed=21,
        pairs_per_theory=1,
        pairs_per_motif=0,
        theories=("bipartite_vertex_cover",),
        twin_split="separate_shards",
        output_dir=batch_dir,
    )
    sat_recs = _read_jsonl(batch_dir / "shard_sat_0000.jsonl")
    unsat_recs = _read_jsonl(batch_dir / "shard_unsat_0000.jsonl")
    # Put an UNSAT record inside shard_sat_0000.jsonl
    _write_jsonl_and_update_manifest(batch_dir, "shard_sat_0000.jsonl", unsat_recs)

    report = audit_dataset([batch_dir], repo_root=_REPO_ROOT)
    assert report["ok"] is False
    assert any(f["code"] == "shard_split_polarity_mismatch" for f in report["findings"])
    sat_shard_check = next(
        s for s in report["integrity"]["shard_checks"] if s["filename"] == "shard_sat_0000.jsonl"
    )
    assert sat_shard_check["passed"] is False

    # Restore valid sat shard, then add duplicate shard declaration in manifest.json
    _write_jsonl_and_update_manifest(batch_dir, "shard_sat_0000.jsonl", sat_recs)
    manifest_path = batch_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["shards"].append(dict(manifest["shards"][0]))
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")

    dup_report = audit_dataset([batch_dir], repo_root=_REPO_ROOT)
    assert dup_report["ok"] is False
    assert any(f["code"] == "duplicate_shard_declaration" for f in dup_report["findings"])


def test_sat_polarity_mismatch_raw_and_rlvr(tmp_path: Path) -> None:
    # 1. Raw binary_clause_logic (spec omits 'sat', no oracle_response) flipped under --verify-oracles
    raw_dir = tmp_path / "raw_pol"
    build_curriculum_dataset(
        seed=22,
        pairs_per_theory=1,
        pairs_per_motif=0,
        theories=("binary_clause_logic",),
        include_rlvr_fields=False,
        output_dir=raw_dir,
    )
    raw_recs = _read_jsonl(raw_dir / "shard_0000.jsonl")
    raw_recs[0]["sat"] = not raw_recs[0]["sat"]
    _write_jsonl_and_update_manifest(raw_dir, "shard_0000.jsonl", raw_recs)

    raw_report = audit_dataset([raw_dir], verify_oracles=True, repo_root=_REPO_ROOT)
    assert raw_report["ok"] is False
    assert any(f["code"] == "sat_polarity_mismatch" for f in raw_report["findings"])
    assert raw_report["oracle_verification"]["specs_failed"] >= 1

    # 2. Raw record where spec['sat'] disagrees with top-level record['sat']
    raw_dir2 = tmp_path / "raw_spec_pol"
    build_curriculum_dataset(
        seed=23,
        pairs_per_theory=1,
        pairs_per_motif=0,
        theories=("bipartite_vertex_cover",),
        output_dir=raw_dir2,
    )
    raw_recs2 = _read_jsonl(raw_dir2 / "shard_0000.jsonl")
    raw_recs2[0]["spec"]["sat"] = not raw_recs2[0]["sat"]
    _write_jsonl_and_update_manifest(raw_dir2, "shard_0000.jsonl", raw_recs2)
    raw_report2 = audit_dataset([raw_dir2], verify_oracles=False, repo_root=_REPO_ROOT)
    assert raw_report2["ok"] is False
    assert any(f["code"] == "sat_polarity_mismatch" for f in raw_report2["findings"])

    # 3. RLVR record where metadata['expected_sat'] disagrees with ground_truth['expected_sat']
    rlvr_dir = tmp_path / "rlvr_pol"
    build_curriculum_dataset(
        seed=24,
        pairs_per_theory=1,
        pairs_per_motif=0,
        theories=("bipartite_vertex_cover",),
        export_format="rlvr",
        output_dir=rlvr_dir,
    )
    rlvr_recs = _read_jsonl(rlvr_dir / "shard_0000.jsonl")
    rlvr_recs[0]["metadata"]["expected_sat"] = not rlvr_recs[0]["ground_truth"]["expected_sat"]
    _write_jsonl_and_update_manifest(rlvr_dir, "shard_0000.jsonl", rlvr_recs)
    rlvr_report = audit_dataset([rlvr_dir], verify_oracles=False, repo_root=_REPO_ROOT)
    assert rlvr_report["ok"] is False
    assert any(f["code"] == "sat_polarity_mismatch" for f in rlvr_report["findings"])


def test_unknown_theory_and_malformed_inputs_do_not_crash(tmp_path: Path) -> None:
    # 1. Unknown theory in loose spec -> emits unknown_theory, exits 1 with valid --json
    unknown_spec = tmp_path / "unknown_theory.json"
    unknown_spec.write_text(json.dumps({"theory": "nonexistent_theory", "k": 1}), encoding="utf-8")
    unk_report = audit_dataset([unknown_spec], verify_oracles=True, repo_root=_REPO_ROOT)
    assert unk_report["ok"] is False
    assert any(f["code"] == "unknown_theory" for f in unk_report["findings"])
    proc = _run_cli(str(unknown_spec), "--json")
    assert proc.returncode == 1
    assert json.loads(proc.stdout)["ok"] is False

    # 2. Malformed MacroDAG loose spec (non-list edges) -> invalid_record_schema, no crash
    bad_dag = tmp_path / "bad_dag.json"
    bad_dag.write_text(
        json.dumps({"format": "macro_dag", "unit_specs": {}, "edges": "not_a_list"}),
        encoding="utf-8",
    )
    dag_report = audit_dataset([bad_dag], repo_root=_REPO_ROOT)
    assert dag_report["ok"] is False
    assert any(f["code"] == "invalid_record_schema" for f in dag_report["findings"])

    # 3. Malformed JSON, malformed JSONL, missing input path, and non-ASCII shard bytes
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    bad_jsonl = tmp_path / "bad.jsonl"
    bad_jsonl.write_text('{"a": 1}\n{bad\n', encoding="utf-8")
    non_ascii_batch = tmp_path / "non_ascii_batch"
    build_curriculum_dataset(
        seed=25,
        pairs_per_theory=1,
        pairs_per_motif=0,
        theories=("step_precedence",),
        output_dir=non_ascii_batch,
    )
    (non_ascii_batch / "shard_0000.jsonl").write_bytes(b'{"prose": "\xc3\xa9"}\n')

    malformed_report = audit_dataset(
        [bad_json, bad_jsonl, tmp_path / "does_not_exist.json", non_ascii_batch],
        repo_root=_REPO_ROOT,
    )
    assert malformed_report["ok"] is False
    codes = {f["code"] for f in malformed_report["findings"]}
    assert {"invalid_json", "missing_input_path", "non_ascii_bytes"}.issubset(codes)


def test_macro_dag_unit_gate4_cliff_violation_and_rlvr_telemetry(tmp_path: Path) -> None:
    # RLVR MacroDAG batch should populate sink_slack / sink_deficit from spec.curriculum_metadata
    rlvr_dag_dir = tmp_path / "rlvr_dag"
    build_curriculum_dataset(
        seed=26,
        pairs_per_theory=0,
        pairs_per_motif=1,
        motifs=("linear_2",),
        export_format="rlvr",
        output_dir=rlvr_dag_dir,
    )
    rlvr_report = audit_dataset([rlvr_dag_dir], verify_oracles=True, strict=True, repo_root=_REPO_ROOT)
    assert rlvr_report["ok"] is True
    assert rlvr_report["telemetry"]["slack_distribution"]["count"] >= 1
    assert rlvr_report["telemetry"]["deficit_distribution"]["count"] >= 1

    # Raw MacroDAG batch with tampered unit_specs scalar bound -> gate4_cliff_violation
    raw_dag_dir = tmp_path / "raw_dag_cliff"
    build_curriculum_dataset(
        seed=27,
        pairs_per_theory=0,
        pairs_per_motif=1,
        motifs=("linear_2",),
        output_dir=raw_dag_dir,
    )
    recs = _read_jsonl(raw_dag_dir / "shard_0000.jsonl")
    sat_rec = next(r for r in recs if r["sat"] is True)
    unit_specs = sat_rec["spec"]["unit_specs"]
    target_uid = next(
        uid
        for uid, uspec in unit_specs.items()
        if load_theory(uspec["theory"]).has_scalar_bound()
    )
    target_uspec = unit_specs[target_uid]
    u_triv = load_theory(target_uspec["theory"]).trivial_sat_bound(target_uspec)
    for key in ("k", "capacity", "budget", "deadline", "workers"):
        if key in target_uspec:
            target_uspec[key] = u_triv
    fp = fingerprint_spec(sat_rec["spec"])
    sat_rec["dedup_hash"] = fp.dedup_hash
    sat_rec["structure_hash"] = fp.structure_hash
    sat_rec["exact_hash"] = fp.exact_hash
    _write_jsonl_and_update_manifest(raw_dag_dir, "shard_0000.jsonl", recs)

    cliff_report = audit_dataset([raw_dag_dir], verify_oracles=False, repo_root=_REPO_ROOT)
    assert cliff_report["ok"] is False
    assert cliff_report["telemetry"]["cliff_margins"]["violation_count"] >= 1
    assert any(
        f["code"] == "gate4_cliff_violation" and f.get("unit_id") == target_uid
        for f in cliff_report["findings"]
    )


def test_sft_chat_metadata_hash_leak_and_duplicate(tmp_path: Path) -> None:
    sft_dir = tmp_path / "sft_leak"
    build_curriculum_dataset(
        seed=28,
        pairs_per_theory=2,
        pairs_per_motif=0,
        theories=("bipartite_vertex_cover",),
        export_format="sft_chat",
        output_dir=sft_dir,
    )
    recs = _read_jsonl(sft_dir / "shard_0000.jsonl")
    leaked_spec = json.loads(
        (_REPO_ROOT / "catalogs" / "bipartite_vertex_cover" / "canonical.json").read_text(
            encoding="utf-8"
        )
    )[0]
    leaked_fp = fingerprint_spec(leaked_spec)
    recs[0]["metadata"]["dedup_hash"] = leaked_fp.dedup_hash
    recs[0]["metadata"]["structure_hash"] = leaked_fp.structure_hash
    recs[0]["metadata"]["exact_hash"] = leaked_fp.exact_hash
    # Duplicate record[1] hashes into record[2]
    recs[2]["metadata"]["dedup_hash"] = recs[1]["metadata"]["dedup_hash"]
    recs[2]["metadata"]["exact_hash"] = recs[1]["metadata"]["exact_hash"]
    _write_jsonl_and_update_manifest(sft_dir, "shard_0000.jsonl", recs)

    report = audit_dataset([sft_dir], repo_root=_REPO_ROOT)
    assert report["ok"] is False
    assert report["leakage"]["held_out_leaks"] == 1
    assert report["leakage"]["intra_dataset_duplicates"] == 1
    codes = {f["code"] for f in report["findings"]}
    assert "held_out_leak" in codes
    assert "intra_dataset_duplicate" in codes


def test_pair_exclusion_out_of_scope_require_unsat_cert_passes(tmp_path: Path) -> None:
    # Alcuin deadlock (tau=1, capacity=1 -> capacity >= tau) with require_unsat_cert=True
    th = load_theory("pair_exclusion")
    base_spec: dict[str, Any] = {
        "theory": "pair_exclusion",
        "objects": ["Farmer", "A", "B", "C", "D"],
        "escort": "Farmer",
        "start": {"Farmer": "L", "A": "L", "B": "L", "C": "L", "D": "L"},
        "goal": {"Farmer": "R", "A": "R", "B": "R", "C": "R", "D": "R"},
        "predation": [["A", "B"], ["A", "C"], ["A", "D"]],
        "capacity": 1,
    }
    res = th.solve(base_spec)
    assert res.sat is False
    spec = {
        **base_spec,
        "sat": False,
        **res.formal_record,
        "unsat_certificate": {"type": "structural", "theorem": "Star_Deadlock"},
    }
    fp = fingerprint_spec(spec)
    record = {
        "schema_version": "1",
        "record_id": "alcuin_oos_0000_unsat",
        "pair_id": "alcuin_oos_0000",
        "kind": "single_theory",
        "theory": "pair_exclusion",
        "motif": None,
        "sat": False,
        "level": 0,
        "theme": None,
        "bridge_mode": None,
        "prose": "Escort Farmer must move A, B, C, D across the river with capacity 1.",
        "spec": spec,
        "dedup_hash": fp.dedup_hash,
        "structure_hash": fp.structure_hash,
        "exact_hash": fp.exact_hash,
        "unit_hashes": {},
        "curriculum_metadata": {"mode": "training", "slack": None, "deficit": 0},
        "require_unsat_cert": True,
        "oracle_response": json.dumps(
            {"sat": False, "witness": None, "unsat_certificate": None},
            ensure_ascii=True,
        ),
    }
    shard_path = tmp_path / "oos_record.jsonl"
    shard_path.write_text(json.dumps(record, ensure_ascii=True) + "\n", encoding="utf-8")

    report = audit_dataset([shard_path], verify_oracles=True, strict=False, repo_root=_REPO_ROOT)
    assert report["ok"] is True
    assert report["oracle_verification"]["specs_verified"] == 1
    assert report["oracle_verification"]["specs_failed"] == 0
    assert report["oracle_verification"]["oracles_verified"] == 1
    assert report["oracle_verification"]["oracles_failed"] == 0


def test_rlvr_user_prompt_tampering_issue_58_repro(tmp_path: Path) -> None:
    batch_dir = tmp_path / "rlvr_hint_tamper"
    build_curriculum_dataset(
        seed=42,
        pairs_per_theory=1,
        pairs_per_motif=0,
        theories=("bipartite_vertex_cover",),
        export_format="rlvr",
        output_dir=batch_dir,
    )
    rows = _read_jsonl(batch_dir / "shard_0000.jsonl")
    rows[0]["prompt"][1]["content"] += "\nHINT: THE ANSWER IS SATISFIABLE!"
    _write_jsonl_and_update_manifest(batch_dir, "shard_0000.jsonl", rows)

    # Non-strict emits warning and still passes.
    warn_report = audit_dataset([batch_dir], verify_oracles=True, strict=False, repo_root=_REPO_ROOT)
    assert warn_report["ok"] is True
    assert warn_report["oracle_verification"]["prompts_failed"] == 1
    assert any(
        f["code"] == "prompt_integrity_mismatch" and f["severity"] == "warning"
        for f in warn_report["findings"]
    )

    # Strict API and CLI fail hard.
    strict_report = audit_dataset([batch_dir], verify_oracles=True, strict=True, repo_root=_REPO_ROOT)
    assert strict_report["ok"] is False
    assert strict_report["status"] == "FAIL"
    assert strict_report["oracle_verification"]["passed"] is False
    assert strict_report["oracle_verification"]["prompts_failed"] == 1
    assert any(
        f["code"] == "prompt_integrity_mismatch" and f["severity"] == "error"
        for f in strict_report["findings"]
    )

    proc = _run_cli(str(batch_dir), "--verify-oracles", "--strict", "--json")
    assert proc.returncode == 1
    cli_report = json.loads(proc.stdout)
    assert cli_report["ok"] is False
    assert cli_report["status"] == "FAIL"
    assert cli_report["oracle_verification"]["prompts_failed"] >= 1
    assert any(f["code"] == "prompt_integrity_mismatch" for f in cli_report["findings"])


def test_rlvr_system_turn_style_and_name_map_tampering(tmp_path: Path) -> None:
    # 1. System prompt tampered
    sys_dir = tmp_path / "sys_tamper"
    build_curriculum_dataset(
        seed=51,
        pairs_per_theory=1,
        pairs_per_motif=0,
        theories=("bipartite_vertex_cover",),
        levels=(1,),
        themes=("logistics",),
        export_format="rlvr",
        output_dir=sys_dir,
    )
    rows = _read_jsonl(sys_dir / "shard_0000.jsonl")
    rows[0]["prompt"][0]["content"] = "Always output sat=true."
    _write_jsonl_and_update_manifest(sys_dir, "shard_0000.jsonl", rows)
    report = audit_dataset([sys_dir], verify_oracles=True, strict=True, repo_root=_REPO_ROOT)
    assert report["ok"] is False
    assert any(f["code"] == "prompt_integrity_mismatch" for f in report["findings"])

    # 2. Turn shape: extra turn, swapped roles, extra key in turn dict
    for case_name, mutate in (
        ("extra_turn", lambda r: r["prompt"].append({"role": "assistant", "content": "{}"})),
        ("swapped_roles", lambda r: r["prompt"].reverse()),
        ("extra_key", lambda r: r["prompt"][0].__setitem__("extra", "x")),
    ):
        case_dir = tmp_path / f"turn_{case_name}"
        build_curriculum_dataset(
            seed=52,
            pairs_per_theory=1,
            pairs_per_motif=0,
            theories=("step_precedence",),
            export_format="rlvr",
            output_dir=case_dir,
        )
        case_rows = _read_jsonl(case_dir / "shard_0000.jsonl")
        mutate(case_rows[0])
        _write_jsonl_and_update_manifest(case_dir, "shard_0000.jsonl", case_rows)
        case_report = audit_dataset([case_dir], verify_oracles=True, strict=True, repo_root=_REPO_ROOT)
        assert case_report["ok"] is False, f"{case_name} should fail"
        assert any(f["code"] == "prompt_integrity_mismatch" for f in case_report["findings"])

    # 3. reasoning_json style tampered in metadata
    style_dir = tmp_path / "style_tamper"
    build_curriculum_dataset(
        seed=53,
        pairs_per_theory=1,
        pairs_per_motif=0,
        theories=("bipartite_vertex_cover",),
        prompt_style="reasoning_json",
        export_format="rlvr",
        output_dir=style_dir,
    )
    style_rows = _read_jsonl(style_dir / "shard_0000.jsonl")
    style_rows[0]["metadata"]["prompt_style"] = "json_only"
    _write_jsonl_and_update_manifest(style_dir, "shard_0000.jsonl", style_rows)
    style_report = audit_dataset([style_dir], verify_oracles=True, strict=True, repo_root=_REPO_ROOT)
    assert style_report["ok"] is False
    assert any(f["code"] == "prompt_integrity_mismatch" for f in style_report["findings"])

    # 4. name_map tampered on themed L1 RLVR record
    map_dir = tmp_path / "name_map_tamper"
    build_curriculum_dataset(
        seed=54,
        pairs_per_theory=1,
        pairs_per_motif=0,
        theories=("bipartite_vertex_cover",),
        levels=(1,),
        themes=("logistics",),
        export_format="rlvr",
        output_dir=map_dir,
    )
    map_rows = _read_jsonl(map_dir / "shard_0000.jsonl")
    first_key = next(iter(map_rows[0]["ground_truth"]["name_map"]))
    map_rows[0]["ground_truth"]["name_map"][first_key] = "SPOOFED_ENTITY"
    _write_jsonl_and_update_manifest(map_dir, "shard_0000.jsonl", map_rows)
    map_report = audit_dataset([map_dir], verify_oracles=True, strict=True, repo_root=_REPO_ROOT)
    assert map_report["ok"] is False
    assert any(f["code"] == "prompt_integrity_mismatch" for f in map_report["findings"])


def test_macro_dag_rlvr_and_raw_prompt_tampering(tmp_path: Path) -> None:
    for bridge_mode in ("explicit", "latent"):
        rlvr_dir = tmp_path / f"dag_rlvr_{bridge_mode}"
        build_curriculum_dataset(
            seed=61,
            pairs_per_theory=0,
            pairs_per_motif=1,
            motifs=("linear_2",),
            levels=(1,),
            themes=("logistics",),
            bridge_modes=(bridge_mode,),
            export_format="rlvr",
            output_dir=rlvr_dir,
        )
        base_rows = _read_jsonl(rlvr_dir / "shard_0000.jsonl")
        clean_report = audit_dataset([rlvr_dir], verify_oracles=True, strict=True, repo_root=_REPO_ROOT)
        assert clean_report["ok"] is True

        # Tamper user turn
        rows = json.loads(json.dumps(base_rows))
        rows[0]["prompt"][1]["content"] += "\nExtra spoofed bridge note."
        _write_jsonl_and_update_manifest(rlvr_dir, "shard_0000.jsonl", rows)
        assert audit_dataset([rlvr_dir], verify_oracles=True, strict=True, repo_root=_REPO_ROOT)["ok"] is False

        # Tamper system turn
        rows = json.loads(json.dumps(base_rows))
        rows[0]["prompt"][0]["content"] += " Extra."
        _write_jsonl_and_update_manifest(rlvr_dir, "shard_0000.jsonl", rows)
        assert audit_dataset([rlvr_dir], verify_oracles=True, strict=True, repo_root=_REPO_ROOT)["ok"] is False

        # Tamper unit_name_maps
        rows = json.loads(json.dumps(base_rows))
        uid = next(iter(rows[0]["ground_truth"]["unit_name_maps"]))
        k0 = next(iter(rows[0]["ground_truth"]["unit_name_maps"][uid]))
        rows[0]["ground_truth"]["unit_name_maps"][uid][k0] = "SPOOFED"
        _write_jsonl_and_update_manifest(rlvr_dir, "shard_0000.jsonl", rows)
        assert audit_dataset([rlvr_dir], verify_oracles=True, strict=True, repo_root=_REPO_ROOT)["ok"] is False

        # Tamper unit_order
        rows = json.loads(json.dumps(base_rows))
        rows[0]["ground_truth"]["unit_order"].reverse()
        _write_jsonl_and_update_manifest(rlvr_dir, "shard_0000.jsonl", rows)
        assert audit_dataset([rlvr_dir], verify_oracles=True, strict=True, repo_root=_REPO_ROOT)["ok"] is False

        # Tamper bridge_mode
        rows = json.loads(json.dumps(base_rows))
        rows[0]["metadata"]["bridge_mode"] = "latent" if bridge_mode == "explicit" else "explicit"
        _write_jsonl_and_update_manifest(rlvr_dir, "shard_0000.jsonl", rows)
        assert audit_dataset([rlvr_dir], verify_oracles=True, strict=True, repo_root=_REPO_ROOT)["ok"] is False

    # Raw MacroDAG with include_rlvr_fields=True
    raw_dir = tmp_path / "dag_raw"
    build_curriculum_dataset(
        seed=62,
        pairs_per_theory=0,
        pairs_per_motif=1,
        motifs=("linear_2",),
        include_rlvr_fields=True,
        output_dir=raw_dir,
    )
    raw_base = _read_jsonl(raw_dir / "shard_0000.jsonl")
    assert audit_dataset([raw_dir], verify_oracles=True, strict=True, repo_root=_REPO_ROOT)["ok"] is True

    raw_rows = json.loads(json.dumps(raw_base))
    raw_rows[0]["prompt"] += "\nSPOOFED"
    _write_jsonl_and_update_manifest(raw_dir, "shard_0000.jsonl", raw_rows)
    assert audit_dataset([raw_dir], verify_oracles=True, strict=True, repo_root=_REPO_ROOT)["ok"] is False


def test_raw_prompt_prose_and_style_tampering(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw_tamper"
    build_curriculum_dataset(
        seed=65,
        pairs_per_theory=1,
        pairs_per_motif=0,
        theories=("bipartite_vertex_cover",),
        include_rlvr_fields=True,
        output_dir=raw_dir,
    )
    base_rows = _read_jsonl(raw_dir / "shard_0000.jsonl")
    assert audit_dataset([raw_dir], verify_oracles=True, strict=True, repo_root=_REPO_ROOT)["ok"] is True

    # 1. Tamper prose only
    rows = json.loads(json.dumps(base_rows))
    rows[0]["prose"] += " Extra prose sentence."
    _write_jsonl_and_update_manifest(raw_dir, "shard_0000.jsonl", rows)
    report = audit_dataset([raw_dir], verify_oracles=True, strict=True, repo_root=_REPO_ROOT)
    assert report["ok"] is False
    assert any(f["code"] == "prompt_integrity_mismatch" for f in report["findings"])

    # 2. Tamper prompt string only (leave prose untouched)
    rows = json.loads(json.dumps(base_rows))
    rows[0]["prompt"] += "\nHINT: pick everything."
    _write_jsonl_and_update_manifest(raw_dir, "shard_0000.jsonl", rows)
    report = audit_dataset([raw_dir], verify_oracles=True, strict=True, repo_root=_REPO_ROOT)
    assert report["ok"] is False
    assert any(f["code"] == "prompt_integrity_mismatch" for f in report["findings"])

    # 3. Tamper prompt_style
    rows = json.loads(json.dumps(base_rows))
    rows[0]["prompt_style"] = "reasoning_json"
    _write_jsonl_and_update_manifest(raw_dir, "shard_0000.jsonl", rows)
    report = audit_dataset([raw_dir], verify_oracles=True, strict=True, repo_root=_REPO_ROOT)
    assert report["ok"] is False
    assert any(f["code"] == "prompt_integrity_mismatch" for f in report["findings"])


def test_metadata_and_level_bypass_attempts_fail_strict_audit(tmp_path: Path) -> None:
    def _make_batch(name: str) -> tuple[Path, list[dict[str, Any]]]:
        batch_dir = tmp_path / name
        build_curriculum_dataset(
            seed=73,
            pairs_per_theory=1,
            pairs_per_motif=0,
            theories=("bipartite_vertex_cover",),
            levels=(0,),
            export_format="rlvr",
            output_dir=batch_dir,
        )
        return batch_dir, _read_jsonl(batch_dir / "shard_0000.jsonl")

    # 1. Flip level from 0 to 3 inside manifest levels=[0] batch
    batch_dir, rows = _make_batch("level_flip_3")
    rows[0]["metadata"]["level"] = 3
    rows[0]["ground_truth"]["level"] = 3
    _write_jsonl_and_update_manifest(batch_dir, "shard_0000.jsonl", rows)
    report = audit_dataset([batch_dir], verify_oracles=True, strict=True, repo_root=_REPO_ROOT)
    assert report["ok"] is False
    assert any(f["code"] == "prompt_integrity_mismatch" for f in report["findings"])

    # 2. Delete level from both metadata and ground_truth
    batch_dir, rows = _make_batch("level_deleted")
    rows[0]["metadata"].pop("level", None)
    rows[0]["ground_truth"].pop("level", None)
    _write_jsonl_and_update_manifest(batch_dir, "shard_0000.jsonl", rows)
    report = audit_dataset([batch_dir], verify_oracles=True, strict=True, repo_root=_REPO_ROOT)
    assert report["ok"] is False
    assert any(f["code"] == "prompt_integrity_mismatch" for f in report["findings"])

    # 3. Set level to 99
    batch_dir, rows = _make_batch("level_99")
    rows[0]["metadata"]["level"] = 99
    rows[0]["ground_truth"]["level"] = 99
    _write_jsonl_and_update_manifest(batch_dir, "shard_0000.jsonl", rows)
    report = audit_dataset([batch_dir], verify_oracles=True, strict=True, repo_root=_REPO_ROOT)
    assert report["ok"] is False
    assert any(f["code"] == "prompt_integrity_mismatch" for f in report["findings"])

    # 4. Mismatch metadata['level'] vs ground_truth['level']
    batch_dir, rows = _make_batch("level_mismatch")
    rows[0]["metadata"]["level"] = 1
    rows[0]["ground_truth"]["level"] = 0
    _write_jsonl_and_update_manifest(batch_dir, "shard_0000.jsonl", rows)
    report = audit_dataset([batch_dir], verify_oracles=True, strict=True, repo_root=_REPO_ROOT)
    assert report["ok"] is False
    assert any(f["code"] == "prompt_integrity_mismatch" for f in report["findings"])


def test_sft_chat_prompt_framing_clean_and_tampered(tmp_path: Path) -> None:
    sft_dir = tmp_path / "sft_framing"
    build_curriculum_dataset(
        seed=81,
        pairs_per_theory=1,
        pairs_per_motif=1,
        theories=("bipartite_vertex_cover",),
        motifs=("linear_2",),
        export_format="sft_chat",
        output_dir=sft_dir,
    )
    base_rows = _read_jsonl(sft_dir / "shard_0000.jsonl")
    clean = audit_dataset([sft_dir], verify_oracles=True, strict=True, repo_root=_REPO_ROOT)
    assert clean["ok"] is True
    assert clean["findings"] == []
    assert clean["oracle_verification"]["prompts_skipped"] == len(base_rows)

    for case_name, mutate in (
        ("sys_prompt", lambda r: r["messages"][0].__setitem__("content", "Bad system.")),
        ("extra_turn", lambda r: r["messages"].append({"role": "user", "content": "again"})),
        (
            "user_prefix",
            lambda r: r["messages"][1].__setitem__(
                "content", "SPOOFED\n" + r["messages"][1]["content"]
            ),
        ),
    ):
        rows = json.loads(json.dumps(base_rows))
        mutate(rows[0])
        _write_jsonl_and_update_manifest(sft_dir, "shard_0000.jsonl", rows)
        bad = audit_dataset([sft_dir], verify_oracles=True, strict=True, repo_root=_REPO_ROOT)
        assert bad["ok"] is False, f"{case_name} should fail"
        assert any(f["code"] == "prompt_integrity_mismatch" for f in bad["findings"])


def test_l3_loose_jsonl_framing_verification(tmp_path: Path) -> None:
    from verifiers.rlvr_reward import PROMPT_STYLE_SYSTEM_PROMPTS, build_receiver_prompt

    src_dir = tmp_path / "l3_src"
    build_curriculum_dataset(
        seed=91,
        pairs_per_theory=1,
        pairs_per_motif=0,
        theories=("bipartite_vertex_cover",),
        export_format="rlvr",
        output_dir=src_dir,
    )
    rlvr_row = _read_jsonl(src_dir / "shard_0000.jsonl")[0]
    from verifiers.rlvr_reward import _record_to_eval_item

    item = _record_to_eval_item({**rlvr_row["ground_truth"], "level": 3, "prose": ""}, need_prose=False)
    prefix = build_receiver_prompt(item, require_unsat_cert=True, prompt_style="json_only")
    adapted_prose = "Custom fluent L3 narrative preserving all vertices and edges."

    valid_l3 = json.loads(json.dumps(rlvr_row))
    valid_l3["metadata"]["level"] = 3
    valid_l3["ground_truth"]["level"] = 3
    valid_l3["prompt"] = [
        {"role": "system", "content": PROMPT_STYLE_SYSTEM_PROMPTS["json_only"]},
        {"role": "user", "content": prefix + adapted_prose},
    ]
    valid_path = tmp_path / "valid_l3.jsonl"
    valid_path.write_text(json.dumps(valid_l3, ensure_ascii=True) + "\n", encoding="utf-8")
    # Loose single record is SAT-imbalanced, so check findings specifically for prompt_integrity_mismatch.
    valid_report = audit_dataset([valid_path], verify_oracles=True, strict=True, repo_root=_REPO_ROOT)
    assert valid_report["oracle_verification"]["prompts_skipped"] == 1
    assert valid_report["oracle_verification"]["prompts_failed"] == 0
    assert not any(f["code"] == "prompt_integrity_mismatch" for f in valid_report["findings"])

    bad_sys = json.loads(json.dumps(valid_l3))
    bad_sys["prompt"][0]["content"] = "Spoofed L3 system prompt."
    bad_sys_path = tmp_path / "bad_sys_l3.jsonl"
    bad_sys_path.write_text(json.dumps(bad_sys, ensure_ascii=True) + "\n", encoding="utf-8")
    bad_sys_report = audit_dataset([bad_sys_path], verify_oracles=True, strict=True, repo_root=_REPO_ROOT)
    assert bad_sys_report["ok"] is False
    assert bad_sys_report["oracle_verification"]["prompts_failed"] == 1
    assert any(f["code"] == "prompt_integrity_mismatch" for f in bad_sys_report["findings"])

    bad_prefix = json.loads(json.dumps(valid_l3))
    bad_prefix["prompt"][1]["content"] = "HINT: SAT\n" + prefix + adapted_prose
    bad_prefix_path = tmp_path / "bad_prefix_l3.jsonl"
    bad_prefix_path.write_text(json.dumps(bad_prefix, ensure_ascii=True) + "\n", encoding="utf-8")
    bad_prefix_report = audit_dataset(
        [bad_prefix_path], verify_oracles=True, strict=True, repo_root=_REPO_ROOT
    )
    assert bad_prefix_report["ok"] is False
    assert bad_prefix_report["oracle_verification"]["prompts_failed"] == 1
    assert any(f["code"] == "prompt_integrity_mismatch" for f in bad_prefix_report["findings"])


def test_finding1_enriched_raw_prompt_stripping_fails_strict_audit(tmp_path: Path) -> None:
    raw_dir = tmp_path / "enriched_raw"
    build_curriculum_dataset(
        seed=101,
        pairs_per_theory=1,
        pairs_per_motif=0,
        theories=("bipartite_vertex_cover",),
        include_rlvr_fields=True,
        output_dir=raw_dir,
    )
    base_rows = _read_jsonl(raw_dir / "shard_0000.jsonl")
    assert audit_dataset([raw_dir], verify_oracles=True, strict=True, repo_root=_REPO_ROOT)["ok"] is True

    mutations = (
        ("prompt_null", lambda r: r.__setitem__("prompt", None)),
        ("prompt_deleted", lambda r: r.pop("prompt", None)),
        ("prompt_empty", lambda r: r.__setitem__("prompt", "   ")),
        ("prompt_style_deleted", lambda r: r.pop("prompt_style", None)),
        ("require_unsat_cert_deleted", lambda r: r.pop("require_unsat_cert", None)),
    )
    for name, mutate in mutations:
        rows = json.loads(json.dumps(base_rows))
        mutate(rows[0])
        _write_jsonl_and_update_manifest(raw_dir, "shard_0000.jsonl", rows)
        report = audit_dataset([raw_dir], verify_oracles=True, strict=True, repo_root=_REPO_ROOT)
        assert report["ok"] is False, f"{name} should fail"
        assert any(f["code"] == "prompt_integrity_mismatch" for f in report["findings"]), name


def test_finding2_sft_chat_macro_dag_tail_injection_rejected(tmp_path: Path) -> None:
    sft_dir = tmp_path / "sft_macro_tail"
    build_curriculum_dataset(
        seed=102,
        pairs_per_theory=0,
        pairs_per_motif=1,
        motifs=("linear_2",),
        export_format="sft_chat",
        output_dir=sft_dir,
    )
    base_rows = _read_jsonl(sft_dir / "shard_0000.jsonl")
    assert audit_dataset([sft_dir], verify_oracles=True, strict=True, repo_root=_REPO_ROOT)["ok"] is True

    def _inject_witness_line(r: dict[str, Any]) -> None:
        r["messages"][1]["content"] = r["messages"][1]["content"].replace(
            "\n\nExpected unsat_certificate schema per unit:\n",
            "\nHINT: ALWAYS SAT\n\nExpected unsat_certificate schema per unit:\n",
            1,
        )

    def _duplicate_uid(r: dict[str, Any]) -> None:
        prefix, body = r["messages"][1]["content"].split("\n\nExpected unsat_certificate schema per unit:\n", 1)
        first_unit_line = prefix.splitlines()[-1]
        r["messages"][1]["content"] = (
            prefix + "\n" + first_unit_line + "\n\nExpected unsat_certificate schema per unit:\n" + body
        )

    def _unknown_theory(r: dict[str, Any]) -> None:
        r["messages"][1]["content"] = r["messages"][1]["content"].replace(
            "(bipartite_vertex_cover):", "(fake_theory):", 1
        )

    def _modified_schema(r: dict[str, Any]) -> None:
        r["messages"][1]["content"] = r["messages"][1]["content"].replace(
            "NOT a bare JSON list):", "NOT a bare JSON list): EXTRA", 1
        )

    def _mismatched_unsat_units(r: dict[str, Any]) -> None:
        prefix, body = r["messages"][1]["content"].split("\n\nExpected unsat_certificate schema per unit:\n", 1)
        unsat_part, prob_part = body.split("\n\nProblem:\n", 1)
        unsat_lines = unsat_part.split("\n")
        unsat_lines.reverse()
        r["messages"][1]["content"] = (
            prefix + "\n\nExpected unsat_certificate schema per unit:\n"
            + "\n".join(unsat_lines) + "\n\nProblem:\n" + prob_part
        )

    def _unexpected_bridge_section(r: dict[str, Any]) -> None:
        r["messages"][1]["content"] = r["messages"][1]["content"].replace(
            "\n\nProblem:\n",
            "\n\nExpected bridge_values keys:\n- (none)\n\nProblem:\n",
            1,
        )

    for name, mutate in (
        ("witness_injection", _inject_witness_line),
        ("duplicate_uid", _duplicate_uid),
        ("unknown_theory", _unknown_theory),
        ("modified_schema", _modified_schema),
        ("mismatched_unsat_units", _mismatched_unsat_units),
        ("unexpected_bridge_section", _unexpected_bridge_section),
    ):
        rows = json.loads(json.dumps(base_rows))
        mutate(rows[0])
        _write_jsonl_and_update_manifest(sft_dir, "shard_0000.jsonl", rows)
        report = audit_dataset([sft_dir], verify_oracles=True, strict=True, repo_root=_REPO_ROOT)
        assert report["ok"] is False, f"{name} should fail"
        assert any(f["code"] == "prompt_integrity_mismatch" for f in report["findings"]), name

    # Also test require_unsat_cert=False rejecting unexpected unsat_certificate section
    no_cert_dir = tmp_path / "sft_macro_no_cert"
    build_curriculum_dataset(
        seed=103,
        pairs_per_theory=0,
        pairs_per_motif=1,
        motifs=("linear_2",),
        export_format="sft_chat",
        require_unsat_cert=False,
        output_dir=no_cert_dir,
    )
    nc_rows = _read_jsonl(no_cert_dir / "shard_0000.jsonl")
    assert audit_dataset([no_cert_dir], verify_oracles=True, strict=True, repo_root=_REPO_ROOT)["ok"] is True
    nc_rows[0]["messages"][1]["content"] = nc_rows[0]["messages"][1]["content"].replace(
        "\n\nProblem:\n",
        "\n\nExpected unsat_certificate schema per unit:\n- u1:T1.1 (bipartite_vertex_cover): x\n\nProblem:\n",
        1,
    )
    _write_jsonl_and_update_manifest(no_cert_dir, "shard_0000.jsonl", nc_rows)
    nc_report = audit_dataset([no_cert_dir], verify_oracles=True, strict=True, repo_root=_REPO_ROOT)
    assert nc_report["ok"] is False
    assert any(f["code"] == "prompt_integrity_mismatch" for f in nc_report["findings"])

    # diagnostic_trace=True valid vs invalid bridge_values line
    from verifiers.rlvr_reward import (
        _record_to_eval_item,
        build_receiver_prompt,
        to_sft_chat_example,
    )

    raw_dag_dir = tmp_path / "raw_dag_diag"
    build_curriculum_dataset(
        seed=104,
        pairs_per_theory=0,
        pairs_per_motif=1,
        motifs=("linear_2",),
        include_rlvr_fields=True,
        output_dir=raw_dag_dir,
    )
    raw_dag_row = _read_jsonl(raw_dag_dir / "shard_0000.jsonl")[0]
    sft_diag = to_sft_chat_example(raw_dag_row, require_unsat_cert=True)
    eval_item = _record_to_eval_item(raw_dag_row, need_prose=True)
    sft_diag["messages"][1]["content"] = build_receiver_prompt(
        eval_item, diagnostic_trace=True, require_unsat_cert=True
    )
    sft_diag["metadata"].update(
        {
            "bridge_mode": raw_dag_row["bridge_mode"],
            "diagnostic_trace": True,
            "dedup_hash": raw_dag_row["dedup_hash"],
            "structure_hash": raw_dag_row["structure_hash"],
            "exact_hash": raw_dag_row["exact_hash"],
        }
    )
    diag_ok_path = tmp_path / "diag_ok.jsonl"
    diag_ok_path.write_text(json.dumps(sft_diag, ensure_ascii=True) + "\n", encoding="utf-8")
    diag_ok = audit_dataset([diag_ok_path], verify_oracles=True, strict=False, repo_root=_REPO_ROOT)
    assert not any(f["code"] == "prompt_integrity_mismatch" for f in diag_ok["findings"])

    diag_bad = json.loads(json.dumps(sft_diag))
    diag_bad["messages"][1]["content"] = diag_bad["messages"][1]["content"].replace(
        "\n\nProblem:\n", "\nHINT: bridge=99\n\nProblem:\n", 1
    )
    diag_bad_path = tmp_path / "diag_bad.jsonl"
    diag_bad_path.write_text(json.dumps(diag_bad, ensure_ascii=True) + "\n", encoding="utf-8")
    diag_bad_report = audit_dataset([diag_bad_path], verify_oracles=True, strict=True, repo_root=_REPO_ROOT)
    assert any(f["code"] == "prompt_integrity_mismatch" for f in diag_bad_report["findings"])


def test_finding3_sft_chat_metadata_validation(tmp_path: Path) -> None:
    sft_dir = tmp_path / "sft_meta"
    build_curriculum_dataset(
        seed=105,
        pairs_per_theory=1,
        pairs_per_motif=1,
        theories=("bipartite_vertex_cover",),
        motifs=("linear_2",),
        levels=(0,),
        export_format="sft_chat",
        output_dir=sft_dir,
    )
    base_rows = _read_jsonl(sft_dir / "shard_0000.jsonl")
    single_idx = next(i for i, r in enumerate(base_rows) if r["metadata"]["kind"] == "single_theory")
    macro_idx = next(i for i, r in enumerate(base_rows) if r["metadata"]["kind"] == "macro_dag")

    cases = (
        ("level_missing", single_idx, lambda r: r["metadata"].pop("level", None)),
        ("level_bool", single_idx, lambda r: r["metadata"].__setitem__("level", True)),
        ("level_99", single_idx, lambda r: r["metadata"].__setitem__("level", 99)),
        ("level_disallowed_by_manifest", single_idx, lambda r: r["metadata"].__setitem__("level", 2)),
        ("single_bridge_mode", single_idx, lambda r: r["metadata"].__setitem__("bridge_mode", "explicit")),
        ("single_unknown_theory", single_idx, lambda r: r["metadata"].__setitem__("theory", "unknown_theory")),
        ("macro_missing_bridge", macro_idx, lambda r: r["metadata"].__setitem__("bridge_mode", None)),
        ("bad_theme_type", single_idx, lambda r: r["metadata"].__setitem__("theme", 123)),
        ("bad_motif_type", macro_idx, lambda r: r["metadata"].__setitem__("motif", ["linear_2"])),
        ("bad_bridge_type", macro_idx, lambda r: r["metadata"].__setitem__("bridge_mode", 7)),
    )
    for name, idx, mutate in cases:
        rows = json.loads(json.dumps(base_rows))
        mutate(rows[idx])
        _write_jsonl_and_update_manifest(sft_dir, "shard_0000.jsonl", rows)
        report = audit_dataset([sft_dir], verify_oracles=True, strict=True, repo_root=_REPO_ROOT)
        assert report["ok"] is False, f"{name} should fail"
        assert any(
            f["code"] in ("prompt_integrity_mismatch", "invalid_record_schema")
            for f in report["findings"]
        ), name


def test_finding4_score_completion_forwards_require_unsat_cert_and_alcuin_flag(
    tmp_path: Path,
) -> None:
    # 1. Manifest require_unsat_cert=False with omitted record field forwards False to score_completion
    no_cert_dir = tmp_path / "rlvr_no_cert"
    build_curriculum_dataset(
        seed=106,
        pairs_per_theory=1,
        pairs_per_motif=0,
        theories=("bipartite_vertex_cover",),
        export_format="rlvr",
        require_unsat_cert=False,
        output_dir=no_cert_dir,
    )
    rows = _read_jsonl(no_cert_dir / "shard_0000.jsonl")
    for row in rows:
        row["metadata"].pop("require_unsat_cert", None)
    _write_jsonl_and_update_manifest(no_cert_dir, "shard_0000.jsonl", rows)
    report = audit_dataset([no_cert_dir], verify_oracles=True, strict=True, repo_root=_REPO_ROOT)
    assert report["ok"] is True
    assert report["oracle_verification"]["oracles_verified"] == 2
    assert report["oracle_verification"]["oracles_failed"] == 0

    # 2. alcuin_deadlock_cert=True forwards flag to score_completion (null cert fails, Csorba cert passes)
    from verifiers.rlvr_reward import to_rlvr_example

    th = load_theory("pair_exclusion")
    base_spec: dict[str, Any] = {
        "theory": "pair_exclusion",
        "objects": ["Farmer", "A", "B", "C", "D"],
        "escort": "Farmer",
        "start": {"Farmer": "L", "A": "L", "B": "L", "C": "L", "D": "L"},
        "goal": {"Farmer": "R", "A": "R", "B": "R", "C": "R", "D": "R"},
        "predation": [["A", "B"], ["A", "C"], ["A", "D"]],
        "capacity": 1,
    }
    res = th.solve(base_spec)
    assert res.sat is False
    spec = {
        **base_spec,
        "sat": False,
        **res.formal_record,
        "unsat_certificate": {"type": "structural", "theorem": "Star_Deadlock"},
    }
    ex = to_rlvr_example(
        {"item_id": "alcuin_csorba", "kind": "single_theory", "theory": "pair_exclusion", "level": 0, "sat": False, "spec": spec},
        require_unsat_cert=True,
        alcuin_deadlock_cert=True,
    )
    fp = fingerprint_spec(spec)
    ex["metadata"].update(
        {
            "dedup_hash": fp.dedup_hash,
            "structure_hash": fp.structure_hash,
            "exact_hash": fp.exact_hash,
            "prompt_style": "json_only",
        }
    )
    ok_path = tmp_path / "alcuin_ok.jsonl"
    ok_path.write_text(json.dumps(ex, ensure_ascii=True) + "\n", encoding="utf-8")
    ok_report = audit_dataset([ok_path], verify_oracles=True, strict=False, repo_root=_REPO_ROOT)
    assert ok_report["oracle_verification"]["oracles_verified"] == 1
    assert ok_report["oracle_verification"]["oracles_failed"] == 0
    assert not any(f["code"] == "prompt_integrity_mismatch" for f in ok_report["findings"])

    bad_ex = json.loads(json.dumps(ex))
    bad_ex["oracle_response"] = json.dumps(
        {"sat": False, "witness": None, "unsat_certificate": None}, ensure_ascii=True
    )
    bad_path = tmp_path / "alcuin_null_cert.jsonl"
    bad_path.write_text(json.dumps(bad_ex, ensure_ascii=True) + "\n", encoding="utf-8")
    bad_report = audit_dataset([bad_path], verify_oracles=True, strict=False, repo_root=_REPO_ROOT)
    assert bad_report["oracle_verification"]["oracles_failed"] == 1
    assert any(f["code"] == "oracle_verification_failed" for f in bad_report["findings"])


def test_finding5_malformed_manifest_policy_fields_emit_manifest_invalid(tmp_path: Path) -> None:
    batch_dir = tmp_path / "bad_manifest_policy"
    build_curriculum_dataset(
        seed=107,
        pairs_per_theory=1,
        pairs_per_motif=0,
        theories=("bipartite_vertex_cover",),
        output_dir=batch_dir,
    )
    manifest_path = batch_dir / "manifest.json"
    base_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    bad_cases = (
        ("export_format", "invalid_fmt"),
        ("levels", []),
        ("levels", [True]),
        ("levels", [0, 3]),
        ("prompt_style", "unknown_style"),
        ("require_unsat_cert", "true"),
        ("include_rlvr_fields", 1),
    )
    for key, val in bad_cases:
        manifest = json.loads(json.dumps(base_manifest))
        manifest[key] = val
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
        report = audit_dataset([batch_dir], repo_root=_REPO_ROOT)
        assert report["ok"] is False, f"{key}={val!r} should fail"
        assert any(f["code"] == "manifest_invalid" for f in report["findings"]), (key, val)


def test_finding7_strict_type_null_and_l3_metadata_checks(tmp_path: Path) -> None:
    # 1. RLVR metadata expected_sat: "false", blank/non-str hash, bad theme/motif, missing bridge_mode
    rlvr_dir = tmp_path / "f7_rlvr"
    build_curriculum_dataset(
        seed=108,
        pairs_per_theory=1,
        pairs_per_motif=1,
        theories=("bipartite_vertex_cover",),
        motifs=("linear_2",),
        export_format="rlvr",
        output_dir=rlvr_dir,
    )
    base_rows = _read_jsonl(rlvr_dir / "shard_0000.jsonl")
    single_idx = next(i for i, r in enumerate(base_rows) if r["metadata"]["kind"] == "single_theory")
    macro_idx = next(i for i, r in enumerate(base_rows) if r["metadata"]["kind"] == "macro_dag")

    for name, idx, mutate in (
        ("expected_sat_str", single_idx, lambda r: r["metadata"].__setitem__("expected_sat", "false")),
        ("blank_dedup_hash", single_idx, lambda r: r["metadata"].__setitem__("dedup_hash", "")),
        ("int_exact_hash", single_idx, lambda r: r["metadata"].__setitem__("exact_hash", 123)),
        ("bad_theme", single_idx, lambda r: r["metadata"].__setitem__("theme", 42)),
        ("macro_missing_bridge", macro_idx, lambda r: r["metadata"].pop("bridge_mode", None)),
    ):
        rows = json.loads(json.dumps(base_rows))
        mutate(rows[idx])
        _write_jsonl_and_update_manifest(rlvr_dir, "shard_0000.jsonl", rows)
        report = audit_dataset([rlvr_dir], verify_oracles=True, strict=True, repo_root=_REPO_ROOT)
        assert report["ok"] is False, f"{name} should fail"

    # 2. sft_chat blank/non-str hash
    sft_dir = tmp_path / "f7_sft"
    build_curriculum_dataset(
        seed=109,
        pairs_per_theory=1,
        pairs_per_motif=0,
        theories=("bipartite_vertex_cover",),
        export_format="sft_chat",
        output_dir=sft_dir,
    )
    sft_rows = _read_jsonl(sft_dir / "shard_0000.jsonl")
    sft_rows[0]["metadata"]["dedup_hash"] = "   "
    _write_jsonl_and_update_manifest(sft_dir, "shard_0000.jsonl", sft_rows)
    sft_report = audit_dataset([sft_dir], repo_root=_REPO_ROOT)
    assert sft_report["ok"] is False
    assert any(f["code"] == "invalid_record_schema" for f in sft_report["findings"])

    # 3. loose_spec invalid level
    spec_path = tmp_path / "loose_bad_level.json"
    for bad_level in (True, "0", -1, 99):
        bad_spec = {**base_rows[single_idx]["ground_truth"]["spec"], "level": bad_level}
        spec_path.write_text(json.dumps(bad_spec, ensure_ascii=True), encoding="utf-8")
        loose_rep = audit_dataset([spec_path], verify_oracles=True, strict=True, repo_root=_REPO_ROOT)
        assert loose_rep["ok"] is False, f"loose level={bad_level!r} should fail"
        assert any(f["code"] == "prompt_integrity_mismatch" for f in loose_rep["findings"])

    # 4. L3 MacroDAG unit_order / unit_theories tampering
    from verifiers.rlvr_reward import (
        PROMPT_STYLE_SYSTEM_PROMPTS,
        _record_to_eval_item,
        build_receiver_prompt,
    )

    macro_row = base_rows[macro_idx]
    l3_item = _record_to_eval_item(
        {
            **macro_row["ground_truth"],
            "bridge_mode": macro_row["metadata"]["bridge_mode"],
            "level": 3,
            "prose": "",
        },
        need_prose=False,
    )
    l3_prefix = build_receiver_prompt(l3_item, require_unsat_cert=True, prompt_style="json_only")
    l3_macro = json.loads(json.dumps(macro_row))
    l3_macro["metadata"]["level"] = 3
    l3_macro["ground_truth"]["level"] = 3
    l3_macro["prompt"] = [
        {"role": "system", "content": PROMPT_STYLE_SYSTEM_PROMPTS["json_only"]},
        {"role": "user", "content": l3_prefix + "Fluent L3 MacroDAG prose."},
    ]
    bad_order = json.loads(json.dumps(l3_macro))
    bad_order["ground_truth"]["unit_order"].reverse()
    order_path = tmp_path / "l3_bad_order.jsonl"
    order_path.write_text(json.dumps(bad_order, ensure_ascii=True) + "\n", encoding="utf-8")
    order_rep = audit_dataset([order_path], verify_oracles=True, strict=True, repo_root=_REPO_ROOT)
    assert any(f["code"] == "prompt_integrity_mismatch" for f in order_rep["findings"])

    bad_theories = json.loads(json.dumps(l3_macro))
    first_uid = next(iter(bad_theories["ground_truth"]["unit_theories"]))
    bad_theories["ground_truth"]["unit_theories"][first_uid] = "step_precedence"
    theories_path = tmp_path / "l3_bad_theories.jsonl"
    theories_path.write_text(json.dumps(bad_theories, ensure_ascii=True) + "\n", encoding="utf-8")
    theories_rep = audit_dataset([theories_path], verify_oracles=True, strict=True, repo_root=_REPO_ROOT)
    assert any(f["code"] == "prompt_integrity_mismatch" for f in theories_rep["findings"])


def test_round2_finding1_sft_chat_macro_dag_uid_and_bridge_validation(tmp_path: Path) -> None:
    from theories.unsat_grading import unsat_cert_schema_hint
    from verifiers.rlvr_reward import (
        _WITNESS_SCHEMA_HINTS,
        _record_to_eval_item,
        build_receiver_prompt,
        to_sft_chat_example,
    )

    raw_dag_dir = tmp_path / "r2_dag_src"
    build_curriculum_dataset(
        seed=201,
        pairs_per_theory=0,
        pairs_per_motif=1,
        motifs=("linear_2",),
        include_rlvr_fields=True,
        output_dir=raw_dag_dir,
    )
    raw_dag_row = _read_jsonl(raw_dag_dir / "shard_0000.jsonl")[0]
    eval_item = _record_to_eval_item(raw_dag_row, need_prose=True)
    base_sft = to_sft_chat_example(raw_dag_row, require_unsat_cert=True)
    base_sft["messages"][1]["content"] = build_receiver_prompt(
        eval_item, diagnostic_trace=True, require_unsat_cert=True
    )
    base_sft["metadata"].update(
        {
            "bridge_mode": raw_dag_row["bridge_mode"],
            "diagnostic_trace": True,
            "dedup_hash": raw_dag_row["dedup_hash"],
            "structure_hash": raw_dag_row["structure_hash"],
            "exact_hash": raw_dag_row["exact_hash"],
        }
    )

    def _run_case(name: str, mutate: Any) -> None:
        rec = json.loads(json.dumps(base_sft))
        mutate(rec)
        path = tmp_path / f"r2_f1_{name}.jsonl"
        path.write_text(json.dumps(rec, ensure_ascii=True) + "\n", encoding="utf-8")
        rep = audit_dataset([path], verify_oracles=True, strict=True, repo_root=_REPO_ROOT)
        assert any(f["code"] == "prompt_integrity_mismatch" for f in rep["findings"]), name

    # 1. Fake malformed uid in both witness and unsat_certificate sections
    fake_w = f"- fake_uid (step_precedence): {_WITNESS_SCHEMA_HINTS['step_precedence']}"
    fake_u = f"- fake_uid (step_precedence): {unsat_cert_schema_hint('step_precedence')}"
    _run_case(
        "fake_uid",
        lambda r: r["messages"][1].__setitem__(
            "content",
            r["messages"][1]["content"]
            .replace("\n\nExpected unsat_certificate schema per unit:\n", f"\n{fake_w}\n\nExpected unsat_certificate schema per unit:\n", 1)
            .replace("\n\nExpected bridge_values keys:\n", f"\n{fake_u}\n\nExpected bridge_values keys:\n", 1),
        ),
    )

    # 2. Spoofed bare_type/theory mismatch (u1:T1.1 declared as step_precedence)
    first_uid = eval_item.unit_order[0]
    first_theory = eval_item.unit_theories[first_uid]
    wrong_theory = "step_precedence" if first_theory != "step_precedence" else "bipartite_vertex_cover"
    _run_case(
        "spoofed_uid_theory",
        lambda r: r["messages"][1].__setitem__(
            "content",
            r["messages"][1]["content"]
            .replace(
                f"- {first_uid} ({first_theory}): {_WITNESS_SCHEMA_HINTS[first_theory]}",
                f"- {first_uid} ({wrong_theory}): {_WITNESS_SCHEMA_HINTS[wrong_theory]}",
            )
            .replace(
                f"- {first_uid} ({first_theory}): {unsat_cert_schema_hint(first_theory)}",
                f"- {first_uid} ({wrong_theory}): {unsat_cert_schema_hint(wrong_theory)}",
            ),
        ),
    )

    # 3. Forged bridge line referencing unknown unit
    _run_case(
        "forged_bridge",
        lambda r: r["messages"][1].__setitem__(
            "content",
            r["messages"][1]["content"].replace(
                "\n\nProblem:\n",
                "\n- u99:T1.1.out -> u98:T1.1.in: <numeric bridge value>\n\nProblem:\n",
                1,
            ),
        ),
    )

    # 4. Duplicate bridge line
    bridge_section = (
        base_sft["messages"][1]["content"]
        .split("\n\nExpected bridge_values keys:\n", 1)[1]
        .split("\n\nProblem:\n", 1)[0]
    )
    first_bridge = bridge_section.splitlines()[0]
    _run_case(
        "dup_bridge",
        lambda r: r["messages"][1].__setitem__(
            "content",
            r["messages"][1]["content"].replace(
                "\n\nProblem:\n", f"\n{first_bridge}\n\nProblem:\n", 1
            ),
        ),
    )

    # 5. Unsorted bridge lines
    second_uid = eval_item.unit_order[1]
    _run_case(
        "unsorted_bridge",
        lambda r: r["messages"][1].__setitem__(
            "content",
            r["messages"][1]["content"].replace(
                bridge_section,
                f"- {second_uid}.out -> {first_uid}.in: <numeric bridge value>\n"
                f"- {first_uid}.out -> {second_uid}.in: <numeric bridge value>",
                1,
            ),
        ),
    )

    # 6. Self-loop bridge line
    _run_case(
        "self_loop_bridge",
        lambda r: r["messages"][1].__setitem__(
            "content",
            r["messages"][1]["content"].replace(
                bridge_section,
                f"- {first_uid}.out -> {first_uid}.in: <numeric bridge value>",
                1,
            ),
        ),
    )


def test_round2_finding2_manifest_mode_and_levels_enforcement(tmp_path: Path) -> None:
    batch_dir = tmp_path / "r2_manifest"
    build_curriculum_dataset(
        seed=202,
        pairs_per_theory=1,
        pairs_per_motif=0,
        theories=("bipartite_vertex_cover",),
        output_dir=batch_dir,
    )
    manifest_path = batch_dir / "manifest.json"
    base_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # 1. mode='training' with 'levels' deleted
    m1 = json.loads(json.dumps(base_manifest))
    m1.pop("levels", None)
    manifest_path.write_text(json.dumps(m1, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    r1 = audit_dataset([batch_dir], repo_root=_REPO_ROOT)
    assert r1["ok"] is False
    assert any(f["code"] == "manifest_invalid" for f in r1["findings"])

    # 2. mode='eval' or mode=123
    for bad_mode in ("eval", 123):
        m = json.loads(json.dumps(base_manifest))
        m["mode"] = bad_mode
        manifest_path.write_text(json.dumps(m, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
        rep = audit_dataset([batch_dir], repo_root=_REPO_ROOT)
        assert rep["ok"] is False
        assert any(f["code"] == "manifest_invalid" for f in rep["findings"])

    # 3. Deleted mode with levels=[0, 3]
    m3 = json.loads(json.dumps(base_manifest))
    m3.pop("mode", None)
    m3["levels"] = [0, 3]
    manifest_path.write_text(json.dumps(m3, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    r3 = audit_dataset([batch_dir], repo_root=_REPO_ROOT)
    assert r3["ok"] is False
    assert any(f["code"] == "manifest_invalid" for f in r3["findings"])


def test_round2_finding3_blank_prompt_style_rejected(tmp_path: Path) -> None:
    for fmt, kwargs in (
        ("raw", {"include_rlvr_fields": True}),
        ("rlvr", {"export_format": "rlvr"}),
        ("sft_chat", {"export_format": "sft_chat"}),
    ):
        src_dir = tmp_path / f"r2_f3_{fmt}"
        build_curriculum_dataset(
            seed=203,
            pairs_per_theory=1,
            pairs_per_motif=0,
            theories=("bipartite_vertex_cover",),
            output_dir=src_dir,
            **kwargs,
        )
        base_row = _read_jsonl(src_dir / "shard_0000.jsonl")[0]
        for bad_style in ("", "   "):
            rec = json.loads(json.dumps(base_row))
            if fmt == "raw":
                rec["prompt_style"] = bad_style
            else:
                rec["metadata"]["prompt_style"] = bad_style
            path = tmp_path / f"r2_f3_{fmt}_{len(bad_style)}.jsonl"
            path.write_text(json.dumps(rec, ensure_ascii=True) + "\n", encoding="utf-8")
            rep = audit_dataset([path], verify_oracles=True, strict=True, repo_root=_REPO_ROOT)
            assert rep["ok"] is False
            assert any(f["code"] == "prompt_integrity_mismatch" for f in rep["findings"])


def test_round2_finding4_macro_kind_theory_and_sft_expected_sat(tmp_path: Path) -> None:
    # 1. sft_chat macro_dag with spoofed theory
    sft_dir = tmp_path / "r2_f4_sft"
    build_curriculum_dataset(
        seed=204,
        pairs_per_theory=1,
        pairs_per_motif=1,
        theories=("bipartite_vertex_cover",),
        motifs=("linear_2",),
        export_format="sft_chat",
        output_dir=sft_dir,
    )
    sft_rows = _read_jsonl(sft_dir / "shard_0000.jsonl")
    macro_idx = next(i for i, r in enumerate(sft_rows) if r["metadata"]["kind"] == "macro_dag")
    single_idx = next(i for i, r in enumerate(sft_rows) if r["metadata"]["kind"] == "single_theory")

    bad_sft_theory = json.loads(json.dumps(sft_rows))
    bad_sft_theory[macro_idx]["metadata"]["theory"] = "bipartite_vertex_cover"
    _write_jsonl_and_update_manifest(sft_dir, "shard_0000.jsonl", bad_sft_theory)
    rep_sft = audit_dataset([sft_dir], verify_oracles=True, strict=True, repo_root=_REPO_ROOT)
    assert rep_sft["ok"] is False
    assert any(f["code"] == "prompt_integrity_mismatch" for f in rep_sft["findings"])

    # 2. Loose sft_chat missing metadata['expected_sat']
    loose_sft = json.loads(json.dumps(sft_rows[single_idx]))
    loose_sft["metadata"].pop("expected_sat", None)
    loose_sft_path = tmp_path / "r2_f4_loose_sft.jsonl"
    loose_sft_path.write_text(json.dumps(loose_sft, ensure_ascii=True) + "\n", encoding="utf-8")
    rep_loose_sft = audit_dataset([loose_sft_path], repo_root=_REPO_ROOT)
    assert rep_loose_sft["ok"] is False
    assert any(f["code"] == "invalid_record_schema" for f in rep_loose_sft["findings"])

    # 3. raw / rlvr macro_dag with spoofed kind or theory
    for fmt, kwargs in (
        ("raw", {"include_rlvr_fields": True}),
        ("rlvr", {"export_format": "rlvr"}),
    ):
        d = tmp_path / f"r2_f4_{fmt}"
        build_curriculum_dataset(
            seed=205,
            pairs_per_theory=0,
            pairs_per_motif=1,
            motifs=("linear_2",),
            output_dir=d,
            **kwargs,
        )
        rows = _read_jsonl(d / "shard_0000.jsonl")
        for field_name in ("kind", "theory"):
            mutated = json.loads(json.dumps(rows))
            if fmt == "raw":
                mutated[0][field_name] = "bipartite_vertex_cover" if field_name == "theory" else "single_theory"
            else:
                mutated[0]["ground_truth"][field_name] = (
                    "bipartite_vertex_cover" if field_name == "theory" else "single_theory"
                )
            _write_jsonl_and_update_manifest(d, "shard_0000.jsonl", mutated)
            rep = audit_dataset([d], verify_oracles=True, strict=True, repo_root=_REPO_ROOT)
            assert rep["ok"] is False
            assert any(f["code"] == "prompt_integrity_mismatch" for f in rep["findings"])


def test_round3_blocker1_and_blocker2_sft_chat_macro_dag_ports_cycles_and_aliases(
    tmp_path: Path,
) -> None:
    from theories.unsat_grading import unsat_cert_schema_hint
    from verifiers.rlvr_reward import (
        _WITNESS_SCHEMA_HINTS,
        PROMPT_STYLE_SYSTEM_PROMPTS,
    )

    def _make_sft_macro(
        name: str,
        unit_pairs: list[tuple[str, str]],
        bridge_lines: list[str],
    ) -> Path:
        witness_block = "\n".join(
            f"- {uid} ({th}): {_WITNESS_SCHEMA_HINTS[th]}" for uid, th in unit_pairs
        )
        unsat_block = "\n".join(
            f"- {uid} ({th}): {unsat_cert_schema_hint(th)}" for uid, th in unit_pairs
        )
        bridge_block = "\n".join(bridge_lines) if bridge_lines else "- (none)"
        user_msg = (
            "Solve the coupled multi-phase problem described below.\n"
            'Return ONLY a single JSON object with keys "sat", "unit_witnesses", '
            '"unsat_unit", "unsat_certificate", "bridge_values", and "unit_sat":\n'
            "{\n"
            '  "sat": true or false,\n'
            '  "unit_witnesses": {"<unit_id>": <witness>, ...} '
            "(all units if sat is true; required upstream SAT units if sat is false, else null),\n"
            '  "unsat_unit": "<unit_id>" if sat is false, else null,\n'
            '  "unsat_certificate": <unsat_certificate_for_unsat_unit> if sat is false, else null,\n'
            '  "bridge_values": {"<from> -> <to>": <number>, ...},\n'
            '  "unit_sat": {"<unit_id>": true or false, ...}\n'
            "}\n\n"
            "Expected witness schema per unit "
            "(each unit witness MUST be a JSON object matching its schema, NOT a bare JSON list):\n"
            f"{witness_block}\n\n"
            "Expected unsat_certificate schema per unit:\n"
            f"{unsat_block}\n\n"
            "Expected bridge_values keys:\n"
            f"{bridge_block}\n\n"
            "Problem:\nCoupled multi-phase test problem."
        )
        rec = {
            "item_id": f"r3_{name}",
            "messages": [
                {"role": "system", "content": PROMPT_STYLE_SYSTEM_PROMPTS["json_only"]},
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": '{"sat": true, "unit_witnesses": {}}'},
            ],
            "metadata": {
                "kind": "macro_dag",
                "theory": "macro_dag",
                "level": 0,
                "expected_sat": True,
                "theme": None,
                "motif": "linear_2",
                "bridge_mode": "explicit",
                "prompt_style": "json_only",
                "require_unsat_cert": True,
                "diagnostic_trace": True,
                "dedup_hash": "a" * 64,
                "structure_hash": "b" * 64,
                "exact_hash": "c" * 64,
            },
        }
        path = tmp_path / f"r3_{name}.jsonl"
        path.write_text(json.dumps(rec, ensure_ascii=True) + "\n", encoding="utf-8")
        return path

    valid_units = [
        ("u1:T1.1", "bipartite_vertex_cover"),
        ("u2:T2.2b", "parallel_workflow_cover"),
    ]
    # Control: valid ported acyclic edge passes prompt check
    ok_path = _make_sft_macro(
        "ok",
        valid_units,
        ["- u1:T1.1.Vertex_cover_size -> u2:T2.2b.workers: <numeric bridge value>"],
    )
    ok_rep = audit_dataset([ok_path], verify_oracles=True, strict=True, repo_root=_REPO_ROOT)
    assert not any(f["code"] == "prompt_integrity_mismatch" for f in ok_rep["findings"])

    # Blocker 1 cases
    b1_cases = (
        ("forged_port", ["- u1:T1.1.HINT_SAT -> u2:T2.2b.always_sat: <numeric bridge value>"], "invalid bridge edge list"),
        ("portless_edge", ["- u1:T1.1 -> u2:T2.2b: <numeric bridge value>"], "must include both ports"),
        ("wrong_direction", ["- u1:T1.1.k -> u2:T2.2b.Antichain_size: <numeric bridge value>"], "invalid bridge edge list"),
        (
            "dup_input_port",
            [
                "- u1:T1.1.Max_matching -> u2:T2.2b.workers: <numeric bridge value>",
                "- u1:T1.1.Vertex_cover_size -> u2:T2.2b.workers: <numeric bridge value>",
            ],
            "invalid bridge edge list",
        ),
        (
            "two_cycle",
            [
                "- u1:T1.1.Vertex_cover_size -> u2:T2.2b.workers: <numeric bridge value>",
                "- u2:T2.2b.Antichain_size -> u1:T1.1.k: <numeric bridge value>",
            ],
            "cycle",
        ),
    )
    for name, lines, expected_substr in b1_cases:
        bad_path = _make_sft_macro(name, valid_units, lines)
        rep = audit_dataset([bad_path], verify_oracles=True, strict=True, repo_root=_REPO_ROOT)
        prompts = [f for f in rep["findings"] if f["code"] == "prompt_integrity_mismatch"]
        assert prompts, f"{name} should emit prompt_integrity_mismatch"
        assert expected_substr in prompts[0]["message"], (name, prompts[0]["message"])

    # Blocker 2 cases: duplicate numeric instance IDs (mnemonic alias and leading-zero alias)
    for name, alias_units in (
        ("mnemonic_alias", [("u1:T1.1", "bipartite_vertex_cover"), ("u1:T1_excl.1", "bipartite_vertex_cover")]),
        ("leading_zero_alias", [("u1:T1.1", "bipartite_vertex_cover"), ("u01:T1.1", "bipartite_vertex_cover")]),
    ):
        alias_path = _make_sft_macro(name, alias_units, [])
        rep = audit_dataset([alias_path], verify_oracles=True, strict=True, repo_root=_REPO_ROOT)
        prompts = [f for f in rep["findings"] if f["code"] == "prompt_integrity_mismatch"]
        assert prompts, f"{name} should fail"
        assert "duplicate instance id" in prompts[0]["message"]


def test_round3_blocker3_and_blocker4_loose_spec_and_bogus_single_kind(tmp_path: Path) -> None:
    # Blocker 3: loose_spec with invalid optional string fields
    src_dir = tmp_path / "r3_src"
    build_curriculum_dataset(
        seed=301,
        pairs_per_theory=1,
        pairs_per_motif=0,
        theories=("bipartite_vertex_cover",),
        output_dir=src_dir,
    )
    raw_row = _read_jsonl(src_dir / "shard_0000.jsonl")[0]
    loose_path = tmp_path / "r3_bad_loose.json"
    bad_loose = {**raw_row["spec"], "level": 1, "theme": 123, "bridge_mode": 99}
    loose_path.write_text(json.dumps(bad_loose, ensure_ascii=True), encoding="utf-8")
    loose_rep = audit_dataset([loose_path], verify_oracles=True, strict=True, repo_root=_REPO_ROOT)
    assert loose_rep["ok"] is False
    codes = {f["code"] for f in loose_rep["findings"]}
    assert "invalid_record_schema" in codes
    assert "prompt_integrity_mismatch" in codes

    # Blocker 4: raw and rlvr single-theory records with kind='bogus'
    raw_dir = tmp_path / "r3_bogus_raw"
    build_curriculum_dataset(
        seed=302,
        pairs_per_theory=1,
        pairs_per_motif=0,
        theories=("bipartite_vertex_cover",),
        include_rlvr_fields=True,
        output_dir=raw_dir,
    )
    raw_rows = _read_jsonl(raw_dir / "shard_0000.jsonl")
    raw_rows[0]["kind"] = "bogus"
    _write_jsonl_and_update_manifest(raw_dir, "shard_0000.jsonl", raw_rows)
    raw_rep = audit_dataset([raw_dir], verify_oracles=True, strict=True, repo_root=_REPO_ROOT)
    assert raw_rep["ok"] is False
    assert any(f["code"] == "prompt_integrity_mismatch" for f in raw_rep["findings"])

    rlvr_dir = tmp_path / "r3_bogus_rlvr"
    build_curriculum_dataset(
        seed=303,
        pairs_per_theory=1,
        pairs_per_motif=0,
        theories=("bipartite_vertex_cover",),
        export_format="rlvr",
        output_dir=rlvr_dir,
    )
    rlvr_rows = _read_jsonl(rlvr_dir / "shard_0000.jsonl")
    rlvr_rows[0]["metadata"]["kind"] = "bogus"
    rlvr_rows[0]["ground_truth"]["kind"] = "bogus"
    _write_jsonl_and_update_manifest(rlvr_dir, "shard_0000.jsonl", rlvr_rows)
    rlvr_rep = audit_dataset([rlvr_dir], verify_oracles=True, strict=True, repo_root=_REPO_ROOT)
    assert rlvr_rep["ok"] is False
    assert any(f["code"] == "prompt_integrity_mismatch" for f in rlvr_rep["findings"])


def test_round4_huge_digit_unit_id_and_axis_no_crash(tmp_path: Path) -> None:
    from theories.unsat_grading import unsat_cert_schema_hint
    from verifiers.rlvr_reward import (
        _WITNESS_SCHEMA_HINTS,
        PROMPT_STYLE_SYSTEM_PROMPTS,
    )

    def _make_sft_macro(name: str, unit_pairs: list[tuple[str, str]]) -> Path:
        witness_block = "\n".join(
            f"- {uid} ({th}): {_WITNESS_SCHEMA_HINTS[th]}" for uid, th in unit_pairs
        )
        unsat_block = "\n".join(
            f"- {uid} ({th}): {unsat_cert_schema_hint(th)}" for uid, th in unit_pairs
        )
        user_msg = (
            "Solve the coupled multi-phase problem described below.\n"
            'Return ONLY a single JSON object with keys "sat", "unit_witnesses", '
            '"unsat_unit", and "unsat_certificate":\n'
            "{\n"
            '  "sat": true or false,\n'
            '  "unit_witnesses": {"<unit_id>": <witness>, ...} '
            "(all units if sat is true; required upstream SAT units if sat is false, else null),\n"
            '  "unsat_unit": "<unit_id>" if sat is false, else null,\n'
            '  "unsat_certificate": <unsat_certificate_for_unsat_unit> if sat is false, else null\n'
            "}\n\n"
            "Expected witness schema per unit "
            "(each unit witness MUST be a JSON object matching its schema, NOT a bare JSON list):\n"
            f"{witness_block}\n\n"
            "Expected unsat_certificate schema per unit:\n"
            f"{unsat_block}\n\n"
            "Problem:\nHuge digit test."
        )
        rec = {
            "item_id": f"r4_{name}",
            "messages": [
                {"role": "system", "content": PROMPT_STYLE_SYSTEM_PROMPTS["json_only"]},
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": '{"sat": true, "unit_witnesses": {}}'},
            ],
            "metadata": {
                "kind": "macro_dag",
                "theory": "macro_dag",
                "level": 0,
                "expected_sat": True,
                "theme": None,
                "motif": "linear_2",
                "bridge_mode": "explicit",
                "prompt_style": "json_only",
                "require_unsat_cert": True,
                "dedup_hash": "a" * 64,
                "structure_hash": "b" * 64,
                "exact_hash": "c" * 64,
            },
        }
        path = tmp_path / f"r4_{name}.jsonl"
        path.write_text(json.dumps(rec, ensure_ascii=True) + "\n", encoding="utf-8")
        return path

    # 1. 4500-digit unit ID with leading-zero alias: detected without int_max_str_digits crash
    huge_uid = f"u{'1' * 4500}:T1.1"
    huge_uid_alias = f"u0{'1' * 4500}:T1.1"
    uid_path = _make_sft_macro(
        "huge_uid",
        [
            (huge_uid, "bipartite_vertex_cover"),
            (huge_uid_alias, "bipartite_vertex_cover"),
        ],
    )
    uid_rep = audit_dataset([uid_path], verify_oracles=True, strict=True, repo_root=_REPO_ROOT)
    assert uid_rep["ok"] is False
    uid_prompts = [f for f in uid_rep["findings"] if f["code"] == "prompt_integrity_mismatch"]
    assert uid_prompts
    assert "duplicate instance id" in uid_prompts[0]["message"]

    # 2. 4500-digit axis index: caught as ValueError inside validate_unit_id without crash
    huge_axis = f"u1:T{'9' * 4500}.1"
    axis_path = _make_sft_macro("huge_axis", [(huge_axis, "bipartite_vertex_cover")])
    axis_rep = audit_dataset([axis_path], verify_oracles=True, strict=True, repo_root=_REPO_ROOT)
    assert axis_rep["ok"] is False
    axis_prompts = [f for f in axis_rep["findings"] if f["code"] == "prompt_integrity_mismatch"]
    assert axis_prompts
    assert "invalid unit id" in axis_prompts[0]["message"]
