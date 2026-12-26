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
