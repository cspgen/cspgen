"""
Functional smoke tests for python3 -m cspgen dispatch.

Three categories:
1. Error paths - guard rails (no solver invocation)
2. --help smoke - import chain valid for every manifest stage
3. Fast end-to-end - synthesize (small budget) -> verify for pair_exclusion;
   synthesize smoke for step_precedence and critical_path_scheduling
"""

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

import cspgen
from cspgen._manifest import STAGES

ROOT = Path(__file__).parent.parent.parent


def _run(*args):
    return subprocess.run(
        [sys.executable, "-m", "cspgen", *args],
        capture_output=True, text=True, cwd=ROOT,
    )


# --- error paths ---

def test_unknown_subcommand_exits_nonzero():
    r = _run("no_such_command")
    assert r.returncode != 0


def test_synthesize_missing_theory_exits_1():
    r = _run("synthesize", "--tau", "2", "--n", "4")
    assert r.returncode == 1
    assert "--theory is required" in r.stderr


def test_synthesize_unknown_theory_exits_nonzero():
    r = _run("synthesize", "--theory", "bogus_theory", "--tau", "2", "--n", "4")
    assert r.returncode != 0
    assert "bogus_theory" in r.stderr


def test_certify_prose_missing_config_arg_exits_1():
    r = _run("certify-prose", "--config")
    assert r.returncode == 1
    assert "requires a PATH argument" in r.stderr


def test_certify_prose_nondict_config_exits_1(tmp_path):
    bad_cfg = tmp_path / "bad.json"
    bad_cfg.write_text("[1, 2, 3]")
    r = _run("certify-prose", "spec.json", "--config", str(bad_cfg))
    assert r.returncode == 1
    assert "must contain a JSON object" in r.stderr


def test_certify_prose_cli_spec_overrides_config_spec(tmp_path):
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"spec": "from_cfg.json", "level": 1}))
    # CLI positional must suppress config 'spec'; argparse must not see two positionals.
    # Expect a file-not-found or model-missing error, NOT "unrecognized arguments".
    r = _run("certify-prose", "from_cli.json", "--config", str(cfg))
    assert "unrecognized arguments" not in r.stderr


# --- --help smoke (import chain + argparse wiring for every manifest stage) ---

@pytest.mark.parametrize("stage", STAGES, ids=lambda s: s["name"])
def test_stage_help_exits_0(stage):
    r = _run(stage["name"], "--help")
    assert r.returncode == 0, f"`{stage['name']} --help` failed:\n{r.stderr}"


# --- fast end-to-end ---

def test_synthesize_pair_exclusion_and_verify():
    with tempfile.TemporaryDirectory() as tmpdir:
        out = Path(tmpdir) / "spec.json"
        r = _run("synthesize", "--theory", "pair_exclusion",
                 "--tau", "2", "--n", "4", "--budget", "50",
                 "--seed", "0", "--output", str(out))
        assert r.returncode == 0, f"synthesize pair_exclusion failed:\n{r.stderr}"
        assert out.exists()
        spec = json.loads(out.read_text())
        assert spec.get("theory") == "pair_exclusion"

        r2 = _run("verify", str(out))
        assert r2.returncode == 0, f"verify failed:\n{r2.stderr}"


def test_synthesize_step_precedence():
    with tempfile.TemporaryDirectory() as tmpdir:
        r = _run("synthesize", "--theory", "step_precedence",
                 "--n", "4", "--n-ord", "1", "--seed", "0",
                 "--output", str(Path(tmpdir) / "spec.json"))
    assert r.returncode == 0, f"synthesize step_precedence failed:\n{r.stderr}"
    spec = json.loads(r.stdout)
    assert spec.get("theory") == "step_precedence"


def test_synthesize_critical_path_scheduling():
    with tempfile.TemporaryDirectory() as tmpdir:
        r = _run("synthesize", "--theory", "critical_path_scheduling",
                 "--n", "5", "--critical-path-min", "2", "--critical-path-max", "4", "--seed", "0",
                 "--output", str(Path(tmpdir) / "spec.json"))
    assert r.returncode == 0, f"synthesize critical_path_scheduling failed:\n{r.stderr}"
    spec = json.loads(r.stdout)
    assert spec.get("theory") == "critical_path_scheduling"


def test_synthesize_and_verify_critical_path_scheduling():
    with tempfile.TemporaryDirectory() as tmpdir:
        out = Path(tmpdir) / "cps.json"
        r = _run("synthesize", "--theory", "critical_path_scheduling",
                 "--n", "5", "--critical-path-min", "2", "--critical-path-max", "4", "--seed", "0",
                 "--output", str(out))
        assert r.returncode == 0, f"synthesize critical_path_scheduling failed:\n{r.stderr}"
        assert out.exists()

        r2 = _run("verify", str(out))
        assert r2.returncode == 0, f"verify failed:\n{r2.stderr}"
        assert "PASS" in r2.stdout


def test_explore_pair_exclusion():
    r = _run("explore", "--tau", "2", "--n", "4", "--seeds", "1", "--budget", "5")
    assert r.returncode == 0, f"explore failed:\n{r.stderr}"


# --- schema introspection ---

def test_schema_returns_valid_json():
    r = _run("--schema")
    assert r.returncode == 0
    data = json.loads(r.stdout)
    assert "stages" in data


def test_schema_missing_format_arg_exits_1():
    r = _run("--schema", "--format")
    assert r.returncode != 0
    assert "requires an argument" in r.stderr


def test_schema_unknown_format_exits_1():
    r = _run("--schema", "--format", "yaml")
    assert r.returncode != 0
    assert "Unknown format" in r.stderr


@pytest.mark.parametrize("fmt_flag", [
    ("--format", "function-calling"),
    ("--format=function-calling",),
])
def test_schema_function_calling_flag_variants(fmt_flag):
    r = _run("--schema", *fmt_flag)
    assert r.returncode == 0
    data = json.loads(r.stdout)
    assert len(data["tools"]) == len(STAGES)


def test_subcommand_schema_returns_correct_name():
    r = _run("synthesize", "--schema")
    assert r.returncode == 0
    data = json.loads(r.stdout)
    assert data["name"] == "synthesize"


# --- verify step_precedence behaviour ---

def test_verify_step_precedence_passes():
    with tempfile.TemporaryDirectory() as tmpdir:
        out_stem = Path(tmpdir) / "sp.json"
        r = _run("synthesize", "--theory", "step_precedence",
                 "--n", "4", "--n-ord", "1", "--seed", "0", "--output", str(out_stem))
        assert r.returncode == 0
        sat_path = Path(tmpdir) / "sp_sat.json"
        r2 = _run("verify", str(sat_path))
        assert r2.returncode == 0
        assert "PASS" in r2.stdout
        assert "Certificates:" in r2.stdout
        stdout_tokens = [line.split() for line in r2.stdout.splitlines()]
        assert ["Order", "PASS"] in stdout_tokens
        assert ["sat_certificate", "PASS"] in stdout_tokens


# --- manifest examples linter ---

def test_all_manifest_examples_have_theory_where_required():
    for stage in STAGES:
        for ex in stage.get("examples", []):
            if "cspgen synthesize " in ex:
                assert "--theory" in ex, (
                    f"Stage '{stage['name']}' has synthesize example missing --theory: {ex}"
                )
            if "cspgen catalog" in ex:
                assert "--theory" in ex, (
                    f"Stage '{stage['name']}' has catalog example missing --theory: {ex}"
                )


def test_eval_pilot_oracle_canonical_suite_smoke(tmp_path):
    out_path = tmp_path / "oracle_report.json"
    r = _run(
        "eval-pilot",
        "--canonical-suite",
        "--per-theory-pairs",
        "1",
        "--no-macro-dag",
        "--oracle",
        "--output",
        str(out_path),
    )
    assert r.returncode == 0, f"eval-pilot --oracle failed:\n{r.stderr}"
    report = json.loads(out_path.read_text(encoding="utf-8"))
    overall = report["summary"]["overall"]
    assert overall["total_trials"] == 16
    assert overall["passed_trials"] == 16
    assert overall["pass_rate"] == 1.0


def test_batch_prose_dry_run_smoke(tmp_path):
    shutil.copy2(
        ROOT / "specs" / "pair_exclusion" / "wolf_goat_cabbage.json",
        tmp_path / "wolf_goat_cabbage.json",
    )
    r = _run("batch-prose", str(tmp_path), "--level", "2", "--dry-run")
    assert r.returncode == 0, f"batch-prose --dry-run failed:\n{r.stderr}"
    assert "DRY RUN" in r.stdout
    assert "wolf_goat_cabbage.json" in r.stdout


@pytest.mark.parametrize("flag", ["--version", "-V"])
def test_root_version_flag_outputs_version(flag):
    r = _run(flag)
    assert r.returncode == 0, r.stderr
    assert r.stderr == ""
    assert r.stdout == f"cspgen {cspgen.__version__}\n"


def test_root_help_mentions_version_and_fetch_catalogs():
    r = _run("--help")
    assert r.returncode == 0, r.stderr
    assert "--version" in r.stdout
    assert "fetch-catalogs" in r.stdout


def test_fetch_catalogs_schema_and_underscore_normalization():
    r_kebab = _run("fetch-catalogs", "--schema")
    assert r_kebab.returncode == 0, r_kebab.stderr
    data_kebab = json.loads(r_kebab.stdout)
    assert data_kebab["name"] == "fetch-catalogs"

    r_under = _run("fetch_catalogs", "--schema")
    assert r_under.returncode == 0, r_under.stderr
    data_under = json.loads(r_under.stdout)
    assert data_under == data_kebab

    r_help_under = _run("fetch_catalogs", "--help")
    assert r_help_under.returncode == 0, r_help_under.stderr
    assert "--json" in r_help_under.stdout


def test_subcommand_version_flag_is_not_hijacked_by_root():
    r = _run("fetch-catalogs", "--version")
    assert r.returncode != 0
    assert f"cspgen {cspgen.__version__}" not in r.stdout
    assert "unrecognized arguments: --version" in r.stderr


def test_fetch_catalogs_end_to_end_offline_json(tmp_path):
    empty_src = tmp_path / "empty_src"
    empty_src.mkdir()
    dest = tmp_path / "dest"
    r = _run(
        "fetch-catalogs",
        "--source-dir",
        str(empty_src),
        "--dest",
        str(dest),
        "annotated_n9.json",
        "--json",
    )
    assert r.returncode == 1
    assert r.stderr == ""
    payload = json.loads(r.stdout)
    assert payload["ok"] is False
    assert payload["error_code"] == "INVALID_ARGS"
    assert payload["retryable"] is False
    assert "annotated_n9.json" in payload["message"]

