"""
Manifest integrity tests.

Checks that every stage in _manifest.py has the required structural keys,
and that `python3 -m cspgen --schema` returns a valid, self-consistent manifest.
"""

import importlib.metadata
import json
import subprocess
import sys
from pathlib import Path

import pytest

import cspgen
from cspgen.__main__ import _DISPATCH
from cspgen._manifest import PIPELINE_NOTES, STAGES

ROOT = Path(__file__).parent.parent.parent

REQUIRED_STAGE_KEYS = {"name", "description", "reads", "writes",
                       "input_schema", "output_schema", "notes", "examples"}

REQUIRED_INPUT_SCHEMA_KEYS = {"type", "properties", "required"}


@pytest.mark.parametrize("stage", STAGES, ids=lambda s: s["name"])
def test_stage_has_required_keys(stage):
    missing = REQUIRED_STAGE_KEYS - stage.keys()
    assert not missing, f"Stage {stage['name']!r} missing keys: {missing}"


@pytest.mark.parametrize("stage", STAGES, ids=lambda s: s["name"])
def test_stage_input_schema_structure(stage):
    schema = stage["input_schema"]
    missing = REQUIRED_INPUT_SCHEMA_KEYS - schema.keys()
    assert not missing, f"Stage {stage['name']!r} input_schema missing keys: {missing}"
    assert schema["type"] == "object"
    assert isinstance(schema["properties"], dict)
    assert isinstance(schema["required"], list)


@pytest.mark.parametrize("stage", STAGES, ids=lambda s: s["name"])
def test_stage_has_at_least_one_example(stage):
    assert stage["examples"], f"Stage {stage['name']!r} has no examples"


def test_stage_names_are_unique():
    names = [s["name"] for s in STAGES]
    assert len(names) == len(set(names)), f"Duplicate stage names: {names}"


def test_pipeline_notes_nonempty():
    assert PIPELINE_NOTES, "PIPELINE_NOTES must not be empty"


def _run_schema(*args) -> dict:
    result = subprocess.run(
        [sys.executable, "-m", "cspgen", *args],
        capture_output=True, text=True, cwd=ROOT,
    )
    assert result.returncode == 0, f"cspgen {' '.join(args)} exited {result.returncode}: {result.stderr}"
    return json.loads(result.stdout)


def test_cli_root_schema_structure():
    manifest = _run_schema("--schema")
    assert manifest["version"] == cspgen.__version__
    assert "stages" in manifest
    assert "pipeline_notes" in manifest
    assert "scripts" not in manifest
    assert len(manifest["stages"]) == len(STAGES)


def test_cli_root_schema_function_calling_format():
    manifest = _run_schema("--schema", "--format", "function-calling")
    assert "tools" in manifest
    assert "stages" not in manifest
    assert "version" not in manifest
    tool = manifest["tools"][0]
    assert tool["type"] == "function"
    fn = tool["function"]
    assert "name" in fn
    assert "description" in fn
    assert "parameters" in fn
    assert "input_schema" not in fn


def test_cli_subcommand_schema_function_calling_format():
    data = _run_schema("synthesize", "--schema", "--format", "function-calling")
    assert data["type"] == "function"
    fn = data["function"]
    assert fn["name"] == "synthesize"
    assert "parameters" in fn
    assert "input_schema" not in fn


def test_package_version_matches_pyproject_and_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    pyproject_version = cspgen._read_pyproject_version(ROOT / "pyproject.toml")
    assert pyproject_version is not None
    assert cspgen.__version__ == pyproject_version
    assert cspgen._FALLBACK_VERSION == pyproject_version

    monkeypatch.setattr(importlib.metadata, "version", lambda _name: "9.8.7")
    assert cspgen._resolve_version() == "9.8.7"

    def _missing_pkg(_name: str) -> str:
        raise importlib.metadata.PackageNotFoundError("cspgen")

    monkeypatch.setattr(importlib.metadata, "version", _missing_pkg)
    assert cspgen._resolve_version(ROOT / "pyproject.toml") == pyproject_version

    # CRLF + decoy tables must read only [project].version.
    custom_toml = tmp_path / "pyproject.toml"
    custom_toml.write_bytes(
        b'[tool.other]\r\nversion = "9.9.9"\r\n'
        b'[project]\r\nname = "cspgen"\r\nversion = "1.2.3" # inline comment\r\n'
        b'[[tool.mypy.overrides]]\r\nversion = "8.8.8"\r\n'
    )
    assert cspgen._resolve_version(custom_toml) == "1.2.3"

    # Array-table header right after [project] must exit [project] table.
    array_table_toml = tmp_path / "array_table.toml"
    array_table_toml.write_text(
        '[project]\nname = "cspgen"\n[[project.extra]]\nversion = "7.7.7"\n',
        encoding="utf-8",
    )
    assert cspgen._resolve_version(array_table_toml) == cspgen._FALLBACK_VERSION

    # Missing pyproject.toml in isolated directory falls back cleanly.
    assert cspgen._resolve_version(tmp_path / "absent.toml") == pyproject_version


@pytest.mark.parametrize("flag", ["--version", "-V"])
def test_cli_version_flag(flag: str) -> None:
    result = subprocess.run(
        [sys.executable, "-m", "cspgen", flag],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    assert result.stdout == f"cspgen {cspgen.__version__}\n"


@pytest.mark.parametrize("flag", ["--version", "-V"])
def test_cli_version_flag_rejects_extra_args(flag: str) -> None:
    result = subprocess.run(
        [sys.executable, "-m", "cspgen", flag, "--extra"],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert result.returncode == 1
    assert result.stdout == ""
    assert "does not accept extra arguments" in result.stderr


def test_cli_root_schema_stage_names_match_manifest():
    manifest = _run_schema("--schema")
    cli_names = {s["name"] for s in manifest["stages"]}
    module_names = {s["name"] for s in STAGES}
    assert cli_names == module_names


@pytest.mark.parametrize("stage", STAGES, ids=lambda s: s["name"])
def test_cli_subcommand_schema(stage):
    data = _run_schema(stage["name"], "--schema")
    assert data["name"] == stage["name"]
    assert "input_schema" in data
    assert "examples" in data


def test_manifest_stages_match_dispatch_table():
    manifest_names = {s["name"] for s in STAGES}
    dispatch_names = set(_DISPATCH.keys())
    assert manifest_names == dispatch_names, (
        f"Mismatch between _manifest.py STAGES and __main__.py _DISPATCH:\n"
        f"In manifest only: {manifest_names - dispatch_names}\n"
        f"In dispatch only: {dispatch_names - manifest_names}"
    )


def test_manifest_theories_enum_matches_repo_directories():
    synth_stage = next(s for s in STAGES if s["name"] == "synthesize")
    manifest_theories = set(synth_stage["input_schema"]["properties"]["theory"]["enum"])
    generators_dir = ROOT / "generators"
    repo_theories = {p.name for p in generators_dir.iterdir()
                     if p.is_dir() and not p.name.startswith("__")}
    assert manifest_theories == repo_theories, (
        f"Theories in manifest enum do not match generators/ directories:\n"
        f"Missing from manifest: {repo_theories - manifest_theories}\n"
        f"Stale in manifest: {manifest_theories - repo_theories}"
    )


@pytest.mark.parametrize("stage", STAGES, ids=lambda s: s["name"])
def test_stage_positional_args_declared_in_properties(stage):
    positional_args = stage.get("positional_args", [])
    properties = stage["input_schema"]["properties"]
    for arg in positional_args:
        assert arg in properties, (
            f"Stage {stage['name']!r} lists positional_arg {arg!r} "
            f"not found in input_schema.properties"
        )


@pytest.mark.parametrize("stage", STAGES, ids=lambda s: s["name"])
def test_stage_output_schema_complete(stage):
    out_schema = stage["output_schema"]
    assert isinstance(out_schema, dict), (
        f"Stage {stage['name']!r} output_schema must be a dict, got {type(out_schema).__name__}"
    )
    schema_type = out_schema.get("type")
    assert schema_type in ("object", "array"), (
        f"Stage {stage['name']!r} output_schema.type must be 'object' or 'array', got {schema_type!r}"
    )
    if schema_type == "object":
        props = out_schema.get("properties")
        assert isinstance(props, dict) and props, (
            f"Stage {stage['name']!r} object output_schema must define non-empty 'properties'"
        )
    else:
        items = out_schema.get("items")
        assert isinstance(items, dict) and items, (
            f"Stage {stage['name']!r} array output_schema must define non-empty 'items'"
        )
