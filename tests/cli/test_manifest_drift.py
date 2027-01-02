"""
Manifest drift closure tests and unified --json envelope functional tests.

Verifies exact structural parity between every dispatched script's build_parser()
and cspgen/_manifest.py STAGES, output_schema conformance, and --json contracts.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from cspgen._cli_envelope import (
    ERROR_CODES,
    classify_synthesis_error,
    emit_json,
    make_error_envelope,
)
from cspgen._manifest import STAGES
from generators.binary_clause_logic.backward_synthesizer import (
    build_parser as build_binary_clause_logic_parser,
)
from generators.bipartite_vertex_cover.backward_synthesizer import (
    build_parser as build_bipartite_vertex_cover_parser,
)
from generators.critical_path_scheduling.backward_synthesizer import (
    build_parser as build_critical_path_scheduling_parser,
)
from generators.pair_exclusion import backward_synthesizer as pair_exclusion_synth
from generators.pair_exclusion.backward_synthesizer import (
    build_parser as build_pair_exclusion_parser,
)
from generators.parallel_workflow_cover.backward_synthesizer import (
    build_parser as build_parallel_workflow_cover_parser,
)
from generators.step_precedence.backward_synthesizer import (
    build_parser as build_step_precedence_parser,
)
from generators.temporal_clause_logic.backward_synthesizer import (
    build_parser as build_temporal_clause_logic_parser,
)
from generators.weighted_exclusion.backward_synthesizer import (
    build_parser as build_weighted_exclusion_parser,
)
from prose.certify_prose import CascadeResult
from prose.certify_prose import build_parser as build_certify_prose_parser
from scripts.doctor import build_parser as build_doctor_parser
from scripts.eval.analyze_eval import build_parser as build_analyze_eval_parser
from scripts.eval.run_receiver_pilot import build_parser as build_eval_pilot_parser
from scripts.macro_dag.certify_prose_dag import MacroDAGCascadeResult
from scripts.macro_dag.certify_prose_dag import (
    build_parser as build_certify_prose_dag_parser,
)
from scripts.macro_dag.synthesize_dag import build_parser as build_synthesize_dag_parser
from scripts.prose.batch_prose import build_parser as build_batch_prose_parser
from scripts.training.audit_dataset import build_parser as build_audit_dataset_parser
from scripts.training.build_curriculum_dataset import (
    build_parser as build_training_batch_parser,
)
from scripts.training.calibrate_batch import (
    build_parser as build_calibrate_batch_parser,
)
from tools.fetch_catalogs import build_parser as build_fetch_catalogs_parser
from tools.pair_exclusion.explore_lmin import build_parser as build_explore_parser
from tools.verify_puzzle import build_parser as build_verify_parser

_REPO_ROOT = Path(__file__).resolve().parents[2]
_STAGES_BY_NAME: dict[str, dict[str, Any]] = {s["name"]: s for s in STAGES}

_SYNTHESIZE_BUILD_PARSERS: dict[str, Callable[[], argparse.ArgumentParser]] = {
    "binary_clause_logic": build_binary_clause_logic_parser,
    "bipartite_vertex_cover": build_bipartite_vertex_cover_parser,
    "critical_path_scheduling": build_critical_path_scheduling_parser,
    "pair_exclusion": build_pair_exclusion_parser,
    "parallel_workflow_cover": build_parallel_workflow_cover_parser,
    "step_precedence": build_step_precedence_parser,
    "temporal_clause_logic": build_temporal_clause_logic_parser,
    "weighted_exclusion": build_weighted_exclusion_parser,
}

_NON_SYNTHESIZE_PARSERS: dict[str, Callable[[], argparse.ArgumentParser]] = {
    "explore": build_explore_parser,
    "synthesize-dag": build_synthesize_dag_parser,
    "certify-prose": build_certify_prose_parser,
    "certify-prose-dag": build_certify_prose_dag_parser,
    "verify": build_verify_parser,
    "eval-pilot": build_eval_pilot_parser,
    "analyze-eval": build_analyze_eval_parser,
    "batch-prose": build_batch_prose_parser,
    "build-training-batch": build_training_batch_parser,
    "audit-dataset": build_audit_dataset_parser,
    "calibrate-batch": build_calibrate_batch_parser,
    "doctor": build_doctor_parser,
    "fetch-catalogs": build_fetch_catalogs_parser,
}


def _infer_json_type(action: argparse.Action) -> str:
    if isinstance(
        action,
        (
            argparse._StoreTrueAction,
            argparse._StoreFalseAction,
            argparse.BooleanOptionalAction,
        ),
    ):
        return "boolean"
    if action.nargs in ("+", "*") or isinstance(action, argparse._AppendAction):
        return "array"
    if action.type is int:
        return "integer"
    if action.type is float:
        return "number"
    return "string"


def _expected_flag_names(key: str, action: argparse.Action) -> set[str]:
    kebab = key.replace("_", "-")
    if isinstance(action, argparse.BooleanOptionalAction):
        return {f"--{kebab}", f"--no-{kebab}"}
    return {f"--{kebab}"}


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "cspgen", *args],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def _assert_error_envelope(payload: dict[str, Any], expected_code: str) -> None:
    assert payload["ok"] is False
    assert payload["error_code"] == expected_code
    assert payload["error_code"] in ERROR_CODES
    assert isinstance(payload["retryable"], bool)
    assert isinstance(payload["message"], str) and payload["message"]
    assert isinstance(payload["hint"], str) and payload["hint"]


def _value_matches_json_type(val: Any, expected_type: str | list[str]) -> bool:
    types = expected_type if isinstance(expected_type, list) else [expected_type]
    for typ in types:
        if typ == "null" and val is None:
            return True
        if typ == "boolean" and isinstance(val, bool):
            return True
        if typ == "integer" and isinstance(val, int) and not isinstance(val, bool):
            return True
        if typ == "number" and isinstance(val, (int, float)) and not isinstance(val, bool):
            return True
        if typ == "string" and isinstance(val, str):
            return True
        if typ == "array" and isinstance(val, list):
            return True
        if typ == "object" and isinstance(val, dict):
            return True
    return False


def _assert_matches_output_schema(
    payload: Any,
    schema: dict[str, Any],
    context: str,
) -> None:
    schema_type = schema["type"]
    assert _value_matches_json_type(payload, schema_type), (
        f"{context}: expected type {schema_type!r}, got {type(payload).__name__}"
    )
    if "enum" in schema:
        assert payload in schema["enum"], (
            f"{context}: value {payload!r} not in enum {schema['enum']!r}"
        )
    if isinstance(payload, dict) and "properties" in schema:
        props = schema["properties"]
        extra_keys = set(payload) - set(props)
        assert not extra_keys, f"{context}: unexpected keys not in output_schema: {sorted(extra_keys)}"
        for key, val in payload.items():
            _assert_matches_output_schema(val, props[key], f"{context}.{key}")
    elif isinstance(payload, list) and "items" in schema:
        item_schema = schema["items"]
        for idx, item in enumerate(payload):
            _assert_matches_output_schema(item, item_schema, f"{context}[{idx}]")


def _assert_stage_output_conforms(stage_name: str, payload: Any) -> None:
    _assert_matches_output_schema(
        payload,
        _STAGES_BY_NAME[stage_name]["output_schema"],
        stage_name,
    )


# ---------------------------------------------------------------------------
# Structural manifest drift closure tests
# ---------------------------------------------------------------------------


def test_all_manifest_stages_mapped_to_parsers() -> None:
    manifest_names = set(_STAGES_BY_NAME)
    mapped_names = set(_NON_SYNTHESIZE_PARSERS) | {"synthesize"}
    assert manifest_names == mapped_names


@pytest.mark.parametrize(
    "stage_name",
    sorted(_NON_SYNTHESIZE_PARSERS.keys()),
)
def test_non_synthesize_stage_manifest_parity(stage_name: str) -> None:
    stage = _STAGES_BY_NAME[stage_name]
    parser = _NON_SYNTHESIZE_PARSERS[stage_name]()

    props: dict[str, Any] = stage["input_schema"]["properties"]
    manifest_required = set(stage["input_schema"]["required"])
    manifest_positionals = list(stage.get("positional_args", []))
    dispatcher_only = {"config"} if stage_name == "certify-prose" else set()

    raw_actions = [action for action in parser._actions if action.dest != "help"]
    dests = [action.dest for action in raw_actions]
    assert len(dests) == len(set(dests)), (
        f"Stage {stage_name!r} has duplicate parser dest names: {dests}"
    )
    actions_by_dest = {action.dest: action for action in raw_actions}

    # 1. Property name set parity (accounting for dispatcher-only keys).
    manifest_keys = set(props) - dispatcher_only
    parser_keys = set(actions_by_dest)
    assert manifest_keys == parser_keys, (
        f"Stage {stage_name!r} property mismatch: "
        f"manifest_only={sorted(manifest_keys - parser_keys)}, "
        f"parser_only={sorted(parser_keys - manifest_keys)}"
    )

    # 2. Positional args parity.
    parser_positionals = [
        action.dest for action in raw_actions if not action.option_strings
    ]
    assert manifest_positionals == parser_positionals, (
        f"Stage {stage_name!r} positional_args mismatch: "
        f"manifest={manifest_positionals}, parser={parser_positionals}"
    )

    # 3-6. Flag spelling, requiredness, choices/enum, and JSON type parity.
    for key, action in actions_by_dest.items():
        schema_prop = props[key]

        if action.option_strings:
            expected_flags = _expected_flag_names(key, action)
            assert expected_flags.issubset(set(action.option_strings)), (
                f"Stage {stage_name!r} key {key!r} missing expected CLI flags "
                f"{sorted(expected_flags)} in {action.option_strings}"
            )
            is_required = bool(action.required)
        else:
            is_required = action.nargs not in ("*", "?")

        assert is_required == (key in manifest_required), (
            f"Stage {stage_name!r} key {key!r} required mismatch: "
            f"parser={is_required}, manifest={key in manifest_required}"
        )

        parser_choices = list(action.choices) if action.choices is not None else None
        manifest_enum = schema_prop.get("enum")
        assert parser_choices == manifest_enum, (
            f"Stage {stage_name!r} key {key!r} choices/enum mismatch: "
            f"parser={parser_choices}, manifest={manifest_enum}"
        )

        inferred_type = _infer_json_type(action)
        assert schema_prop.get("type") == inferred_type, (
            f"Stage {stage_name!r} key {key!r} type mismatch: "
            f"parser={inferred_type}, manifest={schema_prop.get('type')}"
        )


def test_synthesize_manifest_union_and_per_theory_parity() -> None:
    synth_stage = _STAGES_BY_NAME["synthesize"]
    props: dict[str, Any] = synth_stage["input_schema"]["properties"]
    theory_enum = set(props["theory"]["enum"])
    assert theory_enum == set(_SYNTHESIZE_BUILD_PARSERS)

    union_keys: set[str] = set()
    for theory_name, builder in sorted(_SYNTHESIZE_BUILD_PARSERS.items()):
        parser = builder()
        raw_actions = [action for action in parser._actions if action.dest != "help"]
        dests = [action.dest for action in raw_actions]
        assert len(dests) == len(set(dests)), (
            f"synthesize({theory_name}) has duplicate parser dest names: {dests}"
        )
        for action in raw_actions:
            key = action.dest
            union_keys.add(key)
            assert key in props, (
                f"synthesize({theory_name}) flag {key!r} missing from manifest"
            )

            expected_flags = _expected_flag_names(key, action)
            assert expected_flags.issubset(set(action.option_strings)), (
                f"synthesize({theory_name}) flag {key!r} missing {expected_flags} "
                f"in {action.option_strings}"
            )

            inferred_type = _infer_json_type(action)
            assert props[key].get("type") == inferred_type, (
                f"synthesize({theory_name}) key {key!r} type mismatch: "
                f"parser={inferred_type}, manifest={props[key].get('type')}"
            )

            parser_choices = list(action.choices) if action.choices is not None else None
            assert parser_choices == props[key].get("enum"), (
                f"synthesize({theory_name}) key {key!r} enum mismatch"
            )

    expected_union = set(props) - {"theory"}
    assert union_keys == expected_union, (
        f"synthesize union mismatch: "
        f"manifest_only={sorted(expected_union - union_keys)}, "
        f"parser_only={sorted(union_keys - expected_union)}"
    )


def test_prose_certificate_models_conform_to_output_schema() -> None:
    cert_prose = CascadeResult(
        certified=True,
        winning_mode="template",
        output_level=2,
        target_level=2,
        target_level_met=True,
        degraded=False,
        attempt_count=1,
        total_cascade_attempts=1,
        prose_params={"level": 2},
        prose="Rendered prose.",
        extracted_spec={"theory": "pair_exclusion"},
        cascade_log=[],
        spec={"theory": "pair_exclusion"},
        adapt_model=None,
        extract_model="test/model",
        phase_count=1,
    ).to_certificate(spec_path="spec.json", include_extracted_spec=True)
    cert_prose["vocab_domain"] = "xenoforge"
    _assert_stage_output_conforms("certify-prose", cert_prose)

    cert_dag = MacroDAGCascadeResult(
        certified=True,
        winning_mode="template",
        output_level=2,
        target_level=2,
        target_level_met=True,
        degraded=False,
        draft_sha256="abc123",
        attempt_count=1,
        total_cascade_attempts=1,
        prose_params={"level": 2},
        prose="Composed prose.",
        extracted_unit_specs={"u1:T1.2": {"theory": "pair_exclusion"}},
        cascade_log=[],
        unit_order=["u1:T1.2"],
        causal_primitives=["limits"],
        spec={"format": "macro_dag"},
        adapt_model=None,
        extract_model="test/model",
        phase_count=1,
    ).to_certificate(spec_path="dag_sat.json", include_extracted_spec=True)
    _assert_stage_output_conforms("certify-prose-dag", cert_dag)


# ---------------------------------------------------------------------------
# Envelope helper unit tests
# ---------------------------------------------------------------------------


def test_cli_envelope_helpers(capsys: pytest.CaptureFixture[str]) -> None:
    assert ERROR_CODES == frozenset(
        {
            "BUDGET_EXHAUSTED",
            "GATE_REJECTED",
            "INVALID_ARGS",
            "MISSING_MODEL_CONFIG",
            "AUDIT_FAILED",
        }
    )

    env = make_error_envelope(
        "INVALID_ARGS",
        "bad flag",
        retryable=False,
        hint="fix flag",
        details={"flag": "--n"},
    )
    assert env == {
        "ok": False,
        "error_code": "INVALID_ARGS",
        "retryable": False,
        "message": "bad flag",
        "hint": "fix flag",
        "details": {"flag": "--n"},
    }

    with pytest.raises(ValueError):
        make_error_envelope("NOT_A_CODE", "msg", retryable=False, hint="hint")

    assert classify_synthesis_error(TimeoutError("timed out"))[0] == "BUDGET_EXHAUSTED"
    assert classify_synthesis_error(RuntimeError("exhausted budget"))[0] == "BUDGET_EXHAUSTED"
    assert classify_synthesis_error(RuntimeError("within 10 retries"))[0] == "BUDGET_EXHAUSTED"
    assert classify_synthesis_error(RuntimeError("no certifiable spec"))[0] == "BUDGET_EXHAUSTED"
    assert classify_synthesis_error(RuntimeError("unable to synthesize unit"))[0] == "BUDGET_EXHAUSTED"
    assert classify_synthesis_error(RuntimeError("Gate 4a violation"))[0] == "GATE_REJECTED"
    assert classify_synthesis_error(RuntimeError("TC4 violation"))[0] == "GATE_REJECTED"
    assert classify_synthesis_error(RuntimeError("UNSAT twin produced zero UNSAT units"))[0] == "GATE_REJECTED"
    assert classify_synthesis_error(RuntimeError("SAT twin synthesis failed on unit(s): ['u1']"))[0] == "GATE_REJECTED"
    assert classify_synthesis_error(ValueError("budget must be >= 1"))[0] == "INVALID_ARGS"
    assert classify_synthesis_error(FileNotFoundError("missing.json"))[0] == "INVALID_ARGS"
    assert classify_synthesis_error(PermissionError("denied"))[0] == "INVALID_ARGS"
    assert classify_synthesis_error(IsADirectoryError("is a dir"))[0] == "INVALID_ARGS"
    assert (
        classify_synthesis_error(
            RuntimeError(
                "synthesize() for unit 'u1:T1.2' (theory='pair_exclusion') exhausted budget. "
                "Params: {'target_tau': 2, 'check_nontriviality': True}. "
                "Increase 'budget' in synthesizer_params or relax target constraints."
            )
        )[0]
        == "BUDGET_EXHAUSTED"
    )
    assert (
        classify_synthesis_error(
            RuntimeError(
                "synthesize() for unit 'u1:T1.2' exhausted budget. "
                "Params: {'check_nontriviality': False}."
            )
        )[0]
        == "BUDGET_EXHAUSTED"
    )
    assert (
        classify_synthesis_error(
            RuntimeError("exhausted budget while checking nontriviality")
        )[0]
        == "BUDGET_EXHAUSTED"
    )
    assert (
        classify_synthesis_error(
            RuntimeError("no certifiable nontrivial spec within 10 retries")
        )[0]
        == "BUDGET_EXHAUSTED"
    )
    assert (
        classify_synthesis_error(
            RuntimeError("Gate 4a violation: budget 10.0 >= U_triv 10.0")
        )[0]
        == "GATE_REJECTED"
    )
    assert (
        classify_synthesis_error(
            RuntimeError("Gate 4a failed on 'u_budget:T1.2b': scalar_bound=5 >= U_triv=4")
        )[0]
        == "GATE_REJECTED"
    )
    assert (
        classify_synthesis_error(
            RuntimeError("TC4 violation: expected UNSAT core {'u_budget:T1.2b'}")
        )[0]
        == "GATE_REJECTED"
    )
    assert (
        classify_synthesis_error(TypeError("check_nontriviality must be bool, got int"))[0]
        == "INVALID_ARGS"
    )
    from theories.base import SpecContractError

    assert classify_synthesis_error(
        SpecContractError("run_gates Gate 4: scalar_bound(spec) must be finite, got nan")
    )[:2] == ("INVALID_ARGS", False)
    assert classify_synthesis_error(
        ValueError("target_tau must be >= 2 when slack > 0 or check_nontriviality=True")
    )[:2] == ("INVALID_ARGS", False)
    assert classify_synthesis_error(
        ValueError("check_nontriviality must be a bool")
    )[:2] == ("INVALID_ARGS", False)
    assert classify_synthesis_error(
        ValueError("TC4 fan-out sibling safety violation: source 'u1' x_unsat=1")
    )[:2] == ("GATE_REJECTED", True)
    assert classify_synthesis_error(
        ValueError("target_antichain_size=3 with deficit=2 violates Gate 4b L_triv >= 2")
    )[:2] == ("GATE_REJECTED", True)
    assert classify_synthesis_error(
        RuntimeError("Gate 4a failed on 'u_retries:T1'")
    )[:2] == ("GATE_REJECTED", True)
    assert classify_synthesis_error(
        RuntimeError("within 10 retries\nParams: {'check_nontriviality': True}")
    )[:2] == ("BUDGET_EXHAUSTED", True)

    emit_json({"ok": True, "value": 1})
    captured = capsys.readouterr()
    assert json.loads(captured.out) == {"ok": True, "value": 1}
    assert captured.out.isascii()


# ---------------------------------------------------------------------------
# Functional --json envelope tests across all 8 synthesize theories & stages
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("theory", "extra_args", "writes_files"),
    [
        ("binary_clause_logic", ["--n", "3", "--seed", "0"], True),
        ("bipartite_vertex_cover", ["--target-tau", "2", "--seed", "0"], True),
        (
            "critical_path_scheduling",
            ["--n", "5", "--critical-path-min", "2", "--critical-path-max", "4", "--seed", "0"],
            True,
        ),
        ("pair_exclusion", ["--tau", "2", "--n", "4", "--budget", "50", "--seed", "0"], True),
        ("parallel_workflow_cover", ["--n", "3", "--seed", "0"], True),
        ("step_precedence", ["--n", "4", "--n-ord", "1", "--seed", "0"], True),
        ("temporal_clause_logic", ["--n", "2", "--horizon", "1", "--seed", "0"], True),
        ("weighted_exclusion", ["--seed", "0"], True),
    ],
)
def test_synthesize_all_theories_json_success(
    tmp_path: Path,
    theory: str,
    extra_args: list[str],
    writes_files: bool,
) -> None:
    out_path = tmp_path / f"{theory}_sat.json"
    proc = _run_cli(
        "synthesize",
        "--theory",
        theory,
        *extra_args,
        "--output",
        str(out_path),
        "--json",
    )
    assert proc.returncode == 0, f"{theory} failed:\n{proc.stdout}\n{proc.stderr}"
    assert proc.stderr == ""
    payload = json.loads(proc.stdout)
    _assert_stage_output_conforms("synthesize", payload)
    assert payload["ok"] is True
    assert payload["theory"] == theory
    assert payload["spec"]["theory"] == theory
    if writes_files:
        assert payload["output_path"] is not None
        assert payload["unsat_output_path"] is not None
        assert Path(payload["output_path"]).exists()
        assert Path(payload["unsat_output_path"]).exists()


def test_synthesize_binary_clause_logic_json_without_output() -> None:
    proc = _run_cli(
        "synthesize",
        "--theory",
        "binary_clause_logic",
        "--n",
        "3",
        "--seed",
        "0",
        "--json",
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stderr == ""
    payload = json.loads(proc.stdout)
    _assert_stage_output_conforms("synthesize", payload)
    assert payload["ok"] is True
    assert payload["output_path"] is None
    assert payload["unsat_output_path"] is None


def test_synthesize_json_error_envelopes_and_unwritable_output(tmp_path: Path) -> None:
    budget_proc = _run_cli(
        "synthesize",
        "--theory",
        "pair_exclusion",
        "--tau",
        "2",
        "--n",
        "4",
        "--lmin",
        "999",
        "--budget",
        "1",
        "--allow-catalog-fallback",
        "--json",
    )
    assert budget_proc.returncode == 1
    assert budget_proc.stderr == ""
    budget_payload = json.loads(budget_proc.stdout)
    _assert_error_envelope(budget_payload, "BUDGET_EXHAUSTED")
    _assert_stage_output_conforms("synthesize", budget_payload)

    bad_args_proc = _run_cli("synthesize", "--theory", "step_precedence", "--json")
    assert bad_args_proc.returncode == 1
    assert bad_args_proc.stderr == ""
    _assert_error_envelope(json.loads(bad_args_proc.stdout), "INVALID_ARGS")

    # Unwritable --output path (parent is an existing regular file -> NotADirectoryError / OSError)
    blocking_file = tmp_path / "not_a_dir"
    blocking_file.write_text("blocker", encoding="utf-8")
    unwritable_out = blocking_file / "spec.json"

    io_json_proc = _run_cli(
        "synthesize",
        "--theory",
        "binary_clause_logic",
        "--n",
        "3",
        "--seed",
        "0",
        "--output",
        str(unwritable_out),
        "--json",
    )
    assert io_json_proc.returncode == 1
    assert io_json_proc.stderr == ""
    io_payload = json.loads(io_json_proc.stdout)
    _assert_error_envelope(io_payload, "INVALID_ARGS")
    _assert_stage_output_conforms("synthesize", io_payload)

    io_plain_proc = _run_cli(
        "synthesize",
        "--theory",
        "binary_clause_logic",
        "--n",
        "3",
        "--seed",
        "0",
        "--output",
        str(unwritable_out),
    )
    assert io_plain_proc.returncode == 1
    assert io_plain_proc.stderr != ""


def test_pair_exclusion_config_errors_and_quiet_catalog_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 1. Directory passed as --config -> OSError handled cleanly under --json
    cfg_dir = tmp_path / "cfg_dir"
    cfg_dir.mkdir()
    dir_proc = _run_cli("synthesize", "--theory", "pair_exclusion", "--config", str(cfg_dir), "--json")
    assert dir_proc.returncode == 1
    assert dir_proc.stderr == ""
    _assert_error_envelope(json.loads(dir_proc.stdout), "INVALID_ARGS")

    # 2. Malformed JSON config
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{bad", encoding="utf-8")
    json_proc = _run_cli("synthesize", "--theory", "pair_exclusion", "--config", str(bad_json), "--json")
    assert json_proc.returncode == 1
    assert json_proc.stderr == ""
    _assert_error_envelope(json.loads(json_proc.stdout), "INVALID_ARGS")

    # 3. Non-dict / missing parameters / non-dict runtime
    for idx, content in enumerate(
        (
            [1, 2, 3],
            {"theory": "pair_exclusion", "parameters": "bad"},
            {"theory": "pair_exclusion", "parameters": {"tau": 2, "n": 4}, "runtime": "bad"},
        )
    ):
        cfg_file = tmp_path / f"invalid_{idx}.json"
        cfg_file.write_text(json.dumps(content), encoding="utf-8")
        proc = _run_cli("synthesize", "--theory", "pair_exclusion", "--config", str(cfg_file), "--json")
        assert proc.returncode == 1
        assert proc.stderr == ""
        _assert_error_envelope(json.loads(proc.stdout), "INVALID_ARGS")

    # 4. --allow-catalog-fallback --json suppresses fallback stderr warning
    orig_exists = Path.exists

    def _missing_n4_catalog(path_obj: Path) -> bool:
        if path_obj.name == "annotated_n4.json":
            return False
        return orig_exists(path_obj)

    monkeypatch.setattr(Path, "exists", _missing_n4_catalog)
    out_path = tmp_path / "fallback_sat.json"
    rc = pair_exclusion_synth.main(
        [
            "--tau",
            "2",
            "--n",
            "4",
            "--budget",
            "50",
            "--seed",
            "0",
            "--allow-catalog-fallback",
            "--output",
            str(out_path),
            "--json",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    payload = json.loads(captured.out)
    _assert_stage_output_conforms("synthesize", payload)
    assert payload["ok"] is True


def test_verify_json_success_and_failure_envelopes(tmp_path: Path) -> None:
    sat_path = tmp_path / "bipartite_sat.json"
    synth_proc = _run_cli(
        "synthesize",
        "--theory",
        "bipartite_vertex_cover",
        "--target-tau",
        "2",
        "--seed",
        "0",
        "--output",
        str(sat_path),
        "--json",
    )
    assert synth_proc.returncode == 0, synth_proc.stdout

    ok_proc = _run_cli("verify", str(sat_path), "--json")
    assert ok_proc.returncode == 0, ok_proc.stderr
    assert ok_proc.stderr == ""
    ok_payload = json.loads(ok_proc.stdout)
    _assert_stage_output_conforms("verify", ok_payload)
    assert ok_payload == {
        "ok": True,
        "total": 1,
        "passed": 1,
        "failed": 0,
        "results": [{"path": str(sat_path), "ok": True, "error": None}],
    }

    missing_path = tmp_path / "does_not_exist.json"
    fail_proc = _run_cli("verify", str(sat_path), str(missing_path), "--json")
    assert fail_proc.returncode == 1
    assert fail_proc.stderr == ""
    fail_payload = json.loads(fail_proc.stdout)
    _assert_error_envelope(fail_payload, "GATE_REJECTED")
    _assert_stage_output_conforms("verify", fail_payload)
    assert fail_payload["total"] == 2
    assert fail_payload["passed"] == 1
    assert fail_payload["failed"] == 1
    assert fail_payload["results"][0]["ok"] is True
    assert fail_payload["results"][1]["ok"] is False
    assert fail_payload["results"][1]["error"] is not None


def test_explore_json_success_and_error_envelopes() -> None:
    ok_proc = _run_cli(
        "explore",
        "--tau",
        "2",
        "--n",
        "4",
        "--seeds",
        "1",
        "--budget",
        "5",
        "--json",
    )
    assert ok_proc.returncode == 0, ok_proc.stderr
    ok_payload = json.loads(ok_proc.stdout)
    _assert_stage_output_conforms("explore", ok_payload)
    assert ok_payload["ok"] is True
    assert ok_payload["tau"] == 2
    assert ok_payload["n"] == 4
    assert ok_payload["tier"] == "SA"
    assert ok_payload["seeds"] == 1
    assert ok_payload["written"] is False
    expected_cfg = _REPO_ROOT / "configs" / "pair_exclusion" / "sa_tier_tau2_n4.json"
    assert Path(ok_payload["config_path"]) == expected_cfg

    budget_proc = _run_cli(
        "explore",
        "--tau",
        "2",
        "--n",
        "4",
        "--seeds",
        "1",
        "--budget",
        "1",
        "--lmin",
        "999",
        "--json",
    )
    assert budget_proc.returncode == 1
    budget_payload = json.loads(budget_proc.stdout)
    _assert_error_envelope(budget_payload, "BUDGET_EXHAUSTED")
    _assert_stage_output_conforms("explore", budget_payload)

    invalid_proc = _run_cli("explore", "--tau", "0", "--n", "4", "--json")
    assert invalid_proc.returncode == 1
    _assert_error_envelope(json.loads(invalid_proc.stdout), "INVALID_ARGS")


@pytest.mark.parametrize("pattern", ["sink_local", "upstream_induced"])
def test_synthesize_dag_rejects_duplicate_input(tmp_path: Path, pattern: str) -> None:
    source = _REPO_ROOT / "configs/macro_dag/linear_t11_t12b.json"
    skeleton = json.loads(source.read_text())
    skeleton["unsat_pattern"] = pattern
    skeleton["units"]["u3:T1.1"] = skeleton["units"]["u1:T1.1"]
    skeleton["edges"].append({"from": "u3:T1.1.Vertex_cover_size", "to": "u2:T1.2b.budget"})
    path = tmp_path / "collision.json"
    path.write_text(json.dumps(skeleton))
    proc = _run_cli("synthesize-dag", str(path), "--output-dir", str(tmp_path), "--seed", "0", "--json")
    assert proc.returncode == 1, proc.stdout
    payload = json.loads(proc.stdout)
    _assert_error_envelope(payload, "INVALID_ARGS")
    assert "u2:T1.2b.budget" in payload["message"]


def test_verify_rejects_duplicate_input_and_keeps_other_results(tmp_path: Path) -> None:
    source = _REPO_ROOT / "generated/macro_dag/linear_t11_t12b_sat.json"
    spec = json.loads(source.read_text())
    for key in ("unit_specs", "formal_records"):
        spec[key]["u3:T1.1"] = spec[key]["u1:T1.1"]
    spec["edges"].append({"from": "u3:T1.1.Vertex_cover_size", "to": "u2:T1.2b.budget"})
    path = tmp_path / "collision.json"
    path.write_text(json.dumps(spec))
    proc = _run_cli("verify", str(path), str(source), "--allow-unpaired", "--json")
    assert proc.returncode == 1, proc.stdout
    payload = json.loads(proc.stdout)
    _assert_error_envelope(payload, "INVALID_ARGS")
    assert "u2:T1.2b.budget" in payload["results"][0]["error"]
    assert payload["results"][1]["ok"] is True
    assert payload["passed"] == payload["failed"] == 1


def test_synthesize_dag_json_success_and_error_envelopes(tmp_path: Path) -> None:
    out_dir = tmp_path / "macro_out"
    ok_proc = _run_cli(
        "synthesize-dag",
        "configs/macro_dag/linear_t11_t12b.json",
        "--seed",
        "1",
        "--output-dir",
        str(out_dir),
        "--json",
    )
    assert ok_proc.returncode == 0, ok_proc.stdout
    assert ok_proc.stderr == ""
    ok_payload = json.loads(ok_proc.stdout)
    _assert_stage_output_conforms("synthesize-dag", ok_payload)
    assert ok_payload["ok"] is True
    assert Path(ok_payload["sat"]).exists()
    assert Path(ok_payload["unsat"]).exists()

    err_proc = _run_cli(
        "synthesize-dag",
        str(tmp_path / "missing_skeleton.json"),
        "--json",
    )
    assert err_proc.returncode == 1
    assert err_proc.stderr == ""
    _assert_error_envelope(json.loads(err_proc.stdout), "INVALID_ARGS")


def test_batch_prose_dry_run_json_is_side_effect_free_and_empty_glob_errors(
    tmp_path: Path,
) -> None:
    spec_dir = tmp_path / "specs"
    spec_dir.mkdir()
    shutil.copy2(
        _REPO_ROOT / "specs" / "pair_exclusion" / "wolf_goat_cabbage.json",
        spec_dir / "wolf_goat_cabbage.json",
    )
    out_dir = tmp_path / "prose_out_should_not_exist"

    dry_proc = _run_cli(
        "batch-prose",
        str(spec_dir),
        "--level",
        "2",
        "--output-dir",
        str(out_dir),
        "--dry-run",
        "--json",
    )
    assert dry_proc.returncode == 0, dry_proc.stderr
    assert not out_dir.exists(), "--dry-run must not create output_dir on disk"
    items = json.loads(dry_proc.stdout)
    _assert_stage_output_conforms("batch-prose", items)
    assert len(items) == 1
    assert items[0]["dry_run"] is True
    assert items[0]["spec"].endswith("wolf_goat_cabbage.json")
    assert items[0]["output"].endswith("wolf_goat_cabbage_l2.json")

    empty_proc = _run_cli(
        "batch-prose",
        str(spec_dir),
        "--level",
        "2",
        "--glob",
        "*.nonexistent",
        "--json",
    )
    assert empty_proc.returncode == 1
    assert empty_proc.stderr == ""
    _assert_error_envelope(json.loads(empty_proc.stdout), "INVALID_ARGS")


def test_calibrate_batch_json_output_and_error_conform(tmp_path: Path) -> None:
    trial = {
        "kind": "single_theory",
        "theory": "step_precedence",
        "level": 0,
        "passed": True,
        "reason": None,
    }
    bucket = {"total_trials": 10, "passed_trials": 10, "pass_rate": 1.0, "pass_rate_ci95": None}
    report = {
        "model": "test/model",
        "oracle": False,
        "bridge_mode": "latent",
        "summary": {
            "by_theory": {"step_precedence": bucket},
            "macro_dag_yield": {"by_motif": {}},
        },
        "trials": [trial] * 10,
    }
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    proc = _run_cli("calibrate-batch", str(path), "--json")
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["slices"][0]["changes"]
    _assert_stage_output_conforms("calibrate-batch", payload)

    missing = _run_cli("calibrate-batch", str(tmp_path / "missing.json"), "--json")
    assert missing.returncode == 1
    error = json.loads(missing.stdout)
    _assert_error_envelope(error, "INVALID_ARGS")
    _assert_stage_output_conforms("calibrate-batch", error)

    # Also check multi-manifest output with differing settings and an uncovered slice (null batch_id/current_settings).
    report2 = {
        "model": "test/model",
        "oracle": False,
        "bridge_mode": "latent",
        "summary": {
            "by_theory": {"step_precedence": bucket, "weighted_exclusion": bucket},
            "macro_dag_yield": {"by_motif": {}},
        },
        "trials": [trial] * 10 + [{**trial, "theory": "weighted_exclusion"}] * 10,
    }
    report2_path = tmp_path / "report2.json"
    report2_path.write_text(json.dumps(report2), encoding="utf-8")
    m1 = tmp_path / "manifest1.json"
    m1.write_text(
        json.dumps(
            {
                "mode": "training",
                "seed": 42,
                "size_profile": "eval_matched",
                "slack_range": [0, 2],
                "deficit_range": [1, 2],
                "levels": [0],
                "themes": ["logistics", "server_ops", "lab_protocol"],
                "bridge_modes": ["explicit", "latent"],
                "shard_size": 500,
                "format": "jsonl",
                "export_format": "rlvr",
                "twin_split": "paired",
                "prompt_style": "json_only",
                "require_unsat_cert": True,
                "include_rlvr_fields": False,
                "max_prompt_chars": 5000,
                "check_nontriviality": True,
                "counts_by_slice": {"single_theory:step_precedence": 4},
            }
        ),
        encoding="utf-8",
    )
    proc2 = _run_cli("calibrate-batch", str(report2_path), "--build-manifest", str(m1), "--json")
    assert proc2.returncode == 0, proc2.stdout + proc2.stderr
    payload2 = json.loads(proc2.stdout)
    uncovered = next(s for s in payload2["slices"] if s["name"] == "weighted_exclusion")
    assert uncovered["batch_id"] is None and uncovered["current_settings"] is None
    _assert_stage_output_conforms("calibrate-batch", payload2)


def test_audit_dataset_json_envelopes_and_invalid_cli_args(tmp_path: Path) -> None:
    missing_input = tmp_path / "missing_batch_dir"
    proc = _run_cli("audit-dataset", str(missing_input), "--json")
    assert proc.returncode == 1
    payload = json.loads(proc.stdout)
    _assert_error_envelope(payload, "AUDIT_FAILED")
    _assert_stage_output_conforms("audit-dataset", payload)
    assert payload["retryable"] is False

    # Missing required positional 'inputs' with --json emits INVALID_ARGS cleanly
    missing_args_proc = _run_cli("audit-dataset", "--json")
    assert missing_args_proc.returncode == 1
    assert missing_args_proc.stderr == ""
    _assert_error_envelope(json.loads(missing_args_proc.stdout), "INVALID_ARGS")


def test_doctor_json_conforms_to_output_schema() -> None:
    proc = _run_cli("doctor", "--json")
    assert proc.returncode == 0, proc.stderr
    assert proc.stderr == ""
    payload = json.loads(proc.stdout)
    _assert_stage_output_conforms("doctor", payload)
    assert payload["ok"] is True
    assert payload["status"] == "PASS"

    invalid_proc = _run_cli("doctor", "--unknown-flag", "--json")
    assert invalid_proc.returncode == 1
    assert invalid_proc.stderr == ""
    invalid_payload = json.loads(invalid_proc.stdout)
    _assert_error_envelope(invalid_payload, "INVALID_ARGS")
    _assert_stage_output_conforms("doctor", invalid_payload)


def test_analyze_eval_json_conforms_to_output_schema(tmp_path: Path) -> None:
    base_trials = [
        {
            "item_id": "pair1_sat",
            "kind": "single_theory",
            "theory": "step_precedence",
            "level": 2,
            "model": "mock/model",
            "expected_sat": True,
            "predicted_sat": True,
            "passed": True,
            "reason": None,
            "unit_theories": {},
            "unit_results": {},
            "prompt_tokens": 50,
            "completion_tokens": 50,
            "total_tokens": 100,
            "cost_usd": 0.001,
            "latency_s": 0.4,
            "pair_id": "pair1",
        },
        {
            "item_id": "pair1_unsat",
            "kind": "single_theory",
            "theory": "step_precedence",
            "level": 2,
            "model": "mock/model",
            "expected_sat": False,
            "predicted_sat": True,
            "passed": False,
            "reason": "sat_mismatch",
            "unit_theories": {},
            "unit_results": {},
            "prompt_tokens": 50,
            "completion_tokens": 50,
            "total_tokens": 100,
            "cost_usd": 0.001,
            "latency_s": 0.5,
            "pair_id": "pair1",
        },
    ]
    explicit_report = tmp_path / "report_l2_explicit.json"
    explicit_report.write_text(
        json.dumps(
            {
                "schema_version": "1",
                "generated_at": "2026-12-06T00:00:00+00:00",
                "model": "mock/model",
                "oracle": False,
                "bridge_mode": "explicit",
                "require_unsat_cert": False,
                "summary": {},
                "trials": base_trials,
            }
        ),
        encoding="utf-8",
    )
    latent_report = tmp_path / "report_l2_latent.json"
    latent_report.write_text(
        json.dumps(
            {
                "schema_version": "1",
                "generated_at": "2026-12-06T00:00:00+00:00",
                "model": "mock/model",
                "oracle": False,
                "bridge_mode": "latent",
                "require_unsat_cert": False,
                "summary": {},
                "trials": [
                    base_trials[0],
                    {**base_trials[1], "predicted_sat": False, "passed": True, "reason": None},
                ],
            }
        ),
        encoding="utf-8",
    )

    single_proc = _run_cli(
        "analyze-eval",
        str(explicit_report),
        "--bootstrap-samples",
        "20",
        "--json",
    )
    assert single_proc.returncode == 0, single_proc.stderr
    assert single_proc.stderr == ""
    single_payload = json.loads(single_proc.stdout)
    _assert_stage_output_conforms("analyze-eval", single_payload)
    assert single_payload["ok"] is True
    assert single_payload["report_count"] == 1

    multi_proc = _run_cli(
        "analyze-eval",
        str(explicit_report),
        str(latent_report),
        "--bootstrap-samples",
        "20",
        "--json",
    )
    assert multi_proc.returncode == 0, multi_proc.stderr
    assert multi_proc.stderr == ""
    multi_payload = json.loads(multi_proc.stdout)
    _assert_stage_output_conforms("analyze-eval", multi_payload)
    assert multi_payload["ok"] is True
    assert multi_payload["report_count"] == 2

    invalid_proc = _run_cli(
        "analyze-eval",
        str(explicit_report),
        "--bootstrap-samples",
        "0",
        "--json",
    )
    assert invalid_proc.returncode == 1
    assert invalid_proc.stderr == ""
    invalid_payload = json.loads(invalid_proc.stdout)
    _assert_error_envelope(invalid_payload, "INVALID_ARGS")
    _assert_stage_output_conforms("analyze-eval", invalid_payload)

    missing_proc = _run_cli(
        "analyze-eval",
        str(tmp_path / "missing_report.json"),
        "--json",
    )
    assert missing_proc.returncode == 1
    assert missing_proc.stderr == ""
    missing_payload = json.loads(missing_proc.stdout)
    _assert_error_envelope(missing_payload, "AUDIT_FAILED")
    _assert_stage_output_conforms("analyze-eval", missing_payload)

    gate_proc = _run_cli(
        "analyze-eval",
        str(latent_report),
        str(explicit_report),
        "--bootstrap-samples",
        "20",
        "--max-accuracy-drop",
        "0.05",
        "--json",
    )
    assert gate_proc.returncode == 2
    assert gate_proc.stderr == ""
    gate_payload = json.loads(gate_proc.stdout)
    _assert_error_envelope(gate_payload, "GATE_REJECTED")
    _assert_stage_output_conforms("analyze-eval", gate_payload)
    assert len(gate_payload["gate_failures"]) == 1


def test_eval_pilot_json_conforms_to_output_schema(tmp_path: Path) -> None:
    spec_path = tmp_path / "step_precedence.json"
    spec_path.write_text(
        json.dumps(
            {
                "theory": "step_precedence",
                "entities": ["A", "B", "C"],
                "dependencies": [["A", "B"], ["B", "C"]],
            }
        ),
        encoding="utf-8",
    )

    ok_proc = _run_cli(
        "eval-pilot",
        str(spec_path),
        "--oracle",
        "--fail-on-incomplete-oracle",
        "--min-pass-rate",
        "1.0",
        "--json",
    )
    assert ok_proc.returncode == 0, ok_proc.stderr
    assert ok_proc.stderr == ""
    ok_payload = json.loads(ok_proc.stdout)
    _assert_stage_output_conforms("eval-pilot", ok_payload)
    assert ok_payload["ok"] is True
    assert ok_payload["gate_failures"] == []
    assert ok_payload["warnings"] == []

    bad_resp = tmp_path / "bad_responses.json"
    bad_resp.write_text(
        json.dumps({"step_precedence": '{"sat": false, "witness": null}'}),
        encoding="utf-8",
    )
    gate_proc = _run_cli(
        "eval-pilot",
        str(spec_path),
        "--responses-file",
        str(bad_resp),
        "--min-pass-rate",
        "0.5",
        "--json",
    )
    assert gate_proc.returncode == 2
    assert gate_proc.stderr == ""
    gate_payload = json.loads(gate_proc.stdout)
    _assert_error_envelope(gate_payload, "GATE_REJECTED")
    _assert_stage_output_conforms("eval-pilot", gate_payload)
    assert len(gate_payload["gate_failures"]) == 1

    invalid_proc = _run_cli(
        "eval-pilot",
        str(spec_path),
        "--fail-on-incomplete-oracle",
        "--json",
    )
    assert invalid_proc.returncode == 1
    assert invalid_proc.stderr == ""
    invalid_payload = json.loads(invalid_proc.stdout)
    _assert_error_envelope(invalid_payload, "INVALID_ARGS")
    _assert_stage_output_conforms("eval-pilot", invalid_payload)


def test_fetch_catalogs_json_conforms_to_output_schema(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import hashlib

    from tools import fetch_catalogs as fetch_catalogs_mod

    src_dir = tmp_path / "src"
    dest_dir = tmp_path / "dest"
    body = b'[{"n": 9}]'
    rel_path = "catalogs/pair_exclusion/annotated_n9.json"
    src_file = src_dir / rel_path
    src_file.parent.mkdir(parents=True)
    src_file.write_bytes(body)
    digest = hashlib.sha256(body).hexdigest()

    monkeypatch.setattr(
        fetch_catalogs_mod,
        "CATALOG_MANIFEST",
        {
            "annotated_n9.json": {
                "rel_path": rel_path,
                "sha256": digest,
                "url": "https://example.invalid/annotated_n9.json",
            }
        },
    )

    rc = fetch_catalogs_mod.main(
        ["--source-dir", str(src_dir), "--dest", str(dest_dir), "--json"]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    ok_payload = json.loads(captured.out)
    _assert_stage_output_conforms("fetch-catalogs", ok_payload)
    assert ok_payload["ok"] is True
    assert ok_payload["catalogs"]["annotated_n9.json"]["status"] == "fetched"
    assert ok_payload["catalogs"]["annotated_n9.json"]["sha256"] == digest

    # Subprocess error envelopes via `python3 -m cspgen fetch-catalogs ... --json`
    unknown_proc = _run_cli("fetch-catalogs", "annotated_n99.json", "--json")
    assert unknown_proc.returncode == 1
    assert unknown_proc.stderr == ""
    unknown_payload = json.loads(unknown_proc.stdout)
    _assert_error_envelope(unknown_payload, "INVALID_ARGS")
    _assert_stage_output_conforms("fetch-catalogs", unknown_payload)

    bad_flag_proc = _run_cli("fetch-catalogs", "--unknown-flag", "--json")
    assert bad_flag_proc.returncode == 1
    assert bad_flag_proc.stderr == ""
    bad_flag_payload = json.loads(bad_flag_proc.stdout)
    _assert_error_envelope(bad_flag_payload, "INVALID_ARGS")
    _assert_stage_output_conforms("fetch-catalogs", bad_flag_payload)

    missing_verify_proc = _run_cli(
        "fetch-catalogs",
        "--verify-only",
        "--dest",
        str(tmp_path / "empty_dest"),
        "--json",
    )
    assert missing_verify_proc.returncode == 1
    assert missing_verify_proc.stderr == ""
    missing_payload = json.loads(missing_verify_proc.stdout)
    _assert_error_envelope(missing_payload, "AUDIT_FAILED")
    _assert_stage_output_conforms("fetch-catalogs", missing_payload)


def test_synthesize_output_twin_stem_and_exact_path_contracts(tmp_path: Path) -> None:
    """Verify --json output_path/unsat_output_path match exact files written for twin-stem and exact-path theories."""
    # Twin-stem theories: binary_clause_logic and step_precedence strip .json and write <stem>_sat.json + <stem>_unsat.json
    bcl_arg = tmp_path / "bcl_custom.json"
    bcl_proc = _run_cli(
        "synthesize",
        "--theory",
        "binary_clause_logic",
        "--n",
        "3",
        "--seed",
        "0",
        "--output",
        str(bcl_arg),
        "--json",
    )
    assert bcl_proc.returncode == 0, bcl_proc.stderr
    assert bcl_proc.stderr == ""
    bcl_payload = json.loads(bcl_proc.stdout)
    _assert_stage_output_conforms("synthesize", bcl_payload)
    expected_bcl_sat = tmp_path / "bcl_custom_sat.json"
    expected_bcl_unsat = tmp_path / "bcl_custom_unsat.json"
    assert Path(bcl_payload["output_path"]) == expected_bcl_sat
    assert Path(bcl_payload["unsat_output_path"]) == expected_bcl_unsat
    assert expected_bcl_sat.is_file()
    assert expected_bcl_unsat.is_file()
    assert not bcl_arg.exists()

    # Stem without .json suffix on binary_clause_logic produces the same twin-stem filenames
    bcl_stem_arg = tmp_path / "bcl_bare"
    bcl_stem_proc = _run_cli(
        "synthesize",
        "--theory",
        "binary_clause_logic",
        "--n",
        "3",
        "--seed",
        "0",
        "--output",
        str(bcl_stem_arg),
        "--json",
    )
    assert bcl_stem_proc.returncode == 0, bcl_stem_proc.stderr
    bcl_stem_payload = json.loads(bcl_stem_proc.stdout)
    assert Path(bcl_stem_payload["output_path"]) == tmp_path / "bcl_bare_sat.json"
    assert Path(bcl_stem_payload["unsat_output_path"]) == tmp_path / "bcl_bare_unsat.json"
    assert Path(bcl_stem_payload["output_path"]).is_file()
    assert Path(bcl_stem_payload["unsat_output_path"]).is_file()

    sp_arg = tmp_path / "sp_custom.json"
    sp_proc = _run_cli(
        "synthesize",
        "--theory",
        "step_precedence",
        "--n",
        "4",
        "--n-ord",
        "1",
        "--seed",
        "0",
        "--output",
        str(sp_arg),
        "--json",
    )
    assert sp_proc.returncode == 0, sp_proc.stderr
    sp_payload = json.loads(sp_proc.stdout)
    assert Path(sp_payload["output_path"]) == tmp_path / "sp_custom_sat.json"
    assert Path(sp_payload["unsat_output_path"]) == tmp_path / "sp_custom_unsat.json"
    assert Path(sp_payload["output_path"]).is_file()
    assert Path(sp_payload["unsat_output_path"]).is_file()
    assert not sp_arg.exists()

    # Exact-path theory: writes SAT to exact --output path and UNSAT to <stem>_unsat.json
    bvc_arg = tmp_path / "bvc_exact.json"
    bvc_proc = _run_cli(
        "synthesize",
        "--theory",
        "bipartite_vertex_cover",
        "--target-tau",
        "2",
        "--seed",
        "0",
        "--output",
        str(bvc_arg),
        "--json",
    )
    assert bvc_proc.returncode == 0, bvc_proc.stderr
    bvc_payload = json.loads(bvc_proc.stdout)
    assert Path(bvc_payload["output_path"]) == bvc_arg
    assert Path(bvc_payload["unsat_output_path"]) == tmp_path / "bvc_exact_unsat.json"
    assert bvc_arg.is_file()
    assert (tmp_path / "bvc_exact_unsat.json").is_file()


def test_certify_prose_dag_cli_bridge_mode_flag() -> None:
    dag_spec = _REPO_ROOT / "generated" / "macro_dag" / "budget_t12_t22a_sat.json"
    exp_proc = _run_cli(
        "certify-prose-dag",
        str(dag_spec),
        "--level",
        "2",
        "--bridge-mode",
        "explicit",
        "--no-gate",
    )
    lat_proc = _run_cli(
        "certify-prose-dag",
        str(dag_spec),
        "--level",
        "2",
        "--bridge-mode",
        "latent",
        "--no-gate",
    )
    assert exp_proc.returncode == 0, exp_proc.stderr
    assert lat_proc.returncode == 0, lat_proc.stderr
    assert exp_proc.stdout != lat_proc.stdout
    assert "7 time units" in exp_proc.stdout
    assert "7 time units" not in lat_proc.stdout

    bad_proc = _run_cli(
        "certify-prose-dag",
        str(dag_spec),
        "--level",
        "2",
        "--bridge-mode",
        "bogus",
        "--no-gate",
    )
    assert bad_proc.returncode == 2



