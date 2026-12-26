"""Tests for scripts/doctor.py and `python3 -m cspgen doctor`."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from scripts.doctor import main as doctor_main
from scripts.doctor import render_human_summary, run_doctor

_REPO_ROOT = Path(__file__).resolve().parents[2]

_SENTINEL_SECRETS: dict[str, str] = {
    "LLM_API_KEY": "SENTINEL_LLM_API_KEY_9f2a",
    "OPENROUTER_API_KEY": "SENTINEL_OPENROUTER_KEY_7c1d",
    "GEMINI_API_KEY": "SENTINEL_GEMINI_KEY_4b8e",
    "OPENAI_API_KEY": "SENTINEL_OPENAI_KEY_2e5c",
    "ANTHROPIC_API_KEY": "SENTINEL_ANTHROPIC_KEY_8a3f",
}


class _FakeHTTPResponse:
    def __init__(self, payload: dict[str, Any], status: int = 200) -> None:
        self._body = json.dumps(payload).encode("utf-8")
        self.status = status

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None


def test_doctor_offline_inventory_and_timing(monkeypatch: pytest.MonkeyPatch) -> None:
    def _no_network(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Offline doctor must never call urllib.request.urlopen")

    monkeypatch.setattr(urllib.request, "urlopen", _no_network)

    report = run_doctor(check_endpoint=False, env={})
    assert report["ok"] is True
    assert report["status"] == "PASS"
    assert report["elapsed_s"] < 2.0
    assert report["issues"] == []
    assert report["error_code"] is None
    assert report["retryable"] is None
    assert report["message"] is None
    assert report["hint"] is None

    py = report["python"]
    assert Path(py["executable"]).exists()
    assert isinstance(py["version"], str) and py["version"]
    assert py["required_ok"] is True
    assert py["packages"]["networkx"] is True
    assert py["packages"]["pydantic"] is True
    assert py["packages"]["z3"] is True
    assert py["packages"]["clingo"] is True
    assert set(py["packages"]) == {
        "networkx",
        "pydantic",
        "z3",
        "clingo",
        "litellm",
        "dotenv",
    }
    summary = render_human_summary(report)
    summary_lines = summary.splitlines()
    req_line = next(line for line in summary_lines if line.startswith("  required:"))
    opt_line = next(line for line in summary_lines if line.startswith("  optional:"))
    assert "z3=" in req_line and "clingo=" in req_line
    assert "litellm=" in opt_line and "dotenv=" in opt_line

    reg = report["registries"]
    assert reg["ok"] is True
    assert reg["parity_ok"] is True
    assert reg["theory_registry_count"] == 8
    assert reg["interlock_registry_count"] == 8
    assert len(reg["theories_present"]) == 8
    assert reg["slots_present"] == [
        "T1.1",
        "T1.2",
        "T1.2b",
        "T2.1",
        "T2.2a",
        "T2.2b",
        "T3.1",
        "T3.2",
    ]

    mdag = report["macro_dag"]
    assert mdag["ok"] is True
    assert mdag["skeleton_count"] == 22
    assert mdag["benchmark_twin_file_count"] == 44

    cats = report["held_out_catalogs"]
    assert cats["ok"] is True
    assert cats["theories_ok"] == 8
    assert cats["total_theories"] == 8
    for theory_name, entry in cats["by_theory"].items():
        assert entry["ok"] is True, f"{theory_name}: {entry}"
        assert entry["pairs"] >= 10, f"{theory_name}: {entry}"

    ep = report["endpoint_and_env"]
    assert ep["llm_api_base"] is None
    assert ep["endpoint_probe"] == {
        "checked": False,
        "reachable": None,
        "status_code": None,
        "models_count": None,
        "error": None,
    }

    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-m", "cspgen", "doctor", "--json"],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    wall_s = time.perf_counter() - t0
    assert proc.returncode == 0, proc.stderr
    assert proc.stderr == ""
    assert wall_s < 5.0
    cli_report = json.loads(proc.stdout)
    assert cli_report["ok"] is True
    assert cli_report["elapsed_s"] < 2.0


def test_doctor_never_leaks_secrets_in_json_or_human_output() -> None:
    custom_env = {
        **_SENTINEL_SECRETS,
        "LLM_API_BASE": "http://127.0.0.1:8000/v1",
        "PROSE_MODEL": "openai/qwen2.5-7b",
        "ADAPT_MODEL": "openai/qwen2.5-7b",
        "EXTRACT_MODEL": "openai/qwen2.5-7b",
        "RECEIVER_MODEL": "openai/qwen2.5-7b",
    }

    prev_base = os.environ.get("LLM_API_BASE")
    prev_key = os.environ.get("LLM_API_KEY")
    report = run_doctor(check_endpoint=False, env=custom_env)
    assert os.environ.get("LLM_API_BASE") == prev_base
    assert os.environ.get("LLM_API_KEY") == prev_key

    assert report["endpoint_and_env"]["llm_api_base"] == "http://127.0.0.1:8000/v1"
    env_flags = report["endpoint_and_env"]["env_vars"]
    assert all(val is True for val in env_flags.values())

    report_json = json.dumps(report, ensure_ascii=True, allow_nan=False)
    human_summary = render_human_summary(report)
    for secret in _SENTINEL_SECRETS.values():
        assert secret not in report_json
        assert secret not in human_summary

    sub_env = {**os.environ, **custom_env}
    for cli_args in (["doctor", "--json"], ["doctor"]):
        proc = subprocess.run(
            [sys.executable, "-m", "cspgen", *cli_args],
            cwd=_REPO_ROOT,
            env=sub_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert proc.stderr == ""
        for secret in _SENTINEL_SECRETS.values():
            assert secret not in proc.stdout
            assert secret not in proc.stderr


def test_doctor_check_endpoint_reachable_mocked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_requests: list[urllib.request.Request] = []

    def _fake_urlopen(req: urllib.request.Request, timeout: float = 0.0) -> _FakeHTTPResponse:
        seen_requests.append(req)
        assert timeout == 3.0
        return _FakeHTTPResponse({"data": [{"id": "qwen2.5-7b"}]}, status=200)

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    report = run_doctor(
        check_endpoint=True,
        env={
            "LLM_API_BASE": "http://127.0.0.1:8000/v1/",
            "LLM_API_KEY": _SENTINEL_SECRETS["LLM_API_KEY"],
        },
    )
    assert report["ok"] is True
    assert report["status"] == "PASS"
    assert report["error_code"] is None
    probe = report["endpoint_and_env"]["endpoint_probe"]
    assert probe == {
        "checked": True,
        "reachable": True,
        "status_code": 200,
        "models_count": 1,
        "error": None,
    }
    assert len(seen_requests) == 1
    assert seen_requests[0].full_url == "http://127.0.0.1:8000/v1/models"
    assert (
        seen_requests[0].get_header("Authorization")
        == f"Bearer {_SENTINEL_SECRETS['LLM_API_KEY']}"
    )
    assert _SENTINEL_SECRETS["LLM_API_KEY"] not in json.dumps(report)


def test_doctor_check_endpoint_unreachable_and_unset_mocked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = _SENTINEL_SECRETS["LLM_API_KEY"]

    def _fail_urlerror(req: urllib.request.Request, timeout: float = 0.0) -> Any:
        raise urllib.error.URLError(f"connection refused with token {secret}")

    monkeypatch.setattr(urllib.request, "urlopen", _fail_urlerror)

    unreachable_report = run_doctor(
        check_endpoint=True,
        env={"LLM_API_BASE": "http://127.0.0.1:8000/v1", "LLM_API_KEY": secret},
    )
    assert unreachable_report["ok"] is False
    assert unreachable_report["status"] == "FAIL"
    assert unreachable_report["error_code"] == "MISSING_MODEL_CONFIG"
    assert unreachable_report["retryable"] is True
    probe = unreachable_report["endpoint_and_env"]["endpoint_probe"]
    assert probe["checked"] is True
    assert probe["reachable"] is False
    assert probe["status_code"] is None
    assert probe["models_count"] is None
    assert isinstance(probe["error"], str) and probe["error"]
    assert secret not in json.dumps(unreachable_report)

    unset_report = run_doctor(check_endpoint=True, env={})
    assert unset_report["ok"] is False
    assert unset_report["status"] == "FAIL"
    assert unset_report["error_code"] == "MISSING_MODEL_CONFIG"
    assert unset_report["retryable"] is False
    assert unset_report["endpoint_and_env"]["endpoint_probe"] == {
        "checked": True,
        "reachable": False,
        "status_code": None,
        "models_count": None,
        "error": "LLM_API_BASE is not set",
    }

    bad_scheme_report = run_doctor(
        check_endpoint=True,
        env={"LLM_API_BASE": "file:///etc/passwd"},
    )
    assert bad_scheme_report["ok"] is False
    assert bad_scheme_report["error_code"] == "MISSING_MODEL_CONFIG"
    assert bad_scheme_report["endpoint_and_env"]["endpoint_probe"]["reachable"] is False


def test_doctor_offline_failure_and_invalid_cli_args(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    empty_repo_report = run_doctor(check_endpoint=False, repo_root=tmp_path, env={})
    assert empty_repo_report["ok"] is False
    assert empty_repo_report["status"] == "FAIL"
    assert empty_repo_report["error_code"] == "AUDIT_FAILED"
    assert empty_repo_report["retryable"] is False
    assert empty_repo_report["issues"]

    invalid_proc = subprocess.run(
        [sys.executable, "-m", "cspgen", "doctor", "--bad-flag", "--json"],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert invalid_proc.returncode == 1
    assert invalid_proc.stderr == ""
    err_payload = json.loads(invalid_proc.stdout)
    assert err_payload["ok"] is False
    assert err_payload["error_code"] == "INVALID_ARGS"
    assert err_payload["retryable"] is False

    # Verify HTTP error path cleanly sets status_code without leaking secrets
    err_fp = io.BytesIO(b"Unauthorized")
    http_err = urllib.error.HTTPError(
        "http://127.0.0.1:8000/v1/models",
        401,
        f"Unauthorized {_SENTINEL_SECRETS['LLM_API_KEY']}",
        hdrs=None,  # type: ignore[arg-type]
        fp=err_fp,
    )
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(urllib.request, "urlopen", lambda *a, **kw: (_ for _ in ()).throw(http_err))
        mp.setenv("LLM_API_BASE", "http://127.0.0.1:8000/v1")
        mp.setenv("LLM_API_KEY", _SENTINEL_SECRETS["LLM_API_KEY"])
        rc = doctor_main(["--check-endpoint", "--json"])
    assert rc == 1
    out = capsys.readouterr().out
    parsed = json.loads(out)
    assert parsed["ok"] is False
    assert parsed["error_code"] == "MISSING_MODEL_CONFIG"
    assert parsed["endpoint_and_env"]["endpoint_probe"]["status_code"] == 401
    assert _SENTINEL_SECRETS["LLM_API_KEY"] not in out


def test_doctor_sanitizes_url_userinfo_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    userinfo_url = "http://alice:supersecret99@127.0.0.1:8000/v1"
    offline_report = run_doctor(check_endpoint=False, env={"LLM_API_BASE": userinfo_url})
    assert offline_report["ok"] is True
    assert offline_report["endpoint_and_env"]["llm_api_base"] == "http://[REDACTED]@127.0.0.1:8000/v1"
    offline_json = json.dumps(offline_report)
    offline_human = render_human_summary(offline_report)
    for token in ("alice", "supersecret99"):
        assert token not in offline_json
        assert token not in offline_human

    seen_urls: list[str] = []

    def _fail_with_url(req: urllib.request.Request, timeout: float = 0.0) -> Any:
        seen_urls.append(req.full_url)
        raise urllib.error.URLError(f"failed connecting to {req.full_url}")

    monkeypatch.setattr(urllib.request, "urlopen", _fail_with_url)

    probe_report = run_doctor(check_endpoint=True, env={"LLM_API_BASE": userinfo_url})
    assert seen_urls == ["http://alice:supersecret99@127.0.0.1:8000/v1/models"]
    assert probe_report["ok"] is False
    assert probe_report["error_code"] == "MISSING_MODEL_CONFIG"
    probe_json = json.dumps(probe_report)
    probe_human = render_human_summary(probe_report)
    for token in ("alice", "supersecret99"):
        assert token not in probe_json
        assert token not in probe_human


def test_doctor_required_vs_optional_package_classification(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib.util

    orig_find_spec = importlib.util.find_spec

    def _missing(*names: str) -> Any:
        def _fake(name: str, package: str | None = None) -> Any:
            if name in names:
                return None
            return orig_find_spec(name, package)

        return _fake

    monkeypatch.setattr(importlib.util, "find_spec", _missing("litellm", "dotenv"))
    opt_report = run_doctor(check_endpoint=False, env={})
    assert opt_report["ok"] is True
    assert opt_report["python"]["required_ok"] is True
    assert opt_report["python"]["missing_required"] == []

    for req_pkg in ("z3", "clingo"):
        monkeypatch.setattr(importlib.util, "find_spec", _missing(req_pkg))
        req_report = run_doctor(check_endpoint=False, env={})
        assert req_report["ok"] is False
        assert req_report["python"]["required_ok"] is False
        assert req_report["python"]["missing_required"] == [req_pkg]
        hint = req_report["hint"]
        assert isinstance(hint, str)
        for pkg in ("networkx", "pydantic", "z3", "clingo"):
            assert pkg in hint
