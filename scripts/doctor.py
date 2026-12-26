"""Fast offline preflight health and inventory check for cspgen (`python3 -m cspgen doctor`)."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from cspgen._cli_envelope import emit_json, parse_args_json_aware
from cspgen._paths import data_root, output_root
from prose._optional_llm import load_dotenv_if_available
from prose.llm_endpoint import endpoint_kwargs

_REPO_ROOT = data_root()

_REQUIRED_PACKAGES: tuple[str, ...] = ("networkx", "pydantic", "z3", "clingo")
_OPTIONAL_PACKAGES: tuple[str, ...] = ("litellm", "dotenv")

_EXPECTED_THEORIES: tuple[str, ...] = (
    "binary_clause_logic",
    "bipartite_vertex_cover",
    "critical_path_scheduling",
    "pair_exclusion",
    "parallel_workflow_cover",
    "step_precedence",
    "temporal_clause_logic",
    "weighted_exclusion",
)

_EXPECTED_INTERLOCK_SLOTS: tuple[str, ...] = (
    "T1.1",
    "T1.2",
    "T1.2b",
    "T2.1",
    "T2.2a",
    "T2.2b",
    "T3.1",
    "T3.2",
)

_CATALOG_THEORIES: tuple[str, ...] = (
    "binary_clause_logic",
    "bipartite_vertex_cover",
    "critical_path_scheduling",
    "parallel_workflow_cover",
    "step_precedence",
    "temporal_clause_logic",
    "weighted_exclusion",
)

_ENV_VAR_NAMES: tuple[str, ...] = (
    "LLM_API_KEY",
    "OPENROUTER_API_KEY",
    "GEMINI_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "PROSE_MODEL",
    "ADAPT_MODEL",
    "EXTRACT_MODEL",
    "RECEIVER_MODEL",
)

_SECRET_ENV_VARS: tuple[str, ...] = (
    "LLM_API_KEY",
    "OPENROUTER_API_KEY",
    "GEMINI_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
)

_EXPECTED_SKELETONS = 22
_EXPECTED_BENCHMARK_TWINS = 44
_EXPECTED_MIN_PAIRS = 10
_ENDPOINT_TIMEOUT_S = 3.0


def _check_python() -> tuple[dict[str, Any], list[str]]:
    packages: dict[str, bool] = {}
    for pkg in (*_REQUIRED_PACKAGES, *_OPTIONAL_PACKAGES):
        packages[pkg] = importlib.util.find_spec(pkg) is not None
    missing_required = [pkg for pkg in _REQUIRED_PACKAGES if not packages[pkg]]
    required_ok = not missing_required
    issues: list[str] = []
    if missing_required:
        issues.append(f"python: missing required package(s): {', '.join(missing_required)}")
    return (
        {
            "executable": sys.executable,
            "version": platform.python_version(),
            "packages": packages,
            "required_ok": required_ok,
            "missing_required": missing_required,
        },
        issues,
    )


def _check_registries() -> tuple[dict[str, Any], list[str]]:
    issues: list[str] = []
    try:
        from theories.interlock_registry import INTERLOCK_REGISTRY
        from theories.registry import THEORY_REGISTRY
    except Exception as exc:  # pragma: no cover - defensive import guard
        err = f"Failed to import registries: {exc}"
        issues.append(f"registries: {err}")
        return (
            {
                "ok": False,
                "theory_registry_count": 0,
                "interlock_registry_count": 0,
                "expected_count": len(_EXPECTED_THEORIES),
                "theories_present": [],
                "missing_theories": list(_EXPECTED_THEORIES),
                "extra_theories": [],
                "slots_present": [],
                "missing_slots": list(_EXPECTED_INTERLOCK_SLOTS),
                "extra_slots": [],
                "parity_ok": False,
                "error": err,
            },
            issues,
        )

    theories_present = sorted(THEORY_REGISTRY.keys())
    slots_present = sorted(INTERLOCK_REGISTRY.keys())
    expected_theories_set = set(_EXPECTED_THEORIES)
    expected_slots_set = set(_EXPECTED_INTERLOCK_SLOTS)

    missing_theories = sorted(expected_theories_set - set(theories_present))
    extra_theories = sorted(set(theories_present) - expected_theories_set)
    missing_slots = sorted(expected_slots_set - set(slots_present))
    extra_slots = sorted(set(slots_present) - expected_slots_set)

    non_callable = [name for name, fn in THEORY_REGISTRY.items() if not callable(fn)]
    bad_slots = [
        slot
        for slot, entry in INTERLOCK_REGISTRY.items()
        if not (
            isinstance(entry, dict)
            and "class" in entry
            and isinstance(entry.get("ports_in"), dict)
            and bool(entry.get("ports_in"))
            and isinstance(entry.get("ports_out"), dict)
            and bool(entry.get("ports_out"))
        )
    ]

    parity_ok = (
        not missing_theories
        and not extra_theories
        and not missing_slots
        and not extra_slots
        and not non_callable
        and not bad_slots
        and len(theories_present) == len(slots_present) == len(_EXPECTED_THEORIES)
    )

    if missing_theories:
        issues.append(f"registries: missing THEORY_REGISTRY entries: {missing_theories}")
    if extra_theories:
        issues.append(f"registries: unexpected THEORY_REGISTRY entries: {extra_theories}")
    if missing_slots:
        issues.append(f"registries: missing INTERLOCK_REGISTRY slots: {missing_slots}")
    if extra_slots:
        issues.append(f"registries: unexpected INTERLOCK_REGISTRY slots: {extra_slots}")
    if non_callable:
        issues.append(f"registries: non-callable THEORY_REGISTRY entries: {non_callable}")
    if bad_slots:
        issues.append(f"registries: malformed INTERLOCK_REGISTRY slots: {bad_slots}")

    return (
        {
            "ok": parity_ok,
            "theory_registry_count": len(theories_present),
            "interlock_registry_count": len(slots_present),
            "expected_count": len(_EXPECTED_THEORIES),
            "theories_present": theories_present,
            "missing_theories": missing_theories,
            "extra_theories": extra_theories,
            "slots_present": slots_present,
            "missing_slots": missing_slots,
            "extra_slots": extra_slots,
            "parity_ok": parity_ok,
            "error": None,
        },
        issues,
    )


def _check_macro_dag(root: Path) -> tuple[dict[str, Any], list[str]]:
    skeleton_dir = root / "configs" / "macro_dag"
    twins_dir = root / "generated" / "macro_dag"
    skeleton_count = len(list(skeleton_dir.glob("*.json"))) if skeleton_dir.is_dir() else 0
    twin_count = len(list(twins_dir.glob("*.json"))) if twins_dir.is_dir() else 0

    issues: list[str] = []
    if skeleton_count != _EXPECTED_SKELETONS:
        issues.append(
            f"macro_dag: expected {_EXPECTED_SKELETONS} skeletons in configs/macro_dag/, found {skeleton_count}"
        )
    if twin_count != _EXPECTED_BENCHMARK_TWINS:
        issues.append(
            f"macro_dag: expected {_EXPECTED_BENCHMARK_TWINS} benchmark twins in generated/macro_dag/, found {twin_count}"
        )

    ok = skeleton_count == _EXPECTED_SKELETONS and twin_count == _EXPECTED_BENCHMARK_TWINS
    return (
        {
            "ok": ok,
            "skeleton_count": skeleton_count,
            "expected_skeletons": _EXPECTED_SKELETONS,
            "benchmark_twin_file_count": twin_count,
            "expected_benchmark_twin_files": _EXPECTED_BENCHMARK_TWINS,
        },
        issues,
    )


def _count_catalog_pairs(catalog_path: Path) -> tuple[int, int, int, str | None]:
    if not catalog_path.is_file():
        return 0, 0, 0, f"missing catalog file: {catalog_path.name}"
    try:
        entries = json.loads(catalog_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return 0, 0, 0, f"failed to read catalog: {exc}"
    if not isinstance(entries, list):
        return 0, 0, 0, "catalog JSON must be a list"

    sat_count = 0
    unsat_count = 0
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        if isinstance(entry.get("unsat_twin"), dict):
            sat_count += 1
            unsat_count += 1
        elif entry.get("sat") is True:
            sat_count += 1
        elif entry.get("sat") is False:
            unsat_count += 1

    pairs = min(sat_count, unsat_count)
    return pairs, sat_count, unsat_count, None


def _count_pair_exclusion_pairs(specs_dir: Path) -> tuple[int, int, int, str | None]:
    if not specs_dir.is_dir():
        return 0, 0, 0, "missing specs/pair_exclusion directory"
    kept = 0
    for path in sorted(specs_dir.glob("*.json")):
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return 0, 0, 0, f"failed to read {path.name}: {exc}"
        if not isinstance(raw, dict):
            continue
        if raw.get("_prose_evaluation") is False:
            continue
        kept += 1
    return kept, kept, kept, None


def _check_held_out_catalogs(root: Path) -> tuple[dict[str, Any], list[str]]:
    by_theory: dict[str, dict[str, Any]] = {}
    issues: list[str] = []

    (
        pair_exclusion_pairs,
        pair_exclusion_sat,
        pair_exclusion_unsat,
        pair_exclusion_err,
    ) = _count_pair_exclusion_pairs(root / "specs" / "pair_exclusion")
    pair_exclusion_ok = (
        pair_exclusion_err is None and pair_exclusion_pairs >= _EXPECTED_MIN_PAIRS
    )
    by_theory["pair_exclusion"] = {
        "source": "specs/pair_exclusion/*.json",
        "pairs": pair_exclusion_pairs,
        "sat_count": pair_exclusion_sat,
        "unsat_count": pair_exclusion_unsat,
        "ok": pair_exclusion_ok,
        "error": pair_exclusion_err,
    }
    if pair_exclusion_err:
        issues.append(f"held_out_catalogs[pair_exclusion]: {pair_exclusion_err}")
    elif pair_exclusion_pairs < _EXPECTED_MIN_PAIRS:
        issues.append(
            f"held_out_catalogs[pair_exclusion]: expected >= {_EXPECTED_MIN_PAIRS} pairs, "
            f"found {pair_exclusion_pairs}"
        )

    for theory_name in _CATALOG_THEORIES:
        cat_path = root / "catalogs" / theory_name / "canonical.json"
        pairs, sat_count, unsat_count, err = _count_catalog_pairs(cat_path)
        entry_ok = err is None and pairs >= _EXPECTED_MIN_PAIRS
        by_theory[theory_name] = {
            "source": f"catalogs/{theory_name}/canonical.json",
            "pairs": pairs,
            "sat_count": sat_count,
            "unsat_count": unsat_count,
            "ok": entry_ok,
            "error": err,
        }
        if err:
            issues.append(f"held_out_catalogs[{theory_name}]: {err}")
        elif pairs < _EXPECTED_MIN_PAIRS:
            issues.append(
                f"held_out_catalogs[{theory_name}]: expected >= {_EXPECTED_MIN_PAIRS} pairs, found {pairs}"
            )

    sorted_by_theory = {k: by_theory[k] for k in _EXPECTED_THEORIES}
    theories_ok = sum(1 for v in sorted_by_theory.values() if v["ok"])
    all_ok = theories_ok == len(_EXPECTED_THEORIES)
    return (
        {
            "ok": all_ok,
            "expected_min_pairs_per_theory": _EXPECTED_MIN_PAIRS,
            "theories_ok": theories_ok,
            "total_theories": len(_EXPECTED_THEORIES),
            "by_theory": sorted_by_theory,
        },
        issues,
    )


def _sanitize_url_userinfo(url: str) -> tuple[str, list[str]]:
    """Strip/mask embedded URL userinfo and return (safe_url, extracted_secrets)."""
    parsed = urllib.parse.urlparse(url)
    secrets: list[str] = []
    if not parsed.username and not parsed.password:
        return url, secrets
    if parsed.username:
        secrets.append(parsed.username)
        unquoted_user = urllib.parse.unquote(parsed.username)
        if unquoted_user != parsed.username:
            secrets.append(unquoted_user)
    if parsed.password:
        secrets.append(parsed.password)
        unquoted_pass = urllib.parse.unquote(parsed.password)
        if unquoted_pass != parsed.password:
            secrets.append(unquoted_pass)
    host = parsed.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    netloc = f"{host}:{parsed.port}" if parsed.port is not None else host
    safe_url = urllib.parse.urlunparse(parsed._replace(netloc=f"[REDACTED]@{netloc}"))
    return safe_url, secrets


def _redact_secrets(
    text: str,
    active_env: Mapping[str, str],
    api_key: str | None,
    *,
    extra_secrets: Sequence[str] = (),
) -> str:
    redacted = text
    secrets: list[str] = list(extra_secrets)
    if api_key:
        secrets.append(api_key)
    for var_name in _SECRET_ENV_VARS:
        val = active_env.get(var_name, "").strip()
        if val:
            secrets.append(val)
    for secret in sorted(set(secrets), key=len, reverse=True):
        if secret:
            redacted = redacted.replace(secret, "[REDACTED]")
    return redacted


def _probe_endpoint(
    llm_api_base: str | None,
    api_key: str | None,
    active_env: Mapping[str, str],
    *,
    url_secrets: Sequence[str] = (),
) -> tuple[dict[str, Any], bool, bool]:
    if not llm_api_base:
        return (
            {
                "checked": True,
                "reachable": False,
                "status_code": None,
                "models_count": None,
                "error": "LLM_API_BASE is not set",
            },
            False,
            False,
        )

    parsed = urllib.parse.urlparse(llm_api_base)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        return (
            {
                "checked": True,
                "reachable": False,
                "status_code": None,
                "models_count": None,
                "error": "LLM_API_BASE must use http or https scheme with host",
            },
            False,
            False,
        )

    url = f"{llm_api_base.rstrip('/')}/models"
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, headers=headers, method="GET")  # noqa: S310 - scheme validated to http/https above

    try:
        with urllib.request.urlopen(req, timeout=_ENDPOINT_TIMEOUT_S) as resp:  # noqa: S310 - scheme validated to http/https above
            raw_status = getattr(resp, "status", None)
            if raw_status is None and hasattr(resp, "getcode"):
                raw_status = resp.getcode()
            status_code = int(raw_status) if raw_status is not None else 200
            body_text = resp.read().decode("utf-8", errors="replace")
            payload = json.loads(body_text)
    except urllib.error.HTTPError as exc:
        err_msg = _redact_secrets(
            f"HTTP {exc.code}: {exc.reason}",
            active_env,
            api_key,
            extra_secrets=url_secrets,
        )
        return (
            {
                "checked": True,
                "reachable": False,
                "status_code": int(exc.code),
                "models_count": None,
                "error": err_msg,
            },
            False,
            exc.code >= 500 or exc.code == 429,
        )
    except (
        urllib.error.URLError,
        TimeoutError,
        OSError,
        ValueError,
        json.JSONDecodeError,
    ) as exc:
        err_msg = _redact_secrets(
            str(exc),
            active_env,
            api_key,
            extra_secrets=url_secrets,
        )
        retryable = isinstance(exc, (urllib.error.URLError, TimeoutError, OSError))
        return (
            {
                "checked": True,
                "reachable": False,
                "status_code": None,
                "models_count": None,
                "error": err_msg,
            },
            False,
            retryable,
        )

    data_list = payload.get("data") if isinstance(payload, dict) else None
    models_count = len(data_list) if isinstance(data_list, list) else None
    return (
        {
            "checked": True,
            "reachable": True,
            "status_code": status_code,
            "models_count": models_count,
            "error": None,
        },
        True,
        False,
    )


def _check_endpoint_and_env(
    *,
    check_endpoint: bool,
    env: Mapping[str, str] | None,
) -> tuple[dict[str, Any], list[str], bool, bool]:
    active_env: Mapping[str, str] = os.environ if env is None else env
    ep_kwargs = endpoint_kwargs(env=active_env)

    raw_base = ep_kwargs.get("api_base")
    raw_api_base = str(raw_base) if isinstance(raw_base, str) and raw_base else None
    sanitized_api_base: str | None = None
    url_secrets: list[str] = []
    if raw_api_base is not None:
        sanitized_api_base, url_secrets = _sanitize_url_userinfo(raw_api_base)

    raw_key = ep_kwargs.get("api_key")
    api_key = str(raw_key) if isinstance(raw_key, str) and raw_key else None

    env_vars: dict[str, bool] = {
        name: bool(str(active_env.get(name, "")).strip()) for name in _ENV_VAR_NAMES
    }

    issues: list[str] = []
    if not check_endpoint:
        probe: dict[str, Any] = {
            "checked": False,
            "reachable": None,
            "status_code": None,
            "models_count": None,
            "error": None,
        }
        return (
            {
                "llm_api_base": sanitized_api_base,
                "env_vars": env_vars,
                "endpoint_probe": probe,
            },
            issues,
            True,
            False,
        )

    probe, endpoint_ok, endpoint_retryable = _probe_endpoint(
        raw_api_base,
        api_key,
        active_env,
        url_secrets=url_secrets,
    )
    if not endpoint_ok:
        issues.append(f"endpoint_probe: {probe['error']}")

    return (
        {
            "llm_api_base": sanitized_api_base,
            "env_vars": env_vars,
            "endpoint_probe": probe,
        },
        issues,
        endpoint_ok,
        endpoint_retryable,
    )


def run_doctor(
    *,
    check_endpoint: bool = False,
    repo_root: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Run read-only offline health and inventory checks (plus optional endpoint probe)."""
    t0 = time.perf_counter()
    root = _REPO_ROOT if repo_root is None else repo_root

    python_info, python_issues = _check_python()
    registries_info, registry_issues = _check_registries()
    macro_dag_info, macro_dag_issues = _check_macro_dag(root)
    catalogs_info, catalog_issues = _check_held_out_catalogs(root)
    endpoint_info, endpoint_issues, endpoint_ok, endpoint_retryable = (
        _check_endpoint_and_env(check_endpoint=check_endpoint, env=env)
    )

    offline_issues = [
        *python_issues,
        *registry_issues,
        *macro_dag_issues,
        *catalog_issues,
    ]
    all_issues = [*offline_issues, *endpoint_issues]
    offline_ok = not offline_issues
    ok = offline_ok and endpoint_ok

    error_code: str | None = None
    retryable: bool | None = None
    message: str | None = None
    hint: str | None = None
    if not offline_ok:
        error_code = "AUDIT_FAILED"
        retryable = False
        message = "; ".join(all_issues)
        hint = (
            f"Verify required packages ({', '.join(_REQUIRED_PACKAGES)}), registries, "
            "configs/macro_dag/, generated/macro_dag/, and held-out catalogs."
        )
    elif not endpoint_ok:
        error_code = "MISSING_MODEL_CONFIG"
        retryable = endpoint_retryable
        message = "; ".join(all_issues)
        hint = (
            "Set LLM_API_BASE (e.g. http://127.0.0.1:8000/v1) and verify the "
            "OpenAI-compatible /models endpoint is reachable."
        )

    elapsed_s = round(time.perf_counter() - t0, 4)
    return {
        "ok": ok,
        "status": "PASS" if ok else "FAIL",
        "elapsed_s": elapsed_s,
        "issues": all_issues,
        "python": python_info,
        "registries": registries_info,
        "macro_dag": macro_dag_info,
        "held_out_catalogs": catalogs_info,
        "endpoint_and_env": endpoint_info,
        "error_code": error_code,
        "retryable": retryable,
        "message": message,
        "hint": hint,
    }


def render_human_summary(report: dict[str, Any]) -> str:
    """Render a compact, secret-free pure-ASCII summary of the doctor report."""
    py = report["python"]
    pkgs = py["packages"]
    reg = report["registries"]
    mdag = report["macro_dag"]
    cats = report["held_out_catalogs"]
    ep = report["endpoint_and_env"]
    env_vars = ep["env_vars"]
    probe = ep["endpoint_probe"]

    req_str = ", ".join(f"{k}={pkgs[k]}" for k in _REQUIRED_PACKAGES)
    opt_str = ", ".join(f"{k}={pkgs[k]}" for k in _OPTIONAL_PACKAGES)
    key_vars = ", ".join(f"{k}={env_vars[k]}" for k in _SECRET_ENV_VARS)
    model_vars = ", ".join(
        f"{k}={env_vars[k]}"
        for k in ("PROSE_MODEL", "ADAPT_MODEL", "EXTRACT_MODEL", "RECEIVER_MODEL")
    )
    api_base_display = ep["llm_api_base"] or "unset"

    if not probe["checked"]:
        probe_line = "probe: not checked (pass --check-endpoint to probe)"
    elif probe["reachable"]:
        probe_line = (
            f"probe: reachable=True status={probe['status_code']} "
            f"models_count={probe['models_count']}"
        )
    else:
        probe_line = (
            f"probe: reachable=False status={probe['status_code']} "
            f"error={probe['error']}"
        )

    lines = [
        f"[{report['status']}] cspgen doctor ({report['elapsed_s']:.3f}s)",
        f"python: {py['version']} ({py['executable']})",
        f"  required: {req_str}",
        f"  optional: {opt_str}",
        (
            f"registries: {reg['theory_registry_count']}/{reg['expected_count']} theories, "
            f"{reg['interlock_registry_count']}/{reg['expected_count']} interlock slots "
            f"(parity={reg['parity_ok']})"
        ),
        (
            f"macro_dag: {mdag['skeleton_count']}/{mdag['expected_skeletons']} skeletons, "
            f"{mdag['benchmark_twin_file_count']}/{mdag['expected_benchmark_twin_files']} benchmark twins"
        ),
        (
            f"held_out_catalogs: {cats['theories_ok']}/{cats['total_theories']} theories "
            f">= {cats['expected_min_pairs_per_theory']} pairs"
        ),
        f"endpoint: llm_api_base={api_base_display}",
        f"  keys: {key_vars}",
        f"  models: {model_vars}",
        probe_line,
    ]
    if report["issues"]:
        lines.append("issues:")
        for issue in report["issues"]:
            lines.append(f"  - {issue}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for cspgen doctor."""
    parser = argparse.ArgumentParser(
        description=(
            "Run a fast (< 2s) read-only offline health and inventory check "
            "(packages, 8/8 registries, MacroDAG skeletons/twins, held-out catalogs, "
            "and optional LLM endpoint probe)."
        )
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Emit structured JSON health report to stdout.",
    )
    parser.add_argument(
        "--check-endpoint",
        action="store_true",
        default=False,
        help="Probe configured LLM_API_BASE /models endpoint (3s timeout; requires LLM_API_BASE).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for cspgen doctor."""
    args, _, code = parse_args_json_aware(
        build_parser(),
        list(argv) if argv is not None else None,
    )
    if args is None:
        return code

    dotenv_path = output_root() / ".env"
    if dotenv_path.is_file():
        load_dotenv_if_available(dotenv_path, override=False)

    report = run_doctor(check_endpoint=args.check_endpoint)
    if args.json:
        emit_json(report)
    else:
        print(render_human_summary(report))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
