"""
Shared CLI JSON envelope helpers for cspgen pipeline stages.

Pure Python stdlib only. All emitted JSON uses pure ASCII and forbids NaN/Infinity.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from collections.abc import Sequence
from typing import Any

ERROR_CODES: frozenset[str] = frozenset(
    {
        "BUDGET_EXHAUSTED",
        "GATE_REJECTED",
        "INVALID_ARGS",
        "MISSING_MODEL_CONFIG",
        "AUDIT_FAILED",
    }
)


def make_error_envelope(
    error_code: str,
    message: str,
    *,
    retryable: bool,
    hint: str,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a structured JSON error envelope for CLI --json failure paths."""
    if error_code not in ERROR_CODES:
        raise ValueError(
            f"Unsupported error_code {error_code!r}; expected one of {sorted(ERROR_CODES)}"
        )
    envelope: dict[str, Any] = {
        "ok": False,
        "error_code": error_code,
        "retryable": retryable,
        "message": message,
        "hint": hint,
    }
    if details is not None:
        envelope["details"] = details
    return envelope


def _is_spec_contract_error(exc: Exception) -> bool:
    """Detect SpecContractError without importing non-stdlib modules."""
    return any(cls.__name__ == "SpecContractError" for cls in type(exc).__mro__)


def classify_synthesis_error(exc: Exception) -> tuple[str, bool, str]:
    """Map an exception to (error_code, retryable, hint)."""
    if isinstance(exc, TimeoutError):
        return (
            "BUDGET_EXHAUSTED",
            True,
            "Increase --budget or --max-retries, or relax target constraints.",
        )
    if isinstance(exc, (OSError, json.JSONDecodeError)):
        return (
            "INVALID_ARGS",
            False,
            "Check input file paths, output path permissions, JSON syntax, and CLI arguments.",
        )
    if isinstance(exc, TypeError) or _is_spec_contract_error(exc):
        return (
            "INVALID_ARGS",
            False,
            "Check CLI flags, input paths, and config or skeleton parameters.",
        )
    msg = str(exc).lower()
    primary_msg = msg.split(" params:", 1)[0].split("\nparams:", 1)[0]
    if not isinstance(exc, ValueError) and any(
        tok in primary_msg
        for tok in (
            "exhausted",
            "no certifiable",
            "unable to synthesize",
            "within budget",
        )
    ):
        return (
            "BUDGET_EXHAUSTED",
            True,
            "Increase --budget or --max-retries, or relax target constraints.",
        )
    if isinstance(exc, ValueError):
        is_gate_value_error = "must be" not in primary_msg and any(
            tok in primary_msg
            for tok in (
                "gate 4",
                "gate chain",
                "tc4",
                "violation",
            )
        )
        if is_gate_value_error:
            return (
                "GATE_REJECTED",
                True,
                "Adjust target bounds, slack/deficit, or nontriviality constraints.",
            )
    elif any(
        tok in primary_msg
        for tok in (
            "gate",
            "nontrivial",
            "tc4",
            "violation",
            "unsat twin produced zero",
            "sat twin synthesis failed",
        )
    ):
        return (
            "GATE_REJECTED",
            True,
            "Adjust target bounds, slack/deficit, or nontriviality constraints.",
        )
    if not isinstance(exc, ValueError) and any(
        tok in primary_msg for tok in ("budget", "retries", "attempts")
    ):
        return (
            "BUDGET_EXHAUSTED",
            True,
            "Increase --budget or --max-retries, or relax target constraints.",
        )
    return (
        "INVALID_ARGS",
        False,
        "Check CLI flags, input paths, and config or skeleton parameters.",
    )


def emit_json(payload: Any) -> None:
    """Print pure-ASCII, NaN-safe JSON to stdout."""
    print(json.dumps(payload, indent=2, ensure_ascii=True, allow_nan=False))


def emit_synthesis_error(exc: Exception) -> int:
    """Classify exc, emit a structured JSON error envelope, and return exit code 1."""
    error_code, retryable, hint = classify_synthesis_error(exc)
    emit_json(
        make_error_envelope(
            error_code,
            str(exc),
            retryable=retryable,
            hint=hint,
        )
    )
    return 1


def parse_args_json_aware(
    parser: argparse.ArgumentParser,
    argv: Sequence[str] | None = None,
) -> tuple[argparse.Namespace | None, bool, int]:
    """Parse CLI args, converting argparse errors to INVALID_ARGS JSON when --json is set.

    Returns (namespace, json_mode, exit_code). When namespace is None, the caller
    should exit with exit_code immediately.
    """
    arg_list = list(sys.argv[1:] if argv is None else argv)
    json_mode = "--json" in arg_list
    if not json_mode:
        return parser.parse_args(arg_list), False, 0

    err_buf = io.StringIO()
    try:
        with contextlib.redirect_stderr(err_buf):
            ns = parser.parse_args(arg_list)
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 1
        if code == 0:
            return None, True, 0
        raw_err = err_buf.getvalue().strip()
        lines = [ln.strip() for ln in raw_err.splitlines() if ln.strip()]
        msg = lines[-1] if lines else "Invalid CLI arguments."
        if ": error: " in msg:
            msg = msg.split(": error: ", 1)[1]
        emit_json(
            make_error_envelope(
                "INVALID_ARGS",
                msg,
                retryable=False,
                hint="Check CLI flags or run with --help.",
            )
        )
        return None, True, 1
    return ns, True, 0
