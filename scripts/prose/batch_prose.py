"""
Run prose certification on all puzzle specs in a directory and report pass/fail metrics.

Usage:
    python3 scripts/prose/batch_prose.py generated/pair_exclusion/ --level 3
    python3 scripts/prose/batch_prose.py generated/pair_exclusion/ --level 3 --output-dir generated/prose/batch/
    python3 scripts/prose/batch_prose.py generated/pair_exclusion/ --level 3 --min-grade A --json

    PROSE_MODEL=anthropic/claude-sonnet-4-6 python3 scripts/prose/batch_prose.py ... --level 3

    # Pre-rendering feasibility gate: template mode (no LLM adapt, only extract+gate)
    PROSE_MODEL=<model> python3 scripts/prose/batch_prose.py specs/pair_exclusion/ --level 0 --wrap-mode template
    PROSE_MODEL=<model> python3 scripts/prose/batch_prose.py specs/pair_exclusion/ --level 2 --wrap-mode template

    --glob PATTERN   glob within the input dir (default: *.json)
    --min-grade      skip specs below this tier: S, A, B (default: no filter)
    --output-dir     write cert files here (default: generated/prose/)
    --wrap-mode      prose generation mode: cascade, template, adapt (default: cascade)
    --dry-run        print what would run without executing
    --json           print per-file results as JSON array

Demonstrates: glob input, batch subprocess loop with --format eval (always exits 0),
per-result JSON parsing, aggregate metrics - the pattern for any dataset construction run.
"""

import argparse
import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from cspgen._cli_envelope import emit_json, make_error_envelope, parse_args_json_aware
from cspgen._paths import output_root

ROOT = output_root()

_TIER_ORDER = {"S": 0, "A": 1, "B": 2}


def _grade_passes(grade: str | None, min_grade: str | None) -> bool:
    if min_grade is None:
        return True
    if grade is None or grade in ("REJECT", "?"):
        return False
    return _TIER_ORDER.get(grade, 99) <= _TIER_ORDER.get(min_grade, 99)


def _get_grade(spec: dict) -> str | None:
    pg = spec.get("puzzle_grade")
    if isinstance(pg, dict):
        return pg.get("tier")
    return pg


def _output_path(spec_path: Path, level: int, output_dir: Path) -> Path:
    return output_dir / f"{spec_path.stem}_l{level}.json"


def _run_prose(spec_path: Path, level: int, output_path: Path, extra: list[str]) -> dict:
    cmd = [
        sys.executable, "-m", "cspgen", "certify-prose",
        str(spec_path),
        "--level", str(level),
        "--format", "eval",
        "--output", str(output_path),
    ] + extra
    # Remove any file from an earlier run, so a run that exits without writing
    # cannot be read back as this run's result.
    output_path.unlink(missing_ok=True)
    result = subprocess.run(cmd, capture_output=True, text=True)

    # exit 2 = certify-prose ran but degraded (cascade mode) -- cert file was still written
    if result.returncode not in (0, 2):
        return {"passed": False, "error": result.stderr.strip(), "attempt_count": None}

    try:
        with open(output_path) as f:
            data = json.load(f)
        return {
            "passed":        data.get("certified", data.get("passed", False)),
            "attempt_count": data.get("attempt_count"),
            "error":         data.get("error_reasons") or [
                e["gate_reason"] for e in data.get("cascade_log", []) if not e.get("gate_passed")
            ] or None,
        }
    except Exception as e:
        return {"passed": False, "error": str(e), "attempt_count": None}


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for batch_prose."""
    parser = argparse.ArgumentParser(
        prog="batch_prose.py",
        description="Run prose certification on all specs in a directory.",
    )
    parser.add_argument("input_dir", help="Directory containing puzzle spec JSONs")
    parser.add_argument("--level", type=int, required=True, choices=[0, 1, 2, 3])
    parser.add_argument("--glob", default="*.json", help="Glob pattern within input_dir")
    parser.add_argument(
        "--min-grade",
        choices=["S", "A", "B"],
        default=None,
        help="Skip specs below this tier",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Write cert files here (default: generated/prose/)",
    )
    parser.add_argument("--model", default=None)
    parser.add_argument("--adapt-model", default=None)
    parser.add_argument("--extract-model", default=None)
    parser.add_argument("--adapt-temperature", type=float, default=None)
    parser.add_argument("--theme", default=None)
    parser.add_argument(
        "--wrap-mode",
        default=None,
        choices=["cascade", "template", "adapt"],
        help="Prose generation mode passed through to certify-prose (default: 'cascade').",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--json", action="store_true")
    return parser


def _filter_specs_by_grade(specs: list[Path], min_grade: str | None) -> list[Path]:
    if not min_grade:
        return specs
    filtered: list[Path] = []
    for p in specs:
        try:
            with open(p) as f:
                grade = _get_grade(json.load(f))
            if _grade_passes(grade, min_grade):
                filtered.append(p)
        except Exception:
            filtered.append(p)  # keep if unreadable - let prose fail informatively
    return filtered


def _build_extra_flags(args: argparse.Namespace) -> list[str]:
    extra: list[str] = []
    if args.model:
        extra += ["--model", args.model]
    if args.adapt_model:
        extra += ["--adapt-model", args.adapt_model]
    if args.extract_model:
        extra += ["--extract-model", args.extract_model]
    if args.adapt_temperature:
        extra += ["--adapt-temperature", str(args.adapt_temperature)]
    if args.theme:
        extra += ["--theme", args.theme]
    if args.wrap_mode:
        extra += ["--wrap-mode", args.wrap_mode]
    return extra


def _run_dry_run(
    specs: list[Path],
    args: argparse.Namespace,
    output_dir: Path,
    json_mode: bool,
) -> int:
    dry_results: list[dict[str, Any]] = []
    for i, spec_path in enumerate(specs):
        out = _output_path(spec_path, args.level, output_dir)
        rel = spec_path.relative_to(ROOT) if spec_path.is_relative_to(ROOT) else spec_path
        out_rel = out.relative_to(ROOT) if out.is_relative_to(ROOT) else out
        if json_mode:
            dry_results.append(
                {"spec": str(rel), "output": str(out_rel), "dry_run": True}
            )
        else:
            mode_hint = f"  --wrap-mode {args.wrap_mode}" if args.wrap_mode else ""
            print(
                f"  [{i + 1}/{len(specs)}] would run: prose {rel} "
                f"--level {args.level}{mode_hint} -> {out.name}"
            )
    if json_mode:
        emit_json(dry_results)
    return 0


def _run_batch(
    specs: list[Path],
    args: argparse.Namespace,
    output_dir: Path,
    json_mode: bool,
) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    extra = _build_extra_flags(args)
    results: list[dict[str, Any]] = []
    for i, spec_path in enumerate(specs):
        out = _output_path(spec_path, args.level, output_dir)
        rel = spec_path.relative_to(ROOT) if spec_path.is_relative_to(ROOT) else spec_path
        outcome = _run_prose(spec_path, args.level, out, extra)
        outcome["spec"] = str(rel)
        outcome["output"] = (
            str(out.relative_to(ROOT)) if out.is_relative_to(ROOT) else str(out)
        )
        results.append(outcome)

        if not json_mode:
            status = "PASS" if outcome["passed"] else "FAIL"
            attempts = outcome.get("attempt_count") or "?"
            print(f"  [{i + 1}/{len(specs)}] {status}  attempts={attempts}  {rel.name}")

    passed = sum(1 for r in results if r["passed"])
    failed = len(results) - passed

    if json_mode:
        emit_json(results)
    else:
        print("-" * 72)
        print(f"Summary: {passed} passed  {failed} failed  ({len(results)} total)")
        if results:
            avg_attempts = sum(r["attempt_count"] or 0 for r in results) / len(results)
            print(f"  Avg attempts: {avg_attempts:.1f}")

    # Non-zero when any spec failed, so scripts and CI do not read a failed batch as success.
    return 1 if failed else 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for batch_prose."""
    args, json_mode, code = parse_args_json_aware(build_parser(), argv)
    if args is None:
        return code

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir) if args.output_dir else ROOT / "generated" / "prose"
    specs = sorted(input_dir.glob(args.glob))
    if not specs:
        msg = f"No files matching {args.glob!r} in {input_dir}"
        if json_mode:
            emit_json(
                make_error_envelope(
                    "INVALID_ARGS",
                    msg,
                    retryable=False,
                    hint="Verify input_dir exists and matches --glob.",
                )
            )
        else:
            print(msg, file=sys.stderr)
        return 1

    specs = _filter_specs_by_grade(specs, args.min_grade)

    if not json_mode:
        print(f"Batch prose: {len(specs)} specs  level={args.level}  output={output_dir}")
        if args.min_grade:
            print(f"  Grade filter: >= {args.min_grade}")
        if args.dry_run:
            print("  DRY RUN - no commands executed")
        print("-" * 72)

    if args.dry_run:
        return _run_dry_run(specs, args, output_dir, json_mode)
    return _run_batch(specs, args, output_dir, json_mode)


if __name__ == "__main__":
    sys.exit(main())
