"""
python3 -m cspgen <subcommand> [args...]
python3 -m cspgen --version | -V                              # print installed/source version
python3 -m cspgen --schema                                    # full manifest (JSON Schema format)
python3 -m cspgen --schema --format function-calling          # full manifest (function-calling format)
python3 -m cspgen <subcommand> --schema                       # one stage contract
python3 -m cspgen <subcommand> --schema --format function-calling
"""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

from cspgen import __version__

ROOT = Path(__file__).parent.parent

_DISPATCH: dict[str, str | None] = {
    "explore":              "tools.pair_exclusion.explore_lmin",
    "synthesize":           None,  # dynamic dispatch via --theory; see synthesize branch in main()
    "synthesize-dag":       "scripts.macro_dag.synthesize_dag",
    "certify-prose":        "prose.certify_prose",
    "certify-prose-dag":    "scripts.macro_dag.certify_prose_dag",
    "verify":               "tools.verify_puzzle",
    "eval-pilot":           "scripts.eval.run_receiver_pilot",
    "analyze-eval":         "scripts.eval.analyze_eval",
    "batch-prose":          "scripts.prose.batch_prose",
    "build-training-batch": "scripts.training.build_curriculum_dataset",
    "audit-dataset":        "scripts.training.audit_dataset",
    "calibrate-batch":      "scripts.training.calibrate_batch",
    "doctor":               "scripts.doctor",
    "fetch-catalogs":       "tools.fetch_catalogs",
}


def _to_function_calling_tool(stage: dict) -> dict:
    """Translate one stage entry to function-calling format (OpenAI-compatible)."""
    return {
        "type": "function",
        "function": {
            "name": stage["name"].replace("-", "_"),
            "description": stage["description"],
            "parameters": stage["input_schema"],
        },
    }


def _pop_format(args: list[str]) -> tuple[str, list[str]]:
    """Pop --format VALUE or --format=VALUE from args; return (format, remaining). Default: 'anthropic'."""
    for idx, arg in enumerate(args):
        if arg == "--format":
            if idx + 1 < len(args):
                fmt = args[idx + 1].replace("_", "-")
                return fmt, args[:idx] + args[idx + 2:]
            print("Error: --format requires an argument ('anthropic' or 'function-calling')", file=sys.stderr)
            sys.exit(1)
        if arg.startswith("--format="):
            fmt = arg.split("=", 1)[1].replace("_", "-")
            return fmt, args[:idx] + args[idx + 1:]
    return "anthropic", args


def _print_schema(name=None, fmt="anthropic"):
    from cspgen._manifest import PIPELINE_NOTES, STAGES
    if fmt not in ("anthropic", "function-calling"):
        print(f"Error: Unknown format {fmt!r}. Supported: 'anthropic', 'function-calling'", file=sys.stderr)
        sys.exit(1)
    if name:
        target_name = name.replace("_", "-")
        matches = [s for s in STAGES if s["name"] == target_name]
        if not matches:
            print(f"Unknown subcommand: {target_name!r}", file=sys.stderr)
            sys.exit(1)
        if fmt == "function-calling":
            print(json.dumps(_to_function_calling_tool(matches[0]), indent=2))
        else:
            print(json.dumps(matches[0], indent=2))
    else:
        if fmt == "function-calling":
            print(json.dumps({"tools": [_to_function_calling_tool(s) for s in STAGES]}, indent=2))
        else:
            print(
                json.dumps(
                    {
                        "version": __version__,
                        "stages": STAGES,
                        "pipeline_notes": PIPELINE_NOTES,
                    },
                    indent=2,
                )
            )


def _run_stage(module: str, args: list[str]) -> int:
    env = dict(os.environ)
    if (ROOT / "pyproject.toml").is_file():
        current_pp = env.get("PYTHONPATH")
        env["PYTHONPATH"] = f"{ROOT}{os.pathsep}{current_pp}" if current_pp else str(ROOT)
    result = subprocess.run([sys.executable, "-m", module, *args], env=env)
    return result.returncode


def _dict_to_cli_args(args_dict: dict, positional_keys=None) -> list[str]:
    """Convert an args dict to a flat CLI list. Positional keys come first, in dict order."""
    positional_keys = set(positional_keys or [])
    positionals = []
    flags = []
    for key, value in args_dict.items():
        if value is None:
            continue
        if key in positional_keys:
            if isinstance(value, list):
                positionals.extend(str(v) for v in value)
            else:
                positionals.append(str(value))
        elif isinstance(value, bool):
            if value:
                flags.append("--" + key.replace("_", "-"))
        elif isinstance(value, list):
            for item in value:
                flags.extend(["--" + key.replace("_", "-"), str(item)])
        else:
            flags.extend(["--" + key.replace("_", "-"), str(value)])
    return positionals + flags


def _run_prose(args: list[str]) -> int:
    """Dispatch to certify_prose.py, handling --config PATH by expanding it as default flags."""
    config_args = []
    config_path = None
    remaining = args

    for i, arg in enumerate(args):
        if arg == "--config":
            if i + 1 >= len(args):
                print("Error: --config requires a PATH argument", file=sys.stderr)
                return 1
            config_path = args[i + 1]
            remaining = args[:i] + args[i + 2:]
            break
        elif arg.startswith("--config="):
            config_path = arg.split("=", 1)[1]
            remaining = args[:i] + args[i + 1:]
            break

    if config_path:
        try:
            with open(config_path) as f:
                config_dict = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            print(f"Error loading prose config {config_path!r}: {e}", file=sys.stderr)
            return 1

        if not isinstance(config_dict, dict):
            print(f"Error: Prose config {config_path!r} must contain a JSON object", file=sys.stderr)
            return 1

        cli_has_positional = any(not a.startswith("-") for a in remaining)
        if cli_has_positional and "spec" in config_dict:
            config_dict = {k: v for k, v in config_dict.items() if k != "spec"}

        config_args = _dict_to_cli_args(config_dict, positional_keys={"spec"})

    certify_prose = _DISPATCH["certify-prose"]
    assert certify_prose is not None  # noqa: S101 - type narrowing; only "synthesize" maps to None
    return _run_stage(certify_prose, config_args + remaining)


def _extract_theory(args: list[str]) -> tuple[str, list[str]]:
    """Extract --theory VALUE from args; return (theory, remaining_args). Required - no default."""
    for idx, arg in enumerate(args):
        if arg == "--theory":
            if idx + 1 < len(args):
                return args[idx + 1], args[:idx] + args[idx + 2:]
            print("Error: --theory requires a theory name argument", file=sys.stderr)
            sys.exit(1)
        if arg.startswith("--theory="):
            val = arg.split("=", 1)[1]
            if not val:
                print("Error: --theory requires a theory name argument", file=sys.stderr)
                sys.exit(1)
            return val, args[:idx] + args[idx + 1:]
    print("Error: --theory is required. Name the theory corpus explicitly (e.g. --theory pair_exclusion).", file=sys.stderr)
    sys.exit(1)


def _print_help() -> None:
    from cspgen._manifest import STAGES

    print("Usage: python3 -m cspgen <subcommand> [args...] [--schema]")
    print("       python3 -m cspgen --schema")
    print("       python3 -m cspgen --version | -V")
    print()
    print("Subcommands:")
    for s in STAGES:
        print(f"  {s['name']:<20} {s['description'].split('. ')[0]}")
    print()
    print("Pass --schema after any subcommand to print its stage contract as JSON.")


def _run_synthesize(rest: list[str]) -> int:
    has_help = "-h" in rest or "--help" in rest
    has_theory = any(a == "--theory" or a.startswith("--theory=") for a in rest)
    if has_help and not has_theory:
        _print_schema("synthesize")
        return 0

    theory, remaining = _extract_theory(rest)
    module = f"generators.{theory}.backward_synthesizer"
    try:
        spec = importlib.util.find_spec(module)
    except (ImportError, ValueError):
        spec = None
    if spec is None:
        print(f"Error: No synthesizer found for theory {theory!r}", file=sys.stderr)
        return 1
    return _run_stage(module, remaining)


def main():
    args = sys.argv[1:]

    if not args or args[0] in ("-h", "--help"):
        _print_help()
        return

    if args[0] in ("-V", "--version"):
        if len(args) > 1:
            print(
                f"Error: {args[0]} does not accept extra arguments: {args[1:]!r}",
                file=sys.stderr,
            )
            sys.exit(1)
        print(f"cspgen {__version__}")
        return

    if args[0] == "--schema":
        fmt, rest = _pop_format(args[1:])
        target = rest[0] if rest else None
        _print_schema(target, fmt=fmt)
        return

    subcommand = args[0].replace("_", "-")
    rest = args[1:]

    if "--schema" in rest:
        fmt, _ = _pop_format(rest)
        _print_schema(subcommand, fmt=fmt)
        return

    if subcommand not in _DISPATCH:
        print(f"Unknown subcommand: {subcommand!r}. Run `python3 -m cspgen --help`.", file=sys.stderr)
        sys.exit(1)

    if subcommand == "synthesize":
        sys.exit(_run_synthesize(rest))

    if subcommand == "certify-prose":
        sys.exit(_run_prose(rest))

    dispatch_script = _DISPATCH[subcommand]
    assert dispatch_script is not None  # noqa: S101 - type narrowing; "synthesize" handled above
    sys.exit(_run_stage(dispatch_script, rest))


if __name__ == "__main__":
    main()
