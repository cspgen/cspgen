"""
Sweep N seeds to find the L_min distribution and suggest a graded config.

Automates the manual explore -> calibrate -> config workflow documented in
docs/synthesizer_workflow.md.  Calls synthesize() with no tighten/prune over
SEEDS seeds, prints a distribution report, and optionally writes a graded config
to configs/pair_exclusion/.

Usage:
    make explore TAU=3 N_PREY=15 SEEDS=20
    make explore TAU=3 N_PREY=15 SEEDS=20 WORKERS=4 ARGS='--write'
    # or directly:
    PYTHONPATH=. python3 tools/explore_lmin.py --tau 3 --n 15 --seeds 20 --write
"""

import argparse
import json
import signal
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from cspgen._cli_envelope import emit_json, make_error_envelope, parse_args_json_aware
from cspgen._paths import output_root
from generators.pair_exclusion.backward_synthesizer import synthesize

CONFIGS_DIR = output_root() / "configs" / "pair_exclusion"

NPATHS_BOUND = {"S": [1, 6], "A": [1, 64], "SA": [1, 64]}
TIER_PREFIX  = {"S": "s_tier", "A": "a_tier", "SA": "sa_tier"}
TIER_MATCH   = {"S": ("S",), "A": ("A",), "SA": ("S", "A")}


def _lmin_type(s):
    """argparse type for --lmin: validates and returns int or [lo, hi] list."""
    if "," not in s:
        try:
            val = int(s)
        except ValueError as err:
            raise argparse.ArgumentTypeError(f"expected an integer or 'lo,hi', got {s!r}") from err
        if val < 1:
            raise argparse.ArgumentTypeError(f"--lmin must be >= 1, got {s!r}")
        return val
    parts = s.split(",", 1)
    try:
        lo, hi = int(parts[0].strip()), int(parts[1].strip())
    except ValueError as err:
        raise argparse.ArgumentTypeError(f"expected an integer or 'lo,hi', got {s!r}") from err
    if lo < 1 or hi < 1:
        raise argparse.ArgumentTypeError(f"--lmin values must be >= 1, got {s!r}")
    if lo > hi:
        raise argparse.ArgumentTypeError(f"--lmin range must satisfy lo <= hi, got {s!r}")
    return [lo, hi]


def _init_worker():
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def _run_seed(args_tuple):
    tau, n_objects, lmin_range, budget, seed = args_tuple
    result = synthesize(
        target_tau=tau,
        n_objects=n_objects,
        target_L_min=lmin_range,
        budget=budget,
        seed=seed,
        workers=None,
    )
    if result is None:
        return seed, None
    return seed, {
        "L_min": result["L_min"],
        "N_paths": result["N_paths"],
        "tier": result["puzzle_grade"]["tier"],
    }


def _analyse_results(results, tier):
    """Pure computation: derive distribution stats from seed results.

    Returns None when no seed produced a result; otherwise a stats dict.
    """
    found = [(s, r) for s, r in results if r is not None]
    if not found:
        return None
    lmin_counts = Counter(r["L_min"] for _, r in found)
    modal_lmin, modal_count = lmin_counts.most_common(1)[0]
    at_modal = [(s, r) for s, r in found if r["L_min"] == modal_lmin]
    npaths_at_modal = [r["N_paths"] for _, r in at_modal]
    at_modal_seeds  = [s for s, _ in at_modal]
    good_seeds = [s for s, r in at_modal if r["tier"] in TIER_MATCH[tier]]
    return {
        "found": found,
        "n_none": len(results) - len(found),
        "lmin_counts": lmin_counts,
        "modal_lmin": modal_lmin,
        "modal_count": modal_count,
        "at_modal_count": len(at_modal),
        "at_modal_seeds": at_modal_seeds,
        "npaths_at_modal": npaths_at_modal,
        "good_seeds": good_seeds,
        "tier": tier,
    }


def _print_report(tau, n_prey, budget, results, stats):
    """Pure I/O: print the distribution report. Returns nothing."""
    n_total = len(results)
    n_found = len(stats["found"]) if stats else 0
    n_none  = n_total - n_found

    print(f"\ntau={tau}, n={n_prey}  --  {n_total} seeds, budget={budget} per seed")
    print(f"Success: {n_found}/{n_total} ({100 * n_found // n_total}%)", end="")
    if n_none:
        print(f"  --  {n_none} seeds returned None (budget exhausted)", end="")
    print()

    if stats is None:
        print("\nNo results. Increase --budget or widen --lmin range.")
        return

    if stats["n_none"] > n_found:
        print(
            f"\n[warning] >50% None rate. Consider --budget {budget * 3} "
            "for a more reliable distribution."
        )

    lmin_counts = stats["lmin_counts"]
    modal_lmin  = stats["modal_lmin"]
    max_count   = max(lmin_counts.values())
    bar_width   = min(40, max_count)

    print("\nL_min distribution:")
    for v in sorted(lmin_counts):
        c      = lmin_counts[v]
        bar    = "#" * max(1, round(c * bar_width / max_count))
        marker = "  <- modal" if v == modal_lmin else ""
        print(f"  L_min={v:2d}: {bar:<{bar_width}}  ({c}){marker}")

    npaths     = stats["npaths_at_modal"]
    tier_label = "/".join(TIER_MATCH[stats["tier"]])
    print(f"\nModal L_min: {modal_lmin}  ({stats['modal_count']} seeds)")
    print(
        f"At modal L_min ({stats['at_modal_count']} seeds): "
        f"N_paths range {min(npaths)}-{max(npaths)}"
    )
    good_seeds = stats["good_seeds"]
    if good_seeds:
        print(f"{tier_label}-tier seeds at modal (no tighten): {good_seeds}")
    else:
        print(
            f"{tier_label}-tier seeds at modal (no tighten): none"
            "  -- use --write to get a tighten config"
        )


def _build_config(tau, n_prey, modal_lmin, tier, seeds):
    lmin_lo = max(1, modal_lmin - 1)
    lmin_hi = modal_lmin + 4
    return {
        "theory": "pair_exclusion",
        "meta": {
            "target_tier": tier,
            "seeds": seeds,
        },
        "parameters": {
            "tau": tau,
            "n": n_prey,
            "lmin": [lmin_lo, lmin_hi],
            "npaths": NPATHS_BOUND[tier],
            "tighten": True,
            "prune": True,
        },
        "runtime": {
            "budget": 500,
        },
    }


def _config_path(tau, n_prey, tier):
    return CONFIGS_DIR / f"{TIER_PREFIX[tier]}_tau{tau}_n{n_prey}.json"


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for explore_lmin."""
    parser = argparse.ArgumentParser(
        description="Sweep seeds to find the L_min distribution and suggest a graded config."
    )
    parser.add_argument("--tau", type=int, required=True, help="target tau(G)")
    parser.add_argument("--n", type=int, required=True, help="prey count (escort added internally)")
    parser.add_argument("--seeds", type=int, default=20, help="seeds to sweep (default: 20)")
    parser.add_argument("--budget", type=int, default=200, help="synthesize() budget per seed (default: 200)")
    parser.add_argument(
        "--lmin",
        type=_lmin_type,
        default=None,
        help="L_min window, e.g. '9,15' or exact int; omit for unconstrained",
    )
    parser.add_argument("--workers", type=int, default=1, help="parallel worker processes (default: 1)")
    parser.add_argument("--write", action="store_true", help="write suggested config to configs/pair_exclusion/")
    parser.add_argument(
        "--tier",
        choices=["S", "A", "SA"],
        default="SA",
        help="target tier for written config's npaths bound: S->'1,6', A/SA->'1,64' (default: SA)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Emit structured JSON result or error envelope to stdout.",
    )
    return parser


def _validate_explore_args(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
    json_mode: bool,
) -> int | None:
    """Validate integer bounds on explore CLI arguments. Returns exit code on error."""
    checks = (
        ("tau", args.tau),
        ("n", args.n),
        ("seeds", args.seeds),
        ("budget", args.budget),
        ("workers", args.workers),
    )
    for flag_name, val in checks:
        if val < 1:
            msg = f"--{flag_name} must be >= 1"
            if json_mode:
                emit_json(
                    make_error_envelope(
                        "INVALID_ARGS",
                        msg,
                        retryable=False,
                        hint=f"Pass --{flag_name} with an integer >= 1.",
                    )
                )
                return 1
            parser.error(msg)
    return None


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for explore_lmin."""
    parser = build_parser()
    args, json_mode, code = parse_args_json_aware(parser, argv)
    if args is None:
        return code

    err_code = _validate_explore_args(parser, args, json_mode)
    if err_code is not None:
        return err_code

    n_objects = args.n + 1
    work_items = [(args.tau, n_objects, args.lmin, args.budget, s) for s in range(args.seeds)]

    if args.workers > 1:
        import multiprocessing as _mp

        ctx = _mp.get_context("spawn")
        pool = ctx.Pool(processes=args.workers, initializer=_init_worker)
        try:
            results = list(pool.imap(_run_seed, work_items))
            pool.close()
            pool.join()
        except BaseException:
            pool.terminate()
            pool.join()
            raise
    else:
        results = [_run_seed(w) for w in work_items]

    stats = _analyse_results(results, args.tier)
    if not json_mode:
        _print_report(args.tau, args.n, args.budget, results, stats)

    if stats is None:
        if json_mode:
            emit_json(
                make_error_envelope(
                    "BUDGET_EXHAUSTED",
                    f"No certifiable puzzles found across {args.seeds} seed(s) at budget={args.budget}.",
                    retryable=True,
                    hint="Increase --budget or --seeds, or widen --lmin range.",
                )
            )
        return 1

    modal_lmin = stats["modal_lmin"]
    good_seeds = stats["good_seeds"]
    cfg = _build_config(args.tau, args.n, modal_lmin, args.tier, args.seeds)
    cfg_path = _config_path(args.tau, args.n, args.tier)

    written = False
    if args.write:
        if cfg_path.exists():
            if not json_mode:
                print(f"\n[skip] {cfg_path} already exists -- delete it first to overwrite.")
        else:
            CONFIGS_DIR.mkdir(parents=True, exist_ok=True)
            cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")
            written = True
            if not json_mode:
                print(f"\nWrote {cfg_path}")

    if json_mode:
        emit_json(
            {
                "ok": True,
                "tau": args.tau,
                "n": args.n,
                "tier": args.tier,
                "seeds": args.seeds,
                "stats": stats,
                "suggested_config": cfg,
                "config_path": str(cfg_path),
                "written": bool(written),
            }
        )
        return 0

    out_base = output_root()
    try:
        display_cfg = cfg_path.relative_to(out_base)
    except ValueError:
        display_cfg = cfg_path
    print(f"\nSuggested config: {display_cfg}")
    for k, v in cfg.items():
        print(f"  {k}: {json.dumps(v)}")

    best_seed = good_seeds[0] if good_seeds else stats["at_modal_seeds"][0]
    verify_cmd = (
        f"python3 -m cspgen synthesize --config configs/pair_exclusion/{cfg_path.name} --seed {best_seed}"
    )

    if args.write:
        print(f"Verify with: {verify_cmd}")
    else:
        print("\nRe-run with ARGS='--write' to write the config, then:")
        print(f"  {verify_cmd}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
