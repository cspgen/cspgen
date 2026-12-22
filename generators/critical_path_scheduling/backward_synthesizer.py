"""
Backward synthesizer for critical_path_scheduling puzzles (T2.2a).

Proposes random DAG candidates with random duration assignments, filters by
target CP range, runs the gate chain, and certifies the first candidate that
passes within budget.

Sampling strategy:
  1. Sample a random DAG on n vertices via upper-triangular adjacency matrix
     on a shuffled entity list, then transitive reduction.
  2. Sample durations uniformly from duration_range for each vertex.
  3. Call prefilter on the candidate (structural validity + acyclicity).
  4. Compute CP(G,w) via compute_critical_path.
  5. If CP is within [target_critical_path_min, target_critical_path_max], set deadline = CP (SAT twin).
  6. Call make_twin (deadline = CP-1) and run the gate chain.
  7. Certify the first passing candidate.

Deadline assignment: deadline = CP(G,w) + slack for the SAT twin (default
slack = 0 preserves tightest feasible deadline), and deadline = CP(G,w) - deficit
for the UNSAT twin (default deficit = 1). When check_nontriviality=True (or
slack > 0), candidates are filtered into the Gate 4 non-trivial window:
max(w) <= CP - deficit and CP + slack < sum(w).
"""

import argparse
import copy
import json
import random
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import networkx as nx

from cspgen._cli_envelope import emit_json, emit_synthesis_error, parse_args_json_aware
from cspgen._paths import output_root
from theories.critical_path_scheduling.certifying_verifier import verify_candidate
from theories.critical_path_scheduling.solver import (
    CriticalPathTheory,
    compute_critical_path,
)
from theories.critical_path_scheduling.spec_models import (
    CertifiedCriticalPathSchedulingSpec,
    CriticalPathSchedulingSemantics,
)
from verifiers.gates import run_gates

_THEORY = CriticalPathTheory()
_MAX_COLLISION_RETRIES = 10_000


def _sample_dag(entities: list, p: float, rng: random.Random) -> tuple[list, nx.DiGraph]:
    order = entities[:]
    rng.shuffle(order)
    n = len(order)
    G = nx.DiGraph()
    G.add_nodes_from(entities)
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() >= p:
                continue
            G.add_edge(order[i], order[j])
    G = nx.transitive_reduction(G)
    return sorted([[u, v] for u, v in G.edges()]), G


def _certify_sat(spec: dict, result_sat) -> dict:
    certified = copy.deepcopy(spec)
    rec = result_sat.formal_record
    certified["critical_path_length"] = rec["critical_path_length"]
    certified["critical_path"] = copy.deepcopy(rec["critical_path"])
    certified["Order"] = copy.deepcopy(rec["Order"])
    certified["sat_certificate"] = copy.deepcopy(rec["sat_certificate"])
    certified["unsat_certificate"] = None
    certified["sat"] = True
    return certified


def _certify_unsat(twin_spec: dict, result_unsat) -> dict:
    if result_unsat.sat:
        raise ValueError("_certify_unsat requires an UNSAT result")
    certified = copy.deepcopy(twin_spec)
    rec = result_unsat.formal_record
    certified["critical_path_length"] = rec["critical_path_length"]
    certified["critical_path"] = copy.deepcopy(rec["critical_path"])
    certified["Order"] = None
    certified["sat_certificate"] = None
    certified["unsat_certificate"] = copy.deepcopy(rec["unsat_certificate"])
    certified["sat"] = False
    return certified


def _validate_synthesize_params(
    target_n: int,
    target_critical_path_min: int,
    target_critical_path_max: int,
    duration_range: tuple,
    budget: int,
) -> None:
    if isinstance(target_n, bool) or not isinstance(target_n, int):
        raise TypeError(f"target_n must be an int, got {type(target_n).__name__}")
    if target_n < 1:
        raise ValueError(f"target_n must be >= 1, got {target_n}")

    if isinstance(target_critical_path_min, bool) or not isinstance(target_critical_path_min, int):
        raise TypeError(f"target_critical_path_min must be an int, got {type(target_critical_path_min).__name__}")
    if target_critical_path_min < 2:
        raise ValueError(
            f"target_critical_path_min must be >= 2 (deadline = CP-1 >= 1 required), got {target_critical_path_min}"
        )

    if isinstance(target_critical_path_max, bool) or not isinstance(target_critical_path_max, int):
        raise TypeError(f"target_critical_path_max must be an int, got {type(target_critical_path_max).__name__}")
    if target_critical_path_max < target_critical_path_min:
        raise ValueError(
            f"target_critical_path_max ({target_critical_path_max}) < target_critical_path_min ({target_critical_path_min})"
        )

    if not isinstance(duration_range, (tuple, list)) or len(duration_range) != 2:
        raise ValueError(
            f"duration_range must be a 2-tuple (min, max), got {duration_range!r}"
        )
    d_min, d_max = duration_range
    if isinstance(d_min, bool) or not isinstance(d_min, int) or isinstance(d_max, bool) or not isinstance(d_max, int):
        raise TypeError(f"duration_range elements must be integers, got ({type(d_min).__name__}, {type(d_max).__name__})")
    if d_min < 1:
        raise ValueError(f"duration_range min must be >= 1, got {d_min}")
    if d_min > d_max:
        raise ValueError(
            f"duration_range min ({d_min}) > max ({d_max})"
        )

    if isinstance(budget, bool) or not isinstance(budget, int):
        raise TypeError(f"budget must be an int, got {type(budget).__name__}")
    if budget <= 0:
        raise ValueError(f"budget must be >= 1, got {budget}")


def _validate_slack_deficit_params(
    slack: int,
    deficit: int,
    check_nontriviality: bool,
    target_critical_path_max: int,
) -> None:
    """Validate optional slack, deficit, and Gate 4 non-triviality parameters."""
    if isinstance(slack, bool) or not isinstance(slack, int):
        raise TypeError(f"slack must be an int, got {type(slack).__name__}")
    if slack < 0:
        raise ValueError(f"slack must be >= 0, got {slack}")

    if isinstance(deficit, bool) or not isinstance(deficit, int):
        raise TypeError(f"deficit must be an int, got {type(deficit).__name__}")
    if deficit < 1:
        raise ValueError(f"deficit must be >= 1, got {deficit}")

    if not isinstance(check_nontriviality, bool):
        raise TypeError(
            f"check_nontriviality must be a bool, got {type(check_nontriviality).__name__}"
        )

    if target_critical_path_max <= deficit:
        raise ValueError(
            f"target_critical_path_max ({target_critical_path_max}) must be > deficit "
            f"({deficit}) so deadline = CP - deficit >= 1"
        )


def _passes_nontrivial_window(
    critical_path_length: int,
    durations: dict[str, int],
    slack: int,
    deficit: int,
    check_nontriviality: bool,
) -> bool:
    """Check deadline validity and optional Gate 4 non-triviality cliffs."""
    if critical_path_length - deficit < 1:
        return False
    if (slack > 0 or check_nontriviality) and critical_path_length + slack >= sum(durations.values()):
        return False
    if check_nontriviality and critical_path_length - deficit < max(durations.values()):
        return False
    return True


def _synthesize_core(
    target_n: int,
    target_critical_path_min: int,
    target_critical_path_max: int,
    duration_range: tuple = (1, 5),
    budget: int = 500,
    seed=None,
    slack: int = 0,
    deficit: int = 1,
    check_nontriviality: bool = False,
) -> tuple[dict, dict, object]:
    """
    Internal: find a valid SAT+UNSAT pair.

    Returns (certified_sat, twin, result_unsat). Raises RuntimeError if budget exhausted.
    """
    _validate_synthesize_params(
        target_n=target_n,
        target_critical_path_min=target_critical_path_min,
        target_critical_path_max=target_critical_path_max,
        duration_range=duration_range,
        budget=budget,
    )
    _validate_slack_deficit_params(
        slack=slack,
        deficit=deficit,
        check_nontriviality=check_nontriviality,
        target_critical_path_max=target_critical_path_max,
    )

    rng = random.Random(seed)
    entities = [f"step_{i}" for i in range(target_n)]

    # Edge density: moderate starting point; biased sparse for large n
    p_center = min(0.5, 2.0 / max(target_n, 2))
    p_lo = max(0.05, p_center - 0.2)
    p_hi = min(0.9, p_center + 0.2)

    for _ in range(budget):
        p = rng.uniform(p_lo, p_hi)
        deps, G = _sample_dag(entities, p, rng)

        durations = {
            v: rng.randint(duration_range[0], duration_range[1]) for v in entities
        }

        # Use target_critical_path_max as placeholder deadline so prefilter passes (deadline >= 1)
        candidate = {
            "theory": "critical_path_scheduling",
            "entities": list(entities),
            "dependencies": deps,
            "durations": durations,
            "deadline": target_critical_path_max,
            "semantics": CriticalPathSchedulingSemantics().model_dump(),
        }

        if not _THEORY.prefilter(candidate):
            continue

        # G is already the reduced DAG from _sample_dag; compute critical_path_length directly
        critical_path_length, *_ = compute_critical_path(G, durations)
        if not (target_critical_path_min <= critical_path_length <= target_critical_path_max):
            continue
        if not _passes_nontrivial_window(
            critical_path_length,
            durations,
            slack,
            deficit,
            check_nontriviality,
        ):
            continue

        candidate["deadline"] = critical_path_length + slack

        result_sat = _THEORY.solve(candidate)
        if not result_sat.sat:
            continue

        twin = _THEORY.make_twin(candidate, deficit=deficit)

        result_unsat = _THEORY.solve(twin)
        if result_unsat.sat:
            continue
        if not run_gates(
            candidate,
            result_sat,
            result_unsat,
            check_nontriviality=check_nontriviality,
            twin_spec=twin,
        ).passed:
            continue

        certified_sat = _certify_sat(candidate, result_sat)
        CertifiedCriticalPathSchedulingSpec.model_validate(certified_sat)
        ok_cand, reason_cand = verify_candidate(certified_sat)
        if not ok_cand:
            raise RuntimeError(f"synthesize: verify_candidate failed on SAT output: {reason_cand}")
        return certified_sat, twin, result_unsat

    raise RuntimeError(
        f"synthesize: no certifiable critical_path_scheduling spec found "
        f"within {budget} retries for target_n={target_n}"
    )


def synthesize(
    target_n: int,
    target_critical_path_min: int,
    target_critical_path_max: int,
    duration_range: tuple = (1, 5),
    budget: int = 500,
    seed=None,
    slack: int = 0,
    deficit: int = 1,
    check_nontriviality: bool = False,
) -> dict | None:
    """
    Return a certified critical_path_scheduling SAT spec, or None if budget exhausted.

    target_n:            number of steps (entities).
    target_critical_path_min:  minimum desired CP(G,w) (inclusive); must be >= 2
                         so that the UNSAT twin's deadline = CP-1 >= 1.
    target_critical_path_max:  maximum desired CP(G,w) (inclusive).
    duration_range:      (min_w, max_w) for sampling individual vertex durations.
    budget:              max candidate proposals before giving up.
    seed:                RNG seed for reproducibility.
    slack:               non-negative SAT deadline slack above CP(G,w) (default: 0).
    deficit:             positive integer UNSAT deficit below CP(G,w) (default: 1).
    check_nontriviality: enforce Gate 4 non-triviality cliffs (default: False).
    """
    try:
        certified_sat, _twin, _result_unsat = _synthesize_core(
            target_n=target_n,
            target_critical_path_min=target_critical_path_min,
            target_critical_path_max=target_critical_path_max,
            duration_range=duration_range,
            budget=budget,
            seed=seed,
            slack=slack,
            deficit=deficit,
            check_nontriviality=check_nontriviality,
        )
        return certified_sat
    except RuntimeError:
        return None


def synthesize_pair(
    target_n: int,
    target_critical_path_min: int,
    target_critical_path_max: int,
    duration_range: tuple = (1, 5),
    budget: int = 500,
    seed=None,
    slack: int = 0,
    deficit: int = 1,
    check_nontriviality: bool = False,
) -> tuple[dict, dict]:
    """
    Return (certified SAT dict, certified UNSAT dict) for a critical_path_scheduling puzzle.

    Both dicts have sat=True/False respectively. twin_path is not set here; the
    caller should set it before writing to disk.

    Raises RuntimeError if no certifiable candidate is found within budget.
    """
    certified_sat, twin, result_unsat = _synthesize_core(
        target_n=target_n,
        target_critical_path_min=target_critical_path_min,
        target_critical_path_max=target_critical_path_max,
        duration_range=duration_range,
        budget=budget,
        seed=seed,
        slack=slack,
        deficit=deficit,
        check_nontriviality=check_nontriviality,
    )
    unsat_dict = _certify_unsat(twin, result_unsat)
    CertifiedCriticalPathSchedulingSpec.model_validate(unsat_dict)
    ok_unsat, reason_unsat = verify_candidate(unsat_dict)
    if not ok_unsat:
        raise RuntimeError(f"synthesize_pair: verify_candidate failed on UNSAT output: {reason_unsat}")
    return certified_sat, unsat_dict


def _prepare_output_paths(stem: str, custom_output: str | None) -> tuple[Path, Path]:
    if custom_output is not None:
        sat_path = Path(custom_output)
        sat_path.parent.mkdir(parents=True, exist_ok=True)
        unsat_path = sat_path.with_name(sat_path.stem + "_unsat.json")
        return sat_path, unsat_path
    out_dir = output_root() / "generated" / "critical_path_scheduling"
    out_dir.mkdir(parents=True, exist_ok=True)
    primary_sat = out_dir / f"{stem}_sat.json"
    primary_unsat = out_dir / f"{stem}_unsat.json"
    if not primary_sat.exists() and not primary_unsat.exists():
        return primary_sat, primary_unsat
    for i in range(2, _MAX_COLLISION_RETRIES + 2):
        sat_path = out_dir / f"{stem}_{i}_sat.json"
        unsat_path = out_dir / f"{stem}_{i}_unsat.json"
        if not sat_path.exists() and not unsat_path.exists():
            return sat_path, unsat_path
    raise RuntimeError(f"Exceeded {_MAX_COLLISION_RETRIES} collision retries for {stem!r}")


def build_parser(cfg: dict[str, Any] | None = None) -> argparse.ArgumentParser:
    """Build CLI argument parser for critical_path_scheduling synthesis."""
    _ = cfg
    parser = argparse.ArgumentParser(
        description="Synthesize a certified critical_path_scheduling puzzle pair."
    )
    parser.add_argument(
        "--n",
        type=int,
        required=True,
        help="Number of steps (entities).",
    )
    parser.add_argument(
        "--critical-path-min",
        type=int,
        required=True,
        dest="critical_path_min",
        help="Minimum desired critical path length (>= 2).",
    )
    parser.add_argument(
        "--critical-path-max",
        type=int,
        required=True,
        dest="critical_path_max",
        help="Maximum desired critical path length.",
    )
    parser.add_argument(
        "--duration-range",
        type=str,
        default="1,5",
        dest="duration_range",
        metavar="MIN,MAX",
        help="Duration sampling range 'min,max' (default: 1,5).",
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=500,
        help="Max candidate proposals (default: 500).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="RNG seed for reproducibility.",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        help="Explicit output path for SAT file (UNSAT file derived by appending _unsat).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Emit structured JSON result or error envelope to stdout.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for critical_path_scheduling synthesis."""
    parser = build_parser()
    args, json_mode, code = parse_args_json_aware(parser, argv)
    if args is None:
        return code

    parts = args.duration_range.split(",")
    if len(parts) != 2:
        msg = f"--duration-range must be formatted as MIN,MAX, got {args.duration_range!r}"
        if json_mode:
            return emit_synthesis_error(ValueError(msg))
        parser.error(msg)
    try:
        duration_range = (int(parts[0].strip()), int(parts[1].strip()))
    except ValueError:
        msg = f"--duration-range values must be integers, got {args.duration_range!r}"
        if json_mode:
            return emit_synthesis_error(ValueError(msg))
        parser.error(msg)

    try:
        sat_spec, unsat_spec = synthesize_pair(
            target_n=args.n,
            target_critical_path_min=args.critical_path_min,
            target_critical_path_max=args.critical_path_max,
            duration_range=duration_range,
            budget=args.budget,
            seed=args.seed,
        )
        stem = f"n{args.n}_critical_path_{args.critical_path_min}-{args.critical_path_max}"
        sat_path, unsat_path = _prepare_output_paths(stem, args.output)
        sat_spec["twin_path"] = unsat_path.name
        unsat_spec["twin_path"] = sat_path.name
        sat_path.write_text(json.dumps(sat_spec, indent=2))
        unsat_path.write_text(json.dumps(unsat_spec, indent=2))
    except (RuntimeError, ValueError, TypeError, OSError) as exc:
        if json_mode:
            return emit_synthesis_error(exc)
        if isinstance(exc, OSError) and not isinstance(exc, TimeoutError):
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        raise
    if json_mode:
        emit_json(
            {
                "ok": True,
                "theory": "critical_path_scheduling",
                "output_path": str(sat_path),
                "unsat_output_path": str(unsat_path),
                "spec": sat_spec,
            }
        )
    else:
        print(json.dumps(sat_spec, indent=2))
        print(f"\n  -> {sat_path}", file=sys.stderr)
        print(f"  -> {unsat_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
