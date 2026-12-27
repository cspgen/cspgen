"""
Backward synthesizer for weighted_exclusion puzzles (T1.2b).

Sample-and-certify loop, with optional planted mixed-side frontier graphs.

The min-cut weight tau_w(G) is computed by the solver after sampling.
target_cut_weight filters for a specific tau_w, or None accepts any value.

Loop:
  1. Sample random bipartite graph with positive integer weights.
  2. Reject if no conflicts (tau_w=0, no UNSAT twin possible).
  3. Prefilter for bipartiteness.
  4. Solve unconstrained to compute tau_w.
  5. Skip if tau_w != target_cut_weight (when specified).
  6. Set budget = tau_w + slack (default slack = 0.0) and check non-triviality cliffs.
  7. Build UNSAT twin with budget = tau_w - deficit (default deficit = 1.0),
     run gate chain (with optional Gate 4), and BF cross-check.
  8. Certify and verify on pass.
"""

import argparse
import copy
import json
import math
import random
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from cspgen._cli_envelope import emit_json, emit_synthesis_error, parse_args_json_aware
from cspgen._paths import output_root
from generators._bipartite import (
    ensure_min_degree,
    neutralize,
    resolve_min_degree,
    split_cover_graph,
)
from theories.weighted_exclusion.certifying_verifier import verify_candidate
from theories.weighted_exclusion.prefilter import prefilter
from theories.weighted_exclusion.solver import WeightedExclusionTheory
from theories.weighted_exclusion.solver_bf import BF_CAP, solve_bf
from theories.weighted_exclusion.spec_models import (
    CertifiedWeightedExclusionSpec,
    WeightedExclusionSemantics,
)
from verifiers.gates import run_gates

_THEORY = WeightedExclusionTheory()
_MAX_COLLISION_RETRIES = 10_000
TARGET_FIELDS = ("target_cut_weight",)


def _validate_seed(seed: int | None) -> None:
    if seed is None:
        return
    if isinstance(seed, bool):
        raise TypeError("seed must be an int or None, not bool")
    if not isinstance(seed, int):
        raise TypeError(f"seed must be an int or None, got {type(seed).__name__}")


def _validate_target_cut_weight(target_cut_weight: float) -> None:
    if isinstance(target_cut_weight, bool):
        raise TypeError("target_cut_weight must be numeric, not bool")
    if not isinstance(target_cut_weight, (int, float)):
        raise TypeError(
            f"target_cut_weight must be numeric, got {type(target_cut_weight).__name__}"
        )
    if not math.isfinite(target_cut_weight):
        raise ValueError(
            f"target_cut_weight must be finite, got {target_cut_weight}"
        )
    if target_cut_weight <= 0:
        raise ValueError(f"target_cut_weight must be > 0, got {target_cut_weight}")


def _validate_max_retries(max_retries: int) -> None:
    if isinstance(max_retries, bool):
        raise TypeError("max_retries must be an int, not bool")
    if not isinstance(max_retries, int):
        raise TypeError(f"max_retries must be an int, got {type(max_retries).__name__}")
    if max_retries <= 0:
        raise ValueError(f"max_retries must be >= 1, got {max_retries}")


def _sample_bipartite_graph(
    rng: random.Random,
    min_degree: int = 0,
) -> tuple[list[str], list[list[str]], dict[str, float]]:
    n_left = rng.randint(max(2, min_degree), max(4, min_degree + 2))
    n_right = rng.randint(max(2, min_degree), max(4, min_degree + 2))
    left = [f"L{i}" for i in range(n_left)]
    right = [f"R{i}" for i in range(n_right)]
    weights: dict[str, float] = {v: float(rng.randint(1, 5)) for v in left + right}
    edges: list[list[str]] = []
    for u in left:
        for v in right:
            if rng.random() < 0.5:
                edges.append([u, v])
    entities = left + right
    rng.shuffle(entities)
    if min_degree:
        raw_edges = [(u, v) for u, v in edges]
        ensure_min_degree(left, right, raw_edges, min_degree, rng)
        edges = [list(e) for e in raw_edges]
    # Keep the default sampling stream intact, but never expose partition IDs.
    presentation_rng = random.Random(0)
    presentation_rng.setstate(rng.getstate())
    return _neutralize_weighted(entities, edges, weights, presentation_rng)


def _neutralize_weighted(
    nodes: list[str], edges: Sequence[Sequence[str]], weights: dict[str, float],
    rng: random.Random,
) -> tuple[list[str], list[list[str]], dict[str, float]]:
    entities, conflicts, mapping = neutralize(nodes, edges, rng)
    remapped_weights = {mapping[v]: weights[v] for v in nodes}
    return entities, conflicts, {v: remapped_weights[v] for v in entities}


def _sample_frontier_graph(
    rng: random.Random, target_cut_weight: float | None, min_degree: int, slack: float,
) -> tuple[list[str], list[list[str]], dict[str, float]]:
    """Plant a mixed-side optimum with a disjoint matching as lower bound.

    Each matched independent vertex weighs at least its paired cover vertex.
    The sum of the cheaper endpoints of the disjoint matching therefore
    proves the planted cover's exact weight. Unmatched independent vertices
    make both whole-partition budgets strictly larger, even with slack.
    """
    min_size = 2 * min_degree
    max_size = min_size + 3
    if target_cut_weight is not None:
        max_size = min(max_size, int(target_cut_weight))
    size = rng.randint(min_size, max_size)
    nodes, edges, matching = split_cover_graph(size, 1, False, min_degree, rng)
    if target_cut_weight is None:
        cover_weights = [rng.randint(1, 5) for _ in matching]
    else:
        # Random positive integer composition of the requested optimum.
        cuts = [0, *sorted(rng.sample(range(1, int(target_cut_weight)), size - 1)),
                int(target_cut_weight)]
        cover_weights = [b - a for a, b in zip(cuts, cuts[1:], strict=False)]
    weights: dict[str, float] = {}
    for (u, v), w in zip(matching, cover_weights, strict=True):
        weights[u] = float(w)
        weights[v] = float(w + rng.randint(0, 4))
    for v in nodes:
        if v not in weights:
            weights[v] = float(math.floor(slack) + rng.randint(1, 5))
    return _neutralize_weighted(nodes, edges, weights, rng)


def _bf_cross_check(
    sat_spec: dict,
    twin_spec: dict,
    cut_weight: float,
) -> tuple[bool, str]:
    if len(sat_spec["entities"]) > BF_CAP:
        return True, "NetworkX"
    bf_sat = solve_bf(sat_spec)
    bf_unsat = solve_bf(twin_spec)
    if bf_sat is None or bf_unsat is None:
        return True, "NetworkX"
    sat_cw = bf_sat.formal_record["cut_weight"]
    unsat_cw = bf_unsat.formal_record["cut_weight"]
    if not bf_sat.sat or bf_unsat.sat:
        return False, "NetworkX+BF"
    if not math.isclose(float(sat_cw), float(cut_weight), rel_tol=1e-9, abs_tol=1e-9):
        return False, "NetworkX+BF"
    if not math.isclose(float(unsat_cw), float(cut_weight), rel_tol=1e-9, abs_tol=1e-9):
        return False, "NetworkX+BF"
    return True, "NetworkX+BF"


def _certify(
    spec: dict,
    result_sat,
    solver_agreement: str = "NetworkX+BF",
) -> dict:
    if not result_sat.sat:
        raise ValueError("_certify requires a SAT result")
    certified = copy.deepcopy(spec)
    for f in TARGET_FIELDS:
        certified.pop(f, None)
    rec = result_sat.formal_record
    certified["cut_weight"] = rec["cut_weight"]
    certified["sat"] = True
    certified["cover"] = copy.deepcopy(rec["cover"])
    certified["bipartition"] = rec["bipartition"]
    certified["cut_partition"] = None
    certified["flow_dict"] = copy.deepcopy(rec["flow_dict"])
    cover_weight = sum(certified["weights"][v] for v in rec["cover"])
    certified["sat_certificate"] = {
        "type": "min_cover",
        "cover": copy.deepcopy(rec["cover"]),
        "cover_weight": cover_weight,
        "proof": (
            f"Min weighted cover: tau_w(G) = {rec['cut_weight']} <= budget = {certified['budget']}"
        ),
    }
    certified["unsat_certificate"] = None
    certified["n"] = len(certified["entities"])
    certified["solver_agreement"] = solver_agreement
    certified["semantics"] = WeightedExclusionSemantics().model_dump()
    return certified


def _certify_unsat(
    twin_spec: dict,
    result_unsat,
    solver_agreement: str = "NetworkX+BF",
) -> dict:
    if result_unsat.sat:
        raise ValueError("_certify_unsat requires an UNSAT result")
    certified = copy.deepcopy(twin_spec)
    for f in TARGET_FIELDS:
        certified.pop(f, None)
    rec = result_unsat.formal_record
    unsat_cert = rec["unsat_certificate"]
    certified["cut_weight"] = rec["cut_weight"]
    certified["sat"] = False
    certified["cover"] = None
    certified["bipartition"] = rec["bipartition"]
    certified["cut_partition"] = unsat_cert["cut_partition"]
    certified["flow_dict"] = copy.deepcopy(unsat_cert["flow_dict"])
    certified["sat_certificate"] = None
    certified["unsat_certificate"] = copy.deepcopy(unsat_cert)
    certified["n"] = len(twin_spec["entities"])
    certified["solver_agreement"] = solver_agreement
    certified["semantics"] = WeightedExclusionSemantics().model_dump()
    return certified


def _validate_slack_deficit_params(
    slack: float,
    deficit: float,
    check_nontriviality: bool,
    target_cut_weight: float | None,
) -> None:
    """Validate optional slack, deficit, and Gate 4 non-triviality parameters."""
    if isinstance(slack, bool) or not isinstance(slack, (int, float)):
        raise TypeError(f"slack must be numeric, got {type(slack).__name__}")
    if not math.isfinite(slack) or slack < 0:
        raise ValueError(f"slack must be finite and >= 0, got {slack}")

    if isinstance(deficit, bool) or not isinstance(deficit, (int, float)):
        raise TypeError(f"deficit must be numeric, got {type(deficit).__name__}")
    if not math.isfinite(deficit) or deficit <= 0:
        raise ValueError(f"deficit must be finite and > 0, got {deficit}")

    if not isinstance(check_nontriviality, bool):
        raise TypeError(
            f"check_nontriviality must be a bool, got {type(check_nontriviality).__name__}"
        )

    if target_cut_weight is not None and float(deficit) > float(target_cut_weight):
        raise ValueError(
            f"deficit ({deficit}) exceeds target_cut_weight ({target_cut_weight})"
        )


def _passes_nontrivial_window(
    sat_spec: dict,
    cut_weight: float,
    slack: float,
    deficit: float,
    check_nontriviality: bool,
) -> bool:
    """Check UNSAT budget validity and optional Gate 4 non-triviality cliffs."""
    twin_budget = float(cut_weight) - float(deficit)
    if twin_budget < 0.0 or not (twin_budget < float(cut_weight)):
        return False
    if (float(slack) > 0.0 or check_nontriviality) and not (
        float(sat_spec["budget"]) < _THEORY.trivial_sat_bound(sat_spec)
    ):
        return False
    if check_nontriviality and twin_budget < _THEORY.trivial_unsat_bound(sat_spec):
        return False
    return True


def _try_candidate(
    rng: random.Random,
    target_cut_weight: float | None,
    slack: float = 0.0,
    deficit: float = 1.0,
    check_nontriviality: bool = False,
    *,
    min_degree: int = 0,
    frontier: bool = False,
) -> tuple[dict, dict, object] | None:
    if frontier or (min_degree > 0 and (check_nontriviality or slack > 0)):
        entities, edges, weights = _sample_frontier_graph(
            rng, target_cut_weight, min_degree, slack
        )
    else:
        entities, edges, weights = _sample_bipartite_graph(rng, min_degree)
    if not edges:
        return None

    candidate = {
        "theory": "weighted_exclusion",
        "entities": entities,
        "conflicts": edges,
        "weights": weights,
    }
    unconstrained = {**candidate, "budget": sum(weights.values())}
    if not prefilter(unconstrained):
        return None

    result_unconstrained = _THEORY.solve(unconstrained)
    cut_weight = result_unconstrained.formal_record["cut_weight"]
    if not result_unconstrained.sat or cut_weight == 0.0:
        return None
    if target_cut_weight is not None and not math.isclose(
        cut_weight, float(target_cut_weight), rel_tol=1e-9, abs_tol=1e-9
    ):
        return None

    sat_spec = {**candidate, "budget": float(cut_weight) + float(slack)}
    if not _passes_nontrivial_window(
        sat_spec,
        cut_weight,
        slack,
        deficit,
        check_nontriviality,
    ):
        return None

    result_sat = _THEORY.solve(sat_spec)
    twin = _THEORY.make_twin(sat_spec, deficit=deficit)
    result_unsat = _THEORY.solve(twin)
    if not result_sat.sat or result_unsat.sat:
        return None
    if not run_gates(
        sat_spec,
        result_sat,
        result_unsat,
        check_nontriviality=check_nontriviality,
        twin_spec=twin,
    ).passed:
        return None

    bf_ok, agreement = _bf_cross_check(sat_spec, twin, cut_weight)
    if not bf_ok:
        return None

    certified = _certify(sat_spec, result_sat, solver_agreement=agreement)
    ok_cand, reason = verify_candidate(certified)
    if not ok_cand:
        raise RuntimeError(f"verify_candidate failed on SAT spec: {reason}")
    CertifiedWeightedExclusionSpec.model_validate(certified)
    return certified, twin, result_unsat


def _synthesize_core(
    target_cut_weight: float | None,
    seed: int | None,
    max_retries: int,
    slack: float = 0.0,
    deficit: float = 1.0,
    check_nontriviality: bool = False,
    *,
    min_degree: int = 0,
    frontier: bool = False,
) -> tuple[dict, dict, object]:
    """
    Internal: find a valid SAT+UNSAT pair.

    Returns (certified_sat, twin_spec, result_unsat). Raises RuntimeError if no
    certifiable candidate is found within max_retries.
    """
    _validate_max_retries(max_retries)
    _validate_seed(seed)
    if target_cut_weight is not None:
        _validate_target_cut_weight(target_cut_weight)
    _validate_slack_deficit_params(
        slack=slack,
        deficit=deficit,
        check_nontriviality=check_nontriviality,
        target_cut_weight=target_cut_weight,
    )

    min_degree = resolve_min_degree(min_degree, frontier)
    check_nontriviality = check_nontriviality or frontier
    mixed = frontier or (min_degree > 0 and (check_nontriviality or slack > 0))
    if target_cut_weight is not None:
        required_weight = 2 * min_degree if mixed else min_degree
        if target_cut_weight < required_weight:
            raise ValueError(
                f"target_cut_weight must be >= {required_weight} for min_degree={min_degree}"
            )
        if mixed and not float(target_cut_weight).is_integer():
            raise ValueError("mixed-side sampling requires an integer target_cut_weight")
        if check_nontriviality and target_cut_weight - deficit < 1:
            raise ValueError("target_cut_weight - deficit must be >= 1")

    rng = random.Random(seed)

    for _ in range(max_retries):
        found = _try_candidate(
            rng,
            target_cut_weight,
            slack=slack,
            deficit=deficit,
            check_nontriviality=check_nontriviality,
            min_degree=min_degree,
            frontier=frontier,
        )
        if found is not None:
            return found

    raise RuntimeError(
        "synthesize: no certifiable weighted_exclusion spec found "
        f"within {max_retries} retries"
        + (
            f" for target_cut_weight={target_cut_weight}"
            if target_cut_weight is not None
            else ""
        )
    )


def synthesize(
    target_cut_weight: float | None = None,
    seed: int | None = None,
    max_retries: int = 1000,
    slack: float = 0.0,
    deficit: float = 1.0,
    check_nontriviality: bool = False,
    *,
    min_degree: int = 0,
    frontier: bool = False,
) -> dict:
    """Return a certified SAT spec."""
    certified, _twin, _result_unsat = _synthesize_core(
        target_cut_weight,
        seed,
        max_retries,
        slack=slack,
        deficit=deficit,
        check_nontriviality=check_nontriviality,
        min_degree=min_degree,
        frontier=frontier,
    )
    return certified


def synthesize_pair(
    target_cut_weight: float | None = None,
    seed: int | None = None,
    max_retries: int = 1000,
    slack: float = 0.0,
    deficit: float = 1.0,
    check_nontriviality: bool = False,
    *,
    min_degree: int = 0,
    frontier: bool = False,
) -> tuple[dict, dict]:
    """Return (certified SAT dict, certified UNSAT dict)."""
    sat_dict, twin, result_unsat = _synthesize_core(
        target_cut_weight,
        seed,
        max_retries,
        slack=slack,
        deficit=deficit,
        check_nontriviality=check_nontriviality,
        min_degree=min_degree,
        frontier=frontier,
    )
    agreement = sat_dict.get("solver_agreement") or "NetworkX+BF"
    unsat_dict = _certify_unsat(twin, result_unsat, solver_agreement=agreement)
    ok_cand, reason = verify_candidate(unsat_dict)
    if not ok_cand:
        raise RuntimeError(f"verify_candidate failed on UNSAT spec: {reason}")
    CertifiedWeightedExclusionSpec.model_validate(unsat_dict)
    return sat_dict, unsat_dict


def _prepare_output_paths(stem: str, custom_output: str | None) -> tuple["Path", "Path"]:
    if custom_output is not None:
        if not custom_output.strip():
            raise ValueError("custom_output must be a non-empty path")
        sat_path = Path(custom_output)
        sat_path.parent.mkdir(parents=True, exist_ok=True)
        unsat_path = sat_path.with_name(sat_path.stem + "_unsat.json")
        return sat_path, unsat_path
    out_dir = output_root() / "generated" / "weighted_exclusion"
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
    """Build CLI argument parser for weighted_exclusion synthesis."""
    _ = cfg
    parser = argparse.ArgumentParser(
        description="Synthesize a certified weighted_exclusion puzzle."
    )
    parser.add_argument(
        "--target-cut-weight",
        type=float,
        default=None,
        dest="target_cut_weight",
        help="Target minimum weighted cover weight tau_w. Default: any value.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="RNG seed for reproducibility.",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=1000,
        dest="max_retries",
        help="Max candidate proposals (default: 1000).",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        help="Explicit output path for SAT file (UNSAT file derived by appending _unsat).",
    )
    parser.add_argument("--frontier", action="store_true",
                        help="Require mixed-side covers, Gate 4 and minimum degree >= 3.")
    parser.add_argument("--min-degree", type=int, default=0,
                        help="Minimum vertex degree (frontier raises this floor to 3).")
    parser.add_argument("--check-nontriviality", action="store_true",
                        help="Require the Gate 4 non-triviality window.")
    parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Emit structured JSON result or error envelope to stdout.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for weighted_exclusion synthesis."""
    args, json_mode, code = parse_args_json_aware(build_parser(), argv)
    if args is None:
        return code

    try:
        sat_spec, unsat_spec = synthesize_pair(
            target_cut_weight=args.target_cut_weight,
            seed=args.seed,
            max_retries=args.max_retries,
            frontier=args.frontier,
            min_degree=args.min_degree,
            check_nontriviality=args.check_nontriviality,
        )
        cut_val = sat_spec["cut_weight"]
        stem = f"cut{int(cut_val)}" if cut_val == int(cut_val) else f"cut{cut_val}"
        sat_path, unsat_path = _prepare_output_paths(stem, args.output)
        sat_spec["twin_path"] = unsat_path.name
        unsat_spec["twin_path"] = sat_path.name
        sat_path.write_text(
            json.dumps(sat_spec, indent=2, ensure_ascii=True), encoding="utf-8"
        )
        unsat_path.write_text(
            json.dumps(unsat_spec, indent=2, ensure_ascii=True), encoding="utf-8"
        )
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
                "theory": "weighted_exclusion",
                "output_path": str(sat_path),
                "unsat_output_path": str(unsat_path),
                "spec": sat_spec,
            }
        )
    else:
        print(json.dumps(sat_spec, indent=2, ensure_ascii=True))
        print(f"\n  -> {sat_path}", file=sys.stderr)
        print(f"  -> {unsat_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
