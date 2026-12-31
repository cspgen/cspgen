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
    max_sized_cover_edges,
    neutralize,
    resolve_min_degree,
    sized_cover_graph,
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
_SIZED_MAX_WEIGHT = 9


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


def _validate_size_params(
    n_entities: int | None,
    n_conflicts: int | None,
    total_weight: int | None,
    target_cut_weight: float | None,
    slack: float,
    min_degree: int,
) -> None:
    """Validate the optional exact graph size and total weight."""
    sizes = {
        "n_entities": n_entities, "n_conflicts": n_conflicts, "total_weight": total_weight
    }
    if n_entities is None and n_conflicts is None and total_weight is None:
        return
    if n_entities is None or n_conflicts is None or total_weight is None:
        raise ValueError("n_entities, n_conflicts and total_weight must be given together")
    for name, value in sizes.items():
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    half = max(1, min_degree)
    if n_entities < 4 * half:
        raise ValueError(f"n_entities must be >= {4 * half}, got {n_entities}")
    if n_conflicts < n_entities - 1:
        raise ValueError(f"n_conflicts must be >= n_entities - 1, got {n_conflicts}")
    if target_cut_weight is None or not float(target_cut_weight).is_integer():
        raise ValueError("n_entities requires an integer target_cut_weight")
    if target_cut_weight < 2 * half:
        raise ValueError(f"target_cut_weight must be >= {2 * half} with n_entities")
    least = 2 * (int(target_cut_weight) + math.floor(slack) + 1)
    if not least <= total_weight <= _SIZED_MAX_WEIGHT * n_entities:
        raise ValueError(
            f"total_weight must be in [{least}, {_SIZED_MAX_WEIGHT * n_entities}] for "
            f"target_cut_weight={target_cut_weight}, slack={slack} and "
            f"n_entities={n_entities}, got {total_weight}"
        )
    max_conflicts = max(
        max_sized_cover_edges(
            size, n_entities, surplus=0, bridges=0, min_degree=min_degree, matched=False
        )
        for size in _cover_sizes(int(target_cut_weight), n_entities, min_degree)
    )
    if n_conflicts > max_conflicts:
        raise ValueError(
            f"n_conflicts must be <= {max_conflicts} for "
            f"target_cut_weight={target_cut_weight}, n_entities={n_entities} and "
            f"min_degree={min_degree}, got {n_conflicts}"
        )


def _cover_sizes(target_cut_weight: int, n_entities: int, min_degree: int) -> range:
    """Return the numbers of entities the planted optimum can have."""
    half = max(1, min_degree)
    return range(2 * half, min(n_entities - 2 * half, target_cut_weight) + 1)


def _sample_sized_graph(
    target_cut_weight: int,
    slack: float,
    min_degree: int,
    n_entities: int,
    n_conflicts: int,
    total_weight: int,
    rng: random.Random,
) -> tuple[list[str], list[list[str]], dict[str, float]] | None:
    """Plant a mixed-side optimum in a graph of exactly the requested size and weight.

    Each unit of target_cut_weight is routed along one cover-to-independent conflict.
    A cover entity weighs what it routes and an independent entity at least that much,
    so the planted cover and the routed units prove each other optimal. The remaining
    weight goes to independent entities, enough of it on each side that neither whole
    partition fits the budget.
    """
    size = rng.choice(_cover_sizes(target_cut_weight, n_entities, min_degree))
    graph = sized_cover_graph(
        size, n_entities, n_conflicts,
        surplus=0, bridges=0, min_degree=min_degree, rng=rng, matched=False,
    )
    if graph is None:
        return None
    weights = dict.fromkeys(graph.nodes, 0)

    def add_unit(options: list[tuple[str, ...]], bias: dict[str, float]) -> bool:
        options = [
            o for o in options if all(weights[v] < _SIZED_MAX_WEIGHT for v in o)
        ]
        if not options:
            return False
        for v in rng.choices(options, [bias[o[0]] for o in options])[0]:
            weights[v] += 1
        return True

    exponent = rng.uniform(0.0, 2.0)
    bias = {v: rng.random() ** exponent + 0.05 for v in graph.nodes}
    independent = set(graph.ri + graph.li)
    routes: list[tuple[str, ...]] = [e for e in graph.edges if e[1] in independent]
    for route in graph.edges[:size]:
        if not add_unit([route], bias):
            return None
    for _ in range(target_cut_weight - size):
        if not add_unit(routes, bias):
            return None
    spare = total_weight - 2 * target_cut_weight
    for side in (graph.ri, graph.li):
        for _ in range(math.floor(slack) + 1):
            if not add_unit([(v,) for v in side], bias):
                return None
            spare -= 1
    for v in graph.ri + graph.li:
        if weights[v] == 0:
            weights[v] = 1
            spare -= 1
    if spare < 0:
        return None
    for _ in range(spare):
        if not add_unit([(v,) for v in graph.ri + graph.li], bias):
            return None
    return _neutralize_weighted(
        graph.nodes, graph.edges, {v: float(w) for v, w in weights.items()}, rng
    )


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
    n_entities: int | None = None,
    n_conflicts: int | None = None,
    total_weight: int | None = None,
) -> tuple[dict, dict, object] | None:
    if (
        target_cut_weight is not None
        and n_entities is not None
        and n_conflicts is not None
        and total_weight is not None
    ):
        sized = _sample_sized_graph(
            int(target_cut_weight), slack, min_degree,
            n_entities, n_conflicts, total_weight, rng,
        )
        if sized is None:
            return None
        entities, edges, weights = sized
    elif frontier or (min_degree > 0 and (check_nontriviality or slack > 0)):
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
    n_entities: int | None = None,
    n_conflicts: int | None = None,
    total_weight: int | None = None,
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

    _validate_size_params(
        n_entities, n_conflicts, total_weight, target_cut_weight, slack, min_degree
    )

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
            n_entities=n_entities,
            n_conflicts=n_conflicts,
            total_weight=total_weight,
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
    n_entities: int | None = None,
    n_conflicts: int | None = None,
    total_weight: int | None = None,
) -> dict:
    """Return a certified SAT spec.

    n_entities, n_conflicts and total_weight fix the size; see synthesize_pair.
    """
    certified, _twin, _result_unsat = _synthesize_core(
        target_cut_weight,
        seed,
        max_retries,
        slack=slack,
        deficit=deficit,
        check_nontriviality=check_nontriviality,
        min_degree=min_degree,
        frontier=frontier,
        n_entities=n_entities,
        n_conflicts=n_conflicts,
        total_weight=total_weight,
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
    n_entities: int | None = None,
    n_conflicts: int | None = None,
    total_weight: int | None = None,
) -> tuple[dict, dict]:
    """Return (certified SAT dict, certified UNSAT dict).

    Without n_entities, n_conflicts and total_weight the optimum is a narrow share of
    the total weight, so budget / total weight often gives the verdict away. A caller
    that emits both twins should draw them independently of target_cut_weight.
    """
    sat_dict, twin, result_unsat = _synthesize_core(
        target_cut_weight,
        seed,
        max_retries,
        slack=slack,
        deficit=deficit,
        check_nontriviality=check_nontriviality,
        min_degree=min_degree,
        frontier=frontier,
        n_entities=n_entities,
        n_conflicts=n_conflicts,
        total_weight=total_weight,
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
