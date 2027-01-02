"""
Backward synthesizer for bipartite_vertex_cover puzzles (T1.1).

Plants a K_{tau,tau} kernel - tau left vertices l0..l{tau-1} matched to
tau right vertices r0..r{tau-1} - then adds random cross-edges (l_i, r_j)
with i != j at probability extra_edge_prob.  Adding cross-edges cannot
increase the matching size (both endpoints are already matched), so tau
remains exactly target_tau.

Sampling strategy:
  1. Create target_tau left vertices and target_tau right vertices.
  2. Plant matched edges (l_i, r_i) for i in range(target_tau).
  3. Add random cross-edges (l_i, r_j) with i != j at probability extra_edge_prob.
  4. Permute vertex IDs, vertex order and edge order/orientation.
  5. Set k = target_tau (tightest SAT budget).
  6. Run prefilter; verify compute_tau == target_tau.
  7. Solve unconstrained to confirm tau; derive SAT/UNSAT twin pair.
  8. Run gate chain; certify on pass.
"""

import argparse
import copy
import json
import random
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from cspgen._cli_envelope import emit_json, emit_synthesis_error, parse_args_json_aware
from cspgen._paths import output_root
from generators._bipartite import (
    ensure_min_degree,
    match_degrees,
    max_sized_cover_edges,
    min_sized_cover_edges,
    neutralize,
    resolve_min_degree,
    sized_cover_graph,
    split_cover_graph,
)
from theories.bipartite_vertex_cover.prefilter import prefilter
from theories.bipartite_vertex_cover.solver import BipartiteVertexCoverTheory
from theories.bipartite_vertex_cover.spec_models import (
    CertifiedBipartiteVertexCoverSpec,
)
from theories.macro_dag_witness import count_min_vertex_covers
from verifiers.gates import run_gates

_THEORY = BipartiteVertexCoverTheory()
_MAX_COLLISION_RETRIES = 10_000


def _validate_seed(seed: int | None) -> None:
    if seed is None:
        return
    if isinstance(seed, bool):
        raise TypeError("seed must be an int or None, not bool")
    if not isinstance(seed, int):
        raise TypeError(f"seed must be an int or None, got {type(seed).__name__}")


def _validate_target_tau(tau: int) -> None:
    if isinstance(tau, bool):
        raise TypeError("target_tau must be an int, not bool")
    if not isinstance(tau, int):
        raise TypeError(f"target_tau must be an int, got {type(tau).__name__}")
    if tau < 1:
        raise ValueError(f"target_tau must be >= 1, got {tau}")


def _validate_max_retries(max_retries: int) -> None:
    if isinstance(max_retries, bool):
        raise TypeError("max_retries must be an int, not bool")
    if not isinstance(max_retries, int):
        raise TypeError(f"max_retries must be an int, got {type(max_retries).__name__}")
    if max_retries <= 0:
        raise ValueError(f"max_retries must be >= 1, got {max_retries}")


def _validate_unique_cover(unique_cover: bool) -> None:
    if not isinstance(unique_cover, bool):
        raise TypeError(f"unique_cover must be a bool, got {type(unique_cover).__name__}")


def _validate_slack_deficit_params(
    target_tau: int,
    slack: int,
    deficit: int,
    check_nontriviality: bool,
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
    if deficit > target_tau:
        raise ValueError(
            f"deficit ({deficit}) exceeds target_tau ({target_tau})"
        )
    if (slack > 0 or check_nontriviality) and target_tau < 2:
        raise ValueError(
            f"target_tau must be >= 2 when slack > 0 or check_nontriviality=True "
            f"(got target_tau={target_tau})"
        )
    if check_nontriviality and target_tau - deficit < (target_tau + 1) // 2:
        raise ValueError(
            f"target_tau={target_tau} with deficit={deficit} violates "
            f"maximal-matching lower bound k >= {(target_tau + 1) // 2}"
        )


def _sample_bipartite_graph(
    target_tau: int, extra_edge_prob: float, rng: random.Random, min_degree: int = 0
) -> tuple[list[str], list[list[str]]]:
    left = [f"v{i}" for i in range(target_tau)]
    right = [f"v{target_tau + i}" for i in range(target_tau)]
    edges = [[left[i], right[i]] for i in range(target_tau)]
    for i in range(target_tau):
        for j in range(target_tau):
            if i == j:
                continue
            if rng.random() < extra_edge_prob:
                edges.append([left[i], right[j]])
    vertices = left + right
    rng.shuffle(vertices)
    if min_degree:
        raw_edges = [(u, v) for u, v in edges]
        ensure_min_degree(left, right, raw_edges, min_degree, rng)
        edges = [list(e) for e in raw_edges]
    return _neutralize_legacy(vertices, edges, rng)


def _neutralize_legacy(
    vertices: list[str], edges: list[list[str]], rng: random.Random
) -> tuple[list[str], list[list[str]]]:
    # Do not disturb the legacy structural sampling stream on retries.
    presentation_rng = random.Random(0)
    presentation_rng.setstate(rng.getstate())
    vertices, edges, _ = neutralize(vertices, edges, presentation_rng)
    return vertices, edges


def _sample_unique_bipartite_graph(
    target_tau: int, extra_edge_prob: float, rng: random.Random, min_degree: int = 0,
    *, preserve_cover_ids: bool = False,
) -> tuple[list[str], list[list[str]]]:
    """Sample a bipartite graph with strict Hall surplus so C*=left is the unique MVC."""
    left = [f"v{i}" for i in range(target_tau)]
    right = [f"v{target_tau + i}" for i in range(target_tau + 1)]
    raw_edges: list[list[str]] = []
    for i in range(target_tau):
        raw_edges.append([left[i], right[i]])
        raw_edges.append([left[i], right[i + 1]])
        for j in range(target_tau + 1):
            if j in (i, i + 1):
                continue
            if rng.random() < extra_edge_prob:
                raw_edges.append([left[i], right[j]])
    if min_degree:
        pairs = [(u, v) for u, v in raw_edges]
        ensure_min_degree(left, right, pairs, min_degree, rng)
        raw_edges = [list(e) for e in pairs]
    edges = [
        [v, u] if rng.random() < 0.5 else [u, v]
        for u, v in raw_edges
    ]
    rng.shuffle(edges)
    vertices = left + right
    rng.shuffle(vertices)
    if preserve_cover_ids:
        return vertices, edges
    return _neutralize_legacy(vertices, edges, rng)


def _sample_split_cover_bipartite_graph(
    target_tau: int,
    slack: int,
    unique_cover: bool,
    rng: random.Random,
    min_degree: int = 0,
) -> tuple[list[str], list[list[str]]]:
    """Plant a mixed-side cover with room for slack and optional degree floor."""
    if target_tau < 2:
        raise ValueError("split-cover graph requires target_tau >= 2")
    nodes, edges, _ = split_cover_graph(
        target_tau, slack + 1, unique_cover, min_degree, rng
    )
    vertices, new_edges, _ = neutralize(nodes, edges, rng)
    return vertices, new_edges


def _populate_random_split_half(
    cover_side: list[str],
    indep_side: list[str],
    p_side: float,
    rng: random.Random,
) -> list[tuple[str, str]]:
    """Populate cover-to-independent edges ensuring every independent node has >= 1 neighbor."""
    edges: list[tuple[str, str]] = []
    existing: set[tuple[str, str]] = set()
    for j, v in enumerate(indep_side):
        u = cover_side[j] if j < len(cover_side) else rng.choice(cover_side)
        edges.append((u, v))
        existing.add((u, v))
    for u in cover_side:
        for v in indep_side:
            if (u, v) not in existing and rng.random() < p_side:
                edges.append((u, v))
                existing.add((u, v))
    return edges


def _sample_general_small_bipartite_graph(
    target_tau: int,
    slack: int,
    rng: random.Random,
) -> tuple[list[str], list[list[str]]]:
    """Sample diverse small bipartite graphs compatible with Gate 4 checks at tau >= 2."""
    if rng.random() < 0.65:
        a = rng.randint(1, target_tau - 1) if target_tau >= 2 else 1
        b = target_tau - a
        base_margin = max(1, slack + 1)
        margin_l = base_margin + rng.randint(0, 2)
        margin_r = base_margin + rng.randint(0, 2)
        cap = max(10, 2 * target_tau + 2 * base_margin)
        while 2 * target_tau + margin_l + margin_r > cap:
            if margin_l >= margin_r and margin_l > base_margin:
                margin_l -= 1
            elif margin_r > base_margin:
                margin_r -= 1
            else:
                break
        lc = [f"L1_{i}" for i in range(a)]
        rc = [f"R1_{i}" for i in range(b)]
        ri = [f"R2_{i}" for i in range(a + margin_r)]
        li = [f"L2_{i}" for i in range(b + margin_l)]
        p_side = rng.uniform(0.15, 0.65)
        raw_edges = _populate_random_split_half(
            lc, ri, p_side, rng
        ) + _populate_random_split_half(rc, li, p_side, rng)
        p_cc = rng.uniform(0.0, 0.80)
        for u in lc:
            for v in rc:
                if rng.random() < p_cc:
                    raw_edges.append((u, v))
        raw_nodes = lc + rc + ri + li
    else:
        n_left = rng.randint(target_tau + 1, target_tau + 2)
        n_right = rng.randint(target_tau + 1, target_tau + 2)
        left = [f"L{i}" for i in range(n_left)]
        right = [f"R{i}" for i in range(n_right)]
        p = rng.uniform(0.25, 0.70)
        raw_edges = [(u, v) for u in left for v in right if rng.random() < p]
        raw_nodes = left + right

    vertices, edges, _ = neutralize(raw_nodes, raw_edges, rng)
    return vertices, edges


def _validate_size_params(
    n_vertices: int | None,
    n_edges: int | None,
    target_tau: int,
    slack: int,
    deficit: int,
    min_degree: int,
    *,
    legacy_mode: bool,
) -> None:
    """Validate the optional exact graph size."""
    if n_vertices is None and n_edges is None:
        return
    if n_vertices is None or n_edges is None:
        raise ValueError("n_vertices and n_edges must be given together")
    for name, value in (("n_vertices", n_vertices), ("n_edges", n_edges)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if legacy_mode:
        raise ValueError(
            "n_vertices and n_edges cannot be combined with unique_cover, "
            "prefer_general_small or preserve_cover_ids"
        )
    if target_tau < 2:
        raise ValueError(f"target_tau must be >= 2 with n_vertices, got {target_tau}")
    if n_vertices < 2 * (target_tau + slack + 1):
        raise ValueError(
            f"n_vertices must be >= {2 * (target_tau + slack + 1)} for "
            f"target_tau={target_tau} and slack={slack}, got {n_vertices}"
        )
    bridges = min(deficit, target_tau // 2)
    min_edges = min_sized_cover_edges(
        target_tau, n_vertices, bridges=bridges, min_degree=min_degree
    )
    if n_edges < min_edges:
        raise ValueError(
            f"n_edges must be >= {min_edges} for target_tau={target_tau}, "
            f"n_vertices={n_vertices}, bridges={bridges} and min_degree={min_degree}, "
            f"got {n_edges}"
        )
    # The puzzle and the graph whose degrees it copies must both fit.
    max_edges = min(
        max_sized_cover_edges(
            target_tau, n_vertices,
            surplus=slack + 1, bridges=bridges, min_degree=min_degree,
        ),
        max(
            max_sized_cover_edges(
                tau, n_vertices, surplus=1, bridges=1, min_degree=min_degree
            )
            for tau in _reference_taus(n_vertices, min_degree)
        ),
    )
    if n_edges > max_edges:
        raise ValueError(
            f"n_edges must be <= {max_edges} for target_tau={target_tau}, slack={slack}, "
            f"n_vertices={n_vertices} and min_degree={min_degree}, got {n_edges}"
        )


def _reference_taus(n_vertices: int, min_degree: int) -> tuple[int, int]:
    """Return the two cover sizes a reference graph can have."""
    low, high = (
        min(n_vertices // 2 - 1, max(2 * min_degree + 2, n_vertices // 4 + extra))
        for extra in (0, 1)
    )
    return low, high


def _sample_sized_bipartite_graph(
    target_tau: int,
    slack: int,
    deficit: int,
    n_vertices: int,
    n_edges: int,
    min_degree: int,
    rng: random.Random,
) -> tuple[list[str], list[list[str]]] | None:
    """Sample a graph of exactly the requested size whose degrees do not reveal tau.

    The degree sequence is copied, as closely as possible, from a reference graph of
    the same size whose cover size is drawn without looking at target_tau.
    """
    bridges = min(deficit, target_tau // 2)
    graph = sized_cover_graph(
        target_tau, n_vertices, n_edges,
        surplus=slack + 1, bridges=bridges, min_degree=min_degree, rng=rng,
    )
    if graph is None:
        return None
    feasible_refs = [
        tau
        for tau in _reference_taus(n_vertices, min_degree)
        if min_sized_cover_edges(tau, n_vertices, bridges=1, min_degree=min_degree)
        <= n_edges
        <= max_sized_cover_edges(tau, n_vertices, surplus=1, bridges=1, min_degree=min_degree)
    ]
    if feasible_refs:
        reference_tau = feasible_refs[rng.randint(0, len(feasible_refs) - 1)]
        reference = sized_cover_graph(
            reference_tau, n_vertices, n_edges,
            surplus=1, bridges=1, min_degree=min_degree, rng=rng,
        )
        if reference is None:
            return None
        match_degrees(graph, reference.degrees(), min_degree, rng)
    vertices, edges, _ = neutralize(graph.nodes, graph.edges, rng)
    return vertices, edges


def _sample_candidate_graph(
    target_tau: int,
    unique_cover: bool,
    slack: int,
    check_nontriviality: bool,
    rng: random.Random,
    *,
    prefer_general_small: bool = False,
    min_degree: int = 0,
    preserve_cover_ids: bool = False,
) -> tuple[list[str], list[list[str]]]:
    """Dispatch graph sampling; degree-constrained paths plant a matching."""
    if prefer_general_small and not unique_cover and not min_degree:
        return _sample_general_small_bipartite_graph(target_tau, slack, rng)
    if slack > 0 or check_nontriviality:
        return _sample_split_cover_bipartite_graph(target_tau, slack, unique_cover, rng, min_degree)
    if unique_cover:
        return _sample_unique_bipartite_graph(
            target_tau, 0.25, rng, min_degree, preserve_cover_ids=preserve_cover_ids
        )
    return _sample_bipartite_graph(target_tau, 0.3, rng, min_degree)


def _certify(spec: dict, result_sat) -> dict:
    if not result_sat.sat:
        raise ValueError("_certify requires a SAT result")
    certified = copy.deepcopy(spec)
    if "target_tau" in certified:
        del certified["target_tau"]
    rec = result_sat.formal_record
    tau = rec["tau"]
    k = certified["k"]
    certified["tau"] = tau
    certified["Vertex_cover"] = copy.deepcopy(rec["Vertex_cover"])
    certified["Max_matching"] = copy.deepcopy(rec["Max_matching"])
    certified["sat_certificate"] = {
        "type": "vertex_cover",
        "cover": copy.deepcopy(rec["Vertex_cover"]),
        "proof": f"Koenig: |C|={tau}=tau(G)<={k}",
    }
    certified["unsat_certificate"] = None
    certified["sat"] = True
    certified["n"] = len(spec["vertices"])
    certified["solver_agreement"] = "NetworkX"
    return certified


def _certify_unsat(twin_spec: dict, result_unsat) -> dict:
    if result_unsat.sat:
        raise ValueError("_certify_unsat requires an UNSAT result")
    certified = copy.deepcopy(twin_spec)
    if "target_tau" in certified:
        del certified["target_tau"]
    rec = result_unsat.formal_record
    certified["tau"] = rec["tau"]
    certified["Vertex_cover"] = None
    certified["Max_matching"] = copy.deepcopy(rec["Max_matching"])
    certified["sat_certificate"] = None
    certified["unsat_certificate"] = copy.deepcopy(rec["unsat_certificate"])
    certified["sat"] = False
    certified["n"] = len(twin_spec["vertices"])
    certified["solver_agreement"] = "NetworkX"
    return certified


def _synthesize_core(
    target_tau: int,
    seed: int | None,
    max_retries: int,
    unique_cover: bool = False,
    slack: int = 0,
    deficit: int = 1,
    check_nontriviality: bool = False,
    *,
    prefer_general_small: bool = False,
    min_degree: int = 0,
    frontier: bool = False,
    preserve_cover_ids: bool = False,
    n_vertices: int | None = None,
    n_edges: int | None = None,
) -> tuple[dict, dict, object]:
    """
    Internal: find a valid SAT+UNSAT pair.

    Returns (certified_sat, twin_spec, result_unsat). Raises RuntimeError if no
    certifiable candidate is found within max_retries.
    """
    _validate_target_tau(target_tau)
    _validate_max_retries(max_retries)
    _validate_seed(seed)
    _validate_unique_cover(unique_cover)
    min_degree = resolve_min_degree(min_degree, frontier)
    if not isinstance(check_nontriviality, bool):
        raise TypeError("check_nontriviality must be a bool")
    check_nontriviality = check_nontriviality or frontier
    _validate_slack_deficit_params(target_tau, slack, deficit, check_nontriviality)
    required_tau = 2 * min_degree if slack > 0 or check_nontriviality else min_degree
    if target_tau < required_tau:
        raise ValueError(
            f"target_tau must be >= {required_tau} for min_degree={min_degree} "
            "and the requested cover mode"
        )

    _validate_size_params(
        n_vertices, n_edges, target_tau, slack, deficit, min_degree,
        legacy_mode=unique_cover or prefer_general_small or preserve_cover_ids,
    )

    rng = random.Random(seed)

    for _ in range(max_retries):
        if n_vertices is not None and n_edges is not None:
            sized = _sample_sized_bipartite_graph(
                target_tau, slack, deficit, n_vertices, n_edges, min_degree, rng
            )
            if sized is None:
                continue
            vertices, edges = sized
        else:
            vertices, edges = _sample_candidate_graph(
                target_tau,
                unique_cover,
                slack,
                check_nontriviality,
                rng,
                prefer_general_small=prefer_general_small,
                min_degree=min_degree,
                preserve_cover_ids=preserve_cover_ids,
            )

        candidate = {
            "theory": "bipartite_vertex_cover",
            "vertices": vertices,
            "edges": edges,
            "target_tau": target_tau,
        }

        if not prefilter(candidate):
            continue

        result_unconstrained = _THEORY.solve({**candidate, "k": len(candidate["vertices"])})  # type: ignore[arg-type]
        if not result_unconstrained.sat:
            continue

        tau: int = result_unconstrained.formal_record["tau"]
        if tau != target_tau or tau < 1 or tau - deficit < 0:
            continue

        sat_k = tau + slack
        sat_spec = {**candidate, "k": sat_k}
        if (slack > 0 or check_nontriviality) and not (
            sat_k < _THEORY.trivial_sat_bound(sat_spec)
        ):
            continue
        if check_nontriviality and (tau - deficit) < _THEORY.trivial_unsat_bound(sat_spec):
            continue
        if unique_cover and count_min_vertex_covers(sat_spec) != 1:
            continue

        result_sat = _THEORY.solve(sat_spec)
        if not result_sat.sat:
            continue

        twin = _THEORY.make_twin(sat_spec, deficit=deficit)
        result_unsat = _THEORY.solve(twin)
        if result_unsat.sat:
            continue

        if not run_gates(
            sat_spec,
            result_sat,
            result_unsat,
            check_nontriviality=check_nontriviality,
            twin_spec=twin,
        ).passed:
            continue

        certified = _certify(sat_spec, result_sat)
        CertifiedBipartiteVertexCoverSpec.model_validate(certified)
        return certified, twin, result_unsat

    raise RuntimeError(
        f"synthesize: no certifiable bipartite_vertex_cover spec found "
        f"within {max_retries} retries for target_tau={target_tau}"
    )


def synthesize(
    target_tau: int,
    seed: int | None = None,
    max_retries: int = 100,
    unique_cover: bool = False,
    slack: int = 0,
    deficit: int = 1,
    check_nontriviality: bool = False,
    *,
    prefer_general_small: bool = False,
    min_degree: int = 0,
    frontier: bool = False,
    preserve_cover_ids: bool = False,
    n_vertices: int | None = None,
    n_edges: int | None = None,
) -> dict:
    """Return a certified SAT spec with tau == target_tau.

    n_vertices and n_edges fix the graph size; see synthesize_pair.
    """
    certified, _twin, _result_unsat = _synthesize_core(
        target_tau,
        seed,
        max_retries,
        unique_cover=unique_cover,
        slack=slack,
        deficit=deficit,
        check_nontriviality=check_nontriviality,
        prefer_general_small=prefer_general_small,
        min_degree=min_degree,
        frontier=frontier,
        preserve_cover_ids=preserve_cover_ids,
        n_vertices=n_vertices,
        n_edges=n_edges,
    )
    return certified


def synthesize_pair(
    target_tau: int,
    seed: int | None = None,
    max_retries: int = 100,
    unique_cover: bool = False,
    slack: int = 0,
    deficit: int = 1,
    check_nontriviality: bool = False,
    *,
    prefer_general_small: bool = False,
    min_degree: int = 0,
    frontier: bool = False,
    preserve_cover_ids: bool = False,
    n_vertices: int | None = None,
    n_edges: int | None = None,
) -> tuple[dict, dict]:
    """Return (certified SAT dict, certified UNSAT dict).

    Without n_vertices and n_edges the graph size follows from target_tau and slack, so
    k / len(vertices) nearly decides the verdict. A caller that emits both twins should
    draw all three independently and pass them here.
    """
    sat_dict, twin, result_unsat = _synthesize_core(
        target_tau,
        seed,
        max_retries,
        unique_cover=unique_cover,
        slack=slack,
        deficit=deficit,
        check_nontriviality=check_nontriviality,
        prefer_general_small=prefer_general_small,
        min_degree=min_degree,
        frontier=frontier,
        preserve_cover_ids=preserve_cover_ids,
        n_vertices=n_vertices,
        n_edges=n_edges,
    )
    unsat_dict = _certify_unsat(twin, result_unsat)
    CertifiedBipartiteVertexCoverSpec.model_validate(unsat_dict)
    return sat_dict, unsat_dict


def _prepare_output_paths(stem: str, custom_output: str | None) -> tuple["Path", "Path"]:
    if custom_output is not None:
        if not custom_output.strip():
            raise ValueError("custom_output must be a non-empty path")
        sat_path = Path(custom_output)
        sat_path.parent.mkdir(parents=True, exist_ok=True)
        unsat_path = sat_path.with_name(sat_path.stem + "_unsat.json")
        return sat_path, unsat_path
    out_dir = output_root() / "generated" / "bipartite_vertex_cover"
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
    """Build CLI argument parser for bipartite_vertex_cover synthesis."""
    _ = cfg
    parser = argparse.ArgumentParser(
        description="Synthesize a certified bipartite_vertex_cover puzzle."
    )
    parser.add_argument(
        "--target-tau",
        type=int,
        default=None,
        dest="target_tau",
        help="Minimum vertex cover size tau. Default: 2 (frontier: at least 10).",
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
        default=100,
        dest="max_retries",
        help="Max candidate proposals (default: 100).",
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
    """CLI entry point for bipartite_vertex_cover synthesis."""
    args, json_mode, code = parse_args_json_aware(build_parser(), argv)
    if args is None:
        return code

    try:
        target_tau = args.target_tau
        if target_tau is None:
            degree = resolve_min_degree(args.min_degree, args.frontier)
            mixed = args.frontier or args.check_nontriviality
            target_tau = (
                max(10, 2 * degree + 2) if args.frontier
                else max(2, 2 * degree if mixed else degree)
            )
        sat_spec, unsat_spec = synthesize_pair(
            target_tau=target_tau,
            seed=args.seed,
            max_retries=args.max_retries,
            frontier=args.frontier,
            min_degree=args.min_degree,
            check_nontriviality=args.check_nontriviality,
        )
        stem = f"tau{target_tau}"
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
                "theory": "bipartite_vertex_cover",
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
