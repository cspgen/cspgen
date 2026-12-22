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
  4. Shuffle vertex names so the bipartition is not obvious from ordering.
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
    target_tau: int, extra_edge_prob: float, rng: random.Random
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
    return vertices, edges


def _sample_unique_bipartite_graph(
    target_tau: int, extra_edge_prob: float, rng: random.Random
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
    edges = [
        [v, u] if rng.random() < 0.5 else [u, v]
        for u, v in raw_edges
    ]
    rng.shuffle(edges)
    vertices = left + right
    rng.shuffle(vertices)
    return vertices, edges


def _populate_split_cover_half(
    cover_side: list[str],
    indep_side: list[str],
    unique_cover: bool,
    rng: random.Random,
) -> list[tuple[str, str]]:
    """Build matching/Hall-surplus backbone and sparse edges for one split-cover half."""
    edges: list[tuple[str, str]] = []
    existing: set[tuple[str, str]] = set()
    size = len(cover_side)
    for idx in range(size):
        edges.append((cover_side[idx], indep_side[idx]))
        existing.add((cover_side[idx], indep_side[idx]))
        if unique_cover:
            edges.append((cover_side[idx], indep_side[idx + 1]))
            existing.add((cover_side[idx], indep_side[idx + 1]))
    start_extra = size + 1 if unique_cover else size
    for j in range(start_extra, len(indep_side)):
        pair = (rng.choice(cover_side), indep_side[j])
        edges.append(pair)
        existing.add(pair)
    for u in cover_side:
        for v in indep_side:
            if (u, v) not in existing and rng.random() < 0.25:
                edges.append((u, v))
                existing.add((u, v))
    return edges


def _sample_split_cover_bipartite_graph(
    target_tau: int,
    slack: int,
    unique_cover: bool,
    rng: random.Random,
) -> tuple[list[str], list[list[str]]]:
    """Sample a split-cover bipartite graph with tau=target_tau and slack room.

    Guaranteed single-component connected when unique_cover=True (via the
    Hall-surplus path backbone); for unique_cover=False, rare disconnected
    draws are filtered by trivial_sat_bound / Gate 4a in _synthesize_core.
    """
    if target_tau < 2:
        raise ValueError(
            f"_sample_split_cover_bipartite_graph requires target_tau >= 2, got {target_tau}"
        )
    a = target_tau // 2
    b = target_tau - a
    margin = max(1, slack + 1)
    left_cover = [f"L1_{i}" for i in range(a)]
    right_cover = [f"R1_{i}" for i in range(b)]
    right_indep = [f"R2_{i}" for i in range(a + margin)]
    left_indep = [f"L2_{i}" for i in range(b + margin)]

    raw_edges = _populate_split_cover_half(
        left_cover, right_indep, unique_cover, rng
    ) + _populate_split_cover_half(
        right_cover, left_indep, unique_cover, rng
    )
    for idx in range(min(a, b)):
        raw_edges.append((left_cover[idx], right_cover[idx]))
    if b > a:
        raw_edges.append((left_cover[0], right_cover[a]))

    raw_nodes = left_cover + right_cover + right_indep + left_indep
    names = [f"v{i}" for i in range(len(raw_nodes))]
    rng.shuffle(names)
    mapping = dict(zip(raw_nodes, names, strict=True))
    edges = [
        [mapping[v], mapping[u]] if rng.random() < 0.5 else [mapping[u], mapping[v]]
        for u, v in raw_edges
    ]
    rng.shuffle(edges)
    vertices = list(names)
    rng.shuffle(vertices)
    return vertices, edges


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

    names = [f"v{i}" for i in range(len(raw_nodes))]
    rng.shuffle(names)
    mapping = dict(zip(raw_nodes, names, strict=True))
    edges = [
        [mapping[v], mapping[u]] if rng.random() < 0.5 else [mapping[u], mapping[v]]
        for u, v in raw_edges
    ]
    rng.shuffle(edges)
    vertices = list(names)
    rng.shuffle(vertices)
    return vertices, edges


def _sample_candidate_graph(
    target_tau: int,
    unique_cover: bool,
    slack: int,
    check_nontriviality: bool,
    rng: random.Random,
    *,
    prefer_general_small: bool = False,
) -> tuple[list[str], list[list[str]]]:
    """Dispatch graph sampling while preserving exact legacy RNG at defaults."""
    if prefer_general_small and not unique_cover:
        return _sample_general_small_bipartite_graph(target_tau, slack, rng)
    if slack > 0 or check_nontriviality:
        return _sample_split_cover_bipartite_graph(target_tau, slack, unique_cover, rng)
    if unique_cover:
        return _sample_unique_bipartite_graph(target_tau, 0.25, rng)
    return _sample_bipartite_graph(target_tau, 0.3, rng)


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
    _validate_slack_deficit_params(target_tau, slack, deficit, check_nontriviality)

    rng = random.Random(seed)

    for _ in range(max_retries):
        vertices, edges = _sample_candidate_graph(
            target_tau,
            unique_cover,
            slack,
            check_nontriviality,
            rng,
            prefer_general_small=prefer_general_small,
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
) -> dict:
    """Return a certified SAT spec with tau == target_tau."""
    certified, _twin, _result_unsat = _synthesize_core(
        target_tau,
        seed,
        max_retries,
        unique_cover=unique_cover,
        slack=slack,
        deficit=deficit,
        check_nontriviality=check_nontriviality,
        prefer_general_small=prefer_general_small,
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
) -> tuple[dict, dict]:
    """Return (certified SAT dict, certified UNSAT dict)."""
    sat_dict, twin, result_unsat = _synthesize_core(
        target_tau,
        seed,
        max_retries,
        unique_cover=unique_cover,
        slack=slack,
        deficit=deficit,
        check_nontriviality=check_nontriviality,
        prefer_general_small=prefer_general_small,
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
        default=2,
        dest="target_tau",
        help="Minimum vertex cover size tau. Default: 2.",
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
        sat_spec, unsat_spec = synthesize_pair(
            target_tau=args.target_tau,
            seed=args.seed,
            max_retries=args.max_retries,
        )
        stem = f"tau{args.target_tau}"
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
