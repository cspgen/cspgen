"""
Extended catalog for pair_exclusion theory.

Extends the basic catalog (graph6, tau, alcuin, L_min, N_paths) with:
  - solvable_at_tau: whether the puzzle is SAT at cap=tau
  - regime: "split" | "shuttle" | "unsolvable"
  - predicates.can_split: independent-set split classifier (L_min=3 iff True, proved)
  - predicates.is_k1k_star: K_{1,k} star (k>=3) deadlock classifier (Alcuin>tau iff True, confirmed n<=6)
  - witness: one BFS-shortest solution path at cap=tau (null if unsolvable at tau)
  - puzzle_grade: quality tier (S/A/B/REJECT), score, backtracking count, rejection reasons
  - unsat_twin: {capacity: tau-1, proof: "structural: capacity < tau(G)"} for solvable
    entries where tau>0; null when tau=0 (no UNSAT twin exists). Absent on unsolvable entries.

Does NOT require nauty, but uses it when available (geng on PATH) for n>=7.
Without geng: NetworkX enumerator is practical for n<=6 (n=7 takes ~47s, n>=8 impractical).
With geng: enumeration is instant for any n; n=8 (303 graphs) completes in ~10s.

Usage:
  python3 -m generators.pair_exclusion.build_annotated_catalog [n ...]
  (or: make catalog ARGS="4 5 6")
  defaults to n=4 5 6 if no arguments given.
  With nauty geng on PATH, n=7 (88 graphs) and n=8 (303 graphs) are also practical.

Output: catalogs/pair_exclusion/annotated_n{n}.json
"""

import argparse
import functools
import json
import os
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import networkx as nx

from generators.pair_exclusion.puzzle_grade import evaluate_puzzle_grade
from theories.pair_exclusion.prefilter import (
    _bfs_frontier_closure,
    classify_optimality,
    compute_tau,
    compute_tau_with_matching,
)
from theories.pair_exclusion.solver import PairExclusionTheory, bfs_one_path
from theories.pair_exclusion.solver_asp import HorizonExhaustedError, solve_asp
from theories.pair_exclusion.solver_nx import solve_nx

ESCORT = "E"
_LABELS = tuple("ABCDFGHJKLMNPQRSTUVWXYZ")
_theory = PairExclusionTheory()


# ---------------------------------------------------------------------------
# Graph enumeration
# ---------------------------------------------------------------------------

def _enum_noniso_bipartite(n):
    if shutil.which("geng") is not None:
        result = subprocess.run(["geng", "-b", "-q", str(n)], capture_output=True, check=True)
        graphs = []
        for line in result.stdout.splitlines():
            if line.strip():
                graphs.append(nx.from_graph6_bytes(line.strip()))
        return graphs
    # Fallback: NetworkX brute-force (tractable for n<=6; n=7 takes ~47s; n>=8 impractical)
    nodes = list(range(n))
    seen = []
    all_edges = list(combinations(nodes, 2))
    for r in range(len(all_edges) + 1):
        for edge_set in combinations(all_edges, r):
            G = nx.Graph()
            G.add_nodes_from(nodes)
            G.add_edges_from(edge_set)
            if not nx.is_bipartite(G):
                continue
            if not any(nx.is_isomorphic(G, s) for s in seen):
                seen.append(G)
    return seen


# ---------------------------------------------------------------------------
# Structural predicates
# ---------------------------------------------------------------------------

def _can_split(non_escort, predation, capacity):
    n = len(non_escort)
    if n <= capacity:
        return True
    pred_edges = {frozenset(p) for p in predation}
    for k in range(n - capacity, capacity + 1):
        for s1 in combinations(non_escort, k):
            s1_set = set(s1)
            s2_set = set(non_escort) - s1_set
            if any(frozenset([a, b]) in pred_edges for a, b in combinations(s1_set, 2)):
                continue
            if any(frozenset([a, b]) in pred_edges for a, b in combinations(s2_set, 2)):
                continue
            return True
    return False


def _is_star_k1k_ge3(G):
    """True iff G is K_1,k or K_1,k plus isolated vertices (k>=3, tau=1, max_degree>=3)."""
    return compute_tau(G) == 1 and max((d for _, d in G.degree()), default=0) >= 3


def _bank_ok(items, pred_edges):
    return not any(frozenset([a, b]) in pred_edges for a, b in combinations(items, 2))


def _has_4trip_plan_within_return_budget(non_escort, predation, capacity, max_return):  # noqa: C901  # Structural: inherent combinatorial DFS
    """True iff a valid 4-forward-trip plan exists with combined return cargo <= max_return.

    Checks only unguarded banks: left during forward trips, right during backward trips.
    Confirmed n=7,8: 0 mismatches at tau=2.
    """
    pred_edges = {frozenset(p) for p in predation}
    ne = list(non_escort)
    ne_set = set(ne)
    for s1_size in range(capacity + 1):
      for s1 in combinations(ne, s1_size):
        s1 = set(s1)
        if not _bank_ok(ne_set - s1, pred_edges): continue
        rem1 = ne_set - s1
        for r1_size in range(min(max_return, capacity) + 1):
          for r1 in combinations(sorted(s1), r1_size):
            r1 = set(r1)
            right_b1 = s1 - r1
            if not _bank_ok(right_b1, pred_edges): continue
            left_b1 = rem1 | r1
            for s2_size in range(min(capacity, len(left_b1)) + 1):
              for s2 in combinations(sorted(left_b1), s2_size):
                s2 = set(s2)
                if not _bank_ok(left_b1 - s2, pred_edges): continue
                right_f2 = right_b1 | s2
                remain_r = max_return - r1_size
                for r2_size in range(min(remain_r, capacity) + 1):
                  for r2 in combinations(sorted(right_f2), r2_size):
                    r2 = set(r2)
                    right_b2 = right_f2 - r2
                    if not _bank_ok(right_b2, pred_edges): continue
                    left_b2 = (left_b1 - s2) | r2
                    remain_r2 = remain_r - r2_size
                    for s3_size in range(min(capacity, len(left_b2)) + 1):
                      for s3 in combinations(sorted(left_b2), s3_size):
                        s3 = set(s3)
                        if not _bank_ok(left_b2 - s3, pred_edges): continue
                        right_f3 = right_b2 | s3
                        for r3_size in range(min(remain_r2, capacity) + 1):
                          for r3 in combinations(sorted(right_f3), r3_size):
                            r3 = set(r3)
                            right_b3 = right_f3 - r3
                            if not _bank_ok(right_b3, pred_edges): continue
                            left_b3 = (left_b2 - s3) | r3
                            if len(left_b3) <= capacity:
                                return True
    return False


def _is_tau2_k32_extension_deadlocked(predation):
    """True iff a tau=2 K_{3,2}-extension entry is unsolvable at cap=tau (Alcuin>tau).

    3-case rule (confirmed n=7,8):
      (1) k=3 and Pu>=1 and Pv>=1
      (2) k=4 and (Pu>=1 or Pv>=1)
      (3) k>=5
    Pure K_{4,2} (k=4, Pu=Pv=0) is solvable via 2-batch predator staging.
    """
    from collections import defaultdict
    adj = defaultdict(set)
    for pred_pair in predation:
        a, b = pred_pair[0], pred_pair[1]
        adj[a].add(b)
        adj[b].add(a)
    all_nodes = list(adj.keys())
    for i in range(len(all_nodes)):
        for j in range(i + 1, len(all_nodes)):
            shared = adj[all_nodes[i]] & adj[all_nodes[j]]
            k = len(shared)
            if k < 3:
                continue
            Pu = adj[all_nodes[i]] - shared
            Pv = adj[all_nodes[j]] - shared
            if k == 3 and Pu and Pv:
                return True
            if k == 4 and (Pu or Pv):
                return True
            if k >= 5:
                return True
    return False


def _has_5crossing_plan_with_second_return_budget(non_escort, predation, capacity, max_return):
    """True iff a valid 3-forward-trip (5-total-crossing) plan exists with B2 return cargo <= max_return.

    Checks unguarded banks only. B1 is always empty; return cargo only at B2.
    Confirmed n=7,8: 0 mismatches at tau=3.
    """
    pred_edges = {frozenset(p) for p in predation}
    ne = list(non_escort)
    ne_set = set(ne)
    for a1_size in range(capacity + 1):
      for a1 in combinations(ne, a1_size):
        a1 = set(a1)
        if not _bank_ok(ne_set - a1, pred_edges): continue
        if not _bank_ok(a1, pred_edges): continue
        rem = ne_set - a1
        for a2_size in range(capacity + 1):
          for a2 in combinations(sorted(rem), a2_size):
            a2 = set(a2)
            if not _bank_ok(rem - a2, pred_edges): continue
            right_f2 = a1 | a2
            for r_size in range(min(max_return, capacity) + 1):
              for r in combinations(sorted(right_f2), r_size):
                r = set(r)
                if not _bank_ok(right_f2 - r, pred_edges): continue
                a3 = (ne_set - a1 - a2) | r
                if len(a3) <= capacity:
                    return True
    return False


# ---------------------------------------------------------------------------
# Alcuin number
# ---------------------------------------------------------------------------

def _compute_alcuin(objects, predation, tau):
    """
    Return the minimum capacity at which the puzzle is SAT.
    Start from cap=max(tau,1) and increment until SAT or cap exceeds n-1.
    For pure K_1,k stars at tau=1, alcuin=2 (confirmed empirically).
    """
    n_non_escort = len(objects) - 1
    for cap in range(max(tau, 1), n_non_escort + 1):
        spec = {
            "theory": "pair_exclusion",
            "objects": objects,
            "escort": ESCORT,
            "start": {o: "L" for o in objects},
            "goal": {o: "R" for o in objects},
            "predation": predation,
            "capacity": cap,
        }
        result = _theory.solve(spec)
        if result.sat:
            return cap
    raise RuntimeError(
        f"_compute_alcuin: exhausted cap range {max(tau, 1)}..{n_non_escort}; "
        f"no SAT solution found for finite puzzle"
    )



# ---------------------------------------------------------------------------


def _unsolvability_certificate(entry, spec):
    """Build unsolvability_certificate proving the puzzle is UNSAT at cap=tau.

    Only populated for solvable_at_tau=False entries.  Distinct from
    optimality_certificate (which proves length-optimality for solvable entries)
    and unsat_twin (which proves cap=tau-1 is UNSAT by the Konig bound).

    This certificate proves the missing case: cap=tau itself is UNSAT.
    """
    if entry["solvable_at_tau"]:
        return None

    is_star = entry["predicates"]["is_k1k_star"]

    if is_star:
        # K_{1,k} star (k>=3), tau=1, cap=1: Star Deadlock theorem.
        # The hub object cannot be left unescorted with any leaf on the far bank
        # without violating predation.  Any round-trip that moves a leaf strands
        # the hub, creating a permanent deadlock at cap=1.  Alcuin=2 for all
        # such stars (confirmed n<=6).
        return {
            "type": "structural",
            "theorem": "Star_Deadlock",
            "preconditions": {
                "is_k1k_star": True,
                "tau": entry["tau"],
                "capacity": entry["capacity"],
            },
            "claim": (
                "K_{1,k} (k>=3) at cap=tau=1: alcuin=2 "
                "(Csorba, Hurkens & Woeginger 2008 [R1])"
            ),
        }

    # Fallback for future unclassified unsolvable entries.
    # BFS frontier closes without reaching goal; every reachable state is listed.
    sizes = _bfs_frontier_closure(spec)
    return {
        "type": "bfs_frontier",
        "status": "UNSAT",
        "frontier_sizes": sizes,
        "frontier_store": None,
        "claim": f"BFS frontier closed without reaching goal; UNSAT at cap={entry['capacity']}",
    }


# ---------------------------------------------------------------------------
# Puzzle quality grading
# ---------------------------------------------------------------------------


# evaluate_puzzle_grade is imported from generators.pair_exclusion.puzzle_grade above.
# It is called directly from _build_entry(); no local definition needed here.


# ---------------------------------------------------------------------------
# Entry builder
# ---------------------------------------------------------------------------

def _build_entry(G, mapping, n_cargo, cross_check=False, cross_check_asp=False):
    non_escort = [mapping[i] for i in range(n_cargo)]
    predation = [[mapping[u], mapping[v]] for u, v in G.edges()]
    objects = [ESCORT] + non_escort
    tau, _raw_matching = compute_tau_with_matching(G)
    _tau_matching = [[mapping[u], mapping[v]] for u, v in _raw_matching]
    cap = max(tau, 1)

    spec = {
        "theory": "pair_exclusion",
        "objects": objects,
        "escort": ESCORT,
        "start": {o: "L" for o in objects},
        "goal": {o: "R" for o in objects},
        "predation": predation,
        "capacity": cap,
    }
    result = _theory.solve(spec)
    solvable_at_tau = result.sat

    edges_sorted = sorted(tuple(sorted(e)) for e in predation)
    split = _can_split(non_escort, predation, cap)
    star = _is_star_k1k_ge3(G)
    slack_4cross = max(0, 4 * cap - n_cargo)
    slack_5cross = max(0, 3 * cap - n_cargo)
    ordered_4cross = _has_4trip_plan_within_return_budget(non_escort, predation, cap, slack_4cross)
    k32_deadlocked = _is_tau2_k32_extension_deadlocked(predation) if tau == 2 else False
    cross_5 = _has_5crossing_plan_with_second_return_budget(non_escort, predation, cap, slack_5cross)

    graph6 = nx.to_graph6_bytes(G).decode().strip().replace(">>graph6<<", "").strip()

    if solvable_at_tau:
        L_min = result.formal_record["L_min"]
        N_paths = result.formal_record["N_paths"]
        regime = "split" if split else "shuttle"
        raw_path = bfs_one_path(spec)
        witness = (
            [{"step": i + 1, **m} for i, m in enumerate(raw_path)]
            if raw_path else None
        )
        alcuin = cap  # SAT at cap=tau, so Alcuin=tau (or 1 if tau=0)
    else:
        L_min = None
        N_paths = None
        regime = "unsolvable"
        witness = None
        alcuin = _compute_alcuin(objects, predation, tau)

    entry = {
        "graph6": graph6,
        "n": n_cargo,
        "N": n_cargo + 1,
        "tau": tau,
        "capacity": cap,
        "alcuin": alcuin,
        "solvable_at_tau": solvable_at_tau,
        "L_min": L_min,
        "N_paths": N_paths,
        "regime": regime,
        "predicates": {
            "can_split": split,
            "is_k1k_star": star,
            "can_ordered_4cross": ordered_4cross,
            "is_k32_deadlocked": k32_deadlocked,
            "can_5cross": cross_5,
        },
        "objects": objects,
        "predation": edges_sorted,
        "witness": witness,
    }
    entry["optimality_certificate"] = classify_optimality(
        tau=entry["tau"],
        L_min=entry["L_min"],
        regime=entry["regime"],
        predation=entry["predation"],
        split=entry["predicates"]["can_split"],
        n_cargo=n_cargo,
        spec=spec,
    ) if entry["solvable_at_tau"] else None
    entry["unsolvability_certificate"] = _unsolvability_certificate(entry, spec)
    entry["puzzle_grade"] = evaluate_puzzle_grade(entry)

    if solvable_at_tau:
        entry["theory"] = "pair_exclusion"
        entry["escort"] = ESCORT
        entry["start"] = {o: "L" for o in objects}
        entry["goal"] = {o: "R" for o in objects}
        entry["sat_certificate"] = "SAT"
        entry["sat"] = True
        if tau > 0:
            pairs_str = ", ".join(f"({u},{v})" for u, v in _tau_matching)
            entry["unsat_certificate"] = {
                "type": "structural",
                "theorem": "Koenig",
                "capacity": tau - 1,
                "tau": tau,
                "matching": _tau_matching,
                "proof": "maximum matching of size tau(G); cap < tau(G) is structurally UNSAT",
                "argument": (
                    f"The predation graph has a maximum matching of size {tau}: {pairs_str}. "
                    f"These {tau} pair(s) share no objects. At capacity {tau - 1}, the escort "
                    f"can accompany at most {tau - 1} non-escort object(s) per crossing, "
                    f"so at least one predation pair is always unsupervised on a bank. "
                    f"No valid crossing sequence exists."
                ),
            }
        else:
            entry["unsat_certificate"] = None
        entry["unsat_twin"] = (
            {"capacity": tau - 1, "proof": "structural: capacity < tau(G)"}
            if tau > 0 else None
        )

    # Cross-solver agreement check: NetworkX state-graph vs primary Z3+BFS.
    # Only runs when --cross-check is set.  Hard-fail on any disagreement.
    if cross_check:
        _nx = solve_nx(spec)
        if _nx.sat != solvable_at_tau:
            raise RuntimeError(
                f"Solver disagreement (SAT): primary={solvable_at_tau} nx={_nx.sat}"
                f"  graph={graph6} n={n_cargo} tau={tau}"
            )
        if solvable_at_tau:
            if _nx.formal_record["L_min"] != L_min:
                raise RuntimeError(
                    f"Solver disagreement (L_min): primary={L_min} nx={_nx.formal_record['L_min']}"
                    f"  graph={graph6} n={n_cargo} tau={tau}"
                )
            if _nx.formal_record["N_paths"] != N_paths:
                raise RuntimeError(
                    f"Solver disagreement (N_paths): primary={N_paths} nx={_nx.formal_record['N_paths']}"
                    f"  graph={graph6} n={n_cargo} tau={tau}"
                )
        entry["solver_agreement"] = "Z3+BFS x NetworkX"
    else:
        entry["solver_agreement"] = "Z3+BFS"

    if cross_check_asp:
        if solvable_at_tau:
            try:
                _asp = solve_asp(spec)
            except HorizonExhaustedError as exc:
                raise RuntimeError(
                    f"Solver disagreement (SAT): primary=True asp=horizon-exhausted"
                    f"  graph={graph6} n={n_cargo} tau={tau}"
                ) from exc
            except RuntimeError as asp_err:
                raise RuntimeError(
                    f"ASP infrastructure error: {asp_err}"
                    f"  graph={graph6} n={n_cargo} tau={tau}"
                ) from asp_err
            if _asp["L_min"] != L_min:
                raise RuntimeError(
                    f"Solver disagreement (L_min): primary={L_min} asp={_asp['L_min']}"
                    f"  graph={graph6} n={n_cargo} tau={tau}"
                )
            if _asp["N_paths"] != N_paths:
                raise RuntimeError(
                    f"Solver disagreement (N_paths): primary={N_paths} asp={_asp['N_paths']}"
                    f"  graph={graph6} n={n_cargo} tau={tau}"
                )
            entry["solver_agreement"] += " x ASP"
        else:
            _asp_result = None
            _asp_conclusive = True
            try:
                _asp_result = solve_asp(spec)
            except HorizonExhaustedError:
                _asp_conclusive = False
            except RuntimeError as asp_err:
                raise RuntimeError(
                    f"ASP solver error on UNSAT instance: {asp_err}"
                    f"  graph={graph6} n={n_cargo} tau={tau}"
                ) from asp_err
            if _asp_result is not None:
                raise RuntimeError(
                    f"Solver disagreement (SAT): primary=False asp=True (L_min={_asp_result['L_min']})"
                    f"  graph={graph6} n={n_cargo} tau={tau}"
                )
            entry["solver_agreement"] += " x ASP" if _asp_conclusive else " x ASP(inconclusive)"

    return entry


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def build(n, cross_check=False, cross_check_asp=False, workers=None):
    import time
    if isinstance(n, bool) or not isinstance(n, int) or not (1 <= n <= len(_LABELS)):
        raise ValueError(f"n must be 1..{len(_LABELS)}, got {n!r}")
    if workers is not None and (isinstance(workers, bool) or not isinstance(workers, int) or workers < 1):
        raise ValueError(f"workers must be >= 1, got {workers!r}")
    print(f"n={n}: enumerating...", end=" ", flush=True)
    t0 = time.time()
    graphs = _enum_noniso_bipartite(n)
    mapping = {i: _LABELS[i] for i in range(n)}

    n_workers = 1 if (workers == 1 or len(graphs) < 50) else (workers or os.cpu_count() or 1)
    label = f"{n_workers} worker{'s' if n_workers > 1 else ''}"
    print(f"{len(graphs)} graphs ({time.time()-t0:.1f}s). Solving ({label})...", end=" ", flush=True)

    worker_fn = functools.partial(
        _build_entry, mapping=mapping, n_cargo=n,
        cross_check=cross_check, cross_check_asp=cross_check_asp,
    )
    if n_workers == 1:
        entries = [worker_fn(G) for G in graphs]
    else:
        chunksize = max(1, len(graphs) // (n_workers * 4))
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            entries = list(ex.map(worker_fn, graphs, chunksize=chunksize))

    entries.sort(key=lambda e: (len(e["predation"]), e["predation"]))

    stem = "annotated_n"
    out_path = Path(__file__).parent.parent.parent / "catalogs" / "pair_exclusion" / f"{stem}{n}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(entries, indent=2))
    elapsed = time.time() - t0

    regimes = {r: sum(1 for e in entries if e["regime"] == r) for r in ("split", "shuttle", "unsolvable")}
    print(f"done ({elapsed:.1f}s). split={regimes['split']} shuttle={regimes['shuttle']} unsolvable={regimes['unsolvable']}")
    print(f"  -> {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Build annotated pair_exclusion catalog for n=4..6."
    )
    parser.add_argument(
        "n", nargs="*", type=int,
        help="Predation-graph sizes to build (default: 4 5 6).",
    )
    parser.add_argument(
        "--cross-check", action="store_true",
        help=(
            "Run independent NetworkX state-graph solver and hard-fail if it disagrees "
            "with the primary Z3+BFS solver on SAT, L_min, or N_paths.  "
            "Recommended on first build of any new n; omit for routine rebuilds."
        ),
    )
    parser.add_argument(
        "--cross-check-asp", action="store_true",
        help=(
            "Run independent Clingo/ASP solver and hard-fail if it disagrees "
            "with the primary Z3+BFS solver on SAT, L_min, or N_paths.  "
            "Can be combined with --cross-check to run both independent solvers."
        ),
    )
    parser.add_argument(
        "--workers", type=int, default=None,
        metavar="N",
        help="Number of parallel worker processes (default: os.cpu_count()). "
             "Use --workers 1 to force sequential execution.",
    )
    args = parser.parse_args()
    ns = args.n if args.n else [4, 5, 6]
    for n in ns:
        build(n, cross_check=args.cross_check,
              cross_check_asp=args.cross_check_asp, workers=args.workers)
