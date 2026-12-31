"""
Reverse-calibration synthesis and certification pipeline for pair_exclusion puzzles.

Dispatches across a 5-tier strategy hierarchy:
  1. Multiprocessing seed-racing pool (n > 11, no tighten/prune).
  2. Single-shot 8-vector evaluation (--from-vector, tau=3 only).
  3. Pre-computed catalog lookup and certification (n <= 10).
  4. Exhaustive 8-vector Venn decomposition search (--vector-sample, tau=3 only).
  5. Planted K_{tau,k}-seeded random bipartite sampling with structural pre-filters.

Post-processing pipeline (applied after a candidate is found):
  --tighten: Greedily add predation edges preserving L_min, tau, and bipartiteness
             to minimize N_paths. Most effective at tau=2; at tau>=3 the densest
             admissible graph often has more paths than sparser variants -- use
             --npaths targeting instead.
  --prune:   Greedily remove edges while preserving the N_paths tier reached by
             tightening, producing the sparsest equivalent puzzle. Use with
             --tighten for the full tighten-then-prune workflow.

Guarantees:
  - Exact tau(G) hit rate via K_{tau,k} planted construction or catalog certification.
  - Polynomial pre-filters (can_split, is_alcuin_deadlocked) prune impossible
    instances before invoking SAT/UNSAT solvers.
  - All returned specifications are certified by Z3 + BFS with Koenig twin
    certificates.

Primary interface: synthesize().
"""

import argparse
import contextlib
import copy
import io
import itertools
import json
import math
import operator
import random
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from itertools import combinations
from pathlib import Path
from typing import Any, NamedTuple

import networkx as nx

from cspgen._cli_envelope import (
    emit_json,
    emit_synthesis_error,
    make_error_envelope,
    parse_args_json_aware,
)
from cspgen._paths import (
    _is_existing_file,
    output_root,
    resolve_pair_exclusion_catalog,
)
from generators.pair_exclusion.puzzle_grade import grade_certified_spec
from theories.pair_exclusion.prefilter import (
    build_predation_graph,
    can_split,
    classify_optimality,
    compute_tau,
    compute_tau_with_matching,
    is_alcuin_deadlocked,
    min_split_capacity,
)
from theories.pair_exclusion.solver import PairExclusionTheory, _bfs_solve, bfs_one_path
from theories.pair_exclusion.spec_models import (
    CertifiedPuzzleSpec,
    PairExclusionSemantics,
)
from verifiers.gates import run_gates

TARGET_FIELDS = ("target_tau", "target_L_min", "target_N_paths")
# Under varied_degrees=True: graphs compared per candidate, and random changes tried on each.
_VARIED_COVER_DRAWS = 4
_VARIED_COVER_STEPS = 400


def _in_range(value, target) -> bool:
    """target is an int (exact) or [lo, hi] (inclusive range)."""
    if isinstance(target, (list, tuple)):
        lo, hi = target
        return lo <= value <= hi
    return value == target


def _sample_predation_planted(non_escort: list, tau: int, rng: random.Random) -> list:
    """
    K_{tau,k}-seeded predation graph: guaranteed tau(G) = tau by construction.

    Lower bound: plant a matching hub[i]--satellite[i] for i in range(tau).
                 Koenig: tau(G) >= matching number >= tau.
    Upper bound: every edge is hub-incident; the tau hubs form a vertex cover.
                 tau(G) <= tau.

    Random additional hub-satellite edges (p drawn fresh each call) cannot
    violate either bound, so tau(G) = tau exactly regardless of density.
    """
    if len(non_escort) < 2 * tau:
        return []
    shuffled = non_escort[:]
    rng.shuffle(shuffled)
    hubs = shuffled[:tau]
    satellites = shuffled[tau:]
    existing = {(hubs[i], satellites[i]) for i in range(tau)}
    p = rng.random()
    for h in hubs:
        for s in satellites:
            if (h, s) not in existing and rng.random() < p:
                existing.add((h, s))
    return [list(e) for e in sorted(existing)]


def _build_tau3_venn_graph(k3, s12, s23, s13, p1, p2, p3, iso):
    """Canonical tau=3 bipartite graph for the given 8-vector (Venn decomposition).

    Returns (objects, edges, non_escort) where:
      objects    = ["E","h1","h2","h3"] + sats
      edges      = [[hub, sat], ...]
      non_escort = ["h1","h2","h3"] + sats

    Self-contained canonical tau=3 Venn-decomposition bipartite graph builder.
    """
    sats = []
    edges = []

    def add(count, hubs):
        for _ in range(count):
            s = f"s{len(sats)}"
            sats.append(s)
            for h in hubs:
                edges.append([h, s])

    add(k3,  ["h1", "h2", "h3"])
    add(s12, ["h1", "h2"])
    add(s23, ["h2", "h3"])
    add(s13, ["h1", "h3"])
    add(p1,  ["h1"])
    add(p2,  ["h2"])
    add(p3,  ["h3"])
    add(iso, [])

    non_escort = ["h1", "h2", "h3"] + sats
    return ["E"] + non_escort, edges, non_escort


def _iter_venn_compositions(n_sat):
    """Generate all (k3,s12,s23,s13,p1,p2,p3,iso) weak compositions of n_sat.

    Yields all 8-vectors whose components sum to n_sat.
    """
    for k3 in range(n_sat + 1):
        for s12 in range(n_sat - k3 + 1):
            for s23 in range(n_sat - k3 - s12 + 1):
                for s13 in range(n_sat - k3 - s12 - s23 + 1):
                    for p1 in range(n_sat - k3 - s12 - s23 - s13 + 1):
                        for p2 in range(n_sat - k3 - s12 - s23 - s13 - p1 + 1):
                            for p3 in range(n_sat - k3 - s12 - s23 - s13 - p1 - p2 + 1):
                                iso = (n_sat - k3 - s12 - s23 - s13
                                       - p1 - p2 - p3)
                                yield (k3, s12, s23, s13, p1, p2, p3, iso)


def _sample_predation_split_cover(
    non_escort: list[str],
    target_tau: int,
    slack: int,
    rng: random.Random,
) -> list[list[str]] | None:
    """Sample a connected Split-Cover bipartite predation graph with slack window >= slack.

    Partitions non_escort = (L1 u L2) u (R1 u R2) with |L1|=a, |R1|=b (a+b=tau),
    |L2|=b+m_L, |R2|=a+m_R, m_L + m_R >= 2 * slack + 1 with m_L, m_R >= slack,
    Hall-surplus edges inside L1 x R2 and R1 x L2, and greedy-trap bridges L1--R1
    so U_triv = min(B + 1, C_split(G)) >= tau + slack + 1 and
    L_triv = max(1, greedy_matching) stays bounded below tau when tau >= 2.
    """
    n = len(non_escort)
    min_m = slack + 1
    rem = n - 2 * target_tau
    if target_tau < 2 or rem < 2 * slack + 1:
        return None
    a = target_tau // 2
    b = target_tau - a
    if rem >= 2 * min_m:
        m_L = rng.randint(min_m, rem - min_m)
    else:
        m_L = rng.choice((slack, slack + 1))
    verts = list(non_escort)
    rng.shuffle(verts)
    L1 = verts[:a]
    R1 = verts[a:a + b]
    L2 = verts[a + b:a + b + b + m_L]
    R2 = verts[a + b + b + m_L:]
    edges: list[list[str]] = []
    seen: set[frozenset[str]] = set()

    def _add(u: str, v: str) -> None:
        key = frozenset((u, v))
        if key not in seen:
            seen.add(key)
            edges.append([u, v])

    for i, u in enumerate(L1):
        _add(u, R2[i])
        _add(u, R2[(i + 1) % len(R2)])
    for j in range(a, len(R2)):
        _add(rng.choice(L1), R2[j])
    for i, v in enumerate(R1):
        _add(v, L2[i])
        _add(v, L2[(i + 1) % len(L2)])
    for j in range(b, len(L2)):
        _add(rng.choice(R1), L2[j])
    for i in range(a):
        _add(L1[i], R1[i])
    for i in range(a, b):
        _add(L1[0], R1[i])
    p_extra = rng.uniform(0.0, 0.25)
    for u in L1:
        for v in R2:
            if rng.random() < p_extra:
                _add(u, v)
    for v in R1:
        for u in L2:
            if rng.random() < p_extra:
                _add(v, u)
    return edges


class _ConflictCounts(NamedTuple):
    """Counts that a reader can take from the list of conflicts of a puzzle."""

    degrees: list[int]  # Conflicts of each non-escort object, most first.
    busy_pairs: int  # Conflicts between two objects that have three or more each.
    leaf_partners: int  # Objects in conflict with an object that has no other conflict.


def _count_conflicts(linked: dict[str, set[str]]) -> _ConflictCounts:
    busy = {v for v, others in linked.items() if len(others) > 2}
    return _ConflictCounts(
        sorted(map(len, linked.values()), reverse=True),
        sum(len(linked[v] & busy) for v in busy) // 2,
        len({next(iter(others)) for others in linked.values() if len(others) == 1}),
    )


def _varied_conflict_target(n: int, rng: random.Random) -> _ConflictCounts:
    """Draw the counts that a graph with n non-escort objects should have, without using tau.

    Few graphs with tau 4 pass Gate 4 at a deficit of 2: with 13 non-escort objects there
    are about 180. Their cover is two hubs on each side, no other object has more than two
    conflicts, and at least two conflicts join two hubs. So every tau aims at counts that
    such a graph can have. Half the degrees also fit tau 5 and 6 exactly. The other half
    belong to a random graph of this kind, which keeps the puzzles diverse. tau 3 can only
    come close, because its cover of three objects holds every conflict.

    Graphs with equal degrees but another tau must differ in their busy pairs: the four
    hubs cover everything at tau 4, but miss at least one conflict at tau 5 and two at
    tau 6, and with equal degrees each missed conflict adds a busy pair. Drawing the busy
    pairs separately spreads this difference over both counts.
    """
    if n < 11 or rng.random() < 0.5:
        # The three busiest objects hold all conflicts but one. The four busiest hold two
        # more than all, the only value that both tau 4 and tau 6 can reach.
        n_edges = n + rng.randint(1, 4)
        first = n // 2 + rng.randint(0, 1)
        rest = n_edges - 1 - first
        most = max(3, rest // 2)
        # With tau 6 the second busiest object rarely has n // 2 conflicts or more.
        third = rng.randint(min(most, max(3, rest - n // 2 + 1)), most)
        hubs = [first, max(1, rest - third), third, 3]
        n_shared = min(n_edges - n + 2, n - 4)
    else:
        while True:
            # On each side, n_both satellites conflict with both opposite hubs and the
            # others with one of them. Every hub has a satellite of its own.
            n_left = rng.randint((n - 1) // 2 - 1, n - (n - 1) // 2 + 1)
            hubs = [1, 1, 1, 1]
            n_shared = 0
            for hub, n_satellites in ((0, n - n_left - 2), (2, n_left - 2)):
                low, high = sorted(rng.randint(0, n_satellites - 2) for _ in range(2))
                n_both = n_satellites - 2 - high
                hubs[hub] += low + 1 + n_both
                hubs[hub + 1] += high - low + 1 + n_both
                n_shared += n_both
            n_bridges = rng.randint(2, 4)
            for i in range(n_bridges - 2):
                hubs[i] += 1
                hubs[i + 2] += 1
            # Conflicts that the three busiest objects do not hold.
            left_over = n - 4 + n_shared + n_bridges - sum(sorted(hubs)[1:])
            if n_shared >= 3 and 0 <= left_over <= 3:
                break
    degrees = sorted([*hubs, *[2] * n_shared, *[1] * (n - 4 - n_shared)], reverse=True)
    return _ConflictCounts(degrees, rng.randint(2, 4), rng.randint(3, 5))


def _sample_varied_cover(
    non_escort: list[str],
    target_tau: int,
    slack: int,
    target: _ConflictCounts,
    rng: random.Random,
) -> tuple[int, list[list[str]]] | None:
    """Sample a connected bipartite graph with tau(G) = target_tau and about the given counts.

    Unlike _sample_predation_split_cover, the cover may sit on either side in any split.
    Every edge has an end in the cover and each cover object keeps a partner of its own, so
    tau is exact. Both sides hold at least target_tau + slack objects, as Gate 4 needs.
    Simulated annealing adds and removes the other edges. Returns the graph and its distance
    to the target, which is 0 when every count fits.
    """
    n = len(non_escort)
    capacity = target_tau + slack
    if target_tau < 2 or n < 2 * capacity + 1:
        return None
    # Nearly equal sides leave room for every capacity, so they say little about it.
    min_side = max(capacity, (n - 1) // 2 - 1)
    n_left = rng.randint(min_side, n - min_side)
    # A side without cover objects leaves no neighbours for the other side's satellites.
    splits = list(range(1, target_tau))
    if n_left == target_tau:
        splits.append(target_tau)
    if n - n_left == target_tau:
        splits.append(0)
    a = rng.choice(splits)
    b = target_tau - a
    verts = list(non_escort)
    rng.shuffle(verts)
    left, right = verts[:n_left], verts[n_left:]
    cover = {*left[:a], *right[:b]}
    partners = [*zip(left[:a], right[b:], strict=False), *zip(left[a:], right[:b], strict=False)]
    optional = [
        (u, v) for u in left for v in right
        if (u in cover or v in cover) and (u, v) not in partners
    ]

    # Start from a random spanning tree that contains the partner edges.
    linked: dict[str, set[str]] = {v: set() for v in verts}
    component = {v: v for v in verts}
    for u, v in [*partners, *rng.sample(optional, len(optional))]:
        old, new = component[u], component[v]
        if old != new:
            linked[u].add(v)
            linked[v].add(u)
            component = {w: new if part == old else part for w, part in component.items()}

    # Comparing running totals keeps the share of the busiest objects close to the target.
    target_totals = list(itertools.accumulate(target.degrees))

    def distance() -> int:
        counts = _count_conflicts(linked)
        totals = itertools.accumulate(counts.degrees)
        return (
            sum(map(abs, map(operator.sub, totals, target_totals)))
            + 3 * abs(counts.busy_pairs - target.busy_pairs)
            + 2 * abs(counts.leaf_partners - target.leaf_partners)
        )

    def flip(edges: set[tuple[str, str]]) -> None:
        for u, v in edges:
            linked[u] ^= {v}
            linked[v] ^= {u}

    def is_connected() -> bool:
        reached, frontier = {verts[0]}, [verts[0]]
        while frontier:
            new = linked[frontier.pop()] - reached
            reached |= new
            frontier.extend(new)
        return len(reached) == n

    def edge_list() -> list[tuple[str, str]]:
        return [(u, v) for u in left for v in right if v in linked[u]]

    # Stopping early half the time reaches more different graphs.
    close_enough = rng.choice((0, 3))
    current = distance()
    best = current, edge_list()
    for step in range(_VARIED_COVER_STEPS):
        if best[0] <= close_enough:
            break
        temperature = 3 * (1 - step / _VARIED_COVER_STEPS) + 0.05
        change = {rng.choice(optional) for _ in range(rng.randint(1, 2))}
        flip(change)
        proposed = distance()
        accept = proposed <= current or rng.random() < math.exp((current - proposed) / temperature)
        if not accept or not is_connected():
            flip(change)
            continue
        current = proposed
        if current < best[0]:
            best = current, edge_list()

    # Neither the order nor the first name of a conflict may point to the cover.
    edges = [[u, v] if rng.random() < 0.5 else [v, u] for u, v in best[1]]
    rng.shuffle(edges)
    return best[0], edges


def _greedy_cover_size(edges: list[list[str]]) -> int:
    """Size of the cover found by repeatedly taking an object with the most open conflicts."""
    size = 0
    while edges:
        degrees = Counter(v for edge in edges for v in edge)
        top = min(degrees, key=lambda v: (-degrees[v], v))
        edges = [edge for edge in edges if top not in edge]
        size += 1
    return size


def _pick_varied_cover(
    non_escort: list[str],
    target_tau: int,
    slack: int,
    rng: random.Random,
    is_admissible: Callable[[list[list[str]]], bool],
) -> list[list[str]] | None:
    """Return the admissible sampled graph that is closest to random target counts.

    The number of conflicts, and how they spread over the objects, normally grows with
    tau. The target does not depend on tau, so these counts say little about it. Graphs
    that a max-degree greedy cover solves are marked down.
    """
    target = _varied_conflict_target(len(non_escort), rng)
    best: list[list[str]] | None = None
    best_score = math.inf
    for _ in range(_VARIED_COVER_DRAWS):
        sample = _sample_varied_cover(non_escort, target_tau, slack, target, rng)
        if sample is None:
            return None
        score, edges = sample
        if score < best_score and _greedy_cover_size(edges) == target_tau:
            score += 4
        if score < best_score and is_admissible(edges):
            best, best_score = edges, score
        if best_score == 0:
            break
    return best


def _count_backtracking_steps(raw_path: list[dict] | None) -> int:
    """Count return crossings (R->L) carrying at least one non-escort item."""
    if not raw_path:
        return 0
    return sum(1 for step in raw_path if step["dir"] == "R->L" and len(step["cargo"]) > 0)


def _compute_alcuin_and_solvability(
    spec: dict,
    tau: int,
    theory: PairExclusionTheory | None,
) -> tuple[int, bool]:
    """Return exact (alcuin, solvable_at_tau) for a certified SAT spec."""
    if tau == 0:
        return 1, True
    min_cap = max(tau, 1)
    cap = spec["capacity"]
    start_banks = set(spec["start"].values())
    goal_banks = set(spec["goal"].values())
    is_standard = (start_banks == {"L"} and goal_banks == {"R"}) or (
        start_banks == {"R"} and goal_banks == {"L"}
    )
    if is_standard and cap <= min_cap:
        return min_cap, True
    solver = theory or PairExclusionTheory()
    start_cap = min_cap if is_standard else 1
    for test_cap in range(start_cap, cap):
        if is_standard and test_cap == tau and is_alcuin_deadlocked(spec["predation"], tau):
            continue
        if solver.solve({**spec, "capacity": test_cap}).sat:
            return test_cap, (test_cap <= min_cap)
    return cap, (cap <= min_cap)


def _build_candidate(non_escort, escort, edges, tau,
                     target_tau, target_L_min, target_N_paths, *, slack: int = 0) -> dict:
    objects = [escort] + non_escort
    return {
        "theory": "pair_exclusion",
        "objects": objects,
        "escort": escort,
        "start": {o: "L" for o in objects},
        "goal": {o: "R" for o in objects},
        "predation": edges,
        "capacity": tau + slack,
        "target_tau": target_tau,
        "target_L_min": target_L_min,
        "target_N_paths": target_N_paths,
    }


def _certify_sat(spec: dict, result_sat, *, theory: PairExclusionTheory | None = None) -> dict:
    """Strip generator-input target fields; append SAT-side certified fields including witness."""
    certified = copy.deepcopy(spec)
    for field in TARGET_FIELDS:
        certified.pop(field, None)
    rec = result_sat.formal_record
    certified["tau"] = rec["tau"]
    certified["L_min"] = rec["L_min"]
    certified["N_paths"] = rec["N_paths"]
    certified["sat_certificate"] = rec["sat_certificate"]
    certified["unsat_certificate"] = None
    raw_path = bfs_one_path(spec)
    certified["witness"] = (
        [{"step": i + 1, **m} for i, m in enumerate(raw_path)]
        if raw_path else None
    )
    non_escort = [o for o in spec["objects"] if o != spec["escort"]]
    tau = rec["tau"]
    pred_graph = build_predation_graph(spec)
    split = min_split_capacity(pred_graph) <= spec["capacity"]
    regime = "split" if split else "shuttle"
    alcuin_cap, solvable_at_tau = _compute_alcuin_and_solvability(spec, tau, theory)
    certified["n"] = len(non_escort)
    certified["N"] = len(spec["objects"])
    certified["regime"] = regime
    certified["alcuin"] = alcuin_cap
    certified["solvable_at_tau"] = solvable_at_tau
    certified["puzzle_grade"] = grade_certified_spec(certified)
    certified["solver_agreement"] = "Z3+BFS"
    certified["optimality_certificate"] = classify_optimality(
        tau=tau,
        L_min=rec["L_min"],
        regime=regime,
        predation=spec["predation"],
        split=split,
        n_cargo=len(non_escort),
        spec=spec,
    )
    certified["sat"] = True
    certified["semantics"] = PairExclusionSemantics().model_dump()
    CertifiedPuzzleSpec.model_validate(certified)
    return certified


def _certify_unsat(twin_spec: dict) -> dict:
    """Build the UNSAT-side certified dict using the Koenig structural certificate."""
    certified = copy.deepcopy(twin_spec)
    for field in TARGET_FIELDS:
        certified.pop(field, None)
    twin_cap = twin_spec["capacity"]
    pred_graph = build_predation_graph(twin_spec)
    tau, matching_pairs = compute_tau_with_matching(pred_graph)
    pairs_str = ", ".join(f"({u},{v})" for u, v in matching_pairs)
    certified["tau"] = tau
    certified["L_min"] = None
    certified["N_paths"] = None
    certified["sat_certificate"] = None
    certified["unsat_certificate"] = {
        "type": "structural",
        "theorem": "Koenig",
        "capacity": twin_cap,
        "tau": tau,
        "matching": matching_pairs,
        "proof": "maximum matching of size tau(G); cap < tau(G) is structurally UNSAT",
        "argument": (
            f"The predation graph has a maximum matching of size {tau}: {pairs_str}. "
            f"These {tau} pair(s) share no objects. At capacity {twin_cap}, the escort "
            f"can accompany at most {twin_cap} non-escort object(s) per crossing, "
            f"so at least one predation pair is always unsupervised on a bank. "
            f"No valid crossing sequence exists."
        ),
    }
    certified["witness"] = None
    certified["puzzle_grade"] = None
    certified["optimality_certificate"] = None
    non_escort = [o for o in twin_spec["objects"] if o != twin_spec["escort"]]
    start_banks = set(twin_spec["start"].values())
    goal_banks = set(twin_spec["goal"].values())
    is_standard = (start_banks == {"L"} and goal_banks == {"R"}) or (
        start_banks == {"R"} and goal_banks == {"L"}
    )
    if is_standard:
        if tau == 0:
            regime: str | None = "split" if min_split_capacity(pred_graph) <= 1 else "shuttle"
            alcuin_val: int | None = 1
        else:
            split = min_split_capacity(pred_graph) <= tau
            deadlocked = is_alcuin_deadlocked(twin_spec["predation"], tau)
            regime = "split" if split else ("unsolvable" if deadlocked else "shuttle")
            alcuin_val = (tau + 1) if deadlocked else tau
    else:
        solver = PairExclusionTheory()
        alcuin_val = None
        max_probe = max(tau + 1, len(non_escort)) + 1
        for test_cap in range(max(twin_cap + 1, 1), max_probe):
            if solver.solve({**twin_spec, "capacity": test_cap}).sat:
                alcuin_val = test_cap
                break
        regime = None
    certified["n"] = len(non_escort)
    certified["N"] = len(twin_spec["objects"])
    certified["regime"] = regime
    certified["alcuin"] = alcuin_val
    certified["solvable_at_tau"] = None
    certified["solver_agreement"] = "Z3+BFS"
    certified["sat"] = False
    certified["semantics"] = PairExclusionSemantics().model_dump()
    CertifiedPuzzleSpec.model_validate(certified)
    return certified


def _prepare_output_paths(stem: str, custom_output: str | None) -> tuple[Path, Path]:
    """Return (sat_path, unsat_path) for the two-file output convention."""
    if custom_output is not None:
        sat_path = Path(custom_output)
        sat_path.parent.mkdir(parents=True, exist_ok=True)
        unsat_path = sat_path.with_name(sat_path.stem + "_unsat.json")
        return sat_path, unsat_path
    out_dir = output_root() / "generated" / "pair_exclusion"
    out_dir.mkdir(parents=True, exist_ok=True)
    sat_path = out_dir / f"{stem}_sat.json"
    if sat_path.exists():
        i = 2
        while (out_dir / f"{stem}_{i}_sat.json").exists():
            i += 1
        sat_path = out_dir / f"{stem}_{i}_sat.json"
    unsat_path = sat_path.with_name(sat_path.stem[:-4] + "_unsat.json")
    return sat_path, unsat_path


def synthesize_pair(
    target_tau: int,
    n_objects: int,
    target_L_min=None,
    target_N_paths=None,
    budget: int = 1000,
    seed=None,
    tighten: bool = False,
    prune: bool = False,
    max_degree=None,
    edge_range=None,
    from_vector=None,
    vector_sample: bool = False,
    npaths_cap=None,
    workers=None,
    dedup: bool = False,
    allow_catalog_fallback: bool = False,
    slack: int = 0,
    deficit: int = 1,
    check_nontriviality: bool = False,
    quiet: bool = False,
    varied_degrees: bool = False,
) -> tuple[dict, dict]:
    """Synthesize a certified SAT+UNSAT pair. Raises RuntimeError if infeasible."""
    sat_dict = synthesize(
        target_tau=target_tau,
        n_objects=n_objects,
        target_L_min=target_L_min,
        target_N_paths=target_N_paths,
        budget=budget,
        seed=seed,
        tighten=tighten,
        prune=prune,
        max_degree=max_degree,
        edge_range=edge_range,
        from_vector=from_vector,
        vector_sample=vector_sample,
        npaths_cap=npaths_cap,
        workers=workers,
        dedup=dedup,
        allow_catalog_fallback=allow_catalog_fallback,
        slack=slack,
        deficit=deficit,
        check_nontriviality=check_nontriviality,
        quiet=quiet,
        varied_degrees=varied_degrees,
    )
    if sat_dict is None:
        raise RuntimeError("no certifiable pair_exclusion spec found within budget")
    spec_fields = {
        k: sat_dict[k]
        for k in ("theory", "objects", "escort", "start", "goal", "predation", "capacity")
    }
    theory = PairExclusionTheory()
    twin = theory.make_twin(spec_fields, deficit=deficit)
    if twin["capacity"] < 1:
        raise RuntimeError(
            f"UNSAT twin capacity ({twin['capacity']}) must be >= 1 for CertifiedPuzzleSpec"
        )
    result_unsat = theory.solve(twin)
    if result_unsat.sat:
        raise RuntimeError(
            f"UNSAT twin (capacity={twin['capacity']}) solved as SAT -- solver defect"
        )
    unsat_dict = _certify_unsat(twin)
    return sat_dict, unsat_dict


def _init_worker():
    """Ignore SIGINT in pool workers so Ctrl+C in the parent doesn't dump
    multiprocessing tracebacks to stderr from every child process."""
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def _eval_predation_spec(args):
    """Parallel worker: BFS-only candidate evaluation for tighten/prune inner loop.

    args = (key, new_spec, target_L_min)
    key  = identifies the candidate (frozenset of the edge being added/removed).
    Returns (key, new_spec, sat, lmin, npaths) -- only primitives so the result
    is pickled cheaply back to the parent.

    BFS is capped at target_L_min: the caller only accepts lmin == target_L_min,
    so no search depth beyond target_L_min is useful. Z3 is skipped entirely;
    the full theory.solve() is called by the parent only on the accepted candidate.
    """
    from theories.pair_exclusion.solver import _bfs_solve as _bfs
    key, new_spec, target_L_min = args
    bfs = _bfs(new_spec, depth_max=target_L_min)
    if bfs['L_min'] is not None:
        return (key, new_spec, True, bfs['L_min'], bfs['N_paths'])
    return (key, new_spec, False, None, None)


def _seed_worker(kwargs):
    """Parallel worker: run one synthesize() call with a given seed dict."""
    return synthesize(**kwargs)


def _tighten(spec: dict, target_L_min: int, theory, pool=None, n_workers=None) -> tuple:
    """Greedily add predation edges that preserve L_min, tau, and bipartiteness.

    Iterates over candidate pairs; for each edge that keeps tau unchanged,
    keeps the graph bipartite, does not deadlock the puzzle, and preserves
    L_min, adds it and restarts from the beginning.  Stops when no admissible
    edge remains.  Each added edge can only reduce N_paths.

    pool: a live multiprocessing.Pool (spawn context).  When provided, all
    admissible candidates per outer iteration are submitted via imap_unordered;
    the first improvement found is accepted immediately (straggler-free).
    The pool lifecycle (create / terminate) is managed by the caller.

    Returns (tightened_spec, result_sat) after convergence.
    """
    non_escort = [o for o in spec["objects"] if o != spec["escort"]]
    existing_tau = compute_tau(build_predation_graph(spec))
    existing = {frozenset(e) for e in spec["predation"]}
    result_sat = theory.solve(spec)
    # Tracked separately from result_sat: parallel mode defers result_sat to
    # post-loop (see below), so this is the sole live N_paths baseline.
    current_npaths = result_sat.formal_record["N_paths"]

    _par_improved = False  # tracks whether the parallel path changed spec

    improved = True
    while improved:
        improved = False

        # Build structural admissibility list (cheap: no solver calls).
        admissible = []
        for u, v in combinations(non_escort, 2):
            if frozenset([u, v]) in existing:
                continue
            new_pred = spec["predation"] + [[u, v]]
            new_spec = {**spec, "predation": new_pred}
            new_G = build_predation_graph(new_spec)
            if not nx.is_bipartite(new_G):
                continue
            if compute_tau(new_G) != existing_tau:
                continue
            if is_alcuin_deadlocked(new_pred, existing_tau):
                continue
            admissible.append((frozenset([u, v]), (u, v), new_spec))

        if not admissible:
            break

        if pool is not None:
            if n_workers is None:
                raise ValueError("n_workers must be specified when pool is provided")
            n_par = n_workers
            for i in range(0, len(admissible), n_par):
                batch = admissible[i:i + n_par]
                batch_args = [(fs, ns, target_L_min) for fs, _, ns in batch]
                eval_results = pool.map(_eval_predation_spec, batch_args)
                improving = [
                    (npaths, (u, v), ns)
                    for (fs, (u, v), _), (_, ns, sat, lmin, npaths)
                    in zip(batch, eval_results, strict=True)
                    if sat and lmin == target_L_min and npaths < current_npaths
                ]
                if improving:
                    best_npaths, (best_u, best_v), best_spec = min(improving)
                    spec = best_spec
                    current_npaths = best_npaths
                    existing.add(frozenset([best_u, best_v]))
                    _par_improved = True
                    improved = True
                    break
        else:
            # Sequential: BFS pre-filter (capped at target_L_min, no Z3) then full
            # solve only on the one candidate that passes. Break on first improvement.
            for _, (u, v), new_spec in admissible:
                bfs = _bfs_solve(new_spec, depth_max=target_L_min)
                if bfs['L_min'] != target_L_min:
                    continue
                r = theory.solve(new_spec)
                if r.sat and r.formal_record["L_min"] == target_L_min \
                        and r.formal_record["N_paths"] < current_npaths:
                    spec = new_spec
                    result_sat = r
                    current_npaths = r.formal_record["N_paths"]
                    existing.add(frozenset([u, v]))
                    improved = True
                    break

    # Parallel path defers the final solve to here to avoid a redundant
    # main-thread re-solve after each improvement inside the loop.
    if _par_improved:
        result_sat = theory.solve(spec)

    return spec, result_sat


def _prune(spec: dict, target_L_min: int, n_paths_max: int, theory,
           pool=None, n_workers=None) -> tuple:
    """Greedily remove predation edges while preserving L_min, tau, and N_paths <= n_paths_max.

    Companion to _tighten: where tightening finds the densest admissible graph,
    pruning explores sparser variants from that point.  Bipartiteness is trivially
    preserved by edge removal; only tau needs explicit checking (removing a critical
    matching edge reduces tau, which changes the puzzle's fundamental difficulty).

    n_paths_max: upper bound on N_paths after each removal -- locks in the tier
    achieved by the preceding tighten pass (e.g. 2 for S-tier, 6 for A-tier).

    pool: a live multiprocessing.Pool (spawn context).  When provided, all
    removable candidates per outer iteration are submitted via imap_unordered.
    Pool lifecycle is managed by the caller.

    Returns (pruned_spec, result_sat) after convergence.
    """
    existing_tau = compute_tau(build_predation_graph(spec))
    result_sat = theory.solve(spec)

    _par_improved = False

    improved = True
    while improved:
        improved = False

        admissible = []
        for edge in spec["predation"]:
            edge_fs = frozenset(edge)
            new_pred = [e for e in spec["predation"] if frozenset(e) != edge_fs]
            new_spec = {**spec, "predation": new_pred}
            new_G = build_predation_graph(new_spec)
            if compute_tau(new_G) != existing_tau:
                continue
            admissible.append((edge_fs, new_spec))

        if not admissible:
            break

        if pool is not None:
            if n_workers is None:
                raise ValueError("n_workers must be specified when pool is provided")
            n_par = n_workers
            for i in range(0, len(admissible), n_par):
                batch = admissible[i:i + n_par]
                batch_args = [(fs, ns, target_L_min) for fs, ns in batch]
                eval_results = pool.map(_eval_predation_spec, batch_args)
                valid = [
                    (fs, ns)
                    for (fs, _), (_, ns, sat, lmin, npaths) in zip(batch, eval_results, strict=True)
                    if sat and lmin == target_L_min and npaths <= n_paths_max
                ]
                if valid:
                    _, best_spec = valid[0]
                    spec = best_spec
                    _par_improved = True
                    improved = True
                    break
        else:
            for _edge_fs, new_spec in admissible:
                bfs = _bfs_solve(new_spec, depth_max=target_L_min)
                if bfs['L_min'] != target_L_min:
                    continue
                if bfs['N_paths'] > n_paths_max:
                    continue
                r = theory.solve(new_spec)
                if r.sat and r.formal_record["L_min"] == target_L_min and r.formal_record["N_paths"] <= n_paths_max:
                    spec = new_spec
                    result_sat = r
                    improved = True
                    break

    if _par_improved:
        result_sat = theory.solve(spec)

    return spec, result_sat


_CATALOG_MIN_N = 4
_CATALOG_MAX_N = 10  # annotated_n{k}.json exists for k in [_CATALOG_MIN_N, _CATALOG_MAX_N]


def _from_catalog(
    n_objects: int,
    target_tau: int,
    target_L_min,
    target_N_paths,
    seed,
    *,
    allow_catalog_fallback: bool = False,
    quiet: bool = False,
):
    """Return a catalog entry matching the targets, or None if unavailable.

    Resolves annotated_n{n_objects-1}.json via resolve_pair_exclusion_catalog()
    (using bundled/checkout catalogs, CSPGEN_DATA_DIR, or
    CSPGEN_EXTERNAL_CATALOGS_DIR for externalized n=9/10 catalogs). When an
    expected catalog file (_CATALOG_MIN_N <= n_prey <= _CATALOG_MAX_N) is
    missing, raises FileNotFoundError by default to prevent silent puzzle
    divergence; pass allow_catalog_fallback=True to warn to stderr and fall
    back to random sampling.
    When n_prey is outside the catalog range or no entry matches, returns None.
    Uses seed to shuffle matches before picking the first.
    """
    import sys as _sys
    n_prey = n_objects - 1
    catalog_path = resolve_pair_exclusion_catalog(f"annotated_n{n_prey}.json")
    if not _is_existing_file(catalog_path):
        if _CATALOG_MIN_N <= n_prey <= _CATALOG_MAX_N:
            if n_prey in (9, 10):
                msg = (
                    f"[catalog] annotated_n{n_prey}.json not found (checked {catalog_path}) -- "
                    "run `python3 -m tools.fetch_catalogs` (or `make fetch-catalogs`) "
                    "to fetch from cspgen/cspgen-datasets, set CSPGEN_EXTERNAL_CATALOGS_DIR "
                    "to an existing external catalogs directory, or run "
                    f'`make catalog ARGS="{n_prey}"` to rebuild it'
                )
            else:
                msg = (
                    f"[catalog] annotated_n{n_prey}.json not found (checked {catalog_path}) -- "
                    f'run `make catalog ARGS="{n_prey}"` to build it'
                )
            if not allow_catalog_fallback:
                raise FileNotFoundError(
                    f"{msg} (or pass allow_catalog_fallback=True / --allow-catalog-fallback)"
                )
            if not quiet:
                print(
                    f"{msg}; falling back to random sampling",
                    file=_sys.stderr,
                )
        return None
    with catalog_path.open() as fh:
        entries = json.load(fh)
    matches = [
        e for e in entries
        if e["tau"] == target_tau
        and e.get("solvable_at_tau")
        and e.get("regime") == "shuttle"
        and (target_L_min is None or _in_range(e["L_min"], target_L_min))
        and (target_N_paths is None or _in_range(e["N_paths"], target_N_paths))
    ]
    if not matches:
        return None
    if seed is not None:
        random.Random(seed).shuffle(matches)
    return matches[0]


def _synthesize_parallel_seeds(target_tau, n_objects, target_L_min, target_N_paths,
                                budget, seed, tighten, prune, max_degree, edge_range,
                                from_vector, vector_sample, npaths_cap, workers,
                                *, slack: int = 0, deficit: int = 1,
                                check_nontriviality: bool = False,
                                varied_degrees: bool = False):
    """Level 1 multiprocessing pool: race N workers over disjoint seed chunks."""
    import multiprocessing as _mp

    rng_w = random.Random(seed)
    sub_seeds = [rng_w.randint(0, 2**32) for _ in range(workers)]
    chunk = max(1, budget // workers)
    kwargs_base = dict(
        target_tau=target_tau, n_objects=n_objects,
        target_L_min=target_L_min, target_N_paths=target_N_paths,
        budget=chunk, tighten=tighten, prune=prune,
        max_degree=max_degree, edge_range=edge_range,
        from_vector=from_vector, vector_sample=vector_sample,
        npaths_cap=npaths_cap, workers=None,
        slack=slack, deficit=deficit, check_nontriviality=check_nontriviality,
        varied_degrees=varied_degrees,
    )
    ctx = _mp.get_context('spawn')
    pool = ctx.Pool(processes=workers, initializer=_init_worker)
    work_items = [{**kwargs_base, 'seed': s} for s in sub_seeds]
    result = None
    try:
        for r in pool.imap_unordered(_seed_worker, work_items):
            if r is not None:
                result = r
                break
    finally:
        pool.terminate()
        pool.join()
    return result


def _synthesize_from_vector(from_vector, n_objects, target_tau, target_L_min,
                             target_N_paths, tighten, prune, theory, npaths_cap,
                             tighten_workers, *, slack: int = 0, deficit: int = 1,
                             check_nontriviality: bool = False):
    """Single-shot canonical graph build from an 8-vector for tau=3 instances.

    Returns a certified spec dict if the candidate clears all gates and property
    targets, or None if tau(G) != target_tau or verification fails.
    """
    k3, s12, s23, s13, p1, p2, p3, iso = from_vector
    objects, edges, ne = _build_tau3_venn_graph(k3, s12, s23, s13, p1, p2, p3, iso)
    if len(objects) != n_objects:
        raise ValueError(
            f"from_vector produces {len(objects)} objects "
            f"(escort + 3 hubs + {sum(from_vector)} satellites) "
            f"but n_objects={n_objects}; pass n_objects={len(objects)} to match"
        )
    tau = compute_tau(build_predation_graph(
        {"objects": objects, "escort": "E", "predation": edges}
    ))
    if tau != target_tau:
        return None
    candidate = {
        "theory": "pair_exclusion",
        "objects": objects,
        "escort": "E",
        "start": {o: "L" for o in objects},
        "goal":  {o: "R" for o in objects},
        "predation": edges,
        "capacity": target_tau + slack,
        "target_tau": target_tau,
        "target_L_min": target_L_min,
        "target_N_paths": target_N_paths,
    }
    return _run_candidate(
        candidate, ne, edges, target_tau,
        target_L_min, target_N_paths,
        tighten, prune, theory,
        npaths_cap=npaths_cap, tighten_workers=tighten_workers,
        deficit=deficit, slack=slack, check_nontriviality=check_nontriviality,
    )


def _synthesize_from_catalog(n_objects, target_tau, target_L_min, target_N_paths,
                              seed, tighten, prune, theory, tighten_workers,
                              *, allow_catalog_fallback: bool = False,
                              quiet: bool = False):
    """Catalog lookup; fast-path cert or tighten/prune with pool lifecycle.

    Returns a certified spec dict on success, False if an entry was found but the
    tighten/prune pipeline rejected it, or None if no catalog entry matched.
    """
    entry = _from_catalog(
        n_objects,
        target_tau,
        target_L_min,
        target_N_paths,
        seed,
        allow_catalog_fallback=allow_catalog_fallback,
        quiet=quiet,
    )
    if entry is None:
        return None
    objects = entry["objects"]
    cat_escort = objects[0]
    candidate = {
        "theory": "pair_exclusion",
        "objects": objects,
        "escort": cat_escort,
        "start": {o: "L" for o in objects},
        "goal":  {o: "R" for o in objects},
        "predation": entry["predation"],
        "capacity": entry["capacity"],
    }
    if not tighten and not prune:
        certified = {
            **candidate,
            "tau":               entry["tau"],
            "L_min":             entry["L_min"],
            "N_paths":           entry["N_paths"],
            "sat_certificate":   "SAT",
            "unsat_certificate": None,
            "witness":           entry.get("witness", []),
            "sat":               True,
        }
        certified["puzzle_grade"] = grade_certified_spec(certified)
        certified["n"] = entry["n"]
        certified["N"] = entry["N"]
        certified["regime"] = entry["regime"]
        certified["alcuin"] = entry["alcuin"]
        certified["solvable_at_tau"] = entry.get("solvable_at_tau", True)
        certified["solver_agreement"] = entry.get("solver_agreement", "Z3+BFS")
        certified["optimality_certificate"] = entry.get("optimality_certificate")
        certified["semantics"] = PairExclusionSemantics().model_dump()
        CertifiedPuzzleSpec.model_validate(certified)
        return certified
    # tighten/prune requested: run solver once on the catalog spec.
    result_sat = theory.solve(candidate)
    if not result_sat.sat:
        return False
    result_unsat = theory.solve(theory.make_twin(candidate))
    lmin = result_sat.formal_record["L_min"]
    _cat_pool = None
    if tighten_workers and tighten_workers > 1:
        import multiprocessing as _mp
        ctx = _mp.get_context('spawn')
        _cat_pool = ctx.Pool(processes=tighten_workers,
                             initializer=_init_worker)
    try:
        if tighten:
            candidate, result_sat = _tighten(candidate, lmin, theory,
                                             pool=_cat_pool,
                                             n_workers=tighten_workers)
            lmin = result_sat.formal_record["L_min"]
            result_unsat = theory.solve(theory.make_twin(candidate))
        if prune:
            n_paths_cap = result_sat.formal_record["N_paths"]
            candidate, result_sat = _prune(candidate, lmin, n_paths_cap,
                                           theory, pool=_cat_pool,
                                           n_workers=tighten_workers)
            result_unsat = theory.solve(theory.make_twin(candidate))
    finally:
        if _cat_pool is not None:
            _cat_pool.terminate()
            _cat_pool.join()
    # Re-run gates after mutation: gate 3 calls theory.solve on the mutated
    # graph independently, and the replay validator uses the new result_sat.model.
    if tighten or prune:
        if not run_gates(candidate, result_sat, result_unsat).passed:
            return False
    npaths = result_sat.formal_record["N_paths"]
    if target_N_paths is not None and not _in_range(npaths, target_N_paths):
        return False
    return _certify_sat(candidate, result_sat)


def _synthesize_vector_sample(n_objects, target_tau, budget, rng, target_L_min,
                               target_N_paths, tighten, prune, theory, npaths_cap,
                               tighten_workers, *, slack: int = 0, deficit: int = 1,
                               check_nontriviality: bool = False):
    """Enumerate weak compositions of n_sat into 8-vectors for tau=3 instances.

    Filters candidates via can_split and deadlock checks, then evaluates up to
    budget candidates. Returns a certified spec dict on success, or None if no
    candidate satisfies targets within budget.
    """
    n_sat = (n_objects - 1) - target_tau
    candidates_vs = []
    for vec in _iter_venn_compositions(n_sat):
        objects_v, edges_v, ne_v = _build_tau3_venn_graph(*vec)
        if can_split(ne_v, edges_v, target_tau + slack):
            continue
        if slack == 0 and is_alcuin_deadlocked(edges_v, target_tau):
            continue
        candidates_vs.append((objects_v, edges_v, ne_v))
    rng.shuffle(candidates_vs)
    sample_iter = iter(candidates_vs[:budget])

    for objects_v, edges_v, ne_v in sample_iter:
        tau = compute_tau(build_predation_graph(
            {"objects": objects_v, "escort": "E", "predation": edges_v}
        ))
        if tau != target_tau:
            continue
        candidate = {
            "theory": "pair_exclusion",
            "objects": objects_v,
            "escort": "E",
            "start": {o: "L" for o in objects_v},
            "goal":  {o: "R" for o in objects_v},
            "predation": edges_v,
            "capacity": target_tau + slack,
            "target_tau": target_tau,
            "target_L_min": target_L_min,
            "target_N_paths": target_N_paths,
        }
        result = _run_candidate(
            candidate, ne_v, edges_v, target_tau,
            target_L_min, target_N_paths,
            tighten, prune, theory,
            npaths_cap=npaths_cap, tighten_workers=tighten_workers,
            deficit=deficit, slack=slack, check_nontriviality=check_nontriviality,
        )
        if result is not None:
            return result
    return None


def _passes_planted_prefilter(
    candidate: dict,
    non_escort: list[str],
    edges: list[list[str]],
    tau: int,
    target_tau: int,
    target_L_min,
    slack: int,
    deficit: int,
    check_nontriviality: bool,
    theory: PairExclusionTheory,
) -> bool:
    """Fast polynomial admissibility checks prior to calling Z3/BFS."""
    if tau != target_tau:
        return False
    split = can_split(non_escort, edges, tau + slack)
    if split:
        if check_nontriviality:
            return False
        if target_L_min is not None and not _in_range(3, target_L_min):
            return False
    elif slack == 0 and is_alcuin_deadlocked(edges, tau):
        return False
    if check_nontriviality:
        if tau + slack >= theory.trivial_sat_bound(candidate):
            return False
        if tau - deficit < theory.trivial_unsat_bound(candidate):
            return False
    return True


def _synthesize_planted_loop(budget, non_escort, escort, target_tau, rng,
                              edge_range, max_degree, dedup, target_L_min,
                              target_N_paths, tighten, prune, theory,
                              npaths_cap, tighten_workers,
                              *, slack: int = 0, deficit: int = 1,
                              check_nontriviality: bool = False,
                              varied_degrees: bool = False):
    """Stochastic budget loop: planted K_{tau,k}, split-cover or varied-cover sampling.

    Iterates up to budget times, generating seeded graphs and testing candidates.
    Returns the first certified spec dict that passes all gates, or None upon
    budget exhaustion.
    """
    use_split_cover = slack > 0 or check_nontriviality
    seen_hashes: set = set()

    def _is_admissible(edges: list[list[str]]) -> bool:
        return _passes_planted_prefilter(
            _build_candidate(
                non_escort, escort, edges, target_tau, target_tau, target_L_min,
                target_N_paths, slack=slack,
            ),
            non_escort, edges, target_tau, target_tau, target_L_min,
            slack, deficit, check_nontriviality, theory,
        )

    for _ in range(budget):
        if varied_degrees:
            edges = _pick_varied_cover(non_escort, target_tau, slack, rng, _is_admissible)
            if edges is None:
                continue
        elif use_split_cover:
            edges = _sample_predation_split_cover(non_escort, target_tau, slack, rng)
            if edges is None:
                return None
        else:
            edges = _sample_predation_planted(non_escort, target_tau, rng)

        # Structural clamps: O(1)/O(E), no graph construction -- cheapest possible.
        if edge_range is not None:
            lo_e, hi_e = edge_range if isinstance(edge_range, (list, tuple)) else (edge_range, edge_range)
            if not (lo_e <= len(edges) <= hi_e):
                continue
        if max_degree is not None and edges:
            node_deg: dict = {}
            for u, v in edges:
                node_deg[u] = node_deg.get(u, 0) + 1
                node_deg[v] = node_deg.get(v, 0) + 1
            if max(node_deg.values()) > max_degree:
                continue

        G = build_predation_graph(
            {"objects": [escort] + non_escort, "escort": escort, "predation": edges}
        )
        if dedup:
            wl_hash = nx.weisfeiler_lehman_graph_hash(G)
            if wl_hash in seen_hashes:
                continue
            seen_hashes.add(wl_hash)
        tau = compute_tau(G)
        candidate = _build_candidate(
            non_escort, escort, edges, tau, target_tau, target_L_min, target_N_paths,
            slack=slack,
        )
        if not _passes_planted_prefilter(
            candidate, non_escort, edges, tau, target_tau, target_L_min,
            slack, deficit, check_nontriviality, theory,
        ):
            continue

        result = _run_candidate(
            candidate, non_escort, edges, target_tau,
            target_L_min, target_N_paths,
            tighten, prune, theory,
            npaths_cap=npaths_cap, tighten_workers=tighten_workers,
            deficit=deficit, slack=slack, check_nontriviality=check_nontriviality,
        )
        if result is not None:
            return result

    return None


def _validate_synthesize_args(
    target_tau: int,
    n_objects: int,
    budget: int,
    workers: int | None,
    max_degree: int | None,
    npaths_cap: int | None,
    from_vector,
    vector_sample: bool,
    allow_catalog_fallback: bool = False,
    slack: int = 0,
    deficit: int = 1,
    check_nontriviality: bool = False,
    varied_degrees: bool = False,
) -> None:
    """Validate scalar and flag boundaries for synthesize() with bool exclusion (R7)."""
    if not isinstance(allow_catalog_fallback, bool):
        raise ValueError(
            f"allow_catalog_fallback must be a bool, got {allow_catalog_fallback!r}"
        )
    if not isinstance(check_nontriviality, bool):
        raise ValueError(
            f"check_nontriviality must be a bool, got {check_nontriviality!r}"
        )
    if not isinstance(varied_degrees, bool):
        raise ValueError(f"varied_degrees must be a bool, got {varied_degrees!r}")
    if varied_degrees and (from_vector is not None or vector_sample):
        raise ValueError("varied_degrees cannot be combined with from_vector or vector_sample")
    if isinstance(slack, bool) or not isinstance(slack, int) or slack < 0:
        raise ValueError(f"slack must be a non-negative integer, got {slack!r}")
    if isinstance(deficit, bool) or not isinstance(deficit, int) or deficit < 1:
        raise ValueError(f"deficit must be a positive integer >= 1, got {deficit!r}")
    if isinstance(target_tau, bool) or not isinstance(target_tau, int) or target_tau <= 0:
        raise ValueError(f"target_tau must be >= 1, got {target_tau!r}")
    if isinstance(n_objects, bool) or not isinstance(n_objects, int) or n_objects < 2:
        raise ValueError(f"n_objects must be >= 2, got {n_objects!r}")
    if isinstance(budget, bool) or not isinstance(budget, int) or budget <= 0:
        raise ValueError(f"budget must be >= 1, got {budget!r}")
    if workers is not None and (isinstance(workers, bool) or not isinstance(workers, int) or workers <= 0):
        raise ValueError(f"workers must be >= 1, got {workers!r}")
    if max_degree is not None and (isinstance(max_degree, bool) or not isinstance(max_degree, int) or max_degree < 0):
        raise ValueError(f"max_degree must be >= 0, got {max_degree!r}")
    if npaths_cap is not None and (isinstance(npaths_cap, bool) or not isinstance(npaths_cap, int) or npaths_cap < 1):
        raise ValueError(f"npaths_cap must be >= 1, got {npaths_cap!r}")
    if from_vector is not None and vector_sample:
        raise ValueError("--from-vector and --vector-sample are mutually exclusive")
    if (from_vector is not None or vector_sample) and target_tau != 3:
        raise ValueError(
            "from_vector and vector_sample are only valid for target_tau=3 "
            "(the 8-vector Venn decomposition is defined for exactly 3 hubs)"
        )


def _is_nontrivial_slack_infeasible(
    target_tau: int,
    n_non_escort: int,
    slack: int,
    deficit: int,
    check_nontriviality: bool,
) -> bool:
    """Return True when target parameters provably admit no valid/non-trivial pair."""
    if deficit > target_tau or target_tau > n_non_escort // 2:
        return True
    if not check_nontriviality:
        return False
    if target_tau < 2:
        return True
    if target_tau - deficit < max(1, (target_tau + 1) // 2):
        return True
    return n_non_escort < 2 * (target_tau + slack) + 1


def synthesize(target_tau: int, n_objects: int, target_L_min=None,
               target_N_paths=None, budget: int = 1000, seed=None,
               tighten: bool = False, prune: bool = False,
               max_degree: int | None = None, edge_range=None,
               from_vector=None, vector_sample: bool = False,
               npaths_cap: int | None = None,
               workers: int | None = None,
               dedup: bool = False,
               allow_catalog_fallback: bool = False,
               slack: int = 0,
               deficit: int = 1,
               check_nontriviality: bool = False,
               quiet: bool = False,
               varied_degrees: bool = False):
    """Synthesize and certify a pair_exclusion puzzle matching target criteria.

    Routes through the tiered dispatch hierarchy (parallel seeds -> canonical
    vector -> catalog lookup -> vector enumeration -> planted stochastic loop)
    and returns the first spec that satisfies all structural gates and property
    targets within budget. Returns None immediately if an applicable tier
    determines the constraints are infeasible, without consuming remaining budget.

    Parameters
    ----------
    target_tau : int
        Target vertex cover number tau(G); sets the SAT twin escort capacity.
    n_objects : int
        Total object count including escort (cargo count is n_objects - 1).
    target_L_min : int or [lo, hi], optional
        Exact value or inclusive range for minimal solution length. None leaves
        unconstrained.
    target_N_paths : int or [lo, hi], optional
        Exact value or inclusive range for shortest-path multiplicity. None
        leaves unconstrained.
    budget : int, default 1000
        Maximum candidate attempts for sampling and enumeration loops.
    seed : int, optional
        RNG seed for reproducibility. Also controls tie-breaking shuffle order
        in catalog matching and 8-vector enumeration.
    tighten : bool, default False
        Greedily add predation edges preserving L_min, tau, and bipartiteness to
        minimize N_paths. When used with from_vector or vector_sample, the
        tightened graph may gain hub-hub or satellite-satellite edges and will no
        longer correspond to the original 8-vector -- this is expected behaviour.
    prune : bool, default False
        Greedily remove edges while preserving the N_paths tier reached by
        tightening, producing the sparsest equivalent puzzle. Use with
        tighten=True for the full tighten-then-prune workflow.
    max_degree : int, optional
        Reject sampled graphs where any node exceeds this degree. Eliminates
        deadlock-prone hubs before solver runs. Calibrate empirically; e.g.
        --max-degree 8 at tau=3, n=15.
    edge_range : int or [lo, hi], optional
        Admissible edge-count window for sampled graphs. Rejects candidates too
        sparse (trivially low N_paths) or too dense (likely deadlocked).
    from_vector : tuple of 8 ints, optional
        Exact 8-vector Venn composition; runs single-shot canonical graph
        evaluation. Requires target_tau=3.
    vector_sample : bool, default False
        Enumerate all weak compositions of n_sat into 8-vectors, filter to the
        shuttle regime, shuffle with seed, and iterate over survivors as
        candidates. Requires target_tau=3. Mutually exclusive with from_vector.
    npaths_cap : int, optional
        Upper bound clamp on BFS path counting, used to fast-reject
        high-multiplicity candidates before full certification.
    workers : int, optional
        Worker process count. Behaviour depends on whether tighten/prune is
        active:

        - Level 1 (no tighten/prune): parallel seed-racing workers each cover
          budget // N seeds; returns first success via Pool + imap_unordered
          with spawn context.
        - Level 2 (tighten/prune active): parallel edge-evaluation batches
          inside _tighten/_prune; sequential seed loop.

        Level 1 and Level 2 are mutually exclusive (nested pools forbidden). No
        effect when from_vector or vector_sample is set.
    dedup : bool, default False
        Skip sampled graphs whose WL-1 canonical hash (weisfeiler_lehman_graph_hash)
        has already been seen this run. Reduces wasted solver calls at n>=12 where
        the planted sampler produces many isomorphic graphs. Changes the effective
        sampling distribution; do not use for golden tests or reproducibility-
        sensitive calibration runs. No effect on catalog, from_vector, or
        vector_sample paths.
    slack : int, default 0
        Controlled SAT capacity slack above tau(G) (`capacity = tau + slack`).
    deficit : int, default 1
        Controlled UNSAT twin capacity deficit (`twin_capacity = tau - deficit`).
    check_nontriviality : bool, default False
        Enforce Gate 4 non-triviality bounds (`tau + slack < U_triv` and
        `tau - deficit >= L_triv`) during synthesis.
    varied_degrees : bool, default False
        Draw the degrees without looking at target_tau, then search for a graph that has
        them, so that they do not reveal the verdict of a SAT/UNSAT twin. Requires
        target_tau >= 2 and n_objects >= 2 * (target_tau + slack) + 2. Skips the catalog
        and cannot be combined with from_vector or vector_sample.

    Returns
    -------
    dict or None
        A certified puzzle specification validated against CertifiedPuzzleSpec,
        or None if no candidate clears all gates within budget or if constraints
        are proven infeasible by an applicable tier.

    Raises
    ------
    ValueError
        If parameters violate boundary constraints (target_tau <= 0, n_objects < 2,
        budget <= 0, workers <= 0, from_vector and vector_sample both set, or
        8-vector parameters passed with target_tau != 3).
    """
    _validate_synthesize_args(
        target_tau=target_tau,
        n_objects=n_objects,
        budget=budget,
        workers=workers,
        max_degree=max_degree,
        npaths_cap=npaths_cap,
        from_vector=from_vector,
        vector_sample=vector_sample,
        allow_catalog_fallback=allow_catalog_fallback,
        slack=slack,
        deficit=deficit,
        check_nontriviality=check_nontriviality,
        varied_degrees=varied_degrees,
    )

    rng = random.Random(seed)
    theory = PairExclusionTheory()
    escort = "E"
    non_escort = [f"o{i}" for i in range(1, n_objects)]

    # For a bipartite graph on n nodes, max tau = n // 2; skip infeasible slack/deficit too.
    if _is_nontrivial_slack_infeasible(
        target_tau, len(non_escort), slack, deficit, check_nontriviality
    ):
        return None
    if varied_degrees and (target_tau < 2 or n_objects < 2 * (target_tau + slack) + 2):
        return None

    # -- Route workers to Level 1 (seed racing) or Level 2 (parallel tighten) --
    # Level 1: parallel seeds -- only when tighten/prune are NOT set (nested pools
    # are forbidden; workers can only fill one role per call).
    # Level 2: parallel tighten/prune inner loop -- when tighten or prune is set.
    tighten_workers = workers if (tighten or prune) else None

    # -- Parallel seed search / Level 1 (planted sampling only) ------------------
    # Skip when: tighten_workers is active (Level 2 mode), or non-planted paths
    # (from_vector is single-shot, vector_sample pre-enumerates, catalog is instant).
    if (workers and workers > 1 and not tighten_workers
            and not from_vector and not vector_sample and n_objects > 11):
        return _synthesize_parallel_seeds(
            target_tau, n_objects, target_L_min, target_N_paths, budget, seed,
            tighten, prune, max_degree, edge_range, from_vector, vector_sample,
            npaths_cap, workers,
            slack=slack, deficit=deficit, check_nontriviality=check_nontriviality,
            varied_degrees=varied_degrees,
        )

    # -- Single-shot: build canonical graph from 8-vector ---------------------
    if from_vector is not None:
        return _synthesize_from_vector(
            from_vector, n_objects, target_tau, target_L_min, target_N_paths,
            tighten, prune, theory, npaths_cap, tighten_workers,
            slack=slack, deficit=deficit, check_nontriviality=check_nontriviality,
        )

    # -- Catalog path (automatic when catalog exists) -------------------------
    # Skip when vector_sample=True, varied_degrees=True or non-default
    # slack/deficit/nontriviality is requested.
    if (not vector_sample and slack == 0 and deficit == 1 and not check_nontriviality
            and not varied_degrees):
        cat_result = _synthesize_from_catalog(
            n_objects, target_tau, target_L_min, target_N_paths, seed,
            tighten, prune, theory, tighten_workers,
            allow_catalog_fallback=allow_catalog_fallback,
            quiet=quiet)
        if cat_result is False:
            return None
        if cat_result is not None:
            return cat_result

    # -- Planted sampling (n > 10, or no catalog match, or slack/nontriviality) -
    if vector_sample:
        return _synthesize_vector_sample(
            n_objects, target_tau, budget, rng, target_L_min, target_N_paths,
            tighten, prune, theory, npaths_cap, tighten_workers,
            slack=slack, deficit=deficit, check_nontriviality=check_nontriviality,
        )

    return _synthesize_planted_loop(
        budget, non_escort, escort, target_tau, rng, edge_range, max_degree,
        dedup, target_L_min, target_N_paths, tighten, prune, theory,
        npaths_cap, tighten_workers,
        slack=slack, deficit=deficit, check_nontriviality=check_nontriviality,
        varied_degrees=varied_degrees,
    )


def _run_candidate(candidate, non_escort, edges, target_tau,
                   target_L_min, target_N_paths, tighten, prune, theory,
                   npaths_cap=None, tighten_workers=None,
                   *, deficit: int = 1, slack: int = 0,
                   check_nontriviality: bool = False):
    """Run the solver+gate suite on a structurally pre-validated candidate.

    Extracted from the synthesize budget loop so both the planted-sample path
    and the vector-based paths share the same evaluation logic.
    Returns the certified spec dict, or None if the candidate fails any check.
    """
    # Pre-gate: reject structurally invalid start/goal before invoking solvers.
    if not theory.valid_state(candidate, candidate['start']) or \
            not theory.valid_state(candidate, candidate['goal']):
        return None

    # Solve the twin pair.
    result_sat = theory.solve(candidate, npaths_cap=npaths_cap)
    if not result_sat.sat:
        return None
    twin = theory.make_twin(candidate, deficit=deficit)
    result_unsat = theory.solve(twin)

    # Property targets -- cheaper than Gate 3's solver call, so checked first.
    lmin = result_sat.formal_record["L_min"]
    npaths = result_sat.formal_record["N_paths"]
    if target_L_min is not None and not _in_range(lmin, target_L_min):
        return None
    if target_N_paths is not None and not _in_range(npaths, target_N_paths):
        return None
    if slack > 0 and _count_backtracking_steps(bfs_one_path(candidate)) < 1:
        return None

    # Formal gates (including optional Gate 4 nontriviality bounds).
    if not run_gates(
        candidate, result_sat, result_unsat,
        check_nontriviality=check_nontriviality, twin_spec=twin,
    ).passed:
        return None

    # Optional tightening and pruning: create one pool for both passes so
    # workers are not respawned between them.
    _pool = None
    if tighten_workers and tighten_workers > 1:
        import multiprocessing as _mp
        ctx = _mp.get_context('spawn')
        _pool = ctx.Pool(processes=tighten_workers, initializer=_init_worker)
    try:
        if tighten:
            candidate, result_sat = _tighten(candidate, lmin, theory, pool=_pool,
                                             n_workers=tighten_workers)
            # Re-check N_paths target after tightening (tightening can only reduce it).
            npaths = result_sat.formal_record["N_paths"]
            if target_N_paths is not None and not _in_range(npaths, target_N_paths):
                return None
            twin = theory.make_twin(candidate, deficit=deficit)
            result_unsat = theory.solve(twin)

        if prune:
            n_paths_cap = result_sat.formal_record["N_paths"]
            candidate, result_sat = _prune(candidate, lmin, n_paths_cap, theory, pool=_pool,
                                           n_workers=tighten_workers)
            twin = theory.make_twin(candidate, deficit=deficit)
            result_unsat = theory.solve(twin)
    finally:
        if _pool is not None:
            _pool.terminate()
            _pool.join()

    # Re-run gates after mutation: gate 3 calls theory.solve on the mutated
    # graph independently, and the replay validator uses the new result_sat.model.
    if tighten or prune:
        if slack > 0 and _count_backtracking_steps(bfs_one_path(candidate)) < 1:
            return None
        if not run_gates(
            candidate, result_sat, result_unsat,
            check_nontriviality=check_nontriviality, twin_spec=twin,
        ).passed:
            return None

    return _certify_sat(candidate, result_sat, theory=theory)


def _parse_int_or_range(value: str):
    """Accept '7' (exact) or '5,9' (inclusive range [5, 9])."""
    if "," in value:
        lo, hi = value.split(",", 1)
        return [int(lo), int(hi)]
    return int(value)


def build_parser(cfg: dict[str, Any] | None = None) -> argparse.ArgumentParser:
    """Build CLI argument parser for pair_exclusion synthesis."""
    resolved_cfg = cfg if cfg is not None else {}
    parser = argparse.ArgumentParser(
        description="Synthesize a certified pair_exclusion puzzle and save to specs/."
    )
    parser.add_argument(
        "--config",
        default=None,
        help="JSON config file; keys match CLI args. CLI args override.",
    )
    parser.add_argument(
        "--tau",
        type=int,
        default=resolved_cfg.get("tau"),
        required="tau" not in resolved_cfg,
        help="Target tau(G) -- sets the SAT twin capacity.",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=resolved_cfg.get("n"),
        required="n" not in resolved_cfg,
        help="Prey object count (predation graph nodes); escort is added internally.",
    )
    parser.add_argument(
        "--lmin",
        type=_parse_int_or_range,
        default=resolved_cfg.get("lmin"),
        metavar="INT_OR_LO,HI",
        help="Target L_min: exact int or inclusive range 'lo,hi'.",
    )
    parser.add_argument(
        "--npaths",
        type=_parse_int_or_range,
        default=resolved_cfg.get("npaths"),
        metavar="INT_OR_LO,HI",
        help="Target N_paths: exact int or inclusive range 'lo,hi'.",
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=resolved_cfg.get("budget", 1000),
        help="Max candidate attempts (default: 1000).",
    )
    parser.add_argument(
        "--npaths-cap",
        type=int,
        default=resolved_cfg.get("npaths_cap"),
        dest="npaths_cap",
        metavar="INT",
        help="BFS path-count cap: clamp counts at cap+1 during BFS. "
        "Useful with --npaths lo,hi when not using --tighten: "
        "candidates that would exceed hi are fast-rejected without "
        "accumulating large counts. Do not use with explore configs "
        "(defeats N_paths distribution visibility) or with --tighten "
        "(tighten needs exact counts internally).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=resolved_cfg.get("seed"),
        help="RNG seed for reproducibility.",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=resolved_cfg.get("output"),
        dest="output",
        help="Explicit output path for SAT file (UNSAT twin derived by appending _unsat; "
        "no collision counter). Deterministic for agent chaining.",
    )
    parser.add_argument(
        "--name",
        type=str,
        default=resolved_cfg.get("name"),
        help="Output filename stem (default: auto from certified properties).",
    )
    parser.add_argument(
        "--tighten",
        action="store_true",
        default=resolved_cfg.get("tighten", False),
        help="After finding a valid candidate, greedily add predation edges "
        "that preserve L_min and tau to reduce N_paths toward S/A tier.",
    )
    parser.add_argument(
        "--prune",
        action="store_true",
        default=resolved_cfg.get("prune", False),
        help="After tightening, greedily remove predation edges that preserve "
        "L_min, tau, and the N_paths tier reached by --tighten. "
        "Finds the sparsest equivalent puzzle. Use with --tighten.",
    )
    parser.add_argument(
        "--max-degree",
        type=int,
        default=resolved_cfg.get("max_degree"),
        dest="max_degree",
        help="Reject sampled graphs where any node exceeds this degree. "
        "Eliminates deadlock-prone hubs before the solver runs. "
        "Calibrate empirically; e.g. --max-degree 6 at tau=3, n=15.",
    )
    parser.add_argument(
        "--edge-range",
        type=_parse_int_or_range,
        default=resolved_cfg.get("edge_range"),
        dest="edge_range",
        metavar="INT_OR_LO,HI",
        help="Reject sampled graphs outside this edge-count window. "
        "Exact int or inclusive range 'lo,hi'. Calibrate from "
        "smaller-n runs to target the high-quality edge density band.",
    )
    parser.add_argument(
        "--from-vector",
        metavar="k3,s12,s23,s13,p1,p2,p3,iso",
        default=resolved_cfg.get("from_vector"),
        dest="from_vector",
        help="Build exact canonical graph from 8-vector (comma-separated ints); "
        "run solver once. Mutually exclusive with --vector-sample.",
    )
    parser.add_argument(
        "--vector-sample",
        action="store_true",
        default=resolved_cfg.get("vector_sample", False),
        dest="vector_sample",
        help="Enumerate all 8-vectors for this n, discard deadlocked/split ones, "
        "shuffle, and iterate over shuttle-regime survivors. Every iteration "
        "is guaranteed to reach the solver. Mutually exclusive with --from-vector.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=resolved_cfg.get("workers"),
        metavar="N",
        help="Run N worker processes in parallel, each covering budget//N seeds. "
        "Returns the first successful result. Applies only to the planted "
        "sampling loop (n>10); no effect with --from-vector or --vector-sample.",
    )
    parser.add_argument(
        "--dedup",
        action="store_true",
        default=resolved_cfg.get("dedup", False),
        help="Skip isomorphic predation graphs within a run using WL-1 hash "
        "(nx.weisfeiler_lehman_graph_hash). Reduces wasted solver calls at "
        "n>=12 but changes the sampling distribution; do not use with golden "
        "tests or reproducibility-sensitive calibration runs.",
    )
    parser.add_argument(
        "--allow-catalog-fallback",
        action="store_true",
        default=resolved_cfg.get("allow_catalog_fallback", False),
        dest="allow_catalog_fallback",
        help="Allow falling back to planted random sampling when an expected catalog "
        "(n=4..10) is missing on disk instead of raising FileNotFoundError.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Emit structured JSON result or error envelope to stdout.",
    )
    return parser


def _load_cli_config(
    arg_list: list[str],
    json_mode: bool,
) -> tuple[dict[str, Any] | None, int]:
    """Pre-parse --config from arg_list. Returns (cfg_dict, exit_code)."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=None)
    err_buf = io.StringIO()
    try:
        cm = (
            contextlib.redirect_stderr(err_buf)
            if json_mode
            else contextlib.nullcontext()
        )
        with cm:
            pre_args, _ = pre.parse_known_args(arg_list)
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 1
        if json_mode:
            lines = [ln.strip() for ln in err_buf.getvalue().splitlines() if ln.strip()]
            msg = lines[-1] if lines else "Invalid --config argument."
            emit_json(
                make_error_envelope(
                    "INVALID_ARGS",
                    msg,
                    retryable=False,
                    hint="Pass --config PATH to a valid pair_exclusion JSON config.",
                )
            )
            return None, 1
        return None, code

    if not pre_args.config:
        return {}, 0

    err_msg: str | None = None
    raw: Any = None
    try:
        with open(pre_args.config) as fh:
            raw = json.load(fh)
    except OSError as exc:
        err_msg = f"config file cannot be read ({pre_args.config}): {exc}"
    except json.JSONDecodeError as exc:
        err_msg = f"config file is not valid JSON: {exc}"
    else:
        if not isinstance(raw, dict):
            err_msg = f"config must be a JSON object, got {type(raw).__name__}"
        elif "parameters" not in raw or not isinstance(raw.get("parameters"), dict):
            err_msg = (
                "config must have a 'parameters' object. "
                "Expected format: {theory, meta, parameters: {...}, runtime: {...}}. "
                "See `python3 -m cspgen --schema` for the configs pipeline note."
            )
        elif not isinstance(raw.get("runtime", {}), dict):
            err_msg = "config 'runtime' must be a JSON object if present"
        elif raw.get("theory") != "pair_exclusion":
            err_msg = (
                f"config theory mismatch: expected 'pair_exclusion', got {raw.get('theory')!r}"
            )

    if err_msg is not None:
        if json_mode:
            emit_json(
                make_error_envelope(
                    "INVALID_ARGS",
                    err_msg,
                    retryable=False,
                    hint="Provide a valid pair_exclusion config file.",
                )
            )
            return None, 1
        pre.error(err_msg)

    return {**raw["parameters"], **raw.get("runtime", {})}, 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for pair_exclusion synthesis."""
    arg_list = list(sys.argv[1:] if argv is None else argv)
    json_mode = "--json" in arg_list

    cfg, cfg_code = _load_cli_config(arg_list, json_mode)
    if cfg is None:
        return cfg_code

    parser = build_parser(cfg)
    args, json_mode, code = parse_args_json_aware(parser, arg_list)
    if args is None:
        return code

    from_vector = None
    if args.from_vector:
        try:
            parts = [int(x) for x in args.from_vector.split(",")]
        except ValueError:
            parts = []
        if len(parts) != 8:
            msg = "--from-vector requires exactly 8 comma-separated integers"
            if json_mode:
                return emit_synthesis_error(ValueError(msg))
            parser.error(msg)
        from_vector = tuple(parts)

    if (from_vector is not None or args.vector_sample) and args.tau != 3:
        msg = (
            "--from-vector and --vector-sample are only valid for --tau 3 "
            "(the 8-vector Venn decomposition is defined for exactly 3 hubs)"
        )
        if json_mode:
            return emit_synthesis_error(ValueError(msg))
        parser.error(msg)

    try:
        sat_spec, unsat_spec = synthesize_pair(
            target_tau=args.tau,
            n_objects=args.n + 1,
            target_L_min=args.lmin,
            target_N_paths=args.npaths,
            budget=args.budget,
            seed=args.seed,
            tighten=args.tighten,
            prune=args.prune,
            max_degree=args.max_degree,
            edge_range=args.edge_range,
            from_vector=from_vector,
            vector_sample=args.vector_sample,
            npaths_cap=args.npaths_cap,
            workers=args.workers,
            dedup=args.dedup,
            allow_catalog_fallback=args.allow_catalog_fallback,
            quiet=json_mode,
        )
        stem = args.name or f"tau{sat_spec['tau']}_n{args.n}_lmin{sat_spec['L_min']}"
        sat_path, unsat_path = _prepare_output_paths(stem, args.output)
        sat_spec["twin_path"] = unsat_path.name
        unsat_spec["twin_path"] = sat_path.name
        sat_path.write_text(json.dumps(sat_spec, indent=2))
        unsat_path.write_text(json.dumps(unsat_spec, indent=2))
    except (RuntimeError, ValueError, TypeError, OSError) as exc:
        if json_mode:
            return emit_synthesis_error(exc)
        if isinstance(exc, RuntimeError) or (
            isinstance(exc, OSError) and not isinstance(exc, TimeoutError)
        ):
            print(str(exc), file=sys.stderr)
            return 1
        raise
    if json_mode:
        emit_json(
            {
                "ok": True,
                "theory": "pair_exclusion",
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
