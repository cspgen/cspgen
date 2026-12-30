"""
Backward synthesizer for step_precedence puzzles.

Proposes random DAG candidates, filters by target N_ord, runs the gate chain,
and certifies the first candidate that passes within budget.

Sampling strategy:
  target_N_ord=1  - sample random total orders (path graphs); N_ord=1 by
                    construction so every proposal reaches the gate chain.
  other targets   - sample random DAGs via random upper-triangular adjacency
                    matrix on a shuffled entity list, then transitive reduction.
                    Edge density p adapts dynamically based on feedback from
                    candidate evaluation.

N_ord cap note: _count_orderings returns ">10000" (string) when the count
exceeds the cap.  _in_range handles this via string equality: a capped result
matches only the literal string ">10000", never an integer target.
"""

import argparse
import copy
import itertools
import json
import math
import random
import sys
from collections import Counter
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import networkx as nx

from cspgen._cli_envelope import emit_json, emit_synthesis_error, parse_args_json_aware
from cspgen._paths import output_root
from theories.step_precedence.solver import (
    StepPrecedenceTheory,
    apply_vocab,
    build_vocab_name_map,
    load_vocab,
)
from theories.step_precedence.spec_models import (
    CertifiedStepPrecedenceSpec,
    StepPrecedenceSemantics,
)
from verifiers.gates import run_gates

Edge = tuple[str, str]

_THEORY = StepPrecedenceTheory()
_TARGET_FIELDS = ("target_n", "target_N_ord")
_MAX_COLLISION_RETRIES = 99
_MIN_MATCHED_CYCLE = 4
_FULL_MATCH_MIN_N = 8  # Below this, too few graphs have a twin that matches in full.
_MAX_REWIRINGS = 2000


def _load_vocab(domain: str) -> list[str]:
    return load_vocab(domain)


def _apply_vocab(
    spec: dict,
    vocab_names: list[str],
    *,
    name_map: dict[str, str] | None = None,
) -> dict:
    return apply_vocab(spec, vocab_names, name_map=name_map)


def _in_range(value, target) -> bool:
    if isinstance(value, str):
        return value == target
    if isinstance(target, (list, tuple)):
        lo, hi = target
        return lo <= value <= hi
    return value == target


def _fast_structural_check(G: nx.DiGraph, target_n: int, target_N_ord):
    """O(V+E) necessary-condition check with directional prune signals."""
    if target_N_ord == ">10000":
        return True

    hi = target_N_ord if isinstance(target_N_ord, int) else target_N_ord[1]

    longest = nx.dag_longest_path_length(G) + 1  # length in vertices
    if longest == target_n:
        return True if _in_range(1, target_N_ord) else "too_dense"

    # Without a Hamiltonian path, N_ord is guaranteed to be >= 2
    if hi < 2:
        return "too_sparse"

    # Isolated nodes form an antichain of size k -> N_ord >= k!
    isolated = sum(1 for _, d in G.degree() if d == 0)
    if isolated > 1 and math.factorial(isolated) > hi:
        return "too_sparse"

    return True


def _sample_path_dag(entities: list, rng: random.Random) -> list:
    order = entities[:]
    rng.shuffle(order)
    return [[order[i], order[i + 1]] for i in range(len(order) - 1)]


def _sample_adaptive_dag(
    entities: list, p: float, rng: random.Random
) -> tuple[list, nx.DiGraph]:
    order = entities[:]
    rng.shuffle(order)
    n = len(order)
    G = nx.DiGraph()
    G.add_nodes_from(entities)
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < p:
                G.add_edge(order[i], order[j])
    G = nx.transitive_reduction(G)
    return [[u, v] for u, v in G.edges()], G


def _certify_sat(spec: dict, result_sat) -> dict:
    certified = copy.deepcopy(spec)
    for field in _TARGET_FIELDS:
        certified.pop(field, None)
    rec = result_sat.formal_record
    certified["semantics"] = StepPrecedenceSemantics().model_dump()
    certified["N_ord"] = rec["N_ord"]
    certified["Order"] = copy.deepcopy(rec["Order"])
    certified["longest_path_hops"] = rec["longest_path_hops"]
    certified["sat_certificate"] = rec["sat_certificate"]
    certified["unsat_certificate"] = None
    certified["sat"] = True
    return certified


def _certify_unsat(twin_spec: dict, result_unsat) -> dict:
    if result_unsat.sat:
        raise ValueError("_certify_unsat requires an UNSAT result")
    certified = copy.deepcopy(twin_spec)
    for field in _TARGET_FIELDS:
        certified.pop(field, None)
    rec = result_unsat.formal_record
    certified["semantics"] = StepPrecedenceSemantics().model_dump()
    certified["N_ord"] = None
    certified["Order"] = None
    certified["longest_path_hops"] = None
    certified["sat_certificate"] = None
    certified["unsat_certificate"] = copy.deepcopy(rec["unsat_certificate"])
    certified["sat"] = False
    return certified


def _make_balanced_twin(spec: dict, rng: random.Random) -> dict:
    """
    Construct a cyclic UNSAT twin with the exact same number of dependencies as spec.

    Replaces one edge not lying on a chosen directed path u ->* v with the back-edge
    [v, u], closing a simple directed cycle while preserving len(dependencies).
    Prefers cycles of length >= 3 before falling back to 2-cycles.
    """
    deps = [tuple(d) for d in spec["dependencies"]]
    if len(deps) < 2:
        raise ValueError("balanced twin requires at least 2 dependencies")
    G = nx.DiGraph()
    G.add_nodes_from(spec["entities"])
    G.add_edges_from(deps)
    if not nx.is_directed_acyclic_graph(G):
        raise ValueError("balanced twin: spec is already cyclic")

    multi_hop: list[tuple[int, list[str]]] = []
    two_hop: list[tuple[int, list[str]]] = []
    for u in nx.topological_sort(G):
        shortest_paths = nx.single_source_shortest_path(G, u)
        for v, path in shortest_paths.items():
            if v == u or G.has_edge(v, u):
                continue
            path_edges = {(path[i], path[i + 1]) for i in range(len(path) - 1)}
            non_path_indices = [
                idx for idx, edge in enumerate(deps) if edge not in path_edges
            ]
            if not non_path_indices:
                continue
            target_bucket = multi_hop if len(path_edges) >= 2 else two_hop
            for idx in non_path_indices:
                target_bucket.append((idx, [v, u]))

    choices = multi_hop if multi_hop else two_hop
    if not choices:
        raise ValueError("balanced twin: no non-path edge available to replace")

    rem_idx, back_edge = rng.choice(choices)
    twin = copy.deepcopy(spec)
    twin["dependencies"][rem_idx] = back_edge
    return twin


def _single_rewirings(edges: list[Edge], rng: random.Random) -> Iterator[list[Edge]]:
    """Yield, in random order, every swap a->b, c->d => a->d, c->b that keeps edges simple."""
    present = set(edges)
    index_pairs = [(i, j) for i in range(len(edges)) for j in range(i)]
    rng.shuffle(index_pairs)
    for i, j in index_pairs:
        (a, b), (c, d) = edges[i], edges[j]
        if a in (c, d) or b in (c, d) or (a, d) in present or (c, b) in present:
            continue
        rewired = list(edges)
        rewired[i], rewired[j] = (a, d), (c, b)
        yield rewired


def _double_rewirings(edges: list[Edge], rng: random.Random) -> Iterator[list[Edge]]:
    """Yield distinct results of two consecutive swaps, in random order of the first."""
    seen: set[frozenset[Edge]] = set()
    for once in _single_rewirings(edges, rng):
        for twice in _single_rewirings(once, rng):
            key = frozenset(twice)
            if key not in seen:
                seen.add(key)
                yield twice


def _path_length(succ: dict[str, set[str]], start: str, goal: str) -> int:
    """Return the length of the shortest path that is not the edge start->goal, or 0."""
    layer = succ.get(start, set()) - {goal}
    reached = {start, *layer}
    length = 1
    while layer:
        layer = {y for x in layer for y in succ.get(x, ())}
        length += 1
        if goal in layer:
            return length
        layer -= reached
        reached |= layer
    return 0


def _successors(edges: list[Edge]) -> dict[str, set[str]]:
    succ: dict[str, set[str]] = {}
    for a, b in edges:
        succ.setdefault(a, set()).add(b)
    return succ


def _shortest_cycle_length(edges: list[Edge], added: set[Edge]) -> int:
    """Return the length of the shortest directed cycle through an added edge, or 0."""
    succ = _successors(edges)
    if any(a in succ.get(b, ()) for a, b in added):
        return 2
    return min((k + 1 for a, b in added if (k := _path_length(succ, b, a))), default=0)


def _has_shortcut_edge(edges: list[Edge]) -> bool:
    """Return True if some edge a->b is implied by a longer path from a to b."""
    succ = _successors(edges)
    return any(_path_length(succ, a, b) for a, b in edges)


def _edge_kinds(edges: list[Edge]) -> Counter[tuple[bool, bool]]:
    """Count edges by (source has a predecessor, target has a successor)."""
    sources = {a for a, _ in edges}
    targets = {b for _, b in edges}
    return Counter((a in targets, b in sources) for a, b in edges)


def _component_count(entities: list[str], edges: list[Edge]) -> int:
    G = nx.Graph()
    G.add_nodes_from(entities)
    G.add_edges_from(edges)
    return nx.number_connected_components(G)


def _square_count(edges: list[Edge]) -> int:
    """Count undirected 4-cycles."""
    linked: dict[str, set[str]] = {}
    for a, b in edges:
        linked.setdefault(a, set()).add(b)
        linked.setdefault(b, set()).add(a)
    # Each 4-cycle is counted once per diagonal.
    shared = [len(linked[x] & linked[y]) for x, y in itertools.combinations(linked, 2)]
    return sum(k * (k - 1) // 2 for k in shared) // 2


def _make_degree_matched_twin(spec: dict, rng: random.Random) -> dict:
    """
    Construct a cyclic UNSAT twin in which every step keeps its in- and out-degree.

    _make_balanced_twin moves one edge, which often isolates a step and usually closes a
    3-cycle. Here one or two swaps (a->b, c->d) => (a->d, c->b) are applied instead, so both
    twins have the same sources, sinks, isolated steps and degrees. The twin also has as many
    connected components as spec and no directed cycle shorter than _MIN_MATCHED_CYCLE. Like
    spec, which is transitively reduced, it has no edge that a longer path implies, and
    hence no three mutually linked steps.

    Twins must also keep the number of edges of each _edge_kinds kind and the number of
    undirected 4-cycles. Below _FULL_MATCH_MIN_N steps too few graphs allow that, so there
    both are only preferred. The shortest cycle length is drawn uniformly from the lengths
    that remain.
    """
    entities: list[str] = spec["entities"]
    edges: list[Edge] = [(a, b) for a, b in spec["dependencies"]]
    base = set(edges)
    kinds = _edge_kinds(edges)
    components = _component_count(entities, edges)
    allow_partial = len(entities) < _FULL_MATCH_MIN_N

    matched: list[tuple[int, list[Edge]]] = []
    unmatched: list[tuple[int, list[Edge]]] = []
    rewirings = itertools.chain(_single_rewirings(edges, rng), _double_rewirings(edges, rng))
    for rewired in itertools.islice(rewirings, _MAX_REWIRINGS):
        length = _shortest_cycle_length(rewired, set(rewired) - base)
        if length < _MIN_MATCHED_CYCLE:
            continue
        same_kinds = _edge_kinds(rewired) == kinds
        if not same_kinds and not allow_partial:
            continue
        if _component_count(entities, rewired) == components and not _has_shortcut_edge(rewired):
            (matched if same_kinds else unmatched).append((length, rewired))
    matched = matched or unmatched
    if not matched:
        raise ValueError(
            "degree-matched twin: no rewiring closes a cycle of length "
            f">= {_MIN_MATCHED_CYCLE}"
        )
    squares = _square_count(edges)
    closest: dict[int, dict[int, list[list[Edge]]]] = {}
    for length, rewired in matched:
        gap = abs(_square_count(rewired) - squares)
        closest.setdefault(gap, {}).setdefault(length, []).append(rewired)
    if min(closest) > 0 and not allow_partial:
        raise ValueError("degree-matched twin: no rewiring keeps the number of 4-cycles")
    by_length = closest[min(closest)]
    twin = copy.deepcopy(spec)
    chosen = rng.choice(by_length[rng.choice(sorted(by_length))])
    twin["dependencies"] = [list(edge) for edge in chosen]
    return twin


def _synthesize_core(  # noqa: C901  # Structural: inherent budget search loop
    target_n: int,
    target_N_ord,
    budget: int = 500,
    seed=None,
    *,
    balanced_twin: bool = False,
    degree_matched_twin: bool = False,
):
    """
    Run the synthesis loop. Returns (candidate, result_sat, twin, result_unsat) or None.
    """
    if isinstance(target_n, bool) or not isinstance(target_n, int) or target_n < 1:
        raise ValueError(f"target_n must be >= 1, got {target_n!r}")
    if isinstance(budget, bool) or not isinstance(budget, int) or budget <= 0:
        raise ValueError(f"budget must be >= 1, got {budget!r}")
    if degree_matched_twin and not balanced_twin:
        raise ValueError("degree_matched_twin requires balanced_twin=True")
    if degree_matched_twin and target_n < _MIN_MATCHED_CYCLE + 2:
        # A source and a sink keep their degrees, so neither can lie on the cycle.
        raise ValueError(
            f"degree_matched_twin requires target_n >= {_MIN_MATCHED_CYCLE + 2}, got {target_n}"
        )

    rng = random.Random(seed)
    entities = [f"step_{i}" for i in range(target_n)]

    # Path sampler applies when target is strictly 1
    use_path_sampler = (
        target_N_ord == 1
        or target_N_ord == [1, 1]
        or target_N_ord == (1, 1)
    ) and (target_n >= 2)

    # Initial bracket for p
    if target_N_ord == ">10000":
        p_min, p_max = 0.0, min(0.3, 2.0 / target_n)
    elif use_path_sampler:
        p_min, p_max = 0.5, 1.0
    else:
        center = max(0.05, min(0.7, 2.0 / math.sqrt(target_n)))
        p_min = max(0.01, center - 0.25)
        p_max = min(0.9, center + 0.25)

    for _ in range(budget):
        if use_path_sampler:
            deps = _sample_path_dag(entities, rng)
        else:
            p = rng.uniform(p_min, p_max)
            deps, G = _sample_adaptive_dag(entities, p, rng)
            check = _fast_structural_check(G, target_n, target_N_ord)
            # `is not True` required: "too_dense"/"too_sparse" are truthy strings
            if check is not True:
                # Steer sampling window even on structural rejection
                if target_N_ord != ">10000":
                    if check == "too_dense":
                        p_max = max(p_max - 0.01, 0.05)
                        p_min = min(p_min, max(0.01, p_max - 0.05))
                    elif check == "too_sparse":
                        p_min = min(p_min + 0.01, 0.85)
                        p_max = max(p_max, min(0.95, p_min + 0.05))
                continue

        if degree_matched_twin:
            # Edge order from the reduction follows set iteration; draw it from rng instead.
            deps.sort()
            rng.shuffle(deps)

        candidate = {
            "theory": "step_precedence",
            "entities": entities,
            "dependencies": deps,
            "target_n": target_n,
            "target_N_ord": target_N_ord,
        }

        if not _THEORY.prefilter(candidate):
            continue

        result_sat = _THEORY.solve(candidate)
        if not result_sat.sat:
            continue

        actual_n_ord = result_sat.formal_record["N_ord"]

        # Dynamic window adaptation with sliding window margin
        if not use_path_sampler and target_N_ord != ">10000":
            if actual_n_ord == ">10000":
                p_min = min(p_min + 0.02, 0.85)
                p_max = max(p_max, min(0.95, p_min + 0.05))
            else:
                target_mid = (
                    target_N_ord
                    if isinstance(target_N_ord, int)
                    else (target_N_ord[0] + target_N_ord[1]) / 2
                )
                if actual_n_ord > target_mid:
                    # Too sparse -> increase lower bound, slide upper bound if needed
                    p_min = min(p_min + 0.01, 0.85)
                    p_max = max(p_max, min(0.95, p_min + 0.05))
                elif actual_n_ord < target_mid:
                    # Too dense -> decrease upper bound, slide lower bound if needed
                    p_max = max(p_max - 0.01, 0.05)
                    p_min = min(p_min, max(0.01, p_max - 0.05))

        if not _in_range(actual_n_ord, target_N_ord):
            continue

        try:
            if degree_matched_twin:
                twin = _make_degree_matched_twin(candidate, rng)
            elif balanced_twin:
                twin = _make_balanced_twin(candidate, rng)
            else:
                twin = _THEORY.make_twin(candidate)
        except ValueError:
            continue

        if balanced_twin and len(twin["dependencies"]) != len(candidate["dependencies"]):
            continue

        result_unsat = _THEORY.solve(twin)
        if result_unsat.sat:
            continue
        if not run_gates(candidate, result_sat, result_unsat).passed:
            continue

        return candidate, result_sat, twin, result_unsat

    return None


def synthesize(target_n: int, target_N_ord, budget: int = 500, seed=None):
    """
    Return a certified SAT step_precedence spec, or None if budget is exhausted.

    target_n:     number of steps (entities).
    target_N_ord: desired ordering count - int (exact) or [lo, hi] (inclusive).
                  Pass ">10000" to target the capped case.
    budget:       max candidate proposals before giving up.
    seed:         RNG seed for reproducibility.
    """
    result = _synthesize_core(target_n, target_N_ord, budget, seed)
    if result is None:
        return None
    candidate, result_sat, _twin, _result_unsat = result
    sat_dict = _certify_sat(candidate, result_sat)
    CertifiedStepPrecedenceSpec.model_validate(sat_dict)
    return sat_dict


def synthesize_pair(
    target_n: int,
    target_N_ord,
    budget: int = 500,
    seed=None,
    *,
    balanced_twin: bool = False,
    degree_matched_twin: bool = False,
) -> tuple[dict, dict]:
    """
    Return (certified SAT dict, certified UNSAT dict) for a step_precedence puzzle.

    Both dicts have sat=True/False respectively. twin_path is not set here; the
    caller should set it before writing to disk. When balanced_twin=True, the
    UNSAT twin has the exact same dependency count as the SAT spec.
    degree_matched_twin=True (requires balanced_twin=True and target_n >= 6) also keeps every
    step's in- and out-degree and closes no cycle shorter than 4; see
    _make_degree_matched_twin.

    Raises RuntimeError if budget is exhausted.
    """
    result = _synthesize_core(
        target_n,
        target_N_ord,
        budget,
        seed,
        balanced_twin=balanced_twin,
        degree_matched_twin=degree_matched_twin,
    )
    if result is None:
        raise RuntimeError(
            f"No certifiable puzzle found within budget={budget} "
            f"for target_n={target_n}, target_N_ord={target_N_ord}"
        )
    candidate, result_sat, twin, result_unsat = result
    sat_dict = _certify_sat(candidate, result_sat)
    CertifiedStepPrecedenceSpec.model_validate(sat_dict)
    unsat_dict = _certify_unsat(twin, result_unsat)
    CertifiedStepPrecedenceSpec.model_validate(unsat_dict)
    if balanced_twin and len(unsat_dict["dependencies"]) != len(sat_dict["dependencies"]):
        raise RuntimeError("synthesize_pair: balanced_twin violated dependency count parity")
    return sat_dict, unsat_dict


def _prepare_output_paths(stem: str, custom_output: str | None) -> tuple[Path, Path]:
    """Return collision-safe (sat_path, unsat_path) under generated/step_precedence/."""
    if custom_output:
        base = Path(custom_output)
        name_stem = base.stem if base.suffix.lower() == ".json" else base.name
        sat_path = base.parent / f"{name_stem}_sat.json"
        unsat_path = base.parent / f"{name_stem}_unsat.json"
        sat_path.parent.mkdir(parents=True, exist_ok=True)
        return sat_path, unsat_path

    out_dir = output_root() / "generated" / "step_precedence"
    out_dir.mkdir(parents=True, exist_ok=True)
    sat_path = out_dir / f"{stem}_sat.json"
    unsat_path = out_dir / f"{stem}_unsat.json"
    if sat_path.exists() or unsat_path.exists():
        i = 2
        while (
            (out_dir / f"{stem}_{i}_sat.json").exists()
            or (out_dir / f"{stem}_{i}_unsat.json").exists()
        ) and i <= _MAX_COLLISION_RETRIES:
            i += 1
        sat_path = out_dir / f"{stem}_{i}_sat.json"
        unsat_path = out_dir / f"{stem}_{i}_unsat.json"
    return sat_path, unsat_path


def build_parser(cfg: dict[str, Any] | None = None) -> argparse.ArgumentParser:
    """Build CLI argument parser for step_precedence synthesis."""
    _ = cfg
    parser = argparse.ArgumentParser(
        description="Synthesize a certified step_precedence puzzle pair."
    )
    parser.add_argument(
        "--n",
        type=int,
        required=True,
        help="Number of steps (entities).",
    )
    parser.add_argument(
        "--n-ord",
        type=str,
        required=True,
        dest="n_ord",
        metavar="INT_OR_LO,HI",
        help="Target N_ord: exact int, inclusive range 'lo,hi', "
        "or the string '>10000' for the capped case.",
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
        help="Output stem. Writes <stem>_sat.json and <stem>_unsat.json. "
        "Defaults to generated/step_precedence/{stem}_sat/unsat.json.",
    )
    parser.add_argument(
        "--vocab",
        type=str,
        default=None,
        metavar="DOMAIN",
        help="Domain vocab for entity names (e.g. xenoforge, fantasy_brewing, xeno_cultivation, nonsense). "
        "Names are assigned in topological sort order so the vocab list "
        "reads causally. Omit to keep generic step_N names.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Emit structured JSON result or error envelope to stdout.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for step_precedence synthesis."""
    args, json_mode, code = parse_args_json_aware(build_parser(), argv)
    if args is None:
        return code

    target_N_ord: list[int] | str | int
    vocab_err = False
    try:
        if "," in args.n_ord:
            lo, hi = args.n_ord.split(",", 1)
            target_N_ord = [int(lo), int(hi)]
        elif args.n_ord.startswith(">"):
            target_N_ord = args.n_ord
        else:
            target_N_ord = int(args.n_ord)

        sat_spec, unsat_spec = synthesize_pair(
            target_n=args.n,
            target_N_ord=target_N_ord,
            budget=args.budget,
            seed=args.seed,
        )
        if args.vocab:
            vocab_err = True
            vocab_names = _load_vocab(args.vocab)
            name_map = build_vocab_name_map(sat_spec, vocab_names)
            sat_spec = _apply_vocab(sat_spec, vocab_names, name_map=name_map)
            unsat_spec = _apply_vocab(unsat_spec, vocab_names, name_map=name_map)
            vocab_err = False

        stem = f"n{args.n}_nord{args.n_ord.replace(',', '-')}"
        if args.vocab:
            stem = f"{stem}_{args.vocab}"

        sat_path, unsat_path = _prepare_output_paths(stem, args.output)
        sat_spec["twin_path"] = unsat_path.name
        unsat_spec["twin_path"] = sat_path.name
        sat_path.write_text(json.dumps(sat_spec, indent=2, ensure_ascii=True))
        unsat_path.write_text(json.dumps(unsat_spec, indent=2, ensure_ascii=True))
    except (RuntimeError, ValueError, TypeError, OSError) as exc:
        if json_mode:
            return emit_synthesis_error(exc)
        if (isinstance(exc, OSError) and not isinstance(exc, TimeoutError)) or (
            vocab_err and isinstance(exc, ValueError)
        ):
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        raise

    if json_mode:
        emit_json(
            {
                "ok": True,
                "theory": "step_precedence",
                "output_path": str(sat_path),
                "unsat_output_path": str(unsat_path),
                "spec": sat_spec,
            }
        )
    else:
        print(json.dumps(sat_spec, indent=2, ensure_ascii=True))
        print(f"\n  -> {sat_path}", file=sys.stderr)
        print(f"\n  -> {unsat_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
