"""
Backward synthesizer for parallel_workflow_cover puzzles (T2.2b).

Proposes random DAG candidates using Erdos-Renyi edge-sampling on a
topologically sorted node list (acyclicity guaranteed by construction).
Filters by alpha(G) >= 2, runs the gate chain, and certifies the first
candidate that passes within budget.

Sampling strategy:
  1. Sample random n-node DAG via upper-triangular adjacency on shuffled order.
  2. Call prefilter to check structural validity and acyclicity.
  3. Solve with workers = n (unconstrained) to compute alpha(G).
  4. Skip if alpha < 2 (total-order DAG; make_twin would set workers = 0).
  5. Set workers = alpha for SAT twin (tightest feasible budget).
  6. Canonical UNSAT twin via make_twin (workers = alpha - 1).
  7. Run gate chain; certify on pass.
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
from generators.parallel_workflow_cover.randomized_trap import randomize_trap
from theories.parallel_workflow_cover.prefilter import prefilter
from theories.parallel_workflow_cover.solver import ParallelWorkflowCoverTheory
from theories.parallel_workflow_cover.spec_models import (
    CertifiedParallelWorkflowCoverSpec,
)
from verifiers.gates import run_gates

_THEORY = ParallelWorkflowCoverTheory()
_MAX_COLLISION_RETRIES = 10_000
_TRAP_DEPTH_NODES = {0: 2, 1: 6, 2: 14}
_RANDOMIZED_TRAP_RETRIES = 20


def _validate_seed(seed: int | None) -> None:
    if seed is None:
        return
    if isinstance(seed, bool):
        raise TypeError("seed must be an int or None, not bool")
    if not isinstance(seed, int):
        raise TypeError(f"seed must be an int or None, got {type(seed).__name__}")


def _validate_slack_deficit_params(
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


def _distribute_trap_depths(target_alpha: int, min_gap: int) -> list[int]:
    """Split required greedy gap across floor(target_alpha / 2) chain pairs."""
    pair_count = target_alpha // 2
    if min_gap > 2 * pair_count:
        raise ValueError(
            f"target_antichain_size={target_alpha} supports greedy gap <= "
            f"{2 * pair_count}, got min_gap={min_gap}"
        )
    if pair_count == 0:
        return []
    base, rem = divmod(min_gap, pair_count)
    return [base + (1 if idx < rem else 0) for idx in range(pair_count)]


def _min_trap_nodes(target_alpha: int, min_gap: int, add_bottleneck: bool) -> int | None:
    """Return minimum node count for a planted multi-chain trap, or None if infeasible."""
    pair_count = target_alpha // 2
    if min_gap > 2 * pair_count:
        return None
    depths = _distribute_trap_depths(target_alpha, min_gap)
    total = sum(_TRAP_DEPTH_NODES[d] for d in depths) + (target_alpha % 2)
    if add_bottleneck:
        total += 2
    return total


def _build_nested_pair_edges(
    depth: int, prefix: str
) -> tuple[list[str], list[tuple[str, str]]]:
    """Build a width-2 greedy-trap poset of depth in {0, 1, 2}."""
    a_chain = [f"{prefix}_a0"]
    b_chain = [f"{prefix}_b0"]
    nodes = list(a_chain + b_chain)
    edges: list[tuple[str, str]] = []
    for step in range(1, depth + 1):
        seg_len = max(len(a_chain), len(b_chain)) + 1
        u_seg = [f"{prefix}_u{step}_{i}" for i in range(seg_len)]
        w_seg = [f"{prefix}_w{step}_{i}" for i in range(seg_len)]
        nodes.extend(u_seg + w_seg)
        edges.extend((u_seg[i], u_seg[i + 1]) for i in range(seg_len - 1))
        edges.extend((w_seg[i], w_seg[i + 1]) for i in range(seg_len - 1))
        if step % 2 == 1:
            edges.extend(
                [(u_seg[-1], a_chain[0]), (b_chain[-1], w_seg[0]), (u_seg[-1], w_seg[0])]
            )
            a_chain = u_seg + a_chain
            b_chain = b_chain + w_seg
        else:
            edges.extend(
                [(u_seg[-1], b_chain[0]), (a_chain[-1], w_seg[0]), (u_seg[-1], w_seg[0])]
            )
            b_chain = u_seg + b_chain
            a_chain = a_chain + w_seg
    return nodes, edges


def _attach_bottleneck_and_padding(
    G: nx.DiGraph,
    add_bottleneck: bool,
    extra_pad: int,
    rng: random.Random,
) -> None:
    """Attach optional universal src/snk (to keep L_triv=2) and chain padding."""
    srcs = [v for v in list(G.nodes()) if G.in_degree(v) == 0]
    snks = [v for v in list(G.nodes()) if G.out_degree(v) == 0]
    top_targets = srcs
    bot_sources = snks
    if add_bottleneck:
        G.add_node("src")
        G.add_node("snk")
        for u in srcs:
            G.add_edge("src", u)
        for v in snks:
            G.add_edge(v, "snk")
        top_targets = ["src"]
        bot_sources = ["snk"]
    if extra_pad <= 0:
        return
    pre_len = rng.randint(0, extra_pad)
    post_len = extra_pad - pre_len
    if pre_len > 0:
        pre = [f"pre_{i}" for i in range(pre_len)]
        G.add_edges_from((pre[i], pre[i + 1]) for i in range(pre_len - 1))
        for target in top_targets:
            G.add_edge(pre[-1], target)
    if post_len > 0:
        post = [f"post_{i}" for i in range(post_len)]
        G.add_edges_from((post[i], post[i + 1]) for i in range(post_len - 1))
        for src in bot_sources:
            G.add_edge(src, post[0])


def _build_multi_chain_trap_dag(
    target_alpha: int,
    min_gap: int,
    add_bottleneck: bool,
    extra_pad: int,
    rng: random.Random,
) -> tuple[list[str], list[list[str]]]:
    """Build a relabeled multi-chain greedy-trap DAG with exact width target_alpha."""
    G = nx.DiGraph()
    depths = _distribute_trap_depths(target_alpha, min_gap)
    for idx, depth in enumerate(depths):
        nodes, edges = _build_nested_pair_edges(depth, f"g{idx}")
        G.add_nodes_from(nodes)
        G.add_edges_from(edges)
    if target_alpha % 2 == 1:
        G.add_node("single_0")
    _attach_bottleneck_and_padding(G, add_bottleneck, extra_pad, rng)
    reduced = nx.transitive_reduction(G)
    raw_nodes = list(reduced.nodes())
    entities = [f"task_{i}" for i in range(len(raw_nodes))]
    shuffled_names = list(entities)
    rng.shuffle(shuffled_names)
    mapping = dict(zip(raw_nodes, shuffled_names, strict=True))
    relabeled = nx.relabel_nodes(reduced, mapping)
    deps = sorted([u, v] for u, v in relabeled.edges())
    return entities, deps


def _random_trap_depths(n: int, target_alpha: int, min_gap: int, rng: random.Random) -> list[int]:
    """Pick one of the ways to split min_gap over floor(target_alpha / 2) chain pairs."""
    pair_count = target_alpha // 2
    choices = []
    for deep in range(min_gap // 2 + 1):
        shallow = min_gap - 2 * deep
        depths = [2] * deep + [1] * shallow + [0] * (pair_count - deep - shallow)
        nodes = sum(_TRAP_DEPTH_NODES[d] for d in depths) + target_alpha % 2
        if len(depths) == pair_count and nodes <= n:
            choices.append(depths)
    if not choices:
        raise ValueError(
            f"no trap with target_antichain_size={target_alpha} and min_gap={min_gap} "
            f"fits in n={n} tasks"
        )
    return rng.choice(choices)


def _build_randomized_trap_dag(
    n: int, target_alpha: int, min_gap: int, max_ends: int, rng: random.Random
) -> tuple[list[str], list[list[str]]]:
    """Build a greedy-trap DAG on n tasks of width target_alpha with a random shape."""
    G = nx.DiGraph()
    for idx, depth in enumerate(_random_trap_depths(n, target_alpha, min_gap, rng)):
        nodes, edges = _build_nested_pair_edges(depth, f"g{idx}")
        G.add_nodes_from(nodes)
        G.add_edges_from(edges)
    if target_alpha % 2 == 1:
        G.add_node("single_0")
    for idx in range(n - G.number_of_nodes()):
        others = list(G.nodes())
        if rng.random() < 0.5:
            G.add_edges_from((f"pad_{idx}", v) for v in others)
        else:
            G.add_edges_from((v, f"pad_{idx}") for v in others)
    entities = [f"task_{i}" for i in range(n)]
    names = rng.sample(entities, n)
    dependencies = randomize_trap(G, target_alpha, min_gap, max_ends, rng)
    return entities, sorted([names[u], names[v]] for u, v in dependencies)


def _sample_dag(entities: list[str], p: float, rng: random.Random) -> list[list[str]]:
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
    return sorted([u, v] for u, v in G.edges())


def _sample_varied_ends_dag(n: int, rng: random.Random) -> list[list[str]]:
    """Sample a DAG on task_0..task_{n-1} whose width is not tied to its ends.

    Gate 4b requires alpha - deficit >= max(sources, sinks). In plain random DAGs alpha
    rarely exceeds that maximum by more than the gate demands, so comparing workers with
    the number of sources and sinks nearly reveals the verdict. About two thirds of the
    samples therefore route all sources and sinks through 1-3 shared entry and exit
    tasks. The share and the low density range were tuned to spread alpha minus
    max(sources, sinks) as evenly as possible.
    """
    names = [f"task_{i}" for i in range(n)]
    rng.shuffle(names)
    p = rng.uniform(0.06, 0.2)
    if n < 10 or rng.random() >= 0.65:
        return _sample_dag(names, p, rng)
    n_entry, n_exit = rng.randint(1, 3), rng.randint(1, 3)
    entry, exits, inner = names[:n_entry], names[-n_exit:], names[n_entry:-n_exit]
    deps = _sample_dag(inner, p, rng)
    has_pred, has_succ = {v for _, v in deps}, {u for u, _ in deps}
    deps += [[rng.choice(entry), v] for v in inner if v not in has_pred]
    deps += [[v, rng.choice(exits)] for v in inner if v not in has_succ]
    return sorted(deps)


def _certify(spec: dict, result_sat) -> dict:
    if not result_sat.sat:
        raise ValueError("_certify requires a SAT result")
    certified = copy.deepcopy(spec)
    rec = result_sat.formal_record
    certified["Antichain_size"] = rec["Antichain_size"]
    certified["Antichain_members"] = copy.deepcopy(rec["Antichain_members"])
    certified["Chain_cover"] = copy.deepcopy(rec["Chain_cover"])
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
    certified["Antichain_size"] = rec.get("Antichain_size")
    certified["Antichain_members"] = copy.deepcopy(rec.get("Antichain_members"))
    certified["Chain_cover"] = None
    certified["Order"] = None
    certified["sat_certificate"] = None
    certified["unsat_certificate"] = copy.deepcopy(rec["unsat_certificate"])
    certified["sat"] = False
    return certified


def _synthesize_core_targeted(
    target_antichain_size: int, seed: int | None
) -> tuple[dict, dict, object]:
    """Build a non-trivial SAT+UNSAT pair with Antichain_size = target_antichain_size.

    Structure: k antichain nodes (task_0..task_{k-1}) + 1 source (task_k) that
    precedes all antichain nodes + 1 terminal (task_{k+1}) reachable only from
    task_0.  This gives k+2 entities and k+1 edges.

    Partial order: task_k < task_i for i in 0..k-1; task_0 < task_{k+1}.
    Max antichain = {task_1,..,task_{k-1}, task_{k+1}} = k (by Dilworth).
    The solver must identify comparable chains; isolated-node trivialism is avoided.

    Requires target_antichain_size >= 2 (make_twin produces workers = k-1 >= 1).
    """
    k = target_antichain_size
    if not isinstance(k, int) or isinstance(k, bool):
        raise TypeError(f"target_antichain_size must be int, got {type(k).__name__}")
    if k < 2:
        raise ValueError(f"target_antichain_size must be >= 2, got {k}")
    _validate_seed(seed)

    entities = [f"task_{i}" for i in range(k + 2)]
    dependencies = [[f"task_{k}", f"task_{i}"] for i in range(k)] + [
        ["task_0", f"task_{k + 1}"]
    ]
    sat_spec = {
        "theory": "parallel_workflow_cover",
        "entities": entities,
        "dependencies": dependencies,
        "workers": k,
    }

    result_sat = _THEORY.solve(sat_spec)
    if not result_sat.sat:
        raise RuntimeError(
            f"Canonical SAT spec for target_antichain_size={k} unexpectedly UNSAT"
        )

    alpha = result_sat.formal_record["Antichain_size"]
    if alpha != k:
        raise RuntimeError(
            f"Expected Antichain_size={k}, got {alpha} for canonical isolated-node spec"
        )

    twin = _THEORY.make_twin(sat_spec)
    result_unsat = _THEORY.solve(twin)
    if result_unsat.sat:
        raise RuntimeError(
            f"Expected UNSAT for twin of canonical spec n={k}, got SAT"
        )

    if not run_gates(sat_spec, result_sat, result_unsat).passed:
        raise RuntimeError(
            f"Gate chain failed for canonical parallel_workflow_cover spec n={k}"
        )

    certified = _certify(sat_spec, result_sat)
    CertifiedParallelWorkflowCoverSpec.model_validate(certified)
    return certified, twin, result_unsat


def _certify_and_gate_candidate(
    sat_spec: dict,
    deficit: int,
    check_nontriviality: bool,
) -> tuple[dict, dict, object] | None:
    """Solve SAT/UNSAT pair, run gates (with optional Gate 4), and certify SAT."""
    result_sat = _THEORY.solve(sat_spec)
    if not result_sat.sat:
        return None
    try:
        twin = _THEORY.make_twin(sat_spec, deficit=deficit)
    except ValueError:
        return None
    result_unsat = _THEORY.solve(twin)
    if result_unsat.sat:
        return None
    if not run_gates(
        sat_spec,
        result_sat,
        result_unsat,
        check_nontriviality=check_nontriviality,
        twin_spec=twin,
    ).passed:
        return None
    certified = _certify(sat_spec, result_sat)
    CertifiedParallelWorkflowCoverSpec.model_validate(certified)
    return certified, twin, result_unsat


def _synthesize_core_targeted_nontrivial(
    target_antichain_size: int,
    seed: int | None,
    slack: int,
    deficit: int,
    check_nontriviality: bool,
    *,
    randomized_n: int | None = None,
    max_retries: int = _RANDOMIZED_TRAP_RETRIES,
) -> tuple[dict, dict, object]:
    """Construct a planted multi-chain greedy-trap DAG for slack > 0 or Gate 4.

    With randomized_n, build a randomly shaped trap on that many tasks instead.
    """
    k = target_antichain_size
    if not isinstance(k, int) or isinstance(k, bool):
        raise TypeError(f"target_antichain_size must be int, got {type(k).__name__}")
    if k < 2:
        raise ValueError(f"target_antichain_size must be >= 2, got {k}")
    if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 1:
        raise ValueError(f"max_retries must be a positive int, got {max_retries!r}")
    _validate_seed(seed)
    _validate_slack_deficit_params(slack, deficit, check_nontriviality)

    if k - deficit < 1:
        raise ValueError(
            f"target_antichain_size={k} with deficit={deficit} violates workers = alpha - deficit >= 1"
        )
    min_unsat = 2 if (check_nontriviality and k >= 3) else 1
    if k - deficit < min_unsat:
        raise ValueError(
            f"target_antichain_size={k} with deficit={deficit} violates "
            f"Gate 4b L_triv >= {min_unsat}"
        )

    min_gap = slack + 1 if (slack > 0 or check_nontriviality) else 0
    rng = random.Random(seed)
    # A randomized trap can still miss a gate: ties in greedy peeling depend on task names.
    outcome = None
    for _ in range(1 if randomized_n is None else max_retries):
        if randomized_n is None:
            entities, deps = _build_multi_chain_trap_dag(
                target_alpha=k,
                min_gap=min_gap,
                add_bottleneck=(k >= 3),
                extra_pad=0,
                rng=rng,
            )
        else:
            entities, deps = _build_randomized_trap_dag(
                randomized_n, k, slack + 1, k - deficit, rng
            )
        sat_spec = {
            "theory": "parallel_workflow_cover",
            "entities": entities,
            "dependencies": deps,
            "workers": k + slack,
        }
        outcome = _certify_and_gate_candidate(
            sat_spec,
            deficit=deficit,
            check_nontriviality=check_nontriviality,
        )
        if outcome is not None:
            break
    if outcome is None or outcome[0]["Antichain_size"] != k:
        raise RuntimeError(
            f"Planted multi-chain trap failed certification for target_antichain_size={k}, "
            f"slack={slack}, deficit={deficit}"
        )
    return outcome


def _feasible_trap_alphas(
    n: int,
    slack: int,
    deficit: int,
    check_nontriviality: bool,
) -> list[tuple[int, int]]:
    """Return feasible (alpha, base_nodes) pairs fitting within n nodes."""
    min_gap = slack + 1 if (slack > 0 or check_nontriviality) else 0
    feasible: list[tuple[int, int]] = []
    for alpha in range(2, n + 1):
        if alpha - deficit < 1:
            continue
        if check_nontriviality and alpha >= 3 and alpha - deficit < 2:
            continue
        base_nodes = _min_trap_nodes(alpha, min_gap, add_bottleneck=(alpha >= 3))
        if base_nodes is not None and base_nodes <= n:
            feasible.append((alpha, base_nodes))
    return feasible


def _synthesize_random_dag_core(
    n: int,
    rng: random.Random,
    max_retries: int,
    slack: int,
    deficit: int,
    check_nontriviality: bool,
    *,
    varied_ends: bool = False,
) -> tuple[dict, dict, object]:
    """Random Erdos-Renyi DAG sampling loop (exact legacy behavior at defaults)."""
    entities = [f"task_{i}" for i in range(n)]
    p_center = min(0.5, 2.0 / max(n, 2))
    p_lo = max(0.05, p_center - 0.2)
    p_hi = min(0.9, p_center + 0.2)

    for _ in range(max_retries):
        if varied_ends:
            deps = _sample_varied_ends_dag(n, rng)
        else:
            p = rng.uniform(p_lo, p_hi)
            deps = _sample_dag(entities, p, rng)
        candidate = {
            "theory": "parallel_workflow_cover",
            "entities": list(entities),
            "dependencies": deps,
            "workers": n,
        }
        if not prefilter(candidate):
            continue
        result = _THEORY.solve(candidate)
        if not result.sat:
            continue
        alpha: int = result.formal_record["Antichain_size"]
        if alpha < 2 or alpha - deficit < 1:
            continue
        workers_val = alpha + slack
        sat_spec = copy.deepcopy(candidate)
        sat_spec["workers"] = workers_val
        if slack > 0 and not (workers_val < _THEORY.trivial_sat_bound(sat_spec)):
            continue
        outcome = _certify_and_gate_candidate(
            sat_spec,
            deficit=deficit,
            check_nontriviality=check_nontriviality,
        )
        if outcome is not None:
            return outcome

    raise RuntimeError(
        f"synthesize: no certifiable parallel_workflow_cover spec found "
        f"within {max_retries} retries for n={n}"
    )


def _synthesize_core(
    n: int,
    seed: int | None,
    max_retries: int,
    slack: int = 0,
    deficit: int = 1,
    check_nontriviality: bool = False,
    *,
    prefer_general_small: bool = False,
    varied_ends: bool = False,
) -> tuple[dict, dict, object]:
    """
    Internal: find a valid SAT+UNSAT pair.

    Returns (certified_sat, twin_spec, result_unsat). Raises RuntimeError if no
    certifiable candidate is found within max_retries.
    """
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError(f"n must be an int, got {type(n).__name__}")
    if n < 2:
        raise ValueError(f"n must be >= 2, got {n}")
    if isinstance(max_retries, bool) or not isinstance(max_retries, int):
        raise TypeError(f"max_retries must be an int, got {type(max_retries).__name__}")
    if max_retries <= 0:
        raise ValueError(f"max_retries must be >= 1, got {max_retries}")

    _validate_seed(seed)
    _validate_slack_deficit_params(slack, deficit, check_nontriviality)

    rng = random.Random(seed)
    if slack == 0 and not check_nontriviality:
        return _synthesize_random_dag_core(
            n,
            rng,
            max_retries,
            slack=0,
            deficit=deficit,
            check_nontriviality=False,
            varied_ends=varied_ends,
        )
    if prefer_general_small or varied_ends:
        return _synthesize_random_dag_core(
            n,
            rng,
            max_retries,
            slack=slack,
            deficit=deficit,
            check_nontriviality=check_nontriviality,
            varied_ends=varied_ends,
        )

    feasible = _feasible_trap_alphas(n, slack, deficit, check_nontriviality)
    if feasible:
        min_gap = slack + 1
        for _ in range(max_retries):
            alpha, base_nodes = rng.choice(feasible)
            entities, deps = _build_multi_chain_trap_dag(
                target_alpha=alpha,
                min_gap=min_gap,
                add_bottleneck=(alpha >= 3),
                extra_pad=n - base_nodes,
                rng=rng,
            )
            sat_spec = {
                "theory": "parallel_workflow_cover",
                "entities": entities,
                "dependencies": deps,
                "workers": alpha + slack,
            }
            outcome = _certify_and_gate_candidate(
                sat_spec,
                deficit=deficit,
                check_nontriviality=check_nontriviality,
            )
            if outcome is not None:
                return outcome

    return _synthesize_random_dag_core(
        n,
        rng,
        max_retries,
        slack=slack,
        deficit=deficit,
        check_nontriviality=check_nontriviality,
    )


def synthesize(
    n: int,
    seed: int | None = None,
    max_retries: int = 100,
    *,
    target_antichain_size: int | None = None,
    slack: int = 0,
    deficit: int = 1,
    check_nontriviality: bool = False,
    prefer_general_small: bool = False,
) -> dict:
    """
    Return a certified parallel_workflow_cover SAT spec.

    n:                     number of entities (nodes in the workflow DAG).
                           Ignored when target_antichain_size is provided.
    seed:                  RNG seed for reproducibility.
    max_retries:           max candidate proposals before raising RuntimeError.
    target_antichain_size: when set, construct a DAG with exactly that Antichain_size.
                           Uses multi-chain trap sampling when slack > 0 or
                           check_nontriviality=True. Requires >= 2.
    slack:                 non-negative SAT worker slack above alpha(G) (default: 0).
    deficit:               positive integer UNSAT deficit below alpha(G) (default: 1).
    check_nontriviality:   enforce Gate 4 non-triviality cliffs (default: False).

    Raises RuntimeError if no certifiable candidate is found within max_retries.
    """
    _validate_slack_deficit_params(slack, deficit, check_nontriviality)
    if target_antichain_size is not None:
        if slack == 0 and deficit == 1 and not check_nontriviality:
            certified, _twin, _result_unsat = _synthesize_core_targeted(
                target_antichain_size, seed
            )
            return certified
        certified, _twin, _result_unsat = _synthesize_core_targeted_nontrivial(
            target_antichain_size, seed, slack, deficit, check_nontriviality
        )
        return certified
    certified, _twin, _result_unsat = _synthesize_core(
        n,
        seed,
        max_retries,
        slack=slack,
        deficit=deficit,
        check_nontriviality=check_nontriviality,
        prefer_general_small=prefer_general_small,
    )
    return certified


def synthesize_pair(
    n: int,
    seed: int | None = None,
    max_retries: int = 100,
    *,
    target_antichain_size: int | None = None,
    slack: int = 0,
    deficit: int = 1,
    check_nontriviality: bool = False,
    prefer_general_small: bool = False,
    varied_ends: bool = False,
    randomize_trap_shape: bool = False,
) -> tuple[dict, dict]:
    """
    Return (certified SAT dict, certified UNSAT dict) for a parallel_workflow_cover puzzle.

    Both dicts have sat=True/False respectively. twin_path is not set here; the
    caller should set it before writing to disk.

    varied_ends=True samples random DAGs (never planted traps) and shares entry and exit
    tasks in most of them, so that source and sink counts do not reveal the verdict.

    randomize_trap_shape=True honours both n and target_antichain_size: it builds a greedy
    trap of exactly that size and width, then rewires it so that its edge, source, sink,
    degree and level counts say little about the width. It cannot be combined with
    varied_ends or prefer_general_small.
    """
    _validate_slack_deficit_params(slack, deficit, check_nontriviality)
    if randomize_trap_shape:
        if target_antichain_size is None:
            raise ValueError("randomize_trap_shape=True requires target_antichain_size")
        if varied_ends or prefer_general_small:
            raise ValueError(
                "randomize_trap_shape=True cannot be combined with varied_ends or "
                "prefer_general_small"
            )
        sat_dict, twin, result_unsat = _synthesize_core_targeted_nontrivial(
            target_antichain_size,
            seed,
            slack,
            deficit,
            check_nontriviality,
            randomized_n=n,
            max_retries=max_retries,
        )
    elif target_antichain_size is not None:
        if slack == 0 and deficit == 1 and not check_nontriviality:
            sat_dict, twin, result_unsat = _synthesize_core_targeted(
                target_antichain_size, seed
            )
        else:
            sat_dict, twin, result_unsat = _synthesize_core_targeted_nontrivial(
                target_antichain_size, seed, slack, deficit, check_nontriviality
            )
    else:
        sat_dict, twin, result_unsat = _synthesize_core(
            n,
            seed,
            max_retries,
            slack=slack,
            deficit=deficit,
            check_nontriviality=check_nontriviality,
            prefer_general_small=prefer_general_small,
            varied_ends=varied_ends,
        )
    unsat_dict = _certify_unsat(twin, result_unsat)
    CertifiedParallelWorkflowCoverSpec.model_validate(unsat_dict)
    return sat_dict, unsat_dict


def _prepare_output_paths(stem: str, custom_output: str | None) -> tuple["Path", "Path"]:
    if custom_output is not None:
        if not custom_output.strip():
            raise ValueError("custom_output must be a non-empty path")
        sat_path = Path(custom_output)
        sat_path.parent.mkdir(parents=True, exist_ok=True)
        unsat_path = sat_path.with_name(sat_path.stem + "_unsat.json")
        return sat_path, unsat_path
    out_dir = output_root() / "generated" / "parallel_workflow_cover"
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
    """Build CLI argument parser for parallel_workflow_cover synthesis."""
    _ = cfg
    parser = argparse.ArgumentParser(
        description="Synthesize a certified parallel_workflow_cover puzzle."
    )
    parser.add_argument(
        "--n",
        type=int,
        default=3,
        help="Number of tasks (entities). Default: 3.",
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
    """CLI entry point for parallel_workflow_cover synthesis."""
    args, json_mode, code = parse_args_json_aware(build_parser(), argv)
    if args is None:
        return code

    try:
        sat_spec, unsat_spec = synthesize_pair(
            n=args.n, seed=args.seed, max_retries=args.max_retries
        )
        stem = f"n{args.n}"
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
                "theory": "parallel_workflow_cover",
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
