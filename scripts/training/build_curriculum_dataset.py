"""Stratified curriculum training batch builder for single theories and MacroDAGs."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import tempfile
from pathlib import Path
from typing import Any

from cspgen._paths import data_root, output_root
from generators.binary_clause_logic.backward_synthesizer import (
    synthesize_pair as synthesize_binary_clause_logic_pair,
)
from generators.bipartite_vertex_cover.backward_synthesizer import (
    synthesize_pair as synthesize_bipartite_vertex_cover_pair,
)
from generators.critical_path_scheduling.backward_synthesizer import (
    synthesize_pair as synthesize_critical_path_scheduling_pair,
)
from generators.pair_exclusion.backward_synthesizer import (
    synthesize_pair as synthesize_pair_exclusion_pair,
)
from generators.parallel_workflow_cover.backward_synthesizer import (
    _min_trap_nodes as _min_pwc_trap_nodes,
)
from generators.parallel_workflow_cover.backward_synthesizer import (
    synthesize_pair as synthesize_parallel_workflow_cover_pair,
)
from generators.step_precedence.backward_synthesizer import (
    synthesize_pair as synthesize_step_precedence_pair,
)
from generators.temporal_clause_logic.backward_synthesizer import (
    synthesize_pair as synthesize_temporal_clause_logic_pair,
)
from generators.weighted_exclusion.backward_synthesizer import (
    synthesize_pair as synthesize_weighted_exclusion_pair,
)
from prose.certify_prose import load_theme_data
from prose.macro_dag_render import build_macro_dag_unit_themes, render_macro_dag
from prose.prose_params import L0_PRESET, L1_PRESET, L2_PRESET, ProseParameters
from prose.template_render import render_deterministic
from scripts.macro_dag.synthesize_dag import synthesize_dag
from scripts.training._macro_dag_training_adapters import prepare_training_skeleton
from theories.dedup import DedupIndex, SpecFingerprint
from verifiers.rlvr_reward import (
    DEFAULT_SYSTEM_PROMPT,
    format_training_prompt,
    to_rlvr_example,
    to_sft_chat_example,
)

_REPO_ROOT = data_root()

SCALAR_THEORIES: tuple[str, ...] = (
    "critical_path_scheduling",
    "weighted_exclusion",
    "parallel_workflow_cover",
    "bipartite_vertex_cover",
    "pair_exclusion",
)
STRUCTURAL_THEORIES: tuple[str, ...] = (
    "step_precedence",
    "binary_clause_logic",
    "temporal_clause_logic",
)
ALL_SINGLE_THEORIES: tuple[str, ...] = SCALAR_THEORIES + STRUCTURAL_THEORIES
MACRO_DAG_MOTIFS: tuple[str, ...] = (
    "linear_2",
    "chain_deep",
    "fan_out",
    "parallel_chains",
    "fan_in",
    "diamond",
    "skip",
    "n_shape",
    "hourglass",
    "negative_scale",
)
LEGACY_MACRO_DAG_MOTIFS: tuple[str, ...] = ("linear", "converging")
_ALL_VALID_MOTIFS: frozenset[str] = frozenset(MACRO_DAG_MOTIFS) | frozenset(
    LEGACY_MACRO_DAG_MOTIFS
)

_MOTIF_SKELETONS: dict[str, tuple[str, ...]] = {
    "linear_2": (
        "configs/macro_dag/linear_t11_t12b.json",
        "configs/macro_dag/linear_t21_t22a.json",
        "configs/macro_dag/linear_min_t12_t22a.json",
        "configs/macro_dag/antichain_t22b_t12.json",
        "configs/macro_dag/linear_t31_t11.json",
        "configs/macro_dag/linear_t31_t12.json",
        "configs/macro_dag/linear_t32_t11.json",
        "configs/macro_dag/proposition_count_t31_t22b.json",
    ),
    "chain_deep": (
        "configs/macro_dag/chain3_t11_t22b_t12b.json",
        "configs/macro_dag/chain4_t31_t22b_t11_t12b.json",
        "configs/macro_dag/antichain_cover_t22b_t11_t12_synth.json",
    ),
    "fan_out": (
        "configs/macro_dag/fan_out_t22b_t11_t12b.json",
        "configs/macro_dag/fan_out_t31_t11_t22b.json",
    ),
    "parallel_chains": ("configs/macro_dag/parallel_t11_t12b__t21_t22a.json",),
    "fan_in": ("configs/macro_dag/fan_in_t11_t21_t22a.json",),
    "diamond": ("configs/macro_dag/diamond_t22b_t11_t21_t22a.json",),
    "skip": ("configs/macro_dag/skip_t11_t21_t22a.json",),
    "n_shape": ("configs/macro_dag/n_shape_t22b_t11_t22a_t12b.json",),
    "hourglass": ("configs/macro_dag/hourglass_t31_t11_t22b_t22a_t12b.json",),
    "negative_scale": (
        "configs/macro_dag/budget_t21_t22a.json",
        "configs/macro_dag/budget_t12_t22a.json",
        "configs/macro_dag/budget_t31_t22b.json",
    ),
    # Legacy aliases retained for backward compatibility.
    "linear": (
        "configs/macro_dag/linear_t11_t12b.json",
        "configs/macro_dag/linear_t21_t22a.json",
        "configs/macro_dag/chain3_t11_t22b_t12b.json",
    ),
    "converging": ("configs/macro_dag/fan_in_t11_t21_t22a.json",),
}

DEFAULT_SLACK_RANGE: tuple[int, int] = (0, 2)
DEFAULT_DEFICIT_RANGE: tuple[int, int] = (1, 2)
DEFAULT_LEVELS: tuple[int, ...] = (0, 1, 2)
DEFAULT_THEMES: tuple[str, ...] = ("lab_protocol", "logistics", "server_ops")
DEFAULT_BRIDGE_MODES: tuple[str, ...] = ("explicit", "latent")

_LEVEL_PRESETS: dict[int, ProseParameters] = {
    0: L0_PRESET,
    1: L1_PRESET,
    2: L2_PRESET,
}
_VALID_BRIDGE_MODES = frozenset({"explicit", "latent"})
_VALID_EXPORT_FORMATS = frozenset({"raw", "rlvr", "sft_chat"})
_VALID_TWIN_SPLITS = frozenset({"paired", "shuffled", "separate_shards"})
_VALID_SIZE_PROFILES = frozenset({"default", "eval_matched", "frontier"})
# pair_exclusion object counts are drawn without looking at tau, slack or deficit, so they
# say nothing about the verdict. Gate 4 needs n_objects >= 2 * (tau + slack) + 2: 14 is the
# smallest count where tau can vary at the default slack/deficit ranges. Exact search is
# exponential in it (about 4 s per pair at 14 objects, 8 s at 15; minutes at 17).
_PAIR_EXCLUSION_OBJECTS = (14, 14)
_FRONTIER_PAIR_EXCLUSION_OBJECTS = (14, 15)
# At tau = 2 nearly all graphs are the same double star, which DedupIndex accepts once.
_PAIR_EXCLUSION_MIN_TAU = 3
# audit-dataset --verify-oracles enumerates every shortest plan: about 10 s for a million,
# minutes for some puzzles with two million.
_PAIR_EXCLUSION_MAX_SHORTEST_PLANS = 1_250_000
# (vertices, edges beyond the vertex count) for the two small bipartite_vertex_cover
# profiles. Gate 4 confines k to about 3..len(vertices)/2 - 1, and the SAT twin's k is on
# average 2.5 above the UNSAT twin's, so fewer vertices make k / len(vertices) decisive.
_COVER_SIZES = {
    "eval_matched": ((20, 22), (6, 10)),
    "default": ((21, 23), (6, 10)),
}
_FRONTIER_COVER_VERTICES = (24, 26)
_WEIGHTED_ENTITIES = {"eval_matched": (7, 9), "default": (8, 10), "frontier": (16, 18)}
# Minimum degree 3 makes edge count, not tau, drive prompt length: at these edge counts
# L2 prompts stay near 6,800 characters or below (weighted_exclusion: 5,600; it spends
# more per edge because every entity also gets a weight sentence). Every vertex outside
# the cover needs 3 edges into it, so the limit also bounds how small tau can be for a
# given vertex count: with 46 edges, one cut-off on k / len(vertices) decides 88% of twins.
_FRONTIER_MAX_EDGES = {"bipartite_vertex_cover": 58, "weighted_exclusion": 41}
# parallel_workflow_cover: fewest tasks, tasks beyond the smallest trap, spread of the
# task count, and largest worker budget. A wider range of budgets hides the verdict better
# (a cut-off on the budget alone still scores about 0.69, 0.68 and 0.64) but needs more tasks.
_PWC_SIZES: dict[str, tuple[int, int, int, int]] = {
    "eval_matched": (14, 2, 3, 8),
    "default": (16, 2, 5, 10),
    "frontier": (22, 3, 6, 12),
}
# Task, step, proposition counts of the theories whose size ignores slack and deficit.
# Below 14 steps too few step_precedence graphs have a cyclic twin with the same small
# patterns. Frontier temporal_clause_logic, with horizon 4, stays under the synthesizer's
# 60-effective-clause cap: 8 * (4 + 1) = 40.
_FIXED_SIZES: dict[str, dict[str, tuple[int, int]]] = {
    "critical_path_scheduling": {
        "eval_matched": (5, 7), "default": (6, 9), "frontier": (12, 16)
    },
    "step_precedence": {
        "eval_matched": (14, 14), "default": (14, 14), "frontier": (15, 16)
    },
    "binary_clause_logic": {
        "eval_matched": (7, 8), "default": (7, 8), "frontier": (12, 16)
    },
    "temporal_clause_logic": {
        "eval_matched": (4, 4), "default": (4, 4), "frontier": (7, 8)
    },
}
PROMPT_STYLE_SYSTEM_PROMPTS: dict[str, str] = {
    "json_only": DEFAULT_SYSTEM_PROMPT,
    "reasoning_json": (
        "You are a formal problem solver. Reason step by step before answering, "
        "then output ONLY the final valid JSON object inside a ```json ... ``` "
        "code block with no trailing text after the block."
    ),
}


def _cover_min_tau(deficit: int, size_profile: str) -> int:
    """Return the smallest bipartite_vertex_cover optimum a profile draws."""
    # tau = 2 * deficit leaves one rigid family of graphs, recognisable by its hubs. The
    # same holds at tau = 6 with minimum degree 3, where both halves are complete K(3, m).
    return max(7 if size_profile == "frontier" else 5, 2 * deficit + 1)


def _weighted_min_cut(deficit: int, size_profile: str) -> int:
    """Return the smallest weighted_exclusion optimum a profile draws."""
    if size_profile == "frontier":
        return max(14, 2 * deficit + 8)
    return max(4, 2 * deficit + 2)


def _pair_exclusion_min_tau(deficit: int) -> int:
    """Return the smallest pair_exclusion optimum: Gate 4 needs tau - deficit >= tau / 2."""
    return max(_PAIR_EXCLUSION_MIN_TAU, 2 * deficit)


def _size_range(
    theory_name: str, slack: int, deficit: int, size_profile: str
) -> tuple[int, int]:
    """Return the fewest and most nodes a profile requests at this slack and deficit.

    Nodes are vertices, entities, objects or propositions. Every size below is drawn from
    this range, and calibrate-batch uses it to skip profiles that would change nothing.
    """
    if theory_name in _FIXED_SIZES:
        return _FIXED_SIZES[theory_name][size_profile]
    if theory_name == "bipartite_vertex_cover":
        n_min, n_max = (
            _FRONTIER_COVER_VERTICES
            if size_profile == "frontier"
            else _COVER_SIZES[size_profile][0]
        )
        # Large slack or deficit values raise every profile; the offsets keep their order.
        needed = 2 * (_cover_min_tau(deficit, size_profile) + slack + 1)
        needed += {"default": 1, "frontier": 4}.get(size_profile, 0)
        return max(n_min, needed), max(n_max, needed + n_max - n_min)
    if theory_name == "weighted_exclusion":
        n_min, n_max = _WEIGHTED_ENTITIES[size_profile]
        # Keep at least 8 possible optima when a large slack or deficit raises the floor.
        needed = -(-2 * (_weighted_min_cut(deficit, size_profile) + slack + 9) // 5)
        n_min = max(n_min, needed)
        return n_min, max(n_max, n_min + 2)
    if theory_name == "pair_exclusion":
        n_min, n_max = (
            _FRONTIER_PAIR_EXCLUSION_OBJECTS
            if size_profile == "frontier"
            else _PAIR_EXCLUSION_OBJECTS
        )
        # Large user-supplied slack or deficit needs more objects than the profile draws.
        needed = 2 * (_pair_exclusion_min_tau(deficit) + slack) + 2
        return max(n_min, needed), max(n_max, needed)
    if theory_name == "parallel_workflow_cover":
        min_tasks, spare_tasks, spread, _ = _PWC_SIZES[size_profile]
        trap_tasks = max(
            _min_pwc_trap_nodes(width, slack + 1, add_bottleneck=False) or 0
            for width in _parallel_workflow_cover_widths(slack, deficit, size_profile)
        )
        n_min = max(min_tasks, trap_tasks + spare_tasks)
        return n_min, n_min + spread
    raise ValueError(f"Unknown single theory: {theory_name!r}")


def _draw_optimum(rng: random.Random, low: int, high: int, top: int) -> int:
    """Draw tau from [low, high], where `top` is `high` at slack 0.

    A SAT bound can reach `top` and an UNSAT bound can fall below `low`, so mid-range
    optima put SAT bounds high and UNSAT bounds low. On short ranges, drawing the two
    ends more often mixes the bounds better than a uniform draw does.
    """
    ends_share = {4: 0.7, 5: 0.4}.get(top - low, 1.0 if top - low < 4 else 0.3)
    if rng.random() < ends_share:
        return rng.choice((low, high))
    return rng.randint(low, high)


def _synthesize_cover_pair(
    rng: random.Random,
    slack: int,
    deficit: int,
    *,
    check_nontriviality: bool,
    seed_val: int,
    size_profile: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Synthesize a bipartite_vertex_cover pair whose size does not depend on tau or k."""
    frontier = size_profile == "frontier"
    low = _cover_min_tau(deficit, size_profile)
    n_vertices = rng.randint(
        *_size_range("bipartite_vertex_cover", slack, deficit, size_profile)
    )
    top = n_vertices // 2 - 1
    if frontier:
        max_edges = _FRONTIER_MAX_EDGES["bipartite_vertex_cover"]
        max_uncovered = (max_edges - deficit - 2) // 3
        low = min(max(low, n_vertices - max_uncovered), top - slack)
    target_tau = _draw_optimum(rng, low, top - slack, top)
    if frontier:
        least = 3 * (n_vertices - target_tau) + deficit + 2
        if n_vertices > _FRONTIER_COVER_VERTICES[1] or deficit > 2:
            # Outside the default ranges the limit does not leave enough edges for the
            # degree floor and the `deficit` disjoint edges that Gate 4 needs in the cover.
            least += 6 + 4 * max(0, deficit - 2)
        n_edges = max(rng.randint(max_edges - 2, max_edges), least)
    else:
        n_edges = n_vertices + rng.randint(*_COVER_SIZES[size_profile][1])
    return synthesize_bipartite_vertex_cover_pair(
        target_tau=target_tau,
        seed=seed_val,
        max_retries=500,
        slack=slack,
        deficit=deficit,
        check_nontriviality=check_nontriviality,
        frontier=frontier,
        n_vertices=n_vertices,
        n_edges=n_edges,
    )


def _synthesize_weighted_pair(
    rng: random.Random,
    slack: int,
    deficit: int,
    *,
    check_nontriviality: bool,
    seed_val: int,
    size_profile: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Synthesize a weighted_exclusion pair whose optimum is a widely varying weight share."""
    frontier = size_profile == "frontier"
    low = _weighted_min_cut(deficit, size_profile)
    n_entities = rng.randint(
        *_size_range("weighted_exclusion", slack, deficit, size_profile)
    )
    total_weight = rng.randint(5 * n_entities, 6 * n_entities)
    if frontier:
        max_conflicts = _FRONTIER_MAX_EDGES["weighted_exclusion"]
        n_conflicts = max(rng.randint(max_conflicts - 2, max_conflicts), 2 * n_entities + 3)
    else:
        # Denser small graphs do not leave room for conflict-free pairs across the sides.
        n_conflicts = n_entities + rng.randint(0, min(5, n_entities - 5))
    return synthesize_weighted_exclusion_pair(
        target_cut_weight=float(rng.randint(low, total_weight // 2 - slack - 1)),
        seed=seed_val,
        slack=float(slack),
        deficit=float(deficit),
        check_nontriviality=check_nontriviality,
        frontier=frontier,
        n_entities=n_entities,
        n_conflicts=n_conflicts,
        total_weight=total_weight,
    )


def _synthesize_sized_pair_exclusion_pair(
    rng: random.Random,
    slack: int,
    deficit: int,
    *,
    object_range: tuple[int, int],
    check_nontriviality: bool,
    seed_val: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Synthesize a pair_exclusion pair whose capacity says little about its verdict.

    The SAT capacity is tau + slack and the UNSAT capacity tau - deficit. With slack, tau is
    the largest that Gate 4 allows. Without slack it is spread, so that capacities 3 to 5
    occur in both twins: a batch with the same tau for these pairs would let a reader who
    estimates tau from the conflicts settle every puzzle. At the default ranges the
    capacity alone guesses about 0.86 of the verdicts, close to the least possible 0.83.
    """
    n_objects = rng.randint(*object_range)
    min_tau = _pair_exclusion_min_tau(deficit)
    max_tau = max(min_tau, (n_objects - 2) // 2 - slack)
    target_tau = max_tau
    if slack == 0 and max_tau > min_tau:
        choices, weights = (
            ((min_tau, min_tau + 1, max_tau), (4, 3, 3))
            if deficit == 1
            else ((min_tau, min_tau + 1), (7, 3))
        )
        target_tau = rng.choices(choices, weights)[0]
    # Large user-supplied slack or deficit needs more objects than the profile draws. Each
    # solve is then too slow to throw away a pair for its number of plans.
    required_objects = 2 * (target_tau + slack) + 2
    limit_plans = required_objects <= n_objects
    return synthesize_pair_exclusion_pair(
        target_tau=target_tau,
        n_objects=max(n_objects, required_objects),
        target_N_paths=(1, _PAIR_EXCLUSION_MAX_SHORTEST_PLANS) if limit_plans else None,
        budget=400,
        seed=seed_val,
        slack=slack,
        deficit=deficit,
        check_nontriviality=check_nontriviality,
        varied_degrees=True,
    )


def _synthesize_frontier_scalar_theory_pair(
    theory_name: str,
    rng: random.Random,
    slack: int,
    deficit: int,
    *,
    check_nontriviality: bool,
    seed_val: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Synthesize one frontier-sized SAT+UNSAT pair for a scalar-bounded single theory.

    _synthesize_cover_pair and _synthesize_weighted_pair handle bipartite_vertex_cover and
    weighted_exclusion for every profile. Those two and pair_exclusion are always Gate 4
    clean under frontier, even with check_nontriviality=False.
    """
    if theory_name == "critical_path_scheduling":
        # Gate 4 needs critical_path - deficit >= max(durations), here up to 8.
        critical_path_min = max(20, 12 + deficit)
        return synthesize_critical_path_scheduling_pair(
            target_n=rng.randint(*_FIXED_SIZES[theory_name]["frontier"]),
            target_critical_path_min=critical_path_min,
            target_critical_path_max=critical_path_min + 16,
            duration_range=(1, 8),
            budget=500,
            seed=seed_val,
            slack=slack,
            deficit=deficit,
            check_nontriviality=check_nontriviality,
        )
    if theory_name == "pair_exclusion":
        return _synthesize_sized_pair_exclusion_pair(
            rng,
            slack,
            deficit,
            object_range=_FRONTIER_PAIR_EXCLUSION_OBJECTS,
            check_nontriviality=True,
            seed_val=seed_val,
        )
    raise ValueError(f"Unknown scalar theory: {theory_name!r}")


def _staggered_optima(min_bound: int, max_bound: int, slack: int, deficit: int) -> list[int]:
    """Return optima whose UNSAT and SAT bounds hide the verdict within [min_bound, max_bound].

    A pair's two bounds lie step = slack + deficit apart. Optima that are whole steps apart
    make one pair's SAT bound another pair's UNSAT bound, so only the lowest and highest
    bounds hint at the verdict. max_bound is raised if not even one step fits.
    """
    step = slack + deficit
    steps, offsets = divmod(max(max_bound - min_bound, step), step)
    return [
        min_bound + offset + step * i + deficit
        for offset in range(offsets + 1)
        for i in range(steps)
    ]


def _parallel_workflow_cover_widths(slack: int, deficit: int, size_profile: str) -> list[int]:
    """Return the widths a profile draws from."""
    # Gate 4b needs an UNSAT budget of 2. Gate 4a needs a greedy gap of slack + 1, and a
    # trap of width w reaches at most 2 * (w // 2).
    min_workers = max(2, 2 * ((slack + 2) // 2) - deficit)
    max_workers = max(_PWC_SIZES[size_profile][3], min_workers + 2 * (slack + deficit))
    return _staggered_optima(min_workers, max_workers, slack, deficit)


def _parallel_workflow_cover_size(
    rng: random.Random, slack: int, deficit: int, size_profile: str
) -> tuple[int, int]:
    """Draw a task count and, independently of it, a width."""
    n = rng.randint(*_size_range("parallel_workflow_cover", slack, deficit, size_profile))
    return n, rng.choice(_parallel_workflow_cover_widths(slack, deficit, size_profile))


def _synthesize_scalar_theory_pair(
    theory_name: str,
    rng: random.Random,
    slack: int,
    deficit: int,
    *,
    check_nontriviality: bool,
    sub_seed: int | None = None,
    size_profile: str = "eval_matched",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Synthesize one SAT+UNSAT pair for a scalar-bounded single theory."""
    seed_val = rng.randint(0, 2**31 - 1) if sub_seed is None else sub_seed
    bipartite = {
        "bipartite_vertex_cover": _synthesize_cover_pair,
        "weighted_exclusion": _synthesize_weighted_pair,
    }.get(theory_name)
    if bipartite is not None:
        return bipartite(
            rng,
            slack,
            deficit,
            check_nontriviality=check_nontriviality,
            seed_val=seed_val,
            size_profile=size_profile,
        )
    if theory_name == "parallel_workflow_cover":
        n, width = _parallel_workflow_cover_size(rng, slack, deficit, size_profile)
        return synthesize_parallel_workflow_cover_pair(
            n=n,
            target_antichain_size=width,
            seed=seed_val,
            slack=slack,
            deficit=deficit,
            check_nontriviality=check_nontriviality,
            randomize_trap_shape=True,
        )
    if size_profile == "frontier":
        return _synthesize_frontier_scalar_theory_pair(
            theory_name,
            rng,
            slack,
            deficit,
            check_nontriviality=check_nontriviality,
            seed_val=seed_val,
        )
    if theory_name == "critical_path_scheduling":
        target_n = rng.randint(*_FIXED_SIZES[theory_name][size_profile])
        max_deadline = 14 if size_profile == "eval_matched" else 18
        # 4 is the longest duration, which Gate 4 requires as the shortest deadline.
        critical_path = rng.choice(_staggered_optima(4, max_deadline, slack, deficit))
        return synthesize_critical_path_scheduling_pair(
            target_n=target_n,
            target_critical_path_min=critical_path,
            target_critical_path_max=critical_path,
            duration_range=(1, 4),
            budget=500,
            seed=seed_val,
            slack=slack,
            deficit=deficit,
            check_nontriviality=check_nontriviality,
        )
    if theory_name == "pair_exclusion":
        return _synthesize_sized_pair_exclusion_pair(
            rng,
            slack,
            deficit,
            object_range=_PAIR_EXCLUSION_OBJECTS,
            check_nontriviality=check_nontriviality,
            seed_val=seed_val,
        )
    raise ValueError(f"Unknown scalar theory: {theory_name!r}")


def _synthesize_structural_theory_pair(
    theory_name: str,
    rng: random.Random,
    *,
    sub_seed: int | None = None,
    size_profile: str = "eval_matched",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Synthesize one SAT+UNSAT pair for a structural single theory."""
    seed_val = rng.randint(0, 2**31 - 1) if sub_seed is None else sub_seed
    n = rng.randint(*_size_range(theory_name, 0, 1, size_profile))
    if theory_name == "step_precedence":
        return synthesize_step_precedence_pair(
            target_n=n,
            target_N_ord=(2, 1000),
            budget=500,
            seed=seed_val,
            balanced_twin=True,
            degree_matched_twin=True,
        )
    if theory_name == "binary_clause_logic":
        return synthesize_binary_clause_logic_pair(
            n=n,
            budget=500,
            seed=seed_val,
            balanced_twin=True,
            mirrored_twins=True,
        )
    if theory_name == "temporal_clause_logic":
        horizon = 4 if size_profile == "frontier" else rng.randint(2, 3)
        return synthesize_temporal_clause_logic_pair(
            n=n,
            horizon=horizon,
            budget=500,
            seed=seed_val,
            balanced_twin=True,
            mirrored_twins=True,
        )
    raise ValueError(f"Unknown structural theory: {theory_name!r}")


def _synthesize_macro_dag_pair(
    motif: str,
    skeleton_rel: str,
    pair_idx: int,
    sub_seed: int,
    slack_range: tuple[int, int],
    deficit_range: tuple[int, int],
    *,
    check_nontriviality: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Synthesize a training-mode SAT+UNSAT MacroDAG pair inside a temporary dir."""
    skeleton_path = _REPO_ROOT / skeleton_rel
    raw_skeleton = json.loads(skeleton_path.read_text(encoding="utf-8"))
    adapted_skeleton, eff_slack, eff_deficit = prepare_training_skeleton(
        skeleton_path,
        raw_skeleton,
        sub_seed=sub_seed,
        slack_range=slack_range,
        deficit_range=deficit_range,
    )
    dag_name = f"{motif}_{pair_idx:04d}"
    with tempfile.TemporaryDirectory() as tmpdir:
        adapted_path = Path(tmpdir) / skeleton_path.name
        adapted_path.write_text(
            json.dumps(adapted_skeleton, indent=2, ensure_ascii=True),
            encoding="utf-8",
        )
        sat_path_str, unsat_path_str = synthesize_dag(
            str(adapted_path),
            name=dag_name,
            seed=sub_seed,
            output_dir=tmpdir,
            mode="training",
            slack_range=eff_slack,
            deficit_range=eff_deficit,
            check_nontriviality=check_nontriviality,
        )
        sat_spec = json.loads(Path(sat_path_str).read_text(encoding="utf-8"))
        unsat_spec = json.loads(Path(unsat_path_str).read_text(encoding="utf-8"))
    if sat_spec.get("sat") is not True or unsat_spec.get("sat") is not False:
        raise ValueError(
            f"MacroDAG {skeleton_rel} produced unexpected sat flags: "
            f"sat={sat_spec.get('sat')!r}, unsat={unsat_spec.get('sat')!r}"
        )
    return sat_spec, unsat_spec


def _select_render_params(
    slice_idx: int,
    pair_idx: int,
    levels: tuple[int, ...],
    themes: tuple[str, ...],
    bridge_modes: tuple[str, ...],
    *,
    is_macro_dag: bool,
) -> tuple[int, str, str | None]:
    """Deterministically assign (level, theme, bridge_mode) across pairs."""
    combined = slice_idx + pair_idx
    level = levels[combined % len(levels)]
    theme = themes[(pair_idx + combined // len(levels)) % len(themes)]
    bridge_idx = combined + (pair_idx // len(levels))
    bridge_mode = bridge_modes[bridge_idx % len(bridge_modes)] if is_macro_dag else None
    return level, theme, bridge_mode


def _render_single_theory_prose(
    spec: dict[str, Any],
    theory_name: str,
    level: int,
    theme: str,
) -> tuple[str, str | None, dict[str, str]]:
    """Render deterministic L0-L2 prose for a single-theory spec and capture name_map."""
    preset = _LEVEL_PRESETS[level]
    theme_used = theme if preset.thematic_naming else None
    theme_data = (
        load_theme_data(theory_name, theme_used, spec, strict=True)
        if preset.thematic_naming and theme_used
        else None
    )
    prose = render_deterministic(spec, preset, theory_name, theme_data=theme_data)
    name_map = dict(theme_data.get("name_map", {})) if isinstance(theme_data, dict) else {}
    return prose, theme_used, name_map


def _render_macro_dag_prose(
    spec: dict[str, Any],
    level: int,
    theme: str,
    bridge_mode: str,
) -> tuple[str, str | None, dict[str, dict[str, str]]]:
    """Render deterministic L0-L2 prose for a MacroDAG spec and capture unit_name_maps."""
    preset = _LEVEL_PRESETS[level]
    theme_used = theme if preset.thematic_naming else None
    unit_themes = (
        build_macro_dag_unit_themes(spec, theme_used, strict=True)
        if theme_used is not None
        else None
    )
    prose = render_macro_dag(
        spec,
        preset,
        unit_themes=unit_themes,
        hide_bridge_values=(bridge_mode == "latent"),
    )
    unit_name_maps = (
        {uid: dict(td.get("name_map", {})) for uid, td in unit_themes.items()}
        if unit_themes is not None
        else {}
    )
    return prose, theme_used, unit_name_maps


def _build_record(
    *,
    pair_id: str,
    kind: str,
    theory_name: str,
    motif: str | None,
    is_sat: bool,
    level: int,
    theme_used: str | None,
    bridge_mode: str | None,
    prose: str,
    spec: dict[str, Any],
    fp: SpecFingerprint,
    seed: int,
    sub_seed: int,
    has_scalar_bound: bool,
    slack: int | None,
    deficit: int | None,
    check_nontriviality: bool,
    skeleton_name: str | None,
    sink_slack: dict[str, int] | None,
    sink_deficit: dict[str, int] | None,
) -> dict[str, Any]:
    """Assemble one training dataset record matching schema_version='1'."""
    return {
        "schema_version": "1",
        "record_id": f"{pair_id}_{'sat' if is_sat else 'unsat'}",
        "pair_id": pair_id,
        "kind": kind,
        "theory": theory_name,
        "motif": motif,
        "sat": is_sat,
        "level": level,
        "theme": theme_used,
        "bridge_mode": bridge_mode,
        "prose": prose,
        "spec": spec,
        "dedup_hash": fp.dedup_hash,
        "structure_hash": fp.structure_hash,
        "exact_hash": fp.exact_hash,
        "unit_hashes": fp.unit_hashes,
        "curriculum_metadata": {
            "mode": "training",
            "seed": seed,
            "sub_seed": sub_seed,
            "has_scalar_bound": has_scalar_bound,
            "slack": slack,
            "deficit": deficit,
            "check_nontriviality": check_nontriviality,
            "level": level,
            "theme": theme_used,
            "bridge_mode": bridge_mode,
            "motif": motif,
            "skeleton": skeleton_name,
            "sink_slack": sink_slack,
            "sink_deficit": sink_deficit,
        },
    }


def _finalize_record(
    raw_record: dict[str, Any],
    *,
    name_map: dict[str, str] | None,
    unit_name_maps: dict[str, dict[str, str]] | None,
    include_rlvr_fields: bool,
    export_format: str,
    require_unsat_cert: bool,
    prompt_style: str = "json_only",
) -> dict[str, Any]:
    """Attach optional RLVR fields or convert record into rlvr/sft_chat export format."""
    if export_format == "raw" and not include_rlvr_fields:
        return raw_record

    system_prompt = PROMPT_STYLE_SYSTEM_PROMPTS[prompt_style]
    enriched = {
        **raw_record,
        "name_map": name_map,
        "unit_name_maps": unit_name_maps,
        "require_unsat_cert": require_unsat_cert,
    }
    if export_format == "raw":
        rlvr_ex = to_rlvr_example(
            enriched,
            require_unsat_cert=require_unsat_cert,
            system_prompt=system_prompt,
            prompt_style=prompt_style,
        )
        user_msg = rlvr_ex["prompt"][1]["content"]
        enriched["prompt"] = user_msg
        enriched["prompt_style"] = prompt_style
        enriched["oracle_response"] = rlvr_ex["oracle_response"]
        return enriched

    provenance = {
        "pair_id": raw_record["pair_id"],
        "bridge_mode": raw_record["bridge_mode"],
        "dedup_hash": raw_record["dedup_hash"],
        "structure_hash": raw_record["structure_hash"],
        "exact_hash": raw_record["exact_hash"],
        "skeleton": raw_record["curriculum_metadata"]["skeleton"],
        "prompt_style": prompt_style,
    }
    if export_format == "rlvr":
        exported = to_rlvr_example(
            enriched,
            require_unsat_cert=require_unsat_cert,
            system_prompt=system_prompt,
            prompt_style=prompt_style,
        )
    else:
        exported = to_sft_chat_example(
            enriched,
            require_unsat_cert=require_unsat_cert,
            system_prompt=system_prompt,
            prompt_style=prompt_style,
        )
    exported["metadata"].update(provenance)
    return exported


def _record_is_sat(record: dict[str, Any]) -> bool:
    """Return True iff record represents a SAT instance across raw/rlvr/sft_chat formats."""
    sat_val = record.get("sat")
    if type(sat_val) is bool:
        return sat_val
    meta = record.get("metadata")
    if isinstance(meta, dict) and type(meta.get("expected_sat")) is bool:
        return bool(meta["expected_sat"])
    gt = record.get("ground_truth")
    if isinstance(gt, dict) and type(gt.get("expected_sat")) is bool:
        return bool(gt["expected_sat"])
    raise ValueError("Record missing boolean sat / expected_sat flag")


def _record_pair_id(record: dict[str, Any]) -> str:
    """Return pair_id across raw/rlvr/sft_chat formats."""
    pair_id = record.get("pair_id")
    if isinstance(pair_id, str) and pair_id:
        return pair_id
    meta = record.get("metadata")
    if isinstance(meta, dict):
        meta_pid = meta.get("pair_id")
        if isinstance(meta_pid, str) and meta_pid:
            return meta_pid
    raise ValueError("Record missing pair_id")


def _shuffle_without_adjacent_twins(
    records: list[dict[str, Any]],
    seed: int,
) -> list[dict[str, Any]]:
    """Deterministically shuffle records and break adjacent same-pair_id twins when len >= 4."""
    result = list(records)
    shuffle_rng = random.Random(seed * 1_000_003 + 17)
    shuffle_rng.shuffle(result)
    if len(result) < 4:
        return result

    for idx in range(1, len(result)):
        pid = _record_pair_id(result[idx])
        if pid != _record_pair_id(result[idx - 1]):
            continue
        swap_idx = next(
            (
                j
                for j in range(idx + 1, len(result))
                if _record_pair_id(result[j]) != pid
                and (j == len(result) - 1 or _record_pair_id(result[j + 1]) != pid)
            ),
            None,
        )
        if swap_idx is None:
            swap_idx = next(
                (
                    j
                    for j in range(idx + 1, len(result))
                    if _record_pair_id(result[j]) != pid
                ),
                None,
            )
        if swap_idx is None:
            swap_idx = next(
                j
                for j in range(idx - 1)
                if _record_pair_id(result[j]) != pid
                and (j == 0 or _record_pair_id(result[j - 1]) != pid)
                and _record_pair_id(result[j + 1]) != pid
            )
        result[idx], result[swap_idx] = result[swap_idx], result[idx]
    return result


def _render_single_pair(
    sat_spec: dict[str, Any],
    unsat_spec: dict[str, Any],
    *,
    pair_id: str,
    theory_name: str,
    level: int,
    theme: str,
    require_unsat_cert: bool,
    prompt_style: str,
) -> tuple[list[tuple[bool, dict[str, Any], str, str | None, dict[str, str]]], int]:
    """Render both twins and return them with the length of the longer user prompt."""
    longest = 0
    rendered: list[tuple[bool, dict[str, Any], str, str | None, dict[str, str]]] = []
    for is_sat, spec in ((True, sat_spec), (False, unsat_spec)):
        prose, theme_used, name_map = _render_single_theory_prose(
            spec, theory_name, level, theme
        )
        prompt_text = format_training_prompt(
            {
                "record_id": f"{pair_id}_{'sat' if is_sat else 'unsat'}",
                "kind": "single_theory",
                "theory": theory_name,
                "level": level,
                "prose": prose,
                "spec": spec,
                "sat": is_sat,
                "name_map": name_map,
            },
            require_unsat_cert=require_unsat_cert,
            prompt_style=prompt_style,
        )
        longest = max(longest, len(prompt_text))
        rendered.append((is_sat, spec, prose, theme_used, name_map))
    return rendered, longest


def _generate_single_theory_slice(
    theory_name: str,
    slice_idx: int,
    pairs_per_theory: int,
    *,
    rng: random.Random,
    dedup_index: DedupIndex,
    seed: int,
    slack_range: tuple[int, int],
    deficit_range: tuple[int, int],
    levels: tuple[int, ...],
    themes: tuple[str, ...],
    bridge_modes: tuple[str, ...],
    max_attempts_per_pair: int,
    check_nontriviality: bool,
    include_rlvr_fields: bool = False,
    export_format: str = "raw",
    require_unsat_cert: bool = True,
    prompt_style: str = "json_only",
    size_profile: str = "eval_matched",
    max_prompt_chars: int | None = None,
) -> list[dict[str, Any]]:
    """Synthesize, deduplicate, and render all SAT+UNSAT pairs for one single theory."""
    records: list[dict[str, Any]] = []
    has_scalar_bound = theory_name in SCALAR_THEORIES
    for pair_idx in range(pairs_per_theory):
        level, theme, _ = _select_render_params(
            slice_idx, pair_idx, levels, themes, bridge_modes, is_macro_dag=False
        )
        pair_id = f"single_{theory_name}_{pair_idx:04d}"
        chosen: tuple[
            dict[str, Any],
            dict[str, Any],
            SpecFingerprint,
            SpecFingerprint,
            int,
            int | None,
            int | None,
            list[tuple[bool, dict[str, Any], str, str | None, dict[str, str]]] | None,
        ] | None = None
        too_long: list[int] = []
        for _attempt in range(max_attempts_per_pair):
            sub_seed = rng.randint(0, 2**31 - 1)
            slack = rng.randint(slack_range[0], slack_range[1]) if has_scalar_bound else None
            deficit = rng.randint(deficit_range[0], deficit_range[1]) if has_scalar_bound else None
            try:
                if has_scalar_bound and slack is not None and deficit is not None:
                    sat_spec, unsat_spec = _synthesize_scalar_theory_pair(
                        theory_name,
                        rng,
                        slack,
                        deficit,
                        check_nontriviality=check_nontriviality,
                        sub_seed=sub_seed,
                        size_profile=size_profile,
                    )
                else:
                    sat_spec, unsat_spec = _synthesize_structural_theory_pair(
                        theory_name,
                        rng,
                        sub_seed=sub_seed,
                        size_profile=size_profile,
                    )
            except (ValueError, RuntimeError):
                continue

            pre_rendered = None
            if max_prompt_chars is not None:
                pre_rendered, longest = _render_single_pair(
                    sat_spec,
                    unsat_spec,
                    pair_id=pair_id,
                    theory_name=theory_name,
                    level=level,
                    theme=theme,
                    require_unsat_cert=require_unsat_cert,
                    prompt_style=prompt_style,
                )
                if longest > max_prompt_chars:
                    too_long.append(longest)
                    continue

            accepted, sat_fp, unsat_fp = dedup_index.register_pair(sat_spec, unsat_spec)
            if not accepted:
                continue
            chosen = (
                sat_spec,
                unsat_spec,
                sat_fp,
                unsat_fp,
                sub_seed,
                slack,
                deficit,
                pre_rendered,
            )
            break

        if chosen is None:
            message = (
                f"Failed to synthesize unique pair {pair_idx} for theory {theory_name!r} "
                f"within max_attempts_per_pair={max_attempts_per_pair}"
            )
            if too_long:
                message += (
                    f": {len(too_long)} attempts were rejected because a level {level} prompt "
                    f"was longer than max_prompt_chars={max_prompt_chars}. The shortest of "
                    f"these pairs needs {min(too_long)} characters. Raise the limit, or choose "
                    f"a smaller size_profile or a lower level"
                )
            raise RuntimeError(message)

        sat_spec, unsat_spec, sat_fp, unsat_fp, sub_seed, slack, deficit, pre_rendered = chosen
        pair_items = (
            [
                (is_sat, spec, sat_fp if is_sat else unsat_fp, prose, theme_used, name_map)
                for is_sat, spec, prose, theme_used, name_map in pre_rendered
            ]
            if pre_rendered is not None
            else [
                (
                    is_sat,
                    spec,
                    fp,
                    *_render_single_theory_prose(spec, theory_name, level, theme),
                )
                for is_sat, spec, fp in ((True, sat_spec, sat_fp), (False, unsat_spec, unsat_fp))
            ]
        )
        for is_sat, spec, fp, prose, theme_used, name_map in pair_items:
            raw_rec = _build_record(
                pair_id=pair_id,
                kind="single_theory",
                theory_name=theory_name,
                motif=None,
                is_sat=is_sat,
                level=level,
                theme_used=theme_used,
                bridge_mode=None,
                prose=prose,
                spec=spec,
                fp=fp,
                seed=seed,
                sub_seed=sub_seed,
                has_scalar_bound=has_scalar_bound,
                slack=slack,
                deficit=deficit,
                check_nontriviality=check_nontriviality,
                skeleton_name=None,
                sink_slack=None,
                sink_deficit=None,
            )
            records.append(
                _finalize_record(
                    raw_rec,
                    name_map=name_map,
                    unit_name_maps=None,
                    include_rlvr_fields=include_rlvr_fields,
                    export_format=export_format,
                    require_unsat_cert=require_unsat_cert,
                    prompt_style=prompt_style,
                )
            )
    return records


def _generate_macro_dag_slice(
    motif: str,
    slice_idx: int,
    pairs_per_motif: int,
    *,
    rng: random.Random,
    dedup_index: DedupIndex,
    seed: int,
    slack_range: tuple[int, int],
    deficit_range: tuple[int, int],
    levels: tuple[int, ...],
    themes: tuple[str, ...],
    bridge_modes: tuple[str, ...],
    max_attempts_per_pair: int,
    check_nontriviality: bool,
    include_rlvr_fields: bool = False,
    export_format: str = "raw",
    require_unsat_cert: bool = True,
    prompt_style: str = "json_only",
) -> list[dict[str, Any]]:
    """Synthesize, deduplicate, and render all SAT+UNSAT pairs for one MacroDAG motif."""
    records: list[dict[str, Any]] = []
    skeletons = _MOTIF_SKELETONS[motif]
    for pair_idx in range(pairs_per_motif):
        skeleton_rel = skeletons[pair_idx % len(skeletons)]
        skeleton_name = Path(skeleton_rel).name
        chosen: tuple[dict[str, Any], dict[str, Any], SpecFingerprint, SpecFingerprint, int] | None = None
        for _attempt in range(max_attempts_per_pair):
            sub_seed = rng.randint(0, 2**31 - 1)
            try:
                sat_spec, unsat_spec = _synthesize_macro_dag_pair(
                    motif,
                    skeleton_rel,
                    pair_idx,
                    sub_seed,
                    slack_range,
                    deficit_range,
                    check_nontriviality=check_nontriviality,
                )
            except (ValueError, RuntimeError):
                continue
            accepted, sat_fp, unsat_fp = dedup_index.register_pair(sat_spec, unsat_spec)
            if not accepted:
                continue
            chosen = (sat_spec, unsat_spec, sat_fp, unsat_fp, sub_seed)
            break

        if chosen is None:
            raise RuntimeError(
                f"Failed to synthesize unique pair {pair_idx} for motif {motif!r} "
                f"(skeleton={skeleton_rel}) within max_attempts_per_pair={max_attempts_per_pair}"
            )

        sat_spec, unsat_spec, sat_fp, unsat_fp, sub_seed = chosen
        level, theme, bridge_mode = _select_render_params(
            slice_idx, pair_idx, levels, themes, bridge_modes, is_macro_dag=True
        )
        assert bridge_mode is not None  # noqa: S101 - guaranteed when is_macro_dag=True
        pair_id = f"macro_dag_{motif}_{pair_idx:04d}"
        for is_sat, spec, fp in ((True, sat_spec, sat_fp), (False, unsat_spec, unsat_fp)):
            prose, theme_used, unit_name_maps = _render_macro_dag_prose(
                spec, level, theme, bridge_mode
            )
            dag_meta = spec.get("curriculum_metadata") or {}
            sink_slack = dag_meta.get("sink_slack")
            sink_deficit = dag_meta.get("sink_deficit")
            raw_rec = _build_record(
                pair_id=pair_id,
                kind="macro_dag",
                theory_name="macro_dag",
                motif=motif,
                is_sat=is_sat,
                level=level,
                theme_used=theme_used,
                bridge_mode=bridge_mode,
                prose=prose,
                spec=spec,
                fp=fp,
                seed=seed,
                sub_seed=sub_seed,
                has_scalar_bound=True,
                slack=None,
                deficit=None,
                check_nontriviality=check_nontriviality,
                skeleton_name=skeleton_name,
                sink_slack=sink_slack,
                sink_deficit=sink_deficit,
            )
            records.append(
                _finalize_record(
                    raw_rec,
                    name_map=None,
                    unit_name_maps=unit_name_maps,
                    include_rlvr_fields=include_rlvr_fields,
                    export_format=export_format,
                    require_unsat_cert=require_unsat_cert,
                    prompt_style=prompt_style,
                )
            )
    return records


def _write_shard_group(
    chunk_records: list[dict[str, Any]],
    *,
    out_dir: Path,
    output_format: str,
    shard_size: int,
    prefix: str,
    split_label: str | None = None,
) -> list[dict[str, Any]]:
    """Write a sequence of records into numbered shard files and return shard descriptors."""
    shards: list[dict[str, Any]] = []
    for shard_idx, start in enumerate(range(0, len(chunk_records), shard_size)):
        chunk = chunk_records[start : start + shard_size]
        ext = "jsonl" if output_format == "jsonl" else "json"
        filename = f"{prefix}_{shard_idx:04d}.{ext}"
        if output_format == "jsonl":
            content = "".join(json.dumps(rec, ensure_ascii=True) + "\n" for rec in chunk)
        else:
            content = json.dumps(chunk, indent=2, ensure_ascii=True) + "\n"
        (out_dir / filename).write_text(content, encoding="utf-8")
        sha256 = hashlib.sha256(content.encode("utf-8")).hexdigest()
        entry: dict[str, Any] = {
            "filename": filename,
            "count": len(chunk),
            "sha256": sha256,
        }
        if split_label is not None:
            entry["split"] = split_label
        shards.append(entry)
    return shards


def _write_shards_and_manifest(
    records: list[dict[str, Any]],
    *,
    out_dir: Path,
    output_format: str,
    shard_size: int,
    seed: int,
    held_out_indexed: int,
    theories: tuple[str, ...],
    motifs: tuple[str, ...],
    slack_range: tuple[int, int],
    deficit_range: tuple[int, int],
    levels: tuple[int, ...],
    themes: tuple[str, ...],
    bridge_modes: tuple[str, ...],
    check_nontriviality: bool,
    include_rlvr_fields: bool,
    export_format: str,
    twin_split: str,
    require_unsat_cert: bool,
    prompt_style: str,
    size_profile: str,
    max_prompt_chars: int | None,
    counts_by_slice: dict[str, int],
) -> dict[str, Any]:
    """Write deterministic sharded output files and manifest.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sat_count = sum(1 for r in records if _record_is_sat(r))
    unsat_count = len(records) - sat_count

    if twin_split == "separate_shards":
        sat_list = [r for r in records if _record_is_sat(r)]
        unsat_list = [r for r in records if not _record_is_sat(r)]
        shards = _write_shard_group(
            sat_list,
            out_dir=out_dir,
            output_format=output_format,
            shard_size=shard_size,
            prefix="shard_sat",
            split_label="sat",
        ) + _write_shard_group(
            unsat_list,
            out_dir=out_dir,
            output_format=output_format,
            shard_size=shard_size,
            prefix="shard_unsat",
            split_label="unsat",
        )
    else:
        ordered = (
            _shuffle_without_adjacent_twins(records, seed)
            if twin_split == "shuffled"
            else records
        )
        shards = _write_shard_group(
            ordered,
            out_dir=out_dir,
            output_format=output_format,
            shard_size=shard_size,
            prefix="shard",
        )

    manifest: dict[str, Any] = {
        "schema_version": "1",
        "mode": "training",
        "seed": seed,
        "format": output_format,
        "export_format": export_format,
        "include_rlvr_fields": include_rlvr_fields,
        "twin_split": twin_split,
        "require_unsat_cert": require_unsat_cert,
        "prompt_style": prompt_style,
        "size_profile": size_profile,
        "max_prompt_chars": max_prompt_chars,
        "shard_size": shard_size,
        "total_records": len(records),
        "total_pairs": len(records) // 2,
        "sat_records": sat_count,
        "unsat_records": unsat_count,
        "held_out_indexed": held_out_indexed,
        "theories": list(theories),
        "motifs": list(motifs),
        "slack_range": list(slack_range),
        "deficit_range": list(deficit_range),
        "levels": list(levels),
        "themes": list(themes),
        "bridge_modes": list(bridge_modes),
        "check_nontriviality": check_nontriviality,
        "counts_by_slice": counts_by_slice,
        "shards": shards,
    }
    manifest_text = json.dumps(manifest, indent=2, ensure_ascii=True) + "\n"
    (out_dir / "manifest.json").write_text(manifest_text, encoding="utf-8")
    return manifest


def _validate_slice_selections(
    *,
    theories: tuple[str, ...],
    motifs: tuple[str, ...],
) -> None:
    """Validate single-theory and MacroDAG motif slice selections."""
    unknown_theories = [t for t in theories if t not in ALL_SINGLE_THEORIES]
    if unknown_theories:
        raise ValueError(f"Unknown single theories: {unknown_theories}")
    if len(set(theories)) != len(theories):
        raise ValueError(f"Duplicate theories in configuration: {theories!r}")
    unknown_motifs = [m for m in motifs if m not in _ALL_VALID_MOTIFS]
    if unknown_motifs:
        raise ValueError(f"Unknown MacroDAG motifs: {unknown_motifs}")
    if len(set(motifs)) != len(motifs):
        raise ValueError(f"Duplicate motifs in configuration: {motifs!r}")


def _validate_numeric_and_render_options(
    *,
    pairs_per_theory: int,
    pairs_per_motif: int,
    slack_range: tuple[int, int],
    deficit_range: tuple[int, int],
    levels: tuple[int, ...],
    themes: tuple[str, ...],
    bridge_modes: tuple[str, ...],
    shard_size: int,
    output_format: str,
    max_attempts_per_pair: int,
    export_format: str,
    twin_split: str,
    prompt_style: str,
) -> None:
    """Validate counts, ranges, export/split modes, and prose render options."""
    if pairs_per_theory < 0 or pairs_per_motif < 0:
        raise ValueError("pairs_per_theory and pairs_per_motif must be >= 0")
    if shard_size < 1:
        raise ValueError(f"shard_size must be >= 1, got {shard_size}")
    if max_attempts_per_pair < 1:
        raise ValueError(f"max_attempts_per_pair must be >= 1, got {max_attempts_per_pair}")
    if output_format not in ("jsonl", "json"):
        raise ValueError(f"output_format must be 'jsonl' or 'json', got {output_format!r}")
    if export_format not in _VALID_EXPORT_FORMATS:
        raise ValueError(
            f"export_format must be one of {sorted(_VALID_EXPORT_FORMATS)}, got {export_format!r}"
        )
    if twin_split not in _VALID_TWIN_SPLITS:
        raise ValueError(
            f"twin_split must be one of {sorted(_VALID_TWIN_SPLITS)}, got {twin_split!r}"
        )
    if prompt_style not in PROMPT_STYLE_SYSTEM_PROMPTS:
        raise ValueError(
            f"prompt_style must be one of {sorted(PROMPT_STYLE_SYSTEM_PROMPTS)}, "
            f"got {prompt_style!r}"
        )
    if len(slack_range) != 2 or slack_range[0] < 0 or slack_range[0] > slack_range[1]:
        raise ValueError(f"Invalid slack_range {slack_range!r}; expected 0 <= lo <= hi")
    if len(deficit_range) != 2 or deficit_range[0] < 1 or deficit_range[0] > deficit_range[1]:
        raise ValueError(f"Invalid deficit_range {deficit_range!r}; expected 1 <= lo <= hi")
    if not levels or any(lvl not in _LEVEL_PRESETS for lvl in levels):
        raise ValueError(f"levels must be non-empty subset of (0, 1, 2), got {levels!r}")
    if not themes or any(not th.strip() for th in themes):
        raise ValueError(f"themes must be non-empty strings, got {themes!r}")
    if not bridge_modes or any(bm not in _VALID_BRIDGE_MODES for bm in bridge_modes):
        raise ValueError(
            f"bridge_modes must be non-empty subset of ('explicit', 'latent'), got {bridge_modes!r}"
        )


def _validate_build_inputs(
    *,
    pairs_per_theory: int,
    pairs_per_motif: int,
    theories: tuple[str, ...],
    motifs: tuple[str, ...],
    slack_range: tuple[int, int],
    deficit_range: tuple[int, int],
    levels: tuple[int, ...],
    themes: tuple[str, ...],
    bridge_modes: tuple[str, ...],
    shard_size: int,
    output_format: str,
    max_attempts_per_pair: int,
    export_format: str,
    twin_split: str,
    prompt_style: str,
    size_profile: str,
    max_prompt_chars: int | None,
) -> None:
    """Validate configuration inputs for build_curriculum_dataset."""
    _validate_slice_selections(theories=theories, motifs=motifs)
    _validate_numeric_and_render_options(
        pairs_per_theory=pairs_per_theory,
        pairs_per_motif=pairs_per_motif,
        slack_range=slack_range,
        deficit_range=deficit_range,
        levels=levels,
        themes=themes,
        bridge_modes=bridge_modes,
        shard_size=shard_size,
        output_format=output_format,
        max_attempts_per_pair=max_attempts_per_pair,
        export_format=export_format,
        twin_split=twin_split,
        prompt_style=prompt_style,
    )
    if size_profile not in _VALID_SIZE_PROFILES:
        raise ValueError(
            f"size_profile must be one of {sorted(_VALID_SIZE_PROFILES)}, got {size_profile!r}"
        )
    if max_prompt_chars is not None and (
        isinstance(max_prompt_chars, bool)
        or not isinstance(max_prompt_chars, int)
        or max_prompt_chars <= 0
    ):
        raise ValueError(
            f"max_prompt_chars must be a positive integer or None, got {max_prompt_chars!r}"
        )


def build_curriculum_dataset(
    *,
    seed: int = 42,
    pairs_per_theory: int = 2,
    pairs_per_motif: int = 2,
    theories: tuple[str, ...] | list[str] | None = None,
    motifs: tuple[str, ...] | list[str] | None = None,
    slack_range: tuple[int, int] = DEFAULT_SLACK_RANGE,
    deficit_range: tuple[int, int] = DEFAULT_DEFICIT_RANGE,
    levels: tuple[int, ...] | list[int] = DEFAULT_LEVELS,
    themes: tuple[str, ...] | list[str] = DEFAULT_THEMES,
    bridge_modes: tuple[str, ...] | list[str] = DEFAULT_BRIDGE_MODES,
    output_dir: str | Path = "generated/training",
    shard_size: int = 500,
    output_format: str = "jsonl",
    max_attempts_per_pair: int = 80,
    check_nontriviality: bool = True,
    include_rlvr_fields: bool = False,
    export_format: str = "raw",
    twin_split: str = "paired",
    require_unsat_cert: bool = True,
    prompt_style: str = "json_only",
    size_profile: str = "eval_matched",
    max_prompt_chars: int | None = None,
) -> dict[str, Any]:
    """Build a stratified, deduplicated L0-L2 training batch and write shards + manifest."""
    resolved_theories = ALL_SINGLE_THEORIES if theories is None else tuple(theories)
    resolved_motifs = MACRO_DAG_MOTIFS if motifs is None else tuple(motifs)
    resolved_levels = tuple(levels)
    resolved_themes = tuple(themes)
    resolved_bridge_modes = tuple(bridge_modes)

    _validate_build_inputs(
        pairs_per_theory=pairs_per_theory,
        pairs_per_motif=pairs_per_motif,
        theories=resolved_theories,
        motifs=resolved_motifs,
        slack_range=slack_range,
        deficit_range=deficit_range,
        levels=resolved_levels,
        themes=resolved_themes,
        bridge_modes=resolved_bridge_modes,
        shard_size=shard_size,
        output_format=output_format,
        max_attempts_per_pair=max_attempts_per_pair,
        export_format=export_format,
        twin_split=twin_split,
        prompt_style=prompt_style,
        size_profile=size_profile,
        max_prompt_chars=max_prompt_chars,
    )

    if max_prompt_chars is not None and pairs_per_motif > 0 and resolved_motifs:
        raise ValueError(
            "max_prompt_chars is not supported for MacroDAG slices; "
            "set pairs_per_motif=0 to cap single-theory prompts only"
        )

    rng = random.Random(seed)
    dedup_index = DedupIndex.from_repo_held_out(_REPO_ROOT)
    records: list[dict[str, Any]] = []
    counts_by_slice: dict[str, int] = {}

    if pairs_per_theory > 0:
        for slice_idx, theory_name in enumerate(resolved_theories):
            slice_records = _generate_single_theory_slice(
                theory_name,
                slice_idx,
                pairs_per_theory,
                rng=rng,
                dedup_index=dedup_index,
                seed=seed,
                slack_range=slack_range,
                deficit_range=deficit_range,
                levels=resolved_levels,
                themes=resolved_themes,
                bridge_modes=resolved_bridge_modes,
                max_attempts_per_pair=max_attempts_per_pair,
                check_nontriviality=check_nontriviality,
                include_rlvr_fields=include_rlvr_fields,
                export_format=export_format,
                require_unsat_cert=require_unsat_cert,
                prompt_style=prompt_style,
                size_profile=size_profile,
                max_prompt_chars=max_prompt_chars,
            )
            counts_by_slice[f"single_theory:{theory_name}"] = len(slice_records)
            records.extend(slice_records)

    if pairs_per_motif > 0:
        for slice_idx, motif in enumerate(resolved_motifs):
            slice_records = _generate_macro_dag_slice(
                motif,
                slice_idx,
                pairs_per_motif,
                rng=rng,
                dedup_index=dedup_index,
                seed=seed,
                slack_range=slack_range,
                deficit_range=deficit_range,
                levels=resolved_levels,
                themes=resolved_themes,
                bridge_modes=resolved_bridge_modes,
                max_attempts_per_pair=max_attempts_per_pair,
                check_nontriviality=check_nontriviality,
                include_rlvr_fields=include_rlvr_fields,
                export_format=export_format,
                require_unsat_cert=require_unsat_cert,
                prompt_style=prompt_style,
            )
            counts_by_slice[f"macro_dag:{motif}"] = len(slice_records)
            records.extend(slice_records)

    out_path = Path(output_dir)
    if not out_path.is_absolute():
        out_path = output_root() / out_path

    return _write_shards_and_manifest(
        records,
        out_dir=out_path,
        output_format=output_format,
        shard_size=shard_size,
        seed=seed,
        held_out_indexed=dedup_index.held_out_count,
        theories=resolved_theories,
        motifs=resolved_motifs,
        slack_range=slack_range,
        deficit_range=deficit_range,
        levels=resolved_levels,
        themes=resolved_themes,
        bridge_modes=resolved_bridge_modes,
        check_nontriviality=check_nontriviality,
        include_rlvr_fields=include_rlvr_fields,
        export_format=export_format,
        twin_split=twin_split,
        require_unsat_cert=require_unsat_cert,
        prompt_style=prompt_style,
        size_profile=size_profile,
        max_prompt_chars=max_prompt_chars,
        counts_by_slice=counts_by_slice,
    )


def _parse_int_range(raw: str, minimum: int) -> tuple[int, int]:
    """Parse an inclusive MIN,MAX range for argparse."""
    try:
        lo, hi = map(int, raw.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected integers MIN,MAX, got {raw!r}") from exc
    if not minimum <= lo <= hi:
        raise argparse.ArgumentTypeError(f"expected {minimum} <= MIN <= MAX, got {raw!r}")
    return lo, hi


def _parse_int_tuple(raw: str, flag_name: str) -> tuple[int, ...]:
    """Parse comma-separated integer list."""
    parts = [p.strip() for p in raw.split(",")]
    if not parts or any(not p for p in parts):
        raise ValueError(f"{flag_name} must be comma-separated integers, got {raw!r}")
    return tuple(int(p) for p in parts)


def _parse_csv_tuple(raw: str | None, flag_name: str) -> tuple[str, ...] | None:
    """Parse optional comma-separated string list (empty string yields empty tuple)."""
    if raw is None:
        return None
    if not raw.strip():
        return ()
    parts = [p.strip() for p in raw.split(",")]
    if any(not p for p in parts):
        raise ValueError(f"{flag_name} contains empty entry: {raw!r}")
    return tuple(parts)


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for the curriculum training batch builder."""
    parser = argparse.ArgumentParser(
        description=(
            "Build a stratified, deduplicated L0-L2 curriculum training dataset "
            "across all 8 Core Suite single theories and 10 MacroDAG motifs."
        )
    )
    parser.add_argument("--seed", type=int, default=42, help="Master RNG seed (default: 42).")
    parser.add_argument(
        "--pairs-per-theory",
        type=int,
        default=2,
        help="SAT+UNSAT pairs per single theory (default: 2).",
    )
    parser.add_argument(
        "--pairs-per-motif",
        type=int,
        default=2,
        help="SAT+UNSAT pairs per MacroDAG motif (default: 2).",
    )
    parser.add_argument(
        "--theories",
        default=None,
        help="Comma-separated subset of single theories (default: all 8).",
    )
    parser.add_argument(
        "--motifs",
        default=None,
        help="Comma-separated subset of MacroDAG motifs (default: all 10).",
    )
    parser.add_argument(
        "--slack-range",
        type=lambda raw: _parse_int_range(raw, minimum=0),
        default="0,2",
        metavar="MIN,MAX",
        help="Inclusive SAT slack range MIN,MAX (default: 0,2).",
    )
    parser.add_argument(
        "--deficit-range",
        type=lambda raw: _parse_int_range(raw, minimum=1),
        default="1,2",
        metavar="MIN,MAX",
        help="Inclusive UNSAT deficit range MIN,MAX (default: 1,2).",
    )
    parser.add_argument(
        "--levels",
        default="0,1,2",
        help="Comma-separated prose difficulty levels in {0,1,2} (default: 0,1,2).",
    )
    parser.add_argument(
        "--themes",
        default="lab_protocol,logistics,server_ops",
        help="Comma-separated narrative themes (default: lab_protocol,logistics,server_ops).",
    )
    parser.add_argument(
        "--bridge-modes",
        default="explicit,latent",
        help="Comma-separated MacroDAG bridge modes in {explicit,latent} (default: explicit,latent).",
    )
    parser.add_argument(
        "--output-dir",
        default="generated/training",
        help="Directory for output shards and manifest.json (default: generated/training).",
    )
    parser.add_argument(
        "--shard-size",
        type=int,
        default=500,
        help="Maximum records per output shard (default: 500).",
    )
    parser.add_argument(
        "--format",
        choices=("jsonl", "json"),
        default="jsonl",
        help="Output shard format: jsonl or json (default: jsonl).",
    )
    parser.add_argument(
        "--max-attempts-per-pair",
        type=int,
        default=80,
        help="Max synthesis+dedup retry attempts per pair slot (default: 80).",
    )
    parser.add_argument(
        "--check-nontriviality",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enforce Gate 4 scalar non-triviality cliffs (default: enabled). "
        "--size-profile frontier always enforces them for bipartite_vertex_cover, "
        "weighted_exclusion and pair_exclusion.",
    )
    parser.add_argument(
        "--include-rlvr-fields",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Attach name_map/unit_name_maps, prompt, and oracle_response in raw mode (default: disabled).",
    )
    parser.add_argument(
        "--export-format",
        choices=("raw", "rlvr", "sft_chat"),
        default="raw",
        help="Record export schema: raw, rlvr, or sft_chat (default: raw).",
    )
    parser.add_argument(
        "--twin-split",
        choices=("paired", "shuffled", "separate_shards"),
        default="paired",
        help="SAT/UNSAT twin arrangement across shards: paired, shuffled, or separate_shards (default: paired).",
    )
    parser.add_argument(
        "--require-unsat-cert",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Require unsat_certificate in RLVR/SFT prompts and oracle responses (default: enabled).",
    )
    parser.add_argument(
        "--prompt-style",
        choices=tuple(PROMPT_STYLE_SYSTEM_PROMPTS),
        default="json_only",
        help="System prompt style for RLVR/SFT exports: json_only or reasoning_json (default: json_only).",
    )
    parser.add_argument(
        "--size-profile",
        choices=sorted(_VALID_SIZE_PROFILES),
        default="eval_matched",
        help=(
            "Single-theory instance size profile: default, eval_matched, or frontier (larger "
            "instances of all 8 theories). MacroDAG unit sizes ignore this flag, because "
            "scaled units would explode prompt length (default: eval_matched)."
        ),
    )
    parser.add_argument(
        "--max-prompt-chars",
        type=int,
        default=None,
        help="Optional hard upper bound on rendered user prompt character count per single-theory twin. Requires --pairs-per-motif 0 (or no MacroDAG motifs).",
    )
    return parser


def _parse_cli_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the curriculum training batch builder."""
    return build_parser().parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for building a stratified curriculum training batch."""
    args = _parse_cli_args(argv)
    theories = _parse_csv_tuple(args.theories, "--theories")
    motifs = _parse_csv_tuple(args.motifs, "--motifs")
    levels = _parse_int_tuple(args.levels, "--levels")
    themes = _parse_csv_tuple(args.themes, "--themes") or ()
    bridge_modes = _parse_csv_tuple(args.bridge_modes, "--bridge-modes") or ()

    manifest = build_curriculum_dataset(
        seed=args.seed,
        pairs_per_theory=args.pairs_per_theory,
        pairs_per_motif=args.pairs_per_motif,
        theories=theories,
        motifs=motifs,
        slack_range=args.slack_range,
        deficit_range=args.deficit_range,
        levels=levels,
        themes=themes,
        bridge_modes=bridge_modes,
        output_dir=args.output_dir,
        shard_size=args.shard_size,
        output_format=args.format,
        max_attempts_per_pair=args.max_attempts_per_pair,
        check_nontriviality=args.check_nontriviality,
        include_rlvr_fields=args.include_rlvr_fields,
        export_format=args.export_format,
        twin_split=args.twin_split,
        require_unsat_cert=args.require_unsat_cert,
        prompt_style=args.prompt_style,
        size_profile=args.size_profile,
        max_prompt_chars=args.max_prompt_chars,
    )
    print(json.dumps({"output_dir": str(args.output_dir), **manifest}, indent=2, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
