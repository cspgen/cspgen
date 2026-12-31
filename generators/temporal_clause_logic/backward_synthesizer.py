"""
Backward synthesizer for temporal_clause_logic puzzles (T3.2).

Constructive temporal forcing strategy:
  1. Sample dimensions (n, horizon) and target trajectory model M with at least
     one non-static temporal flip.
  2. Force step 0 from a single assertion via implications and at least one
     critical-path disjunction.
  3. Propagate steps 1..horizon from step t - 1 parents with at least one
     cross-step implication, optionally adding compatible extra clauses while
     preserving the critical-path disjunction invariant and m_eff <= 60.
  4. Verify unique forced model via _all_variables_forced, construct UNSAT twin,
     run quality gates, cross-check solve_bf when n * (horizon + 1) <= BF_CAP,
     and certify both specs via verify_candidate.
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import random
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import networkx as nx

from cspgen._cli_envelope import emit_json, emit_synthesis_error, parse_args_json_aware
from cspgen._paths import output_root
from theories.base import SolveResult
from theories.temporal_clause_logic.certifying_verifier import verify_candidate
from theories.temporal_clause_logic.solver import (
    TemporalClauseLogicTheory,
    _build_implication_graph,
)
from theories.temporal_clause_logic.solver_bf import BF_CAP, solve_bf
from theories.temporal_clause_logic.spec_models import (
    CertifiedTemporalClauseLogicSpec,
    TemporalClauseLogicSemantics,
)
from verifiers.gates import run_gates

_THEORY = TemporalClauseLogicTheory()
_MIN_N = 2
_MAX_HORIZON = 5
_MAX_EFF_CLAUSES = 60
_MIRRORED_SLOT_BUDGET = 38  # Keeps frontier prompts about as long as before mirroring.
_DEFAULT_N_POOL = (2, 3, 4)
_DEFAULT_HORIZON_POOL = (1, 2, 3)
_MAX_COLLISION_RETRIES = 10_000

_FORMAL_RECORD_KEYS = (
    "Model",
    "true_count",
    "uniqueness_by",
    "contradiction_var",
    "contradiction_step",
    "contradiction_scc",
    "unsat_reason",
    "sat_certificate",
    "unsat_certificate",
)


def _check_strict_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"{name} must be an int (not bool), got {type(value).__name__}"
        )
    return value


def _max_feasible_slots(n: int | None, horizon: int | None) -> int:
    """Return the maximum n * (horizon + 1) slot count achievable under given dimensions."""
    if n is not None and horizon is not None:
        return n * (horizon + 1)
    if n is not None:
        max_h = min(_MAX_HORIZON, _MAX_EFF_CLAUSES // n - 1)
        return n * (max_h + 1)
    if horizon is not None:
        max_n = _MAX_EFF_CLAUSES // (horizon + 1)
        return max_n * (horizon + 1)
    return _MAX_EFF_CLAUSES


def _validate_params(
    n: int | None,
    horizon: int | None,
    budget: int,
    seed: int | None,
    target_true_count: int | None = None,
) -> None:
    if n is not None:
        n_val = _check_strict_int(n, "n")
        if n_val < _MIN_N:
            raise ValueError(f"n must be >= {_MIN_N}, got {n_val}")
    if horizon is not None:
        h_val = _check_strict_int(horizon, "horizon")
        if h_val < 1 or h_val > _MAX_HORIZON:
            raise ValueError(f"horizon must be in 1..{_MAX_HORIZON}, got {h_val}")
    b_val = _check_strict_int(budget, "budget")
    if b_val < 1:
        raise ValueError(f"budget must be >= 1, got {b_val}")
    if seed is not None:
        _check_strict_int(seed, "seed")

    if n is not None and horizon is not None and n * (horizon + 1) > _MAX_EFF_CLAUSES:
        raise ValueError(
            f"infeasible parameters: n * (horizon + 1) = {n * (horizon + 1)} "
            f"exceeds max effective clauses {_MAX_EFF_CLAUSES}"
        )
    if n is not None and horizon is None and n * 2 > _MAX_EFF_CLAUSES:
        raise ValueError(
            f"infeasible parameters: n * 2 = {n * 2} "
            f"exceeds max effective clauses {_MAX_EFF_CLAUSES}"
        )
    if target_true_count is not None:
        tc_val = _check_strict_int(target_true_count, "target_true_count")
        if tc_val < 1:
            raise ValueError(
                f"target_true_count must be >= 1 for temporal_clause_logic "
                f"(non-static trajectory requires at least one True and one False), got {tc_val}"
            )
        max_slots = _max_feasible_slots(n, horizon)
        if tc_val > max_slots - 1:
            raise ValueError(
                f"infeasible target_true_count={tc_val}: exceeds max non-static "
                f"true slots {max_slots - 1} for n={n!r}, horizon={horizon!r}"
            )


def _sample_dimensions_for_target(
    n: int | None,
    horizon: int | None,
    min_slots: int,
    rng: random.Random,
) -> tuple[int, int]:
    """Sample compatible (n, horizon) with min_slots <= n * (horizon + 1) <= _MAX_EFF_CLAUSES."""
    if n is not None and horizon is not None:
        return (n, horizon)
    if n is not None:
        tiers = (
            [hv for hv in _DEFAULT_HORIZON_POOL if min_slots <= n * (hv + 1) <= BF_CAP],
            [hv for hv in range(1, _MAX_HORIZON + 1) if min_slots <= n * (hv + 1) <= BF_CAP],
            [
                hv
                for hv in range(1, _MAX_HORIZON + 1)
                if min_slots <= n * (hv + 1) <= _MAX_EFF_CLAUSES
            ],
        )
        for pool in tiers:
            if pool:
                return (n, rng.choice(pool))
        raise ValueError(f"infeasible target_true_count for n={n}")

    if horizon is not None:
        tiers_n = (
            [nv for nv in _DEFAULT_N_POOL if min_slots <= nv * (horizon + 1) <= BF_CAP],
            [
                nv
                for nv in range(_MIN_N, BF_CAP // (horizon + 1) + 1)
                if min_slots <= nv * (horizon + 1) <= BF_CAP
            ],
            [
                nv
                for nv in range(_MIN_N, _MAX_EFF_CLAUSES // (horizon + 1) + 1)
                if min_slots <= nv * (horizon + 1) <= _MAX_EFF_CLAUSES
            ],
        )
        for pool_n in tiers_n:
            if pool_n:
                return (rng.choice(pool_n), horizon)
        raise ValueError(f"infeasible target_true_count for horizon={horizon}")

    compact_cap = min(_MAX_EFF_CLAUSES, max(BF_CAP, min_slots + 6))
    pair_tiers = (
        [
            (nv, hv)
            for nv in _DEFAULT_N_POOL
            for hv in _DEFAULT_HORIZON_POOL
            if min_slots <= nv * (hv + 1) <= BF_CAP
        ],
        [
            (nv, hv)
            for hv in range(1, _MAX_HORIZON + 1)
            for nv in range(_MIN_N, BF_CAP // (hv + 1) + 1)
            if min_slots <= nv * (hv + 1) <= BF_CAP
        ],
        [
            (nv, hv)
            for hv in range(1, _MAX_HORIZON + 1)
            for nv in range(_MIN_N, compact_cap // (hv + 1) + 1)
            if min_slots <= nv * (hv + 1) <= compact_cap
        ],
        [
            (nv, hv)
            for hv in range(1, _MAX_HORIZON + 1)
            for nv in range(_MIN_N, _MAX_EFF_CLAUSES // (hv + 1) + 1)
            if min_slots <= nv * (hv + 1) <= _MAX_EFF_CLAUSES
        ],
    )
    for pair_pool in pair_tiers:
        if pair_pool:
            return rng.choice(pair_pool)
    raise ValueError(f"infeasible target_true_count for min_slots={min_slots}")


def _sample_dimensions(
    n: int | None,
    horizon: int | None,
    rng: random.Random,
    target_true_count: int | None = None,
) -> tuple[int, int]:
    if target_true_count is not None:
        return _sample_dimensions_for_target(n, horizon, target_true_count + 1, rng)
    if n is not None and horizon is not None:
        return (n, horizon)
    if n is None and horizon is None:
        pool = [
            (nv, hv)
            for nv in _DEFAULT_N_POOL
            for hv in _DEFAULT_HORIZON_POOL
            if nv * (hv + 1) <= BF_CAP
        ]
        return rng.choice(pool)
    if n is not None:
        preferred_h = [hv for hv in _DEFAULT_HORIZON_POOL if n * (hv + 1) <= BF_CAP]
        if preferred_h:
            return (n, rng.choice(preferred_h))
        fallback_h = [
            hv for hv in range(1, _MAX_HORIZON + 1) if n * (hv + 1) <= _MAX_EFF_CLAUSES
        ]
        return (n, rng.choice(fallback_h))

    if horizon is None:
        raise RuntimeError("unreachable: horizon must be int when n is None")
    preferred_n = [nv for nv in _DEFAULT_N_POOL if nv * (horizon + 1) <= BF_CAP]
    if preferred_n:
        return (rng.choice(preferred_n), horizon)
    fallback_n = list(range(_MIN_N, _MAX_EFF_CLAUSES // (horizon + 1) + 1))
    return (rng.choice(fallback_n), horizon)


def _effective_clause_count(clauses: list[dict[str, Any]], horizon: int) -> int:
    total = 0
    for c in clauses:
        ctype = c["type"]
        if ctype == "assertion":
            total += 1 if "step" in c["lit"] else horizon + 1
        elif ctype == "implication":
            total += 1 if "step" in c["ante"] else horizon + 1
        elif ctype == "disjunction":
            total += 1 if "step" in c["literals"][0] else horizon + 1
        else:
            raise ValueError(f"unknown clause type {ctype!r}")
    return total


def _all_variables_forced(
    G_T: nx.DiGraph,
    propositions: list[str],
    horizon: int,
) -> bool:
    for p, t in itertools.product(propositions, range(horizon + 1)):
        forced_true = nx.has_path(G_T, (p, t, True), (p, t, False))
        forced_false = nx.has_path(G_T, (p, t, False), (p, t, True))
        if forced_true == forced_false:
            return False
    return True


def _sample_target_model(
    propositions: list[str],
    horizon: int,
    rng: random.Random,
    target_true_count: int | None = None,
) -> dict[str, list[bool]]:
    if target_true_count is None:
        model: dict[str, list[bool]] = {
            p: [rng.random() < 0.5 for _ in range(horizon + 1)]
            for p in propositions
        }
        if all(len(set(vals)) == 1 for vals in model.values()):
            fp = rng.choice(propositions)
            ft = rng.randint(1, horizon)
            model[fp][ft] = not model[fp][0]
        return model

    slots = [(p, t) for p in propositions for t in range(horizon + 1)]
    true_slots = set(rng.sample(slots, target_true_count))
    model = {
        p: [(p, t) in true_slots for t in range(horizon + 1)]
        for p in propositions
    }
    if all(len(set(vals)) == 1 for vals in model.values()):
        # Since 1 <= target_true_count <= len(slots) - 1, at least one all-True
        # row and one all-False row exist; swap one step to guarantee a flip.
        true_props = [p for p in propositions if model[p][0]]
        false_props = [p for p in propositions if not model[p][0]]
        tp = rng.choice(true_props)
        fp = rng.choice(false_props)
        swap_t = rng.randint(1, horizon)
        model[tp][swap_t] = False
        model[fp][swap_t] = True
    return model


def _true_lit(var: str, step: int, model: dict[str, list[bool]]) -> dict[str, Any]:
    return {"var": var, "negated": not model[var][step], "step": step}


def _false_lit(var: str, step: int, model: dict[str, list[bool]]) -> dict[str, Any]:
    return {"var": var, "negated": model[var][step], "step": step}


def _forcing_clause(
    parent: str,
    t_p: int,
    child: str,
    t_c: int,
    model: dict[str, list[bool]],
    use_disjunction: bool,
) -> dict[str, Any]:
    if use_disjunction:
        return {
            "type": "disjunction",
            "literals": [_false_lit(parent, t_p, model), _true_lit(child, t_c, model)],
        }
    return {
        "type": "implication",
        "ante": _true_lit(parent, t_p, model),
        "cons": _true_lit(child, t_c, model),
    }


def _preserves_critical_disjunction(
    propositions: list[str],
    horizon: int,
    clauses: list[dict[str, Any]],
) -> bool:
    non_disj = [c for c in clauses if c["type"] != "disjunction"]
    graph = _build_implication_graph(propositions, non_disj, horizon)
    return not _all_variables_forced(graph, propositions, horizon)


def _stepless_clause_compatible(
    clause: dict[str, Any],
    horizon: int,
    model: dict[str, list[bool]],
) -> bool:
    ctype = clause["type"]
    if ctype == "disjunction":
        l0, l1 = clause["literals"]
        return all(
            (model[l0["var"]][t] != l0["negated"])
            or (model[l1["var"]][t] != l1["negated"])
            for t in range(horizon + 1)
        )
    if ctype == "implication":
        ante, cons = clause["ante"], clause["cons"]
        return all(
            (not (model[ante["var"]][t] != ante["negated"]))
            or (model[cons["var"]][t] != cons["negated"])
            for t in range(horizon + 1)
        )
    raise ValueError(f"unknown stepless clause type {ctype!r}")


def _make_stepless_extra_clause(
    p1: str,
    p2: str,
    neg1: bool,
    neg2: bool,
    use_disj: bool,
) -> dict[str, Any]:
    if use_disj:
        return {
            "type": "disjunction",
            "literals": [
                {"var": p1, "negated": neg1},
                {"var": p2, "negated": neg2},
            ],
        }
    return {
        "type": "implication",
        "ante": {"var": p1, "negated": neg1},
        "cons": {"var": p2, "negated": neg2},
    }


def _maybe_add_stepless_clause(
    propositions: list[str],
    horizon: int,
    model: dict[str, list[bool]],
    clauses: list[dict[str, Any]],
    rng: random.Random,
) -> None:
    if _effective_clause_count(clauses, horizon) + (horizon + 1) > _MAX_EFF_CLAUSES:
        return
    if rng.random() >= 0.4:
        return
    p1, p2 = rng.sample(propositions, 2)
    use_disj = rng.random() < 0.5
    pols = [(False, False), (False, True), (True, False), (True, True)]
    rng.shuffle(pols)
    for neg1, neg2 in pols:
        candidate = _make_stepless_extra_clause(p1, p2, neg1, neg2, use_disj)
        if _stepless_clause_compatible(
            candidate, horizon, model
        ) and _preserves_critical_disjunction(
            propositions, horizon, clauses + [candidate]
        ):
            clauses.append(candidate)
            return


def _add_optional_extra_clauses(
    propositions: list[str],
    horizon: int,
    model: dict[str, list[bool]],
    clauses: list[dict[str, Any]],
    rng: random.Random,
) -> None:
    _maybe_add_stepless_clause(propositions, horizon, model, clauses, rng)

    all_nodes = [(p, t) for p in propositions for t in range(horizon + 1)]
    for _ in range(rng.randint(0, 2)):
        if _effective_clause_count(clauses, horizon) + 1 > _MAX_EFF_CLAUSES:
            break
        (p1, t1), (p2, t2) = rng.sample(all_nodes, 2)
        extra = _forcing_clause(p1, t1, p2, t2, model, rng.random() < 0.5)
        if _preserves_critical_disjunction(propositions, horizon, clauses + [extra]):
            clauses.append(extra)


def _sample_candidate(
    actual_n: int,
    actual_horizon: int,
    rng: random.Random,
    target_true_count: int | None = None,
    *,
    stepped_extras: bool = True,
) -> dict[str, Any]:
    propositions = [f"prop_{i}" for i in range(actual_n)]
    model = _sample_target_model(
        propositions, actual_horizon, rng, target_true_count=target_true_count
    )

    order = list(propositions)
    rng.shuffle(order)
    clauses: list[dict[str, Any]] = [
        {"type": "assertion", "lit": _true_lit(order[0], 0, model)}
    ]
    forced_s0 = [order[0]]
    disj_idx = rng.randrange(len(order) - 1)
    for idx, child in enumerate(order[1:]):
        parent = rng.choice(forced_s0)
        use_disj = idx == disj_idx or rng.random() < 0.35
        clauses.append(_forcing_clause(parent, 0, child, 0, model, use_disj))
        forced_s0.append(child)

    imp_t = rng.randint(1, actual_horizon)
    imp_idx = rng.randrange(actual_n)
    for t in range(1, actual_horizon + 1):
        for idx, child in enumerate(propositions):
            parent = rng.choice(propositions)
            use_disj = False if (t == imp_t and idx == imp_idx) else rng.random() < 0.35
            clauses.append(_forcing_clause(parent, t - 1, child, t, model, use_disj))

    if stepped_extras:
        _add_optional_extra_clauses(propositions, actual_horizon, model, clauses, rng)
    else:
        _maybe_add_stepless_clause(propositions, actual_horizon, model, clauses, rng)
    return {
        "theory": "temporal_clause_logic",
        "propositions": propositions,
        "horizon": actual_horizon,
        "clauses": clauses,
    }


def _bf_cross_check(
    candidate: dict[str, Any],
    twin: dict[str, Any],
    expected_model: dict[str, list[bool]],
) -> tuple[bool, str]:
    total_vars = len(candidate["propositions"]) * (candidate["horizon"] + 1)
    if total_vars > BF_CAP:
        return (True, "NetworkX")
    bf_sat = solve_bf(candidate)
    bf_unsat = solve_bf(twin)
    ok = (
        bf_sat is not None
        and bf_sat[0] is True
        and bf_sat[1] == expected_model
        and bf_unsat is not None
        and bf_unsat[0] is False
    )
    return (ok, "NetworkX+BF")


def _has_cross_step_scc(result_unsat: SolveResult) -> bool:
    scc = result_unsat.formal_record.get("contradiction_scc")
    if not isinstance(scc, list):
        return False
    return len({item["step"] for item in scc}) >= 2


def _build_certified_spec(
    spec: dict[str, Any],
    result: SolveResult,
    sat_flag: bool,
    solver_agreement: str,
) -> dict[str, Any]:
    certified = copy.deepcopy(spec)
    certified["sat"] = sat_flag
    certified["n"] = len(certified["propositions"])
    certified["twin_path"] = None
    certified["name"] = None
    certified["solver_agreement"] = solver_agreement
    certified["semantics"] = TemporalClauseLogicSemantics().model_dump()
    rec = result.formal_record
    for key in _FORMAL_RECORD_KEYS:
        certified[key] = copy.deepcopy(rec[key])
    ok, reason = verify_candidate(certified)
    if not ok:
        raise RuntimeError(f"Certified spec failed verify_candidate: {reason}")
    CertifiedTemporalClauseLogicSpec.model_validate(certified)
    return certified


def _certify_sat(
    spec: dict[str, Any],
    result_sat: SolveResult,
    solver_agreement: str,
) -> dict[str, Any]:
    if not result_sat.sat:
        raise ValueError("_certify_sat requires a SAT SolveResult")
    return _build_certified_spec(spec, result_sat, True, solver_agreement)


def _certify_unsat(
    twin: dict[str, Any],
    result_unsat: SolveResult,
    solver_agreement: str,
) -> dict[str, Any]:
    if result_unsat.sat:
        raise ValueError("_certify_unsat requires an UNSAT SolveResult")
    return _build_certified_spec(twin, result_unsat, False, solver_agreement)


def _forced_nodes(
    G_T: nx.DiGraph,
    propositions: list[str],
    horizon: int,
) -> dict[tuple[str, int], bool]:
    """Return mapping of uniquely forced (var, step) nodes to their forced truth values."""
    forced: dict[tuple[str, int], bool] = {}
    for p, t in itertools.product(propositions, range(horizon + 1)):
        forced_true = nx.has_path(G_T, (p, t, True), (p, t, False))
        forced_false = nx.has_path(G_T, (p, t, False), (p, t, True))
        if forced_true and not forced_false:
            forced[(p, t)] = True
        elif forced_false and not forced_true:
            forced[(p, t)] = False
    return forced


def _clause_is_stepped(clause: dict[str, Any]) -> bool:
    ctype = clause["type"]
    if ctype == "assertion":
        return "step" in clause["lit"]
    if ctype == "implication":
        return "step" in clause["ante"]
    return "step" in clause["literals"][0]


def _binary_literals(clause: dict[str, Any]) -> list[dict[str, Any]]:
    if clause["type"] == "implication":
        return [clause["ante"], clause["cons"]]
    return list(clause["literals"])


def _clause_touches_step(clause: dict[str, Any], target_step: int) -> bool:
    if not _clause_is_stepped(clause):
        return False
    ctype = clause["type"]
    if ctype == "assertion":
        return clause["lit"]["step"] == target_step
    if ctype == "implication":
        return (
            clause["ante"]["step"] == target_step
            or clause["cons"]["step"] == target_step
        )
    return (
        clause["literals"][0]["step"] == target_step
        or clause["literals"][1]["step"] == target_step
    )


def _build_contradicting_temporal_clause(
    ctype: str,
    u_var: str,
    u_step: int,
    u_val: bool,
    v_var: str,
    v_step: int,
    v_val: bool,
    rng: random.Random,
    *,
    shuffle_literals: bool = True,
) -> dict[str, Any]:
    u_true = {"var": u_var, "negated": not u_val, "step": u_step}
    u_false = {"var": u_var, "negated": u_val, "step": u_step}
    v_false = {"var": v_var, "negated": v_val, "step": v_step}
    if ctype == "implication":
        return {"type": "implication", "ante": u_true, "cons": v_false}
    lits = [u_false, v_false]
    if shuffle_literals and rng.random() < 0.5:
        lits.reverse()
    return {"type": "disjunction", "literals": lits}


def _make_balanced_twin(
    spec: dict[str, Any],
    rng: random.Random,
) -> dict[str, Any]:
    """
    Construct an UNSAT twin with exact same clause count, clause-type counts,
    stepped/stepless counts, horizon usage, and a cross-step contradiction SCC.

    Replaces one stepped binary clause (preferring leaf clauses touching t=horizon)
    with a contradicting stepped clause of the exact same type linking an already-forced
    earlier-step literal to an already-forced literal at t=horizon.
    """
    propositions: list[str] = spec["propositions"]
    horizon: int = spec["horizon"]
    clauses: list[dict[str, Any]] = spec["clauses"]

    horizon_indices: list[int] = []
    other_indices: list[int] = []
    for idx, clause in enumerate(clauses):
        if clause["type"] not in ("implication", "disjunction"):
            continue
        if not _clause_is_stepped(clause):
            continue
        if _clause_touches_step(clause, horizon):
            horizon_indices.append(idx)
        else:
            other_indices.append(idx)

    rng.shuffle(horizon_indices)
    rng.shuffle(other_indices)

    for idx in horizon_indices + other_indices:
        ctype = clauses[idx]["type"]
        remaining = clauses[:idx] + clauses[idx + 1 :]
        if not remaining:
            continue
        G_minus = _build_implication_graph(propositions, remaining, horizon)
        forced = _forced_nodes(G_minus, propositions, horizon)

        forced_at_h = [(p, horizon) for p in propositions if (p, horizon) in forced]
        forced_prev = [
            (p, horizon - 1) for p in propositions if (p, horizon - 1) in forced
        ]
        forced_earlier = [
            (p, t)
            for t in range(horizon - 1, -1, -1)
            for p in propositions
            if (p, t) in forced
        ]

        anchor_pairs: list[tuple[tuple[str, int], tuple[str, int]]] = []
        if forced_at_h and forced_prev:
            anchor_pairs = [
                (u_node, v_node)
                for u_node in forced_prev
                for v_node in forced_at_h
            ]
        elif forced_at_h and forced_earlier:
            anchor_pairs = [
                (u_node, v_node)
                for u_node in forced_earlier
                for v_node in forced_at_h
            ]
        else:
            all_forced = sorted(forced.keys())
            anchor_pairs = [
                (u_node, v_node)
                for u_node in all_forced
                for v_node in all_forced
                if u_node[1] < v_node[1]
            ]

        if not anchor_pairs:
            continue

        rng.shuffle(anchor_pairs)
        for (u_var, u_step), (v_var, v_step) in anchor_pairs:
            replacement = _build_contradicting_temporal_clause(
                ctype,
                u_var,
                u_step,
                forced[(u_var, u_step)],
                v_var,
                v_step,
                forced[(v_var, v_step)],
                rng,
            )
            twin = copy.deepcopy(spec)
            twin["clauses"][idx] = replacement
            res = _THEORY.solve(twin)
            if not res.sat and _has_cross_step_scc(res):
                return twin

    raise ValueError(
        "balanced twin: no replaceable stepped binary clause produced a cross-step UNSAT SCC"
    )


def _negate_antecedent(clause: dict[str, Any]) -> dict[str, Any]:
    """Return the clause with its antecedent (or first disjunct) negated."""
    flipped = copy.deepcopy(clause)
    lit = flipped["ante"] if clause["type"] == "implication" else flipped["literals"][0]
    lit["negated"] = not lit["negated"]
    return flipped


def _make_paired_decoy_twins(
    candidate: dict[str, Any],
    model: dict[str, list[bool]],
    rng: random.Random,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Add two decoy clauses to a uniquely forced candidate and return (sat, unsat) twins.

    _make_balanced_twin drops the only clause naming some final-step slot, so an unnamed
    (proposition, step) slot gives UNSAT away. Here no clause is dropped. Writing uT / uF
    for the literals of slot u that are true / false in the forced model, the decoys are

        SAT:    uF -> vF  (vacuous)          aT -> wT  (redundant)
        UNSAT:  uT -> vF  (contradiction)    aF -> wT  (vacuous)

    with u, a at step horizon - 1 and v, w at step horizon. Both twins hence share every
    clause position and type, every slot mention, and how often a slot is asserted or
    assumed with the polarity opposite to its forced value.
    """
    propositions: list[str] = candidate["propositions"]
    horizon: int = candidate["horizon"]
    v, w = rng.sample(propositions, 2)

    def _forces(parent: str, child: str) -> bool:
        return any(
            _clause_is_stepped(c)
            and c["type"] != "assertion"
            and [(lit["var"], lit["step"]) for lit in _binary_literals(c)]
            == [(parent, horizon - 1), (child, horizon)]
            for c in candidate["clauses"]
        )

    pairs = [
        (u, a)
        for u in propositions
        for a in propositions
        if u != a and not _forces(u, v) and not _forces(a, w)
    ]
    if not pairs:
        raise ValueError("paired decoys: no antecedent slots distinct from the forcing parents")
    u, a = rng.choice(pairs)

    redundant = _forcing_clause(a, horizon - 1, w, horizon, model, rng.random() < 0.5)
    contradiction = _build_contradicting_temporal_clause(
        "disjunction" if rng.random() < 0.5 else "implication",
        u, horizon - 1, model[u][horizon - 1],
        v, horizon, model[v][horizon],
        rng,
        shuffle_literals=False,
    )
    base = candidate["clauses"]
    order = list(range(len(base) + 2))
    rng.shuffle(order)
    twins = []
    for decoys in (
        [_negate_antecedent(contradiction), redundant],
        [contradiction, _negate_antecedent(redundant)],
    ):
        clauses = copy.deepcopy(base) + decoys
        twins.append({**copy.deepcopy(candidate), "clauses": [clauses[i] for i in order]})
    return twins[0], twins[1]


def _sample_mirrored_twins(
    actual_n: int,
    actual_horizon: int,
    rng: random.Random,
    target_true_count: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Sample a uniquely forced candidate and its UNSAT twin as mirror images.

    _make_paired_decoy_twins leaves marks that only one twin has: implication diamonds, and
    a false antecedent that nothing concludes. Here, writing sT / sF for the literals of a
    slot s that are true / false in the forced model, both twins contain, around a pivot
    slot u at step horizon - 1,

        a chain from the assertion at step 0:       aT -> ... -> uT
        a chain that nothing starts, from step 0:   bF -> ... -> uF
        for each other slot t:  sT -> tT from another such slot s, or aT -> tT and bF -> tT
                                from the two chain slots at the same distance from u

    and for two slots v and w at step horizon

        SAT:    uF -> vF  (vacuous)          uT -> wT  (redundant)
        UNSAT:  uT -> vF  (contradiction)    uF -> wT  (vacuous)

    Swapping the two chains turns one twin into the other, except that the assertion sits
    at the end of the other chain. So stepped clauses form every pattern that does not reach
    from the assertion to u equally often in both twins. With 3 propositions the second
    chain is one clause shorter than the first. Smaller puzzles may share a stepless clause.
    """
    propositions = [f"prop_{i}" for i in range(actual_n)]
    model = _sample_target_model(
        propositions, actual_horizon, rng, target_true_count=target_true_count
    )
    Slot = tuple[str, int]

    def _link(ante: Slot, ante_holds: bool, cons: Slot, cons_holds: bool) -> dict[str, Any]:
        return _build_contradicting_temporal_clause(
            "disjunction" if rng.random() < 0.35 else "implication",
            *ante, model[ante[0]][ante[1]] == ante_holds,
            *cons, model[cons[0]][cons[1]] != cons_holds,
            rng,
            shuffle_literals=False,
        )

    # Each chain runs from u backwards to step 0 and then through more slots of step 0.
    pivot = (rng.choice(propositions), actual_horizon - 1)
    first_chain: list[Slot] = []
    second_chain: list[Slot] = []
    for t in range(actual_horizon - 2, 0, -1):
        a, b = rng.sample(propositions, 2)
        first_chain.append((a, t))
        second_chain.append((b, t))
    longest = max(1, (actual_n - 2) // 2)
    first_extra = rng.randint(max(1, longest - 1), longest)
    second_extra = min(first_extra, actual_n - 2 - first_extra)
    initial = [(p, 0) for p in rng.sample(propositions, actual_n)]
    first_chain += initial[: first_extra + 1]
    second_chain += initial[first_extra + 1 : first_extra + second_extra + 2]

    clauses: list[dict[str, Any]] = [
        {"type": "assertion", "lit": _true_lit(*first_chain[-1], model)}
    ]
    for chain, holds in ((first_chain, True), (second_chain, False)):
        links = [pivot, *chain]
        clauses += [
            _link(far, holds, near, holds) for near, far in zip(links, links[1:], strict=False)
        ]

    on_chain = {pivot, *first_chain, *second_chain}
    v, w = rng.sample(propositions, 2)
    # A slot fed by both chains costs a second clause; keep the largest puzzles readable.
    n_slots = actual_n * (actual_horizon + 1)
    spare = max(0, _MIRRORED_SLOT_BUDGET - n_slots)
    pair_rate = min(0.25, spare / (n_slots - len(on_chain)))
    earlier: list[Slot] = []
    for t in range(actual_horizon + 1):
        others = [(p, t) for p in rng.sample(propositions, actual_n) if (p, t) not in on_chain]
        # Force slots from the step before, or within the step if both chains filled that.
        source_step = max(t - 1, 0)
        pairs = [
            (a, b)
            for a, b in zip([pivot, *first_chain], [pivot, *second_chain], strict=False)
            if a[1] == source_step
        ]
        current: list[Slot] = []
        for slot in others:
            singles = earlier or current
            needs_single = t == actual_horizon and slot[0] in (v, w)
            if singles and (needs_single or spare < 1 or rng.random() >= pair_rate):
                clauses.append(_link(rng.choice(singles), True, slot, True))
            else:
                spare -= 1
                true_slot, false_slot = rng.choice(pairs)
                clauses += [_link(true_slot, True, slot, True), _link(false_slot, False, slot, True)]
            current.append(slot)
        earlier = current
    if not any(
        c["type"] == "implication" and c["ante"]["step"] != c["cons"]["step"] for c in clauses
    ):
        raise ValueError("mirrored twins: no cross-step implication sampled")
    if n_slots <= _MIRRORED_SLOT_BUDGET:
        _maybe_add_stepless_clause(propositions, actual_horizon, model, clauses, rng)

    contradiction = _link(pivot, True, (v, actual_horizon), False)
    redundant = _link(pivot, True, (w, actual_horizon), True)
    order = list(range(len(clauses) + 2))
    rng.shuffle(order)
    twins = []
    for decoys in (
        [_negate_antecedent(contradiction), redundant],
        [contradiction, _negate_antecedent(redundant)],
    ):
        combined = copy.deepcopy([*clauses, *decoys])
        twins.append(
            {
                "theory": "temporal_clause_logic",
                "propositions": list(propositions),
                "horizon": actual_horizon,
                "clauses": [combined[i] for i in order],
            }
        )
    return twins[0], twins[1]


def _synthesize_core(  # noqa: C901  # Structural: inherent budget search loop
    n: int | None,
    horizon: int | None,
    budget: int = 500,
    seed: int | None = None,
    *,
    balanced_twin: bool = False,
    paired_decoys: bool = False,
    mirrored_twins: bool = False,
    target_true_count: int | None = None,
) -> tuple[dict[str, Any], SolveResult, dict[str, Any], SolveResult, str] | None:
    _validate_params(n, horizon, budget, seed, target_true_count=target_true_count)
    if paired_decoys and not balanced_twin:
        raise ValueError("paired_decoys requires balanced_twin=True")
    if mirrored_twins:
        if not balanced_twin or paired_decoys:
            raise ValueError("mirrored_twins requires balanced_twin=True and no paired_decoys")
        if n is None or n < 3 or horizon is None or horizon < 2:
            raise ValueError(
                f"mirrored_twins requires n >= 3 and horizon >= 2, got {n!r} and {horizon!r}"
            )
    rng = random.Random(seed)

    for _ in range(budget):
        actual_n, actual_horizon = _sample_dimensions(
            n, horizon, rng, target_true_count=target_true_count
        )
        paired_twin: dict[str, Any] | None = None
        if mirrored_twins:
            try:
                candidate, paired_twin = _sample_mirrored_twins(
                    actual_n, actual_horizon, rng, target_true_count=target_true_count
                )
            except ValueError:
                continue
        else:
            candidate = _sample_candidate(
                actual_n,
                actual_horizon,
                rng,
                target_true_count=target_true_count,
                stepped_extras=not paired_decoys,
            )
        if paired_decoys:
            base_result = _THEORY.solve(candidate)
            if not base_result.sat:
                continue
            try:
                candidate, paired_twin = _make_paired_decoy_twins(
                    candidate, base_result.formal_record["Model"], rng
                )
            except ValueError:
                continue
        if paired_twin is not None and not _preserves_critical_disjunction(
            candidate["propositions"], actual_horizon, candidate["clauses"]
        ):
            continue

        if _effective_clause_count(candidate["clauses"], actual_horizon) > _MAX_EFF_CLAUSES:
            continue
        if not _THEORY.prefilter(candidate):
            continue

        result_sat = _THEORY.solve(candidate)
        if not result_sat.sat:
            continue
        if (
            target_true_count is not None
            and result_sat.formal_record["true_count"] != target_true_count
        ):
            continue

        G_T = _build_implication_graph(
            candidate["propositions"], candidate["clauses"], actual_horizon
        )
        if not _all_variables_forced(G_T, candidate["propositions"], actual_horizon):
            continue

        try:
            if paired_twin is not None:
                twin = paired_twin
            elif balanced_twin:
                twin = _make_balanced_twin(candidate, rng)
            else:
                twin = _THEORY.make_twin(candidate)
        except ValueError:
            continue

        if balanced_twin and len(twin["clauses"]) != len(candidate["clauses"]):
            continue

        result_unsat = _THEORY.solve(twin)
        if result_unsat.sat or not _has_cross_step_scc(result_unsat):
            continue

        if not run_gates(candidate, result_sat, result_unsat).passed:
            continue

        bf_ok, solver_agreement = _bf_cross_check(
            candidate, twin, result_sat.formal_record["Model"]
        )
        if not bf_ok:
            continue

        return (candidate, result_sat, twin, result_unsat, solver_agreement)

    return None


def synthesize(
    n: int | None = None,
    horizon: int | None = None,
    budget: int = 500,
    seed: int | None = None,
    target_true_count: int | None = None,
) -> dict[str, Any] | None:
    """Return a certified SAT temporal_clause_logic spec, or None if budget exhausted."""
    res = _synthesize_core(
        n=n,
        horizon=horizon,
        budget=budget,
        seed=seed,
        target_true_count=target_true_count,
    )
    if res is None:
        return None
    candidate, result_sat, _twin, _result_unsat, solver_agreement = res
    sat_spec = _certify_sat(candidate, result_sat, solver_agreement)
    if target_true_count is not None and sat_spec["true_count"] != target_true_count:
        raise RuntimeError(
            f"synthesize: certified true_count={sat_spec['true_count']} "
            f"does not match target_true_count={target_true_count}"
        )
    return sat_spec


def synthesize_pair(
    n: int | None = None,
    horizon: int | None = None,
    budget: int = 500,
    seed: int | None = None,
    target_true_count: int | None = None,
    *,
    balanced_twin: bool = False,
    paired_decoys: bool = False,
    mirrored_twins: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Return (certified SAT dict, certified UNSAT dict) or raise RuntimeError.

    When balanced_twin=True, the UNSAT twin matches the SAT spec's exact clause count
    and clause-type counts while preserving a cross-step contradiction SCC.

    paired_decoys=True (requires balanced_twin=True) also makes both twins name the same
    (proposition, step) slots equally often; see _make_paired_decoy_twins.

    mirrored_twins=True (requires balanced_twin=True, n >= 3 and horizon >= 2) builds both
    twins as mirror images that differ only in where the assertion sits; see
    _sample_mirrored_twins.
    """
    res = _synthesize_core(
        n=n,
        horizon=horizon,
        budget=budget,
        seed=seed,
        balanced_twin=balanced_twin,
        paired_decoys=paired_decoys,
        mirrored_twins=mirrored_twins,
        target_true_count=target_true_count,
    )
    if res is None:
        raise RuntimeError(
            f"synthesize_pair: no certifiable temporal_clause_logic spec found "
            f"within budget={budget}"
        )
    candidate, result_sat, twin, result_unsat, solver_agreement = res
    sat_spec = _certify_sat(candidate, result_sat, solver_agreement)
    if target_true_count is not None and sat_spec["true_count"] != target_true_count:
        raise RuntimeError(
            f"synthesize_pair: certified true_count={sat_spec['true_count']} "
            f"does not match target_true_count={target_true_count}"
        )
    unsat_spec = _certify_unsat(twin, result_unsat, solver_agreement)
    if balanced_twin and len(unsat_spec["clauses"]) != len(sat_spec["clauses"]):
        raise RuntimeError("synthesize_pair: balanced_twin violated clause count parity")
    return sat_spec, unsat_spec


def _validate_custom_output(custom_output: str | None) -> None:
    if custom_output is not None and not custom_output.strip():
        raise ValueError("custom_output must be a non-empty path")


def _prepare_output_paths(
    stem: str,
    custom_output: str | None,
) -> tuple[Path, Path]:
    _validate_custom_output(custom_output)
    if custom_output is not None:
        sat_path = Path(custom_output)
        sat_path.parent.mkdir(parents=True, exist_ok=True)
        unsat_path = sat_path.with_name(sat_path.stem + "_unsat.json")
        return sat_path, unsat_path

    out_dir = output_root() / "generated" / "temporal_clause_logic"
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

    raise RuntimeError(
        f"Exceeded {_MAX_COLLISION_RETRIES} collision retries for {stem!r}"
    )


def build_parser(cfg: dict[str, Any] | None = None) -> argparse.ArgumentParser:
    """Build CLI argument parser for temporal_clause_logic synthesis."""
    _ = cfg
    parser = argparse.ArgumentParser(
        description="Synthesize a certified temporal_clause_logic puzzle pair."
    )
    parser.add_argument(
        "--n",
        type=int,
        default=None,
        help="Number of propositions (>= 2). Default: sampled.",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=None,
        help="Time horizon T in 1..5 (steps 0..T). Default: sampled.",
    )
    parser.add_argument(
        "--target-true-count",
        type=int,
        default=None,
        dest="target_true_count",
        help="Target count of True (proposition, step) assignments in 1..n*(horizon+1)-1.",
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
    """CLI entry point for temporal_clause_logic synthesis."""
    args, json_mode, code = parse_args_json_aware(build_parser(), argv)
    if args is None:
        return code

    try:
        _validate_custom_output(args.output)
        sat_spec, unsat_spec = synthesize_pair(
            n=args.n,
            horizon=args.horizon,
            budget=args.budget,
            seed=args.seed,
            target_true_count=args.target_true_count,
        )
        stem = f"n{sat_spec['n']}_h{sat_spec['horizon']}"
        sat_path, unsat_path = _prepare_output_paths(stem, args.output)
        sat_spec["twin_path"] = unsat_path.name
        unsat_spec["twin_path"] = sat_path.name
        sat_json = json.dumps(sat_spec, indent=2, ensure_ascii=True)
        unsat_json = json.dumps(unsat_spec, indent=2, ensure_ascii=True)
        sat_path.write_text(sat_json, encoding="utf-8")
        unsat_path.write_text(unsat_json, encoding="utf-8")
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
                "theory": "temporal_clause_logic",
                "output_path": str(sat_path),
                "unsat_output_path": str(unsat_path),
                "spec": sat_spec,
            }
        )
    else:
        print(sat_json)
        print(f"\n  -> {sat_path}", file=sys.stderr)
        print(f"  -> {unsat_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
