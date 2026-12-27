"""
Pattern 2 - Linear Certifying Verification for weighted_exclusion (T1.2b).

Single-pass, zero-dependency certifying verifier. Validates a pre-certified spec dict
without running any solver or graph algorithm.
Complexity: O(|V| + |E|) per verification.

SAT certificate: cover + flow_dict - a list of entities covering all conflicts with
  total weight <= budget and total weight == cut_weight == |f*| (strong duality proves
  exact optimality tau_w(G) = w(cover) without re-running a solver).
UNSAT certificate: cut_partition + flow_dict - min-cut proves no cover within budget exists.
  By Max-Flow Min-Cut duality, tau_w(G) = min s-t cut > budget.

This module does NOT import from spec_models.py (Step 5) - implements inline checks.
"""

from __future__ import annotations

import math
from typing import TypeGuard

from theories.weighted_exclusion.valid_state import validate_semantics


def _validate_semantics_candidate(spec: dict) -> tuple[bool, str]:
    """Validate optional spec['semantics'] without raising (P5)."""
    try:
        validate_semantics(spec)
    except ValueError as exc:
        return False, str(exc)
    return True, ""


def _is_finite_number(val: object) -> TypeGuard[int | float]:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(val)


def _parse_partition_pair(
    pair: object,
    label: str,
    entity_set: set,
) -> tuple[bool, str, set, set]:
    if not (isinstance(pair, (list, tuple)) and len(pair) == 2):
        return False, f"'{label}' must be a 2-element list, got {pair!r}", set(), set()

    left_seq, right_seq = pair[0], pair[1]
    if not (isinstance(left_seq, (list, tuple)) and isinstance(right_seq, (list, tuple))):
        return False, f"'{label}' sides must be lists or tuples", set(), set()

    try:
        left_set = set(left_seq)
        right_set = set(right_seq)
    except TypeError as e:
        return False, f"{label} contains unhashable elements: {e}", set(), set()

    if len(left_seq) != len(left_set) or len(right_seq) != len(right_set):
        return False, f"{label} contains duplicate entities", set(), set()

    if left_set & right_set:
        overlap = sorted(left_set & right_set, key=str)
        return False, f"{label} sides overlap: {overlap}", set(), set()

    if (left_set | right_set) != entity_set:
        missing = sorted(entity_set - (left_set | right_set), key=str)
        extra = sorted((left_set | right_set) - entity_set, key=str)
        if missing:
            return False, f"{label} missing entities: {missing}", set(), set()
        return False, f"{label} contains unknown entities: {extra}", set(), set()

    return True, "", left_set, right_set


def _validate_bipartition(
    spec: dict,
    entity_set: set,
) -> tuple[bool, str, set, set]:
    return _parse_partition_pair(spec.get("bipartition"), "bipartition", entity_set)


def _validate_conflicts(
    spec: dict,
    v_left: set,
    v_right: set,
) -> tuple[bool, str, list]:
    conflicts = spec.get("conflicts")
    if not isinstance(conflicts, list):
        return False, f"'conflicts' must be a list, got {type(conflicts).__name__}", []

    seen_conflicts: set[frozenset] = set()
    for edge in conflicts:
        if not (isinstance(edge, (list, tuple)) and len(edge) == 2):
            return False, f"conflict must be a 2-element sequence, got {edge!r}", []
        u, v = edge[0], edge[1]
        try:
            u_in_left = u in v_left
            u_in_right = u in v_right
            v_in_left = v in v_left
            v_in_right = v in v_right
        except TypeError:
            return False, f"conflict endpoints must be hashable, got {edge!r}", []
        if not ((u_in_left and v_in_right) or (u_in_right and v_in_left)):
            return False, f"conflict ({u!r}, {v!r}) does not cross bipartition sides", []
        key = frozenset({u, v})
        if key in seen_conflicts:
            return False, f"duplicate conflict ({u!r}, {v!r})", []
        seen_conflicts.add(key)

    return True, "", conflicts


def _validate_entities(entities: object) -> tuple[bool, str, set]:
    if not isinstance(entities, list):
        return False, f"'entities' must be a list, got {type(entities).__name__}", set()
    if len(entities) < 2:
        return False, f"'entities' must have at least 2 elements, got {len(entities)}", set()
    try:
        entity_set = set(entities)
    except TypeError as e:
        return False, f"entities contains unhashable elements: {e}", set()
    if len(entity_set) != len(entities):
        return False, "'entities' contains duplicate elements", set()
    return True, "", entity_set


def _validate_weights(weights: object, entity_set: set) -> tuple[bool, str, dict]:
    if not isinstance(weights, dict):
        return False, f"'weights' must be a dict, got {type(weights).__name__}", {}
    weight_keys = set(weights.keys())
    if weight_keys != entity_set:
        missing = sorted(entity_set - weight_keys, key=str)
        extra = sorted(weight_keys - entity_set, key=str)
        return (
            False,
            f"'weights' keys must match 'entities' (missing={missing}, extra={extra})",
            {},
        )
    for ent, w in weights.items():
        if not _is_finite_number(w):
            return (
                False,
                f"weight for {ent!r} must be finite numeric (bool excluded), got {w!r}",
                {},
            )
        if w <= 0:
            return False, f"weight for {ent!r} must be > 0, got {w!r}", {}
    return True, "", weights


def _validate_budget(budget: object) -> tuple[bool, str, float]:
    if not _is_finite_number(budget):
        return (
            False,
            f"'budget' must be finite numeric (bool excluded), got {budget!r}",
            0.0,
        )
    if budget < 0:
        return False, f"'budget' must be >= 0, got {budget!r}", 0.0
    return True, "", float(budget)


def verify_candidate(spec: dict) -> tuple[bool, str]:
    """
    Validate a pre-certified weighted_exclusion spec dict.

    Returns (True, "") on pass.
    Returns (False, reason) on any validation failure.
    Never raises - missing keys and malformed data return (False, reason) (P5).
    """
    if not isinstance(spec, dict):
        return False, f"spec must be a dict, got {type(spec).__name__}"

    for key in ("entities", "conflicts", "weights", "budget", "sat", "bipartition"):
        if key not in spec:
            return False, f"spec missing required key: '{key}'"

    ok, reason = _validate_semantics_candidate(spec)
    if not ok:
        return False, reason

    ok, reason, entity_set = _validate_entities(spec.get("entities"))
    if not ok:
        return False, reason

    if "n" in spec and spec["n"] is not None:
        n_val = spec["n"]
        if isinstance(n_val, bool) or not isinstance(n_val, int):
            return False, f"metadata 'n' must be an integer (bool excluded), got {n_val!r}"
        if n_val != len(spec["entities"]):
            return False, f"metadata 'n' ({n_val}) does not match len(entities) ({len(spec['entities'])})"

    ok, reason, weights = _validate_weights(spec.get("weights"), entity_set)
    if not ok:
        return False, reason

    ok, reason, budget = _validate_budget(spec.get("budget"))
    if not ok:
        return False, reason

    ok, reason, v_left, v_right = _validate_bipartition(spec, entity_set)
    if not ok:
        return False, reason

    ok, reason, conflicts = _validate_conflicts(spec, v_left, v_right)
    if not ok:
        return False, reason

    sat = spec.get("sat")
    if sat is True:
        return _verify_sat(spec, entity_set, v_left, v_right, weights, budget, conflicts)
    if sat is False:
        return _verify_unsat(spec, entity_set, v_left, v_right, weights, budget, conflicts)
    return False, f"'sat' must be True or False, got {sat!r}"


def _validate_cover_list(
    cover: object,
    entity_set: set,
    weights: dict,
) -> tuple[bool, str, set, float]:
    if not isinstance(cover, list):
        return False, f"'cover' must be a list, got {type(cover).__name__}", set(), 0.0

    for ent in cover:
        try:
            is_member = ent in entity_set
        except TypeError:
            return False, f"cover entity {ent!r} is unhashable", set(), 0.0
        if not is_member:
            return False, f"cover entity {ent!r} is not in entities", set(), 0.0

    cover_set = set(cover)
    if len(cover) != len(cover_set):
        return False, "cover contains duplicate entities", set(), 0.0

    cover_weight = sum(float(weights[ent]) for ent in cover)
    return True, "", cover_set, cover_weight


def _verify_sat(
    spec: dict,
    entity_set: set,
    v_left: set,
    v_right: set,
    weights: dict,
    budget: float,
    conflicts: list,
) -> tuple[bool, str]:
    for key in ("cut_weight", "cover", "flow_dict"):
        if key not in spec:
            return False, f"SAT spec missing required key: '{key}'"

    cut_weight = spec["cut_weight"]
    if not _is_finite_number(cut_weight):
        return (
            False,
            f"'cut_weight' must be finite numeric (bool excluded), got {cut_weight!r}",
        )

    ok, reason, cover_set, cover_weight = _validate_cover_list(
        spec["cover"], entity_set, weights
    )
    if not ok:
        return False, reason

    if cover_weight > budget:
        return False, f"cover weight {cover_weight} > budget {budget}"

    if not math.isclose(cover_weight, float(cut_weight), rel_tol=1e-9, abs_tol=1e-9):
        return False, f"cover weight {cover_weight} != cut_weight {cut_weight}"

    for edge in conflicts:
        u, v = edge[0], edge[1]
        if u not in cover_set and v not in cover_set:
            return False, f"conflict ({u!r}, {v!r}) is not covered"

    flow_dict = spec["flow_dict"]
    ok, reason = _validate_flow_dict_entries(flow_dict)
    if not ok:
        return False, reason

    return _verify_flow(flow_dict, v_left, v_right, weights, conflicts, float(cut_weight))


def _verify_unsat_cut_partition(
    cut_partition: object,
    entity_set: set,
    v_left: set,
    v_right: set,
    weights: dict,
    conflicts: list,
    cut_weight: float,
) -> tuple[bool, str]:
    ok, reason, s_partition, t_partition = _parse_partition_pair(
        cut_partition, "cut_partition", entity_set
    )
    if not ok:
        return False, reason

    # C* = {u in V_L : u in T_partition} | {v in V_R : v in S_partition}
    c_star = (v_left & t_partition) | (v_right & s_partition)

    for edge in conflicts:
        u, v = edge[0], edge[1]
        if u not in c_star and v not in c_star:
            return False, f"reconstructed cover does not cover conflict ({u!r}, {v!r})"

    for ent in c_star:
        if ent not in weights or not _is_finite_number(weights[ent]):
            return False, f"invalid or missing weight for cover entity {ent!r}"

    c_star_weight = sum(float(weights[ent]) for ent in c_star)
    if not math.isclose(c_star_weight, float(cut_weight), rel_tol=1e-9, abs_tol=1e-9):
        return False, (
            f"reconstructed cover weight {c_star_weight} != cut_weight {cut_weight}"
        )

    return True, ""


def _validate_flow_dict_entries(flow_dict: object) -> tuple[bool, str]:
    if not isinstance(flow_dict, dict):
        return False, f"'flow_dict' must be a dict, got {type(flow_dict).__name__}"

    for src, inner in flow_dict.items():
        if not isinstance(inner, dict):
            return False, f"flow_dict[{src!r}] must be a dict"
        for dst, f_val in inner.items():
            if not _is_finite_number(f_val):
                return (
                    False,
                    f"flow value for ({src!r}, {dst!r}) must be finite numeric, got {f_val!r}",
                )
            if f_val < 0:
                return False, f"flow value for ({src!r}, {dst!r}) is negative: {f_val}"

    return True, ""


def _validate_flow_support(
    flow_dict: dict,
    v_left: set,
    v_right: set,
    conflicts: list,
) -> tuple[bool, str]:
    entity_set = v_left | v_right
    conflict_set = {frozenset((edge[0], edge[1])) for edge in conflicts}
    for src, inner in flow_dict.items():
        try:
            src_known = src in entity_set
        except TypeError:
            return False, f"flow_dict source {src!r} is unhashable"
        if not src_known:
            return False, f"flow_dict source {src!r} is not in entities"
        if src in v_right:
            if inner:
                return False, f"flow_dict right-side entity {src!r} must not have outgoing flow"
            continue
        for dst in inner:
            try:
                dst_in_right = dst in v_right
            except TypeError:
                return False, f"flow_dict target {dst!r} is unhashable"
            if not dst_in_right:
                return False, f"flow_dict edge ({src!r}, {dst!r}) target is not in V_R"
            if frozenset({src, dst}) not in conflict_set:
                return False, f"flow_dict edge ({src!r}, {dst!r}) is not a declared conflict"
    return True, ""


def _build_bipartite_neighbors(
    v_left: set,
    v_right: set,
    conflicts: list,
) -> tuple[dict, dict]:
    left_neighbors: dict = {u: set() for u in v_left}
    right_neighbors: dict = {v: set() for v in v_right}
    for edge in conflicts:
        u, v = edge[0], edge[1]
        if u in v_left:
            left_neighbors[u].add(v)
            right_neighbors[v].add(u)
        else:
            left_neighbors[v].add(u)
            right_neighbors[u].add(v)
    return left_neighbors, right_neighbors


def _verify_flow(
    flow_dict: dict,
    v_left: set,
    v_right: set,
    weights: dict,
    conflicts: list,
    cut_weight: float,
) -> tuple[bool, str]:
    ok, reason = _validate_flow_support(flow_dict, v_left, v_right, conflicts)
    if not ok:
        return False, reason

    left_neighbors, right_neighbors = _build_bipartite_neighbors(
        v_left, v_right, conflicts
    )

    total_flow = 0.0
    for u in v_left:
        w_u = weights.get(u)
        if not _is_finite_number(w_u):
            return False, f"weight for {u!r} must be finite numeric, got {w_u!r}"
        out_u = sum(
            float(flow_dict.get(u, {}).get(nbr, 0)) for nbr in left_neighbors[u]
        )
        cap_u = float(w_u)
        if out_u > cap_u and not math.isclose(out_u, cap_u, rel_tol=1e-9, abs_tol=1e-12):
            return False, f"outflow from {u!r} ({out_u}) exceeds capacity w({u!r})={w_u}"
        total_flow += out_u

    for v in v_right:
        w_v = weights.get(v)
        if not _is_finite_number(w_v):
            return False, f"weight for {v!r} must be finite numeric, got {w_v!r}"
        in_v = sum(
            float(flow_dict.get(nbr, {}).get(v, 0)) for nbr in right_neighbors[v]
        )
        cap_v = float(w_v)
        if in_v > cap_v and not math.isclose(in_v, cap_v, rel_tol=1e-9, abs_tol=1e-12):
            return False, f"inflow to {v!r} ({in_v}) exceeds capacity w({v!r})={w_v}"

    if not math.isclose(total_flow, float(cut_weight), rel_tol=1e-9, abs_tol=1e-9):
        return False, f"|f*| = {total_flow} != cut_weight {cut_weight}"

    return True, ""


def _verify_unsat(
    spec: dict,
    entity_set: set,
    v_left: set,
    v_right: set,
    weights: dict,
    budget: float,
    conflicts: list,
) -> tuple[bool, str]:
    for key in ("cut_weight", "cut_partition", "flow_dict"):
        if key not in spec:
            return False, f"UNSAT spec missing required key: '{key}'"

    cut_weight = spec["cut_weight"]
    if not _is_finite_number(cut_weight):
        return (
            False,
            f"'cut_weight' must be finite numeric (bool excluded), got {cut_weight!r}",
        )

    if float(cut_weight) <= float(budget):
        return False, f"cut_weight {cut_weight} <= budget {budget}: should be UNSAT"

    ok, reason = _verify_unsat_cut_partition(
        spec["cut_partition"],
        entity_set,
        v_left,
        v_right,
        weights,
        conflicts,
        float(cut_weight),
    )
    if not ok:
        return False, reason

    flow_dict = spec["flow_dict"]
    ok, reason = _validate_flow_dict_entries(flow_dict)
    if not ok:
        return False, reason

    return _verify_flow(flow_dict, v_left, v_right, weights, conflicts, float(cut_weight))
