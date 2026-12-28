"""
Pattern 1 - Multi-Solver Consensus for weighted_exclusion (T1.2b).
Called by tools/verify_puzzle.py via theories/registry.THEORY_REGISTRY.

Two independent engines cross-check sat verdict and tau_w (minimum weighted cover weight):
  1. NetworkX minimum_cut (primary) - always conclusive
  2. BF-enum (cross-check)          - exhaustive subset enumeration, capped at n <= 15

Certificate checks validate:
  SAT branch:   cover in spec (membership, weight sum <= budget, weight sum == cut_weight)
                plus bipartition + flow_dict co-certificate when present
  UNSAT branch: unsat_certificate (type=min_cut, bipartition, cut_partition,
                flow conservation/capacity/support, |f*| == cut_weight)
"""

from __future__ import annotations

import logging
import math

from theories.weighted_exclusion.certifying_verifier import (
    _is_finite_number,
    _validate_bipartition,
    _validate_conflicts,
    _validate_flow_dict_entries,
    _verify_flow,
    _verify_unsat_cut_partition,
)
from theories.weighted_exclusion.solver import WeightedExclusionTheory
from theories.weighted_exclusion.solver_bf import BF_CAP, solve_bf
from theories.weighted_exclusion.valid_state import validate_semantics

logger = logging.getLogger(__name__)

_WEIGHTED_EXCLUSION_THEORY = WeightedExclusionTheory()


def _validate_entities(entities: object) -> set:
    if not isinstance(entities, list):
        raise ValueError(f"'entities' must be a list, got {type(entities).__name__}")
    if len(entities) < 2:
        raise ValueError(f"'entities' must have at least 2 elements, got {len(entities)}")
    try:
        entity_set = set(entities)
    except TypeError as e:
        raise ValueError(f"all items in 'entities' must be hashable: {e}") from e
    if len(entities) != len(entity_set):
        raise ValueError("duplicate entries found in 'entities'")
    return entity_set


def _validate_spec_conflicts(conflicts: object, entity_set: set) -> None:
    if not isinstance(conflicts, list):
        raise ValueError(f"'conflicts' must be a list, got {type(conflicts).__name__}")

    seen_conflicts: set[frozenset] = set()
    for i, edge in enumerate(conflicts):
        if not (isinstance(edge, (tuple, list)) and len(edge) == 2):
            raise ValueError(f"conflict at index {i} must be a 2-tuple: {edge!r}")
        u, v = edge[0], edge[1]
        try:
            u_in = u in entity_set
            v_in = v in entity_set
        except TypeError as e:
            raise ValueError(f"conflict endpoints must be hashable: {edge!r}") from e
        if not u_in or not v_in:
            missing = [x for x in (u, v) if x not in entity_set]
            raise ValueError(
                f"conflict ({u!r}, {v!r}) references unknown entity: {missing}"
            )
        if u == v:
            raise ValueError(f"conflict ({u!r}, {v!r}) is a self-loop")
        key = frozenset({u, v})
        if key in seen_conflicts:
            raise ValueError(f"duplicate conflict ({u!r}, {v!r})")
        seen_conflicts.add(key)


def _validate_spec_weights(weights: object, entities: list, entity_set: set) -> None:
    if not isinstance(weights, dict):
        raise ValueError(f"'weights' must be a dict, got {type(weights).__name__}")

    for ent in entities:
        if ent not in weights:
            raise ValueError(f"entity {ent!r} missing from 'weights'")
        w = weights[ent]
        if isinstance(w, bool) or not isinstance(w, (int, float)):
            raise ValueError(
                f"weight for {ent!r} must be numeric (bool excluded), got {w!r}"
            )
        if not math.isfinite(w):
            raise ValueError(f"weight for {ent!r} must be finite, got {w!r}")
        if w <= 0:
            raise ValueError(f"weight for {ent!r} must be positive, got {w}")

    extra = sorted(set(weights.keys()) - entity_set, key=str)
    if extra:
        raise ValueError(f"'weights' has keys not in entities: {extra}")


def _validate_spec_budget(budget: object) -> None:
    if isinstance(budget, bool) or not isinstance(budget, (int, float)):
        raise ValueError(f"'budget' must be numeric (bool excluded), got {budget!r}")
    if not math.isfinite(budget):
        raise ValueError(f"'budget' must be finite, got {budget!r}")
    if budget < 0:
        raise ValueError(f"'budget' must be >= 0, got {budget}")


def _validate_spec(spec: dict) -> None:
    if not isinstance(spec, dict):
        raise ValueError(f"spec must be a dict, got {type(spec).__name__}")
    for key in ("entities", "conflicts", "weights", "budget"):
        if key not in spec:
            raise KeyError(f"spec missing required key: '{key}'")

    validate_semantics(spec)
    entity_set = _validate_entities(spec["entities"])
    if "n" in spec and spec["n"] is not None:
        n_val = spec["n"]
        if isinstance(n_val, bool) or not isinstance(n_val, int):
            raise ValueError(f"metadata 'n' must be an integer (bool excluded), got {n_val!r}")
        if n_val != len(spec["entities"]):
            raise ValueError(
                f"metadata 'n' ({n_val}) does not match len(entities) ({len(spec['entities'])})"
            )
    if "sat" in spec and not isinstance(spec["sat"], bool):
        raise ValueError(f"'sat' must be a bool, got {spec['sat']!r}")
    _validate_spec_budget(spec["budget"])
    _validate_spec_conflicts(spec["conflicts"], entity_set)
    _validate_spec_weights(spec["weights"], spec["entities"], entity_set)


def _nx_solve(spec: dict) -> tuple[bool, float | None]:
    res = _WEIGHTED_EXCLUSION_THEORY.solve(spec)
    cut_weight = res.formal_record.get("cut_weight")
    return res.sat, cut_weight


def _bf_solve(spec: dict) -> tuple[bool | None, float | None, bool]:
    """BF enumeration cross-check via theories.weighted_exclusion.solver_bf.solve_bf."""
    res = solve_bf(spec)
    if res is None:
        logger.warning(
            "BF-enum solver inconclusive: n=%d exceeds BF_CAP=%d",
            len(spec["entities"]),
            BF_CAP,
        )
        return (None, None, False)
    return (res.sat, res.formal_record["cut_weight"], True)


def _check_sat_flow_dict(
    spec: dict,
    entity_set: set,
    nx_cut_weight: float,
) -> tuple[bool, str]:
    has_flow = "flow_dict" in spec and spec.get("flow_dict") is not None
    has_bp = "bipartition" in spec and spec.get("bipartition") is not None
    if not has_flow and not has_bp:
        if "flow_dict" in spec or "bipartition" in spec:
            return False, "SAT spec has explicit None for flow_dict or bipartition"
        return True, ""

    ok, reason, v_left, v_right = _validate_bipartition(spec, entity_set)
    if not ok:
        return False, reason

    ok, reason, conflicts = _validate_conflicts(spec, v_left, v_right)
    if not ok:
        return False, reason

    if not has_flow:
        if "flow_dict" in spec:
            return False, "SAT spec flow_dict must be a dict"
        return True, ""

    flow_dict = spec["flow_dict"]
    ok, reason = _validate_flow_dict_entries(flow_dict)
    if not ok:
        return False, reason

    return _verify_flow(
        flow_dict, v_left, v_right, spec["weights"], conflicts, nx_cut_weight
    )


def _validate_cover_members(cover: object, entity_set: set) -> tuple[bool, str, set]:
    if not isinstance(cover, list):
        return False, f"'cover' must be a list, got {type(cover).__name__}", set()

    for v in cover:
        try:
            is_member = v in entity_set
        except TypeError:
            is_member = False
        if not is_member:
            return False, f"cover entity {v!r} is not in entities", set()

    cover_set = set(cover)
    if len(cover) != len(cover_set):
        return False, "cover contains duplicate entities", set()
    return True, "", cover_set


def _check_cover_cert(
    spec: dict,
    entity_set: set,
    nx_cut_weight: float,
    require_cert: bool,
) -> tuple[bool | None, str]:
    cover = spec.get("cover")
    if cover is None:
        if require_cert:
            return False, "missing required 'cover'"
        return None, "no cover provided (skipped)"

    ok, reason, cover_set = _validate_cover_members(cover, entity_set)
    if not ok:
        return False, reason

    weights = spec["weights"]
    cover_weight = sum(float(weights[v]) for v in cover)

    if cover_weight > spec["budget"]:
        return False, f"cover weight {cover_weight} > budget {spec['budget']}"

    if nx_cut_weight is None:
        return False, "solver did not produce a finite cut_weight"

    if not math.isclose(cover_weight, nx_cut_weight, rel_tol=1e-9, abs_tol=1e-9):
        return False, f"cover weight {cover_weight} != solver cut_weight {nx_cut_weight}"

    stored_cw = spec.get("cut_weight")
    if stored_cw is not None:
        if not _is_finite_number(stored_cw):
            return False, f"stored cut_weight must be finite numeric, got {stored_cw!r}"
        if not math.isclose(cover_weight, float(stored_cw), rel_tol=1e-9, abs_tol=1e-9):
            return False, f"cover weight {cover_weight} != stored cut_weight {stored_cw}"

    for u, v in spec["conflicts"]:
        if u not in cover_set and v not in cover_set:
            return False, f"conflict ({u!r}, {v!r}) is not covered"

    return _check_sat_flow_dict(spec, entity_set, nx_cut_weight)


def _validate_unsat_bipartition(
    spec: dict,
    unsat_cert: dict,
    entity_set: set,
) -> tuple[bool, str, set, set, list]:
    cert_bp = unsat_cert.get("bipartition")
    spec_bp = spec.get("bipartition")
    bipartition = cert_bp if cert_bp is not None else spec_bp
    if bipartition is None:
        return False, "cannot verify flow: missing bipartition", set(), set(), []

    ok, reason, v_left, v_right = _validate_bipartition(
        {"bipartition": bipartition}, entity_set
    )
    if not ok:
        return False, reason, set(), set(), []

    if spec_bp is not None and cert_bp is not None:
        ok_s, reason_s, s_left, s_right = _validate_bipartition(
            {"bipartition": spec_bp}, entity_set
        )
        if not ok_s:
            return False, reason_s, set(), set(), []
        if (s_left, s_right) != (v_left, v_right):
            return False, "bipartition mismatch between spec and unsat_certificate", set(), set(), []

    ok, reason, conflicts = _validate_conflicts(spec, v_left, v_right)
    if not ok:
        return False, reason, set(), set(), []

    return True, "", v_left, v_right, conflicts


def _validate_unsat_cut_weight(
    unsat_cert: dict,
    budget: float,
    nx_cut_weight: float | None,
) -> tuple[bool, str, float]:
    stored_cw = unsat_cert.get("cut_weight")
    if stored_cw is None:
        return False, "unsat_certificate missing 'cut_weight'", 0.0
    if not _is_finite_number(stored_cw):
        return (
            False,
            f"unsat_certificate.cut_weight must be finite numeric, got {stored_cw!r}",
            0.0,
        )
    if stored_cw <= budget:
        return (
            False,
            f"unsat_certificate.cut_weight {stored_cw} <= budget {budget}",
            0.0,
        )
    if nx_cut_weight is None:
        return False, "solver did not produce a finite cut_weight", 0.0
    if not math.isclose(float(stored_cw), nx_cut_weight, rel_tol=1e-9, abs_tol=1e-9):
        return (
            False,
            f"unsat_certificate.cut_weight {stored_cw} != solver cut_weight {nx_cut_weight}",
            0.0,
        )
    return True, "", float(stored_cw)


def _check_unsat_cert(
    spec: dict,
    entity_set: set,
    nx_cut_weight: float,
    require_cert: bool,
) -> tuple[bool | None, str]:
    unsat_cert = spec.get("unsat_certificate")
    if unsat_cert is None:
        if require_cert:
            return False, "missing required 'unsat_certificate'"
        return None, "no unsat_certificate provided (skipped)"

    if not isinstance(unsat_cert, dict):
        return False, f"'unsat_certificate' must be a dict, got {type(unsat_cert).__name__}"

    if unsat_cert.get("type") != "min_cut":
        return False, (
            f"unsat_certificate.type must be 'min_cut', got {unsat_cert.get('type')!r}"
        )

    ok, reason, stored_cw = _validate_unsat_cut_weight(
        unsat_cert, float(spec["budget"]), nx_cut_weight
    )
    if not ok:
        return False, reason

    ok, reason, v_left, v_right, conflicts = _validate_unsat_bipartition(
        spec, unsat_cert, entity_set
    )
    if not ok:
        return False, reason

    cut_partition = (
        unsat_cert.get("cut_partition")
        if "cut_partition" in unsat_cert
        else spec.get("cut_partition")
    )
    ok, reason = _verify_unsat_cut_partition(
        cut_partition,
        entity_set,
        v_left,
        v_right,
        spec["weights"],
        conflicts,
        stored_cw,
    )
    if not ok:
        return False, reason

    flow_dict = unsat_cert.get("flow_dict")
    ok, reason = _validate_flow_dict_entries(flow_dict)
    if not ok or not isinstance(flow_dict, dict):
        return False, reason

    return _verify_flow(
        flow_dict, v_left, v_right, spec["weights"], conflicts, stored_cw
    )


def _print_report(
    name: str,
    n_entities: int,
    n_conflicts: int,
    nx_sat: bool,
    nx_cut_weight: float | None,
    bf_sat: bool | None,
    bf_cut_weight: float | None,
    bf_conclusive: bool,
    stored_cut_weight: float | None,
    stored_cw_agrees: bool,
    solvers_agree: bool,
    cut_weights_agree: bool,
    cert_results: dict,
    ok: bool,
    sat_flag_agrees: bool = True,
) -> None:
    status = "PASS" if ok else "FAIL"
    print(f"\n{'=' * 30}")
    print(f"[{status}] {name}")
    print(f"  n={n_entities}  m={n_conflicts}")

    print("\n  Solver results:")
    print(f"  {'Solver':<12} {'sat':<8} {'cut_weight'}")
    print(f"  {'----------':<12} {'------':<8} {'----------'}")

    cw_str = str(nx_cut_weight) if nx_cut_weight is not None else "n/a"
    print(f"  {'NetworkX*':<12} {str(nx_sat):<8} {cw_str}")

    if bf_conclusive:
        cw_str = str(bf_cut_weight) if bf_cut_weight is not None else "n/a"
        print(f"  {'BF-enum':<12} {str(bf_sat):<8} {cw_str}")
    else:
        print(f"  {'BF-enum':<12} INCONCLUSIVE")

    if stored_cut_weight is not None:
        print(f"  {'stored':<12} {'-':<8} {str(stored_cut_weight)}")

    if not solvers_agree:
        print("\n  [FAIL] Solver disagreement on sat verdict")
    if not cut_weights_agree:
        print("\n  [FAIL] Solver disagreement on cut_weight")
    if not stored_cw_agrees:
        print(
            f"\n  [FAIL] Stored cut_weight {stored_cut_weight} != solver cut_weight {nx_cut_weight}"
        )
    if not sat_flag_agrees:
        print("\n  [FAIL] Stored sat flag disagrees with solver consensus")

    _print_cert_results(cert_results)


def _print_cert_results(cert_results: dict) -> None:
    for cert_name, (cert_ok, cert_note) in cert_results.items():
        if cert_ok is True:
            cert_status = "PASS"
        elif cert_ok is False:
            cert_status = "FAIL"
        else:
            cert_status = "SKIPPED"
        print(f"\n  Certificate check ({cert_name}): {cert_status}")
        if cert_note and cert_ok is not True:
            print(f"    {cert_note}")


def _check_cut_weights_agree(
    bf_conclusive: bool,
    nx_cut_weight: float | None,
    bf_cut_weight: float | None,
) -> bool:
    if not bf_conclusive:
        return True
    if nx_cut_weight is None or bf_cut_weight is None:
        return nx_cut_weight is bf_cut_weight
    return math.isclose(
        float(nx_cut_weight), float(bf_cut_weight), rel_tol=1e-9, abs_tol=1e-9
    )


def _check_stored_cut_weight(
    stored_cut_weight: object,
    nx_cut_weight: float | None,
) -> bool:
    if stored_cut_weight is None:
        return True
    if nx_cut_weight is None or not _is_finite_number(stored_cut_weight):
        return False
    return math.isclose(
        float(stored_cut_weight), float(nx_cut_weight), rel_tol=1e-9, abs_tol=1e-9
    )


def verify(spec: dict, name: str = "spec", require_cert: bool = False) -> bool:
    """
    Run two independent solvers + certificate checks on a weighted_exclusion spec.
    Prints results to stdout. Returns True on full agreement, False otherwise.
    Raises KeyError if spec is missing required keys.
    Raises ValueError if spec violates schema or domain constraints.
    Raises RuntimeError if all engines are inconclusive (R10).
    """
    _validate_spec(spec)

    entities = spec["entities"]
    entity_set = set(entities)

    # 1. NetworkX minimum_cut (primary, always conclusive)
    nx_sat, nx_cut_weight = _nx_solve(spec)

    # 2. BF-enum cross-check (graceful degradation if n > BF_CAP)
    bf_sat, bf_cut_weight, bf_conclusive = _bf_solve(spec)

    # Consensus on sat verdict
    conclusive_sats: list[bool] = []
    if nx_sat is not None:
        conclusive_sats.append(nx_sat)
    if bf_conclusive and bf_sat is not None:
        conclusive_sats.append(bf_sat)

    if not conclusive_sats:
        raise RuntimeError(
            "All verification engines inconclusive; cannot determine sat verdict"
        )

    solvers_agree = len(set(conclusive_sats)) == 1
    cut_weights_agree = _check_cut_weights_agree(
        bf_conclusive, nx_cut_weight, bf_cut_weight
    )

    stored_cut_weight = spec.get("cut_weight")
    stored_cw_agrees = _check_stored_cut_weight(stored_cut_weight, nx_cut_weight)

    # Certificate checks - dispatch on verdict modality (P6)
    cert_results: dict[str, tuple[bool | None, str]] = {}
    if nx_sat is True:
        cert_results["cover"] = _check_cover_cert(
            spec, entity_set, nx_cut_weight, require_cert  # type: ignore[arg-type]
        )
    elif nx_sat is False:
        cert_results["unsat_cert"] = _check_unsat_cert(
            spec, entity_set, nx_cut_weight, require_cert  # type: ignore[arg-type]
        )

    cert_ok = (
        all(v[0] is True for v in cert_results.values())
        if require_cert
        else all(v[0] is not False for v in cert_results.values())
    )

    sat_flag_agrees = True if "sat" not in spec else (solvers_agree and spec["sat"] is nx_sat)

    ok = solvers_agree and cut_weights_agree and stored_cw_agrees and sat_flag_agrees and cert_ok

    _print_report(
        name=name,
        n_entities=len(entities),
        n_conflicts=len(spec["conflicts"]),
        nx_sat=nx_sat,
        nx_cut_weight=nx_cut_weight,
        bf_sat=bf_sat,
        bf_cut_weight=bf_cut_weight,
        bf_conclusive=bf_conclusive,
        stored_cut_weight=stored_cut_weight,
        stored_cw_agrees=stored_cw_agrees,
        solvers_agree=solvers_agree,
        cut_weights_agree=cut_weights_agree,
        cert_results=cert_results,
        ok=ok,
        sat_flag_agrees=sat_flag_agrees,
    )

    return ok
