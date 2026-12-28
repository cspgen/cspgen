"""
Pattern 1 - Multi-Solver Consensus for pair_exclusion specs.
Called by tools/verify_puzzle.py via theories/registry.THEORY_REGISTRY.

3-solver cross-check (Z3+BFS, NetworkX, Clingo/ASP). Returns True only when
all conclusive solvers agree on SAT/UNSAT, tau, L_min, and N_paths, and any
present (or required) certificates pass validation.
"""

from __future__ import annotations

import logging

import networkx as nx
import z3

from theories.pair_exclusion.prefilter import (
    build_predation_graph,
    compute_tau,
    is_alcuin_deadlocked,
    min_split_capacity,
)
from theories.pair_exclusion.replay_validator import replay_validator
from theories.pair_exclusion.solver import PairExclusionTheory
from theories.pair_exclusion.solver_asp import HorizonExhaustedError, solve_asp
from theories.pair_exclusion.solver_nx import solve_nx
from theories.pair_exclusion.valid_state import validate_semantics

logger = logging.getLogger(__name__)


def _validate_optional_metadata(spec: dict, n_objects: int) -> None:
    """Validate optional n, N, alcuin, solvable_at_tau, and regime metadata."""
    if "n" in spec and spec["n"] is not None:
        n_val = spec["n"]
        if isinstance(n_val, bool) or not isinstance(n_val, int):
            raise ValueError(f"metadata 'n' must be an integer (bool excluded), got {n_val!r}")
        if n_val != n_objects - 1:
            raise ValueError(
                f"metadata 'n' ({n_val}) does not match len(objects) - 1 ({n_objects - 1})"
            )
    if "N" in spec and spec["N"] is not None:
        total_val = spec["N"]
        if isinstance(total_val, bool) or not isinstance(total_val, int):
            raise ValueError(f"metadata 'N' must be an integer (bool excluded), got {total_val!r}")
        if total_val != n_objects:
            raise ValueError(
                f"metadata 'N' ({total_val}) does not match len(objects) ({n_objects})"
            )
    if "alcuin" in spec and spec["alcuin"] is not None:
        alcuin_val = spec["alcuin"]
        if isinstance(alcuin_val, bool) or not isinstance(alcuin_val, int) or alcuin_val < 1:
            raise ValueError(
                f"metadata 'alcuin' must be an integer >= 1 (bool excluded), got {alcuin_val!r}"
            )
    if "solvable_at_tau" in spec and spec["solvable_at_tau"] is not None:
        solvable_val = spec["solvable_at_tau"]
        if not isinstance(solvable_val, bool):
            raise ValueError(
                f"metadata 'solvable_at_tau' must be a bool, got {solvable_val!r}"
            )
    if "regime" in spec and spec["regime"] is not None:
        regime_val = spec["regime"]
        if not isinstance(regime_val, str) or regime_val not in ("split", "shuttle", "unsolvable"):
            raise ValueError(
                f"metadata 'regime' must be one of ('split', 'shuttle', 'unsolvable'), got {regime_val!r}"
            )


def _is_standard_boundary(spec: dict) -> bool:
    """Return True iff all objects start on one bank and finish on the opposite bank."""
    start_banks = set(spec["start"].values())
    goal_banks = set(spec["goal"].values())
    return (start_banks == {"L"} and goal_banks == {"R"}) or (
        start_banks == {"R"} and goal_banks == {"L"}
    )


def _validate_spec(spec: dict) -> None:  # noqa: C901  # Structural: R7 flat boundary checklist
    """Boundary schema and domain validation (R7). Raises KeyError / ValueError."""
    if not isinstance(spec, dict):
        raise ValueError(f"puzzle spec must be a dict, got {type(spec).__name__}")

    for key in ("objects", "escort", "capacity", "start", "goal", "predation"):
        if key not in spec:
            raise KeyError(f"puzzle spec missing required key: '{key}'")

    objects = spec["objects"]
    if not isinstance(objects, list):
        raise ValueError(f"'objects' must be a list, got {type(objects).__name__}")
    if len(objects) < 2:
        raise ValueError(f"'objects' must contain at least 2 entries, got {len(objects)}")
    try:
        obj_set = set(objects)
    except TypeError as err:
        raise ValueError(f"all objects must be hashable identifiers: {err}") from err
    if len(objects) != len(obj_set):
        raise ValueError("duplicate entries found in 'objects'")

    escort = spec["escort"]
    try:
        escort_in = escort in obj_set
    except TypeError as err:
        raise ValueError(f"'escort' must be hashable: {escort!r}") from err
    if not escort_in:
        raise ValueError(f"'escort' {escort!r} must be an element of 'objects'")

    capacity = spec["capacity"]
    if not isinstance(capacity, int) or isinstance(capacity, bool) or capacity <= 0:
        raise ValueError(f"'capacity' must be a positive integer, got {capacity!r}")

    for bank_key in ("start", "goal"):
        bank_map = spec[bank_key]
        if not isinstance(bank_map, dict):
            raise ValueError(f"'{bank_key}' must be a dict, got {type(bank_map).__name__}")

        bank_keys_set = set(bank_map.keys())
        if bank_keys_set != obj_set:
            missing = obj_set - bank_keys_set
            extra = bank_keys_set - obj_set
            reasons = []
            if missing:
                reasons.append(f"missing objects {sorted(missing, key=str)}")
            if extra:
                reasons.append(f"unknown objects {sorted(extra, key=str)}")
            raise ValueError(
                f"'{bank_key}' mapping must cover all 'objects': {', '.join(reasons)}"
            )

        for o, loc in bank_map.items():
            if not isinstance(loc, str) or loc not in ("L", "R"):
                raise ValueError(
                    f"'{bank_key}' location for {o!r} must be 'L' or 'R', got {loc!r}"
                )

    if spec["start"] == spec["goal"]:
        raise ValueError("'start' and 'goal' states must differ")

    predation = spec["predation"]
    if not isinstance(predation, list):
        raise ValueError(f"'predation' must be a list, got {type(predation).__name__}")

    for i, pair in enumerate(predation):
        if not (isinstance(pair, (tuple, list)) and len(pair) == 2):
            raise ValueError(f"predation pair at index {i} must be a 2-tuple: {pair!r}")
        u, v = pair
        try:
            u_in = u in obj_set
            v_in = v in obj_set
        except TypeError as e:
            raise ValueError(
                f"predation endpoints must be hashable: {pair!r}"
            ) from e
        if not u_in or not v_in:
            unknown = [x for x in (u, v) if x not in obj_set]
            raise ValueError(
                f"predation pair ({u!r}, {v!r}) references object not in 'objects': {unknown}"
            )
        if u == escort or v == escort:
            raise ValueError(f"predation pair ({u!r}, {v!r}) must not include escort {escort!r}")
        if u == v:
            raise ValueError(f"predation pair ({u!r}, {v!r}) cannot be a self-loop")

    sat_cert = spec.get("sat_certificate")
    if sat_cert is not None and sat_cert not in ("SAT", "UNSAT"):
        raise ValueError(f"invalid sat_certificate: {sat_cert!r}")

    tau_val = spec.get("tau")
    if tau_val is not None and (isinstance(tau_val, bool) or not isinstance(tau_val, int) or tau_val < 0):
        raise ValueError(f"'tau' must be a non-negative integer, got {tau_val!r}")

    sat_val = spec.get("sat")
    if sat_val is not None and not isinstance(sat_val, bool):
        raise ValueError(f"'sat' must be a bool, got {sat_val!r}")
    _validate_optional_metadata(spec, len(objects))
    validate_semantics(spec)


def _primary_solve(
    spec: dict,
) -> tuple[bool | None, int | None, int | None, int | None, dict | None, bool]:
    """Primary Z3+BFS solver. Returns (sat, tau, L_min, N_paths, model, conclusive)."""
    try:
        res = PairExclusionTheory().solve(spec)
    except (z3.Z3Exception, RuntimeError) as exc:
        logger.warning("Primary Z3+BFS solver inconclusive: %s", exc)
        return (None, None, None, None, None, False)
    rec = res.formal_record
    lmin = rec.get("L_min") if res.sat else None
    npaths = rec.get("N_paths") if res.sat else None
    return (res.sat, rec.get("tau"), lmin, npaths, res.model, True)


def _nx_solve(spec: dict) -> tuple[bool | None, int | None, int | None, int | None, bool]:
    """NetworkX state-graph solver. Returns (sat, tau, L_min, N_paths, conclusive)."""
    try:
        res = solve_nx(spec)
    except RuntimeError as exc:
        logger.warning("NetworkX solver inconclusive: %s", exc)
        return (None, None, None, None, False)
    rec = res.formal_record
    lmin = rec.get("L_min") if res.sat else None
    npaths = rec.get("N_paths") if res.sat else None
    return (res.sat, rec.get("tau"), lmin, npaths, True)


def _asp_solve(spec: dict) -> tuple[bool | None, int | None, int | None, bool]:
    """Clingo/ASP solver. Returns (sat, L_min, N_paths, conclusive)."""
    try:
        res = solve_asp(spec)
    except (HorizonExhaustedError, RuntimeError) as exc:
        logger.warning("ASP solver inconclusive: %s", exc)
        return (None, None, None, False)
    return (res["sat"], res.get("L_min"), res.get("N_paths"), True)


def _check_int_metric(
    spec: dict,
    field: str,
    expected: int | None,
    require_cert: bool,
) -> tuple[bool | None, str]:
    """Check an integer certificate metric against expected consensus value (P5/P6.2)."""
    val = spec.get(field)
    if val is None:
        if require_cert:
            return False, f"missing required '{field}'"
        return None, f"no {field} provided (skipped)"
    if isinstance(val, bool) or not isinstance(val, int):
        return False, f"'{field}' must be an integer, got {val!r}"
    if expected is not None and val != expected:
        return False, f"'{field}' {val} != consensus {expected}"
    return True, ""


def _check_sat_certificate(spec: dict, require_cert: bool) -> tuple[bool | None, str]:
    """Check sat_certificate on a SAT consensus verdict."""
    cert = spec.get("sat_certificate")
    if cert is None:
        if require_cert:
            return False, "missing required 'sat_certificate'"
        return None, "no sat_certificate provided (skipped)"
    if cert != "SAT":
        return False, f"sat_certificate is {cert!r}, expected 'SAT'"
    return True, ""


def _check_sat_witness(
    spec: dict,
    consensus_lmin: int | None,
    require_cert: bool,
) -> tuple[bool | None, str]:
    """Reconstruct and replay-validate stored witness steps without raising (P5)."""
    witness = spec.get("witness")
    if witness is None:
        if require_cert:
            return False, "missing required 'witness'"
        return None, "no witness provided (skipped)"
    if not isinstance(witness, list) or not witness:
        return False, "witness must be a non-empty list"
    if consensus_lmin is not None and len(witness) != consensus_lmin:
        return False, f"witness length {len(witness)} != consensus L_min={consensus_lmin}"

    escort = spec["escort"]
    state = dict(spec["start"])
    model: dict[int, dict] = {0: dict(state)}
    expected_dir = "L->R" if state[escort] == "L" else "R->L"

    for i, entry in enumerate(witness, start=1):
        if not isinstance(entry, dict):
            return False, f"witness[{i - 1}] must be a dict, got {type(entry).__name__}"
        if entry.get("step") != i or isinstance(entry.get("step"), bool):
            return False, f"witness step number mismatch at index {i}: got {entry.get('step')!r}"
        direction = entry.get("dir")
        if direction != expected_dir:
            return False, f"witness step {i} dir {direction!r} != expected {expected_dir!r}"
        cargo = entry.get("cargo")
        if not isinstance(cargo, list):
            return False, f"witness step {i} cargo must be a list"
        if len(cargo) > spec["capacity"]:
            return False, f"witness step {i} cargo exceeds capacity {spec['capacity']}"
        dest = "R" if direction == "L->R" else "L"
        state = dict(state)
        state[escort] = dest
        for obj in cargo:
            try:
                if obj not in state:
                    return False, f"witness step {i} cargo contains unknown object {obj!r}"
            except TypeError:
                return False, f"witness step {i} cargo contains unhashable object {obj!r}"
            if obj == escort:
                return False, f"witness step {i} cargo must not include escort {escort!r}"
            state[obj] = dest
        if len(set(cargo)) != len(cargo):
            return False, f"witness step {i} cargo contains duplicate objects"
        model[i] = state
        expected_dir = "R->L" if expected_dir == "L->R" else "L->R"

    if not replay_validator(spec, model):
        return False, "witness failed replay_validator simulation"
    return True, ""


def _check_koenig_matching(
    spec: dict,
    cert: dict,
    consensus_tau: int,
) -> tuple[bool | None, str]:
    """Validate Koenig matching UNSAT certificate without raising (P5)."""
    if spec["capacity"] >= consensus_tau:
        return False, f"Koenig matching inapplicable when capacity={spec['capacity']} >= tau={consensus_tau}"
    cert_tau = cert.get("tau")
    if isinstance(cert_tau, bool) or not isinstance(cert_tau, int) or cert_tau != consensus_tau:
        return False, f"unsat_certificate.tau ({cert_tau!r}) != consensus tau={consensus_tau}"
    cert_cap = cert.get("capacity")
    if (
        isinstance(cert_cap, bool)
        or not isinstance(cert_cap, int)
        or cert_cap != spec["capacity"]
        or cert_cap < 0
        or cert_cap >= consensus_tau
    ):
        return (
            False,
            f"unsat_certificate.capacity ({cert_cap!r}) must equal spec capacity "
            f"({spec['capacity']}) and satisfy 0 <= capacity < tau ({consensus_tau})",
        )
    matching = cert.get("matching")
    if not isinstance(matching, list) or len(matching) != consensus_tau:
        return False, f"unsat_certificate.matching length must equal tau={consensus_tau}"

    pred_set = {frozenset({u, v}) for u, v in spec["predation"]}
    seen_nodes: set = set()
    for pair in matching:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            return False, f"matching pair must be a 2-tuple, got {pair!r}"
        u, v = pair
        try:
            edge_key = frozenset({u, v})
            in_pred = edge_key in pred_set
            overlap = u in seen_nodes or v in seen_nodes
        except TypeError:
            return False, f"unhashable endpoint in matching pair {pair!r}"
        if not in_pred:
            return False, f"matching pair ({u!r}, {v!r}) is not in predation"
        if u == v or overlap:
            return False, f"matching pairs must be vertex-disjoint; conflict at ({u!r}, {v!r})"
        seen_nodes.add(u)
        seen_nodes.add(v)
    return True, ""


def _check_unsat_certificate(
    spec: dict,
    consensus_tau: int,
    require_cert: bool,
) -> tuple[bool | None, str]:
    """Validate unsat_certificate on an UNSAT consensus verdict without raising (P5)."""
    cert = spec.get("unsat_certificate")
    if cert is None:
        if require_cert:
            return False, "missing required 'unsat_certificate'"
        return None, "no unsat_certificate provided (skipped)"
    if not isinstance(cert, dict):
        return False, f"'unsat_certificate' must be a dict, got {type(cert).__name__}"

    cert_type = cert.get("type")
    theorem = cert.get("theorem")
    if cert_type == "structural" and theorem == "Koenig":
        return _check_koenig_matching(spec, cert, consensus_tau)
    if cert_type == "structural" and theorem == "Star_Deadlock":
        G = build_predation_graph(spec)
        if consensus_tau != 1 or spec["capacity"] != 1 or max((d for _, d in G.degree()), default=0) < 3:
            return False, "Star_Deadlock certificate requires tau=1, capacity=1, max_degree >= 3"
        return True, ""
    if cert_type == "bfs_frontier":
        sizes = cert.get("frontier_sizes")
        if cert.get("status") != "UNSAT" or not isinstance(sizes, list) or not sizes:
            return False, "bfs_frontier unsat_certificate must have status='UNSAT' and non-empty frontier_sizes"
        return True, ""
    return False, f"unsupported unsat_certificate type={cert_type!r}, theorem={theorem!r}"


def _check_unsat_contamination(spec: dict) -> tuple[bool, str]:
    """Reject SAT-only fields present on an UNSAT spec."""
    if spec.get("sat_certificate") is not None:
        return False, f"UNSAT spec has sat_certificate={spec['sat_certificate']!r}"
    if spec.get("L_min") is not None:
        return False, f"UNSAT spec has non-null L_min={spec['L_min']!r}"
    npaths = spec.get("N_paths")
    if npaths is not None and (isinstance(npaths, bool) or npaths != 0):
        return False, f"UNSAT spec has invalid N_paths={npaths!r}"
    if spec.get("witness") is not None:
        return False, "UNSAT spec must not carry witness"
    return True, ""


def _check_standard_alcuin_metadata(
    spec: dict,
    pred_graph: nx.Graph,
    consensus_sat: bool,
    consensus_tau: int,
    *,
    has_alcuin: bool,
    has_solvable: bool,
    has_regime: bool,
    results: dict[str, tuple[bool | None, str]],
) -> None:
    """Validate alcuin, solvable_at_tau, and regime on standard-boundary instances."""
    deadlocked = (
        False
        if consensus_tau == 0
        else is_alcuin_deadlocked(spec["predation"], consensus_tau)
    )
    if has_alcuin:
        expected_alcuin = (
            1 if consensus_tau == 0 else (consensus_tau + 1 if deadlocked else consensus_tau)
        )
        if spec["alcuin"] != expected_alcuin:
            results["alcuin"] = (
                False,
                f"stored alcuin={spec['alcuin']} != expected {expected_alcuin}",
            )
        else:
            results["alcuin"] = (True, "")
    if has_solvable:
        expected_solvable = True if consensus_tau == 0 else (not deadlocked)
        if spec["solvable_at_tau"] is not expected_solvable:
            results["solvable_at_tau"] = (
                False,
                f"stored solvable_at_tau={spec['solvable_at_tau']} != expected {expected_solvable}",
            )
        else:
            results["solvable_at_tau"] = (True, "")
    if has_regime:
        split_cap = min_split_capacity(pred_graph)
        if consensus_tau == 0:
            cap_eval = spec["capacity"] if consensus_sat else 1
            expected_regime = "split" if split_cap <= cap_eval else "shuttle"
        elif consensus_sat:
            expected_regime = "split" if split_cap <= spec["capacity"] else "shuttle"
        else:
            expected_regime = (
                "split"
                if split_cap <= consensus_tau
                else ("unsolvable" if deadlocked else "shuttle")
            )
        if spec["regime"] != expected_regime:
            results["regime"] = (
                False,
                f"stored regime={spec['regime']!r} != expected {expected_regime!r}",
            )
        else:
            results["regime"] = (True, "")


def _probe_pair_exclusion_sat(spec: dict, capacity: int) -> bool:
    """Solve spec at capacity with Z3+BFS, falling back to NetworkX before failing closed."""
    probe_spec = {**spec, "capacity": capacity}
    try:
        return PairExclusionTheory().solve(probe_spec).sat
    except (z3.Z3Exception, RuntimeError) as primary_exc:
        logger.warning(
            "Primary probe failed at capacity=%d (%s); falling back to NetworkX",
            capacity,
            primary_exc,
        )
        try:
            return solve_nx(probe_spec).sat
        except RuntimeError as nx_exc:
            raise RuntimeError(
                f"metadata probe inconclusive at capacity={capacity}: "
                f"primary={primary_exc}; networkx={nx_exc}"
            ) from nx_exc


def _check_non_standard_alcuin(
    spec: dict,
    consensus_sat: bool,
    min_cap: int,
    has_solvable: bool,
) -> tuple[bool, str]:
    """Validate alcuin on non-standard boundaries via monotonicity and exact solver probes."""
    cap = spec["capacity"]
    alcuin_val = spec["alcuin"]
    if consensus_sat and alcuin_val > cap:
        return False, f"stored alcuin={alcuin_val} > capacity={cap} on SAT spec"
    if not consensus_sat and alcuin_val <= cap:
        return False, f"stored alcuin={alcuin_val} <= capacity={cap} on UNSAT spec"
    if has_solvable and spec["solvable_at_tau"] is not (alcuin_val <= min_cap):
        return (
            False,
            f"stored alcuin={alcuin_val} conflicts with solvable_at_tau={spec['solvable_at_tau']}",
        )
    try:
        sat_at_alcuin = (
            consensus_sat
            if alcuin_val == cap
            else _probe_pair_exclusion_sat(spec, alcuin_val)
        )
        sat_below = (
            False
            if alcuin_val == 1
            else _probe_pair_exclusion_sat(spec, alcuin_val - 1)
        )
    except RuntimeError as exc:
        return False, f"metadata probe inconclusive: {exc}"
    if not sat_at_alcuin:
        return False, f"stored alcuin={alcuin_val} is not solvable"
    if sat_below:
        return False, f"stored alcuin={alcuin_val} is not minimal (capacity {alcuin_val - 1} is SAT)"
    return True, ""


def _check_non_standard_solvable(
    spec: dict,
    consensus_sat: bool,
    min_cap: int,
    has_alcuin: bool,
) -> tuple[bool, str]:
    """Validate solvable_at_tau on non-standard boundaries via monotonicity and exact solver probes."""
    cap = spec["capacity"]
    solvable_val = spec["solvable_at_tau"]
    if consensus_sat and cap <= min_cap and solvable_val is not True:
        return False, f"stored solvable_at_tau={solvable_val} conflicts with SAT at capacity={cap}"
    if not consensus_sat and cap >= min_cap and solvable_val is not False:
        return False, f"stored solvable_at_tau={solvable_val} conflicts with UNSAT at capacity={cap}"
    if has_alcuin and solvable_val is not (spec["alcuin"] <= min_cap):
        return (
            False,
            f"stored solvable_at_tau={solvable_val} conflicts with alcuin={spec['alcuin']}",
        )
    if cap == min_cap:
        return True, ""
    try:
        actual_solvable = _probe_pair_exclusion_sat(spec, min_cap)
    except RuntimeError as exc:
        return False, f"metadata probe inconclusive: {exc}"
    if solvable_val is not actual_solvable:
        return False, f"stored solvable_at_tau={solvable_val} != expected {actual_solvable}"
    return True, ""


def _evaluate_alcuin_metadata(
    spec: dict,
    consensus_sat: bool,
    consensus_tau: int,
    results: dict[str, tuple[bool | None, str]],
    pred_graph: nx.Graph | None = None,
) -> None:
    """Check stored alcuin, solvable_at_tau, and regime metadata against solver consensus."""
    has_alcuin = "alcuin" in spec and spec["alcuin"] is not None
    has_solvable = "solvable_at_tau" in spec and spec["solvable_at_tau"] is not None
    has_regime = "regime" in spec and spec["regime"] is not None
    if not (has_alcuin or has_solvable or has_regime):
        return
    is_standard = _is_standard_boundary(spec)
    graph = pred_graph if pred_graph is not None else build_predation_graph(spec)
    if is_standard:
        _check_standard_alcuin_metadata(
            spec,
            graph,
            consensus_sat,
            consensus_tau,
            has_alcuin=has_alcuin,
            has_solvable=has_solvable,
            has_regime=has_regime,
            results=results,
        )
        return
    min_cap = max(consensus_tau, 1)
    if consensus_tau == 0:
        if has_alcuin:
            if spec["alcuin"] != 1:
                results["alcuin"] = (False, f"stored alcuin={spec['alcuin']} != expected 1")
            else:
                results["alcuin"] = (True, "")
        if has_solvable:
            if spec["solvable_at_tau"] is not True:
                results["solvable_at_tau"] = (
                    False,
                    f"stored solvable_at_tau={spec['solvable_at_tau']} != expected True",
                )
            else:
                results["solvable_at_tau"] = (True, "")
        if has_regime:
            if spec["regime"] == "unsolvable":
                results["regime"] = (
                    False,
                    "stored regime='unsolvable' is invalid when tau == 0",
                )
            else:
                results["regime"] = (True, "")
        return
    if has_alcuin:
        results["alcuin"] = _check_non_standard_alcuin(
            spec, consensus_sat, min_cap, has_solvable
        )
    if has_solvable:
        results["solvable_at_tau"] = _check_non_standard_solvable(
            spec, consensus_sat, min_cap, has_alcuin
        )
    if has_regime:
        if consensus_sat and spec["regime"] == "unsolvable":
            results["regime"] = (False, "stored regime='unsolvable' on SAT spec")
        else:
            results["regime"] = (True, "")


def _evaluate_certificates(
    spec: dict,
    consensus_sat: bool,
    consensus_tau: int,
    consensus_lmin: int | None,
    consensus_npaths: int | None,
    require_cert: bool,
    pred_graph: nx.Graph | None = None,
) -> dict[str, tuple[bool | None, str]]:
    """Run verdict-gated certificate checks (P6.4/P6.2/P5)."""
    results: dict[str, tuple[bool | None, str]] = {}
    if "tau" in spec and spec["tau"] is not None:
        results["tau"] = _check_int_metric(spec, "tau", consensus_tau, require_cert)
    if "sat" in spec and spec["sat"] is not None:
        if spec["sat"] != consensus_sat:
            results["sat"] = (False, f"stored sat={spec['sat']} != consensus {consensus_sat}")
        else:
            results["sat"] = (True, "")
    _evaluate_alcuin_metadata(
        spec, consensus_sat, consensus_tau, results, pred_graph=pred_graph
    )

    if consensus_sat:
        results["sat_certificate"] = _check_sat_certificate(spec, require_cert)
        results["L_min"] = _check_int_metric(spec, "L_min", consensus_lmin, require_cert)
        results["N_paths"] = _check_int_metric(spec, "N_paths", consensus_npaths, require_cert)
        results["witness"] = _check_sat_witness(spec, consensus_lmin, require_cert)
    else:
        contam_ok, contam_msg = _check_unsat_contamination(spec)
        if not contam_ok:
            results["cross_modality"] = (False, contam_msg)
        results["unsat_certificate"] = _check_unsat_certificate(spec, consensus_tau, require_cert)

    return results


def _witness_summary(model: dict, escort: str) -> str:
    steps = sorted(model.keys())
    lines = []
    for i, s in enumerate(steps[:-1]):
        prev, curr = model[s], model[steps[i + 1]]
        moved = [o for o in curr if o != escort and curr[o] != prev.get(o)]
        direction = "->" if curr.get(escort) == "R" else "<-"
        lines.append(f"  step {steps[i + 1]!s:>2}: {direction}  {moved}")
    return "\n".join(lines)


def _print_report(
    name: str,
    tau: int,
    n_prey: int,
    grade: dict,
    solvers: dict,
    disagreements: list[str],
    cert_results: dict[str, tuple[bool | None, str]],
    consensus_sat: bool,
    L_min: int | None,
    N_paths: int | None,
    primary_model: dict | None,
    spec: dict,
    ok: bool,
) -> None:
    status = "PASS" if ok else "FAIL"

    print(f"\n{'='*60}")
    print(f"[{status}] {name}")
    print(f"  tau={tau}  n={n_prey}  grade={grade.get('tier', '?')}  score={grade.get('score', '?')}")

    print("\n  Solver results:")
    for solver_name, res in solvers.items():
        if not res["conclusive"]:
            print(f"  [WARNING] {solver_name} solver inconclusive -- excluded from cross-check")
    print(f"  {'Solver':<12} {'sat':<13} {'L_min':<8} {'N_paths'}")
    print(f"  {'-'*40}")

    for solver_name, res in solvers.items():
        if not res["conclusive"]:
            sat_str = "INCONCLUSIVE"
        else:
            sat_str = str(res["sat"])
        lmin_str = str(res["L_min"]) if res["L_min"] is not None else "-"
        npath_str = str(res["N_paths"]) if res["N_paths"] is not None else "-"
        print(f"  {solver_name:<12} {sat_str:<13} {lmin_str:<8} {npath_str}")

    if disagreements:
        print("\n  Disagreements:")
        for d in disagreements:
            print(d)

    if cert_results:
        print("\n  Certificates:")
        for cname, (cok, msg) in cert_results.items():
            label = "SKIPPED" if cok is None else ("PASS" if cok else "FAIL")
            detail = f" ({msg})" if msg else ""
            print(f"  {cname:<20} {label}{detail}")

    if consensus_sat:
        print(f"\n  SAT proof -- witness ({L_min} steps, {N_paths} path(s)):")
        if primary_model:
            print(_witness_summary(primary_model, spec["escort"]))
        elif isinstance(spec.get("witness"), list):
            for move in spec["witness"]:
                if isinstance(move, dict):
                    step = move.get("step", "?")
                    direction = "->" if move.get("dir") == "L->R" else "<-"
                    cargo = move.get("cargo", "?")
                    print(f"  step {step!s:>2}: {direction}  {cargo}")

    unsat_cert = spec.get("unsat_certificate")
    if not consensus_sat and isinstance(unsat_cert, dict):
        cap = unsat_cert.get("capacity", "?")
        tau_val = unsat_cert.get("tau", "?")
        print(f"\n  UNSAT certificate (cap={cap}, tau={tau_val}):")
        raw_matching = unsat_cert.get("matching", [])
        if isinstance(raw_matching, list):
            valid_pairs = [
                f"({m[0]},{m[1]})"
                for m in raw_matching
                if isinstance(m, (tuple, list)) and len(m) == 2
            ]
            pairs_str = ", ".join(valid_pairs)
            print(f"  Koenig matching of size {len(valid_pairs)}: {pairs_str}")
        proof_text = unsat_cert.get("proof")
        if proof_text:
            print(f"  {proof_text}")


def _check_solver_consensus(
    conclusive: dict[str, dict],
) -> tuple[bool, bool, bool, bool, bool, int | None, int | None, list[str]]:
    """Evaluate raw-sentinel consensus over all conclusive engines (P6.5/R10)."""
    disagreements: list[str] = []
    sats = {res["sat"] for res in conclusive.values()}
    sats_agree = len(sats) == 1
    if not sats_agree:
        for sname, res in conclusive.items():
            disagreements.append(f"  {sname}: sat={res['sat']}")
        return False, False, False, False, False, None, None, disagreements

    consensus_sat = bool(next(iter(sats)))
    taus = {res["tau"] for sname, res in conclusive.items() if sname != "ASP"}
    taus_agree = len(taus) <= 1
    if not taus_agree:
        disagreements.append(f"  tau disagreement across engines: {sorted(taus, key=str)}")

    if not consensus_sat:
        all_lmins = {res["L_min"] for res in conclusive.values()}
        lmins_agree = len(all_lmins) == 1
        if not lmins_agree:
            disagreements.append(f"  UNSAT L_min disagreement: {sorted(all_lmins, key=str)}")
        return consensus_sat, sats_agree, taus_agree, lmins_agree, True, None, None, disagreements

    all_lmins = {res["L_min"] for res in conclusive.values()}
    all_npaths = {res["N_paths"] for res in conclusive.values()}
    lmins_agree = len(all_lmins) == 1
    npaths_agree = len(all_npaths) == 1
    if not lmins_agree:
        disagreements.append(f"  L_min disagreement: {sorted(all_lmins, key=str)}")
    if not npaths_agree:
        disagreements.append(f"  N_paths disagreement: {sorted(all_npaths, key=str)}")

    c_lmin = next(iter(all_lmins)) if lmins_agree else None
    c_npaths = next(iter(all_npaths)) if npaths_agree else None
    return consensus_sat, sats_agree, taus_agree, lmins_agree, npaths_agree, c_lmin, c_npaths, disagreements


def verify(spec: dict, name: str = "spec", require_cert: bool = False) -> bool:
    """
    Run 3-solver cross-check on a pair_exclusion spec dict.
    Prints results to stdout. Returns True on agreement, False on any disagreement
    or invalid certificate.
    Raises KeyError if the spec is missing required keys.
    Raises ValueError if the spec is structurally or domain invalid.
    Raises RuntimeError if fewer than 2 verification engines are conclusive.
    """
    _validate_spec(spec)

    escort = spec["escort"]
    n_prey = len([o for o in spec["objects"] if o != escort])
    raw_grade = spec.get("puzzle_grade")
    grade: dict = raw_grade if isinstance(raw_grade, dict) else {}

    # Validate bipartiteness up-front via structural graph construction.
    pred_graph = build_predation_graph(spec)
    if not nx.is_bipartite(pred_graph):
        raise ValueError("Predation graph is not bipartite; tau is undefined.")
    graph_tau = compute_tau(pred_graph)

    p_sat, p_tau, p_lmin, p_npaths, primary_model, p_conclusive = _primary_solve(spec)
    nx_sat, nx_tau, nx_lmin, nx_npaths, nx_conclusive = _nx_solve(spec)
    asp_sat, asp_lmin, asp_npaths, asp_conclusive = _asp_solve(spec)

    solvers = {
        "Z3+BFS*": {
            "sat": p_sat,
            "tau": p_tau,
            "L_min": p_lmin,
            "N_paths": p_npaths,
            "conclusive": p_conclusive,
        },
        "NetworkX": {
            "sat": nx_sat,
            "tau": nx_tau,
            "L_min": nx_lmin,
            "N_paths": nx_npaths,
            "conclusive": nx_conclusive,
        },
        "ASP": {
            "sat": asp_sat,
            "tau": None,
            "L_min": asp_lmin,
            "N_paths": asp_npaths,
            "conclusive": asp_conclusive,
        },
    }

    conclusive = {sname: res for sname, res in solvers.items() if res["conclusive"]}
    if not conclusive:
        raise RuntimeError("All verification engines inconclusive; cannot determine sat verdict")
    if len(conclusive) < 2:
        only_engine = next(iter(conclusive))
        n_conclusive = len(conclusive)
        n_inconclusive = len(solvers) - n_conclusive
        raise RuntimeError(
            f"Insufficient verification consensus: only {n_conclusive} engine ({only_engine}) conclusive "
            f"({n_inconclusive} engines inconclusive); at least 2 independent engines are required"
        )

    (
        consensus_sat,
        sats_agree,
        taus_agree,
        lmins_agree,
        npaths_agree,
        consensus_lmin,
        consensus_npaths,
        disagreements,
    ) = _check_solver_consensus(conclusive)

    cert_results: dict[str, tuple[bool | None, str]] = {}
    if sats_agree and taus_agree and lmins_agree and npaths_agree:
        cert_results = _evaluate_certificates(
            spec,
            consensus_sat=consensus_sat,
            consensus_tau=graph_tau,
            consensus_lmin=consensus_lmin,
            consensus_npaths=consensus_npaths,
            require_cert=require_cert,
            pred_graph=pred_graph,
        )

    certs_ok = all(cok is not False for cok, _ in cert_results.values())
    ok = sats_agree and taus_agree and lmins_agree and npaths_agree and certs_ok

    _print_report(
        name=name,
        tau=graph_tau,
        n_prey=n_prey,
        grade=grade,
        solvers=solvers,
        disagreements=disagreements,
        cert_results=cert_results,
        consensus_sat=consensus_sat,
        L_min=consensus_lmin,
        N_paths=consensus_npaths,
        primary_model=primary_model,
        spec=spec,
        ok=ok,
    )

    return ok
