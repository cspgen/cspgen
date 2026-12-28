"""
Theory-agnostic puzzle verifier. Reads the 'theory' field from each spec JSON
and dispatches to the matching verifier via theories.registry.THEORY_REGISTRY.
MacroDAG specs (format: macro_dag / macro_dag_v1) are dispatched to _verify_macro_dag.

Usage:
    python3 tools/verify_puzzle.py generated/pair_exclusion/tau3_n15_lmin11_5.json
    python3 tools/verify_puzzle.py generated/pair_exclusion/*.json
    python3 tools/verify_puzzle.py generated/macro_dag/linear_min_t12_t22a_sat.json

Exits 0 if all solvers agree, 1 if any disagreement is found.
"""

import argparse
import contextlib
import copy
import io
import json
import math
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, cast

sys.path.insert(0, str(Path(__file__).parent.parent))

from pydantic import ValidationError

from cspgen._cli_envelope import emit_json, parse_args_json_aware
from theories.base import load_theory
from theories.dimensions import Dimension
from theories.interlock import DuplicateInputPortError, InjectContract, inject
from theories.interlock_registry import INTERLOCK_REGISTRY
from theories.macro_dag import (
    MacroDAG,
    _bare_type_from_unit_id,
    _edge_to_dim,
    _port_from_slug,
    _unit_id_from_slug,
)
from theories.macro_dag_certified import CertifiedMacroDAGSpec
from theories.parallel_workflow_cover.spec_models import (
    CertifiedParallelWorkflowCoverSpec,
)
from theories.registry import THEORY_REGISTRY
from theories.weighted_exclusion.certifying_verifier import (
    verify_candidate as weighted_exclusion_verify_candidate,
)


def _unit_is_sat(theory: str, rec: dict[str, Any]) -> bool:
    """Return True iff a single MacroDAG unit formal_record is SAT."""
    if theory == "critical_path_scheduling":
        return rec.get("sat") is True
    if theory == "step_precedence":
        return rec.get("is_dag") is True
    return rec.get("sat_certificate") is not None and rec.get("unsat_certificate") is None


def _check_sat_consistency(
    fresh_records: dict[str, dict[str, Any]],
    spec: dict[str, Any],
) -> None:
    """Enforce TC4 single-UNSAT-core isolation across all units in the MacroDAG."""
    unit_specs = spec["unit_specs"]
    unsat_units = sorted(
        uid
        for uid, rec in fresh_records.items()
        if not _unit_is_sat(str(unit_specs[uid]["theory"]), rec)
    )
    if spec["sat"] is True and unsat_units:
        raise RuntimeError(f"SAT twin has UNSAT unit(s): {unsat_units}")
    if spec["sat"] is False and len(unsat_units) != 1:
        raise RuntimeError(
            f"TC4 violation: UNSAT twin must isolate UNSAT to 1 unit, found {unsat_units}"
        )


def _validate_bipartite_matching(
    matching: Any,
    unit_spec: dict[str, Any],
    tau: int,
) -> None:
    """Validate that matching is a vertex-disjoint edge subset of size tau."""
    if not isinstance(matching, list) or len(matching) != tau:
        raise RuntimeError(
            f"expected Max_matching of length {tau}, got {matching!r}"
        )
    valid_edges = {frozenset((u, v)) for u, v in unit_spec.get("edges", [])}
    used_vertices: set[str] = set()
    for pair in matching:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise RuntimeError(f"invalid matching pair {pair!r}")
        u, v = pair[0], pair[1]
        if frozenset((u, v)) not in valid_edges:
            raise RuntimeError(f"matching pair {pair!r} is not a graph edge")
        if u in used_vertices or v in used_vertices:
            raise RuntimeError(f"matching pair {pair!r} reuses a matched vertex")
        used_vertices.add(u)
        used_vertices.add(v)


def _check_bipartite_vertex_cover_record(
    unit_id: str,
    unit_spec: dict[str, Any],
    stored: dict[str, Any],
    fresh: dict[str, Any],
) -> None:
    """Compare bipartite_vertex_cover formal_records allowing tie-broken Max_matching."""
    if stored.keys() != fresh.keys():
        raise RuntimeError(
            f"formal_records mismatch for {unit_id!r}: "
            f"stored={stored}, recomputed={fresh}"
        )
    tau = fresh["tau"]
    _validate_bipartite_matching(stored["Max_matching"], unit_spec, tau)
    for key in ("tau", "Vertex_cover", "sat_certificate"):
        if stored[key] != fresh[key]:
            raise RuntimeError(
                f"formal_records[{unit_id!r}][{key!r}] mismatch: "
                f"stored={stored[key]!r}, recomputed={fresh[key]!r}"
            )
    fresh_unsat = fresh["unsat_certificate"]
    stored_unsat = stored["unsat_certificate"]
    if fresh_unsat is None:
        if stored_unsat is not None:
            raise RuntimeError(
                f"formal_records[{unit_id!r}]['unsat_certificate'] mismatch: "
                f"stored={stored_unsat!r}, recomputed=None"
            )
        return
    if not isinstance(stored_unsat, dict):
        raise RuntimeError(
            f"formal_records[{unit_id!r}]['unsat_certificate'] must be dict"
        )
    if stored_unsat.get("matching") != stored["Max_matching"]:
        raise RuntimeError(
            f"formal_records[{unit_id!r}]['unsat_certificate']['matching'] "
            f"does not match Max_matching"
        )
    _validate_bipartite_matching(stored_unsat.get("matching"), unit_spec, tau)
    stored_rest = {k: v for k, v in stored_unsat.items() if k != "matching"}
    fresh_rest = {k: v for k, v in fresh_unsat.items() if k != "matching"}
    if stored_rest != fresh_rest:
        raise RuntimeError(
            f"formal_records[{unit_id!r}]['unsat_certificate'] mismatch: "
            f"stored={stored_unsat!r}, recomputed={fresh_unsat!r}"
        )


def _check_parallel_workflow_cover_record(
    unit_id: str,
    unit_spec: dict[str, Any],
    stored: dict[str, Any],
    fresh: dict[str, Any],
) -> None:
    """Compare parallel_workflow_cover formal_records allowing tie-broken Dilworth witnesses."""
    if stored.keys() != fresh.keys():
        raise RuntimeError(
            f"formal_records mismatch for {unit_id!r}: "
            f"stored={stored}, recomputed={fresh}"
        )
    if stored.get("Antichain_size") != fresh.get("Antichain_size"):
        raise RuntimeError(
            f"formal_records[{unit_id!r}]['Antichain_size'] mismatch: "
            f"stored={stored.get('Antichain_size')!r}, recomputed={fresh.get('Antichain_size')!r}"
        )
    if stored.get("unsat_reason") != fresh.get("unsat_reason"):
        raise RuntimeError(
            f"formal_records[{unit_id!r}]['unsat_reason'] mismatch: "
            f"stored={stored.get('unsat_reason')!r}, recomputed={fresh.get('unsat_reason')!r}"
        )
    is_sat = fresh["unsat_certificate"] is None
    if (stored.get("unsat_certificate") is None) != is_sat:
        raise RuntimeError(
            f"formal_records[{unit_id!r}]['unsat_certificate'] polarity mismatch"
        )
    validated_payload = {
        k: v
        for k, v in {**unit_spec, **stored, "sat": is_sat}.items()
        if k != "unsat_reason"
    }
    CertifiedParallelWorkflowCoverSpec.model_validate(validated_payload)


def _scalar_close(lhs: Any, rhs: Any) -> bool:
    """Return True iff lhs and rhs are finite non-bool numbers within 1e-9."""
    if (
        isinstance(lhs, bool)
        or isinstance(rhs, bool)
        or not isinstance(lhs, (int, float))
        or not isinstance(rhs, (int, float))
    ):
        return False
    if not (math.isfinite(lhs) and math.isfinite(rhs)):
        return False
    return math.isclose(float(lhs), float(rhs), rel_tol=1e-9, abs_tol=1e-9)


def _validate_weighted_exclusion_unsat_cert(
    unit_id: str,
    stored: dict[str, Any],
    fresh: dict[str, Any],
) -> dict[str, Any]:
    """Validate stored UNSAT certificate metadata for weighted_exclusion."""
    if stored.get("cover") is not None:
        raise RuntimeError(
            f"formal_records[{unit_id!r}]['cover'] must be None on UNSAT"
        )
    unsat_cert = stored["unsat_certificate"]
    if (
        not isinstance(unsat_cert, dict)
        or unsat_cert.get("type") != fresh["unsat_certificate"]["type"]
        or not _scalar_close(unsat_cert.get("cut_weight"), fresh["cut_weight"])
        or unsat_cert.get("bipartition") != stored["bipartition"]
        or unsat_cert.get("flow_dict") != stored["flow_dict"]
        or not isinstance(unsat_cert.get("proof"), str)
        or not isinstance(unsat_cert.get("argument"), str)
    ):
        raise RuntimeError(
            f"formal_records[{unit_id!r}]['unsat_certificate'] mismatch: "
            f"stored={unsat_cert!r}, recomputed={fresh['unsat_certificate']!r}"
        )
    return unsat_cert


def _check_weighted_exclusion_record(
    unit_id: str,
    unit_spec: dict[str, Any],
    stored: dict[str, Any],
    fresh: dict[str, Any],
) -> None:
    """Compare weighted_exclusion formal_records allowing tie-broken flow_dict witnesses."""
    if stored.keys() != fresh.keys():
        raise RuntimeError(
            f"formal_records mismatch for {unit_id!r}: "
            f"stored={stored}, recomputed={fresh}"
        )
    if not _scalar_close(stored.get("cut_weight"), fresh.get("cut_weight")):
        raise RuntimeError(
            f"formal_records[{unit_id!r}] cut_weight mismatch: "
            f"stored={stored.get('cut_weight')!r}, recomputed={fresh.get('cut_weight')!r}"
        )
    stored_port = stored.get("Cut_weight")
    fresh_port = fresh.get("Cut_weight")
    if (stored_port is None) != (fresh_port is None) or (
        stored_port is not None and not _scalar_close(stored_port, fresh_port)
    ):
        raise RuntimeError(
            f"formal_records[{unit_id!r}] Cut_weight mismatch: "
            f"stored={stored_port!r}, recomputed={fresh_port!r}"
        )
    if stored.get("sat_certificate") != fresh.get("sat_certificate"):
        raise RuntimeError(
            f"formal_records[{unit_id!r}]['sat_certificate'] mismatch: "
            f"stored={stored.get('sat_certificate')!r}, recomputed={fresh.get('sat_certificate')!r}"
        )
    is_sat = fresh["unsat_certificate"] is None
    if (stored.get("unsat_certificate") is None) != is_sat:
        raise RuntimeError(
            f"formal_records[{unit_id!r}]['unsat_certificate'] polarity mismatch"
        )
    candidate: dict[str, Any] = {**unit_spec, **stored, "sat": is_sat}
    if not is_sat:
        unsat_cert = _validate_weighted_exclusion_unsat_cert(unit_id, stored, fresh)
        candidate["cut_partition"] = unsat_cert.get("cut_partition")
    ok, reason = weighted_exclusion_verify_candidate(candidate)
    if not ok:
        raise RuntimeError(
            f"formal_records[{unit_id!r}] weighted_exclusion certificate invalid: {reason}"
        )


def _check_unit_formal_record(
    unit_id: str,
    unit_spec: dict[str, Any],
    stored: dict[str, Any],
    fresh: dict[str, Any],
) -> None:
    """Compare stored vs recomputed formal_record for a single MacroDAG unit."""
    theory = str(unit_spec["theory"])
    if theory == "pair_exclusion" and "edit_distance" in stored and "edit_distance" not in fresh:
        edit_dist = stored["edit_distance"]
        if isinstance(edit_dist, bool) or not isinstance(edit_dist, int) or edit_dist < 0:
            raise RuntimeError(
                f"formal_records[{unit_id!r}] invalid edit_distance={edit_dist!r}"
            )
        stored_cmp = {k: v for k, v in stored.items() if k != "edit_distance"}
        if stored_cmp != fresh:
            raise RuntimeError(
                f"formal_records mismatch for {unit_id!r}: "
                f"stored={stored}, recomputed={fresh}"
            )
        return

    if theory == "bipartite_vertex_cover":
        _check_bipartite_vertex_cover_record(unit_id, unit_spec, stored, fresh)
        return

    if theory == "parallel_workflow_cover":
        _check_parallel_workflow_cover_record(unit_id, unit_spec, stored, fresh)
        return

    if theory == "weighted_exclusion":
        _check_weighted_exclusion_record(unit_id, unit_spec, stored, fresh)
        return

    if fresh != stored:
        raise RuntimeError(
            f"formal_records mismatch for {unit_id!r}: "
            f"stored={stored}, recomputed={fresh}"
        )


def _build_edge_contract(edge: dict[str, Any]) -> tuple[str, str, Dimension | None, InjectContract | None]:
    """Resolve (src_uid, dst_uid, to_dim, InjectContract) from a MacroDAG edge dict."""
    src_uid = _unit_id_from_slug(edge["from"])
    src_port = _port_from_slug(edge["from"])
    dst_uid = _unit_id_from_slug(edge["to"])
    dst_port = _port_from_slug(edge["to"])
    if src_port is None or dst_port is None:
        return src_uid, dst_uid, None, None
    src_bare = _bare_type_from_unit_id(src_uid)
    registry_frk = (
        INTERLOCK_REGISTRY.get(src_bare, {})
        .get("ports_out", {})
        .get(src_port, {})
        .get("formal_record_key", "")
    )
    frk = edge.get("from_record_key") or registry_frk or src_port
    to_dim = _edge_to_dim(edge)
    contract = InjectContract(
        from_port=edge["from"],
        to_port=edge["to"],
        scale=edge.get("scale", 1),
        offset=edge.get("offset", 0),
        causal_primitive=edge.get("causal_primitive", ""),
        from_record_key=frk,
        to_dim=to_dim,
    )
    return src_uid, dst_uid, to_dim, contract


def _verify_scalar_materialization(
    spec: dict[str, Any],
    fresh_records: dict[str, dict[str, Any]],
) -> None:
    """Verify unit_specs scalar input ports match inject(fresh_records[src])."""
    unit_specs = spec["unit_specs"]
    for edge in spec["edges"]:
        src_uid, dst_uid, to_dim, contract = _build_edge_contract(edge)
        if contract is None or to_dim == Dimension.ENTITY_SET:
            continue
        from_port = _port_from_slug(edge["from"])
        to_port = _port_from_slug(edge["to"])
        if from_port is None or to_port is None:
            continue
        from_bare = _bare_type_from_unit_id(src_uid)
        to_bare = _bare_type_from_unit_id(dst_uid)
        from_type = (
            INTERLOCK_REGISTRY.get(from_bare, {})
            .get("ports_out", {})
            .get(from_port, {})
            .get("type")
        )
        to_type = (
            INTERLOCK_REGISTRY.get(to_bare, {})
            .get("ports_in", {})
            .get(to_port, {})
            .get("type")
        )
        if from_type not in (int, float) or to_type not in (int, float):
            continue
        injected = inject(
            fresh_records[src_uid],
            contract,
            copy.deepcopy(unit_specs[dst_uid]),
        )
        expected = injected[to_port]
        actual = unit_specs[dst_uid].get(to_port)
        invalid = (
            isinstance(actual, bool)
            or not isinstance(actual, (int, float))
            or not math.isfinite(actual)
        )
        if not invalid:
            if to_type is int:
                invalid = not (isinstance(actual, int) and actual == expected)
            else:
                invalid = not math.isclose(
                    float(actual), float(expected), rel_tol=0.0, abs_tol=1e-9
                )
        if invalid:
            raise RuntimeError(
                f"scalar materialization mismatch for {dst_uid!r}.{to_port}: "
                f"expected {expected!r}, got {actual!r}"
            )


def _verify_supergraph_replay(spec: dict[str, Any]) -> None:
    """Replay MacroDAG.run() from supergraph_unit_specs and check projection parity."""
    supergraphs = spec.get("supergraph_unit_specs")
    edges = spec["edges"]
    has_entity_set = any(_edge_to_dim(edge) == Dimension.ENTITY_SET for edge in edges)
    if not has_entity_set and supergraphs is None:
        return
    if not isinstance(supergraphs, dict):
        raise RuntimeError("ENTITY_SET MacroDAG missing supergraph_unit_specs")

    unit_specs = spec["unit_specs"]
    replay_specs = {
        uid: copy.deepcopy(supergraphs[uid] if uid in supergraphs else unit_specs[uid])
        for uid in unit_specs
    }
    super_records = MacroDAG.from_edge_list(edges, replay_specs).run()
    if super_records.keys() != spec["formal_records"].keys():
        raise RuntimeError("supergraph replay formal_records key mismatch")
    for uid, stored in spec["formal_records"].items():
        _check_unit_formal_record(uid, unit_specs[uid], stored, super_records[uid])

    entity_set_by_dst: dict[str, list[tuple[str, InjectContract]]] = {}
    scalar_by_dst: dict[str, list[tuple[str, InjectContract]]] = {}
    for edge in edges:
        src_uid, dst_uid, to_dim, contract = _build_edge_contract(edge)
        if contract is None:
            continue
        bucket = entity_set_by_dst if to_dim == Dimension.ENTITY_SET else scalar_by_dst
        bucket.setdefault(dst_uid, []).append((src_uid, contract))

    for dst_uid in sorted(supergraphs):
        projected = copy.deepcopy(supergraphs[dst_uid])
        for src_uid, contract in entity_set_by_dst.get(dst_uid, []) + scalar_by_dst.get(dst_uid, []):
            projected = inject(super_records[src_uid], contract, projected)
        if projected != unit_specs[dst_uid]:
            raise RuntimeError(
                f"supergraph projection mismatch for {dst_uid!r} after replay"
            )


def _require_finite_scalar(value: Any, label: str) -> int | float:
    """Validate that a scalar bound or cliff threshold is a finite int or float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RuntimeError(
            f"{label} must be a finite int or float (not bool), got {value!r}"
        )
    if not math.isfinite(value):
        raise RuntimeError(f"{label} must be finite, got {value!r}")
    return value


def _check_unit_nontriviality(
    theory_name: str,
    unit_spec: dict[str, Any],
    is_sat: bool,
    *,
    label: str,
) -> None:
    """Enforce Gate 4 non-triviality cliffs for a single scalar-bounded unit."""
    theory = load_theory(theory_name)
    if not theory.has_scalar_bound():
        return
    bound = _require_finite_scalar(
        theory.scalar_bound(unit_spec), f"{label}.scalar_bound"
    )
    if is_sat:
        u_triv = _require_finite_scalar(
            theory.trivial_sat_bound(unit_spec), f"{label}.trivial_sat_bound"
        )
        if not (bound < u_triv):
            raise RuntimeError(
                f"Gate 4a failed for SAT {label} ({theory_name}): "
                f"scalar_bound={bound} >= trivial_sat_bound={u_triv}"
            )
        return
    l_triv = _require_finite_scalar(
        theory.trivial_unsat_bound(unit_spec), f"{label}.trivial_unsat_bound"
    )
    if bound < l_triv:
        raise RuntimeError(
            f"Gate 4b failed for UNSAT {label} ({theory_name}): "
            f"scalar_bound={bound} < trivial_unsat_bound={l_triv}"
        )


def _check_macro_dag_nontriviality(
    spec: dict[str, Any],
    fresh_records: dict[str, dict[str, Any]],
) -> None:
    """Run Gate 4 cliff checks on every scalar-bounded unit in a MacroDAG."""
    unit_specs = spec["unit_specs"]
    for unit_id in sorted(unit_specs):
        unit_spec = unit_specs[unit_id]
        theory_name = str(unit_spec["theory"])
        is_sat = _unit_is_sat(theory_name, fresh_records[unit_id])
        _check_unit_nontriviality(
            theory_name,
            unit_spec,
            is_sat,
            label=f"unit {unit_id!r}",
        )


def _validate_twin_polarity(twin_path: Path, source_sat: bool) -> None:
    """Load twin JSON and verify boolean sat polarity is opposite to source_sat."""
    with open(twin_path) as f:
        twin = json.load(f)
    if not isinstance(twin, dict):
        raise RuntimeError(
            f"twin file {twin_path.name!r} must contain a JSON object, got {type(twin).__name__}"
        )
    if not isinstance(twin.get("sat"), bool):
        raise RuntimeError(
            f"twin file {twin_path.name!r} is missing or has non-bool 'sat' field"
        )
    if twin["sat"] == source_sat:
        raise RuntimeError(
            f"twin file {twin_path.name!r} has same 'sat' polarity "
            f"({source_sat!r}) - expected opposite"
        )


def _check_twin_file(
    spec: dict[str, Any],
    path: Path,
    *,
    allow_unpaired: bool,
) -> None:
    """Validate linked twin_path polarity unless allow_unpaired permits standalone specs."""
    raw_twin = spec.get("twin_path")
    if not allow_unpaired:
        if not isinstance(raw_twin, str) or not raw_twin.strip():
            raise RuntimeError("spec missing valid string 'twin_path' field")
        twin_path = path.parent / raw_twin
        if not twin_path.exists():
            raise RuntimeError(f"twin_path {twin_path!r} does not exist")
        _validate_twin_polarity(twin_path, spec["sat"])
        return

    if raw_twin is None or (isinstance(raw_twin, str) and not raw_twin.strip()):
        return
    if not isinstance(raw_twin, str):
        raise RuntimeError(
            f"spec 'twin_path' must be string or null, got {type(raw_twin).__name__}"
        )
    twin_path = path.parent / raw_twin
    if not twin_path.exists():
        return
    _validate_twin_polarity(twin_path, spec["sat"])


def _check_macro_dag_spec(
    spec: dict[str, Any],
    path: Path,
    *,
    check_nontriviality: bool = False,
    allow_unpaired: bool = False,
) -> None:
    """Run all MacroDAG verification checks; raise RuntimeError on any failure."""
    if not isinstance(spec.get("sat"), bool):
        raise RuntimeError("spec missing 'sat' bool field")

    required_fields = (
        ("sat", "edges", "unit_specs", "formal_records")
        if allow_unpaired
        else ("sat", "twin_path", "edges", "unit_specs", "formal_records")
    )
    missing = [f for f in required_fields if f not in spec]
    if missing:
        raise RuntimeError(f"spec missing required fields: {missing}")

    CertifiedMacroDAGSpec.model_validate(spec)
    _check_twin_file(spec, path, allow_unpaired=allow_unpaired)

    dag = MacroDAG.from_edge_list(spec["edges"], spec["unit_specs"])
    fresh_records = dag.run()

    if fresh_records.keys() != spec["formal_records"].keys():
        raise RuntimeError(
            f"formal_records key mismatch: "
            f"expected {set(spec['formal_records'].keys())}, "
            f"got {set(fresh_records.keys())}"
        )

    for unit_id, stored in spec["formal_records"].items():
        _check_unit_formal_record(
            unit_id, spec["unit_specs"][unit_id], stored, fresh_records[unit_id]
        )

    _check_sat_consistency(fresh_records, spec)
    _verify_macro_dag_unit_metadata(spec, fresh_records)
    _verify_scalar_materialization(spec, fresh_records)
    _verify_supergraph_replay(spec)
    if check_nontriviality:
        _check_macro_dag_nontriviality(spec, fresh_records)


def _verify_macro_dag_unit_metadata(
    spec: dict[str, Any],
    fresh_records: dict[str, dict[str, Any]],
) -> None:
    """Run solver-backed metadata checks on pair_exclusion MacroDAG units."""
    from theories.pair_exclusion.prefilter import build_predation_graph, compute_tau
    from theories.pair_exclusion.verifier import _evaluate_alcuin_metadata

    for unit_id, unit_spec in spec["unit_specs"].items():
        if unit_spec.get("theory") != "pair_exclusion":
            continue
        if not any(
            unit_spec.get(field) is not None
            for field in ("alcuin", "solvable_at_tau", "regime")
        ):
            continue
        pred_graph = build_predation_graph(unit_spec)
        tau = compute_tau(pred_graph)
        is_sat = _unit_is_sat("pair_exclusion", fresh_records[unit_id])
        results: dict[str, tuple[bool | None, str]] = {}
        _evaluate_alcuin_metadata(
            unit_spec,
            consensus_sat=is_sat,
            consensus_tau=tau,
            results=results,
            pred_graph=pred_graph,
        )
        failures = [
            f"{field}: {msg}"
            for field, (ok, msg) in results.items()
            if ok is False
        ]
        if failures:
            raise RuntimeError(
                f"unit {unit_id!r} pair_exclusion metadata invalid: {'; '.join(failures)}"
            )


def _verify_macro_dag(
    spec: dict,
    path: Path,
    *,
    check_nontriviality: bool = False,
    allow_unpaired: bool = False,
) -> bool:
    """Verify a macro_dag spec file. Returns True on pass, False on any failure."""
    try:
        _check_macro_dag_spec(
            spec,
            path,
            check_nontriviality=check_nontriviality,
            allow_unpaired=allow_unpaired,
        )
        return True
    except Exception as e:
        print(f"[ERROR] {path.name}: {e}", file=sys.stderr)
        return False


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for verify_puzzle."""
    parser = argparse.ArgumentParser(description="Verify puzzle JSON via theory-dispatch.")
    parser.add_argument("files", nargs="+", type=Path, help="Puzzle JSON file(s) to verify.")
    parser.add_argument(
        "--check-nontriviality",
        action="store_true",
        default=False,
        help="Enforce Gate 4 scalar non-triviality cliffs on scalar-bounded units.",
    )
    parser.add_argument(
        "--allow-unpaired",
        action="store_true",
        default=False,
        help="Allow verifying standalone MacroDAG files without a linked twin file.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Emit structured JSON verification report to stdout.",
    )
    return parser


def _extract_duplicate_input_port_error(
    exc: BaseException,
) -> DuplicateInputPortError | None:
    """Return DuplicateInputPortError directly or when wrapped inside ValidationError."""
    if isinstance(exc, DuplicateInputPortError):
        return exc
    if isinstance(exc, ValidationError):
        for err in exc.errors():
            ctx_err = err.get("ctx", {}).get("error")
            if isinstance(ctx_err, DuplicateInputPortError):
                return ctx_err
    return None


def _verify_single_file(
    path: Path,
    *,
    check_nontriviality: bool,
    allow_unpaired: bool,
    quiet: bool,
) -> tuple[bool, str | None]:
    """Verify one file, optionally capturing stdout/stderr. Returns (ok, error_or_none)."""
    if not path.exists():
        msg = f"File not found: {path}"
        if not quiet:
            print(f"[ERROR] {msg}", file=sys.stderr)
        return False, msg

    out_buf = io.StringIO()
    err_buf = io.StringIO()
    out_cm = contextlib.redirect_stdout(out_buf) if quiet else contextlib.nullcontext()
    err_cm = contextlib.redirect_stderr(err_buf) if quiet else contextlib.nullcontext()

    is_macro_dag = False
    try:
        with out_cm, err_cm:
            with open(path) as f:
                spec = json.load(f)
            if not isinstance(spec, dict):
                raise ValueError(
                    f"{path.name}: expected JSON object, got {type(spec).__name__}"
                )
            is_macro_dag = spec.get("format") in ("macro_dag", "macro_dag_v1")
            if is_macro_dag:
                _check_macro_dag_spec(
                    spec,
                    path,
                    check_nontriviality=check_nontriviality,
                    allow_unpaired=allow_unpaired,
                )
                return True, None

            theory = spec.get("theory")
            if not isinstance(theory, str) or theory not in THEORY_REGISTRY:
                msg = (
                    f"{path.name}: unknown theory '{theory}'. "
                    f"Known: {list(THEORY_REGISTRY)}"
                )
                print(f"[ERROR] {msg}", file=sys.stderr)
                return False, msg

            verifier = cast(Callable[..., bool], THEORY_REGISTRY[theory])
            if not verifier(spec, name=path.name):
                err_text = (
                    err_buf.getvalue().strip()
                    or out_buf.getvalue().strip()
                    or f"{path.name}: verifier returned False."
                )
                return False, err_text

            if check_nontriviality:
                th = load_theory(str(theory))
                if th.has_scalar_bound():
                    is_sat = (
                        spec["sat"]
                        if isinstance(spec.get("sat"), bool)
                        else th.solve(spec).sat
                    )
                    _check_unit_nontriviality(
                        str(theory), spec, is_sat, label=path.name
                    )
            return True, None
    except Exception as exc:
        message = f"[ERROR] {path.name}: {exc}"
        if not quiet:
            print(message, file=sys.stderr)
        dup_exc = _extract_duplicate_input_port_error(exc)
        if dup_exc is not None:
            raise dup_exc from exc
        return False, message if is_macro_dag else str(exc)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for verify_puzzle."""
    args, json_mode, code = parse_args_json_aware(build_parser(), argv)
    if args is None:
        return code

    results: list[dict[str, Any]] = []
    error_code = "GATE_REJECTED"
    for path in args.files:
        try:
            ok, error = _verify_single_file(
                path,
                check_nontriviality=args.check_nontriviality,
                allow_unpaired=args.allow_unpaired,
                quiet=json_mode,
            )
        except DuplicateInputPortError as exc:
            error_code = "INVALID_ARGS"
            ok, error = False, str(exc)
        results.append({"path": str(path), "ok": ok, "error": error})

    total = len(args.files)
    passed_count = sum(1 for r in results if r["ok"])
    failed_count = total - passed_count
    all_ok = failed_count == 0

    if json_mode:
        payload: dict[str, Any] = {
            "ok": all_ok,
            "total": total,
            "passed": passed_count,
            "failed": failed_count,
            "results": results,
        }
        if not all_ok:
            payload["error_code"] = error_code
            payload["retryable"] = False
            payload["message"] = (
                f"Verification failed for {failed_count} of {total} file(s)."
            )
            payload["hint"] = "Inspect 'results' entries for per-file verification errors."
        emit_json(payload)
        return 0 if all_ok else 1

    print(f"\n{'='*60}")
    print(f"Verified {total} file(s). {'All PASS.' if all_ok else 'FAILURES detected.'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
