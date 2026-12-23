"""
Canonical catalog builder for temporal_clause_logic theory (T3.2).

Builds certified SAT+UNSAT twin pairs for the 5 canonical temporal 2-SAT
topologies documented in docs/theories/temporal_clause_logic.md.

Output: catalogs/temporal_clause_logic/canonical.json - JSON array of flat
CertifiedTemporalClauseLogicSpec entries (SAT and UNSAT entries interleaved).
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

from generators.temporal_clause_logic.backward_synthesizer import (
    _all_variables_forced,
    _bf_cross_check,
    _certify_sat,
    _certify_unsat,
    _has_cross_step_scc,
    _preserves_critical_disjunction,
)
from theories.base import SolveResult
from theories.dedup import fingerprint_spec
from theories.temporal_clause_logic.certifying_verifier import verify_candidate
from theories.temporal_clause_logic.solver import (
    TemporalClauseLogicTheory,
    _build_implication_graph,
)
from theories.temporal_clause_logic.spec_models import CertifiedTemporalClauseLogicSpec
from theories.temporal_clause_logic.verifier import verify
from verifiers.gates import run_gates

_THEORY = TemporalClauseLogicTheory()

_OUT = (
    Path(__file__).resolve().parent.parent.parent
    / "catalogs"
    / "temporal_clause_logic"
    / "canonical.json"
)

_CANONICALS: list[dict[str, Any]] = [
    {
        "name": "temporal_pin_3_h1",
        "propositions": ["a", "b", "c"],
        "horizon": 1,
        "clauses": [
            {"type": "assertion", "lit": {"var": "a", "negated": False, "step": 0}},
            {
                "type": "disjunction",
                "literals": [
                    {"var": "a", "negated": True, "step": 0},
                    {"var": "b", "negated": False, "step": 0},
                ],
            },
            {
                "type": "implication",
                "ante": {"var": "b", "negated": False, "step": 0},
                "cons": {"var": "c", "negated": True, "step": 0},
            },
            {
                "type": "implication",
                "ante": {"var": "b", "negated": False, "step": 0},
                "cons": {"var": "a", "negated": True, "step": 1},
            },
            {
                "type": "disjunction",
                "literals": [
                    {"var": "c", "negated": False, "step": 0},
                    {"var": "b", "negated": False, "step": 1},
                ],
            },
            {
                "type": "implication",
                "ante": {"var": "c", "negated": True, "step": 0},
                "cons": {"var": "c", "negated": False, "step": 1},
            },
        ],
    },
    {
        "name": "stepless_invariant_2_h2",
        "propositions": ["a", "b"],
        "horizon": 2,
        "clauses": [
            {"type": "assertion", "lit": {"var": "a", "negated": False, "step": 0}},
            {
                "type": "implication",
                "ante": {"var": "a", "negated": False},
                "cons": {"var": "b", "negated": False},
            },
            {
                "type": "disjunction",
                "literals": [
                    {"var": "b", "negated": True, "step": 0},
                    {"var": "a", "negated": False, "step": 1},
                ],
            },
            {
                "type": "implication",
                "ante": {"var": "a", "negated": False, "step": 1},
                "cons": {"var": "a", "negated": False, "step": 2},
            },
        ],
    },
    {
        "name": "cross_step_disjunction_3_h2",
        "propositions": ["a", "b", "c"],
        "horizon": 2,
        "clauses": [
            {"type": "assertion", "lit": {"var": "a", "negated": False, "step": 0}},
            {
                "type": "implication",
                "ante": {"var": "a", "negated": False, "step": 0},
                "cons": {"var": "b", "negated": True, "step": 0},
            },
            {
                "type": "disjunction",
                "literals": [
                    {"var": "b", "negated": False, "step": 0},
                    {"var": "c", "negated": False, "step": 0},
                ],
            },
            {
                "type": "disjunction",
                "literals": [
                    {"var": "c", "negated": True, "step": 0},
                    {"var": "a", "negated": True, "step": 1},
                ],
            },
            {
                "type": "implication",
                "ante": {"var": "a", "negated": True, "step": 1},
                "cons": {"var": "b", "negated": False, "step": 1},
            },
            {
                "type": "implication",
                "ante": {"var": "b", "negated": False, "step": 1},
                "cons": {"var": "c", "negated": True, "step": 1},
            },
            {
                "type": "disjunction",
                "literals": [
                    {"var": "a", "negated": False, "step": 1},
                    {"var": "a", "negated": False, "step": 2},
                ],
            },
            {
                "type": "implication",
                "ante": {"var": "a", "negated": False, "step": 2},
                "cons": {"var": "b", "negated": True, "step": 2},
            },
            {
                "type": "implication",
                "ante": {"var": "b", "negated": True, "step": 2},
                "cons": {"var": "c", "negated": False, "step": 2},
            },
        ],
    },
    {
        "name": "mutual_temporal_dep_2_h2",
        "propositions": ["a", "b"],
        "horizon": 2,
        "clauses": [
            {"type": "assertion", "lit": {"var": "a", "negated": False, "step": 0}},
            {
                "type": "implication",
                "ante": {"var": "a", "negated": False, "step": 0},
                "cons": {"var": "b", "negated": False, "step": 1},
            },
            {
                "type": "implication",
                "ante": {"var": "b", "negated": False, "step": 1},
                "cons": {"var": "a", "negated": False, "step": 0},
            },
            {
                "type": "disjunction",
                "literals": [
                    {"var": "b", "negated": True, "step": 1},
                    {"var": "a", "negated": True, "step": 1},
                ],
            },
            {
                "type": "implication",
                "ante": {"var": "a", "negated": True, "step": 1},
                "cons": {"var": "b", "negated": True, "step": 0},
            },
            {
                "type": "implication",
                "ante": {"var": "a", "negated": True, "step": 1},
                "cons": {"var": "a", "negated": False, "step": 2},
            },
            {
                "type": "implication",
                "ante": {"var": "a", "negated": False, "step": 2},
                "cons": {"var": "b", "negated": False, "step": 2},
            },
        ],
    },
    {
        "name": "longer_horizon_4_h3",
        "propositions": ["a", "b", "c", "d"],
        "horizon": 3,
        "clauses": [
            {"type": "assertion", "lit": {"var": "a", "negated": False, "step": 0}},
            {
                "type": "implication",
                "ante": {"var": "a", "negated": False},
                "cons": {"var": "b", "negated": False},
            },
            {
                "type": "disjunction",
                "literals": [
                    {"var": "b", "negated": True},
                    {"var": "c", "negated": True},
                ],
            },
            {
                "type": "implication",
                "ante": {"var": "c", "negated": True},
                "cons": {"var": "d", "negated": False},
            },
            {
                "type": "implication",
                "ante": {"var": "d", "negated": False, "step": 0},
                "cons": {"var": "a", "negated": False, "step": 1},
            },
            {
                "type": "implication",
                "ante": {"var": "d", "negated": False, "step": 1},
                "cons": {"var": "a", "negated": False, "step": 2},
            },
            {
                "type": "implication",
                "ante": {"var": "d", "negated": False, "step": 2},
                "cons": {"var": "a", "negated": False, "step": 3},
            },
        ],
    },
    {
        "name": "alternating_pair_2_h1",
        "propositions": ["a", "b"],
        "horizon": 1,
        "clauses": [
            {"type": "assertion", "lit": {"var": "a", "negated": False, "step": 0}},
            {
                "type": "disjunction",
                "literals": [
                    {"var": "a", "negated": True, "step": 0},
                    {"var": "b", "negated": True, "step": 0},
                ],
            },
            {
                "type": "implication",
                "ante": {"var": "b", "negated": True, "step": 0},
                "cons": {"var": "a", "negated": True, "step": 1},
            },
            {
                "type": "disjunction",
                "literals": [
                    {"var": "a", "negated": False, "step": 1},
                    {"var": "b", "negated": False, "step": 1},
                ],
            },
            {
                "type": "implication",
                "ante": {"var": "b", "negated": False, "step": 1},
                "cons": {"var": "a", "negated": False, "step": 0},
            },
        ],
    },
    {
        "name": "parallel_gate_4_h1",
        "propositions": ["a", "b", "c", "d"],
        "horizon": 1,
        "clauses": [
            {"type": "assertion", "lit": {"var": "d", "negated": True, "step": 0}},
            {
                "type": "disjunction",
                "literals": [
                    {"var": "d", "negated": False, "step": 0},
                    {"var": "b", "negated": False, "step": 0},
                ],
            },
            {
                "type": "implication",
                "ante": {"var": "b", "negated": False, "step": 0},
                "cons": {"var": "c", "negated": False, "step": 0},
            },
            {
                "type": "disjunction",
                "literals": [
                    {"var": "c", "negated": True, "step": 0},
                    {"var": "a", "negated": True, "step": 0},
                ],
            },
            {
                "type": "implication",
                "ante": {"var": "a", "negated": True, "step": 0},
                "cons": {"var": "a", "negated": False, "step": 1},
            },
            {
                "type": "disjunction",
                "literals": [
                    {"var": "a", "negated": True, "step": 1},
                    {"var": "b", "negated": True, "step": 1},
                ],
            },
            {
                "type": "implication",
                "ante": {"var": "b", "negated": True, "step": 1},
                "cons": {"var": "c", "negated": False, "step": 1},
            },
            {
                "type": "implication",
                "ante": {"var": "c", "negated": False, "step": 1},
                "cons": {"var": "d", "negated": True, "step": 1},
            },
            {
                "type": "implication",
                "ante": {"var": "d", "negated": False, "step": 1},
                "cons": {"var": "d", "negated": False, "step": 0},
            },
        ],
    },
    {
        "name": "oscillating_pair_2_h3",
        "propositions": ["a", "b"],
        "horizon": 3,
        "clauses": [
            {"type": "assertion", "lit": {"var": "a", "negated": False, "step": 0}},
            {
                "type": "disjunction",
                "literals": [
                    {"var": "a", "negated": False},
                    {"var": "b", "negated": False},
                ],
            },
            {
                "type": "implication",
                "ante": {"var": "a", "negated": False},
                "cons": {"var": "b", "negated": True},
            },
            {
                "type": "disjunction",
                "literals": [
                    {"var": "a", "negated": True, "step": 0},
                    {"var": "a", "negated": True, "step": 1},
                ],
            },
            {
                "type": "disjunction",
                "literals": [
                    {"var": "a", "negated": False, "step": 1},
                    {"var": "a", "negated": False, "step": 2},
                ],
            },
            {
                "type": "implication",
                "ante": {"var": "a", "negated": False, "step": 2},
                "cons": {"var": "a", "negated": True, "step": 3},
            },
            {
                "type": "implication",
                "ante": {"var": "a", "negated": False, "step": 3},
                "cons": {"var": "a", "negated": True, "step": 0},
            },
        ],
    },
    {
        "name": "cyclic_shift_3_h3",
        "propositions": ["a", "b", "c"],
        "horizon": 3,
        "clauses": [
            {"type": "assertion", "lit": {"var": "a", "negated": False, "step": 0}},
            {
                "type": "disjunction",
                "literals": [
                    {"var": "a", "negated": True, "step": 0},
                    {"var": "b", "negated": True, "step": 0},
                ],
            },
            {
                "type": "implication",
                "ante": {"var": "b", "negated": True, "step": 0},
                "cons": {"var": "c", "negated": True, "step": 0},
            },
            {
                "type": "implication",
                "ante": {"var": "a", "negated": False, "step": 0},
                "cons": {"var": "b", "negated": False, "step": 1},
            },
            {
                "type": "disjunction",
                "literals": [
                    {"var": "b", "negated": True, "step": 1},
                    {"var": "a", "negated": True, "step": 1},
                ],
            },
            {
                "type": "implication",
                "ante": {"var": "a", "negated": True, "step": 1},
                "cons": {"var": "c", "negated": True, "step": 1},
            },
            {
                "type": "implication",
                "ante": {"var": "b", "negated": False, "step": 1},
                "cons": {"var": "c", "negated": False, "step": 2},
            },
            {
                "type": "disjunction",
                "literals": [
                    {"var": "c", "negated": True, "step": 2},
                    {"var": "b", "negated": True, "step": 2},
                ],
            },
            {
                "type": "implication",
                "ante": {"var": "b", "negated": True, "step": 2},
                "cons": {"var": "a", "negated": True, "step": 2},
            },
            {
                "type": "implication",
                "ante": {"var": "c", "negated": False, "step": 2},
                "cons": {"var": "a", "negated": False, "step": 3},
            },
            {
                "type": "disjunction",
                "literals": [
                    {"var": "a", "negated": True, "step": 3},
                    {"var": "c", "negated": True, "step": 3},
                ],
            },
            {
                "type": "implication",
                "ante": {"var": "c", "negated": True, "step": 3},
                "cons": {"var": "b", "negated": True, "step": 3},
            },
            {
                "type": "implication",
                "ante": {"var": "a", "negated": False, "step": 3},
                "cons": {"var": "a", "negated": False, "step": 0},
            },
        ],
    },
    {
        "name": "stepless_cascade_4_h2",
        "propositions": ["a", "b", "c", "d"],
        "horizon": 2,
        "clauses": [
            {"type": "assertion", "lit": {"var": "a", "negated": True, "step": 0}},
            {
                "type": "disjunction",
                "literals": [
                    {"var": "a", "negated": False},
                    {"var": "b", "negated": False},
                ],
            },
            {
                "type": "implication",
                "ante": {"var": "a", "negated": False},
                "cons": {"var": "d", "negated": False},
            },
            {
                "type": "implication",
                "ante": {"var": "b", "negated": False, "step": 0},
                "cons": {"var": "c", "negated": False, "step": 0},
            },
            {
                "type": "implication",
                "ante": {"var": "c", "negated": False, "step": 0},
                "cons": {"var": "d", "negated": True, "step": 0},
            },
            {
                "type": "implication",
                "ante": {"var": "d", "negated": True, "step": 0},
                "cons": {"var": "a", "negated": False, "step": 1},
            },
            {
                "type": "disjunction",
                "literals": [
                    {"var": "a", "negated": True, "step": 1},
                    {"var": "b", "negated": True, "step": 1},
                ],
            },
            {
                "type": "implication",
                "ante": {"var": "b", "negated": True, "step": 1},
                "cons": {"var": "c", "negated": False, "step": 1},
            },
            {
                "type": "implication",
                "ante": {"var": "c", "negated": False, "step": 1},
                "cons": {"var": "a", "negated": False, "step": 2},
            },
            {
                "type": "disjunction",
                "literals": [
                    {"var": "a", "negated": True, "step": 2},
                    {"var": "b", "negated": True, "step": 2},
                ],
            },
            {
                "type": "implication",
                "ante": {"var": "b", "negated": True, "step": 2},
                "cons": {"var": "c", "negated": True, "step": 2},
            },
        ],
    },
]


def _finalize_entry(entry: dict[str, Any], name: str) -> dict[str, Any]:
    payload = {**entry, "name": name, "twin_path": None}
    validated = CertifiedTemporalClauseLogicSpec.model_validate(payload).model_dump(
        mode="json"
    )
    ok_cand, reason = verify_candidate(validated)
    if not ok_cand:
        raise RuntimeError(f"{name}: verify_candidate failed: {reason}")
    if not verify(validated, require_cert=True):
        raise RuntimeError(f"{name}: verifier.verify(require_cert=True) failed")
    return validated


def _check_sat_topology(name: str, spec: dict[str, Any]) -> SolveResult:
    if not _THEORY.prefilter(spec):
        raise RuntimeError(f"{name}: SAT spec failed prefilter")
    result_sat = _THEORY.solve(spec)
    if not result_sat.sat:
        raise RuntimeError(f"{name}: expected SAT solve, got UNSAT")
    G_T = _build_implication_graph(
        spec["propositions"], spec["clauses"], spec["horizon"]
    )
    if not _all_variables_forced(G_T, spec["propositions"], spec["horizon"]):
        raise RuntimeError(f"{name}: SAT spec does not force a unique model")
    if not _preserves_critical_disjunction(
        spec["propositions"], spec["horizon"], spec["clauses"]
    ):
        raise RuntimeError(f"{name}: SAT spec lacks a critical-path disjunction")
    return result_sat


def _check_unsat_twin(name: str, spec: dict[str, Any]) -> tuple[dict[str, Any], SolveResult]:
    twin = _THEORY.make_twin(spec)
    if not _THEORY.prefilter(twin):
        raise RuntimeError(f"{name}: UNSAT twin failed prefilter (unit-propagation bypass required)")
    result_unsat = _THEORY.solve(twin)
    if result_unsat.sat:
        raise RuntimeError(f"{name}: expected UNSAT twin solve, got SAT")
    if not _has_cross_step_scc(result_unsat):
        raise RuntimeError(f"{name}: UNSAT twin lacks a cross-step contradiction SCC")
    return twin, result_unsat


def _build_pair(defn: dict[str, Any]) -> list[dict[str, Any]]:
    name = defn["name"]
    spec: dict[str, Any] = {
        "theory": "temporal_clause_logic",
        "propositions": list(defn["propositions"]),
        "horizon": defn["horizon"],
        "clauses": copy.deepcopy(defn["clauses"]),
    }

    result_sat = _check_sat_topology(name, spec)
    twin, result_unsat = _check_unsat_twin(name, spec)

    gate = run_gates(spec, result_sat, result_unsat)
    if not gate.passed:
        raise RuntimeError(f"{name}: gate chain failed at gate {gate.gate}: {gate.signal}")

    model = result_sat.formal_record.get("Model")
    if not isinstance(model, dict):
        raise RuntimeError(f"{name}: SAT formal_record missing Model dict")
    bf_ok, solver_agreement = _bf_cross_check(spec, twin, model)
    if not bf_ok:
        raise RuntimeError(f"{name}: brute-force cross-check failed")

    sat_entry = _finalize_entry(
        _certify_sat(spec, result_sat, solver_agreement), f"{name}_sat"
    )
    unsat_entry = _finalize_entry(
        _certify_unsat(twin, result_unsat, solver_agreement), f"{name}_unsat"
    )
    return [sat_entry, unsat_entry]


def build() -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    seen_sat_hashes: set[str] = set()
    seen_unsat_hashes: set[str] = set()
    for defn in _CANONICALS:
        sat_entry, unsat_entry = _build_pair(defn)
        sat_hash = fingerprint_spec(sat_entry).structure_hash
        if sat_hash in seen_sat_hashes:
            raise RuntimeError(
                f"{defn['name']}: duplicate SAT structure_hash {sat_hash}"
            )
        seen_sat_hashes.add(sat_hash)
        unsat_hash = fingerprint_spec(unsat_entry).structure_hash
        if unsat_hash in seen_unsat_hashes:
            raise RuntimeError(
                f"{defn['name']}: duplicate UNSAT structure_hash {unsat_hash}"
            )
        seen_unsat_hashes.add(unsat_hash)
        entries.extend([sat_entry, unsat_entry])
    return entries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Build temporal_clause_logic canonical catalog."
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=_OUT,
        help=f"Output JSON path. Default: {_OUT}",
    )
    args = parser.parse_args()
    out_path: Path = args.output

    print("Building temporal_clause_logic canonical catalog ...")
    entries = build()
    for entry in entries:
        print(
            f"  certified  {entry['name']}  n={entry['n']}  horizon={entry['horizon']}"
            f"  sat={entry['sat']}  agreement={entry['solver_agreement']}"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(entries, indent=2, sort_keys=True, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(f"\n  -> {out_path}  ({len(entries)} entries)")
