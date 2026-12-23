"""
Canonical catalog builder for critical_path_scheduling theory (T2.2a).

Builds certified SAT+UNSAT twin pairs for the canonical DAG topologies
documented in docs/theories/critical_path_scheduling.md. Accepts entity-count
arguments so it integrates with the project Makefile:

    make catalog THEORY=critical_path_scheduling N='3 4'

Each positional argument is an entity count n; all canonical topologies with
that n are solved, gate-checked, and written to the output. Unrecognised n
values are silently skipped.

Output: catalogs/critical_path_scheduling/canonical.json - JSON array of
certified entries. Each entry contains the full SAT spec plus critical_path_length,
critical_path, ordering, sat_certificate, unsat_certificate, and unsat_twin
(the deadline-decremented spec).

Cross-check flags:
  --cross-check      BF exhaustive DFS path enumeration (solver_bf.py)
  --cross-check-asp  Z3 SMT schedule synthesis (solver_z3.py; flag named 'asp'
                     for consistency across theory catalog builders)
"""

import argparse
import copy
import json
from pathlib import Path
from typing import Any

from theories.critical_path_scheduling.certifying_verifier import verify_candidate
from theories.critical_path_scheduling.solver import CriticalPathTheory
from theories.critical_path_scheduling.solver_bf import solve_bf
from theories.critical_path_scheduling.solver_z3 import solve_z3
from theories.critical_path_scheduling.spec_models import (
    CertifiedCriticalPathSchedulingSpec,
    CriticalPathSchedulingSemantics,
)
from verifiers.gates import run_gates

_THEORY = CriticalPathTheory()

_OUT = (
    Path(__file__).parent.parent.parent
    / "catalogs"
    / "critical_path_scheduling"
    / "canonical.json"
)

# Canonical topologies (docs/theories/critical_path_scheduling.md), keyed by entity count n.
# Each entry: name, entities, dependencies, durations.
# SAT twin deadline = CP(G,w); UNSAT twin deadline = CP(G,w)-1.
# Excluded: UNSAT C3 cycle (no valid SAT spec; structural UNSAT only).
_CANONICALS: dict[int, list[dict[str, Any]]] = {
    1: [
        {
            "name": "single_step",
            "entities": ["V"],
            "dependencies": [],
            "durations": {"V": 3},
        },
    ],
    3: [
        {
            "name": "linear_chain_3",
            "entities": ["A", "B", "C"],
            "dependencies": [["A", "B"], ["B", "C"]],
            "durations": {"A": 3, "B": 4, "C": 2},
        },
        {
            "name": "unit_weights_chain",
            "entities": ["A", "B", "C"],
            "dependencies": [["A", "B"], ["B", "C"]],
            "durations": {"A": 1, "B": 1, "C": 1},
        },
    ],
    4: [
        {
            "name": "linear_chain_4",
            "entities": ["A", "B", "C", "D"],
            "dependencies": [["A", "B"], ["B", "C"], ["C", "D"]],
            "durations": {"A": 1, "B": 2, "C": 3, "D": 1},
        },
        {
            "name": "diamond",
            "entities": ["A", "B", "C", "D"],
            "dependencies": [["A", "B"], ["A", "C"], ["B", "D"], ["C", "D"]],
            "durations": {"A": 2, "B": 5, "C": 1, "D": 2},
        },
        {
            "name": "parallel_chains",
            "entities": ["A1", "A2", "B1", "B2"],
            "dependencies": [["A1", "A2"], ["B1", "B2"]],
            "durations": {"A1": 3, "A2": 4, "B1": 2, "B2": 1},
        },
    ],
    5: [
        {
            "name": "hourglass_5",
            "entities": ["A", "B", "M", "C", "D"],
            "dependencies": [["A", "M"], ["B", "M"], ["M", "C"], ["M", "D"]],
            "durations": {"A": 2, "B": 5, "M": 3, "C": 4, "D": 1},
        },
        {
            "name": "bypass_diamond_5",
            "entities": ["A", "B", "C", "D", "E"],
            "dependencies": [["A", "B"], ["B", "C"], ["C", "E"], ["A", "D"], ["D", "E"]],
            "durations": {"A": 2, "B": 3, "C": 4, "D": 6, "E": 2},
        },
    ],
    6: [
        {
            "name": "double_diamond_6",
            "entities": ["A", "B", "C", "D", "E", "F"],
            "dependencies": [
                ["A", "B"],
                ["A", "C"],
                ["B", "D"],
                ["C", "D"],
                ["B", "E"],
                ["C", "E"],
                ["D", "F"],
                ["E", "F"],
            ],
            "durations": {"A": 2, "B": 4, "C": 1, "D": 3, "E": 5, "F": 2},
        },
        {
            "name": "ladder_6",
            "entities": ["A1", "A2", "A3", "B1", "B2", "B3"],
            "dependencies": [
                ["A1", "A2"],
                ["A2", "A3"],
                ["B1", "B2"],
                ["B2", "B3"],
                ["A1", "B1"],
                ["A2", "B2"],
                ["A3", "B3"],
            ],
            "durations": {"A1": 2, "A2": 5, "A3": 1, "B1": 3, "B2": 4, "B3": 3},
        },
    ],
    7: [
        {
            "name": "fork_join_7",
            "entities": ["S", "A1", "A2", "B1", "B2", "C", "T"],
            "dependencies": [
                ["S", "A1"],
                ["A1", "A2"],
                ["A2", "T"],
                ["S", "B1"],
                ["B1", "B2"],
                ["B2", "T"],
                ["S", "C"],
                ["C", "T"],
            ],
            "durations": {"S": 2, "A1": 3, "A2": 5, "B1": 4, "B2": 2, "C": 7, "T": 1},
        },
    ],
}


def _format_entry(defn: dict, spec: dict, twin: dict, rec: dict, result_unsat, solver_agreement: str) -> dict:
    entry = copy.deepcopy(spec)
    entry["name"] = defn["name"]
    entry["n"] = len(defn["entities"])
    entry["critical_path_length"] = rec["critical_path_length"]
    entry["critical_path"] = rec["critical_path"]
    entry["Order"] = rec["Order"]
    entry["sat_certificate"] = rec["sat_certificate"]
    entry["unsat_certificate"] = None
    entry["sat"] = True
    entry["twin_path"] = None
    entry["unsat_twin"] = twin
    entry["solver_agreement"] = solver_agreement
    return entry


def _build_entry(defn: dict, cross_check: bool = False, cross_check_asp: bool = False) -> dict:
    spec = {
        "theory": "critical_path_scheduling",
        "entities": defn["entities"],
        "dependencies": defn["dependencies"],
        "durations": defn["durations"],
        "deadline": 1,  # placeholder; overwritten below after CP computation
        "semantics": CriticalPathSchedulingSemantics().model_dump(),
    }

    result_tmp = _THEORY.solve({**spec, "deadline": sum(defn["durations"].values())})
    if not result_tmp.sat:
        raise RuntimeError(f"{defn['name']}: unconstrained spec returned UNSAT - internal error")

    critical_path_length = result_tmp.formal_record["critical_path_length"]
    spec["deadline"] = critical_path_length

    result_sat = _THEORY.solve(spec)
    if not result_sat.sat:
        raise RuntimeError(
            f"{defn['name']}: expected SAT with deadline=CP={critical_path_length}, got UNSAT"
        )

    twin = _THEORY.make_twin(spec)
    result_unsat = _THEORY.solve(twin)
    if result_unsat.sat:
        raise RuntimeError(
            f"{defn['name']}: expected UNSAT twin (deadline={twin['deadline']}), got SAT"
        )

    gate = run_gates(spec, result_sat, result_unsat)
    if not gate.passed:
        raise RuntimeError(f"{defn['name']}: gate chain failed at gate {gate.gate}")

    if cross_check:
        # SAT twin: compare sat flag and critical_path_length
        result_bf_sat = solve_bf(spec)
        if result_bf_sat.sat != result_sat.sat:
            raise RuntimeError(
                f"{defn['name']}: solver disagreement (SAT twin) - "
                f"primary={result_sat.sat}  bf={result_bf_sat.sat}"
            )
        if (
            result_sat.sat
            and result_bf_sat.formal_record["critical_path_length"] != result_sat.formal_record["critical_path_length"]
        ):
            raise RuntimeError(
                f"{defn['name']}: critical_path_length disagreement (SAT twin) - "
                f"primary={result_sat.formal_record['critical_path_length']}  "
                f"bf={result_bf_sat.formal_record['critical_path_length']}"
            )
        # UNSAT twin: compare sat flag
        result_bf_unsat = solve_bf(twin)
        if result_bf_unsat.sat != result_unsat.sat:
            raise RuntimeError(
                f"{defn['name']}: solver disagreement (UNSAT twin) - "
                f"primary={result_unsat.sat}  bf={result_bf_unsat.sat}"
            )
        solver_agreement = "NetworkX x BF"
    else:
        solver_agreement = "NetworkX"

    if cross_check_asp:
        # Z3 SMT schedule synthesis cross-check
        result_z3_sat = solve_z3(spec)
        if result_z3_sat.sat != result_sat.sat:
            raise RuntimeError(
                f"{defn['name']}: solver disagreement (SAT twin, Z3) - "
                f"primary={result_sat.sat}  z3={result_z3_sat.sat}"
            )
        if (
            result_sat.sat
            and result_z3_sat.formal_record["critical_path_length"] != result_sat.formal_record["critical_path_length"]
        ):
            raise RuntimeError(
                f"{defn['name']}: critical_path_length disagreement (SAT twin, Z3) - "
                f"primary={result_sat.formal_record['critical_path_length']}  "
                f"z3={result_z3_sat.formal_record['critical_path_length']}"
            )
        result_z3_unsat = solve_z3(twin)
        if result_z3_unsat.sat != result_unsat.sat:
            raise RuntimeError(
                f"{defn['name']}: solver disagreement (UNSAT twin, Z3) - "
                f"primary={result_unsat.sat}  z3={result_z3_unsat.sat}"
            )
        solver_agreement += " x Z3"

    validated = CertifiedCriticalPathSchedulingSpec.model_validate(
        _format_entry(defn, spec, twin, result_sat.formal_record, result_unsat, solver_agreement)
    ).model_dump(mode="json")
    ok_cand, reason_cand = verify_candidate(validated)
    if not ok_cand:
        raise RuntimeError(f"{defn['name']}: verify_candidate failed: {reason_cand}")
    return validated


def build(ns: list[int], cross_check: bool = False, cross_check_asp: bool = False) -> list[dict]:
    entries = []
    for n in ns:
        for defn in _CANONICALS.get(n, []):
            entries.append(_build_entry(defn, cross_check=cross_check, cross_check_asp=cross_check_asp))
    return entries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Build critical_path_scheduling canonical catalog."
    )
    parser.add_argument(
        "n", nargs="*", type=int,
        help="Entity counts to build. Default: 3 4 5 6 7",
    )
    parser.add_argument(
        "--cross-check", action="store_true",
        help="Run BF exhaustive DFS cross-check (solver_bf.py); hard-fail on disagreement.",
    )
    parser.add_argument(
        "--cross-check-asp", action="store_true",
        help="Run Z3 SMT schedule synthesis cross-check (solver_z3.py); hard-fail on disagreement.",
    )
    args = parser.parse_args()
    ns = args.n if args.n else [3, 4, 5, 6, 7]

    print(f"Building critical_path_scheduling canonical catalog for n={ns} ...")
    entries = build(ns, cross_check=args.cross_check, cross_check_asp=args.cross_check_asp)
    for entry in entries:
        print(
            f"  certified  {entry['name']}  n={entry['n']}"
            f"  CP={entry['critical_path_length']}  deadline={entry['deadline']}"
        )

    _OUT.parent.mkdir(parents=True, exist_ok=True)
    _OUT.write_text(json.dumps(entries, indent=2, ensure_ascii=True) + "\n")
    print(f"\n  -> {_OUT}  ({len(entries)} entries)")
