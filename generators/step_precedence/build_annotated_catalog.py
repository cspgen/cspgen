"""
Canonical catalog builder for step_precedence theory.

Builds certified SAT+UNSAT twin pairs for the canonical DAG topologies
documented in docs/theories/step_precedence.md. Accepts entity-count arguments
so it integrates with the project Makefile:

    make catalog THEORY=step_precedence N='3 4 5'

Each positional argument is an entity count n; all canonical topologies with
that n are solved, gate-checked, and appended to the output. Unrecognised n
values are silently skipped (no canonical topology defined for them).

Output: catalogs/step_precedence/canonical.json - JSON array of certified entries.
Each entry contains the spec fields plus N_ord, Order, longest_path_hops,
sat_certificate, unsat_certificate, and unsat_twin (the cyclic spec).
"""

import argparse
import copy
import graphlib
import json
from pathlib import Path

from theories.step_precedence.solver import StepPrecedenceTheory
from theories.step_precedence.solver_graphlib import solve_graphlib
from theories.step_precedence.spec_models import CertifiedStepPrecedenceSpec
from verifiers.gates import run_gates

_THEORY = StepPrecedenceTheory()

_OUT = Path(__file__).parent.parent.parent / "catalogs" / "step_precedence" / "canonical.json"

# Canonical topologies (docs/theories/step_precedence.md), keyed by entity count.
# Antichain and UNSAT C3 are excluded: antichain has no edges (make_twin raises),
# UNSAT C3 is not a valid SAT candidate. Transitive K3 is omitted as a duplicate
# of linear chain 3 (same partial order after transitive reduction).
_CANONICALS = {
    3: [
        {
            "name": "linear_chain_3",
            "entities": ["A", "B", "C"],
            "dependencies": [["A", "B"], ["B", "C"]],
        },
    ],
    4: [
        {
            "name": "linear_chain_4",
            "entities": ["A", "B", "C", "D"],
            "dependencies": [["A", "B"], ["B", "C"], ["C", "D"]],
        },
        {
            "name": "diamond",
            "entities": ["A", "B", "C", "D"],
            "dependencies": [["A", "B"], ["A", "C"], ["B", "D"], ["C", "D"]],
        },
        {
            "name": "n_shape",
            "entities": ["U1", "U2", "V1", "V2"],
            "dependencies": [["U1", "V1"], ["U2", "V1"], ["U2", "V2"]],
        },
        {
            "name": "fan_out",
            "entities": ["R", "A", "B", "C"],
            "dependencies": [["R", "A"], ["R", "B"], ["R", "C"]],
        },
        {
            "name": "fan_in",
            "entities": ["A", "B", "C", "S"],
            "dependencies": [["A", "S"], ["B", "S"], ["C", "S"]],
        },
    ],
    5: [
        {
            "name": "hourglass",
            "entities": ["A", "B", "M", "C", "D"],
            "dependencies": [["A", "M"], ["B", "M"], ["M", "C"], ["M", "D"]],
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
        },
    ],
}


def _format_entry(
    defn: dict,
    spec: dict,
    twin: dict,
    rec: dict,
    result_unsat,
    solver_agreement: str,
) -> dict:
    entry = copy.deepcopy(spec)
    entry["name"] = defn["name"]
    entry["n"] = len(defn["entities"])
    entry["N_ord"] = rec["N_ord"]
    entry["Order"] = rec["Order"]
    entry["longest_path_hops"] = rec["longest_path_hops"]
    entry["sat_certificate"] = rec["sat_certificate"]
    entry["unsat_certificate"] = None
    entry["sat"] = True
    entry["twin_path"] = None
    entry["unsat_twin"] = twin
    entry["solver_agreement"] = solver_agreement
    return entry


def _build_entry(defn: dict, cross_check: bool = False) -> dict:
    spec = {
        "theory": "step_precedence",
        "entities": defn["entities"],
        "dependencies": defn["dependencies"],
    }
    result_sat = _THEORY.solve(spec)
    if not result_sat.sat:
        raise RuntimeError(f"{defn['name']}: expected SAT, got UNSAT")

    twin = _THEORY.make_twin(spec)
    result_unsat = _THEORY.solve(twin)
    if result_unsat.sat:
        raise RuntimeError(f"{defn['name']}: expected UNSAT twin, got SAT")

    gate = run_gates(spec, result_sat, result_unsat)
    if not gate.passed:
        raise RuntimeError(f"{defn['name']}: gate chain failed at gate {gate.gate}")

    rec = result_sat.formal_record

    if cross_check:
        _gl_sat = solve_graphlib(spec)
        if _gl_sat.sat != result_sat.sat:
            raise RuntimeError(
                f"Solver disagreement (SAT): primary={result_sat.sat} graphlib={_gl_sat.sat}"
                f"  name={defn['name']}"
            )

        try:
            _gl_unsat = solve_graphlib(twin)
            gl_unsat_sat = _gl_unsat.sat
        except graphlib.CycleError:
            gl_unsat_sat = False
            _gl_unsat = None

        if gl_unsat_sat != result_unsat.sat:
            raise RuntimeError(
                f"Solver disagreement (UNSAT twin): primary={result_unsat.sat} "
                f"graphlib={gl_unsat_sat} name={defn['name']}"
            )

        if _gl_unsat is not None:
            gl_cert = _gl_unsat.formal_record.get("unsat_certificate") or {}
            gl_cycle_nodes = gl_cert.get("nodes", [])
            if gl_cycle_nodes:
                back_edge = twin["dependencies"][-1]
                gl_cycle_edges = [
                    [gl_cycle_nodes[i], gl_cycle_nodes[i + 1]]
                    for i in range(len(gl_cycle_nodes) - 1)
                ]
                if back_edge not in gl_cycle_edges:
                    raise RuntimeError(
                        f"Solver disagreement (UNSAT twin cycle content): "
                        f"back-edge {back_edge} absent from graphlib cycle {gl_cycle_edges}"
                        f"  name={defn['name']}"
                    )

        rec_gl = _gl_sat.formal_record
        if rec_gl["N_ord"] != rec["N_ord"]:
            raise RuntimeError(
                f"Solver disagreement (N_ord): primary={rec['N_ord']} graphlib={rec_gl['N_ord']}"
                f"  name={defn['name']}"
            )
        if rec_gl["longest_path_hops"] != rec["longest_path_hops"]:
            raise RuntimeError(
                f"Solver disagreement (longest_path_hops): "
                f"primary={rec['longest_path_hops']} graphlib={rec_gl['longest_path_hops']}"
                f"  name={defn['name']}"
            )
        solver_agreement = "NetworkX x graphlib"
    else:
        solver_agreement = "NetworkX"

    return CertifiedStepPrecedenceSpec.model_validate(
        _format_entry(defn, spec, twin, rec, result_unsat, solver_agreement)
    ).model_dump(mode="json")


def build(ns: list[int], cross_check: bool = False) -> list[dict]:
    entries = []
    for n in ns:
        for defn in _CANONICALS.get(n, []):
            entries.append(_build_entry(defn, cross_check=cross_check))
    return entries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Build step_precedence canonical catalog."
    )
    parser.add_argument(
        "n", nargs="*", type=int,
        help="Entity counts to build. Default: 3 4 5 6 7",
    )
    parser.add_argument(
        "--cross-check", action="store_true",
        help="Run independent graphlib solver and hard-fail on any disagreement.",
    )
    args = parser.parse_args()
    ns = args.n if args.n else sorted(_CANONICALS.keys())

    print(f"Building step_precedence canonical catalog for n={ns} ...")
    entries = build(ns, cross_check=args.cross_check)
    for entry in entries:
        print(f"  certified  {entry['name']}  n={entry['n']}  N_ord={entry['N_ord']}  "
              f"hops={entry['longest_path_hops']}")

    _OUT.parent.mkdir(parents=True, exist_ok=True)
    _OUT.write_text(json.dumps(entries, indent=2, ensure_ascii=True) + "\n")
    print(f"\n  -> {_OUT}  ({len(entries)} entries)")
