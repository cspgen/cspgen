"""
Canonical catalog builder for binary_clause_logic theory (T3.1).

Builds certified SAT+UNSAT twin pairs for the five canonical formulas
documented in docs/theories/binary_clause_logic.md.

Output: catalogs/binary_clause_logic/canonical.json - JSON array of certified
entries. Each entry contains the full SAT spec plus Model, uniqueness_by,
sat_certificate (None on UNSAT fields), plus post-inserted name, n,
unsat_twin, and solver_agreement.

Run:
    PYTHONPATH=. python3 generators/binary_clause_logic/build_annotated_catalog.py
"""

import copy
import json
from pathlib import Path

import networkx as nx

from theories.binary_clause_logic.certifying_verifier import verify_candidate
from theories.binary_clause_logic.solver import (
    BinaryClauseLogicTheory,
    _build_implication_graph,
)
from theories.binary_clause_logic.solver_bf import solve_bf
from theories.binary_clause_logic.spec_models import CertifiedBinaryClauseLogicSpec
from theories.dedup import fingerprint_spec
from verifiers.gates import run_gates

_THEORY = BinaryClauseLogicTheory()

_OUT = (
    Path(__file__).parent.parent.parent
    / "catalogs"
    / "binary_clause_logic"
    / "canonical.json"
)

# Five canonical formulas (docs/theories/binary_clause_logic.md). All variables forced, >= 1 disjunction.
_CANONICALS = [
    {
        "name": "alarm_scenario_3",
        "propositions": ["north_gate_breached", "alarm_silent", "south_gate_breached"],
        "clauses": [
            {
                "type": "disjunction",
                "literals": [
                    {"var": "north_gate_breached", "negated": False},
                    {"var": "south_gate_breached", "negated": False},
                ],
            },
            {
                "type": "implication",
                "ante": {"var": "north_gate_breached", "negated": False},
                "cons": {"var": "alarm_silent", "negated": True},
            },
            {"type": "assertion", "lit": {"var": "alarm_silent", "negated": False}},
        ],
    },
    {
        "name": "minimal_or_2",
        "propositions": ["A", "B"],
        "clauses": [
            {
                "type": "disjunction",
                "literals": [
                    {"var": "A", "negated": False},
                    {"var": "B", "negated": False},
                ],
            },
            {"type": "assertion", "lit": {"var": "B", "negated": True}},
        ],
    },
    {
        "name": "disjunctive_syllogism_3",
        "propositions": ["A", "B", "C"],
        "clauses": [
            {
                "type": "disjunction",
                "literals": [
                    {"var": "A", "negated": False},
                    {"var": "B", "negated": False},
                ],
            },
            {"type": "assertion", "lit": {"var": "A", "negated": True}},
            {
                "type": "implication",
                "ante": {"var": "B", "negated": False},
                "cons": {"var": "C", "negated": False},
            },
        ],
    },
    {
        "name": "deductive_chain_3",
        "propositions": ["P", "Q", "R"],
        "clauses": [
            {"type": "assertion", "lit": {"var": "P", "negated": False}},
            {
                "type": "implication",
                "ante": {"var": "P", "negated": False},
                "cons": {"var": "Q", "negated": False},
            },
            {
                "type": "disjunction",
                "literals": [
                    {"var": "P", "negated": True},
                    {"var": "R", "negated": False},
                ],
            },
        ],
    },
    {
        "name": "fork_resolution_4",
        "propositions": ["A", "B", "C", "D"],
        "clauses": [
            {
                "type": "disjunction",
                "literals": [
                    {"var": "A", "negated": False},
                    {"var": "B", "negated": False},
                ],
            },
            {
                "type": "implication",
                "ante": {"var": "A", "negated": False},
                "cons": {"var": "C", "negated": False},
            },
            {
                "type": "implication",
                "ante": {"var": "B", "negated": False},
                "cons": {"var": "C", "negated": False},
            },
            {"type": "assertion", "lit": {"var": "A", "negated": True}},
            {
                "type": "implication",
                "ante": {"var": "C", "negated": False},
                "cons": {"var": "D", "negated": False},
            },
        ],
    },
    {
        "name": "contrapositive_bridge_4",
        "propositions": ["A", "B", "C", "D"],
        "clauses": [
            {"type": "assertion", "lit": {"var": "D", "negated": True}},
            {
                "type": "disjunction",
                "literals": [
                    {"var": "D", "negated": False},
                    {"var": "C", "negated": False},
                ],
            },
            {
                "type": "implication",
                "ante": {"var": "C", "negated": False},
                "cons": {"var": "A", "negated": False},
            },
            {
                "type": "disjunction",
                "literals": [
                    {"var": "A", "negated": True},
                    {"var": "B", "negated": True},
                ],
            },
            {
                "type": "implication",
                "ante": {"var": "B", "negated": False},
                "cons": {"var": "D", "negated": False},
            },
        ],
    },
    {
        "name": "equivalence_ring_5",
        "propositions": ["P", "Q", "R", "S", "T"],
        "clauses": [
            {"type": "assertion", "lit": {"var": "T", "negated": True}},
            {
                "type": "disjunction",
                "literals": [
                    {"var": "T", "negated": False},
                    {"var": "P", "negated": False},
                ],
            },
            {
                "type": "implication",
                "ante": {"var": "P", "negated": False},
                "cons": {"var": "Q", "negated": False},
            },
            {
                "type": "disjunction",
                "literals": [
                    {"var": "Q", "negated": True},
                    {"var": "R", "negated": True},
                ],
            },
            {
                "type": "implication",
                "ante": {"var": "R", "negated": True},
                "cons": {"var": "S", "negated": False},
            },
            {
                "type": "implication",
                "ante": {"var": "S", "negated": False},
                "cons": {"var": "P", "negated": False},
            },
        ],
    },
    {
        "name": "diamond_convergence_5",
        "propositions": ["X0", "X1", "X2", "X3", "X4"],
        "clauses": [
            {"type": "assertion", "lit": {"var": "X4", "negated": True}},
            {
                "type": "implication",
                "ante": {"var": "X0", "negated": False},
                "cons": {"var": "X4", "negated": False},
            },
            {
                "type": "disjunction",
                "literals": [
                    {"var": "X0", "negated": False},
                    {"var": "X1", "negated": False},
                ],
            },
            {
                "type": "disjunction",
                "literals": [
                    {"var": "X0", "negated": False},
                    {"var": "X2", "negated": True},
                ],
            },
            {
                "type": "implication",
                "ante": {"var": "X1", "negated": False},
                "cons": {"var": "X3", "negated": False},
            },
            {
                "type": "implication",
                "ante": {"var": "X2", "negated": True},
                "cons": {"var": "X3", "negated": False},
            },
            {
                "type": "implication",
                "ante": {"var": "X3", "negated": False},
                "cons": {"var": "X4", "negated": True},
            },
        ],
    },
    {
        "name": "bipartite_ladder_6",
        "propositions": ["u0", "u1", "u2", "v0", "v1", "v2"],
        "clauses": [
            {"type": "assertion", "lit": {"var": "v2", "negated": True}},
            {
                "type": "disjunction",
                "literals": [
                    {"var": "v2", "negated": False},
                    {"var": "u0", "negated": False},
                ],
            },
            {
                "type": "implication",
                "ante": {"var": "u0", "negated": False},
                "cons": {"var": "v0", "negated": True},
            },
            {
                "type": "disjunction",
                "literals": [
                    {"var": "v0", "negated": False},
                    {"var": "v1", "negated": False},
                ],
            },
            {
                "type": "implication",
                "ante": {"var": "v1", "negated": False},
                "cons": {"var": "u1", "negated": True},
            },
            {
                "type": "disjunction",
                "literals": [
                    {"var": "u1", "negated": False},
                    {"var": "u2", "negated": False},
                ],
            },
            {
                "type": "implication",
                "ante": {"var": "u2", "negated": False},
                "cons": {"var": "v2", "negated": True},
            },
            {
                "type": "disjunction",
                "literals": [
                    {"var": "u0", "negated": True},
                    {"var": "v1", "negated": False},
                ],
            },
        ],
    },
    {
        "name": "dual_branch_cycle_6",
        "propositions": ["A", "B", "C", "D", "E", "F"],
        "clauses": [
            {"type": "assertion", "lit": {"var": "E", "negated": True}},
            {
                "type": "disjunction",
                "literals": [
                    {"var": "E", "negated": False},
                    {"var": "F", "negated": False},
                ],
            },
            {
                "type": "implication",
                "ante": {"var": "F", "negated": False},
                "cons": {"var": "B", "negated": False},
            },
            {
                "type": "implication",
                "ante": {"var": "F", "negated": False},
                "cons": {"var": "C", "negated": False},
            },
            {
                "type": "disjunction",
                "literals": [
                    {"var": "B", "negated": True},
                    {"var": "A", "negated": True},
                ],
            },
            {
                "type": "disjunction",
                "literals": [
                    {"var": "C", "negated": True},
                    {"var": "D", "negated": True},
                ],
            },
            {
                "type": "implication",
                "ante": {"var": "A", "negated": False},
                "cons": {"var": "D", "negated": False},
            },
            {
                "type": "implication",
                "ante": {"var": "B", "negated": False},
                "cons": {"var": "C", "negated": False},
            },
            {
                "type": "implication",
                "ante": {"var": "C", "negated": False},
                "cons": {"var": "B", "negated": False},
            },
            {
                "type": "implication",
                "ante": {"var": "E", "negated": False},
                "cons": {"var": "A", "negated": False},
            },
        ],
    },
]


def _all_variables_forced(graph: nx.DiGraph, propositions: list[str]) -> bool:
    for prop in propositions:
        forced_true = nx.has_path(graph, "\u00ac" + prop, prop)
        forced_false = nx.has_path(graph, prop, "\u00ac" + prop)
        if forced_true == forced_false:
            return False
    return True


def _check_topology(name: str, spec: dict) -> None:
    propositions: list[str] = spec["propositions"]
    clauses: list[dict] = spec["clauses"]
    graph = _build_implication_graph(propositions, clauses)
    if not _all_variables_forced(graph, propositions):
        raise RuntimeError(f"{name}: SAT spec does not force all propositions")
    non_disj = [c for c in clauses if c["type"] != "disjunction"]
    if len(non_disj) == len(clauses):
        raise RuntimeError(f"{name}: SAT spec lacks any disjunction clause")
    graph_no_disj = _build_implication_graph(propositions, non_disj)
    if _all_variables_forced(graph_no_disj, propositions):
        raise RuntimeError(f"{name}: SAT spec lacks a critical disjunction")


def _format_entry(spec: dict, formal_record: dict) -> dict:
    entry = copy.deepcopy(spec)
    entry["Model"] = formal_record["Model"]
    entry["true_count"] = formal_record["true_count"]
    entry["uniqueness_by"] = formal_record["uniqueness_by"]
    entry["contradiction_var"] = formal_record["contradiction_var"]
    entry["contradiction_scc"] = formal_record["contradiction_scc"]
    entry["unsat_reason"] = formal_record["unsat_reason"]
    entry["sat_certificate"] = formal_record["sat_certificate"]
    entry["unsat_certificate"] = formal_record["unsat_certificate"]
    return entry


def _build_entry(defn: dict) -> dict:
    n = len(defn["propositions"])
    spec = {
        "theory": "binary_clause_logic",
        "propositions": defn["propositions"],
        "clauses": defn["clauses"],
    }

    result_sat = _THEORY.solve(spec)
    if not result_sat.sat:
        raise RuntimeError(f"{defn['name']}: expected SAT, got UNSAT")
    _check_topology(defn["name"], spec)

    twin = _THEORY.make_twin(spec)
    result_unsat = _THEORY.solve(twin)
    if result_unsat.sat:
        raise RuntimeError(f"{defn['name']}: expected UNSAT twin, got SAT")

    gate = run_gates(spec, result_sat, result_unsat)
    if not gate.passed:
        raise RuntimeError(f"{defn['name']}: gate chain failed at gate {gate.gate}")

    # BF cross-check: conclusive when n <= BF_CAP=15
    bf_result = solve_bf(spec)
    bf_twin_result = solve_bf(twin) if bf_result is not None else None
    if bf_result is not None:
        bf_verdict, _ = bf_result
        if bf_verdict != result_sat.sat:
            raise RuntimeError(
                f"{defn['name']}: solver disagreement (SAT twin) - "
                f"primary={result_sat.sat}  bf={bf_verdict}"
            )
    if bf_twin_result is not None:
        bf_twin_verdict, _ = bf_twin_result
        if bf_twin_verdict != result_unsat.sat:
            raise RuntimeError(
                f"{defn['name']}: solver disagreement (UNSAT twin) - "
                f"primary={result_unsat.sat}  bf={bf_twin_verdict}"
            )
    if bf_result is not None and bf_twin_result is not None:
        solver_agreement = "NetworkX+BF"
    else:
        solver_agreement = "NetworkX"

    entry = _format_entry(spec, result_sat.formal_record)
    ok, reason = verify_candidate(entry)
    if not ok:
        raise RuntimeError(f"{defn['name']}: verify_candidate failed: {reason}")
    # CertifiedBinaryClauseLogicSpec uses extra="forbid"; validate before adding non-schema extras
    validated = CertifiedBinaryClauseLogicSpec.model_validate(entry).model_dump(mode="json")
    # Post-insert fields excluded by extra="forbid"
    validated["name"] = defn["name"]
    validated["n"] = n
    validated["unsat_twin"] = copy.deepcopy(twin)
    validated["solver_agreement"] = solver_agreement
    return validated


def build() -> list[dict]:
    entries = [_build_entry(defn) for defn in _CANONICALS]
    seen_sat_hashes: set[str] = set()
    seen_unsat_hashes: set[str] = set()
    for entry in entries:
        sat_hash = fingerprint_spec(entry).structure_hash
        if sat_hash in seen_sat_hashes:
            raise RuntimeError(f"{entry['name']}: duplicate SAT structure_hash {sat_hash}")
        seen_sat_hashes.add(sat_hash)
        twin_hash = fingerprint_spec(entry["unsat_twin"]).structure_hash
        if twin_hash in seen_unsat_hashes:
            raise RuntimeError(f"{entry['name']}: duplicate UNSAT structure_hash {twin_hash}")
        seen_unsat_hashes.add(twin_hash)
    return entries


if __name__ == "__main__":
    print("Building binary_clause_logic canonical catalog ...")
    entries = build()
    for entry in entries:
        model = entry.get("Model") or {}
        print(
            f"  certified  {entry['name']}  n={entry['n']}"
            f"  model={model}"
        )

    _OUT.parent.mkdir(parents=True, exist_ok=True)
    _OUT.write_text(
        json.dumps(entries, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(f"\n  -> {_OUT}  ({len(entries)} entries)")
