"""
Solver for binary_clause_logic puzzles (T3.1).

A binary_clause_logic puzzle is a 2-SAT formula over a set of propositions.
Each clause is one of: disjunction (A or B), implication (A->B), or assertion (A).
The formula is satisfiable iff no variable and its negation collapse into the
same SCC of the implication graph H.

Algorithm: Tarjan SCC via NetworkX condensation. No Z3, no BFS path-finding.
has_scalar_bound() returns False - Gate 3 is skipped entirely for this theory.
"""

import copy
import itertools
from typing import Literal

import networkx as nx
from pydantic import BaseModel

from theories.base import SolveResult, SpecContractError, TheoryBase
from theories.binary_clause_logic.prefilter import prefilter as _prefilter
from theories.binary_clause_logic.replay_validator import (
    replay_validator as _replay_validator,
)
from theories.binary_clause_logic.valid_state import valid_state as _valid_state

_VALID_CLAUSE_TYPES = {"disjunction", "implication", "assertion"}


class _BinaryClauseLiteral(BaseModel):
    var: str
    negated: bool


class _BinaryClauseAssertion(BaseModel):
    type: Literal["assertion"]
    lit: _BinaryClauseLiteral


class _BinaryClauseImplication(BaseModel):
    type: Literal["implication"]
    ante: _BinaryClauseLiteral
    cons: _BinaryClauseLiteral


class _BinaryClauseDisjunction(BaseModel):
    type: Literal["disjunction"]
    literals: list[_BinaryClauseLiteral]


class _BinaryClauseLogicExtractedSpec(BaseModel):
    theory: str
    propositions: list[str]
    clauses: list[
        _BinaryClauseAssertion
        | _BinaryClauseImplication
        | _BinaryClauseDisjunction
    ]


def _neg(lit: str) -> str:
    if lit.startswith("\u00ac"):
        return lit[1:]
    return "\u00ac" + lit


def _lit(var: str, negated: bool) -> str:
    return ("\u00ac" + var) if negated else var


def _validate_literal_dict(lit: object, prop_set: set[str], label: str) -> None:
    if not isinstance(lit, dict) or "var" not in lit or "negated" not in lit:
        raise ValueError(f"{label}: missing 'var' or 'negated'")
    var = lit["var"]
    if not isinstance(var, str) or len(var) == 0 or var.startswith("\u00ac"):
        raise ValueError(f"{label}: 'var' must be a valid non-empty proposition str")
    if var not in prop_set:
        raise ValueError(f"{label}: var {var!r} not in propositions")
    if not isinstance(lit["negated"], bool):
        raise ValueError(f"{label}: 'negated' must be a bool")


def _validate_spec_schema(spec: dict) -> None:
    propositions = spec["propositions"]
    if not isinstance(propositions, list) or len(propositions) == 0:
        raise ValueError("solve: propositions list is empty or not a list")
    for p in propositions:
        if not isinstance(p, str) or len(p) == 0 or p.startswith("\u00ac"):
            raise ValueError("solve: every proposition must be a valid non-empty str")
    prop_set = set(propositions)
    if len(prop_set) != len(propositions):
        raise ValueError("solve: propositions must be unique")

    clauses = spec["clauses"]
    if not isinstance(clauses, list) or len(clauses) == 0:
        raise ValueError("solve: clauses list is empty or not a list")

    for i, clause in enumerate(clauses):
        if not isinstance(clause, dict):
            raise ValueError(f"clause[{i}]: must be a dict")
        ctype = clause.get("type")
        if ctype not in _VALID_CLAUSE_TYPES:
            raise ValueError(f"clause[{i}]: unknown type {ctype!r}")
        if ctype == "disjunction":
            lits = clause.get("literals")
            if not isinstance(lits, list) or len(lits) != 2:
                raise ValueError(f"clause[{i}] disjunction: expected exactly 2 literals")
            for j, lit in enumerate(lits):
                _validate_literal_dict(lit, prop_set, f"clause[{i}] disjunction literals[{j}]")
        elif ctype == "implication":
            for field in ("ante", "cons"):
                _validate_literal_dict(clause.get(field), prop_set, f"clause[{i}] implication {field!r}")
        elif ctype == "assertion":
            _validate_literal_dict(clause.get("lit"), prop_set, f"clause[{i}] assertion 'lit'")


def _build_implication_graph(propositions: list, clauses: list) -> nx.DiGraph:
    H = nx.DiGraph()
    H.add_nodes_from(propositions)
    H.add_nodes_from("\u00ac" + v for v in propositions)

    for clause in clauses:
        ctype = clause["type"]
        if ctype == "disjunction":
            lits = clause["literals"]
            l1 = _lit(lits[0]["var"], lits[0]["negated"])
            l2 = _lit(lits[1]["var"], lits[1]["negated"])
            H.add_edge(_neg(l1), l2)
            H.add_edge(_neg(l2), l1)
        elif ctype == "implication":
            ante = clause["ante"]
            cons = clause["cons"]
            a = _lit(ante["var"], ante["negated"])
            c = _lit(cons["var"], cons["negated"])
            H.add_edge(a, c)
            H.add_edge(_neg(c), _neg(a))
        elif ctype == "assertion":
            lit_data = clause["lit"]
            lit = _lit(lit_data["var"], lit_data["negated"])
            H.add_edge(_neg(lit), lit)
        else:
            raise ValueError(f"unknown clause type {ctype!r}")

    return H


def _extract_assignment(H: nx.DiGraph, propositions: list) -> dict:
    dag = nx.condensation(H)
    topo = list(nx.topological_sort(dag))
    scc_order = {node: i for i, node in enumerate(topo)}

    lit_to_scc: dict[str, int] = {}
    for scc_id in dag.nodes:
        for lit in dag.nodes[scc_id]["members"]:
            lit_to_scc[lit] = scc_order[scc_id]

    result = {}
    for p in propositions:
        neg_p = "\u00ac" + p
        result[p] = lit_to_scc[neg_p] < lit_to_scc[p]
    return result


def _find_contradiction(H: nx.DiGraph, propositions: list) -> str | None:
    sccs = list(nx.strongly_connected_components(H))
    for scc in sccs:
        for x in propositions:
            if x in scc and ("\u00ac" + x) in scc:
                return x
    return None


def _is_valid_literal_dict(lit: object, prop_set: set[str]) -> bool:
    if not isinstance(lit, dict):
        return False
    var = lit.get("var")
    negated = lit.get("negated")
    return isinstance(var, str) and var in prop_set and isinstance(negated, bool)


def _spec_valid(spec: object) -> bool:
    """Return True iff spec is a valid binary_clause_logic authoring dict."""
    if not isinstance(spec, dict):
        return False
    if not {"propositions", "clauses"}.issubset(spec.keys()):
        return False
    props = spec["propositions"]
    clauses = spec["clauses"]
    if not isinstance(props, list) or len(props) == 0:
        return False
    if not all(
        isinstance(p, str) and len(p) > 0 and not p.startswith("\u00ac")
        for p in props
    ):
        return False
    prop_set = set(props)
    if len(prop_set) != len(props):
        return False
    if not isinstance(clauses, list) or len(clauses) == 0:
        return False
    for clause in clauses:
        if not isinstance(clause, dict):
            return False
        ctype = clause.get("type")
        if ctype == "implication":
            if not (
                _is_valid_literal_dict(clause.get("ante"), prop_set)
                and _is_valid_literal_dict(clause.get("cons"), prop_set)
            ):
                return False
        elif ctype == "disjunction":
            lits = clause.get("literals")
            if not isinstance(lits, list) or len(lits) != 2:
                return False
            if not all(_is_valid_literal_dict(lit, prop_set) for lit in lits):
                return False
        elif ctype == "assertion":
            if not _is_valid_literal_dict(clause.get("lit"), prop_set):
                return False
        else:
            return False
    return True


def _compile_bitmask_clauses(
    clauses: list[dict],
    prop_to_idx: dict[str, int],
) -> tuple[list[tuple[int, int]], list[tuple[int, int, int, int]]]:
    units: list[tuple[int, int]] = []
    binaries: list[tuple[int, int, int, int]] = []
    for clause in clauses:
        ctype = clause["type"]
        if ctype == "assertion":
            lit = clause["lit"]
            units.append((prop_to_idx[lit["var"]], int(lit["negated"])))
        elif ctype == "implication":
            ante, cons = clause["ante"], clause["cons"]
            binaries.append(
                (
                    prop_to_idx[ante["var"]],
                    int(not ante["negated"]),
                    prop_to_idx[cons["var"]],
                    int(cons["negated"]),
                )
            )
        elif ctype == "disjunction":
            l0, l1 = clause["literals"]
            binaries.append(
                (
                    prop_to_idx[l0["var"]],
                    int(l0["negated"]),
                    prop_to_idx[l1["var"]],
                    int(l1["negated"]),
                )
            )
        else:
            raise ValueError(f"unknown clause type {ctype!r}")
    return units, binaries


def _mask_satisfies(
    mask: int,
    units: list[tuple[int, int]],
    binaries: list[tuple[int, int, int, int]],
) -> bool:
    for idx, falsified_bit in units:
        if ((mask >> idx) & 1) == falsified_bit:
            return False
    for idx0, fb0, idx1, fb1 in binaries:
        if ((mask >> idx0) & 1) == fb0 and ((mask >> idx1) & 1) == fb1:
            return False
    return True


def _truth_tables_equal(
    spec_a: dict,
    spec_b: dict,
    propositions: list[str],
) -> bool:
    prop_to_idx = {p: i for i, p in enumerate(propositions)}
    units_a, bins_a = _compile_bitmask_clauses(spec_a["clauses"], prop_to_idx)
    units_b, bins_b = _compile_bitmask_clauses(spec_b["clauses"], prop_to_idx)
    for mask in range(1 << len(propositions)):
        if _mask_satisfies(mask, units_a, bins_a) != _mask_satisfies(
            mask, units_b, bins_b
        ):
            return False
    return True


def _expand_disjunctive_clauses(clauses: list[dict]) -> list[tuple[str, ...]]:
    expanded: list[tuple[str, ...]] = []
    for clause in clauses:
        ctype = clause["type"]
        if ctype == "assertion":
            lit = clause["lit"]
            expanded.append((_lit(lit["var"], lit["negated"]),))
        elif ctype == "implication":
            ante, cons = clause["ante"], clause["cons"]
            expanded.append(
                (
                    _lit(ante["var"], not ante["negated"]),
                    _lit(cons["var"], cons["negated"]),
                )
            )
        elif ctype == "disjunction":
            l0, l1 = clause["literals"]
            expanded.append(
                (
                    _lit(l0["var"], l0["negated"]),
                    _lit(l1["var"], l1["negated"]),
                )
            )
        else:
            raise ValueError(f"unknown clause type {ctype!r}")
    return expanded


def _clause_entailed(TC: nx.DiGraph, disj_clause: tuple[str, ...]) -> bool:
    if len(disj_clause) == 1:
        u = disj_clause[0]
        return TC.has_edge(_neg(u), u)
    u, v = disj_clause
    return (
        u == _neg(v)
        or TC.has_edge(_neg(u), v)
        or TC.has_edge(_neg(u), u)
        or TC.has_edge(_neg(v), v)
    )


def _implication_graphs_equivalent(
    props: list[str],
    clauses_orig: list[dict],
    clauses_extr: list[dict],
) -> bool:
    H_orig = _build_implication_graph(props, clauses_orig)
    H_extr = _build_implication_graph(props, clauses_extr)
    unsat_orig = _find_contradiction(H_orig, props) is not None
    unsat_extr = _find_contradiction(H_extr, props) is not None
    if unsat_orig or unsat_extr:
        return unsat_orig == unsat_extr
    TC_orig = nx.transitive_closure(H_orig)
    TC_extr = nx.transitive_closure(H_extr)
    exp_orig = _expand_disjunctive_clauses(clauses_orig)
    exp_extr = _expand_disjunctive_clauses(clauses_extr)
    return all(_clause_entailed(TC_orig, c) for c in exp_extr) and all(
        _clause_entailed(TC_extr, c) for c in exp_orig
    )


def _rename_propositions(spec: dict, mapping: dict[str, str]) -> dict:
    clauses = copy.deepcopy(spec["clauses"])
    for clause in clauses:
        ctype = clause["type"]
        if ctype == "assertion":
            clause["lit"]["var"] = mapping[clause["lit"]["var"]]
        elif ctype == "implication":
            clause["ante"]["var"] = mapping[clause["ante"]["var"]]
            clause["cons"]["var"] = mapping[clause["cons"]["var"]]
        elif ctype == "disjunction":
            clause["literals"][0]["var"] = mapping[clause["literals"][0]["var"]]
            clause["literals"][1]["var"] = mapping[clause["literals"][1]["var"]]
        else:
            raise ValueError(f"unknown clause type {ctype!r}")
    return {
        "propositions": [mapping[p] for p in spec["propositions"]],
        "clauses": clauses,
    }


def equivalence_check(spec_orig: dict, spec_extr: dict) -> bool | None:
    """Propositional equivalence check under canonical or renamed propositions."""
    if not _spec_valid(spec_orig) or not _spec_valid(spec_extr):
        return False
    props_orig = spec_orig["propositions"]
    props_extr = spec_extr["propositions"]
    if len(props_orig) != len(props_extr):
        return False
    if set(props_orig) == set(props_extr):
        if len(props_orig) <= 16:
            return _truth_tables_equal(spec_orig, spec_extr, props_orig)
        return _implication_graphs_equivalent(
            sorted(props_orig), spec_orig["clauses"], spec_extr["clauses"]
        )
    if len(props_orig) > 7:
        return None
    for perm in itertools.permutations(props_orig):
        mapping = dict(zip(props_extr, perm, strict=True))
        renamed = _rename_propositions(spec_extr, mapping)
        if _truth_tables_equal(spec_orig, renamed, props_orig):
            return True
    return False


class BinaryClauseLogicTheory(TheoryBase):

    def prefilter(self, spec: dict) -> bool:
        return _prefilter(spec)

    def valid_state(self, spec: dict, state: dict) -> bool:
        return _valid_state(spec, state)

    def validate_boundary_conditions(self, spec: dict) -> None:
        try:
            _validate_spec_schema(spec)
        except SpecContractError:
            raise
        except (KeyError, TypeError, ValueError) as exc:
            raise SpecContractError(
                f"spec structure invalid at boundary check: {exc}"
            ) from exc

    def has_scalar_bound(self) -> bool:
        return False

    def required_fields(self) -> frozenset:
        return frozenset({"propositions", "clauses"})

    def out_port_keys(self) -> frozenset:
        return frozenset({"Model", "True_count"})

    def validate_witness(self, spec: dict, model: dict) -> bool:
        return _replay_validator(spec, model)

    def equivalence_check(self, spec_orig: dict, spec_extr: dict) -> bool | None:
        return equivalence_check(spec_orig, spec_extr)

    def solve(self, spec: dict) -> SolveResult:
        if not isinstance(spec, dict):
            raise ValueError(f"solve: spec must be a dict, got {type(spec).__name__}")
        missing = frozenset({"propositions", "clauses"}) - spec.keys()
        if missing:
            raise KeyError(f"solve: spec missing required keys {sorted(missing)}")

        propositions = spec["propositions"]
        clauses = spec["clauses"]
        if not isinstance(propositions, list) or not propositions:
            raise ValueError("solve: propositions list is empty")
        if not isinstance(clauses, list) or not clauses:
            raise ValueError("solve: clauses list is empty")

        _validate_spec_schema(spec)
        H = _build_implication_graph(propositions, clauses)
        contradiction_var = _find_contradiction(H, propositions)

        if contradiction_var is not None:
            scc_containing = next(
                c for c in nx.strongly_connected_components(H)
                if contradiction_var in c and ("\u00ac" + contradiction_var) in c
            )
            formal_record = {
                "Model": None,
                "true_count": None,
                "uniqueness_by": None,
                "contradiction_var": contradiction_var,
                "contradiction_scc": sorted(scc_containing),
                "unsat_reason": "contradiction",
                "sat_certificate": None,
                "unsat_certificate": {
                    "type": "contradiction",
                    "var": contradiction_var,
                    "scc": sorted(scc_containing),
                    "proof": f"variable '{contradiction_var}' and its negation are in the same SCC",
                },
            }
            return SolveResult(sat=False, model=None, formal_record=formal_record)

        assignment = _extract_assignment(H, propositions)
        formal_record = {
            "Model": assignment,
            "true_count": sum(assignment.values()),
            "uniqueness_by": "generator_admission",
            "contradiction_var": None,
            "contradiction_scc": None,
            "unsat_reason": None,
            "sat_certificate": {"type": "truth_assignment", "assignment": assignment},
            "unsat_certificate": None,
        }
        return SolveResult(sat=True, model={"Model": assignment}, formal_record=formal_record)

    def make_twin(self, spec: dict, *, deficit: int | float = 1) -> dict:
        self._require_unit_deficit(deficit)
        if not isinstance(spec, dict):
            raise ValueError(f"make_twin: spec must be a dict, got {type(spec).__name__}")
        missing = frozenset({"propositions", "clauses"}) - spec.keys()
        if missing:
            raise KeyError(f"make_twin: spec missing required keys {sorted(missing)}")
        _validate_spec_schema(spec)
        H = _build_implication_graph(spec["propositions"], spec["clauses"])
        # Pass 1: find first forced-True variable (path not-x ->* x)
        for x in spec["propositions"]:
            if nx.has_path(H, "\u00ac" + x, x):
                twin = copy.deepcopy(spec)
                twin["clauses"].append({"type": "assertion", "lit": {"var": x, "negated": True}})
                return twin
        # Pass 2: find first forced-False variable (path x ->* not-x)
        for x in spec["propositions"]:
            if nx.has_path(H, x, "\u00ac" + x):
                twin = copy.deepcopy(spec)
                twin["clauses"].append({"type": "assertion", "lit": {"var": x, "negated": False}})
                return twin
        raise ValueError(
            "make_twin: no forced variable found - spec has no unique model (all variables are free). "
            "Only unique-model specs (generator admission invariant 5) support make_twin."
        )

    def extractor_schema(self) -> type:
        """Return Pydantic model for structured extraction."""
        return _BinaryClauseLogicExtractedSpec

    def diagnose(self, spec_orig: dict, spec_extr: dict) -> str:
        if not isinstance(spec_extr, dict) or not {"propositions", "clauses"}.issubset(
            spec_extr.keys()
        ):
            return "missing_fields"
        try:
            _validate_spec_schema(spec_extr)
        except (KeyError, TypeError, ValueError) as exc:
            return f"invalid_spec: {exc}"

        props_orig = spec_orig["propositions"]
        props_extr = spec_extr["propositions"]
        if len(props_orig) != len(props_extr):
            return "proposition_count_mismatch"

        orig_set = set(props_orig)
        extr_set = set(props_extr)
        if orig_set != extr_set:
            removed = orig_set - extr_set
            added = extr_set - orig_set
            parts = []
            if removed:
                parts.append(f"missing: {sorted(removed, key=str)}")
            if added:
                parts.append(f"extra: {sorted(added, key=str)}")
            return "proposition_set_mismatch: " + "; ".join(parts)

        sat_orig = (
            _find_contradiction(
                _build_implication_graph(props_orig, spec_orig["clauses"]),
                props_orig,
            )
            is None
        )
        sat_extr = (
            _find_contradiction(
                _build_implication_graph(props_extr, spec_extr["clauses"]),
                props_extr,
            )
            is None
        )
        if sat_orig != sat_extr:
            return "satisfiability_mismatch"
        return "clause_equivalence_mismatch"

    def constraint_leak_patterns(self) -> list[tuple[str, str]]:
        """Patterns for explicit constraint jargon that breaks narrative encoding."""
        return [
            (r"\bforbidden\b", "forbidden"),
            (r"\bprohibited\b", "prohibited"),
            (r"\bconstraint\b", "constraint"),
            (r"\bclauses?\s*:", "clauses:"),
        ]
