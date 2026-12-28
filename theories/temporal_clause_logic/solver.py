"""
Solver for temporal_clause_logic puzzles (T3.2).

Bounded, discrete-horizon temporal 2-SAT over propositions V and horizon T >= 1
(steps t in 0..T). Builds the 2 * n * (T + 1)-node skew-symmetric implication
graph G_T using (var, step, negated) tuple nodes and decides satisfiability via
Tarjan SCC + Aspvall-Plass-Tarjan (APT) topological ordering on nx.condensation(G_T).

No Z3, no BFS. has_scalar_bound() returns False (Gate 3 is skipped).
"""

from __future__ import annotations

import copy
from typing import Literal

import networkx as nx
from pydantic import BaseModel

from theories.base import SolveResult, SpecContractError, TheoryBase
from theories.temporal_clause_logic.prefilter import prefilter as _prefilter
from theories.temporal_clause_logic.replay_validator import (
    replay_validator as _replay_validator,
)
from theories.temporal_clause_logic.valid_state import (
    MAX_HORIZON,
    validate_semantics,
)
from theories.temporal_clause_logic.valid_state import (
    valid_state as _valid_state,
)

LitNode = tuple[str, int, bool]

_REQUIRED_KEYS = ("propositions", "clauses", "horizon")
_LITERAL_REQUIRED_KEYS = frozenset({"var", "negated"})
_LITERAL_ALLOWED_KEYS = frozenset({"var", "negated", "step"})
_IMPLICATION_KEYS = frozenset({"type", "ante", "cons"})
_DISJUNCTION_KEYS = frozenset({"type", "literals"})
_ASSERTION_KEYS = frozenset({"type", "lit"})


class _TemporalSteplessLiteral(BaseModel):
    var: str
    negated: bool


class _TemporalSteppedLiteral(BaseModel):
    var: str
    negated: bool
    step: int


class _TemporalClauseAssertion(BaseModel):
    type: Literal["assertion"]
    lit: _TemporalSteppedLiteral | _TemporalSteplessLiteral


class _TemporalClauseImplication(BaseModel):
    type: Literal["implication"]
    ante: _TemporalSteppedLiteral | _TemporalSteplessLiteral
    cons: _TemporalSteppedLiteral | _TemporalSteplessLiteral


class _TemporalClauseDisjunction(BaseModel):
    type: Literal["disjunction"]
    literals: list[_TemporalSteppedLiteral | _TemporalSteplessLiteral]


class _TemporalClauseLogicExtractedSpec(BaseModel):
    theory: str
    propositions: list[str]
    horizon: int
    clauses: list[
        _TemporalClauseAssertion
        | _TemporalClauseImplication
        | _TemporalClauseDisjunction
    ]


def _neg(node: LitNode) -> LitNode:
    return (node[0], node[1], not node[2])


def _validate_literal(
    lit: object,
    prop_set: set[str],
    horizon: int,
    label: str,
    context: str,
) -> None:
    if not isinstance(lit, dict):
        raise ValueError(f"{context}: {label} must be a dict, got {type(lit).__name__}")
    keys = lit.keys()
    if not (_LITERAL_REQUIRED_KEYS <= keys):
        raise ValueError(f"{context}: {label} missing 'var' or 'negated'")
    extra = keys - _LITERAL_ALLOWED_KEYS
    if extra:
        raise ValueError(f"{context}: {label} has unknown keys {sorted(extra, key=str)}")
    var = lit["var"]
    if not isinstance(var, str) or len(var) == 0:
        raise ValueError(f"{context}: {label} 'var' must be a non-empty str")
    try:
        in_props = var in prop_set
    except TypeError as e:
        raise ValueError(f"{context}: {label} 'var' is unhashable: {e}") from e
    if not in_props:
        raise ValueError(f"{context}: {label} var {var!r} not in propositions")
    if not isinstance(lit["negated"], bool):
        raise ValueError(f"{context}: {label} 'negated' must be a bool")
    if "step" in lit:
        step = lit["step"]
        if isinstance(step, bool) or not isinstance(step, int):
            raise ValueError(f"{context}: {label} 'step' must be an int (not bool/None)")
        if step < 0 or step > horizon:
            raise ValueError(
                f"{context}: {label} 'step' {step} out of range 0..{horizon}"
            )


def _validate_clause(
    clause: object,
    idx: int,
    prop_set: set[str],
    horizon: int,
    context: str,
) -> None:
    if not isinstance(clause, dict):
        raise ValueError(f"{context}: clause[{idx}] must be a dict")
    if "type" not in clause:
        raise ValueError(f"{context}: clause[{idx}] missing required 'type'")
    ctype = clause["type"]
    if not isinstance(ctype, str):
        raise ValueError(f"{context}: clause[{idx}] 'type' must be a str")
    keys = clause.keys()

    if ctype == "implication":
        if keys != _IMPLICATION_KEYS:
            raise ValueError(
                f"{context}: clause[{idx}] implication must have exact keys {sorted(_IMPLICATION_KEYS)}"
            )
        ante = clause["ante"]
        cons = clause["cons"]
        _validate_literal(ante, prop_set, horizon, f"clause[{idx}].ante", context)
        _validate_literal(cons, prop_set, horizon, f"clause[{idx}].cons", context)
        if ("step" in ante) != ("step" in cons):
            raise ValueError(
                f"{context}: clause[{idx}] implication mixes stepped and stepless literals"
            )
        return

    if ctype == "disjunction":
        if keys != _DISJUNCTION_KEYS:
            raise ValueError(
                f"{context}: clause[{idx}] disjunction must have exact keys {sorted(_DISJUNCTION_KEYS)}"
            )
        lits = clause["literals"]
        if not isinstance(lits, (list, tuple)) or len(lits) != 2:
            raise ValueError(
                f"{context}: clause[{idx}] disjunction 'literals' must have length 2"
            )
        _validate_literal(lits[0], prop_set, horizon, f"clause[{idx}].literals[0]", context)
        _validate_literal(lits[1], prop_set, horizon, f"clause[{idx}].literals[1]", context)
        if ("step" in lits[0]) != ("step" in lits[1]):
            raise ValueError(
                f"{context}: clause[{idx}] disjunction mixes stepped and stepless literals"
            )
        return

    if ctype == "assertion":
        if keys != _ASSERTION_KEYS:
            raise ValueError(
                f"{context}: clause[{idx}] assertion must have exact keys {sorted(_ASSERTION_KEYS)}"
            )
        _validate_literal(clause["lit"], prop_set, horizon, f"clause[{idx}].lit", context)
        return

    raise ValueError(f"{context}: clause[{idx}] unknown type {ctype!r}")


def _require_spec(spec: dict, context: str) -> None:
    if not isinstance(spec, dict):
        raise ValueError(f"{context}: spec must be a dict, got {type(spec).__name__}")
    for key in _REQUIRED_KEYS:
        if key not in spec:
            raise KeyError(f"{context}: spec missing required key '{key}'")
    validate_semantics(spec)

    horizon = spec["horizon"]
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1 or horizon > MAX_HORIZON:
        raise ValueError(
            f"{context}: 'horizon' must be an int in 1..{MAX_HORIZON} (bool excluded)"
        )

    propositions = spec["propositions"]
    if not isinstance(propositions, list) or len(propositions) == 0:
        raise ValueError(f"{context}: 'propositions' must be a non-empty list")
    for p in propositions:
        if not isinstance(p, str) or len(p) == 0:
            raise ValueError(f"{context}: every proposition must be a non-empty str")
    try:
        prop_set = set(propositions)
    except TypeError as e:
        raise ValueError(f"{context}: 'propositions' contains unhashable element: {e}") from e
    if len(prop_set) != len(propositions):
        raise ValueError(f"{context}: 'propositions' contains duplicates")

    clauses = spec["clauses"]
    if not isinstance(clauses, list) or len(clauses) == 0:
        raise ValueError(f"{context}: 'clauses' must be a non-empty list")
    for idx, clause in enumerate(clauses):
        _validate_clause(clause, idx, prop_set, horizon, context)


def _spec_valid(spec: dict) -> bool:
    try:
        _require_spec(spec, "spec_valid")
    except (KeyError, ValueError):
        return False
    return True


def _build_implication_graph(
    propositions: list[str],
    clauses: list[dict],
    horizon: int,
) -> nx.DiGraph:
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1 or horizon > MAX_HORIZON:
        raise ValueError(
            f"_build_implication_graph: 'horizon' must be an int in 1..{MAX_HORIZON} (bool excluded)"
        )
    G_T = nx.DiGraph()
    for p in propositions:
        for t in range(horizon + 1):
            G_T.add_node((p, t, False))
            G_T.add_node((p, t, True))

    for clause in clauses:
        ctype = clause["type"]
        if ctype == "implication":
            ante = clause["ante"]
            cons = clause["cons"]
            steps = (ante["step"],) if "step" in ante else range(horizon + 1)
            for t in steps:
                t_c = cons["step"] if "step" in cons else t
                u: LitNode = (ante["var"], t, ante["negated"])
                v: LitNode = (cons["var"], t_c, cons["negated"])
                G_T.add_edge(u, v)
                G_T.add_edge(_neg(v), _neg(u))
        elif ctype == "disjunction":
            l0, l1 = clause["literals"]
            steps = (l0["step"],) if "step" in l0 else range(horizon + 1)
            for t in steps:
                t1 = l1["step"] if "step" in l1 else t
                u = (l0["var"], t, l0["negated"])
                v = (l1["var"], t1, l1["negated"])
                G_T.add_edge(_neg(u), v)
                G_T.add_edge(_neg(v), u)
        elif ctype == "assertion":
            lit = clause["lit"]
            steps = (lit["step"],) if "step" in lit else range(horizon + 1)
            for t in steps:
                u = (lit["var"], t, lit["negated"])
                G_T.add_edge(_neg(u), u)
        else:
            raise ValueError(f"unknown clause type {ctype!r}")

    return G_T


def _find_contradiction_scc(
    G_T: nx.DiGraph,
    propositions: list[str],
    horizon: int,
) -> tuple[str, int, set[LitNode]] | None:
    sccs = list(nx.strongly_connected_components(G_T))
    node_to_scc: dict[LitNode, int] = {}
    for idx, comp in enumerate(sccs):
        for node in comp:
            node_to_scc[node] = idx

    for p in propositions:
        for t in range(horizon + 1):
            scc_idx = node_to_scc[(p, t, False)]
            if scc_idx == node_to_scc[(p, t, True)]:
                return p, t, sccs[scc_idx]
    return None


def _extract_apt_assignment(
    G_T: nx.DiGraph,
    propositions: list[str],
    horizon: int,
) -> dict[str, list[bool]]:
    dag = nx.condensation(G_T)
    mapping = dag.graph["mapping"]
    topo = list(nx.topological_sort(dag))
    ord_map = {cid: idx for idx, cid in enumerate(topo)}
    return {
        p: [
            ord_map[mapping[(p, t, True)]] < ord_map[mapping[(p, t, False)]]
            for t in range(horizon + 1)
        ]
        for p in propositions
    }


def _compile_bitmask_clauses(
    clauses: list[dict],
    prop_to_idx: dict[str, int],
    horizon: int,
) -> tuple[list[tuple[int, int]], list[tuple[int, int, int, int]]]:
    stride = horizon + 1
    units: list[tuple[int, int]] = []
    binaries: list[tuple[int, int, int, int]] = []

    for clause in clauses:
        ctype = clause["type"]
        if ctype == "assertion":
            lit = clause["lit"]
            v_off = prop_to_idx[lit["var"]] * stride
            neg = int(lit["negated"])
            if "step" in lit:
                units.append((v_off + lit["step"], neg))
            else:
                for t in range(stride):
                    units.append((v_off + t, neg))
        elif ctype == "implication":
            ante, cons = clause["ante"], clause["cons"]
            a_off = prop_to_idx[ante["var"]] * stride
            c_off = prop_to_idx[cons["var"]] * stride
            a_neg_disj = int(not ante["negated"])
            c_neg = int(cons["negated"])
            if "step" in ante:
                binaries.append((a_off + ante["step"], a_neg_disj, c_off + cons["step"], c_neg))
            else:
                for t in range(stride):
                    binaries.append((a_off + t, a_neg_disj, c_off + t, c_neg))
        elif ctype == "disjunction":
            l0, l1 = clause["literals"]
            off0 = prop_to_idx[l0["var"]] * stride
            off1 = prop_to_idx[l1["var"]] * stride
            neg0 = int(l0["negated"])
            neg1 = int(l1["negated"])
            if "step" in l0:
                binaries.append((off0 + l0["step"], neg0, off1 + l1["step"], neg1))
            else:
                for t in range(stride):
                    binaries.append((off0 + t, neg0, off1 + t, neg1))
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


def _expand_disjunctive_clauses(clauses: list[dict], horizon: int) -> list[tuple[LitNode, ...]]:
    expanded: list[tuple[LitNode, ...]] = []
    for clause in clauses:
        ctype = clause["type"]
        if ctype == "assertion":
            lit = clause["lit"]
            if "step" in lit:
                expanded.append(((lit["var"], lit["step"], lit["negated"]),))
            else:
                for t in range(horizon + 1):
                    expanded.append(((lit["var"], t, lit["negated"]),))
        elif ctype == "implication":
            ante, cons = clause["ante"], clause["cons"]
            if "step" in ante:
                expanded.append(
                    (
                        (ante["var"], ante["step"], not ante["negated"]),
                        (cons["var"], cons["step"], cons["negated"]),
                    )
                )
            else:
                for t in range(horizon + 1):
                    expanded.append(
                        (
                            (ante["var"], t, not ante["negated"]),
                            (cons["var"], t, cons["negated"]),
                        )
                    )
        elif ctype == "disjunction":
            l0, l1 = clause["literals"]
            if "step" in l0:
                expanded.append(
                    (
                        (l0["var"], l0["step"], l0["negated"]),
                        (l1["var"], l1["step"], l1["negated"]),
                    )
                )
            else:
                for t in range(horizon + 1):
                    expanded.append(
                        (
                            (l0["var"], t, l0["negated"]),
                            (l1["var"], t, l1["negated"]),
                        )
                    )
        else:
            raise ValueError(f"unknown clause type {ctype!r}")
    return expanded


def _clause_entailed(TC: nx.DiGraph, disj_clause: tuple[LitNode, ...]) -> bool:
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


class TemporalClauseLogicTheory(TheoryBase):

    def prefilter(self, spec: dict) -> bool:
        return _prefilter(spec)

    def valid_state(self, spec: dict, state: dict) -> bool:
        return _valid_state(spec, state)

    def validate_boundary_conditions(self, spec: dict) -> None:
        try:
            _require_spec(spec, "validate_boundary_conditions")
        except SpecContractError:
            raise
        except (KeyError, TypeError, ValueError) as exc:
            raise SpecContractError(
                f"spec structure invalid at boundary check: {exc}"
            ) from exc

    def has_scalar_bound(self) -> bool:
        return False

    def required_fields(self) -> frozenset:
        return frozenset({"propositions", "clauses", "horizon"})

    def out_port_keys(self) -> frozenset:
        return frozenset({"Model", "True_count"})

    def validate_witness(self, spec: dict, model: dict) -> bool:
        return _replay_validator(spec, model)

    def solve(self, spec: dict) -> SolveResult:
        _require_spec(spec, "solve")
        propositions: list[str] = spec["propositions"]
        clauses: list[dict] = spec["clauses"]
        horizon: int = spec["horizon"]

        G_T = _build_implication_graph(propositions, clauses, horizon)
        contradiction = _find_contradiction_scc(G_T, propositions, horizon)

        if contradiction is not None:
            p, t, scc_nodes = contradiction
            sorted_nodes = sorted(scc_nodes)
            scc_dicts = [
                {"var": var, "step": step, "negated": neg}
                for (var, step, neg) in sorted_nodes
            ]
            cert_scc_dicts = [
                {"var": var, "step": step, "negated": neg}
                for (var, step, neg) in sorted_nodes
            ]
            formal_record = {
                "Model": None,
                "true_count": None,
                "uniqueness_by": None,
                "contradiction_var": p,
                "contradiction_step": t,
                "contradiction_scc": scc_dicts,
                "unsat_reason": "contradiction",
                "sat_certificate": None,
                "unsat_certificate": {
                    "type": "contradiction",
                    "var": p,
                    "step": t,
                    "scc": cert_scc_dicts,
                    "proof": (
                        f"variable '{p}' at step {t} and its negation are in the same SCC"
                    ),
                },
            }
            return SolveResult(sat=False, model=None, formal_record=formal_record)

        assignment = _extract_apt_assignment(G_T, propositions, horizon)
        model_copy = {p: list(vals) for p, vals in assignment.items()}
        record_model = {p: list(vals) for p, vals in assignment.items()}
        cert_model = {p: list(vals) for p, vals in assignment.items()}
        formal_record = {
            "Model": record_model,
            "true_count": sum(sum(vals) for vals in assignment.values()),
            "uniqueness_by": "generator_admission",
            "contradiction_var": None,
            "contradiction_step": None,
            "contradiction_scc": None,
            "unsat_reason": None,
            "sat_certificate": {
                "type": "truth_assignment",
                "assignment": cert_model,
            },
            "unsat_certificate": None,
        }
        return SolveResult(
            sat=True,
            model={"Model": model_copy},
            formal_record=formal_record,
        )

    def make_twin(self, spec: dict, *, deficit: int | float = 1) -> dict:
        self._require_unit_deficit(deficit)
        _require_spec(spec, "make_twin")
        propositions: list[str] = spec["propositions"]
        clauses: list[dict] = spec["clauses"]
        horizon: int = spec["horizon"]

        G_T = _build_implication_graph(propositions, clauses, horizon)
        if _find_contradiction_scc(G_T, propositions, horizon) is not None:
            raise ValueError("make_twin: input spec is already UNSAT")

        stepless_asserted: set[str] = set()
        stepped_asserted: set[tuple[str, int]] = set()
        for clause in clauses:
            if clause["type"] == "assertion":
                lit = clause["lit"]
                if "step" in lit:
                    stepped_asserted.add((lit["var"], lit["step"]))
                else:
                    stepless_asserted.add(lit["var"])

        tier1_choice: tuple[str, int, bool] | None = None
        tier2_choice: tuple[str, int, bool] | None = None

        for t in range(horizon, -1, -1):
            for p in propositions:
                forced_opp_neg: bool | None = None
                if nx.has_path(G_T, (p, t, True), (p, t, False)):
                    forced_opp_neg = True
                elif nx.has_path(G_T, (p, t, False), (p, t, True)):
                    forced_opp_neg = False
                if forced_opp_neg is None:
                    continue
                if tier2_choice is None:
                    tier2_choice = (p, t, forced_opp_neg)
                if p not in stepless_asserted and (p, t) not in stepped_asserted:
                    tier1_choice = (p, t, forced_opp_neg)
                    break
            if tier1_choice is not None:
                break

        chosen = tier1_choice if tier1_choice is not None else tier2_choice
        if chosen is None:
            raise ValueError("make_twin: no forced time-stamped variable found")

        sel_p, sel_t, sel_opp_neg = chosen
        twin = copy.deepcopy(spec)
        twin["clauses"].append(
            {
                "type": "assertion",
                "lit": {"var": sel_p, "negated": sel_opp_neg, "step": sel_t},
            }
        )
        return twin

    def equivalence_check(self, spec_orig: dict, spec_extr: dict) -> bool:
        if not _spec_valid(spec_orig) or not _spec_valid(spec_extr):
            return False
        props_orig = set(spec_orig["propositions"])
        props_extr = set(spec_extr["propositions"])
        if props_orig != props_extr or spec_orig["horizon"] != spec_extr["horizon"]:
            return False

        horizon: int = spec_orig["horizon"]
        sorted_props = sorted(props_orig)
        total_vars = len(sorted_props) * (horizon + 1)

        if total_vars <= 16:
            prop_to_idx = {p: i for i, p in enumerate(sorted_props)}
            units_orig, bins_orig = _compile_bitmask_clauses(
                spec_orig["clauses"], prop_to_idx, horizon
            )
            units_extr, bins_extr = _compile_bitmask_clauses(
                spec_extr["clauses"], prop_to_idx, horizon
            )
            for mask in range(1 << total_vars):
                sat_o = _mask_satisfies(mask, units_orig, bins_orig)
                sat_e = _mask_satisfies(mask, units_extr, bins_extr)
                if sat_o != sat_e:
                    return False
            return True

        G_orig = _build_implication_graph(sorted_props, spec_orig["clauses"], horizon)
        G_extr = _build_implication_graph(sorted_props, spec_extr["clauses"], horizon)

        unsat_orig = _find_contradiction_scc(G_orig, sorted_props, horizon) is not None
        unsat_extr = _find_contradiction_scc(G_extr, sorted_props, horizon) is not None
        if unsat_orig or unsat_extr:
            return unsat_orig == unsat_extr

        TC_orig = nx.transitive_closure(G_orig)
        TC_extr = nx.transitive_closure(G_extr)

        expanded_orig = _expand_disjunctive_clauses(spec_orig["clauses"], horizon)
        expanded_extr = _expand_disjunctive_clauses(spec_extr["clauses"], horizon)

        return all(_clause_entailed(TC_orig, c) for c in expanded_extr) and all(
            _clause_entailed(TC_extr, c) for c in expanded_orig
        )

    def extractor_schema(self) -> type:
        """Return Pydantic model for structured extraction."""
        return _TemporalClauseLogicExtractedSpec

    def diagnose(self, spec_orig: dict, spec_extr: dict) -> str:
        """Return an actionable diagnostic code when equivalence_check() returns False."""
        if not isinstance(spec_extr, dict) or not {
            "propositions",
            "clauses",
            "horizon",
        }.issubset(spec_extr.keys()):
            return "missing_fields"
        try:
            _require_spec(spec_extr, "diagnose")
        except (KeyError, TypeError, ValueError) as exc:
            return f"invalid_spec: {exc}"

        props_orig = set(spec_orig["propositions"])
        props_extr = set(spec_extr["propositions"])
        if props_orig != props_extr:
            missing = sorted(props_orig - props_extr, key=str)
            extra = sorted(props_extr - props_orig, key=str)
            return f"proposition_set_mismatch: missing={missing}, extra={extra}"

        if spec_orig["horizon"] != spec_extr["horizon"]:
            return "horizon_mismatch"

        horizon: int = spec_orig["horizon"]
        orig_unsat = (
            _find_contradiction_scc(
                _build_implication_graph(
                    spec_orig["propositions"], spec_orig["clauses"], horizon
                ),
                spec_orig["propositions"],
                horizon,
            )
            is not None
        )
        extr_unsat = (
            _find_contradiction_scc(
                _build_implication_graph(
                    spec_extr["propositions"], spec_extr["clauses"], horizon
                ),
                spec_extr["propositions"],
                horizon,
            )
            is not None
        )
        if orig_unsat != extr_unsat:
            return "satisfiability_mismatch"

        return "temporal_clause_equivalence_mismatch"

    def constraint_leak_patterns(self) -> list[tuple[str, str]]:
        """Patterns for explicit constraint jargon that breaks narrative encoding."""
        return [
            (r"\bforbidden\b", "forbidden"),
            (r"\bprohibited\b", "prohibited"),
            (r"\bconstraint\b", "constraint"),
            (r"horizon\s*:", "horizon:"),
            (r"\bclauses?\s*:", "clauses:"),
        ]
