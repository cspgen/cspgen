"""
Pattern 2 - Standalone O(n + |clauses|) Certifying Verifier for binary_clause_logic (T3.1).

Pure Python + NetworkX only. Does NOT import pydantic, spec_models.py, or solver.py.
Never raises on any input (P5); returns (True, "") on pass or (False, reason) on failure.
"""

from __future__ import annotations

import networkx as nx

_REQUIRED_KEYS = ("propositions", "clauses")
_SAT_CONTAM_FIELDS = ("Model", "true_count", "uniqueness_by", "sat_certificate")
_UNSAT_CONTAM_FIELDS = (
    "contradiction_var",
    "contradiction_scc",
    "unsat_reason",
    "unsat_certificate",
)


def _neg(lit: str) -> str:
    if lit.startswith("\u00ac"):
        return lit[1:]
    return "\u00ac" + lit


def _to_lit(lit_dict: dict) -> str:
    return ("\u00ac" + lit_dict["var"]) if lit_dict["negated"] else lit_dict["var"]


def _valid_literal(lit: object, prop_set: set[str], label: str) -> tuple[bool, str]:
    if not isinstance(lit, dict):
        return False, f"{label} must be a dict, got {type(lit).__name__}"
    if "var" not in lit or "negated" not in lit:
        return False, f"{label} missing 'var' or 'negated'"
    var = lit["var"]
    if not isinstance(var, str) or len(var) == 0 or var.startswith("\u00ac"):
        return False, f"{label} 'var' must be a valid non-empty str"
    if var not in prop_set:
        return False, f"{label} var {var!r} not in propositions"
    if not isinstance(lit["negated"], bool):
        return False, f"{label} 'negated' must be a bool"
    return True, ""


def _valid_clause(clause: object, idx: int, prop_set: set[str]) -> tuple[bool, str]:
    if not isinstance(clause, dict):
        return False, f"clause[{idx}] must be a dict"
    ctype = clause.get("type")
    if not isinstance(ctype, str):
        return False, f"clause[{idx}] missing or non-str 'type'"

    if ctype == "implication":
        for field in ("ante", "cons"):
            ok, reason = _valid_literal(clause.get(field), prop_set, f"clause[{idx}].{field}")
            if not ok:
                return False, reason
        return True, ""

    if ctype == "disjunction":
        lits = clause.get("literals")
        if not isinstance(lits, list) or len(lits) != 2:
            return False, f"clause[{idx}] disjunction 'literals' must have length 2"
        for j in (0, 1):
            ok, reason = _valid_literal(lits[j], prop_set, f"clause[{idx}].literals[{j}]")
            if not ok:
                return False, reason
        return True, ""

    if ctype == "assertion":
        return _valid_literal(clause.get("lit"), prop_set, f"clause[{idx}].lit")

    return False, f"clause[{idx}] unknown type {ctype!r}"


def _validate_base_spec(spec: object) -> tuple[bool, str, list[str], set[str], list[dict]]:
    if not isinstance(spec, dict):
        return False, f"spec must be a dict, got {type(spec).__name__}", [], set(), []

    for key in _REQUIRED_KEYS:
        if key not in spec:
            return False, f"spec missing required key '{key}'", [], set(), []

    if "sat" in spec:
        sat_val = spec["sat"]
        if not isinstance(sat_val, bool):
            return False, f"'sat' must be a bool, got {sat_val!r}", [], set(), []
        expected_sat = spec.get("Model") is not None
        if sat_val is not expected_sat:
            return (
                False,
                f"'sat' ({sat_val}) disagrees with Model presence ({expected_sat})",
                [],
                set(),
                [],
            )

    propositions = spec["propositions"]
    if not isinstance(propositions, list) or len(propositions) == 0:
        return False, "'propositions' must be a non-empty list", [], set(), []
    for p in propositions:
        if not isinstance(p, str) or len(p) == 0 or p.startswith("\u00ac"):
            return False, "every proposition must be a valid non-empty str", [], set(), []
    prop_set = set(propositions)
    if len(prop_set) != len(propositions):
        return False, "'propositions' contains duplicate entries", [], set(), []
    if "n" in spec and spec["n"] is not None:
        n_val = spec["n"]
        if isinstance(n_val, bool) or not isinstance(n_val, int):
            return (
                False,
                f"metadata 'n' must be an integer (bool excluded), got {n_val!r}",
                [],
                set(),
                [],
            )
        if n_val != len(propositions):
            return (
                False,
                f"metadata 'n' ({n_val}) does not match len(propositions) ({len(propositions)})",
                [],
                set(),
                [],
            )

    clauses = spec["clauses"]
    if not isinstance(clauses, list) or len(clauses) == 0:
        return False, "'clauses' must be a non-empty list", [], set(), []
    for idx, clause in enumerate(clauses):
        ok, reason = _valid_clause(clause, idx, prop_set)
        if not ok:
            return False, reason, [], set(), []

    return True, "", propositions, prop_set, clauses


def _eval_lit(lit: dict, assignment: dict[str, bool]) -> bool:
    return assignment[lit["var"]] != lit["negated"]


def _clause_satisfied(clause: dict, assignment: dict[str, bool]) -> bool:
    ctype = clause["type"]
    if ctype == "assertion":
        return _eval_lit(clause["lit"], assignment)
    if ctype == "implication":
        return (not _eval_lit(clause["ante"], assignment)) or _eval_lit(
            clause["cons"], assignment
        )
    if ctype == "disjunction":
        return any(_eval_lit(lit, assignment) for lit in clause["literals"])
    raise ValueError(f"unknown clause type {ctype!r}")


def _check_assignment(obj: object, prop_set: set[str], label: str) -> tuple[bool, str]:
    if not isinstance(obj, dict):
        return False, f"{label} must be a dict"
    if set(obj.keys()) != prop_set:
        return False, f"{label} keys must match propositions"
    if not all(type(v) is bool for v in obj.values()):
        return False, f"{label} values must all be exact bools"
    return True, ""


def _verify_sat(
    spec: dict,
    propositions: list[str],
    prop_set: set[str],
    clauses: list[dict],
) -> tuple[bool, str]:
    for field in _UNSAT_CONTAM_FIELDS:
        if spec.get(field) is not None:
            return False, f"SAT spec has non-null UNSAT field '{field}'"

    model_val = spec["Model"]
    ok, reason = _check_assignment(model_val, prop_set, "Model")
    if not ok:
        return False, reason

    for idx, clause in enumerate(clauses):
        if not _clause_satisfied(clause, model_val):
            return False, f"Model violates clause[{idx}]"

    true_count = spec.get("true_count")
    if isinstance(true_count, bool) or not isinstance(true_count, int):
        return False, "true_count must be an int (bool/None excluded)"
    expected_tc = sum(model_val.values())
    if true_count != expected_tc:
        return False, f"true_count ({true_count}) != sum of Model values ({expected_tc})"

    sat_cert = spec.get("sat_certificate")
    if not isinstance(sat_cert, dict):
        return False, "sat_certificate must be a dict"
    if sat_cert.get("type") != "truth_assignment":
        return False, f"sat_certificate.type must be 'truth_assignment', got {sat_cert.get('type')!r}"
    cert_assign = sat_cert.get("assignment")
    ok, reason = _check_assignment(cert_assign, prop_set, "sat_certificate.assignment")
    if not ok:
        return False, reason
    if cert_assign != model_val:
        return False, "sat_certificate.assignment does not match Model"

    if spec.get("uniqueness_by") == "generator_admission":
        ok, reason = _check_forced_uniqueness(propositions, clauses)
        if not ok:
            return False, reason

    return True, ""


def _build_implication_graph(propositions: list[str], clauses: list[dict]) -> nx.DiGraph:
    H = nx.DiGraph()
    for v in propositions:
        H.add_node(v)
        H.add_node("\u00ac" + v)

    for clause in clauses:
        ctype = clause["type"]
        if ctype == "disjunction":
            lits = clause["literals"]
            l1 = _to_lit(lits[0])
            l2 = _to_lit(lits[1])
            H.add_edge(_neg(l1), l2)
            H.add_edge(_neg(l2), l1)
        elif ctype == "implication":
            a = _to_lit(clause["ante"])
            c = _to_lit(clause["cons"])
            H.add_edge(a, c)
            H.add_edge(_neg(c), _neg(a))
        elif ctype == "assertion":
            lit = _to_lit(clause["lit"])
            H.add_edge(_neg(lit), lit)
        else:
            raise ValueError(f"unknown clause type {ctype!r}")

    return H


def _check_forced_uniqueness(
    propositions: list[str],
    clauses: list[dict],
) -> tuple[bool, str]:
    H = _build_implication_graph(propositions, clauses)
    unforced: list[str] = []
    for var in propositions:
        forced_true = nx.has_path(H, "\u00ac" + var, var)
        forced_false = nx.has_path(H, var, "\u00ac" + var)
        if forced_true == forced_false:
            unforced.append(var)
    if unforced:
        return (
            False,
            f"uniqueness_by='generator_admission' violated: unforced proposition(s) {sorted(unforced)}",
        )
    return True, ""


def _validate_scc_strings(raw_scc: object, label: str) -> tuple[bool, str, set[str]]:
    if not isinstance(raw_scc, list) or len(raw_scc) == 0:
        return False, f"{label} must be a non-empty list", set()
    for idx, item in enumerate(raw_scc):
        if not isinstance(item, str) or len(item) == 0:
            return False, f"{label}[{idx}] must be a non-empty str", set()
    scc_set = set(raw_scc)
    if len(scc_set) != len(raw_scc):
        return False, f"{label} contains duplicate entries", set()
    return True, "", scc_set


def _verify_unsat(
    spec: dict,
    propositions: list[str],
    prop_set: set[str],
    clauses: list[dict],
) -> tuple[bool, str]:
    for field in _SAT_CONTAM_FIELDS:
        if spec.get(field) is not None:
            return False, f"UNSAT spec has non-null SAT field '{field}'"

    c_var = spec.get("contradiction_var")
    if not isinstance(c_var, str) or len(c_var) == 0 or c_var not in prop_set:
        return False, f"contradiction_var {c_var!r} must be a valid str in propositions"

    unsat_reason = spec.get("unsat_reason")
    if unsat_reason is not None and unsat_reason != "contradiction":
        return False, f"unsat_reason must be 'contradiction', got {unsat_reason!r}"

    ok, reason, c_scc_set = _validate_scc_strings(spec.get("contradiction_scc"), "contradiction_scc")
    if not ok:
        return False, reason

    neg_var = "\u00ac" + c_var
    if c_var not in c_scc_set or neg_var not in c_scc_set:
        return False, f"contradiction_scc must contain both {c_var!r} and {neg_var!r}"

    u_cert = spec.get("unsat_certificate")
    if not isinstance(u_cert, dict):
        return False, "unsat_certificate must be a dict"
    if u_cert.get("type") != "contradiction":
        return False, f"unsat_certificate.type must be 'contradiction', got {u_cert.get('type')!r}"
    if u_cert.get("var") != c_var:
        return False, "unsat_certificate.var does not match contradiction_var"

    ok, reason, cert_scc_set = _validate_scc_strings(u_cert.get("scc"), "unsat_certificate.scc")
    if not ok:
        return False, reason
    if cert_scc_set != c_scc_set:
        return False, "unsat_certificate.scc does not match contradiction_scc"

    H = _build_implication_graph(propositions, clauses)
    actual_scc = next(
        (scc for scc in nx.strongly_connected_components(H) if c_var in scc),
        None,
    )
    if actual_scc is None or neg_var not in actual_scc:
        return False, f"contradiction_var {c_var!r} and its negation are not in the same SCC"
    if not (c_scc_set <= actual_scc):
        return False, "contradiction_scc contains literals outside the true Tarjan SCC"

    return True, ""


def verify_candidate(spec: dict) -> tuple[bool, str]:
    """
    Validate a pre-certified binary_clause_logic spec dict in O(n + |clauses|).

    Returns (True, "") on pass or (False, reason) on any failure.
    Never raises on any input (P5).
    """
    ok, reason, propositions, prop_set, clauses = _validate_base_spec(spec)
    if not ok:
        return False, reason

    if spec.get("Model") is not None:
        return _verify_sat(spec, propositions, prop_set, clauses)
    return _verify_unsat(spec, propositions, prop_set, clauses)
