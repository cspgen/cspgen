"""
Pattern 1 - Multi-Solver Consensus for binary_clause_logic (T3.1).
Called by tools/verify_puzzle.py via theories/registry.THEORY_REGISTRY.

Two independent engines (NetworkX Tarjan SCC, brute-force truth-table) cross-check
sat verdict. Certificate checks validate Model assignment + true_count + sat_certificate
(SAT) and contradiction_var + contradiction_scc + unsat_certificate (UNSAT) when
require_cert=True, without cross-modality contamination.
"""

from __future__ import annotations

import logging

import networkx as nx

from theories.binary_clause_logic.replay_validator import replay_validator
from theories.binary_clause_logic.solver_bf import BF_CAP, solve_bf

logger = logging.getLogger(__name__)

_SAT_CERT_KEYS = frozenset({"type", "assignment"})
_UNSAT_FIELDS = (
    "contradiction_var",
    "contradiction_scc",
    "unsat_reason",
    "unsat_certificate",
)
_SAT_CONTAM_FIELDS = ("Model", "true_count", "sat_certificate", "uniqueness_by")


def _neg(lit: str) -> str:
    if lit.startswith("\u00ac"):
        return lit[1:]
    return "\u00ac" + lit


def _to_lit(lit_dict: dict) -> str:
    return ("\u00ac" + lit_dict["var"]) if lit_dict["negated"] else lit_dict["var"]


def _validate_literal(lit: object, prop_set: set[str], label: str) -> None:
    if not isinstance(lit, dict) or "var" not in lit or "negated" not in lit:
        raise ValueError(f"verifier: {label} missing 'var' or 'negated'")
    var = lit["var"]
    if not isinstance(var, str) or len(var) == 0 or var.startswith("\u00ac"):
        raise ValueError(f"verifier: {label} 'var' must be a valid non-empty str")
    if var not in prop_set:
        raise ValueError(f"verifier: {label} var {var!r} not in propositions")
    if not isinstance(lit["negated"], bool):
        raise ValueError(f"verifier: {label} 'negated' must be a bool")


def _validate_clause(clause: object, idx: int, prop_set: set[str]) -> None:
    if not isinstance(clause, dict):
        raise ValueError(f"verifier: clause[{idx}] must be a dict")
    ctype = clause.get("type")
    if ctype == "disjunction":
        lits = clause.get("literals")
        if not isinstance(lits, list) or len(lits) != 2:
            raise ValueError(f"verifier: clause[{idx}] disjunction 'literals' must have length 2")
        _validate_literal(lits[0], prop_set, f"clause[{idx}].literals[0]")
        _validate_literal(lits[1], prop_set, f"clause[{idx}].literals[1]")
        return
    if ctype == "implication":
        _validate_literal(clause.get("ante"), prop_set, f"clause[{idx}].ante")
        _validate_literal(clause.get("cons"), prop_set, f"clause[{idx}].cons")
        return
    if ctype == "assertion":
        _validate_literal(clause.get("lit"), prop_set, f"clause[{idx}].lit")
        return
    raise ValueError(f"verifier: clause[{idx}] unknown type {ctype!r}")


def _validate_spec(spec: dict) -> None:
    """Boundary schema check. Raises KeyError for missing keys; ValueError for type/domain violations."""
    if not isinstance(spec, dict):
        raise ValueError(f"verifier: spec must be a dict, got {type(spec).__name__}")
    for key in ("propositions", "clauses"):
        if key not in spec:
            raise KeyError(f"spec missing required key: '{key}'")

    if "sat" in spec and not isinstance(spec["sat"], bool):
        raise ValueError(f"verifier: 'sat' must be a bool, got {spec['sat']!r}")

    propositions = spec["propositions"]
    if not isinstance(propositions, list) or len(propositions) == 0:
        raise ValueError("'propositions' must be a non-empty list")
    for p in propositions:
        if not isinstance(p, str) or len(p) == 0 or p.startswith("\u00ac"):
            raise ValueError("'propositions' elements must be valid non-empty strs")
    prop_set = set(propositions)
    if len(prop_set) != len(propositions):
        raise ValueError("'propositions' contains duplicate entries")
    if "n" in spec and spec["n"] is not None:
        n_val = spec["n"]
        if isinstance(n_val, bool) or not isinstance(n_val, int):
            raise ValueError(f"metadata 'n' must be an integer (bool excluded), got {n_val!r}")
        if n_val != len(propositions):
            raise ValueError(
                f"metadata 'n' ({n_val}) does not match len(propositions) ({len(propositions)})"
            )

    clauses = spec["clauses"]
    if not isinstance(clauses, list) or len(clauses) == 0:
        raise ValueError("'clauses' must be a non-empty list")
    for idx, clause in enumerate(clauses):
        _validate_clause(clause, idx, prop_set)


def _build_implication_graph(propositions: list, clauses: list) -> nx.DiGraph:
    """
    Build the 2-SAT implication graph independently of solver.py.

    Literal encoding: positive = var, negative = not-prefix + var.
    """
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
            ante_lit = _to_lit(clause["ante"])
            cons_lit = _to_lit(clause["cons"])
            H.add_edge(ante_lit, cons_lit)
            H.add_edge(_neg(cons_lit), _neg(ante_lit))
        elif ctype == "assertion":
            lit = _to_lit(clause["lit"])
            H.add_edge(_neg(lit), lit)
        else:
            raise ValueError(f"unknown clause type {ctype!r}")

    return H


def _nx_solve(spec: dict) -> bool | None:
    """
    NetworkX Tarjan SCC engine. Returns True (SAT) if no SCC contains both x
    and not-x for any proposition x, or False (UNSAT) otherwise.
    """
    H = _build_implication_graph(spec["propositions"], spec["clauses"])
    for scc in nx.strongly_connected_components(H):
        for x in spec["propositions"]:
            if x in scc and ("\u00ac" + x) in scc:
                return False
    return True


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


def _validate_sat_certificate_obj(
    sat_cert: object,
    model_assignment: dict[str, bool],
) -> tuple[bool, str]:
    if not isinstance(sat_cert, dict) or not _SAT_CERT_KEYS.issubset(sat_cert.keys()):
        return False, "sat_certificate must be a dict with 'type' and 'assignment'"
    if sat_cert["type"] != "truth_assignment":
        return False, f"sat_certificate.type must be 'truth_assignment', got {sat_cert['type']!r}"
    cert_assign = sat_cert["assignment"]
    if not isinstance(cert_assign, dict) or not all(
        type(v) is bool for v in cert_assign.values()
    ):
        return False, "sat_certificate.assignment must map propositions to exact bools"
    if cert_assign != model_assignment:
        return False, "sat_certificate.assignment does not match Model"
    return True, ""


def _check_sat_cert(spec: dict, require_cert: bool) -> tuple[bool | None, str]:
    """Check stored SAT certificates (Model, true_count, sat_certificate) and UNSAT absence."""
    for field in _UNSAT_FIELDS:
        if spec.get(field) is not None:
            return False, f"SAT spec has non-null UNSAT field '{field}'"

    if spec.get("uniqueness_by") == "generator_admission":
        ok_unique, unique_reason = _check_forced_uniqueness(
            spec["propositions"], spec["clauses"]
        )
        if not ok_unique:
            return False, unique_reason

    model_assignment = spec.get("Model")
    true_count = spec.get("true_count")
    sat_cert = spec.get("sat_certificate")
    if model_assignment is None and true_count is None and sat_cert is None:
        if require_cert:
            return False, "missing required 'Model' (SAT assignment)"
        return None, "no Model provided (skipped)"

    if model_assignment is None or true_count is None or sat_cert is None:
        return (
            False,
            "partial SAT certificate: 'Model', 'true_count', and 'sat_certificate' are all required",
        )

    if isinstance(true_count, bool) or not isinstance(true_count, int) or true_count < 0:
        return False, "true_count must be an int >= 0 (bool excluded)"

    if not replay_validator(spec, {"Model": model_assignment}):
        return False, "stored Model failed replay_validator check"

    expected_tc = sum(model_assignment.values())
    if true_count != expected_tc:
        return False, f"true_count ({true_count}) != sum of Model values ({expected_tc})"

    return _validate_sat_certificate_obj(sat_cert, model_assignment)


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


def _check_unsat_cert(spec: dict, require_cert: bool) -> tuple[bool | None, str]:
    """Check stored UNSAT certificates by re-running Tarjan SCC."""
    for field in _SAT_CONTAM_FIELDS:
        if spec.get(field) is not None:
            return False, f"UNSAT spec has non-null SAT field '{field}'"

    c_var = spec.get("contradiction_var")
    c_scc = spec.get("contradiction_scc")
    u_cert = spec.get("unsat_certificate")
    u_reason = spec.get("unsat_reason")
    if c_var is None and c_scc is None and u_cert is None and u_reason is None:
        if require_cert:
            return False, "missing required 'contradiction_var'"
        return None, "no contradiction_var provided (skipped)"

    if c_var is None or c_scc is None or u_cert is None:
        return (
            False,
            "partial UNSAT certificate: 'contradiction_var', 'contradiction_scc', and 'unsat_certificate' are all required",
        )
    if u_reason is not None and u_reason != "contradiction":
        return False, f"unsat_reason must be 'contradiction', got {u_reason!r}"

    propositions = spec["propositions"]
    if not isinstance(c_var, str) or c_var not in set(propositions):
        return False, f"contradiction_var {c_var!r} not in propositions"

    ok, reason, c_scc_set = _validate_scc_strings(c_scc, "contradiction_scc")
    if not ok:
        return False, reason

    neg_var = "\u00ac" + c_var
    if c_var not in c_scc_set or neg_var not in c_scc_set:
        return False, f"contradiction_scc must contain both {c_var!r} and {neg_var!r}"

    if not isinstance(u_cert, dict) or u_cert.get("type") != "contradiction":
        return False, "unsat_certificate must be a dict with type == 'contradiction'"
    if u_cert.get("var") != c_var:
        return False, "unsat_certificate.var does not match contradiction_var"
    ok, reason, cert_scc_set = _validate_scc_strings(u_cert.get("scc"), "unsat_certificate.scc")
    if not ok:
        return False, reason
    if cert_scc_set != c_scc_set:
        return False, "unsat_certificate.scc does not match contradiction_scc"

    H = _build_implication_graph(propositions, spec["clauses"])
    actual_scc = next(
        (scc for scc in nx.strongly_connected_components(H) if c_var in scc),
        None,
    )
    if actual_scc is None or neg_var not in actual_scc:
        return False, f"contradiction_var {c_var!r} and its negation are not in the same SCC"
    if not (c_scc_set <= actual_scc):
        return False, "contradiction_scc contains literals outside the true Tarjan SCC"

    return True, ""


def _print_report(
    name: str,
    n_props: int,
    n_clauses: int,
    nx_sat: bool | None,
    bf_sat: bool | None,
    bf_conclusive: bool,
    solvers_agree: bool,
    sat_flag_agrees: bool,
    cert_results: dict,
    ok: bool,
) -> None:
    status = "PASS" if ok else "FAIL"
    print(f"\n{'=' * 60}")
    print(f"[{status}] {str(name)}")
    print(f"  n={n_props}  clauses={n_clauses}")

    print("\n  Solver results:")
    print(f"  {'Solver':<12} {'sat'}")
    print(f"  {'-' * 24}")
    nx_str = str(nx_sat) if nx_sat is not None else "INCONCLUSIVE"
    print(f"  {'NetworkX*':<12} {nx_str}")
    if bf_conclusive:
        print(f"  {'BF-truth':<12} {str(bf_sat)}")
    else:
        print(f"  {'BF-truth':<12} INCONCLUSIVE (n > {BF_CAP})")

    if not solvers_agree:
        print("\n  [FAIL] Solver disagreement on sat verdict")
    if not sat_flag_agrees:
        print("\n  [FAIL] Stored spec['sat'] disagrees with solver verdict")

    for cert_name in sorted(cert_results, key=str):
        cert_ok, cert_note = cert_results[cert_name]
        if cert_ok is True:
            cert_status = "PASS"
        elif cert_ok is False:
            cert_status = "FAIL"
        else:
            cert_status = "SKIPPED"
        print(f"\n  Certificate check ({str(cert_name)}): {cert_status}")
        if cert_note and cert_ok is not True:
            print(f"    {str(cert_note)}")


def verify(spec: dict, name: str = "spec", require_cert: bool = False) -> bool:
    """
    Run two independent solvers + certificate checks on a binary_clause_logic spec.
    Prints results to stdout. Returns True on full agreement, False otherwise.
    Raises KeyError if spec is missing required keys.
    Raises ValueError if spec violates schema or domain constraints.
    Raises RuntimeError if all engines are inconclusive (R10).
    """
    _validate_spec(spec)

    propositions = spec["propositions"]
    clauses = spec["clauses"]

    # Engine 1: NetworkX Tarjan SCC
    nx_sat = _nx_solve(spec)

    # Engine 2: BF truth-table (conclusive only when n <= BF_CAP)
    bf_result = solve_bf(spec)
    bf_verdict, _ = bf_result if bf_result is not None else (None, None)
    bf_conclusive = bf_result is not None

    if not bf_conclusive:
        logger.warning(
            "BF truth-table solver inconclusive (n=%d > BF_CAP=%d); proceeding with NetworkX consensus only",
            len(propositions),
            BF_CAP,
        )

    conclusive_sats: list[bool] = []
    if nx_sat is not None:
        conclusive_sats.append(nx_sat)
    if bf_conclusive and bf_verdict is not None:
        conclusive_sats.append(bf_verdict)

    if not conclusive_sats:
        raise RuntimeError("All verification engines inconclusive; cannot determine sat verdict")

    solvers_agree = len(set(conclusive_sats)) == 1
    verdict = nx_sat if nx_sat is not None else conclusive_sats[0]
    sat_flag_agrees = True if "sat" not in spec else (spec["sat"] is verdict)

    # Certificate checks -- dispatch on conclusive verdict
    cert_results: dict[str, tuple[bool | None, str]] = {}
    if verdict:
        cert_results["sat_cert"] = _check_sat_cert(spec, require_cert)
    else:
        cert_results["unsat_cert"] = _check_unsat_cert(spec, require_cert)

    cert_ok = (
        all(v[0] is True for v in cert_results.values())
        if require_cert
        else all(v[0] is not False for v in cert_results.values())
    )

    ok = solvers_agree and sat_flag_agrees and cert_ok

    _print_report(
        name=name,
        n_props=len(propositions),
        n_clauses=len(clauses),
        nx_sat=nx_sat,
        bf_sat=bf_verdict,
        bf_conclusive=bf_conclusive,
        solvers_agree=solvers_agree,
        sat_flag_agrees=sat_flag_agrees,
        cert_results=cert_results,
        ok=ok,
    )

    return ok
