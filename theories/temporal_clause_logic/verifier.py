"""
Pattern 1 - Multi-Solver Consensus for temporal_clause_logic (T3.2).
Called by tools/verify_puzzle.py via theories/registry.THEORY_REGISTRY.

Two independent engines cross-check the sat verdict:
  1. NetworkX Tarjan SCC (primary) - always conclusive
  2. BF-enum (solver_bf.solve_bf)   - exhaustive truth-table up to BF_CAP=16

Certificate checks validate modality-gated SAT (Model + sat_certificate) and
UNSAT (contradiction_var, contradiction_step, contradiction_scc, unsat_reason,
unsat_certificate) proofs without cross-modality contamination.
"""

from __future__ import annotations

import logging

import networkx as nx

from theories.temporal_clause_logic.replay_validator import replay_validator
from theories.temporal_clause_logic.solver_bf import BF_CAP, solve_bf
from theories.temporal_clause_logic.valid_state import MAX_HORIZON, validate_semantics

logger = logging.getLogger(__name__)

_REQUIRED_KEYS = ("propositions", "clauses", "horizon")
_LITERAL_REQUIRED_KEYS = frozenset({"var", "negated"})
_LITERAL_ALLOWED_KEYS = frozenset({"var", "negated", "step"})
_IMPLICATION_KEYS = frozenset({"type", "ante", "cons"})
_DISJUNCTION_KEYS = frozenset({"type", "literals"})
_ASSERTION_KEYS = frozenset({"type", "lit"})

_SAT_CERT_KEYS = frozenset({"type", "assignment"})
_UNSAT_CERT_KEYS = frozenset({"type", "var", "step", "scc", "proof"})
_SCC_LIT_KEYS = frozenset({"var", "step", "negated"})
_UNSAT_FIELDS = (
    "contradiction_var",
    "contradiction_step",
    "contradiction_scc",
    "unsat_reason",
    "unsat_certificate",
)
_SAT_CONTAM_FIELDS = ("Model", "true_count", "sat_certificate", "uniqueness_by")


def _validate_literal(lit: object, prop_set: set[str], horizon: int, label: str) -> None:
    if not isinstance(lit, dict):
        raise ValueError(f"verifier: {label} must be a dict, got {type(lit).__name__}")
    keys = lit.keys()
    if not (_LITERAL_REQUIRED_KEYS <= keys):
        raise ValueError(f"verifier: {label} missing 'var' or 'negated'")
    extra = keys - _LITERAL_ALLOWED_KEYS
    if extra:
        raise ValueError(f"verifier: {label} has unknown keys {sorted(extra, key=str)}")
    var = lit["var"]
    if not isinstance(var, str) or len(var) == 0:
        raise ValueError(f"verifier: {label} 'var' must be a non-empty str")
    try:
        in_props = var in prop_set
    except TypeError as e:
        raise ValueError(f"verifier: {label} 'var' is unhashable: {e}") from e
    if not in_props:
        raise ValueError(f"verifier: {label} var {var!r} not in propositions")
    if not isinstance(lit["negated"], bool):
        raise ValueError(f"verifier: {label} 'negated' must be a bool")
    if "step" in lit:
        step = lit["step"]
        if isinstance(step, bool) or not isinstance(step, int):
            raise ValueError(f"verifier: {label} 'step' must be an int (not bool/None)")
        if step < 0 or step > horizon:
            raise ValueError(f"verifier: {label} 'step' {step} out of range 0..{horizon}")


def _validate_clause(clause: object, idx: int, prop_set: set[str], horizon: int) -> None:
    if not isinstance(clause, dict):
        raise ValueError(f"verifier: clause[{idx}] must be a dict")
    if "type" not in clause:
        raise ValueError(f"verifier: clause[{idx}] missing required 'type'")
    ctype = clause["type"]
    if not isinstance(ctype, str):
        raise ValueError(f"verifier: clause[{idx}] 'type' must be a str")
    keys = clause.keys()

    if ctype == "implication":
        if keys != _IMPLICATION_KEYS:
            raise ValueError(
                f"verifier: clause[{idx}] implication must have exact keys {sorted(_IMPLICATION_KEYS)}"
            )
        ante, cons = clause["ante"], clause["cons"]
        _validate_literal(ante, prop_set, horizon, f"clause[{idx}].ante")
        _validate_literal(cons, prop_set, horizon, f"clause[{idx}].cons")
        if ("step" in ante) != ("step" in cons):
            raise ValueError(
                f"verifier: clause[{idx}] implication mixes stepped and stepless literals"
            )
        return

    if ctype == "disjunction":
        if keys != _DISJUNCTION_KEYS:
            raise ValueError(
                f"verifier: clause[{idx}] disjunction must have exact keys {sorted(_DISJUNCTION_KEYS)}"
            )
        lits = clause["literals"]
        if not isinstance(lits, (list, tuple)) or len(lits) != 2:
            raise ValueError(
                f"verifier: clause[{idx}] disjunction 'literals' must have length 2"
            )
        _validate_literal(lits[0], prop_set, horizon, f"clause[{idx}].literals[0]")
        _validate_literal(lits[1], prop_set, horizon, f"clause[{idx}].literals[1]")
        if ("step" in lits[0]) != ("step" in lits[1]):
            raise ValueError(
                f"verifier: clause[{idx}] disjunction mixes stepped and stepless literals"
            )
        return

    if ctype == "assertion":
        if keys != _ASSERTION_KEYS:
            raise ValueError(
                f"verifier: clause[{idx}] assertion must have exact keys {sorted(_ASSERTION_KEYS)}"
            )
        _validate_literal(clause["lit"], prop_set, horizon, f"clause[{idx}].lit")
        return

    raise ValueError(f"verifier: clause[{idx}] unknown type {ctype!r}")


def _validate_spec(spec: dict) -> None:
    if not isinstance(spec, dict):
        raise ValueError(f"verifier: spec must be a dict, got {type(spec).__name__}")
    for key in _REQUIRED_KEYS:
        if key not in spec:
            raise KeyError(f"verifier: spec missing required key '{key}'")
    validate_semantics(spec)

    if "sat" in spec and not isinstance(spec["sat"], bool):
        raise ValueError(f"verifier: 'sat' must be a bool, got {spec['sat']!r}")

    horizon = spec["horizon"]
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1 or horizon > MAX_HORIZON:
        raise ValueError(
            f"verifier: 'horizon' must be an int in 1..{MAX_HORIZON} (bool excluded)"
        )

    propositions = spec["propositions"]
    if not isinstance(propositions, list) or len(propositions) == 0:
        raise ValueError("verifier: 'propositions' must be a non-empty list")
    for p in propositions:
        if not isinstance(p, str) or len(p) == 0:
            raise ValueError("verifier: every proposition must be a non-empty str")
    try:
        prop_set = set(propositions)
    except TypeError as e:
        raise ValueError(f"verifier: 'propositions' contains unhashable element: {e}") from e
    if len(prop_set) != len(propositions):
        raise ValueError("verifier: 'propositions' contains duplicates")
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
        raise ValueError("verifier: 'clauses' must be a non-empty list")
    for idx, clause in enumerate(clauses):
        _validate_clause(clause, idx, prop_set, horizon)


def _neg_node(node: tuple[str, int, bool]) -> tuple[str, int, bool]:
    return (node[0], node[1], not node[2])


def _build_implication_graph(
    propositions: list[str],
    clauses: list[dict],
    horizon: int,
) -> nx.DiGraph:
    G_T = nx.DiGraph()
    for p in propositions:
        for t in range(horizon + 1):
            G_T.add_node((p, t, False))
            G_T.add_node((p, t, True))

    for clause in clauses:
        ctype = clause["type"]
        if ctype == "implication":
            ante, cons = clause["ante"], clause["cons"]
            steps = (ante["step"],) if "step" in ante else range(horizon + 1)
            for t in steps:
                t_c = cons["step"] if "step" in cons else t
                u = (ante["var"], t, ante["negated"])
                v = (cons["var"], t_c, cons["negated"])
                G_T.add_edge(u, v)
                G_T.add_edge(_neg_node(v), _neg_node(u))
        elif ctype == "disjunction":
            l0, l1 = clause["literals"]
            steps = (l0["step"],) if "step" in l0 else range(horizon + 1)
            for t in steps:
                t1 = l1["step"] if "step" in l1 else t
                u = (l0["var"], t, l0["negated"])
                v = (l1["var"], t1, l1["negated"])
                G_T.add_edge(_neg_node(u), v)
                G_T.add_edge(_neg_node(v), u)
        elif ctype == "assertion":
            lit = clause["lit"]
            steps = (lit["step"],) if "step" in lit else range(horizon + 1)
            for t in steps:
                u = (lit["var"], t, lit["negated"])
                G_T.add_edge(_neg_node(u), u)
        else:
            raise ValueError(f"verifier: unknown clause type {ctype!r}")

    return G_T


def _nx_solve(spec: dict) -> bool | None:
    propositions: list[str] = spec["propositions"]
    horizon: int = spec["horizon"]
    G_T = _build_implication_graph(propositions, spec["clauses"], horizon)
    node_to_scc: dict[tuple[str, int, bool], int] = {}
    for scc_id, scc in enumerate(nx.strongly_connected_components(G_T)):
        if len(scc) < 2:
            continue
        for node in scc:
            node_to_scc[node] = scc_id
    for node, scc_id in node_to_scc.items():
        if node[2] is False and node_to_scc.get((node[0], node[1], True)) == scc_id:
            return False
    return True


def _check_strict_assignment(
    assignment: object,
    prop_set: set[str],
    horizon: int,
) -> tuple[bool, str]:
    if not isinstance(assignment, dict):
        return False, "sat_certificate.assignment must be a dict"
    if set(assignment.keys()) != prop_set:
        return False, "sat_certificate.assignment keys do not match propositions"
    expected_len = horizon + 1
    for p, vals in assignment.items():
        if not isinstance(vals, list) or len(vals) != expected_len:
            return False, f"sat_certificate.assignment[{p!r}] has wrong length"
        if not all(type(v) is bool for v in vals):
            return False, f"sat_certificate.assignment[{p!r}] contains non-bool element"
    return True, ""


def _check_forced_uniqueness(
    propositions: list[str],
    clauses: list[dict],
    horizon: int,
) -> tuple[bool, str]:
    G_T = _build_implication_graph(propositions, clauses, horizon)
    unforced: list[tuple[str, int]] = []
    for var in propositions:
        for step in range(horizon + 1):
            forced_true = nx.has_path(G_T, (var, step, True), (var, step, False))
            forced_false = nx.has_path(G_T, (var, step, False), (var, step, True))
            if forced_true == forced_false:
                unforced.append((var, step))
    if unforced:
        return (
            False,
            f"uniqueness_by='generator_admission' violated: unforced (var, step) pair(s) {sorted(unforced)}",
        )
    return True, ""


def _validate_sat_certificate_obj(
    sat_cert: object,
    model_val: dict[str, list[bool]],
    prop_set: set[str],
    horizon: int,
) -> tuple[bool, str]:
    if not isinstance(sat_cert, dict) or sat_cert.keys() != _SAT_CERT_KEYS:
        return False, "sat_certificate must be a dict with exact keys {'type', 'assignment'}"
    if sat_cert["type"] != "truth_assignment":
        return False, f"sat_certificate.type must be 'truth_assignment', got {sat_cert['type']!r}"

    ok, reason = _check_strict_assignment(sat_cert["assignment"], prop_set, horizon)
    if not ok:
        return False, reason
    if sat_cert["assignment"] != model_val:
        return False, "sat_certificate.assignment does not match Model"
    return True, ""


def _check_sat_cert(
    spec: dict,
    prop_set: set[str],
    horizon: int,
    require_cert: bool,
) -> tuple[bool | None, str]:
    for field in _UNSAT_FIELDS:
        if spec.get(field) is not None:
            return False, f"SAT spec has non-null UNSAT field '{field}'"

    if spec.get("uniqueness_by") == "generator_admission":
        ok_unique, unique_reason = _check_forced_uniqueness(
            spec["propositions"], spec["clauses"], horizon
        )
        if not ok_unique:
            return False, unique_reason

    model_val = spec.get("Model")
    true_count = spec.get("true_count")
    sat_cert = spec.get("sat_certificate")
    if model_val is None and sat_cert is None and true_count is None:
        if require_cert:
            return (
                False,
                "missing required SAT certificate fields ('Model', 'true_count', 'sat_certificate')",
            )
        return None, "no SAT certificate provided (skipped)"

    if model_val is None or true_count is None or sat_cert is None:
        return (
            False,
            "partial SAT certificate: 'Model', 'true_count', and 'sat_certificate' are all required",
        )

    if isinstance(true_count, bool) or not isinstance(true_count, int) or true_count < 0:
        return False, "true_count must be an int >= 0 (bool excluded)"

    if not replay_validator(spec, {"Model": model_val}):
        return False, "stored Model failed replay_validator check"

    expected_tc = sum(sum(vals) for vals in model_val.values())
    if true_count != expected_tc:
        return (
            False,
            f"true_count ({true_count}) does not match sum of Model values ({expected_tc})",
        )

    return _validate_sat_certificate_obj(sat_cert, model_val, prop_set, horizon)


def _parse_scc_list(
    raw_scc: object,
    prop_set: set[str],
    horizon: int,
    label: str,
) -> tuple[bool, str, set[tuple[str, int, bool]]]:
    if not isinstance(raw_scc, list):
        return False, f"{label} must be a list", set()
    triples: set[tuple[str, int, bool]] = set()
    for idx, item in enumerate(raw_scc):
        if not isinstance(item, dict) or item.keys() != _SCC_LIT_KEYS:
            return False, f"{label}[{idx}] must have exact keys {sorted(_SCC_LIT_KEYS)}", set()
        var = item["var"]
        if not isinstance(var, str) or len(var) == 0:
            return False, f"{label}[{idx}].var must be a non-empty str", set()
        try:
            in_props = var in prop_set
        except TypeError:
            return False, f"{label}[{idx}].var is unhashable", set()
        if not in_props:
            return False, f"{label}[{idx}].var {var!r} not in propositions", set()
        step = item["step"]
        if isinstance(step, bool) or not isinstance(step, int) or step < 0 or step > horizon:
            return False, f"{label}[{idx}].step must be an int in 0..{horizon}", set()
        negated = item["negated"]
        if not isinstance(negated, bool):
            return False, f"{label}[{idx}].negated must be a bool", set()
        triples.add((var, step, negated))

    if len(triples) != len(raw_scc):
        return False, f"{label} contains duplicate entries", set()
    return True, "", triples


def _validate_contradiction_target(
    spec: dict,
    prop_set: set[str],
    horizon: int,
) -> tuple[bool, str, str, int]:
    c_var = spec["contradiction_var"]
    if not isinstance(c_var, str) or len(c_var) == 0:
        return False, "contradiction_var must be a non-empty str", "", -1
    try:
        var_known = c_var in prop_set
    except TypeError:
        return False, "contradiction_var is unhashable", "", -1
    if not var_known:
        return False, f"contradiction_var {c_var!r} not in propositions", "", -1

    c_step = spec["contradiction_step"]
    if isinstance(c_step, bool) or not isinstance(c_step, int) or c_step < 0 or c_step > horizon:
        return False, f"contradiction_step must be an int in 0..{horizon}", "", -1

    if spec["unsat_reason"] != "contradiction":
        return False, f"unsat_reason must be 'contradiction', got {spec['unsat_reason']!r}", "", -1

    return True, "", c_var, c_step


def _validate_unsat_cert_obj(
    u_cert: object,
    c_var: str,
    c_step: int,
    expected_scc: set[tuple[str, int, bool]],
    prop_set: set[str],
    horizon: int,
) -> tuple[bool, str]:
    if not isinstance(u_cert, dict) or u_cert.keys() != _UNSAT_CERT_KEYS:
        return False, "unsat_certificate must have exact keys {'type', 'var', 'step', 'scc', 'proof'}"
    if u_cert["type"] != "contradiction":
        return False, f"unsat_certificate.type must be 'contradiction', got {u_cert['type']!r}"
    if u_cert["var"] != c_var:
        return False, "unsat_certificate.var does not match contradiction_var"
    u_step = u_cert["step"]
    if isinstance(u_step, bool) or not isinstance(u_step, int) or u_step != c_step:
        return False, "unsat_certificate.step does not match contradiction_step"
    proof = u_cert["proof"]
    if not isinstance(proof, str) or len(proof) == 0:
        return False, "unsat_certificate.proof must be a non-empty str"

    ok, reason, cert_scc_set = _parse_scc_list(
        u_cert["scc"], prop_set, horizon, "unsat_certificate.scc"
    )
    if not ok:
        return False, reason
    if cert_scc_set != expected_scc:
        return False, "unsat_certificate.scc does not match maximal Tarjan SCC"
    return True, ""


def _check_unsat_cert(
    spec: dict,
    prop_set: set[str],
    horizon: int,
    require_cert: bool,
) -> tuple[bool | None, str]:
    for field in _SAT_CONTAM_FIELDS:
        if spec.get(field) is not None:
            return False, f"UNSAT spec has non-null SAT field '{field}'"

    present = [spec.get(field) is not None for field in _UNSAT_FIELDS]
    if not any(present):
        if require_cert:
            return False, "missing required UNSAT certificate fields"
        return None, "no UNSAT certificate provided (skipped)"
    if not all(present):
        return False, "partial UNSAT certificate: missing required UNSAT field(s)"

    ok, reason, c_var, c_step = _validate_contradiction_target(spec, prop_set, horizon)
    if not ok:
        return False, reason

    G_T = _build_implication_graph(spec["propositions"], spec["clauses"], horizon)
    pos_node = (c_var, c_step, False)
    neg_node = (c_var, c_step, True)
    expected_scc: set[tuple[str, int, bool]] | None = None
    for scc in nx.strongly_connected_components(G_T):
        if pos_node in scc and neg_node in scc:
            expected_scc = set(scc)
            break
    if expected_scc is None:
        return False, f"({c_var!r}, {c_step}) and its negation do not share an SCC"

    ok, reason, c_scc_set = _parse_scc_list(
        spec["contradiction_scc"], prop_set, horizon, "contradiction_scc"
    )
    if not ok:
        return False, reason
    if c_scc_set != expected_scc:
        return False, "contradiction_scc does not match maximal Tarjan SCC"

    return _validate_unsat_cert_obj(
        spec["unsat_certificate"], c_var, c_step, expected_scc, prop_set, horizon
    )


def _print_report(
    name: str,
    n_props: int,
    horizon: int,
    n_clauses: int,
    nx_sat: bool | None,
    bf_sat: bool | None,
    bf_conclusive: bool,
    solvers_agree: bool,
    sat_flag_agrees: bool,
    cert_results: dict[str, tuple[bool | None, str]],
    ok: bool,
) -> None:
    status = "PASS" if ok else "FAIL"
    print(f"\n{'=' * 60}")
    print(f"[{status}] {str(name)}")
    print(f"  n={n_props}  horizon={horizon}  clauses={n_clauses}")

    print("\n  Solver results:")
    print(f"  {'Solver':<12} {'sat'}")
    print(f"  {'-' * 24}")
    nx_str = str(nx_sat) if nx_sat is not None else "INCONCLUSIVE"
    print(f"  {'NetworkX*':<12} {nx_str}")
    if bf_conclusive:
        print(f"  {'BF-truth':<12} {str(bf_sat)}")
    else:
        print(f"  {'BF-truth':<12} INCONCLUSIVE (n*(T+1) > {BF_CAP})")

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
    Run two independent solvers + modality-gated certificate checks on a spec.

    Returns True on full consensus and passing checks, False otherwise.
    Raises KeyError on missing required top-level keys, ValueError on schema/domain
    violations, and RuntimeError if all engines are inconclusive (R10).
    """
    _validate_spec(spec)

    propositions: list[str] = spec["propositions"]
    prop_set = set(propositions)
    horizon: int = spec["horizon"]
    clauses: list[dict] = spec["clauses"]

    nx_sat = _nx_solve(spec)

    bf_result = solve_bf(spec)
    bf_verdict, _ = bf_result if bf_result is not None else (None, None)
    bf_conclusive = bf_result is not None
    if not bf_conclusive:
        logger.warning(
            "BF truth-table solver inconclusive (n*(horizon+1)=%d > BF_CAP=%d); "
            "proceeding with NetworkX consensus only",
            len(propositions) * (horizon + 1),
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

    cert_results: dict[str, tuple[bool | None, str]] = {}
    if verdict:
        cert_results["sat_cert"] = _check_sat_cert(spec, prop_set, horizon, require_cert)
    else:
        cert_results["unsat_cert"] = _check_unsat_cert(spec, prop_set, horizon, require_cert)

    cert_ok = (
        all(v[0] is True for v in cert_results.values())
        if require_cert
        else all(v[0] is not False for v in cert_results.values())
    )

    ok = solvers_agree and sat_flag_agrees and cert_ok

    _print_report(
        name=name,
        n_props=len(propositions),
        horizon=horizon,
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
