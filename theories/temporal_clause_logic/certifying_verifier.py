"""
Pattern 2 - Standalone O(|L_T| + |A_T|) Certifying Verifier for temporal_clause_logic (T3.2).

Pure Python + NetworkX only. Does NOT import spec_models.py or solver.py.
Never raises on any input (P5); returns (True, "") on pass or (False, reason) on failure.
"""

from __future__ import annotations

import networkx as nx

from theories.temporal_clause_logic.valid_state import MAX_HORIZON, validate_semantics

_REQUIRED_KEYS = ("propositions", "clauses", "horizon", "sat")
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


def _valid_literal(
    lit: object,
    prop_set: set[str],
    horizon: int,
    label: str,
) -> tuple[bool, str]:
    if not isinstance(lit, dict):
        return False, f"{label} must be a dict, got {type(lit).__name__}"
    keys = lit.keys()
    if not (_LITERAL_REQUIRED_KEYS <= keys):
        return False, f"{label} missing 'var' or 'negated'"
    extra = keys - _LITERAL_ALLOWED_KEYS
    if extra:
        return False, f"{label} has unknown keys {sorted(extra, key=str)}"
    var = lit["var"]
    if not isinstance(var, str) or len(var) == 0:
        return False, f"{label} 'var' must be a non-empty str"
    try:
        in_props = var in prop_set
    except TypeError:
        return False, f"{label} 'var' is unhashable"
    if not in_props:
        return False, f"{label} var {var!r} not in propositions"
    if not isinstance(lit["negated"], bool):
        return False, f"{label} 'negated' must be a bool"
    if "step" in lit:
        step = lit["step"]
        if isinstance(step, bool) or not isinstance(step, int):
            return False, f"{label} 'step' must be an int (not bool/None)"
        if step < 0 or step > horizon:
            return False, f"{label} 'step' {step} out of range 0..{horizon}"
    return True, ""


def _valid_clause(
    clause: object,
    idx: int,
    prop_set: set[str],
    horizon: int,
) -> tuple[bool, str]:
    if not isinstance(clause, dict):
        return False, f"clause[{idx}] must be a dict"
    if "type" not in clause:
        return False, f"clause[{idx}] missing required 'type'"
    ctype = clause["type"]
    if not isinstance(ctype, str):
        return False, f"clause[{idx}] 'type' must be a str"
    keys = clause.keys()

    if ctype == "implication":
        if keys != _IMPLICATION_KEYS:
            return False, f"clause[{idx}] implication must have exact keys {sorted(_IMPLICATION_KEYS)}"
        ante, cons = clause["ante"], clause["cons"]
        for field_name, lit in (("ante", ante), ("cons", cons)):
            ok, reason = _valid_literal(lit, prop_set, horizon, f"clause[{idx}].{field_name}")
            if not ok:
                return False, reason
        if ("step" in ante) != ("step" in cons):
            return False, f"clause[{idx}] implication mixes stepped and stepless literals"
        return True, ""

    if ctype == "disjunction":
        if keys != _DISJUNCTION_KEYS:
            return False, f"clause[{idx}] disjunction must have exact keys {sorted(_DISJUNCTION_KEYS)}"
        lits = clause["literals"]
        if not isinstance(lits, (list, tuple)) or len(lits) != 2:
            return False, f"clause[{idx}] disjunction 'literals' must have length 2"
        for j in (0, 1):
            ok, reason = _valid_literal(lits[j], prop_set, horizon, f"clause[{idx}].literals[{j}]")
            if not ok:
                return False, reason
        if ("step" in lits[0]) != ("step" in lits[1]):
            return False, f"clause[{idx}] disjunction mixes stepped and stepless literals"
        return True, ""

    if ctype == "assertion":
        if keys != _ASSERTION_KEYS:
            return False, f"clause[{idx}] assertion must have exact keys {sorted(_ASSERTION_KEYS)}"
        return _valid_literal(clause["lit"], prop_set, horizon, f"clause[{idx}].lit")

    return False, f"clause[{idx}] unknown type {ctype!r}"


def _eval_lit(lit: dict, step: int, assignment: dict[str, list[bool]]) -> bool:
    return assignment[lit["var"]][step] != lit["negated"]


def _clause_satisfied(clause: dict, horizon: int, assignment: dict[str, list[bool]]) -> bool:
    ctype = clause["type"]
    if ctype == "assertion":
        lit = clause["lit"]
        if "step" in lit:
            return _eval_lit(lit, lit["step"], assignment)
        return all(_eval_lit(lit, t, assignment) for t in range(horizon + 1))
    if ctype == "implication":
        ante, cons = clause["ante"], clause["cons"]
        if "step" in ante:
            return (not _eval_lit(ante, ante["step"], assignment)) or _eval_lit(
                cons, cons["step"], assignment
            )
        return all(
            (not _eval_lit(ante, t, assignment)) or _eval_lit(cons, t, assignment)
            for t in range(horizon + 1)
        )
    if ctype == "disjunction":
        l0, l1 = clause["literals"]
        if "step" in l0:
            return _eval_lit(l0, l0["step"], assignment) or _eval_lit(l1, l1["step"], assignment)
        return all(
            _eval_lit(l0, t, assignment) or _eval_lit(l1, t, assignment)
            for t in range(horizon + 1)
        )
    raise ValueError(f"unknown clause type {ctype!r}")


def _check_assignment_shape(
    obj: object,
    prop_set: set[str],
    horizon: int,
    label: str,
) -> tuple[bool, str]:
    if not isinstance(obj, dict):
        return False, f"{label} must be a dict"
    if set(obj.keys()) != prop_set:
        return False, f"{label} keys do not match propositions"
    expected_len = horizon + 1
    for p, vals in obj.items():
        if not isinstance(vals, list) or len(vals) != expected_len:
            return False, f"{label}[{p!r}] must be a list of length {expected_len}"
        if not all(type(v) is bool for v in vals):
            return False, f"{label}[{p!r}] contains non-bool element"
    return True, ""


def _validate_sat_certificate_obj(
    sat_cert: object,
    model_val: dict[str, list[bool]],
    prop_set: set[str],
    horizon: int,
) -> tuple[bool, str]:
    if not isinstance(sat_cert, dict) or sat_cert.keys() != _SAT_CERT_KEYS:
        return False, "sat_certificate must have exact keys {'type', 'assignment'}"
    if sat_cert["type"] != "truth_assignment":
        return False, f"sat_certificate.type must be 'truth_assignment', got {sat_cert['type']!r}"

    ok, reason = _check_assignment_shape(
        sat_cert["assignment"], prop_set, horizon, "sat_certificate.assignment"
    )
    if not ok:
        return False, reason
    if sat_cert["assignment"] != model_val:
        return False, "sat_certificate.assignment does not match Model"
    return True, ""


def _verify_sat(
    spec: dict,
    propositions: list[str],
    prop_set: set[str],
    horizon: int,
    clauses: list[dict],
) -> tuple[bool, str]:
    for field in _UNSAT_FIELDS:
        if spec.get(field) is not None:
            return False, f"SAT spec has non-null UNSAT field '{field}'"

    model_val = spec.get("Model")
    if model_val is None:
        return False, "SAT spec missing required 'Model'"
    true_count = spec.get("true_count")
    if true_count is None:
        return False, "SAT spec missing required 'true_count'"
    if isinstance(true_count, bool) or not isinstance(true_count, int) or true_count < 0:
        return False, "true_count must be an int >= 0 (bool excluded)"
    sat_cert = spec.get("sat_certificate")
    if sat_cert is None:
        return False, "SAT spec missing required 'sat_certificate'"

    ok, reason = _check_assignment_shape(model_val, prop_set, horizon, "Model")
    if not ok:
        return False, reason

    expected_tc = sum(sum(vals) for vals in model_val.values())
    if true_count != expected_tc:
        return (
            False,
            f"true_count ({true_count}) does not match sum of Model values ({expected_tc})",
        )

    ok, reason = _validate_sat_certificate_obj(sat_cert, model_val, prop_set, horizon)
    if not ok:
        return False, reason

    for idx, clause in enumerate(clauses):
        if not _clause_satisfied(clause, horizon, model_val):
            return False, f"Model violates clause[{idx}]"

    if spec.get("uniqueness_by") == "generator_admission":
        ok, reason = _check_forced_uniqueness(propositions, clauses, horizon)
        if not ok:
            return False, reason

    return True, ""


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
            raise ValueError(f"unknown clause type {ctype!r}")

    return G_T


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


def _verify_unsat(
    spec: dict,
    propositions: list[str],
    prop_set: set[str],
    horizon: int,
    clauses: list[dict],
) -> tuple[bool, str]:
    for field in _SAT_CONTAM_FIELDS:
        if spec.get(field) is not None:
            return False, f"UNSAT spec has non-null SAT field '{field}'"

    for field in _UNSAT_FIELDS:
        if spec.get(field) is None:
            return False, f"UNSAT spec missing required '{field}'"

    ok, reason, c_var, c_step = _validate_contradiction_target(spec, prop_set, horizon)
    if not ok:
        return False, reason

    G_T = _build_implication_graph(propositions, clauses, horizon)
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


def _valid_optional_fields(spec: dict, n_props: int) -> tuple[bool, str]:
    try:
        validate_semantics(spec)
    except ValueError as err:
        return False, str(err)
    if "n" in spec and spec["n"] is not None:
        n_val = spec["n"]
        if isinstance(n_val, bool) or not isinstance(n_val, int) or n_val < 1:
            return False, f"'n' must be an int >= 1 (bool excluded), got {n_val!r}"
        if n_val != n_props:
            return False, f"metadata 'n' ({n_val}) does not match len(propositions) ({n_props})"
    return True, ""


def verify_candidate(spec: dict) -> tuple[bool, str]:
    """
    Validate a pre-certified temporal_clause_logic spec dict in O(|L_T| + |A_T|).

    Returns (True, "") on pass or (False, reason) on any failure.
    Never raises on any input (P5).
    """
    if not isinstance(spec, dict):
        return False, f"spec must be a dict, got {type(spec).__name__}"

    for key in _REQUIRED_KEYS:
        if key not in spec:
            return False, f"spec missing required key '{key}'"

    sat = spec["sat"]
    if not isinstance(sat, bool):
        return False, f"'sat' must be a bool, got {sat!r}"

    horizon = spec["horizon"]
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1 or horizon > MAX_HORIZON:
        return False, f"'horizon' must be an int in 1..{MAX_HORIZON} (bool excluded)"

    propositions = spec["propositions"]
    if not isinstance(propositions, list) or len(propositions) == 0:
        return False, "'propositions' must be a non-empty list"
    for p in propositions:
        if not isinstance(p, str) or len(p) == 0:
            return False, "every proposition must be a non-empty str"
    try:
        prop_set = set(propositions)
    except TypeError as e:
        return False, f"'propositions' contains unhashable element: {e}"
    if len(prop_set) != len(propositions):
        return False, "'propositions' contains duplicate entries"

    opt_ok, opt_reason = _valid_optional_fields(spec, len(propositions))
    if not opt_ok:
        return False, opt_reason

    clauses = spec["clauses"]
    if not isinstance(clauses, list) or len(clauses) == 0:
        return False, "'clauses' must be a non-empty list"
    for idx, clause in enumerate(clauses):
        ok, reason = _valid_clause(clause, idx, prop_set, horizon)
        if not ok:
            return False, reason

    if sat is True:
        return _verify_sat(spec, propositions, prop_set, horizon, clauses)
    return _verify_unsat(spec, propositions, prop_set, horizon, clauses)
