"""
Pure-Python replay witness validator for temporal_clause_logic (T3.2).

Zero NetworkX or external solver dependencies. Validates both the spec schema
and the time-indexed assignment model in O(n * (horizon + 1) + m_eff) time.
"""

from __future__ import annotations

from theories.temporal_clause_logic.valid_state import MAX_HORIZON, validate_semantics

_REQUIRED_KEYS = ("propositions", "clauses", "horizon")
_LITERAL_REQUIRED_KEYS = frozenset({"var", "negated"})
_LITERAL_ALLOWED_KEYS = frozenset({"var", "negated", "step"})
_IMPLICATION_KEYS = frozenset({"type", "ante", "cons"})
_DISJUNCTION_KEYS = frozenset({"type", "literals"})
_ASSERTION_KEYS = frozenset({"type", "lit"})


def _valid_literal(lit: object, prop_set: set[str], horizon: int) -> bool:
    if not isinstance(lit, dict):
        return False
    keys = lit.keys()
    if not (_LITERAL_REQUIRED_KEYS <= keys <= _LITERAL_ALLOWED_KEYS):
        return False
    var = lit["var"]
    if not isinstance(var, str) or len(var) == 0:
        return False
    try:
        in_props = var in prop_set
    except TypeError:
        return False
    if not in_props:
        return False
    if not isinstance(lit["negated"], bool):
        return False
    if "step" in lit:
        step = lit["step"]
        if isinstance(step, bool) or not isinstance(step, int):
            return False
        if step < 0 or step > horizon:
            return False
    return True


def _valid_clause(clause: object, prop_set: set[str], horizon: int) -> bool:
    if not isinstance(clause, dict) or "type" not in clause:
        return False
    ctype = clause["type"]
    if not isinstance(ctype, str):
        return False
    keys = clause.keys()
    if ctype == "implication":
        if keys != _IMPLICATION_KEYS:
            return False
        ante = clause["ante"]
        cons = clause["cons"]
        if not (_valid_literal(ante, prop_set, horizon) and _valid_literal(cons, prop_set, horizon)):
            return False
        return ("step" in ante) == ("step" in cons)
    if ctype == "disjunction":
        if keys != _DISJUNCTION_KEYS:
            return False
        lits = clause["literals"]
        if not isinstance(lits, (list, tuple)) or len(lits) != 2:
            return False
        if not (_valid_literal(lits[0], prop_set, horizon) and _valid_literal(lits[1], prop_set, horizon)):
            return False
        return ("step" in lits[0]) == ("step" in lits[1])
    if ctype == "assertion":
        if keys != _ASSERTION_KEYS:
            return False
        return _valid_literal(clause["lit"], prop_set, horizon)
    return False


def _extract_valid_spec(spec: object) -> tuple[set[str], int, list[dict]] | None:
    if not isinstance(spec, dict):
        return None
    for key in _REQUIRED_KEYS:
        if key not in spec:
            return None
    horizon = spec["horizon"]
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1 or horizon > MAX_HORIZON:
        return None
    propositions = spec["propositions"]
    if not isinstance(propositions, list) or len(propositions) == 0:
        return None
    for p in propositions:
        if not isinstance(p, str) or len(p) == 0:
            return None
    try:
        prop_set = set(propositions)
    except TypeError:
        return None
    if len(prop_set) != len(propositions):
        return None
    clauses = spec["clauses"]
    if not isinstance(clauses, list) or len(clauses) == 0:
        return None
    for clause in clauses:
        if not _valid_clause(clause, prop_set, horizon):
            return None
    return prop_set, horizon, clauses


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
        ante = clause["ante"]
        cons = clause["cons"]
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


def replay_validator(spec: dict, model: dict) -> bool:
    """
    Validate that model satisfies all expanded temporal clauses of spec.

    Raises ValueError if optional spec['semantics'] is invalid; returns False on
    any other malformed spec, malformed model, non-strict-bool assignment element,
    or violated clause.
    """
    if not isinstance(spec, dict):
        return False
    validate_semantics(spec)
    parsed = _extract_valid_spec(spec)
    if parsed is None:
        return False
    prop_set, horizon, clauses = parsed

    if not isinstance(model, dict) or "Model" not in model:
        return False
    assignment = model["Model"]
    if not isinstance(assignment, dict):
        return False
    if set(assignment.keys()) != prop_set:
        return False

    expected_len = horizon + 1
    for vals in assignment.values():
        if not isinstance(vals, list) or len(vals) != expected_len:
            return False
        if not all(type(v) is bool for v in vals):
            return False

    for clause in clauses:
        if not _clause_satisfied(clause, horizon, assignment):
            return False

    return True
