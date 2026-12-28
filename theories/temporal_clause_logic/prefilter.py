"""
Unit-propagation prefilter for temporal_clause_logic (T3.2).

Responsibilities:
  - prefilter: validate unified temporal spec schema and catch O(|clauses|)
    unit-assertion contradictions before building the time-unrolled graph G_T.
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


def _validate_header(spec: dict) -> tuple[set[str], int] | None:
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
    return prop_set, horizon


def prefilter(spec: dict) -> bool:
    """
    Return True iff spec passes unified schema checks and unit-conflict detection.

    Runs in strictly O(|clauses|) time without expanding stepless clauses over
    range(horizon + 1). Raises KeyError if required top-level keys are absent;
    returns False on any non-dict spec or schema/domain/unit-conflict violation.
    """
    if not isinstance(spec, dict):
        return False

    for key in _REQUIRED_KEYS:
        if key not in spec:
            raise KeyError(f"prefilter: spec missing required key '{key}'")

    try:
        validate_semantics(spec)
    except ValueError:
        return False

    header = _validate_header(spec)
    if header is None:
        return False
    prop_set, horizon = header

    clauses = spec["clauses"]
    if not isinstance(clauses, list) or len(clauses) == 0:
        return False

    stepless_pols: dict[str, set[bool]] = {}
    stepped_pols: dict[tuple[str, int], set[bool]] = {}
    any_step_pols: dict[str, set[bool]] = {}

    for clause in clauses:
        if not _valid_clause(clause, prop_set, horizon):
            return False
        if clause["type"] != "assertion":
            continue
        lit = clause["lit"]
        var = lit["var"]
        negated = lit["negated"]
        if "step" not in lit:
            pols = stepless_pols.setdefault(var, set())
            pols.add(negated)
            if len(pols) > 1 or (not negated) in any_step_pols.get(var, ()):
                return False
            continue
        step = lit["step"]
        spols = stepped_pols.setdefault((var, step), set())
        spols.add(negated)
        if len(spols) > 1 or (not negated) in stepless_pols.get(var, ()):
            return False
        any_step_pols.setdefault(var, set()).add(negated)

    return True
