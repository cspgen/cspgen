"""
Independent brute-force truth-table solver for temporal_clause_logic (T3.2).

Enumerates all 2^(n * (horizon + 1)) assignments when n * (horizon + 1) <= BF_CAP.
No TheoryBase subclass defined or imported here.
"""

from __future__ import annotations

from theories.temporal_clause_logic.valid_state import MAX_HORIZON, validate_semantics

BF_CAP = 16  # 2^16 = 65536 assignments; above this, returns None (inconclusive)

_REQUIRED_KEYS = ("propositions", "clauses", "horizon")
_LITERAL_REQUIRED_KEYS = frozenset({"var", "negated"})
_LITERAL_ALLOWED_KEYS = frozenset({"var", "negated", "step"})
_IMPLICATION_KEYS = frozenset({"type", "ante", "cons"})
_DISJUNCTION_KEYS = frozenset({"type", "literals"})
_ASSERTION_KEYS = frozenset({"type", "lit"})


def _validate_literal(lit: object, prop_set: set[str], horizon: int, label: str) -> None:
    if not isinstance(lit, dict):
        raise ValueError(f"solve_bf: {label} must be a dict, got {type(lit).__name__}")
    keys = lit.keys()
    if not (_LITERAL_REQUIRED_KEYS <= keys):
        raise ValueError(f"solve_bf: {label} missing 'var' or 'negated'")
    extra = keys - _LITERAL_ALLOWED_KEYS
    if extra:
        raise ValueError(f"solve_bf: {label} has unknown keys {sorted(extra, key=str)}")
    var = lit["var"]
    if not isinstance(var, str) or len(var) == 0:
        raise ValueError(f"solve_bf: {label} 'var' must be a non-empty str")
    try:
        in_props = var in prop_set
    except TypeError as e:
        raise ValueError(f"solve_bf: {label} 'var' is unhashable: {e}") from e
    if not in_props:
        raise ValueError(f"solve_bf: {label} var {var!r} not in propositions")
    if not isinstance(lit["negated"], bool):
        raise ValueError(f"solve_bf: {label} 'negated' must be a bool")
    if "step" in lit:
        step = lit["step"]
        if isinstance(step, bool) or not isinstance(step, int):
            raise ValueError(f"solve_bf: {label} 'step' must be an int (not bool/None)")
        if step < 0 or step > horizon:
            raise ValueError(f"solve_bf: {label} 'step' {step} out of range 0..{horizon}")


def _validate_clause(clause: object, idx: int, prop_set: set[str], horizon: int) -> None:
    if not isinstance(clause, dict):
        raise ValueError(f"solve_bf: clause[{idx}] must be a dict")
    if "type" not in clause:
        raise ValueError(f"solve_bf: clause[{idx}] missing required 'type'")
    ctype = clause["type"]
    if not isinstance(ctype, str):
        raise ValueError(f"solve_bf: clause[{idx}] 'type' must be a str")
    keys = clause.keys()

    if ctype == "implication":
        if keys != _IMPLICATION_KEYS:
            raise ValueError(
                f"solve_bf: clause[{idx}] implication must have exact keys {sorted(_IMPLICATION_KEYS)}"
            )
        ante, cons = clause["ante"], clause["cons"]
        _validate_literal(ante, prop_set, horizon, f"clause[{idx}].ante")
        _validate_literal(cons, prop_set, horizon, f"clause[{idx}].cons")
        if ("step" in ante) != ("step" in cons):
            raise ValueError(
                f"solve_bf: clause[{idx}] implication mixes stepped and stepless literals"
            )
        return

    if ctype == "disjunction":
        if keys != _DISJUNCTION_KEYS:
            raise ValueError(
                f"solve_bf: clause[{idx}] disjunction must have exact keys {sorted(_DISJUNCTION_KEYS)}"
            )
        lits = clause["literals"]
        if not isinstance(lits, (list, tuple)) or len(lits) != 2:
            raise ValueError(
                f"solve_bf: clause[{idx}] disjunction 'literals' must have length 2"
            )
        _validate_literal(lits[0], prop_set, horizon, f"clause[{idx}].literals[0]")
        _validate_literal(lits[1], prop_set, horizon, f"clause[{idx}].literals[1]")
        if ("step" in lits[0]) != ("step" in lits[1]):
            raise ValueError(
                f"solve_bf: clause[{idx}] disjunction mixes stepped and stepless literals"
            )
        return

    if ctype == "assertion":
        if keys != _ASSERTION_KEYS:
            raise ValueError(
                f"solve_bf: clause[{idx}] assertion must have exact keys {sorted(_ASSERTION_KEYS)}"
            )
        _validate_literal(clause["lit"], prop_set, horizon, f"clause[{idx}].lit")
        return

    raise ValueError(f"solve_bf: clause[{idx}] unknown type {ctype!r}")


def _validate_spec(spec: dict) -> None:
    if not isinstance(spec, dict):
        raise ValueError(f"solve_bf: spec must be a dict, got {type(spec).__name__}")
    for key in _REQUIRED_KEYS:
        if key not in spec:
            raise KeyError(f"solve_bf: spec missing required key '{key}'")
    validate_semantics(spec)

    horizon = spec["horizon"]
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1 or horizon > MAX_HORIZON:
        raise ValueError(
            f"solve_bf: 'horizon' must be an int in 1..{MAX_HORIZON} (bool excluded)"
        )

    propositions = spec["propositions"]
    if not isinstance(propositions, list) or len(propositions) == 0:
        raise ValueError("solve_bf: 'propositions' must be a non-empty list")
    for p in propositions:
        if not isinstance(p, str) or len(p) == 0:
            raise ValueError("solve_bf: every proposition must be a non-empty str")
    try:
        prop_set = set(propositions)
    except TypeError as e:
        raise ValueError(f"solve_bf: 'propositions' contains unhashable element: {e}") from e
    if len(prop_set) != len(propositions):
        raise ValueError("solve_bf: 'propositions' contains duplicates")

    clauses = spec["clauses"]
    if not isinstance(clauses, list) or len(clauses) == 0:
        raise ValueError("solve_bf: 'clauses' must be a non-empty list")
    for idx, clause in enumerate(clauses):
        _validate_clause(clause, idx, prop_set, horizon)


def _compile_clauses(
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
            raise ValueError(f"solve_bf: unknown clause type {ctype!r}")

    return units, binaries


def _mask_satisfies(
    mask: int,
    units: list[tuple[int, int]],
    binaries: list[tuple[int, int, int, int]],
) -> bool:
    for idx, fb in units:
        if ((mask >> idx) & 1) == fb:
            return False
    for idx0, fb0, idx1, fb1 in binaries:
        if ((mask >> idx0) & 1) == fb0 and ((mask >> idx1) & 1) == fb1:
            return False
    return True


def solve_bf(spec: dict) -> tuple[bool, dict[str, list[bool]] | None] | None:
    """
    Validate spec, then exhaustively solve when n * (horizon + 1) <= BF_CAP.

    Returns (True, assignment_dict) on SAT, (False, None) on UNSAT,
    or None when n * (horizon + 1) > BF_CAP (inconclusive).
    Raises KeyError for missing required keys and ValueError for schema/domain errors
    before checking BF_CAP (P6.6).
    """
    _validate_spec(spec)

    propositions: list[str] = spec["propositions"]
    horizon: int = spec["horizon"]
    stride = horizon + 1
    total_vars = len(propositions) * stride

    if total_vars > BF_CAP:
        return None

    prop_to_idx = {p: i for i, p in enumerate(propositions)}
    units, binaries = _compile_clauses(spec["clauses"], prop_to_idx, horizon)

    for mask in range(1 << total_vars):
        if _mask_satisfies(mask, units, binaries):
            assignment = {
                p: [bool((mask >> (i * stride + t)) & 1) for t in range(stride)]
                for i, p in enumerate(propositions)
            }
            return (True, assignment)

    return (False, None)
