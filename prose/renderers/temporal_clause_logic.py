"""Deterministic L0-L2 prose renderer for temporal_clause_logic (T3.2)."""

from __future__ import annotations

from prose.prose_params import ProseParameters, UnsupportedParameterCombinationError
from prose.renderers._ordering import canonical_seed, crc32_index, crc32_permute
from theories.temporal_clause_logic.valid_state import MAX_HORIZON, validate_semantics

_REQUIRED_KEYS = ("propositions", "clauses", "horizon")
_LITERAL_REQUIRED_KEYS = frozenset({"var", "negated"})
_LITERAL_ALLOWED_KEYS = frozenset({"var", "negated", "step"})
_ASSERTION_KEYS = frozenset({"type", "lit"})
_IMPLICATION_KEYS = frozenset({"type", "ante", "cons"})
_DISJUNCTION_KEYS = frozenset({"type", "literals"})

_LIT_PHRASES: dict[int, tuple[str, str]] = {
    0: ("is true", "is false"),
    1: ("is active", "is inactive"),
    2: ("holds", "is absent"),
}

STEPPED_POOLS: dict[str, dict[int, list[str]]] = {
    "assertion": {
        0: [
            "It is established that {lit}.",
            "In every valid timeline, {lit}.",
            "It is guaranteed that {lit}.",
        ],
        1: [
            "In every valid state, {lit}.",
            "The system operates under the condition that {lit}.",
            "Current evidence confirms that {lit}.",
            "Every admissible timeline ensures that {lit}.",
            "Telemetry verifies that {lit}.",
        ],
        2: [
            "It is never the case that {opp_lit}.",
            "No valid configuration allows a state where {opp_lit}.",
            "A timeline fails to remain valid whenever {opp_lit}.",
            "Validity fails for any timeline where {opp_lit}.",
            "A run is excluded whenever {opp_lit}.",
        ],
    },
    "implication": {
        0: [
            "If {ante}, then {cons}.",
            "Whenever {ante}, {cons}.",
            "Provided that {ante}, {cons}.",
        ],
        1: [
            "If {ante}, then the timeline ensures that {cons}.",
            "Whenever {ante}, the state ensures that {cons}.",
            "Any state where {ante} also ensures that {cons}.",
            "Seeing that {ante} guarantees that {cons}.",
            "Under the condition that {ante}, {cons}.",
        ],
        2: [
            "It is never true that {ante} and {opp_cons}.",
            "No valid timeline allows a situation where {ante} and {opp_cons}.",
            "A run is ruled out whenever {ante} and {opp_cons}.",
            "Schedule validity breaks in any timeline where {ante} and {opp_cons}.",
            "When {ante}, failing to ensure that {cons} leaves the run invalid.",
        ],
    },
    "disjunction": {
        0: [
            "At least one of the following holds: {left}, or {right}.",
            "Either {left}, or {right}.",
            "It must be the case that {left} or {right}.",
        ],
        1: [
            "Every valid configuration ensures that {left} or that {right}.",
            "The system ensures that {left} or that {right}.",
            "At least one of the following takes effect: {left}, or {right}.",
            "Each valid schedule ensures that {left} or that {right}.",
            "In valid operation, either {left} or {right}.",
        ],
        2: [
            "It is never the case that {opp_left} and {opp_right}.",
            "No valid schedule permits a timeline where {opp_left} and {opp_right}.",
            "A timeline fails to satisfy the rules whenever {opp_left} and {opp_right}.",
            "Validity fails for any timeline where {opp_left} and {opp_right}.",
            "Unless {left} or {right}, the run is invalid.",
        ],
    },
}

STEPLESS_POOLS: dict[str, dict[int, list[str]]] = {
    "assertion": {
        0: [
            "At every step, {lit}.",
            "Across steps 0 through {horizon}, {lit}.",
            "For every time step, {lit}.",
        ],
        1: [
            "At every step in a valid run, {lit}.",
            "Across steps 0 through {horizon}, the system ensures that {lit}.",
            "For every time step, valid operation ensures that {lit}.",
            "Throughout steps 0 to {horizon}, it remains true that {lit}.",
            "At each discrete step, every admissible schedule ensures that {lit}.",
        ],
        2: [
            "At every step, it is never the case that {opp_lit}.",
            "Across steps 0 through {horizon}, no valid run allows a step where {opp_lit}.",
            "For every time step, a run fails to remain valid if {opp_lit}.",
            "No step from 0 through {horizon} remains valid if {opp_lit}.",
            "The schedule becomes invalid at any step where {opp_lit}.",
        ],
    },
    "implication": {
        0: [
            "At every step, if {ante}, then {cons}.",
            "Across steps 0 through {horizon}, whenever {ante}, {cons}.",
            "For every time step, provided that {ante}, {cons}.",
        ],
        1: [
            "At every step, if {ante}, then the system ensures that {cons}.",
            "Across steps 0 through {horizon}, whenever {ante}, the state ensures that {cons}.",
            "For every time step, any state where {ante} also ensures that {cons}.",
            "Throughout steps 0 to {horizon}, seeing that {ante} guarantees that {cons}.",
            "At each step, whenever {ante}, it also holds that {cons}.",
        ],
        2: [
            "At every step, it is never true that {ante} while {opp_cons}.",
            "Across steps 0 through {horizon}, no valid state allows a condition where {ante} and {opp_cons}.",
            "For every time step, a state is invalid whenever {ante} while {opp_cons}.",
            "Throughout steps 0 to {horizon}, validity breaks in any state where {ante} and {opp_cons}.",
            "At no step does a state remain valid if {ante} while {opp_cons}.",
        ],
    },
    "disjunction": {
        0: [
            "At every step, either {left}, or {right}.",
            "At every step from 0 through {horizon}, at least one of the following holds: {left}, or {right}.",
            "For every time step, it must be the case that {left} or {right}.",
        ],
        1: [
            "At every step, the system ensures that {left} or that {right}.",
            "Across steps 0 through {horizon}, every valid run ensures that {left} or that {right}.",
            "For every time step, either {left} or {right}.",
            "At each step in valid runs, either {left} or {right}.",
            "Across every step from 0 to {horizon}, it holds that {left} or {right}.",
        ],
        2: [
            "At every step, it is never the case that {opp_left} while {opp_right}.",
            "Across steps 0 through {horizon}, no valid state permits a condition where {opp_left} and {opp_right}.",
            "For every time step, a state fails to satisfy the rules whenever {opp_left} and {opp_right}.",
            "Throughout steps 0 to {horizon}, a state is invalid whenever {opp_left} and {opp_right}.",
            "At no single step does a state remain valid if {opp_left} and {opp_right}.",
        ],
    },
}

HORIZON_POOLS: dict[int, list[str]] = {
    1: [
        "The tracked propositions are {names}, evaluated at every discrete time step from step 0 through maximum step index {horizon} inclusive.",
        "Monitored signals {names} take truth values across discrete steps 0 through step {horizon} inclusive (final index {horizon}).",
        "All states track {names} over every discrete step from 0 up to step index {horizon} inclusive.",
    ],
    2: [
        "The tracked propositions are {names}, checked at each discrete step from step 0 through step {horizon} inclusive with maximum index {horizon}.",
        "No step outside 0..{horizon} inclusive is tracked for {names}; the timeline spans discrete steps 0 through {horizon}.",
        "Discrete evaluation tracks {names} from initial step 0 through final step {horizon} inclusive (horizon index {horizon}).",
    ],
}


def _validate_literal(
    lit: object,
    prop_set: set[str],
    horizon: int,
    label: str,
) -> None:
    if not isinstance(lit, dict):
        raise ValueError(f"render_deterministic: {label} must be a dict")
    keys = lit.keys()
    if not (_LITERAL_REQUIRED_KEYS <= keys):
        raise ValueError(f"render_deterministic: {label} missing 'var' or 'negated'")
    extra = keys - _LITERAL_ALLOWED_KEYS
    if extra:
        raise ValueError(
            f"render_deterministic: {label} has unknown keys {sorted(extra, key=str)}"
        )
    var = lit["var"]
    if not isinstance(var, str) or not var:
        raise ValueError(f"render_deterministic: {label} 'var' must be a non-empty str")
    if var not in prop_set:
        raise ValueError(f"render_deterministic: {label} var {var!r} not in propositions")
    if not isinstance(lit["negated"], bool):
        raise ValueError(f"render_deterministic: {label} 'negated' must be a bool")
    if "step" in lit:
        step = lit["step"]
        if isinstance(step, bool) or not isinstance(step, int):
            raise ValueError(
                f"render_deterministic: {label} 'step' must be an int (not bool/None)"
            )
        if step < 0 or step > horizon:
            raise ValueError(
                f"render_deterministic: {label} 'step' {step} out of range 0..{horizon}"
            )


def _validate_clause(
    clause: object,
    idx: int,
    prop_set: set[str],
    horizon: int,
) -> None:
    if not isinstance(clause, dict):
        raise ValueError(f"render_deterministic: clause[{idx}] must be a dict")
    if "type" not in clause or not isinstance(clause["type"], str):
        raise ValueError(f"render_deterministic: clause[{idx}] missing valid 'type'")
    ctype = clause["type"]
    keys = clause.keys()

    if ctype == "assertion":
        if keys != _ASSERTION_KEYS:
            raise ValueError(
                f"render_deterministic: clause[{idx}] assertion must have keys 'type', 'lit'"
            )
        _validate_literal(clause["lit"], prop_set, horizon, f"clause[{idx}].lit")
        return

    if ctype == "implication":
        if keys != _IMPLICATION_KEYS:
            raise ValueError(
                f"render_deterministic: clause[{idx}] implication must have keys 'type', 'ante', 'cons'"
            )
        ante = clause["ante"]
        cons = clause["cons"]
        _validate_literal(ante, prop_set, horizon, f"clause[{idx}].ante")
        _validate_literal(cons, prop_set, horizon, f"clause[{idx}].cons")
        if ("step" in ante) != ("step" in cons):
            raise ValueError(
                f"render_deterministic: clause[{idx}] implication mixes stepped and stepless literals"
            )
        return

    if ctype == "disjunction":
        if keys != _DISJUNCTION_KEYS:
            raise ValueError(
                f"render_deterministic: clause[{idx}] disjunction must have keys 'type', 'literals'"
            )
        lits = clause["literals"]
        if not isinstance(lits, (list, tuple)) or len(lits) != 2:
            raise ValueError(
                f"render_deterministic: clause[{idx}] disjunction 'literals' must have length 2"
            )
        _validate_literal(lits[0], prop_set, horizon, f"clause[{idx}].literals[0]")
        _validate_literal(lits[1], prop_set, horizon, f"clause[{idx}].literals[1]")
        if ("step" in lits[0]) != ("step" in lits[1]):
            raise ValueError(
                f"render_deterministic: clause[{idx}] disjunction mixes stepped and stepless literals"
            )
        return

    raise ValueError(f"render_deterministic: clause[{idx}] unknown type {ctype!r}")


def _validate_propositions(propositions: object) -> tuple[list[str], set[str]]:
    if not isinstance(propositions, list) or not propositions:
        raise ValueError("render_deterministic: spec['propositions'] must be a non-empty list")
    for prop in propositions:
        if not isinstance(prop, str) or not prop:
            raise ValueError(
                "render_deterministic: every proposition must be a non-empty str"
            )
    prop_set = set(propositions)
    if len(prop_set) != len(propositions):
        raise ValueError("render_deterministic: spec['propositions'] contains duplicates")
    return propositions, prop_set


def _validate_spec(spec: dict) -> tuple[list[str], list[dict], int]:
    for key in _REQUIRED_KEYS:
        if key not in spec:
            raise ValueError(f"render_deterministic: spec is missing required field '{key}'")

    horizon = spec["horizon"]
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1 or horizon > MAX_HORIZON:
        raise ValueError(
            f"render_deterministic: spec['horizon'] must be an int in 1..{MAX_HORIZON} (bool excluded)"
        )

    propositions, prop_set = _validate_propositions(spec["propositions"])

    clauses = spec["clauses"]
    if not isinstance(clauses, list) or not clauses:
        raise ValueError("render_deterministic: spec['clauses'] must be a non-empty list")
    for idx, clause in enumerate(clauses):
        _validate_clause(clause, idx, prop_set, horizon)

    return propositions, clauses, horizon


def _format_literal(
    lit: dict,
    level: int,
    name_map: dict[str, str],
    *,
    flip: bool = False,
) -> str:
    disp = name_map.get(lit["var"], lit["var"])
    negated = (not lit["negated"]) if flip else lit["negated"]
    pos_phrase, neg_phrase = _LIT_PHRASES[level]
    phrase = neg_phrase if negated else pos_phrase
    if "step" in lit:
        return f"{disp} {phrase} at step {lit['step']}"
    return f"{disp} {phrase}"


def _literal_crc_token(lit: dict) -> str:
    step_tok = str(lit["step"]) if "step" in lit else "all"
    return f"{lit['var']}:{int(lit['negated'])}:{step_tok}"


def _clause_crc_key(clause: dict) -> str:
    ctype = clause["type"]
    if ctype == "assertion":
        return f"assertion:{_literal_crc_token(clause['lit'])}"
    if ctype == "implication":
        return (
            f"implication:{_literal_crc_token(clause['ante'])}:"
            f"{_literal_crc_token(clause['cons'])}"
        )
    l0, l1 = clause["literals"]
    return f"disjunction:{_literal_crc_token(l0)}:{_literal_crc_token(l1)}"


def _render_clause(
    clause: dict,
    level: int,
    horizon: int,
    name_map: dict[str, str],
) -> str:
    ctype = clause["type"]
    if ctype == "assertion":
        lit = clause["lit"]
        is_stepped = "step" in lit
        fmt_vars: dict[str, object] = {
            "lit": _format_literal(lit, level, name_map),
            "opp_lit": _format_literal(lit, level, name_map, flip=True),
            "horizon": horizon,
        }
    elif ctype == "implication":
        ante = clause["ante"]
        cons = clause["cons"]
        is_stepped = "step" in ante
        fmt_vars = {
            "ante": _format_literal(ante, level, name_map),
            "cons": _format_literal(cons, level, name_map),
            "opp_cons": _format_literal(cons, level, name_map, flip=True),
            "horizon": horizon,
        }
    else:
        left, right = clause["literals"]
        is_stepped = "step" in left
        fmt_vars = {
            "left": _format_literal(left, level, name_map),
            "right": _format_literal(right, level, name_map),
            "opp_left": _format_literal(left, level, name_map, flip=True),
            "opp_right": _format_literal(right, level, name_map, flip=True),
            "horizon": horizon,
        }
    pool_map = STEPPED_POOLS if is_stepped else STEPLESS_POOLS
    pool = pool_map[ctype][level]
    crc_key = _clause_crc_key(clause)
    template = pool[crc32_index(crc_key, len(pool))]
    return template.format(**fmt_vars)


def render(
    spec: dict,
    params: ProseParameters,
    name_map: dict[str, str],
    theme_data: dict | None = None,
) -> str:
    """Render a temporal_clause_logic spec deterministically at distribution_level 0..2."""
    del theme_data
    validate_semantics(spec)
    level = params.distribution_level
    if level not in (0, 1, 2):
        raise UnsupportedParameterCombinationError(
            f"No sentence pool for theory='temporal_clause_logic', "
            f"distribution_level={level}."
        )
    propositions, clauses, horizon = _validate_spec(spec)
    seed = canonical_seed(
        "temporal_clause_logic",
        [
            *[f"p:{p}" for p in propositions],
            f"horizon:{horizon}",
            *[f"c:{_clause_crc_key(c)}" for c in clauses],
        ],
    )
    display_names = [name_map.get(p, p) for p in propositions]
    names_str = ", ".join(display_names)
    if level in HORIZON_POOLS:
        h_pool = HORIZON_POOLS[level]
        intro = h_pool[crc32_index(f"{seed}:horizon", len(h_pool))].format(
            names=names_str, horizon=horizon
        )
    else:
        intro = (
            f"The tracked propositions are {names_str}, "
            f"evaluated at every discrete time step from step 0 through step {horizon} inclusive."
        )
    sentences = [
        intro,
        (
            f"Any rule that does not specify a step applies uniformly "
            f"at every step from 0 to {horizon}."
        ),
    ]
    for clause in crc32_permute(clauses, seed, _clause_crc_key):
        sentences.append(_render_clause(clause, level, horizon, name_map))
    return " ".join(sentences)
