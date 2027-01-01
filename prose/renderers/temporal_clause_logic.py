"""Deterministic L0-L2 prose renderer for temporal_clause_logic (T3.2)."""

from __future__ import annotations

from prose.prose_params import ProseParameters, UnsupportedParameterCombinationError
from prose.renderers._layout import (
    format_entity_count_phrase,
    format_list_prose,
    format_markdown_table,
    group_directed_edges,
    group_undirected_edges,
)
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


def _parse_lit_token(tok: str) -> tuple[str, bool, int | None]:
    var, neg_flag, step_tok = tok.rsplit(":", 2)
    step = None if step_tok == "all" else int(step_tok)
    return var, neg_flag == "1", step


def _canonical_grouped_clause_key(clause: dict) -> str:
    """Return orientation-invariant canonical clause key for grouped/manifest seeding."""
    ctype = clause["type"]
    if ctype == "assertion":
        return f"assertion:{_literal_crc_token(clause['lit'])}"
    if ctype == "implication":
        return (
            f"implication:{_literal_crc_token(clause['ante'])}:"
            f"{_literal_crc_token(clause['cons'])}"
        )
    l0, l1 = clause["literals"]
    t0 = _literal_crc_token(l0)
    t1 = _literal_crc_token(l1)
    lo, hi = (t0, t1) if t0 <= t1 else (t1, t0)
    return f"disjunction:{lo}:{hi}"


def _format_literal_base(
    var: str,
    negated: bool,
    name_map: dict[str, str],
    level: int,
) -> str:
    disp = name_map.get(var, var)
    pos_phrase, neg_phrase = _LIT_PHRASES[level]
    phrase = neg_phrase if negated else pos_phrase
    return f"{disp} {phrase}"


def _format_literal_compact(
    var: str,
    negated: bool,
    name_map: dict[str, str],
    level: int,
) -> str:
    disp = name_map.get(var, var)
    val = (("true", "false"), ("active", "inactive"), ("holds", "absent"))[level][
        int(negated)
    ]
    return f"{disp}={val}"


def _format_polarity_fragment(
    vars_disp: list[str],
    negated: bool,
    level: int,
) -> str:
    if len(vars_disp) == 1:
        pos_phrase, neg_phrase = _LIT_PHRASES[level]
        phrase = neg_phrase if negated else pos_phrase
        return f"{vars_disp[0]} {phrase}"
    names_prose = format_list_prose(vars_disp)
    if level == 0:
        pred = "are false" if negated else "are true"
    elif level == 1:
        pred = "are inactive" if negated else "are active"
    else:
        pred = "are absent" if negated else "hold"
    return f"{names_prose} {pred}"


def _format_literal_group_base(
    toks: list[str],
    name_map: dict[str, str],
    level: int,
) -> str:
    """Format a sequence of same-scope literal tokens by factoring shared polarity."""
    pos_disp: list[str] = []
    neg_disp: list[str] = []
    for tok in toks:
        var, negated, _ = _parse_lit_token(tok)
        disp = name_map.get(var, var)
        if negated:
            neg_disp.append(disp)
        else:
            pos_disp.append(disp)
    parts: list[str] = []
    if pos_disp:
        parts.append(_format_polarity_fragment(pos_disp, False, level))
    if neg_disp:
        parts.append(_format_polarity_fragment(neg_disp, True, level))
    return " and ".join(parts)


def _format_scope_implication(
    ante_tok: str,
    cons_toks: list[str],
    name_map: dict[str, str],
    level: int,
) -> str:
    ante_var, ante_neg, _ = _parse_lit_token(ante_tok)
    ante_phrase = _format_literal_base(ante_var, ante_neg, name_map, level)
    cons_text = _format_literal_group_base(cons_toks, name_map, level)
    if level == 0:
        return f"if {ante_phrase}, {cons_text}"
    return f"when {ante_phrase}, {cons_text}"


def _format_scope_disjunction(
    anchor_tok: str,
    partner_toks: list[str],
    name_map: dict[str, str],
    level: int,
) -> str:
    a_var, a_neg, _ = _parse_lit_token(anchor_tok)
    a_phrase = _format_literal_base(a_var, a_neg, name_map, level)
    if len(partner_toks) == 1:
        b_var, b_neg, _ = _parse_lit_token(partner_toks[0])
        b_phrase = _format_literal_base(b_var, b_neg, name_map, level)
        if level == 0:
            return f"either {a_phrase} or {b_phrase}"
        if level == 1:
            return f"{a_phrase} or {b_phrase}"
        opp_a = _format_literal_base(a_var, not a_neg, name_map, level)
        opp_b = _format_literal_base(b_var, not b_neg, name_map, level)
        return f"it is never true that {opp_a} and {opp_b}"
    partner_text = _format_literal_group_base(partner_toks, name_map, level)
    if level in (0, 1):
        return f"unless {a_phrase}, {partner_text}"
    opp_a = _format_literal_base(a_var, not a_neg, name_map, level)
    return f"if {opp_a}, {partner_text}"


def _build_scope_fragments(
    *,
    pos_asserts: list[str],
    neg_asserts: list[str],
    imp_edges: list[tuple[str, str]],
    disj_edges: list[tuple[str, str]],
    scope_seed: str,
    level: int,
    name_map: dict[str, str],
) -> list[str]:
    """Build CRC32-scrambled prose fragments for a single temporal scope bucket."""
    keyed_frags: list[tuple[str, str]] = []

    if pos_asserts:
        ordered_pos = crc32_permute(pos_asserts, f"{scope_seed}:assert:pos", str)
        pos_disp = [name_map.get(v, v) for v in ordered_pos]
        keyed_frags.append(
            ("assert:pos", _format_polarity_fragment(pos_disp, False, level))
        )
    if neg_asserts:
        ordered_neg = crc32_permute(neg_asserts, f"{scope_seed}:assert:neg", str)
        neg_disp = [name_map.get(v, v) for v in ordered_neg]
        keyed_frags.append(
            ("assert:neg", _format_polarity_fragment(neg_disp, True, level))
        )

    for ante_tok, cons_toks in group_directed_edges(imp_edges, f"{scope_seed}:imp"):
        keyed_frags.append(
            (
                f"imp:{ante_tok}",
                _format_scope_implication(ante_tok, cons_toks, name_map, level),
            )
        )

    for anchor_tok, partner_toks in group_undirected_edges(
        disj_edges, f"{scope_seed}:disj"
    ):
        keyed_frags.append(
            (
                f"disj:{anchor_tok}",
                _format_scope_disjunction(anchor_tok, partner_toks, name_map, level),
            )
        )

    ordered_frags = crc32_permute(
        keyed_frags,
        f"{scope_seed}:groups",
        lambda item: item[0],
    )
    return [frag for _, frag in ordered_frags]


def _build_scope_manifest_rows(
    *,
    scope_label: str,
    pos_asserts: list[str],
    neg_asserts: list[str],
    imp_edges: list[tuple[str, str]],
    disj_edges: list[tuple[str, str]],
    scope_seed: str,
    level: int,
    name_map: dict[str, str],
) -> list[tuple[str, list[str]]]:
    """Build keyed 3-column manifest rows for a single temporal scope."""
    keyed_rows: list[tuple[str, list[str]]] = []

    if pos_asserts:
        ordered_pos = crc32_permute(pos_asserts, f"{scope_seed}:fixed:pos", str)
        pos_str = ", ".join(
            _format_literal_compact(v, False, name_map, level) for v in ordered_pos
        )
        keyed_rows.append((f"{scope_label}:fixed:pos", [scope_label, "always", pos_str]))
    if neg_asserts:
        ordered_neg = crc32_permute(neg_asserts, f"{scope_seed}:fixed:neg", str)
        neg_str = ", ".join(
            _format_literal_compact(v, True, name_map, level) for v in ordered_neg
        )
        keyed_rows.append((f"{scope_label}:fixed:neg", [scope_label, "always", neg_str]))

    for ante_tok, cons_toks in group_directed_edges(imp_edges, f"{scope_seed}:imp"):
        av, an, _ = _parse_lit_token(ante_tok)
        cond_str = _format_literal_compact(av, an, name_map, level)
        req_str = ", ".join(
            _format_literal_compact(v, n, name_map, level)
            for v, n, _ in (_parse_lit_token(ct) for ct in cons_toks)
        )
        keyed_rows.append(
            (f"{scope_label}:imp:{ante_tok}", [scope_label, cond_str, req_str])
        )

    for anchor_tok, partner_toks in group_undirected_edges(
        disj_edges, f"{scope_seed}:disj"
    ):
        av, an, _ = _parse_lit_token(anchor_tok)
        anchor_str = _format_literal_compact(av, an, name_map, level)
        if len(partner_toks) == 1:
            bv, bn, _ = _parse_lit_token(partner_toks[0])
            partner_str = _format_literal_compact(bv, bn, name_map, level)
            keyed_rows.append(
                (
                    f"{scope_label}:disj:{anchor_tok}",
                    [scope_label, "either", f"{anchor_str} or {partner_str}"],
                )
            )
        else:
            req_str = ", ".join(
                _format_literal_compact(v, n, name_map, level)
                for v, n, _ in (_parse_lit_token(pt) for pt in partner_toks)
            )
            keyed_rows.append(
                (
                    f"{scope_label}:disj:{anchor_tok}",
                    [scope_label, f"unless {anchor_str}", req_str],
                )
            )

    return keyed_rows


def _partition_clauses(
    clauses: list[dict],
) -> tuple[
    set[str],
    dict[str, list],
    dict[int, dict[str, list]],
    dict[tuple[int, int], list[tuple[str, str]]],
]:
    """Partition temporal clauses into stepless, same-step[t], and transitions[(t1, t2)].

    Cross-step disjunctions (A@a v B@b with a < b) are canonically oriented and
    normalized to the logically equivalent transition implication (~A@a -> B@b)
    so flipping [l0, l1] <-> [l1, l0] is byte-identical and shared antecedents merge.
    """
    used_props: set[str] = set()
    stepless: dict[str, list] = {
        "pos": [],
        "neg": [],
        "imp": [],
        "disj": [],
    }
    same_step: dict[int, dict[str, list]] = {}
    transitions: dict[tuple[int, int], list[tuple[str, str]]] = {}

    def _step_bucket(step: int) -> dict[str, list]:
        if step not in same_step:
            same_step[step] = {
                "pos": [],
                "neg": [],
                "imp": [],
                "disj": [],
            }
        return same_step[step]

    for clause in clauses:
        ctype = clause["type"]
        if ctype == "assertion":
            lit = clause["lit"]
            var, negated = lit["var"], lit["negated"]
            used_props.add(var)
            bucket = stepless if "step" not in lit else _step_bucket(lit["step"])
            bucket["neg" if negated else "pos"].append(var)
        elif ctype == "implication":
            ante, cons = clause["ante"], clause["cons"]
            used_props.add(ante["var"])
            used_props.add(cons["var"])
            edge = (_literal_crc_token(ante), _literal_crc_token(cons))
            if "step" not in ante:
                stepless["imp"].append(edge)
            elif ante["step"] == cons["step"]:
                _step_bucket(ante["step"])["imp"].append(edge)
            else:
                transitions.setdefault((ante["step"], cons["step"]), []).append(edge)
        else:
            l0, l1 = clause["literals"]
            used_props.add(l0["var"])
            used_props.add(l1["var"])
            if "step" not in l0:
                stepless["disj"].append(
                    (_literal_crc_token(l0), _literal_crc_token(l1))
                )
            elif l0["step"] == l1["step"]:
                _step_bucket(l0["step"])["disj"].append(
                    (_literal_crc_token(l0), _literal_crc_token(l1))
                )
            else:
                early, late = (l0, l1) if l0["step"] < l1["step"] else (l1, l0)
                neg_early = {
                    "var": early["var"],
                    "negated": not early["negated"],
                    "step": early["step"],
                }
                transitions.setdefault((early["step"], late["step"]), []).append(
                    (_literal_crc_token(neg_early), _literal_crc_token(late))
                )

    return used_props, stepless, same_step, transitions


def _render_manifest(
    *,
    display_names: list[str],
    unused_sentence: str,
    horizon: int,
    stepless: dict[str, list],
    same_step: dict[int, dict[str, list]],
    transitions: dict[tuple[int, int], list[tuple[str, str]]],
    grouped_seed: str,
    level: int,
    name_map: dict[str, str],
) -> str:
    """Render temporal_clause_logic in compact 3-column Markdown manifest layout."""
    tracked_phrase = format_entity_count_phrase(
        display_names, "tracked proposition", "tracked propositions"
    )
    intro = f"{tracked_phrase} across steps 0 through {horizon}."
    legend = (
        "Scope 'all' applies at every step, 't=k' applies at step k, and under 'a->b' "
        "the condition is evaluated at step a and the requirements at step b; "
        "each condition entails all listed requirements "
        "('always' is unconditional, 'either' requires at least one, "
        "'unless X' requires X or all listed items)."
    )
    line1_parts = [intro, legend]
    if unused_sentence:
        line1_parts.append(unused_sentence)

    keyed_rows: list[tuple[str, list[str]]] = []
    if stepless["pos"] or stepless["neg"] or stepless["imp"] or stepless["disj"]:
        keyed_rows.extend(
            _build_scope_manifest_rows(
                scope_label="all",
                pos_asserts=stepless["pos"],
                neg_asserts=stepless["neg"],
                imp_edges=stepless["imp"],
                disj_edges=stepless["disj"],
                scope_seed=f"{grouped_seed}:all",
                level=level,
                name_map=name_map,
            )
        )
    for step in sorted(same_step):
        bucket = same_step[step]
        keyed_rows.extend(
            _build_scope_manifest_rows(
                scope_label=f"t={step}",
                pos_asserts=bucket["pos"],
                neg_asserts=bucket["neg"],
                imp_edges=bucket["imp"],
                disj_edges=bucket["disj"],
                scope_seed=f"{grouped_seed}:step:{step}",
                level=level,
                name_map=name_map,
            )
        )
    for t_src, t_dst in sorted(transitions):
        keyed_rows.extend(
            _build_scope_manifest_rows(
                scope_label=f"{t_src}->{t_dst}",
                pos_asserts=[],
                neg_asserts=[],
                imp_edges=transitions[(t_src, t_dst)],
                disj_edges=[],
                scope_seed=f"{grouped_seed}:trans:{t_src}:{t_dst}",
                level=level,
                name_map=name_map,
            )
        )

    ordered_rows = crc32_permute(
        keyed_rows,
        f"{grouped_seed}:manifest:rows",
        lambda item: item[0],
    )
    table = format_markdown_table(
        ["Scope", "Condition", "Requirement"],
        [row for _, row in ordered_rows],
    )
    return f"{' '.join(line1_parts)}\n{table}"


def _render_grouped(
    *,
    display_names: list[str],
    count_phrase: str,
    unused_sentence: str,
    horizon: int,
    stepless: dict[str, list],
    same_step: dict[int, dict[str, list]],
    transitions: dict[tuple[int, int], list[tuple[str, str]]],
    grouped_seed: str,
    level: int,
    name_map: dict[str, str],
) -> str:
    """Render temporal_clause_logic in compact pure-prose grouped layout."""
    verb = ("evaluated", "monitored", "tracked")[level]
    prefix = "There is" if len(display_names) == 1 else "There are"
    intro = f"{prefix} {count_phrase}, {verb} across steps 0 through {horizon}."

    sentences = [intro]
    if transitions:
        sentences.append(
            "In 'from step a to b' rules, each condition applies at step a "
            "and its outcome applies at step b."
        )
    if unused_sentence:
        sentences.append(unused_sentence)

    keyed_blocks: list[tuple[str, str]] = []
    if stepless["pos"] or stepless["neg"] or stepless["imp"] or stepless["disj"]:
        stepless_frags = _build_scope_fragments(
            pos_asserts=stepless["pos"],
            neg_asserts=stepless["neg"],
            imp_edges=stepless["imp"],
            disj_edges=stepless["disj"],
            scope_seed=f"{grouped_seed}:all",
            level=level,
            name_map=name_map,
        )
        keyed_blocks.append(
            ("all", f"At every step from 0 to {horizon}, {'; '.join(stepless_frags)}.")
        )

    for step in sorted(same_step):
        bucket = same_step[step]
        step_frags = _build_scope_fragments(
            pos_asserts=bucket["pos"],
            neg_asserts=bucket["neg"],
            imp_edges=bucket["imp"],
            disj_edges=bucket["disj"],
            scope_seed=f"{grouped_seed}:step:{step}",
            level=level,
            name_map=name_map,
        )
        keyed_blocks.append((f"step:{step}", f"At step {step}, {'; '.join(step_frags)}."))

    for t_src, t_dst in sorted(transitions):
        trans_frags = _build_scope_fragments(
            pos_asserts=[],
            neg_asserts=[],
            imp_edges=transitions[(t_src, t_dst)],
            disj_edges=[],
            scope_seed=f"{grouped_seed}:trans:{t_src}:{t_dst}",
            level=level,
            name_map=name_map,
        )
        keyed_blocks.append(
            (
                f"trans:{t_src}:{t_dst}",
                f"From step {t_src} to {t_dst}, {'; '.join(trans_frags)}.",
            )
        )

    ordered_blocks = crc32_permute(
        keyed_blocks,
        f"{grouped_seed}:blocks",
        lambda item: item[0],
    )
    sentences.extend(block for _, block in ordered_blocks)

    return " ".join(sentences)


def _render_grouped_or_manifest(
    propositions: list[str],
    clauses: list[dict],
    horizon: int,
    params: ProseParameters,
    name_map: dict[str, str],
) -> str:
    """Render temporal_clause_logic in partition-blind 'grouped' or 'manifest' layout."""
    level = params.distribution_level
    grouped_seed = canonical_seed(
        "temporal_clause_logic",
        [
            *[f"p:{p}" for p in propositions],
            f"horizon:{horizon}",
            *[f"c:{_canonical_grouped_clause_key(c)}" for c in clauses],
        ],
    )
    used_props, stepless, same_step, transitions = _partition_clauses(clauses)

    display_names = [name_map.get(p, p) for p in propositions]
    count_phrase = format_entity_count_phrase(display_names, "proposition", "propositions")

    unused_raw = [p for p in propositions if p not in used_props]
    unused_ordered = crc32_permute(unused_raw, f"{grouped_seed}:unused", str)
    unused_disp = [name_map.get(p, p) for p in unused_ordered]
    unused_sentence = ""
    if len(unused_disp) == 1:
        unused_sentence = (
            f"Proposition {unused_disp[0]} has no direct rules "
            f"and may take either value at each step."
        )
    elif unused_disp:
        unused_sentence = (
            f"Propositions {format_list_prose(unused_disp)} have no direct rules "
            f"and may take either value at each step."
        )

    if params.layout == "manifest":
        return _render_manifest(
            display_names=display_names,
            unused_sentence=unused_sentence,
            horizon=horizon,
            stepless=stepless,
            same_step=same_step,
            transitions=transitions,
            grouped_seed=grouped_seed,
            level=level,
            name_map=name_map,
        )
    return _render_grouped(
        display_names=display_names,
        count_phrase=count_phrase,
        unused_sentence=unused_sentence,
        horizon=horizon,
        stepless=stepless,
        same_step=same_step,
        transitions=transitions,
        grouped_seed=grouped_seed,
        level=level,
        name_map=name_map,
    )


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
    if params.layout != "flat":
        return _render_grouped_or_manifest(propositions, clauses, horizon, params, name_map)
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
