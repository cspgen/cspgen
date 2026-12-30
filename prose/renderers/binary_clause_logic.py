"""Deterministic L0-L2 prose renderer for binary_clause_logic (T3.1)."""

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

POOLS: dict[str, dict[int, list[str]]] = {
    "assertion": {
        0: [
            "It is established that {lit}.",
            "In every valid assignment, {lit}.",
            "It is guaranteed that {lit}.",
        ],
        1: [
            "In every valid state, {lit}.",
            "The system operates under the condition that {lit}.",
            "Current evidence confirms that {lit}.",
            "Observation verifies that {lit}.",
            "Every admissible configuration ensures that {lit}.",
        ],
        2: [
            "It is never the case that {opp_lit}.",
            "No valid configuration permits a state where {opp_lit}.",
            "A configuration fails to remain valid whenever {opp_lit}.",
            "A state is ruled out whenever {opp_lit}.",
            "No assignment remains valid if {opp_lit}.",
        ],
    },
    "implication": {
        0: [
            "If {ante}, then {cons}.",
            "Whenever {ante}, {cons}.",
            "Provided that {ante}, {cons}.",
        ],
        1: [
            "Observing that {ante} indicates that {cons}.",
            "Once {ante}, the state ensures that {cons}.",
            "Under the condition that {ante}, {cons}.",
            "Whenever {ante}, the configuration ensures that {cons}.",
            "Seeing that {ante} guarantees that {cons}.",
        ],
        2: [
            "It is never true that {ante} while {opp_cons}.",
            "No valid state allows a condition where {ante} and {opp_cons}.",
            "A state is invalid whenever {ante} while {opp_cons}.",
            "When {ante}, failing to ensure that {cons} leaves the state invalid.",
            "Validity breaks in any state where {ante} and {opp_cons}.",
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
            "The system ensures that either {left} or {right}.",
            "At least one of the following takes effect: {left}, or {right}.",
            "In valid operation, either {left} or {right}.",
            "In every valid state, at least one of the following holds: {left}, or {right}.",
        ],
        2: [
            "It is never the case that {opp_left} and {opp_right} simultaneously.",
            "No valid configuration permits a state where {opp_left} and {opp_right}.",
            "A state fails to satisfy the rules whenever {opp_left} and {opp_right}.",
            "No assignment remains valid if {opp_left} while {opp_right}.",
            "Unless {left} or {right}, validity fails.",
        ],
    },
}


def _format_literal(
    var: str,
    negated: bool,
    name_map: dict[str, str],
    level: int,
) -> str:
    """Format a literal at distribution level 0, 1, or 2."""
    disp = name_map.get(var, var)
    if level == 0:
        return f"{disp} is false" if negated else f"{disp} is true"
    if level == 1:
        return f"{disp} is inactive" if negated else f"{disp} is active"
    return f"{disp} is absent" if negated else f"{disp} holds"


def _validate_literal(
    lit: object,
    prop_set: set[str],
    label: str,
) -> tuple[str, bool]:
    """Validate a clause literal dict and return (var, negated)."""
    if not isinstance(lit, dict) or "var" not in lit or "negated" not in lit:
        raise ValueError(f"render_deterministic: {label} missing 'var' or 'negated'")
    var = lit["var"]
    if not isinstance(var, str) or var not in prop_set:
        raise ValueError(
            f"render_deterministic: {label} 'var' {var!r} is not in propositions"
        )
    negated = lit["negated"]
    if not isinstance(negated, bool):
        raise ValueError(f"render_deterministic: {label} 'negated' must be a bool")
    return var, negated


def _validate_and_key_clause(clause: object, prop_set: set[str]) -> str:
    """Validate a 2-SAT clause dict and return its canonical CRC32 key."""
    if not isinstance(clause, dict):
        raise ValueError("render_deterministic: every clause must be a dict")
    ctype = clause.get("type")
    if ctype == "assertion":
        var, negated = _validate_literal(clause.get("lit"), prop_set, "assertion 'lit'")
        return f"assertion:{var}:{int(negated)}"
    if ctype == "implication":
        ante_var, ante_neg = _validate_literal(
            clause.get("ante"), prop_set, "implication 'ante'"
        )
        cons_var, cons_neg = _validate_literal(
            clause.get("cons"), prop_set, "implication 'cons'"
        )
        return f"implication:{ante_var}:{int(ante_neg)}:{cons_var}:{int(cons_neg)}"
    if ctype == "disjunction":
        lits = clause.get("literals")
        if not isinstance(lits, list) or len(lits) != 2:
            raise ValueError(
                "render_deterministic: disjunction 'literals' must be a list of length 2"
            )
        v0, n0 = _validate_literal(lits[0], prop_set, "disjunction literals[0]")
        v1, n1 = _validate_literal(lits[1], prop_set, "disjunction literals[1]")
        return f"disjunction:{v0}:{int(n0)}:{v1}:{int(n1)}"
    raise ValueError(f"render_deterministic: unknown clause type {ctype!r}")


def _render_clause(
    clause: dict,
    key: str,
    name_map: dict[str, str],
    level: int,
) -> str:
    """Render a pre-validated 2-SAT clause deterministically."""
    ctype = clause["type"]
    pool = POOLS[ctype][level]
    template = pool[crc32_index(key, len(pool))]
    if ctype == "assertion":
        lit = clause["lit"]
        var, negated = lit["var"], lit["negated"]
        return template.format(
            lit=_format_literal(var, negated, name_map, level),
            opp_lit=_format_literal(var, not negated, name_map, level),
        )
    if ctype == "implication":
        ante, cons = clause["ante"], clause["cons"]
        return template.format(
            ante=_format_literal(ante["var"], ante["negated"], name_map, level),
            cons=_format_literal(cons["var"], cons["negated"], name_map, level),
            opp_cons=_format_literal(cons["var"], not cons["negated"], name_map, level),
        )
    l0, l1 = clause["literals"]
    return template.format(
        left=_format_literal(l0["var"], l0["negated"], name_map, level),
        right=_format_literal(l1["var"], l1["negated"], name_map, level),
        opp_left=_format_literal(l0["var"], not l0["negated"], name_map, level),
        opp_right=_format_literal(l1["var"], not l1["negated"], name_map, level),
    )


def _validate_render_spec(spec: dict) -> tuple[list[str], set[str], list]:
    """Validate top-level propositions and clauses for deterministic rendering."""
    if not isinstance(spec, dict):
        raise ValueError("render_deterministic: spec must be a dict")
    for key in ("propositions", "clauses"):
        if key not in spec:
            raise ValueError(
                f"render_deterministic: spec is missing required field '{key}'"
            )
    propositions = spec["propositions"]
    if not isinstance(propositions, list) or not propositions:
        raise ValueError(
            "render_deterministic: spec['propositions'] must be a non-empty list"
        )
    for prop in propositions:
        if not isinstance(prop, str) or not prop or prop.startswith("\u00ac"):
            raise ValueError(
                "render_deterministic: every proposition must be a non-empty string"
            )
    prop_set = set(propositions)
    if len(prop_set) != len(propositions):
        raise ValueError("render_deterministic: spec['propositions'] must be unique")
    clauses = spec["clauses"]
    if not isinstance(clauses, list) or not clauses:
        raise ValueError(
            "render_deterministic: spec['clauses'] must be a non-empty list"
        )
    return propositions, prop_set, clauses


def _lit_key(var: str, negated: bool) -> str:
    return f"{var}:{int(negated)}"


def _parse_lit_key(key: str) -> tuple[str, bool]:
    var, neg_flag = key.rsplit(":", 1)
    return var, neg_flag == "1"


def _canonical_grouped_clause_key(clause: dict) -> str:
    """Return orientation-invariant canonical clause key for grouped/manifest seeding."""
    ctype = clause["type"]
    if ctype == "assertion":
        lit = clause["lit"]
        return f"assertion:{_lit_key(lit['var'], lit['negated'])}"
    if ctype == "implication":
        ante, cons = clause["ante"], clause["cons"]
        return (
            f"implication:{_lit_key(ante['var'], ante['negated'])}:"
            f"{_lit_key(cons['var'], cons['negated'])}"
        )
    l0, l1 = clause["literals"]
    k0 = _lit_key(l0["var"], l0["negated"])
    k1 = _lit_key(l1["var"], l1["negated"])
    lo, hi = (k0, k1) if k0 <= k1 else (k1, k0)
    return f"disjunction:{lo}:{hi}"


def _format_literal_compact(
    var: str,
    negated: bool,
    name_map: dict[str, str],
    level: int,
) -> str:
    """Format a literal unambiguously for manifest table cells."""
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
    """Format one or more same-polarity propositions without a leading noun."""
    if len(vars_disp) == 1:
        name = vars_disp[0]
        if level == 0:
            pred = "is false" if negated else "is true"
        elif level == 1:
            pred = "is inactive" if negated else "is active"
        else:
            pred = "is absent" if negated else "holds"
        return f"{name} {pred}"
    names_prose = format_list_prose(vars_disp)
    if level == 0:
        pred = "are false" if negated else "are true"
    elif level == 1:
        pred = "are inactive" if negated else "are active"
    else:
        pred = "are absent" if negated else "hold"
    return f"{names_prose} {pred}"


def _format_assertion_sentence(
    vars_disp: list[str],
    negated: bool,
    level: int,
) -> str:
    """Format a grouped assertion sentence with proper singular/plural agreement."""
    noun = "Proposition" if len(vars_disp) == 1 else "Propositions"
    return f"{noun} {_format_polarity_fragment(vars_disp, negated, level)}."


def _format_literal_group_prose(
    lit_keys: list[str],
    name_map: dict[str, str],
    level: int,
) -> str:
    """Format a list of literals compactly by factoring shared polarity."""
    pos_disp: list[str] = []
    neg_disp: list[str] = []
    for key in lit_keys:
        var, negated = _parse_lit_key(key)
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


def _render_manifest(
    *,
    display_names: list[str],
    unused_sentence: str,
    pos_asserts: list[str],
    neg_asserts: list[str],
    grouped_imps: list[tuple[str, list[str]]],
    grouped_disjs: list[tuple[str, list[str]]],
    grouped_seed: str,
    level: int,
    name_map: dict[str, str],
) -> str:
    """Render binary_clause_logic in compact 2-column Markdown manifest layout."""
    tracked_phrase = format_entity_count_phrase(
        display_names, "tracked proposition", "tracked propositions"
    )
    intro = f"{tracked_phrase}."
    legend = (
        "Each condition entails all listed requirements "
        "('always' is unconditional, 'either' requires at least one, "
        "'unless X' requires X or all listed items)."
    )
    line1_parts = [intro, legend]
    if unused_sentence:
        line1_parts.append(unused_sentence)

    keyed_rows: list[tuple[str, list[str]]] = []
    if pos_asserts:
        ordered_pos = crc32_permute(pos_asserts, f"{grouped_seed}:fixed:pos", str)
        pos_str = ", ".join(
            _format_literal_compact(v, False, name_map, level) for v in ordered_pos
        )
        keyed_rows.append(("fixed:pos", ["always", pos_str]))
    if neg_asserts:
        ordered_neg = crc32_permute(neg_asserts, f"{grouped_seed}:fixed:neg", str)
        neg_str = ", ".join(
            _format_literal_compact(v, True, name_map, level) for v in ordered_neg
        )
        keyed_rows.append(("fixed:neg", ["always", neg_str]))
    for ante_key, cons_keys in grouped_imps:
        cond_str = _format_literal_compact(*_parse_lit_key(ante_key), name_map, level)
        req_str = ", ".join(
            _format_literal_compact(*_parse_lit_key(ck), name_map, level)
            for ck in cons_keys
        )
        keyed_rows.append((f"imp:{ante_key}", [cond_str, req_str]))
    for anchor_key, partner_keys in grouped_disjs:
        anchor_str = _format_literal_compact(*_parse_lit_key(anchor_key), name_map, level)
        if len(partner_keys) == 1:
            partner_str = _format_literal_compact(
                *_parse_lit_key(partner_keys[0]), name_map, level
            )
            keyed_rows.append(
                (
                    f"disj:{anchor_key}",
                    ["either", f"{anchor_str} or {partner_str}"],
                )
            )
        else:
            req_str = ", ".join(
                _format_literal_compact(*_parse_lit_key(pk), name_map, level)
                for pk in partner_keys
            )
            keyed_rows.append((f"disj:{anchor_key}", [f"unless {anchor_str}", req_str]))

    ordered_rows = crc32_permute(
        keyed_rows,
        f"{grouped_seed}:rows",
        lambda item: item[0],
    )
    table = format_markdown_table(
        ["Condition", "Requirement"],
        [row for _, row in ordered_rows],
    )
    return f"{' '.join(line1_parts)}\n{table}"


def _format_grouped_implication(
    ante_key: str,
    cons_keys: list[str],
    name_map: dict[str, str],
    level: int,
) -> str:
    ante_var, ante_neg = _parse_lit_key(ante_key)
    ante_phrase = _format_literal(ante_var, ante_neg, name_map, level)
    cons_text = _format_literal_group_prose(cons_keys, name_map, level)
    if level == 0:
        return f"If {ante_phrase}, {cons_text}."
    if level == 1:
        return f"When {ante_phrase}, {cons_text}."
    if len(cons_keys) == 1:
        cons_var, cons_neg = _parse_lit_key(cons_keys[0])
        opp_cons = _format_literal(cons_var, not cons_neg, name_map, level)
        return f"It is never true that {ante_phrase} while {opp_cons}."
    return f"When {ante_phrase}, valid states require that {cons_text}."


def _format_grouped_disjunction(
    anchor_key: str,
    partner_keys: list[str],
    name_map: dict[str, str],
    level: int,
) -> str:
    a_var, a_neg = _parse_lit_key(anchor_key)
    a_phrase = _format_literal(a_var, a_neg, name_map, level)
    if len(partner_keys) == 1:
        b_var, b_neg = _parse_lit_key(partner_keys[0])
        b_phrase = _format_literal(b_var, b_neg, name_map, level)
        if level == 0:
            return f"Either {a_phrase} or {b_phrase}."
        if level == 1:
            return f"Valid states ensure {a_phrase} or {b_phrase}."
        opp_a = _format_literal(a_var, not a_neg, name_map, level)
        opp_b = _format_literal(b_var, not b_neg, name_map, level)
        return f"It is never true that {opp_a} and {opp_b}."
    partner_text = _format_literal_group_prose(partner_keys, name_map, level)
    if level == 0:
        return f"Unless {a_phrase}, {partner_text}."
    if level == 1:
        return f"Unless {a_phrase}, valid states ensure {partner_text}."
    opp_a = _format_literal(a_var, not a_neg, name_map, level)
    return f"If {opp_a}, {partner_text}."


def _render_grouped(
    *,
    display_names: list[str],
    count_phrase: str,
    unused_sentence: str,
    pos_asserts: list[str],
    neg_asserts: list[str],
    grouped_imps: list[tuple[str, list[str]]],
    grouped_disjs: list[tuple[str, list[str]]],
    grouped_seed: str,
    level: int,
    name_map: dict[str, str],
) -> str:
    """Render binary_clause_logic in compact pure-prose grouped layout."""
    if len(display_names) == 1:
        suffix = (
            "which is true or false",
            "which is active or inactive",
            "which either holds or is absent",
        )[level]
        intro = f"There is {count_phrase}, {suffix}."
    else:
        suffix = (
            "each true or false",
            "each active or inactive",
            "each either holding or absent",
        )[level]
        intro = f"There are {count_phrase}, {suffix}."

    keyed_groups: list[tuple[str, str]] = []
    if pos_asserts:
        ordered_pos = crc32_permute(pos_asserts, f"{grouped_seed}:assert:pos", str)
        pos_disp = [name_map.get(v, v) for v in ordered_pos]
        keyed_groups.append(
            ("assert:pos", _format_assertion_sentence(pos_disp, False, level))
        )
    if neg_asserts:
        ordered_neg = crc32_permute(neg_asserts, f"{grouped_seed}:assert:neg", str)
        neg_disp = [name_map.get(v, v) for v in ordered_neg]
        keyed_groups.append(
            ("assert:neg", _format_assertion_sentence(neg_disp, True, level))
        )
    for ante_key, cons_keys in grouped_imps:
        keyed_groups.append(
            (
                f"imp:{ante_key}",
                _format_grouped_implication(ante_key, cons_keys, name_map, level),
            )
        )
    for anchor_key, partner_keys in grouped_disjs:
        keyed_groups.append(
            (
                f"disj:{anchor_key}",
                _format_grouped_disjunction(anchor_key, partner_keys, name_map, level),
            )
        )

    ordered_groups = crc32_permute(
        keyed_groups,
        f"{grouped_seed}:groups",
        lambda item: item[0],
    )
    sentences = [intro]
    if unused_sentence:
        sentences.append(unused_sentence)
    sentences.extend(sent for _, sent in ordered_groups)
    return " ".join(sentences)


def _render_grouped_or_manifest(
    propositions: list[str],
    clauses: list[dict],
    params: ProseParameters,
    name_map: dict[str, str],
) -> str:
    """Render binary_clause_logic in partition-blind 'grouped' or 'manifest' layout."""
    level = params.distribution_level
    grouped_seed = canonical_seed(
        "binary_clause_logic",
        [
            *[f"p:{prop}" for prop in propositions],
            *[f"c:{_canonical_grouped_clause_key(c)}" for c in clauses],
        ],
    )

    used_props: set[str] = set()
    pos_asserts: list[str] = []
    neg_asserts: list[str] = []
    imp_edges: list[tuple[str, str]] = []
    disj_edges: list[tuple[str, str]] = []

    for clause in clauses:
        ctype = clause["type"]
        if ctype == "assertion":
            lit = clause["lit"]
            var, negated = lit["var"], lit["negated"]
            used_props.add(var)
            if negated:
                neg_asserts.append(var)
            else:
                pos_asserts.append(var)
        elif ctype == "implication":
            ante, cons = clause["ante"], clause["cons"]
            used_props.add(ante["var"])
            used_props.add(cons["var"])
            imp_edges.append(
                (
                    _lit_key(ante["var"], ante["negated"]),
                    _lit_key(cons["var"], cons["negated"]),
                )
            )
        else:
            l0, l1 = clause["literals"]
            used_props.add(l0["var"])
            used_props.add(l1["var"])
            disj_edges.append(
                (
                    _lit_key(l0["var"], l0["negated"]),
                    _lit_key(l1["var"], l1["negated"]),
                )
            )

    display_names = [name_map.get(prop, prop) for prop in propositions]
    count_phrase = format_entity_count_phrase(display_names, "proposition", "propositions")

    unused_raw = [p for p in propositions if p not in used_props]
    unused_ordered = crc32_permute(unused_raw, f"{grouped_seed}:unused", str)
    unused_disp = [name_map.get(p, p) for p in unused_ordered]
    unused_sentence = ""
    if len(unused_disp) == 1:
        unused_sentence = (
            f"Proposition {unused_disp[0]} has no direct rules and may take either value."
        )
    elif unused_disp:
        unused_sentence = (
            f"Propositions {format_list_prose(unused_disp)} have no direct rules "
            f"and may take either value."
        )

    grouped_imps = group_directed_edges(imp_edges, f"{grouped_seed}:imp")
    grouped_disjs = group_undirected_edges(disj_edges, f"{grouped_seed}:disj")

    if params.layout == "manifest":
        return _render_manifest(
            display_names=display_names,
            unused_sentence=unused_sentence,
            pos_asserts=pos_asserts,
            neg_asserts=neg_asserts,
            grouped_imps=grouped_imps,
            grouped_disjs=grouped_disjs,
            grouped_seed=grouped_seed,
            level=level,
            name_map=name_map,
        )
    return _render_grouped(
        display_names=display_names,
        count_phrase=count_phrase,
        unused_sentence=unused_sentence,
        pos_asserts=pos_asserts,
        neg_asserts=neg_asserts,
        grouped_imps=grouped_imps,
        grouped_disjs=grouped_disjs,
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
    """Render a binary_clause_logic spec deterministically at distribution_level 0..2."""
    del theme_data
    level = params.distribution_level
    if level not in (0, 1, 2):
        raise UnsupportedParameterCombinationError(
            f"No sentence pool for theory='binary_clause_logic', "
            f"distribution_level={level}."
        )
    propositions, prop_set, clauses = _validate_render_spec(spec)
    keyed_clauses = [
        (clause, _validate_and_key_clause(clause, prop_set)) for clause in clauses
    ]
    if params.layout != "flat":
        return _render_grouped_or_manifest(propositions, clauses, params, name_map)
    seed = canonical_seed(
        "binary_clause_logic",
        [
            *[f"p:{prop}" for prop in propositions],
            *[f"c:{key}" for _, key in keyed_clauses],
        ],
    )
    display_names = [name_map.get(str(prop), str(prop)) for prop in propositions]
    if len(display_names) == 1:
        names_text = display_names[0]
    elif len(display_names) == 2:
        names_text = f"{display_names[0]} and {display_names[1]}"
    else:
        names_text = f"{', '.join(display_names[:-1])}, and {display_names[-1]}"
    sentences = [
        f"The tracked propositions are {names_text}, each taking a truth value."
    ]
    for clause, key in crc32_permute(keyed_clauses, seed, lambda item: item[1]):
        sentences.append(_render_clause(clause, key, name_map, level))
    return " ".join(sentences)
