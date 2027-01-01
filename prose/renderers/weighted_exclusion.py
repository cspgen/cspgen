"""Deterministic L0-L2 prose renderer for weighted_exclusion (T1.2b)."""

from __future__ import annotations

import math

from prose.prose_params import ProseParameters, UnsupportedParameterCombinationError
from prose.renderers._layout import (
    format_entity_count_phrase,
    format_list_prose,
    format_markdown_table,
    group_undirected_edges,
)
from prose.renderers._ordering import canonical_seed, crc32_index, crc32_permute
from theories.weighted_exclusion.valid_state import validate_semantics

POOLS: dict[int, list[str]] = {
    0: [
        "{u} and {v} are in conflict, so at least one of them must be selected.",
        "There is a conflict between {u} and {v} that requires picking {u} or {v}.",
        "{u} and {v} conflict with one another, and at least one of the two must be chosen.",
    ],
    1: [
        "{u} clashes directly with {v}, so retiring either {u} or {v} settles the clash.",
        "Friction arises whenever {u} and {v} both remain active, making it necessary to select {u} or {v}.",
        "{u} interferes with {v}, and selecting either {u} or {v} removes the interference.",
        "{v} is incompatible with {u}, so choosing either {u} or {v} clears the clash.",
        "Active overlap between {u} and {v} resolves only when {u} or {v} is picked.",
        "Keeping {u} and {v} compatible requires selecting at least one of {u} or {v}.",
    ],
    2: [
        "The clash between {u} and {v} does not disappear if neither {u} nor {v} is chosen.",
        "Leaving both {u} and {v} unselected fails to resolve the interference between them.",
        "Without selecting at least one of {u} or {v}, their conflict remains unresolved.",
        "Given the clash between {u} and {v}, no valid selection skips both of them.",
        "Omitting both {u} and {v} fails to clear the incompatibility between them.",
        "Choosing neither {u} nor {v} leaves their conflict unsettled.",
    ],
}

BUDGET_POOLS: dict[int, list[str]] = {
    1: [
        "The total weight of the selected items may be at most {budget}, ",
        "Combined weights of the chosen items stay within {budget}, ",
        "Selected items carry an aggregate weight no greater than {budget}, ",
    ],
    2: [
        "No valid choice allows the combined weight of selected items to exceed {budget}, ",
        "The total weight of selected items is never permitted above {budget}, ",
        "Choosing items whose weights sum to more than {budget} fails to satisfy the limit, ",
    ],
}

_GROUPED_CONFLICT_TEMPLATES: dict[int, str] = {
    0: "Item {u} conflicts with {partners}.",
    1: "Item {u} clashes with {partners}.",
    2: "Item {u} is incompatible with {partners}.",
}

_REQUIRED_KEYS = ("entities", "conflicts", "weights", "budget")


def _format_number(val: int | float) -> str:
    """Format an integer or finite float without a trailing '.0'."""
    if isinstance(val, int) and not isinstance(val, bool):
        return str(val)
    if float(val).is_integer():
        return str(int(val))
    return f"{val:g}"


def _validate_render_spec(spec: dict) -> tuple[list, list, dict, int | float]:
    """Validate required fields and numeric invariants for deterministic rendering."""
    for key in _REQUIRED_KEYS:
        if key not in spec:
            raise ValueError(
                f"render_deterministic: spec is missing required field '{key}'"
            )

    entities = spec["entities"]
    if not isinstance(entities, list) or not entities:
        raise ValueError(
            "render_deterministic: spec['entities'] must be a non-empty list"
        )

    conflicts = spec["conflicts"]
    if not isinstance(conflicts, list):
        raise ValueError("render_deterministic: spec['conflicts'] must be a list")

    weights = spec["weights"]
    if not isinstance(weights, dict):
        raise ValueError("render_deterministic: spec['weights'] must be a dict")

    for ent in entities:
        if ent not in weights:
            raise ValueError(
                f"render_deterministic: missing weight for entity {ent!r}"
            )
        w = weights[ent]
        if (
            isinstance(w, bool)
            or not isinstance(w, (int, float))
            or not math.isfinite(w)
            or w <= 0
        ):
            raise ValueError(
                f"render_deterministic: weight for {ent!r} must be finite and > 0, got {w!r}"
            )

    budget = spec["budget"]
    if (
        isinstance(budget, bool)
        or not isinstance(budget, (int, float))
        or not math.isfinite(budget)
        or budget < 0
    ):
        raise ValueError(
            f"render_deterministic: spec['budget'] must be finite and >= 0, got {budget!r}"
        )

    return entities, conflicts, weights, budget


def render(
    spec: dict,
    params: ProseParameters,
    name_map: dict[str, str],
    theme_data: dict | None = None,
) -> str:
    """Render a weighted_exclusion spec deterministically at distribution_level 0..2."""
    validate_semantics(spec)
    level = params.distribution_level
    if level not in POOLS:
        raise UnsupportedParameterCombinationError(
            f"No sentence pool for theory='weighted_exclusion', "
            f"distribution_level={level}."
        )

    entities, conflicts, weights, budget = _validate_render_spec(spec)
    for conflict in conflicts:
        if not isinstance(conflict, (list, tuple)) or len(conflict) != 2:
            raise ValueError(
                f"render_deterministic: conflict must be a 2-element pair, got {conflict!r}"
            )

    budget_str = _format_number(budget)
    latent_bounds: dict[str, str] = (theme_data or {}).get("latent_bounds") or {}
    seed_parts = [
        *[f"ent:{ent}" for ent in entities],
        *[f"w:{ent}:{_format_number(weights[ent])}" for ent in entities],
        *[
            f"c:{min(str(u), str(v))}:{max(str(u), str(v))}"
            for u, v in conflicts
        ],
    ]
    if "budget" not in latent_bounds:
        seed_parts.append(f"budget:{budget_str}")
    seed = canonical_seed("weighted_exclusion", seed_parts)

    if "budget" in latent_bounds:
        budget_clause = (
            f"The total weight of the selected items must stay within {latent_bounds['budget']}, "
        )
    elif level in BUDGET_POOLS:
        b_pool = BUDGET_POOLS[level]
        budget_clause = b_pool[crc32_index(f"{seed}:budget", len(b_pool))].format(
            budget=budget_str
        )
    else:
        budget_clause = f"The total weight of the selected items may be at most {budget_str}, "
    budget_rule_sentence = (
        f"{budget_clause}"
        "and every conflicting pair requires selecting at least one of its two members."
    )

    if params.layout == "flat":
        display_names = [name_map.get(str(ent), str(ent)) for ent in entities]
        sentences = [f"The available items are {', '.join(display_names)}."]
        for ent in entities:
            disp = name_map.get(str(ent), str(ent))
            sentences.append(f"{disp} has weight {_format_number(weights[ent])}.")

        sentences.append(budget_rule_sentence)

        if not conflicts:
            sentences.append("There are no conflicts among these items.")
            return " ".join(sentences)

        pool = POOLS[level]
        ordered_conflicts = crc32_permute(conflicts, seed, lambda c: f"{c[0]}:{c[1]}")
        for raw_u, raw_v in ordered_conflicts:
            template = pool[crc32_index(f"{raw_u}:{raw_v}", len(pool))]
            u = name_map.get(str(raw_u), str(raw_u))
            v = name_map.get(str(raw_v), str(raw_v))
            sentences.append(template.format(u=u, v=v))

        return " ".join(sentences)

    def _disp(raw: object) -> str:
        raw_s = str(raw)
        return name_map.get(raw_s, raw_s)

    ordered_entities = crc32_permute(entities, f"{seed}:entities", str)
    disp_entities = [_disp(ent) for ent in ordered_entities]
    count_phrase = format_entity_count_phrase(disp_entities, "item", "items")
    str_conflicts: list[tuple[str, str]] = [(str(u), str(v)) for u, v in conflicts]

    if params.layout == "grouped":
        sentences = [f"The available items consist of {count_phrase}."]
        if len(ordered_entities) == 1:
            ent = ordered_entities[0]
            sentences.append(f"Item {_disp(ent)} has weight {_format_number(weights[ent])}.")
        else:
            weight_items = [
                f"{_disp(ent)} ({_format_number(weights[ent])})"
                for ent in ordered_entities
            ]
            sentences.append(f"Item weights are {format_list_prose(weight_items)}.")
        sentences.append(budget_rule_sentence)
        if not str_conflicts:
            sentences.append("There are no conflicts among these items.")
            return " ".join(sentences)
        conflict_tpl = _GROUPED_CONFLICT_TEMPLATES[level]
        for anchor, partners in group_undirected_edges(str_conflicts, seed):
            partners_prose = format_list_prose([_disp(p) for p in partners])
            sentences.append(conflict_tpl.format(u=_disp(anchor), partners=partners_prose))
        return " ".join(sentences)

    if params.layout == "manifest":
        header_parts = [f"Available items ({count_phrase}).", budget_rule_sentence]
        if not str_conflicts:
            header_parts.append("There are no conflicts among these items.")
            rows = [
                [_disp(ent), _format_number(weights[ent])]
                for ent in ordered_entities
            ]
            table = format_markdown_table(["Item", "Weight"], rows)
            return f"{' '.join(header_parts)}\n{table}"
        header_parts.append("Each symmetric conflict pair is listed once below.")
        anchor_map: dict[str, list[str]] = {
            anchor: partners
            for anchor, partners in group_undirected_edges(str_conflicts, seed)
        }
        rows = [
            [
                _disp(ent),
                _format_number(weights[ent]),
                ", ".join(_disp(p) for p in anchor_map[str(ent)])
                if str(ent) in anchor_map
                else "-",
            ]
            for ent in ordered_entities
        ]
        table = format_markdown_table(
            ["Item", "Weight", "Conflicts (listed once)"],
            rows,
        )
        return f"{' '.join(header_parts)}\n{table}"

    raise UnsupportedParameterCombinationError(
        f"Unsupported prose layout: {params.layout!r}."
    )
