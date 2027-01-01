"""Deterministic L0-L2 prose renderer for pair_exclusion (T1.2a)."""

from __future__ import annotations

from prose.prose_params import ProseParameters, UnsupportedParameterCombinationError
from prose.renderers._layout import (
    format_entity_count_phrase,
    format_isolated_sentence,
    format_list_prose,
    format_markdown_table,
    group_undirected_edges,
)
from prose.renderers._ordering import canonical_seed, crc32_index, crc32_permute
from theories.pair_exclusion.valid_state import validate_semantics

POOLS: dict[int, list[str]] = {
    0: [
        "{u} and {v} may not be left alone together.",
        "Leaving {u} alone with {v} is not allowed.",
        "{u} and {v} must be kept apart when unsupervised.",
    ],
    1: [
        "{u} and {v} become dangerous to one another when unattended.",
        "{u} and {v} grow hostile toward one another without supervision.",
        "{u} becomes dangerous in the presence of {v} without supervision.",
        "{u} threatens the safety of {v} whenever supervision is absent.",
        "Leaving {u} alongside {v} unguarded creates immediate danger.",
        "Without supervision, {u} and {v} clash dangerously.",
    ],
    2: [
        "{u} is never left unsupervised in the presence of {v}.",
        "{u} is unable to remain unattended alongside {v}.",
        "{u} is not permitted alongside {v} unless supervised.",
        "No safe state keeps {u} and {v} unattended together.",
        "Leaving {u} alone with {v} fails to keep them safe.",
        "Unattended contact between {u} and {v} is excluded at all locations.",
    ],
}

CAPACITY_POOLS: dict[int, list[str]] = {
    1: [
        ", taking at most {capacity} of them on each crossing.",
        ", with space for up to {capacity} of them per trip.",
        ", carrying at most {capacity} of them at a time.",
    ],
    2: [
        ", never taking more than {capacity} of them on a single passage.",
        ", unable to carry more than {capacity} of them in one crossing.",
        ", never carrying more than {capacity} of them on any single passage.",
    ],
}


# The manifest table only lists pairs, so its header must state the safety rule itself.
_MANIFEST_SAFETY_RULES: dict[int, str] = {
    0: "no listed pair may be left together on either bank without {escort}.",
    1: (
        "the members of a listed pair become dangerous to one another whenever "
        "they share a bank without {escort}."
    ),
    2: "no safe state leaves a listed pair together on either bank without {escort}.",
}

_BANK_LABELS: dict[str, str] = {
    "L": "left bank",
    "R": "right bank",
}


def _resolve_bank_map(
    spec: dict,
    field: str,
    objects: list,
    default_bank: str,
) -> dict[str, str]:
    if field not in spec:
        return {o: default_bank for o in objects}
    raw_map = spec[field]
    if not isinstance(raw_map, dict):
        raise ValueError(
            f"render_deterministic: spec['{field}'] must be a dict, got {type(raw_map).__name__}"
        )
    try:
        obj_set = set(objects)
    except TypeError as err:
        raise ValueError(
            f"render_deterministic: spec['objects'] contains unhashable element: {err}"
        ) from err
    extra = set(raw_map.keys()) - obj_set
    if extra:
        raise ValueError(
            f"render_deterministic: spec['{field}'] contains unknown object(s): "
            f"{sorted(extra, key=str)}"
        )
    resolved: dict[str, str] = {}
    for obj in objects:
        if obj not in raw_map:
            raise ValueError(
                f"render_deterministic: spec['{field}'] is missing object {obj!r}"
            )
        bank = raw_map[obj]
        if not isinstance(bank, str) or bank not in _BANK_LABELS:
            raise ValueError(
                f"render_deterministic: spec['{field}'][{obj!r}] must be 'L' or 'R', got {bank!r}"
            )
        resolved[obj] = bank
    return resolved


def _render_bank_sentence(
    spec: dict,
    objects: list,
    escort_name: str,
    name_map: dict[str, str],
    *,
    latent_entity_set: bool,
) -> str:
    """Render concise start/goal bank assignments (uniform or per-entity)."""
    start_map = _resolve_bank_map(spec, "start", objects, "L")
    goal_map = _resolve_bank_map(spec, "goal", objects, "R")
    if not objects:
        return ""

    start_banks = {start_map[o] for o in objects}
    goal_banks = {goal_map[o] for o in objects}
    group_subject = (
        f"{escort_name} and every active item"
        if latent_entity_set
        else f"{escort_name} and all passengers"
    )

    if len(start_banks) == 1 and len(goal_banks) == 1:
        start_label = _BANK_LABELS[next(iter(start_banks))]
        goal_label = _BANK_LABELS[next(iter(goal_banks))]
        return (
            f"{group_subject} start on the {start_label} "
            f"and need to reach the {goal_label}."
        )

    parts: list[str] = []
    if len(start_banks) == 1:
        start_label = _BANK_LABELS[next(iter(start_banks))]
        parts.append(f"{group_subject} start on the {start_label}.")
    else:
        left_start = [name_map.get(o, o) for o in objects if start_map[o] == "L"]
        right_start = [name_map.get(o, o) for o in objects if start_map[o] == "R"]
        left_verb = "is" if len(left_start) == 1 else "are"
        right_verb = "is" if len(right_start) == 1 else "are"
        parts.append(
            f"Initially, {', '.join(left_start)} {left_verb} on the left bank "
            f"while {', '.join(right_start)} {right_verb} on the right bank."
        )

    if len(goal_banks) == 1:
        goal_label = _BANK_LABELS[next(iter(goal_banks))]
        parts.append(f"{group_subject} need to reach the {goal_label}.")
    else:
        left_goal = [name_map.get(o, o) for o in objects if goal_map[o] == "L"]
        right_goal = [name_map.get(o, o) for o in objects if goal_map[o] == "R"]
        left_need = "needs" if len(left_goal) == 1 else "need"
        right_need = "needs" if len(right_goal) == 1 else "need"
        parts.append(
            f"At the end, {', '.join(left_goal)} {left_need} to be on the left bank "
            f"while {', '.join(right_goal)} {right_need} to be on the right bank."
        )

    return " ".join(parts)


def _render_bank_sentence_grouped(
    spec: dict,
    objects: list,
    escort_name: str,
    name_map: dict[str, str],
    grouped_seed: str,
    *,
    latent_entity_set: bool,
) -> str:
    """Render compact, input-order-invariant bank assignments for grouped/manifest."""
    start_map = _resolve_bank_map(spec, "start", objects, "L")
    goal_map = _resolve_bank_map(spec, "goal", objects, "R")
    if not objects:
        return ""

    start_banks = {start_map[o] for o in objects}
    goal_banks = {goal_map[o] for o in objects}
    group_subject = (
        f"{escort_name} and every active item"
        if latent_entity_set
        else f"{escort_name} and all passengers"
    )
    if len(start_banks) == 1 and len(goal_banks) == 1:
        start_label = _BANK_LABELS[next(iter(start_banks))]
        goal_label = _BANK_LABELS[next(iter(goal_banks))]
        return (
            f"{group_subject} start on the {start_label} "
            f"and need to reach the {goal_label}."
        )

    parts: list[str] = []
    if len(start_banks) == 1:
        start_label = _BANK_LABELS[next(iter(start_banks))]
        parts.append(f"{group_subject} start on the {start_label}.")
    else:
        left_start_raw = crc32_permute(
            [o for o in objects if start_map[o] == "L"],
            f"{grouped_seed}:start:L",
            str,
        )
        right_start_raw = crc32_permute(
            [o for o in objects if start_map[o] == "R"],
            f"{grouped_seed}:start:R",
            str,
        )
        left_start = [name_map.get(o, o) for o in left_start_raw]
        right_start = [name_map.get(o, o) for o in right_start_raw]
        left_verb = "is" if len(left_start) == 1 else "are"
        right_verb = "is" if len(right_start) == 1 else "are"
        parts.append(
            f"Initially, {', '.join(left_start)} {left_verb} on the left bank "
            f"while {', '.join(right_start)} {right_verb} on the right bank."
        )

    if len(goal_banks) == 1:
        goal_label = _BANK_LABELS[next(iter(goal_banks))]
        parts.append(f"{group_subject} need to reach the {goal_label}.")
    else:
        left_goal_raw = crc32_permute(
            [o for o in objects if goal_map[o] == "L"],
            f"{grouped_seed}:goal:L",
            str,
        )
        right_goal_raw = crc32_permute(
            [o for o in objects if goal_map[o] == "R"],
            f"{grouped_seed}:goal:R",
            str,
        )
        left_goal = [name_map.get(o, o) for o in left_goal_raw]
        right_goal = [name_map.get(o, o) for o in right_goal_raw]
        left_need = "needs" if len(left_goal) == 1 else "need"
        right_need = "needs" if len(right_goal) == 1 else "need"
        parts.append(
            f"At the end, {', '.join(left_goal)} {left_need} to be on the left bank "
            f"while {', '.join(right_goal)} {right_need} to be on the right bank."
        )

    return " ".join(parts)


def _render_grouped_or_manifest(
    spec: dict,
    params: ProseParameters,
    name_map: dict[str, str],
    *,
    escort_raw: str,
    escort_name: str,
    capacity: int,
    objects: list,
    pairs: list,
    vessel_phrase: str,
    latent_bounds: dict[str, str],
    latent_entity_set: bool,
) -> str:
    """Render pair_exclusion in partition-blind 'grouped' or 'manifest' layout."""
    level = params.distribution_level
    grouped_seed_parts = [
        *[f"obj:{o}" for o in objects],
        f"escort:{escort_raw}",
        *[f"pred:{min(str(a), str(b))}:{max(str(a), str(b))}" for a, b in pairs],
    ]
    if "capacity" not in latent_bounds:
        grouped_seed_parts.append(f"cap:{capacity}")
    grouped_seed = canonical_seed("pair_exclusion", grouped_seed_parts)

    if "capacity" in latent_bounds:
        cap_clause = f", and can carry up to {latent_bounds['capacity']} at a time."
    elif level in CAPACITY_POOLS:
        cap_pool = CAPACITY_POOLS[level]
        cap_clause = cap_pool[crc32_index(f"{grouped_seed}:cap", len(cap_pool))].format(
            capacity=capacity
        )
    else:
        cap_clause = f", and can carry at most {capacity} of them at a time."

    passengers_raw = [o for o in objects if o != escort_raw]
    disp_passengers = [name_map.get(o, o) for o in passengers_raw]
    if disp_passengers:
        if latent_entity_set:
            count_phrase = format_entity_count_phrase(
                disp_passengers, "candidate item", "candidate items"
            )
            preamble = (
                f"{escort_name} may transport active items selected from {count_phrase}"
                f"{vessel_phrase}{cap_clause}"
            )
        else:
            count_phrase = format_entity_count_phrase(
                disp_passengers, "passenger", "passengers"
            )
            preamble = (
                f"{escort_name} is transporting {count_phrase}"
                f"{vessel_phrase}{cap_clause}"
            )
    elif latent_entity_set:
        preamble = f"{escort_name} may transport active items{vessel_phrase}{cap_clause}"
    else:
        preamble = (
            f"{escort_name} is transporting the listed passengers"
            f"{vessel_phrase}{cap_clause}"
        )

    bank_sentence = _render_bank_sentence_grouped(
        spec,
        objects,
        escort_name,
        name_map,
        grouped_seed,
        latent_entity_set=latent_entity_set,
    )

    pred_endpoints = {str(x) for a, b in pairs for x in (a, b)}
    isolated_raw = [str(o) for o in passengers_raw if str(o) not in pred_endpoints]
    isolated_ordered = crc32_permute(isolated_raw, f"{grouped_seed}:isolated", str)
    isolated_disp = [name_map.get(o, o) for o in isolated_ordered]
    iso_singular, iso_plural = (
        ("candidate item", "candidate items")
        if latent_entity_set
        else ("passenger", "passengers")
    )
    isolated_sentence = format_isolated_sentence(
        isolated_disp, iso_singular, iso_plural, "unattended conflicts"
    )

    grouped_edges = group_undirected_edges(
        [(str(a), str(b)) for a, b in pairs],
        grouped_seed,
    )
    escort_label = escort_name if escort_name else "supervision"

    if params.layout == "manifest":
        line1_parts = [preamble]
        if bank_sentence:
            line1_parts.append(bank_sentence)
        if isolated_sentence:
            line1_parts.append(isolated_sentence)
        safety_rule = _MANIFEST_SAFETY_RULES[level].format(escort=escort_label)
        line1_parts.append(f"Each conflict pair is listed once below, and {safety_rule}")
        rows = [
            (
                name_map.get(anchor_raw, anchor_raw),
                ", ".join(name_map.get(p, p) for p in partner_raws),
            )
            for anchor_raw, partner_raws in grouped_edges
        ]
        table = format_markdown_table(
            ["Item", f"Conflicts without {escort_label}"],
            rows,
        )
        return f"{' '.join(line1_parts)}\n{table}"

    sentences = [preamble]
    if bank_sentence:
        sentences.append(bank_sentence)
    if isolated_sentence:
        sentences.append(isolated_sentence)

    for anchor_raw, partner_raws in grouped_edges:
        u = name_map.get(anchor_raw, anchor_raw)
        partners = [name_map.get(p, p) for p in partner_raws]
        partners_or = format_list_prose(partners, conjunction="or")
        if level == 0:
            sentences.append(
                f"Without {escort_label}, {u} may not be left unattended "
                f"with {partners_or}."
            )
        elif level == 1:
            sentences.append(
                f"Left unsupervised by {escort_label}, {u} clashes with {partners_or}."
            )
        else:
            sentences.append(
                f"Without {escort_label}, {u} is never safe alongside {partners_or}."
            )

    return " ".join(sentences)


def render(
    spec: dict,
    params: ProseParameters,
    name_map: dict[str, str],
    theme_data: dict | None = None,
) -> str:
    """Render a pair_exclusion spec deterministically at distribution_level 0..2."""
    validate_semantics(spec)
    level = params.distribution_level
    if level not in POOLS:
        raise UnsupportedParameterCombinationError(
            f"No sentence pool for theory='pair_exclusion', "
            f"distribution_level={level}."
        )
    if "predation" not in spec:
        raise ValueError("render_deterministic: spec is missing required field 'predation'")
    pairs = spec["predation"]
    if not pairs:
        raise ValueError("render_deterministic: spec['predation'] is empty - no sentences to render")

    escort_raw = spec.get("escort", "")
    escort_name = name_map.get(escort_raw, escort_raw)
    capacity = spec.get("capacity", 1)
    objects = spec.get("objects", [])
    passengers = [name_map.get(o, o) for o in objects if o != escort_raw]
    transport_noun = (theme_data or {}).get("transport_noun", "")
    vessel_phrase = f" using the {transport_noun.lower()}" if transport_noun else ""
    latent_bounds: dict[str, str] = (theme_data or {}).get("latent_bounds") or {}
    latent_entity_set = bool((theme_data or {}).get("latent_entity_set"))

    if params.layout != "flat":
        return _render_grouped_or_manifest(
            spec,
            params,
            name_map,
            escort_raw=escort_raw,
            escort_name=escort_name,
            capacity=capacity,
            objects=objects,
            pairs=pairs,
            vessel_phrase=vessel_phrase,
            latent_bounds=latent_bounds,
            latent_entity_set=latent_entity_set,
        )

    seed_parts = [
        *[f"obj:{o}" for o in objects],
        f"escort:{escort_raw}",
        *[f"pred:{a}:{b}" for a, b in pairs],
    ]
    if "capacity" not in latent_bounds:
        seed_parts.append(f"cap:{capacity}")
    seed = canonical_seed("pair_exclusion", seed_parts)

    if "capacity" in latent_bounds:
        cap_clause = f", and can carry up to {latent_bounds['capacity']} at a time."
    elif level in CAPACITY_POOLS:
        cap_pool = CAPACITY_POOLS[level]
        cap_clause = cap_pool[crc32_index(f"{seed}:cap", len(cap_pool))].format(
            capacity=capacity
        )
    else:
        cap_clause = f", and can carry at most {capacity} of them at a time."
    if latent_entity_set:
        preamble = (
            f"{escort_name} may transport active items selected from {', '.join(passengers)}"
            f"{vessel_phrase}{cap_clause}"
        )
    else:
        preamble = (
            f"{escort_name} is transporting {', '.join(passengers)}{vessel_phrase}"
            f"{cap_clause}"
        )

    bank_sentence = _render_bank_sentence(
        spec,
        objects,
        escort_name,
        name_map,
        latent_entity_set=latent_entity_set,
    )

    pool = POOLS[level]
    ordered_pairs = crc32_permute(pairs, seed, lambda p: f"{p[0]}:{p[1]}")
    sentences = [preamble]
    if bank_sentence:
        sentences.append(bank_sentence)
    for raw_u, raw_v in ordered_pairs:
        template = pool[crc32_index(f"{raw_u}:{raw_v}", len(pool))]
        u = name_map.get(raw_u, raw_u)
        v = name_map.get(raw_v, raw_v)
        sentences.append(template.format(u=u, v=v))

    return " ".join(sentences)
