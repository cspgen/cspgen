"""Deterministic L0-L2 prose renderer for step_precedence (T2.1)."""

from __future__ import annotations

from prose.prose_params import ProseParameters, UnsupportedParameterCombinationError
from prose.renderers._layout import (
    format_entity_count_phrase,
    format_isolated_sentence,
    format_list_prose,
    format_markdown_table,
    group_directed_edges,
)
from prose.renderers._ordering import canonical_seed, crc32_index, crc32_permute
from theories.step_precedence.valid_state import validate_semantics

POOLS: dict[int, list[str]] = {
    0: [
        "{a} must complete before {b} can begin.",
        "{a} must be finished before {b} starts.",
        "{a} is required before {b}.",
    ],
    1: [
        "{a} unlocks the path for {b}.",
        "{a} furnishes the foundation on which {b} proceeds.",
        "{a} supplies what {b} consumes.",
        "{a} paves the way for {b} to follow.",
        "{b} waits until {a} has wrapped up.",
        "Only after {a} clears does {b} move forward.",
    ],
    2: [
        "{b} is unable to commence while {a} remains unfinished.",
        "{b} remains unavailable until {a} finishes.",
        "{b} fails to proceed in a state where {a} is outstanding.",
        "Starting {b} is not permitted before {a} concludes.",
        "While {a} remains pending, {b} stays blocked.",
        "{b} remains held back as long as {a} stays unfinished.",
    ],
}


def _render_grouped_or_manifest(
    *,
    entities: list,
    pairs: list,
    seed: str,
    params: ProseParameters,
    name_map: dict[str, str],
    latent_entity_set: bool,
) -> str:
    """Render step_precedence in partition-blind 'grouped' or 'manifest' layout."""
    entities_str = [str(ent) for ent in entities]

    if not pairs:
        ordered_all = crc32_permute(entities_str, f"{seed}:entities", str)
        ordered_disp = [name_map.get(e, e) for e in ordered_all]
        if len(ordered_disp) == 1:
            if latent_entity_set:
                return (
                    f"The candidate task to filter and order is {ordered_disp[0]}. "
                    f"There are no ordering dependencies."
                )
            return (
                f"The task to order is {ordered_disp[0]}. "
                f"There are no ordering dependencies."
            )
        if latent_entity_set:
            return (
                f"The candidate tasks to filter and order are "
                f"{format_list_prose(ordered_disp)}. "
                f"There are no ordering dependencies."
            )
        return (
            f"The tasks to order are {format_list_prose(ordered_disp)}. "
            f"There are no ordering dependencies."
        )

    intro = ""
    if entities_str:
        disp_entities = [name_map.get(e, e) for e in entities_str]
        count_phrase = format_entity_count_phrase(disp_entities, "task", "tasks")
        if latent_entity_set:
            intro = f"The candidate tasks to filter and order cover {count_phrase}."
        else:
            intro = f"The ordering covers {count_phrase}."

    dep_endpoints = {str(x) for a, b in pairs for x in (a, b)}
    isolated_raw = [e for e in entities_str if e not in dep_endpoints]
    isolated_ordered = crc32_permute(isolated_raw, f"{seed}:isolated", str)
    isolated_disp = [name_map.get(e, e) for e in isolated_ordered]
    isolated_sentence = format_isolated_sentence(
        isolated_disp, "task", "tasks", "ordering dependencies"
    )

    grouped_deps = group_directed_edges([(str(a), str(b)) for a, b in pairs], seed)

    if params.layout == "manifest":
        line1_parts: list[str] = []
        if intro:
            line1_parts.append(intro)
        if isolated_sentence:
            line1_parts.append(isolated_sentence)
        if not line1_parts:
            line1_parts.append("Task ordering requirements are listed below.")
        rows = [
            (
                name_map.get(src_raw, src_raw),
                ", ".join(name_map.get(dst_raw, dst_raw) for dst_raw in dst_raws),
            )
            for src_raw, dst_raws in grouped_deps
        ]
        table = format_markdown_table(["Task", "Must precede"], rows)
        return f"{' '.join(line1_parts)}\n{table}"

    level = params.distribution_level
    sentences: list[str] = []
    if intro:
        sentences.append(intro)
    if isolated_sentence:
        sentences.append(isolated_sentence)

    for src_raw, dst_raws in grouped_deps:
        u = name_map.get(src_raw, src_raw)
        targets = [name_map.get(dst_raw, dst_raw) for dst_raw in dst_raws]
        targets_prose = format_list_prose(targets)
        if level == 0:
            sentences.append(f"{u} must precede {targets_prose}.")
        elif level == 1:
            sentences.append(f"{u} is required before {targets_prose}.")
        elif len(targets) == 1:
            sentences.append(f"{targets[0]} waits until {u} finishes.")
        else:
            sentences.append(f"{targets_prose} wait until {u} finishes.")

    return " ".join(sentences)


def render(
    spec: dict,
    params: ProseParameters,
    name_map: dict[str, str],
    theme_data: dict | None = None,
) -> str:
    """Render a step_precedence spec deterministically at distribution_level 0..2."""
    latent_entity_set = bool((theme_data or {}).get("latent_entity_set"))
    validate_semantics(spec)
    if params.distribution_level not in POOLS:
        raise UnsupportedParameterCombinationError(
            f"No sentence pool for theory='step_precedence', "
            f"distribution_level={params.distribution_level}."
        )
    if "dependencies" not in spec:
        raise ValueError("render_deterministic: spec is missing required field 'dependencies'")
    pairs = spec["dependencies"]
    entities = spec.get("entities") or []
    if not pairs and not entities:
        raise ValueError("render_deterministic: spec['dependencies'] is empty - no sentences to render")

    seed = canonical_seed(
        "step_precedence",
        [
            *[f"ent:{ent}" for ent in entities],
            *[f"dep:{a}:{b}" for a, b in pairs],
        ],
    )
    if params.layout != "flat":
        return _render_grouped_or_manifest(
            entities=entities,
            pairs=pairs,
            seed=seed,
            params=params,
            name_map=name_map,
            latent_entity_set=latent_entity_set,
        )

    pool = POOLS[params.distribution_level]
    sentences: list[str] = []
    if entities:
        names = [name_map.get(str(ent), str(ent)) for ent in entities]
        intro = (
            f"The candidate tasks to filter and order are {', '.join(names)}."
            if latent_entity_set
            else f"The tasks to order are {', '.join(names)}."
        )
        sentences.append(intro)
    for raw_a, raw_b in crc32_permute(pairs, seed, lambda p: f"{p[0]}:{p[1]}"):
        template = pool[crc32_index(f"{raw_a}:{raw_b}", len(pool))]
        a = name_map.get(raw_a, raw_a)
        b = name_map.get(raw_b, raw_b)
        sentences.append(template.format(a=a, b=b))

    return " ".join(sentences)
