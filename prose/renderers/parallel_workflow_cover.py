"""Deterministic L0-L2 prose renderer for parallel_workflow_cover (T2.2b)."""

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

POOLS: dict[int, list[str]] = {
    0: [
        "{a} must complete before {b} can start.",
        "{a} must finish before {b} begins.",
        "{b} depends on the prior completion of {a}.",
    ],
    1: [
        "{a} hands off its output to {b}.",
        "{a} unlocks the stage where {b} runs.",
        "{b} waits for the result produced by {a}.",
        "{b} proceeds along a direct handoff from {a}.",
        "Completing {a} clears the path into {b}.",
        "{a} serves as a prerequisite feeding into {b}.",
    ],
    2: [
        "{b} does not begin while {a} remains unfinished.",
        "{b} is unable to start until {a} is no longer incomplete.",
        "{b} is not ready to run while {a} stays pending.",
        "Without {a} wrapped up, {b} does not move forward.",
        "{b} remains held up until {a} ceases to be unfinished.",
        "Running {b} is blocked while {a} stays uncompleted.",
    ],
}

WORKERS_POOLS: dict[int, list[str]] = {
    1: [
        (
            "{worker_clause}so assign each task to one worker executing an ordered chain in which "
            "each consecutive pair of tasks has a direct or transitive dependency path; independent "
            "tasks with no dependency path between them go to separate workers."
        ),
        (
            "{worker_clause}and every worker carries a single dependency-linked sequence where each "
            "task directly or transitively unlocks the next, keeping unrelated tasks with no "
            "dependency path on distinct workers."
        ),
        (
            "{worker_clause}requiring each worker chain to link consecutive tasks by a direct or "
            "transitive dependency, while independent tasks lacking any dependency path between "
            "them run on separate workers."
        ),
    ],
    2: [
        (
            "{worker_clause}and each task must be assigned to one worker; no worker stays valid when "
            "assigned consecutive tasks lacking a direct or transitive dependency path between them, "
            "leaving mutually independent tasks on separate workers."
        ),
        (
            "{worker_clause}and each task must be assigned to one worker; any consecutive pair of "
            "tasks on the same worker without a direct or transitive dependency violates chain "
            "validity, keeping incomparable tasks on distinct workers."
        ),
        (
            "{worker_clause}and each task must be assigned to one worker; omitting a direct or "
            "transitive dependency between consecutive tasks on one worker is invalid, forcing "
            "independent tasks without a dependency path onto separate workers."
        ),
    ],
}

_GROUPED_DEP_TEMPLATES: dict[int, str] = {
    0: "Task {u} must finish before {targets}.",
    1: "Task {u} runs ahead of {targets}.",
    2: "Finishing {u} is a prerequisite for {targets}.",
}

_REQUIRED_FIELDS = ("entities", "dependencies", "workers")


def _validate_render_spec(spec: dict) -> tuple[list, list, int]:
    """Validate required fields and return (entities, dependencies, workers)."""
    if not isinstance(spec, dict):
        raise ValueError(f"render_deterministic: spec must be a dict, got {type(spec).__name__}")
    for key in _REQUIRED_FIELDS:
        if key not in spec:
            raise ValueError(f"render_deterministic: spec is missing required field '{key}'")

    entities = spec["entities"]
    if not isinstance(entities, list) or not entities:
        raise ValueError("render_deterministic: spec['entities'] must be a non-empty list")

    dependencies = spec["dependencies"]
    if not isinstance(dependencies, list):
        raise ValueError("render_deterministic: spec['dependencies'] must be a list")

    workers = spec["workers"]
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("render_deterministic: spec['workers'] must be an integer >= 1")

    return entities, dependencies, workers


def _render_structured(
    entities: list,
    dependencies: list,
    level: int,
    layout: str,
    seed: str,
    rule_sentence: str,
    latent_entity_set: bool,
    name_map: dict[str, str],
) -> str:
    """Render grouped or manifest layout for parallel_workflow_cover."""
    def _disp(raw: object) -> str:
        raw_s = str(raw)
        return name_map.get(raw_s, raw_s)

    display_names = [_disp(ent) for ent in entities]
    count_phrase = format_entity_count_phrase(display_names, "task", "tasks")
    intro_sentence = (
        f"The candidate workflow covers {count_phrase}."
        if latent_entity_set
        else f"The workflow covers {count_phrase}."
    )
    str_deps: list[tuple[str, str]] = [(str(a), str(b)) for a, b in dependencies]
    incident = {a_s for a_s, _ in str_deps} | {b_s for _, b_s in str_deps}
    isolated_raw = crc32_permute(
        [str(ent) for ent in entities if str(ent) not in incident],
        f"{seed}:isolated",
        str,
    )
    isolated_disp = [_disp(ent) for ent in isolated_raw]
    isolated_sentence = format_isolated_sentence(
        isolated_disp, "task", "tasks", "ordering dependencies"
    )

    if layout == "grouped":
        sentences = [intro_sentence, rule_sentence]
        if isolated_sentence is not None:
            sentences.append(isolated_sentence)
        if not str_deps:
            return " ".join(sentences)
        dep_tpl = _GROUPED_DEP_TEMPLATES[level]
        for src, targets in group_directed_edges(str_deps, seed):
            targets_prose = format_list_prose([_disp(t) for t in targets])
            sentences.append(dep_tpl.format(u=_disp(src), targets=targets_prose))
        return " ".join(sentences)

    if layout == "manifest":
        header_parts = [intro_sentence, rule_sentence]
        if not str_deps:
            if len(isolated_disp) == 1:
                header_parts.append(f"The task is {isolated_disp[0]}.")
            else:
                header_parts.append(f"The tasks are {format_list_prose(isolated_disp)}.")
            header_parts.append("There are no ordering dependencies among the tasks.")
            return " ".join(header_parts)
        if isolated_sentence is not None:
            header_parts.append(isolated_sentence)
        rows = [
            [_disp(src), ", ".join(_disp(t) for t in targets)]
            for src, targets in group_directed_edges(str_deps, seed)
        ]
        table = format_markdown_table(["Task", "Direct successors"], rows)
        return f"{' '.join(header_parts)}\n{table}"

    raise UnsupportedParameterCombinationError(f"Unsupported prose layout: {layout!r}.")


def render(
    spec: dict,
    params: ProseParameters,
    name_map: dict[str, str],
    theme_data: dict | None = None,
) -> str:
    """Render a parallel_workflow_cover spec deterministically at distribution_level 0..2."""
    level = params.distribution_level
    if level not in POOLS:
        raise UnsupportedParameterCombinationError(
            f"No sentence pool for theory='parallel_workflow_cover', "
            f"distribution_level={level}."
        )
    entities, dependencies, workers = _validate_render_spec(spec)
    for dep in dependencies:
        if not isinstance(dep, (list, tuple)) or len(dep) != 2:
            raise ValueError(
                f"render_deterministic: dependency must be a 2-item pair, got {dep!r}"
            )

    latent_bounds: dict[str, str] = (theme_data or {}).get("latent_bounds") or {}
    latent_entity_set = bool((theme_data or {}).get("latent_entity_set"))
    seed_parts = [
        *[f"ent:{ent}" for ent in entities],
        *[f"dep:{a}:{b}" for a, b in dependencies],
    ]
    if "workers" not in latent_bounds:
        seed_parts.append(f"workers:{workers}")
    seed = canonical_seed("parallel_workflow_cover", seed_parts)

    display_names = [name_map.get(str(ent), str(ent)) for ent in entities]
    worker_phrase = "1 available worker" if workers == 1 else f"{workers} available workers"
    verb = "is" if workers == 1 else "are"
    if "workers" in latent_bounds:
        worker_clause = f"The worker limit matches {latent_bounds['workers']}, "
    else:
        worker_clause = f"There {verb} {worker_phrase}, "

    if level in WORKERS_POOLS:
        w_pool = WORKERS_POOLS[level]
        rule_sentence = w_pool[crc32_index(f"{seed}:workers", len(w_pool))].format(
            worker_clause=worker_clause
        )
    else:
        rule_sentence = (
            f"{worker_clause}and each task must be assigned to one worker executing an ordered "
            "chain in which every consecutive pair of tasks has a direct or transitive "
            "dependency path; independent tasks with no dependency path between them must be "
            "assigned to separate workers."
        )
    if latent_entity_set:
        rule_sentence = rule_sentence.replace("each task", "each active task")

    if params.layout != "flat":
        return _render_structured(
            entities,
            dependencies,
            level,
            params.layout,
            seed,
            rule_sentence,
            latent_entity_set,
            name_map,
        )

    intro_sentence = (
        f"The candidate workflow lists tasks {', '.join(display_names)}."
        if latent_entity_set
        else f"The workflow covers tasks {', '.join(display_names)}."
    )
    sentences = [
        intro_sentence,
        rule_sentence,
    ]

    if not dependencies:
        sentences.append("There are no ordering dependencies among the tasks.")
        return " ".join(sentences)

    pool = POOLS[level]
    ordered_deps = crc32_permute(dependencies, seed, lambda d: f"{d[0]}:{d[1]}")
    for raw_a, raw_b in ordered_deps:
        template = pool[crc32_index(f"{raw_a}:{raw_b}", len(pool))]
        a = name_map.get(str(raw_a), str(raw_a))
        b = name_map.get(str(raw_b), str(raw_b))
        sentences.append(template.format(a=a, b=b))

    return " ".join(sentences)
