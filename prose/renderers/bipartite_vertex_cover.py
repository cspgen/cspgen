"""Deterministic L0-L2 prose renderer for bipartite_vertex_cover (T1.1)."""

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

POOLS: dict[int, list[str]] = {
    0: [
        "{u} and {v} share a direct link, so at least one of them must be selected.",
        "There is a connection between {u} and {v} that requires selecting {u} or {v}.",
        "{u} and {v} are linked, and at least one of the two must be covered.",
    ],
    1: [
        "A corridor runs between {u} and {v}, leaving the passage watched only when {u} or {v} is staffed.",
        "{u} feeds traffic straight into {v}, so keeping an observer at {u} or {v} secures that channel.",
        "A connection runs between {u} and {v}, requiring coverage from at least one of {u} or {v}.",
        "{v} joins directly onto {u}, ensuring protection when {u} or {v} is manned.",
        "Traffic bridges {u} and {v}, so assigning {u} or {v} covers that route.",
        "Monitoring the link between {u} and {v} requires picking at least one of {u} or {v}.",
    ],
    2: [
        "The link between {u} and {v} remains uncovered unless at least one of {u} or {v} is chosen.",
        "Leaving both {u} and {v} unselected fails to guard the connection between them.",
        "Without choosing at least one of {u} or {v}, their shared link remains uncovered.",
        "Omitting both {u} and {v} leaves their shared link uncovered.",
        "Leaving neither endpoint covered fails to protect the link between {u} and {v}.",
        "No valid selection leaves both {u} and {v} unchosen across their shared edge.",
    ],
}

COVER_BUDGET_POOLS: dict[int, list[str]] = {
    1: [
        "Choose at most {k} {vertex_word} so that every link has at least one chosen endpoint.",
        "Select no more than {k} {vertex_word} to ensure at least one endpoint of every connection is picked.",
        "Pick up to {k} {vertex_word} in total so every corridor meets at least one selected node.",
    ],
    2: [
        "Never choose more than {k} {vertex_word}, and leave no link devoid of a chosen endpoint.",
        "Leaving any link uncovered is invalid, and selecting beyond {k} {vertex_word} exceeds the allowed limit.",
        "No more than {k} {vertex_word} may be picked, and every shared edge must have at least one chosen member.",
    ],
}

# Flat prose defines "covered" in every edge sentence; grouped and manifest do not, so
# each of their budget clauses must spell out the chosen-endpoint condition.
STRUCTURED_COVER_BUDGET_POOLS: dict[int, list[str]] = {
    1: COVER_BUDGET_POOLS[1],
    2: [
        COVER_BUDGET_POOLS[2][0],
        "Leaving any link without a chosen endpoint is invalid, and selecting beyond {k} {vertex_word} exceeds the allowed limit.",
        COVER_BUDGET_POOLS[2][2],
    ],
}

_GROUPED_EDGE_TEMPLATES: dict[int, str] = {
    0: "Vertex {u} is connected to {partners}.",
    1: "Node {u} links directly to {partners}.",
    2: "Node {u} shares an active link with {partners}.",
}


def _render_structured(
    vertices: list,
    edges: list,
    level: int,
    layout: str,
    seed: str,
    cover_clause: str,
    name_map: dict[str, str],
) -> str:
    """Render grouped or manifest layout for bipartite_vertex_cover."""
    def _disp(raw: object) -> str:
        raw_s = str(raw)
        return name_map.get(raw_s, raw_s)

    display_names = [_disp(v) for v in vertices]
    str_edges: list[tuple[str, str]] = [(str(u), str(v)) for u, v in edges]
    incident = {u_s for u_s, _ in str_edges} | {v_s for _, v_s in str_edges}
    isolated_raw = crc32_permute(
        [str(v) for v in vertices if str(v) not in incident],
        f"{seed}:isolated",
        str,
    )
    isolated_sentence = format_isolated_sentence(
        [_disp(v) for v in isolated_raw], "vertex", "vertices", "connections"
    )
    count_phrase = format_entity_count_phrase(display_names, "vertex", "vertices")

    if not str_edges:
        ordered_all_disp = [_disp(v) for v in isolated_raw]
        if len(ordered_all_disp) == 1:
            intro = f"The network includes vertex {ordered_all_disp[0]}."
        else:
            intro = f"The network includes vertices {format_list_prose(ordered_all_disp)}."
        return " ".join([
            intro,
            cover_clause,
            "There are no connections between any of these vertices.",
        ])

    if layout == "grouped":
        sentences = [f"The network has {count_phrase}.", cover_clause]
        if isolated_sentence is not None:
            sentences.append(isolated_sentence)
        edge_tpl = _GROUPED_EDGE_TEMPLATES[level]
        for anchor, partners in group_undirected_edges(str_edges, seed):
            partners_prose = format_list_prose([_disp(p) for p in partners])
            sentences.append(edge_tpl.format(u=_disp(anchor), partners=partners_prose))
        return " ".join(sentences)

    if layout == "manifest":
        header_parts = [
            f"Network of {count_phrase}.",
            cover_clause,
            "Each undirected connection is listed once below.",
        ]
        if isolated_sentence is not None:
            header_parts.append(isolated_sentence)
        rows = [
            [_disp(anchor), ", ".join(_disp(p) for p in partners)]
            for anchor, partners in group_undirected_edges(str_edges, seed)
        ]
        table = format_markdown_table(["Vertex", "Connected vertices"], rows)
        return f"{' '.join(header_parts)}\n{table}"

    raise UnsupportedParameterCombinationError(f"Unsupported prose layout: {layout!r}.")


def render(
    spec: dict,
    params: ProseParameters,
    name_map: dict[str, str],
    theme_data: dict | None = None,
) -> str:
    """Render a bipartite_vertex_cover spec deterministically at distribution_level 0..2."""
    level = params.distribution_level
    if level not in POOLS:
        raise UnsupportedParameterCombinationError(
            f"No sentence pool for theory='bipartite_vertex_cover', "
            f"distribution_level={level}."
        )
    if not isinstance(spec, dict):
        raise ValueError("render_deterministic: spec must be a dict")
    for key in ("vertices", "edges", "k"):
        if key not in spec:
            raise ValueError(f"render_deterministic: spec is missing required field '{key}'")

    vertices = spec["vertices"]
    if not isinstance(vertices, list) or not vertices:
        raise ValueError("render_deterministic: spec['vertices'] must be a non-empty list")

    edges = spec["edges"]
    if not isinstance(edges, list):
        raise ValueError("render_deterministic: spec['edges'] must be a list")
    for edge in edges:
        if not isinstance(edge, (list, tuple)) or len(edge) != 2:
            raise ValueError(f"render_deterministic: edge must be a 2-element pair, got {edge!r}")

    k = spec["k"]
    if isinstance(k, bool) or not isinstance(k, int) or k < 0:
        raise ValueError("render_deterministic: spec['k'] must be an integer >= 0")

    latent_bounds: dict[str, str] = (theme_data or {}).get("latent_bounds") or {}
    seed_parts = [
        *[f"v:{v}" for v in vertices],
        *[
            f"e:{min(str(u), str(v))}:{max(str(u), str(v))}"
            for u, v in edges
        ],
    ]
    if "k" not in latent_bounds:
        seed_parts.append(f"k:{k}")
    seed = canonical_seed("bipartite_vertex_cover", seed_parts)

    vertex_word = "vertex" if k == 1 else "vertices"
    display_names = [name_map.get(str(v), str(v)) for v in vertices]
    if "k" in latent_bounds:
        cover_clause = (
            f"Choose a set of vertices within {latent_bounds['k']} "
            "so that every link has at least one chosen endpoint."
        )
    elif level in COVER_BUDGET_POOLS:
        budget_pools = (
            COVER_BUDGET_POOLS if params.layout == "flat" else STRUCTURED_COVER_BUDGET_POOLS
        )
        k_pool = budget_pools[level]
        cover_clause = k_pool[crc32_index(f"{seed}:k", len(k_pool))].format(
            k=k, vertex_word=vertex_word
        )
    else:
        cover_clause = (
            f"Choose at most {k} {vertex_word} so that every link has at least one chosen endpoint."
        )

    if params.layout != "flat":
        return _render_structured(
            vertices, edges, level, params.layout, seed, cover_clause, name_map
        )

    sentences = [
        f"The network includes vertices {', '.join(display_names)}.",
        cover_clause,
    ]

    if not edges:
        sentences.append("There are no connections between any of these vertices.")
        return " ".join(sentences)

    pool = POOLS[level]
    ordered_edges = crc32_permute(edges, seed, lambda e: f"{e[0]}:{e[1]}")
    for raw_u, raw_v in ordered_edges:
        template = pool[crc32_index(f"{raw_u}:{raw_v}", len(pool))]
        u = name_map.get(str(raw_u), str(raw_u))
        v = name_map.get(str(raw_v), str(raw_v))
        sentences.append(template.format(u=u, v=v))

    return " ".join(sentences)
