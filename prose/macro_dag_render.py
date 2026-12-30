"""Deterministic N-unit MacroDAG prose composition for Template-First Cascade."""

from __future__ import annotations

from typing import Any

import networkx as nx

from prose.certify_prose import _extract_spec_entities, load_theme_data
from prose.prose_params import ProseParameters
from prose.template_render import render_deterministic
from theories.base import load_theory
from theories.dimensions import Dimension
from theories.interlock_registry import INTERLOCK_REGISTRY
from theories.macro_dag import (
    _bare_type_from_unit_id,
    _port_from_slug,
    _unit_id_from_slug,
)
from theories.macro_dag_certified import CertifiedMacroDAGSpec, MacroDAGEdge

_PORT_LABELS: dict[str, str] = {
    "Min_solution_steps": "minimum crossing step count",
    "Shortest_path_count": "shortest path count",
    "Longest_path_hops": "longest dependency chain length in edges (hop count, not task count)",
    "Ordering_count": "valid ordering count",
    "Critical_path_length": "critical path duration",
    "Antichain_size": "maximum concurrent workload",
    "Antichain_members": "maximum antichain tasks",
    "Vertex_cover_size": "minimum vertex cover size",
    "Vertex_cover": "minimum vertex cover",
    "Order": "valid task ordering",
    "Critical_path": "critical path tasks",
    "Cut_weight": "minimum weighted cover cost",
    "True_count": "count of true propositions",
    "deadline": "time deadline",
    "capacity": "vessel capacity",
    "k": "vertex cover limit",
    "budget": "weight budget",
    "workers": "available worker count",
    "entities": "active task set",
    "objects": "active object set",
}

_BRIDGE_INTROS: dict[str, str] = {
    "TIME_CONSUMPTION": (
        "Because time flows directly from phase {src_idx} ({src_uid}) into phase {dst_idx} ({dst_uid}),"
    ),
    "BUDGET_CONSUMPTION": (
        "Because phase {src_idx} ({src_uid}) draws down the shared budget before phase {dst_idx} ({dst_uid}),"
    ),
    "CAPACITY_ALLOCATION": (
        "Because capacity determined in phase {src_idx} ({src_uid}) governs phase {dst_idx} ({dst_uid}),"
    ),
    "POPULATION_CAPACITY": (
        "Because the active count from phase {src_idx} ({src_uid}) sizes phase {dst_idx} ({dst_uid}),"
    ),
    "SEQUENTIAL_HANDOFF": (
        "Following the sequential handoff from phase {src_idx} ({src_uid}) to phase {dst_idx} ({dst_uid}),"
    ),
    "SUBSET_ACTIVATION": (
        "Because the selected subset from phase {src_idx} ({src_uid}) defines the active items in phase {dst_idx} ({dst_uid}),"
    ),
    "CRITICAL_SUBSET": (
        "Because the critical path from phase {src_idx} ({src_uid}) defines the active items in phase {dst_idx} ({dst_uid}),"
    ),
}

_DEFAULT_BRIDGE_INTRO = (
    "Linking phase {src_idx} ({src_uid}) to phase {dst_idx} ({dst_uid}),"
)


def _format_number(value: int | float) -> str:
    """Format an integer or finite float cleanly without trailing '.0'."""
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    if float(value).is_integer():
        return str(int(value))
    return f"{value:g}"


def _port_label(port_name: str, bare_type: str | None = None) -> str:
    if port_name == "True_count" and bare_type == "T3.2":
        return "total count of true proposition-step evaluations across all time steps"
    return _PORT_LABELS.get(port_name, port_name.replace("_", " ").lower())


def validate_macro_dag_spec(spec: dict[str, Any]) -> CertifiedMacroDAGSpec:
    """Validate a MacroDAG spec dict using CertifiedMacroDAGSpec."""
    validated = CertifiedMacroDAGSpec.model_validate(spec)
    if not validated.unit_specs:
        raise ValueError("MacroDAG spec must define at least one unit in 'unit_specs'")
    unit_keys = set(validated.unit_specs.keys())
    record_keys = set(validated.formal_records.keys())
    if unit_keys != record_keys:
        raise ValueError(
            "MacroDAG spec unit_specs and formal_records key sets must match: "
            f"missing_records={sorted(unit_keys - record_keys)}, "
            f"extra_records={sorted(record_keys - unit_keys)}"
        )
    return validated


def topological_unit_order(validated: CertifiedMacroDAGSpec) -> list[str]:
    """Return deterministic lexicographical topological unit ordering for any N-unit DAG."""
    graph: nx.DiGraph = nx.DiGraph()
    unit_ids = set(validated.unit_specs.keys())
    for uid in sorted(unit_ids):
        graph.add_node(uid)

    for edge in validated.edges:
        src_uid = _unit_id_from_slug(edge.from_slug)
        dst_uid = _unit_id_from_slug(edge.to_slug)
        if src_uid not in unit_ids:
            raise ValueError(
                f"Edge 'from' unit {src_uid!r} not found in unit_specs keys: {sorted(unit_ids)}"
            )
        if dst_uid not in unit_ids:
            raise ValueError(
                f"Edge 'to' unit {dst_uid!r} not found in unit_specs keys: {sorted(unit_ids)}"
            )
        if src_uid == dst_uid:
            raise ValueError(f"Self-loop MacroDAG edge on unit {src_uid!r} is invalid")
        graph.add_edge(src_uid, dst_uid)

    if not nx.is_directed_acyclic_graph(graph):
        raise ValueError("MacroDAG edges contain a directed cycle")

    return list(nx.lexicographical_topological_sort(graph))


def _resolve_edge_values(
    validated: CertifiedMacroDAGSpec,
    edge: MacroDAGEdge,
) -> tuple[str, str, str, str, int | float | list[str], int | float | list[str]]:
    """Extract source/target identifiers and compute scale * raw + offset (or identity set)."""
    src_uid = _unit_id_from_slug(edge.from_slug)
    src_port = _port_from_slug(edge.from_slug)
    dst_uid = _unit_id_from_slug(edge.to_slug)
    dst_port = _port_from_slug(edge.to_slug)
    if src_port is None or dst_port is None:
        raise ValueError(
            f"MacroDAG edge must include port names: {edge.from_slug!r} -> {edge.to_slug!r}"
        )

    bare_type = _bare_type_from_unit_id(src_uid)
    port_entry = (
        INTERLOCK_REGISTRY.get(bare_type, {})
        .get("ports_out", {})
        .get(src_port, {})
    )
    frk = edge.from_record_key or port_entry.get("formal_record_key") or src_port
    record = validated.formal_records.get(src_uid, {})
    if frk not in record:
        raise ValueError(
            f"formal_records[{src_uid!r}] missing source port value for {frk!r}"
        )
    raw_val = record[frk]
    if port_entry.get("dim") in (Dimension.ENTITY_SET, Dimension.ORDERED_SEQUENCE):
        if edge.scale != 1 or edge.offset != 0:
            raise ValueError(
                f"ENTITY_SET edge {edge.from_slug!r} -> {edge.to_slug!r} requires scale=1 and offset=0"
            )
        if not isinstance(raw_val, list) or not raw_val or not all(
            isinstance(x, str) and bool(x) for x in raw_val
        ):
            raise ValueError(
                f"formal_records[{src_uid!r}][{frk!r}] must be non-empty list[str], got {raw_val!r}"
            )
        copied = list(raw_val)
        return src_uid, src_port, dst_uid, dst_port, copied, list(copied)
    if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
        raise ValueError(
            f"formal_records[{src_uid!r}][{frk!r}] must be numeric, got {raw_val!r}"
        )
    injected_val = edge.scale * raw_val + edge.offset
    return src_uid, src_port, dst_uid, dst_port, raw_val, injected_val


def resolve_macro_dag_bridge_values(
    spec: dict[str, Any],
) -> dict[str, int | float | list[str]]:
    """Resolve deterministic expected bridge values keyed by 'from -> to' edge labels."""
    validated = validate_macro_dag_spec(spec)
    bridge_values: dict[str, int | float | list[str]] = {}
    for edge in sorted(validated.edges, key=lambda e: (e.from_slug, e.to_slug)):
        _, _, _, _, _, injected_val = _resolve_edge_values(validated, edge)
        bridge_values[f"{edge.from_slug} -> {edge.to_slug}"] = injected_val
    return bridge_values


def _render_scalar_bridge_transfer(
    edge: MacroDAGEdge,
    src_label: str,
    dst_label: str,
    src_idx: int,
    dst_idx: int,
    raw_val: int | float,
    injected_val: int | float,
    *,
    hide_values: bool,
) -> str:
    """Render the arithmetic transfer clause for a scalar MacroDAG edge."""
    if hide_values:
        if edge.scale == 1 and edge.offset == 0:
            return (
                f"the {src_label} from phase {src_idx} directly determines "
                f"the {dst_label} for phase {dst_idx}."
            )
        if edge.scale == 1 and edge.offset > 0:
            offset_str = _format_number(edge.offset)
            return (
                f"adding {offset_str} to the {src_label} from phase {src_idx} "
                f"determines the {dst_label} for phase {dst_idx}."
            )
        if edge.scale == 1 and edge.offset < 0:
            offset_str = _format_number(abs(edge.offset))
            return (
                f"subtracting {offset_str} from the {src_label} from phase {src_idx} "
                f"determines the {dst_label} for phase {dst_idx}."
            )
        if edge.scale == -1 and edge.offset > 0:
            offset_str = _format_number(edge.offset)
            return (
                f"subtracting the {src_label} from phase {src_idx} from the total allowance "
                f"of {offset_str} determines the {dst_label} for phase {dst_idx}."
            )
        return (
            f"multiplying the {src_label} from phase {src_idx} by {edge.scale} "
            f"and adding {edge.offset} determines the {dst_label} for phase {dst_idx}."
        )

    raw_str = _format_number(raw_val)
    inj_str = _format_number(injected_val)
    dst_article = "an" if dst_label[:1].lower() in "aeiou" else "a"

    if edge.scale == 1 and edge.offset == 0:
        return f"the {src_label} of {raw_str} sets the {dst_label} to {inj_str}."
    if edge.scale == 1 and edge.offset > 0:
        offset_str = _format_number(edge.offset)
        return (
            f"adding {offset_str} to the {src_label} of {raw_str} "
            f"sets the {dst_label} to {inj_str}."
        )
    if edge.scale == 1 and edge.offset < 0:
        offset_str = _format_number(abs(edge.offset))
        return (
            f"subtracting {offset_str} from the {src_label} of {raw_str} "
            f"sets the {dst_label} to {inj_str}."
        )
    if edge.scale == -1 and edge.offset > 0:
        offset_str = _format_number(edge.offset)
        return (
            f"subtracting the {src_label} of {raw_str} from the total allowance "
            f"of {offset_str} leaves {dst_article} {dst_label} of {inj_str}."
        )
    return (
        f"multiplying the {src_label} of {raw_str} by {edge.scale} "
        f"and adding {edge.offset} sets the {dst_label} to {inj_str}."
    )


def render_bridge_sentence(
    validated: CertifiedMacroDAGSpec,
    edge: MacroDAGEdge,
    phase_index: dict[str, int],
    *,
    hide_values: bool = False,
    dst_name_map: dict[str, str] | None = None,
) -> str:
    """Render a deterministic causal bridge sentence for a single MacroDAG edge."""
    src_uid, src_port, dst_uid, dst_port, raw_val, injected_val = _resolve_edge_values(
        validated, edge
    )
    primitive = edge.causal_primitive or ""
    intro_tpl = _BRIDGE_INTROS.get(primitive, _DEFAULT_BRIDGE_INTRO)
    src_idx = phase_index[src_uid]
    dst_idx = phase_index[dst_uid]
    intro = intro_tpl.format(
        src_idx=src_idx,
        src_uid=src_uid,
        dst_idx=dst_idx,
        dst_uid=dst_uid,
    )
    src_bare = _bare_type_from_unit_id(src_uid)
    dst_bare = _bare_type_from_unit_id(dst_uid)
    src_label = _port_label(src_port, src_bare)
    dst_label = _port_label(dst_port, dst_bare)

    if isinstance(raw_val, list) or isinstance(injected_val, list):
        select_verb = "select" if src_label.endswith("s") else "selects"
        induced_rule = (
            f"Only items in this selected subset participate in phase {dst_idx}; "
            f"any dependency, edge, or conflict involving an excluded item is omitted "
            f"rather than inherited transitively."
        )
        if hide_values:
            return (
                f"{intro} the {src_label} from phase {src_idx} {select_verb} the "
                f"{dst_label} for phase {dst_idx}. {induced_rule}"
            )
        subset_items = (
            raw_val
            if isinstance(raw_val, list)
            else (injected_val if isinstance(injected_val, list) else [])
        )
        name_map = dst_name_map or {}
        subset_str = ", ".join(name_map.get(ent, ent) for ent in subset_items)
        return (
            f"{intro} the {src_label} {select_verb} the {dst_label} "
            f"({subset_str}) for phase {dst_idx}. {induced_rule}"
        )

    transfer = _render_scalar_bridge_transfer(
        edge,
        src_label,
        dst_label,
        src_idx,
        dst_idx,
        raw_val,
        injected_val,
        hide_values=hide_values,
    )
    return f"{intro} {transfer}"


def collect_macro_dag_leak_patterns(
    validated: CertifiedMacroDAGSpec,
) -> list[tuple[str, str]]:
    """Collect deduplicated constraint_leak_patterns across all units in the DAG."""
    seen: set[tuple[str, str]] = set()
    patterns: list[tuple[str, str]] = []
    for uid in topological_unit_order(validated):
        theory_name = str(validated.unit_specs[uid]["theory"])
        theory = load_theory(theory_name)
        for pair in theory.constraint_leak_patterns():
            if pair not in seen:
                seen.add(pair)
                patterns.append(pair)
    return patterns


def _build_unit_theme_with_latent_bounds(
    incoming: list[MacroDAGEdge],
    phase_index: dict[str, int],
    base_theme: dict[str, Any] | None,
    *,
    hide_bridge_values: bool,
    latent_entity_set: bool = False,
) -> dict[str, Any] | None:
    if not hide_bridge_values or not incoming:
        return base_theme
    merged = dict(base_theme) if base_theme else {}
    existing_latent = dict(merged.get("latent_bounds") or {})
    for edge in incoming:
        src_uid = _unit_id_from_slug(edge.from_slug)
        dst_port = _port_from_slug(edge.to_slug)
        if dst_port is None or dst_port in ("entities", "objects"):
            continue
        existing_latent[dst_port] = (
            f"the {_port_label(dst_port)} determined by phase {phase_index[src_uid]}"
        )
    merged["latent_bounds"] = existing_latent
    if latent_entity_set:
        merged["latent_entity_set"] = True
    return merged


def _is_entity_set_edge(edge: MacroDAGEdge) -> bool:
    """Return True iff edge targets an ENTITY_SET input port."""
    dst_port = _port_from_slug(edge.to_slug)
    if dst_port is None:
        return False
    dst_bare = _bare_type_from_unit_id(_unit_id_from_slug(edge.to_slug))
    dim = (
        INTERLOCK_REGISTRY.get(dst_bare, {})
        .get("ports_in", {})
        .get(dst_port, {})
        .get("dim")
    )
    return dim == Dimension.ENTITY_SET


def _effective_theme_spec(spec: dict[str, Any], uid: str) -> dict[str, Any]:
    """Return pre-projection supergraph spec when present, else unit_specs[uid]."""
    super_specs = spec.get("supergraph_unit_specs")
    if isinstance(super_specs, dict) and isinstance(super_specs.get(uid), dict):
        return super_specs[uid]
    return spec["unit_specs"][uid]


def _entity_list_field(eff_spec: dict[str, Any]) -> str:
    for key in ("objects", "entities", "vertices", "propositions"):
        if isinstance(eff_spec.get(key), list):
            return key
    return "entities"


def _build_coupled_unit_theme(
    theory_name: str,
    theme: str,
    eff_spec: dict[str, Any],
    inherited_map: dict[str, str],
    used_names: set[str],
    *,
    strict: bool,
) -> dict[str, Any]:
    """Build unit theme_data inheriting shared ENTITY_SET names and staying otherwise disjoint."""
    entities = _extract_spec_entities(eff_spec)
    shared = [ent for ent in entities if ent in inherited_map]
    if not shared:
        return load_theme_data(
            theory_name,
            theme,
            eff_spec,
            excluded_names=used_names,
            strict=strict,
        )

    coupled_map = {ent: inherited_map[ent] for ent in shared}
    if len(set(coupled_map.values())) != len(coupled_map):
        raise ValueError("Coupled ENTITY_SET theme inheritance produced duplicate names")

    unmapped = [ent for ent in entities if ent not in inherited_map]
    synth_spec: dict[str, Any] = {"theory": theory_name}
    if unmapped:
        list_key = _entity_list_field(eff_spec)
        synth_spec[list_key] = unmapped
        escort = eff_spec.get("escort")
        if isinstance(escort, str) and escort in unmapped:
            synth_spec["escort"] = escort

    td = load_theme_data(
        theory_name,
        theme,
        synth_spec,
        excluded_names=used_names | set(coupled_map.values()),
        strict=strict,
    )
    merged_map = {**coupled_map, **td.get("name_map", {})}
    return {**td, "name_map": merged_map}


def build_macro_dag_unit_themes(
    spec: dict[str, Any],
    theme: str | None,
    *,
    strict: bool = True,
) -> dict[str, dict[str, Any]]:
    """Build per-unit theme_data with coupled ENTITY_SET names and disjoint scalar phases."""
    validated = validate_macro_dag_spec(spec)
    if not theme:
        return {}
    order = topological_unit_order(validated)
    entity_set_incoming: dict[str, list[MacroDAGEdge]] = {uid: [] for uid in order}
    for edge in validated.edges:
        if _is_entity_set_edge(edge):
            dst_uid = _unit_id_from_slug(edge.to_slug)
            entity_set_incoming[dst_uid].append(edge)

    used_names: set[str] = set()
    unit_themes: dict[str, dict[str, Any]] = {}
    for uid in order:
        eff_spec = _effective_theme_spec(spec, uid)
        theory_name = str(eff_spec["theory"])
        inherited_map: dict[str, str] = {}
        incoming_set_edges = sorted(
            entity_set_incoming[uid],
            key=lambda e: (_unit_id_from_slug(e.from_slug), e.from_slug, e.to_slug),
        )
        for edge in incoming_set_edges:
            src_uid = _unit_id_from_slug(edge.from_slug)
            src_map = unit_themes.get(src_uid, {}).get("name_map", {})
            for canon, themed in src_map.items():
                if canon in inherited_map and inherited_map[canon] != themed:
                    raise ValueError(
                        f"Conflicting inherited theme mapping for {canon!r} into {uid!r}"
                    )
                inherited_map[canon] = themed

        td = _build_coupled_unit_theme(
            theory_name,
            theme,
            eff_spec,
            inherited_map,
            used_names,
            strict=strict,
        )
        used_names.update(td.get("name_map", {}).values())
        unit_themes[uid] = td
    return unit_themes


def render_macro_dag(
    spec: dict[str, Any],
    params: ProseParameters,
    unit_themes: dict[str, dict[str, Any]] | None = None,
    *,
    theme: str | None = None,
    hide_bridge_values: bool = False,
) -> str:
    """Compose an N-unit MacroDAG spec deterministically at distribution_level 0..2."""
    if unit_themes is not None and theme is not None:
        raise ValueError("Pass either 'unit_themes' or 'theme', not both")
    validated = validate_macro_dag_spec(spec)
    order = topological_unit_order(validated)
    phase_index = {uid: idx + 1 for idx, uid in enumerate(order)}
    resolved_unit_themes = (
        build_macro_dag_unit_themes(spec, theme, strict=True)
        if theme is not None and params.thematic_naming
        else (unit_themes or {})
    )

    incoming_by_dst: dict[str, list[MacroDAGEdge]] = {uid: [] for uid in order}
    for edge in validated.edges:
        dst_uid = _unit_id_from_slug(edge.to_slug)
        incoming_by_dst[dst_uid].append(edge)

    super_specs = spec.get("supergraph_unit_specs")
    paragraphs: list[str] = []
    for uid in order:
        incoming = sorted(
            incoming_by_dst[uid],
            key=lambda e: (_unit_id_from_slug(e.from_slug), e.from_slug, e.to_slug),
        )
        has_entity_set_in = any(_is_entity_set_edge(e) for e in incoming)
        super_unit_spec = (
            super_specs.get(uid)
            if hide_bridge_values and has_entity_set_in and isinstance(super_specs, dict)
            else None
        )
        using_supergraph = isinstance(super_unit_spec, dict)
        unit_spec = (
            super_unit_spec
            if isinstance(super_unit_spec, dict)
            else validated.unit_specs[uid]
        )
        theory_name = str(unit_spec["theory"])

        unit_theme = resolved_unit_themes.get(uid)
        theme_data = _build_unit_theme_with_latent_bounds(
            incoming,
            phase_index,
            unit_theme,
            hide_bridge_values=hide_bridge_values,
            latent_entity_set=using_supergraph,
        )
        unit_prose = render_deterministic(unit_spec, params, theory_name, theme_data=theme_data)

        dst_name_map = (unit_theme or {}).get("name_map")
        parts: list[str] = [
            render_bridge_sentence(
                validated,
                edge,
                phase_index,
                hide_values=hide_bridge_values,
                dst_name_map=dst_name_map,
            )
            for edge in incoming
        ]
        if using_supergraph:
            phase_intro = (
                f"In phase {phase_index[uid]} (unit {uid}), the candidate supergraph "
                f"rules are listed below; only items activated from upstream participate, "
                f"and every requirement below applies solely to those active items and "
                f"their induced relations."
            )
        else:
            phase_intro = f"In phase {phase_index[uid]} (unit {uid}), the following rules apply."
        parts.append(phase_intro)
        if params.layout != "flat" and "\n" in unit_prose:
            paragraphs.append(f"{' '.join(parts)}\n{unit_prose}")
        else:
            parts.append(unit_prose)
            paragraphs.append(" ".join(parts))

    return "\n\n".join(paragraphs)
