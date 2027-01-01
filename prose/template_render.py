"""Deterministic prose renderer dispatcher for L0-L2 template pools."""

from __future__ import annotations

from dataclasses import replace

from prose.prose_params import (
    L0_PRESET,
    L0_THEMED_PRESET,
    L1_PRESET,
    L2_PRESET,
    L3_PRESET,
    VALID_LAYOUTS,
    ProseParameters,
    UnsupportedParameterCombinationError,
)
from prose.renderers import RENDERERS

_CANONICAL_PRESETS = frozenset({L0_PRESET, L0_THEMED_PRESET, L1_PRESET, L2_PRESET, L3_PRESET})


def render_deterministic(
    spec: dict,
    params: ProseParameters,
    theory_name: str,
    theme_data: dict | None = None,
) -> str:
    """Validate canonical ProseParameters and dispatch deterministic L0-L2 rendering."""
    if not isinstance(params.layout, str) or params.layout not in VALID_LAYOUTS:
        raise UnsupportedParameterCombinationError(
            f"Unsupported prose layout: {params.layout!r}. "
            f"Supported layouts: {sorted(VALID_LAYOUTS)}."
        )
    base_params = replace(params, layout="flat")
    if base_params not in _CANONICAL_PRESETS:
        raise UnsupportedParameterCombinationError(
            f"Non-canonical ProseParameters: {params}. "
            "render_deterministic only accepts the five canonical presets "
            f"with layout in {sorted(VALID_LAYOUTS)}."
        )
    if params.distribution_level == 3:
        raise NotImplementedError(
            "render_deterministic does not support distribution_level=3; use adapt() instead."
        )
    if theory_name not in RENDERERS:
        raise UnsupportedParameterCombinationError(
            f"Unsupported theory: {theory_name!r}. Supported: {sorted(RENDERERS)}."
        )

    name_map: dict[str, str] = {}
    if params.thematic_naming and theme_data:
        name_map = theme_data.get("name_map", {})

    return RENDERERS[theory_name](spec, params, name_map, theme_data)
