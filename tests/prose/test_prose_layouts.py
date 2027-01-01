"""
Comprehensive offline test suite for Part 1 of Issue #72:
compact prose layouts ('flat', 'grouped', 'manifest') across all 8 Core Suite
theories, MacroDAG composition, prose_checks, adapt_invariants, partition-blindness,
input-order/orientation invariance, edge cases, and prompt-length compression.
"""

from __future__ import annotations

import copy
import hashlib
import json
import random
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from prose import prose_checks
from prose.adapt_invariants import run_pre_extract_invariants
from prose.certify_prose import load_theme_data
from prose.macro_dag_render import (
    collect_macro_dag_leak_patterns,
    render_macro_dag,
    topological_unit_order,
    validate_macro_dag_spec,
)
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
from prose.renderers._layout import (
    detect_contiguous_range,
    escape_md_cell,
    group_undirected_edges,
)
from prose.template_render import render_deterministic
from theories.base import load_theory

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MACRO_DAG_DIR = _REPO_ROOT / "generated" / "macro_dag"

_ALL_CANONICAL_PRESETS = (
    L0_PRESET,
    L0_THEMED_PRESET,
    L1_PRESET,
    L2_PRESET,
    L3_PRESET,
)
_DETERMINISTIC_PRESETS = (
    L0_PRESET,
    L0_THEMED_PRESET,
    L1_PRESET,
    L2_PRESET,
)
_ALL_LAYOUTS = ("flat", "grouped", "manifest")
_STRUCTURED_LAYOUTS = ("grouped", "manifest")

_CORE_THEORIES = (
    "pair_exclusion",
    "step_precedence",
    "critical_path_scheduling",
    "bipartite_vertex_cover",
    "weighted_exclusion",
    "parallel_workflow_cover",
    "binary_clause_logic",
    "temporal_clause_logic",
)


def _preset_id(preset: ProseParameters) -> str:
    if preset == L0_THEMED_PRESET:
        return "L0_themed"
    return f"L{preset.distribution_level}"


def _collect_union_leak_patterns() -> list[tuple[str, str]]:
    seen: set[tuple[str, str]] = set()
    patterns: list[tuple[str, str]] = []
    for theory_name in _CORE_THEORIES:
        for pair in load_theory(theory_name).constraint_leak_patterns():
            if pair not in seen:
                seen.add(pair)
                patterns.append(pair)
    return patterns


_UNION_LEAK_PATTERNS = _collect_union_leak_patterns()

_REPRESENTATIVE_SPECS: dict[str, dict[str, Any]] = {
    "pair_exclusion": {
        "theory": "pair_exclusion",
        "objects": ["Farmer", "Wolf", "Goat", "Cabbage", "Duck", "Fox"],
        "escort": "Farmer",
        "start": {
            "Farmer": "L",
            "Wolf": "L",
            "Goat": "L",
            "Cabbage": "L",
            "Duck": "L",
            "Fox": "L",
        },
        "goal": {
            "Farmer": "R",
            "Wolf": "R",
            "Goat": "R",
            "Cabbage": "R",
            "Duck": "R",
            "Fox": "R",
        },
        "predation": [
            ["Wolf", "Goat"],
            ["Goat", "Cabbage"],
            ["Fox", "Duck"],
            ["Wolf", "Duck"],
        ],
        "capacity": 2,
    },
    "step_precedence": {
        "theory": "step_precedence",
        "entities": ["t0", "t1", "t2", "t3", "t4", "t5"],
        "dependencies": [
            ["t0", "t1"],
            ["t0", "t2"],
            ["t1", "t3"],
            ["t2", "t4"],
            ["t3", "t5"],
            ["t4", "t5"],
        ],
    },
    "critical_path_scheduling": {
        "theory": "critical_path_scheduling",
        "entities": ["t0", "t1", "t2", "t3", "t4", "t5"],
        "durations": {"t0": 2, "t1": 3, "t2": 1, "t3": 4, "t4": 2, "t5": 3},
        "dependencies": [
            ["t0", "t1"],
            ["t0", "t2"],
            ["t1", "t3"],
            ["t2", "t4"],
            ["t3", "t5"],
            ["t4", "t5"],
        ],
        "deadline": 12,
    },
    "bipartite_vertex_cover": {
        "theory": "bipartite_vertex_cover",
        "vertices": ["v0", "v1", "v2", "v3", "v4", "v5"],
        "edges": [
            ["v0", "v3"],
            ["v0", "v4"],
            ["v1", "v3"],
            ["v1", "v5"],
            ["v2", "v4"],
            ["v2", "v5"],
        ],
        "k": 3,
    },
    "weighted_exclusion": {
        "theory": "weighted_exclusion",
        "entities": ["e0", "e1", "e2", "e3", "e4", "e5"],
        "conflicts": [
            ["e0", "e3"],
            ["e0", "e4"],
            ["e1", "e4"],
            ["e1", "e5"],
            ["e2", "e3"],
            ["e2", "e5"],
        ],
        "weights": {"e0": 2, "e1": 3.5, "e2": 1, "e3": 4, "e4": 2.5, "e5": 3},
        "budget": 7.5,
    },
    "parallel_workflow_cover": {
        "theory": "parallel_workflow_cover",
        "entities": ["w0", "w1", "w2", "w3", "w4", "w5"],
        "dependencies": [
            ["w0", "w2"],
            ["w0", "w3"],
            ["w1", "w3"],
            ["w1", "w4"],
            ["w2", "w5"],
            ["w4", "w5"],
        ],
        "workers": 2,
    },
    "binary_clause_logic": {
        "theory": "binary_clause_logic",
        "propositions": ["p0", "p1", "p2", "p3", "p4", "p5"],
        "clauses": [
            {"type": "assertion", "lit": {"var": "p0", "negated": False}},
            {"type": "assertion", "lit": {"var": "p5", "negated": True}},
            {
                "type": "implication",
                "ante": {"var": "p0", "negated": False},
                "cons": {"var": "p1", "negated": False},
            },
            {
                "type": "implication",
                "ante": {"var": "p0", "negated": False},
                "cons": {"var": "p2", "negated": True},
            },
            {
                "type": "disjunction",
                "literals": [
                    {"var": "p1", "negated": False},
                    {"var": "p3", "negated": False},
                ],
            },
            {
                "type": "disjunction",
                "literals": [
                    {"var": "p1", "negated": False},
                    {"var": "p4", "negated": True},
                ],
            },
            {
                "type": "disjunction",
                "literals": [
                    {"var": "p3", "negated": True},
                    {"var": "p4", "negated": False},
                ],
            },
        ],
    },
    "temporal_clause_logic": {
        "theory": "temporal_clause_logic",
        "propositions": ["p0", "p1", "p2", "p3", "p4"],
        "horizon": 3,
        "clauses": [
            {"type": "assertion", "lit": {"var": "p0", "negated": False, "step": 0}},
            {"type": "assertion", "lit": {"var": "p4", "negated": True}},
            {
                "type": "implication",
                "ante": {"var": "p0", "negated": False},
                "cons": {"var": "p1", "negated": False},
            },
            {
                "type": "implication",
                "ante": {"var": "p1", "negated": False, "step": 1},
                "cons": {"var": "p2", "negated": False, "step": 1},
            },
            {
                "type": "implication",
                "ante": {"var": "p0", "negated": False, "step": 0},
                "cons": {"var": "p3", "negated": False, "step": 2},
            },
            {
                "type": "implication",
                "ante": {"var": "p3", "negated": False, "step": 3},
                "cons": {"var": "p2", "negated": True, "step": 1},
            },
            {
                "type": "disjunction",
                "literals": [
                    {"var": "p1", "negated": True, "step": 0},
                    {"var": "p3", "negated": False, "step": 3},
                ],
            },
            {
                "type": "disjunction",
                "literals": [
                    {"var": "p2", "negated": False, "step": 2},
                    {"var": "p4", "negated": False, "step": 2},
                ],
            },
        ],
    },
}


# ---------------------------------------------------------------------------
# 1. Parameter & fail-closed validation
# ---------------------------------------------------------------------------


def test_prose_parameters_default_and_with_layout_helpers() -> None:
    assert VALID_LAYOUTS == frozenset({"flat", "grouped", "manifest"})
    assert ProseParameters().layout == "flat"
    for preset in _ALL_CANONICAL_PRESETS:
        assert preset.layout == "flat"
        for layout in _ALL_LAYOUTS:
            via_method = preset.with_layout(layout)
            via_replace = replace(preset, layout=layout)
            assert via_method == via_replace
            assert via_method.layout == layout
            assert via_method.distribution_level == preset.distribution_level
            assert via_method.lexical_mask == preset.lexical_mask
            assert via_method.thematic_naming == preset.thematic_naming
            assert via_method.embedding == preset.embedding


@pytest.mark.parametrize("bad_layout", ["compact", "", "FLAT", "table", None, 123])
def test_invalid_layouts_fail_closed_everywhere(bad_layout: Any) -> None:
    with pytest.raises(UnsupportedParameterCombinationError):
        ProseParameters(layout=bad_layout)

    with pytest.raises(UnsupportedParameterCombinationError):
        L0_PRESET.with_layout(bad_layout)

    with pytest.raises(UnsupportedParameterCombinationError):
        replace(L2_PRESET, layout=bad_layout)

    # Bypass __post_init__ to verify render_deterministic also enforces fail-closed validation
    mutated = ProseParameters()
    object.__setattr__(mutated, "layout", bad_layout)
    with pytest.raises(UnsupportedParameterCombinationError):
        render_deterministic(
            _REPRESENTATIVE_SPECS["bipartite_vertex_cover"],
            mutated,
            "bipartite_vertex_cover",
        )

    with pytest.raises(UnsupportedParameterCombinationError):
        prose_checks.check("Ordinary narrative text.", layout=bad_layout)


@pytest.mark.parametrize("layout", _ALL_LAYOUTS)
def test_l3_preset_with_any_layout_raises_not_implemented(layout: str) -> None:
    params = L3_PRESET.with_layout(layout)
    for theory_name in _CORE_THEORIES:
        with pytest.raises(NotImplementedError):
            render_deterministic(
                _REPRESENTATIVE_SPECS[theory_name],
                params,
                theory_name,
            )


@pytest.mark.parametrize("layout", _STRUCTURED_LAYOUTS)
def test_non_canonical_base_params_with_structured_layouts_fail_closed(layout: str) -> None:
    non_canonical_cases = [
        ProseParameters(
            distribution_level=0,
            lexical_mask="masked",
            thematic_naming=False,
            embedding="isolated",
            layout=layout,
        ),
        ProseParameters(
            distribution_level=1,
            lexical_mask="masked",
            thematic_naming=True,
            embedding="naturalised",
            layout=layout,
        ),
        ProseParameters(
            distribution_level=2,
            lexical_mask="explicit",
            thematic_naming=False,
            embedding="isolated",
            layout=layout,
        ),
    ]
    spec = _REPRESENTATIVE_SPECS["bipartite_vertex_cover"]
    for bad_params in non_canonical_cases:
        with pytest.raises(UnsupportedParameterCombinationError):
            render_deterministic(spec, bad_params, "bipartite_vertex_cover")


def test_prose_checks_manifest_vs_flat_and_grouped_rules() -> None:
    table_text = (
        "Network of 2 vertices.\n"
        "| Vertex | Connected vertices |\n"
        "| --- | --- |\n"
        "| A | B |"
    )
    bullet_text = "Summary list:\n- Alpha: connects to Beta."

    # Manifest permits structured tables and bullet rosters
    assert prose_checks.check(table_text, _UNION_LEAK_PATTERNS, layout="manifest") == []
    assert prose_checks.check(bullet_text, _UNION_LEAK_PATTERNS, layout="manifest") == []

    # Flat and grouped still flag tables and bullet lists as CRITICAL cheat_format
    for strict_layout in ("flat", "grouped"):
        for structured_sample in (table_text, bullet_text):
            findings = prose_checks.check(
                structured_sample, _UNION_LEAK_PATTERNS, layout=strict_layout
            )
            rule_ids = {f.rule_id for f in findings}
            severities = {f.rule_id: f.severity for f in findings}
            assert "cheat_format" in rule_ids
            assert severities["cheat_format"] == "CRITICAL"

    # Manifest still catches constraint_leak, meta_framing, markdown_residue,
    # resource_drift, and explicit name:/alias: mappings.
    leak_cases = [
        (
            "Network of 2 vertices. This move is forbidden.\n| Vertex | Links |\n| --- | --- |\n| A | B |",
            "constraint_leak",
            "CRITICAL",
        ),
        (
            "Network of 2 vertices. k: 2.\n| Vertex | Links |\n| --- | --- |\n| A | B |",
            "constraint_leak",
            "CRITICAL",
        ),
        (
            "Schedule with deadline: 5.\n| Task | Duration |\n| --- | --- |\n| A | 2 |",
            "constraint_leak",
            "CRITICAL",
        ),
        (
            "Your objective in this puzzle is clear.\n| Vertex | Links |\n| --- | --- |\n| A | B |",
            "meta_framing",
            "WARNING",
        ),
        (
            "# Heading\n**Bold text** in table.\n| Vertex | Links |\n| --- | --- |\n| A | B |",
            "markdown_residue",
            "WARNING",
        ),
        (
            "Put the fox inside a cage.\n| Item | Conflicts |\n| --- | --- |\n| A | B |",
            "resource_drift",
            "WARNING",
        ),
        (
            "name: Alpha\n| Vertex | Links |\n| --- | --- |\n| A | B |",
            "cheat_format",
            "CRITICAL",
        ),
        (
            "alias: Beta\n| Vertex | Links |\n| --- | --- |\n| A | B |",
            "cheat_format",
            "CRITICAL",
        ),
    ]
    for sample, expected_rule, expected_severity in leak_cases:
        findings = prose_checks.check(sample, _UNION_LEAK_PATTERNS, layout="manifest")
        matched = [f for f in findings if f.rule_id == expected_rule]
        assert matched, f"Expected {expected_rule} for sample {sample!r}, got {findings}"
        assert matched[0].severity == expected_severity


# ---------------------------------------------------------------------------
# 2. Flat backwards compatibility
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("theory_name", _CORE_THEORIES)
@pytest.mark.parametrize("preset", _DETERMINISTIC_PRESETS, ids=_preset_id)
def test_flat_layout_backwards_compatibility_byte_identical(
    theory_name: str,
    preset: ProseParameters,
) -> None:
    spec = _REPRESENTATIVE_SPECS[theory_name]
    assert preset.with_layout("flat") == preset
    theme_data = (
        load_theme_data(theory_name, "logistics", spec, strict=True)
        if preset.thematic_naming
        else None
    )
    out_default = render_deterministic(spec, preset, theory_name, theme_data=theme_data)
    out_explicit = render_deterministic(
        spec, preset.with_layout("flat"), theory_name, theme_data=theme_data
    )
    assert out_default == out_explicit


def _flat_golden_digest(theory_name: str, preset: ProseParameters) -> str:
    """Hash flat prose for the representative, isolated, and dense specs of one theory."""
    specs = (
        _REPRESENTATIVE_SPECS[theory_name],
        _build_isolated_neutral_specs()[theory_name][0],
        _DENSE_SCALED_SPECS[theory_name],
    )
    texts = []
    for spec in specs:
        theme_data = (
            load_theme_data(theory_name, "logistics", spec, strict=True)
            if preset.thematic_naming
            else None
        )
        texts.append(render_deterministic(spec, preset, theory_name, theme_data=theme_data))
    return hashlib.sha256("\n".join(texts).encode("ascii")).hexdigest()[:16]


# Generated from main @ 01016ef, before layouts existed. Update only for an intentional
# change to flat prose.
_FLAT_GOLDEN_DIGESTS: dict[str, tuple[str, str, str, str]] = {
    "pair_exclusion": (
        "f7b0bc208747301f",
        "71f0966e97f7da9c",
        "94054a2c91eff6ce",
        "684cb126932d46af",
    ),
    "step_precedence": (
        "f919b5720cadec18",
        "6c4b19645b0abf21",
        "f0370e7413aedf8c",
        "11e186fb7c13736e",
    ),
    "critical_path_scheduling": (
        "419f31c690155e5f",
        "ec1becaab4259961",
        "b613a316213549fb",
        "2e5cbbc49ebef6da",
    ),
    "bipartite_vertex_cover": (
        "ae292265a75304bc",
        "d388150ee59b0742",
        "1ac6d7aa37607de4",
        "80faec1f02012e51",
    ),
    "weighted_exclusion": (
        "877478a1a41b2b23",
        "35280c0c684b103a",
        "5a70a799731578fc",
        "616b265ebe75ba21",
    ),
    "parallel_workflow_cover": (
        "9e18d1eaa585aedc",
        "b8a4fe7195f6c5c0",
        "6bdee9dc8b276747",
        "56fbed63d3b85807",
    ),
    "binary_clause_logic": (
        "da9138dd14589f30",
        "5252f1bcc49a3e8d",
        "8b0ce8ea38f79762",
        "884d1c4fa6c86ebb",
    ),
    "temporal_clause_logic": (
        "ac9f05aa30be6f9c",
        "7ecb35c6a69d4419",
        "c32cf43f0c26a5f7",
        "76dda11ce0910544",
    ),
}


@pytest.mark.parametrize("theory_name", _CORE_THEORIES)
def test_flat_layout_matches_pre_layout_golden_digests(theory_name: str) -> None:
    digests = tuple(_flat_golden_digest(theory_name, p) for p in _DETERMINISTIC_PRESETS)
    assert digests == _FLAT_GOLDEN_DIGESTS[theory_name]


# ---------------------------------------------------------------------------
# 3. Full 8-theory x 4-preset x 3-layout matrix
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("theory_name", _CORE_THEORIES)
@pytest.mark.parametrize("preset", _DETERMINISTIC_PRESETS, ids=_preset_id)
@pytest.mark.parametrize("layout", _ALL_LAYOUTS)
def test_full_core_suite_matrix_determinism_ascii_newlines_checks_invariants(
    theory_name: str,
    preset: ProseParameters,
    layout: str,
) -> None:
    spec = _REPRESENTATIVE_SPECS[theory_name]
    params = preset.with_layout(layout)
    theme_data = (
        load_theme_data(theory_name, "logistics", spec, strict=True)
        if params.thematic_naming
        else {}
    )
    out1 = render_deterministic(
        spec, params, theory_name, theme_data=theme_data or None
    )
    out2 = render_deterministic(
        spec, params, theory_name, theme_data=theme_data or None
    )

    assert out1 == out2
    assert isinstance(out1, str) and len(out1) > 20
    assert out1.isascii()

    if layout in ("flat", "grouped"):
        assert "\n" not in out1
    else:
        assert "\n\n" not in out1
        assert "\n| " in out1

    findings = prose_checks.check(out1, _UNION_LEAK_PATTERNS, layout=params.layout)
    assert findings == [], (
        f"{theory_name} {_preset_id(preset)} layout={layout}: {findings}"
    )

    run_pre_extract_invariants(out1, spec, theme_data, theory_name=theory_name)


# ---------------------------------------------------------------------------
# 4. Edge cases & isolated-entity preservation
# ---------------------------------------------------------------------------


def _build_isolated_neutral_specs() -> dict[str, tuple[dict[str, Any], list[str]]]:
    """Return (spec, isolated_raw_ids) with contiguous v0..v7 and v3 (and v6) isolated."""
    v8 = [f"v{i}" for i in range(8)]
    return {
        "bipartite_vertex_cover": (
            {
                "theory": "bipartite_vertex_cover",
                "vertices": v8,
                "edges": [["v0", "v4"], ["v1", "v5"], ["v2", "v7"], ["v0", "v5"]],
                "k": 2,
            },
            ["v3", "v6"],
        ),
        "weighted_exclusion": (
            {
                "theory": "weighted_exclusion",
                "entities": v8,
                "conflicts": [["v0", "v4"], ["v1", "v5"], ["v2", "v7"]],
                "weights": {v: (idx + 1) for idx, v in enumerate(v8)},
                "budget": 6,
            },
            ["v3", "v6"],
        ),
        "critical_path_scheduling": (
            {
                "theory": "critical_path_scheduling",
                "entities": v8,
                "durations": {v: (idx % 3) + 1 for idx, v in enumerate(v8)},
                "dependencies": [["v0", "v1"], ["v1", "v2"], ["v4", "v5"], ["v5", "v7"]],
                "deadline": 10,
            },
            ["v3", "v6"],
        ),
        "parallel_workflow_cover": (
            {
                "theory": "parallel_workflow_cover",
                "entities": v8,
                "dependencies": [["v0", "v1"], ["v1", "v2"], ["v4", "v5"], ["v5", "v7"]],
                "workers": 4,
            },
            ["v3", "v6"],
        ),
        "pair_exclusion": (
            {
                "theory": "pair_exclusion",
                "objects": ["Escort", *v8],
                "escort": "Escort",
                "start": {o: "L" for o in ["Escort", *v8]},
                "goal": {o: "R" for o in ["Escort", *v8]},
                "predation": [["v0", "v4"], ["v1", "v5"], ["v2", "v7"]],
                "capacity": 2,
            },
            ["v3", "v6"],
        ),
        "step_precedence": (
            {
                "theory": "step_precedence",
                "entities": v8,
                "dependencies": [["v0", "v1"], ["v1", "v2"], ["v4", "v5"], ["v5", "v7"]],
            },
            ["v3", "v6"],
        ),
        "binary_clause_logic": (
            {
                "theory": "binary_clause_logic",
                "propositions": v8,
                "clauses": [
                    {"type": "assertion", "lit": {"var": "v0", "negated": False}},
                    {
                        "type": "implication",
                        "ante": {"var": "v1", "negated": False},
                        "cons": {"var": "v2", "negated": False},
                    },
                    {
                        "type": "disjunction",
                        "literals": [
                            {"var": "v4", "negated": False},
                            {"var": "v5", "negated": True},
                        ],
                    },
                    {
                        "type": "implication",
                        "ante": {"var": "v5", "negated": False},
                        "cons": {"var": "v7", "negated": False},
                    },
                ],
            },
            ["v3", "v6"],
        ),
        "temporal_clause_logic": (
            {
                "theory": "temporal_clause_logic",
                "propositions": v8,
                "horizon": 2,
                "clauses": [
                    {"type": "assertion", "lit": {"var": "v0", "negated": False, "step": 0}},
                    {
                        "type": "implication",
                        "ante": {"var": "v1", "negated": False},
                        "cons": {"var": "v2", "negated": False},
                    },
                    {
                        "type": "disjunction",
                        "literals": [
                            {"var": "v4", "negated": False, "step": 1},
                            {"var": "v5", "negated": True, "step": 2},
                        ],
                    },
                    {
                        "type": "implication",
                        "ante": {"var": "v5", "negated": False, "step": 1},
                        "cons": {"var": "v7", "negated": False, "step": 2},
                    },
                ],
            },
            ["v3", "v6"],
        ),
    }


_ISOLATED_NEUTRAL_SPECS = _build_isolated_neutral_specs()


@pytest.mark.parametrize("theory_name", _CORE_THEORIES)
@pytest.mark.parametrize("layout", _ALL_LAYOUTS)
def test_isolated_entities_preserved_neutral_and_themed(
    theory_name: str,
    layout: str,
) -> None:
    spec, isolated_ids = _ISOLATED_NEUTRAL_SPECS[theory_name]

    # Neutral contiguous v0..v7 (exercises range compression + isolated entity preservation)
    neutral_params = L0_PRESET.with_layout(layout)
    neutral_out = render_deterministic(spec, neutral_params, theory_name)
    assert neutral_out.isascii()
    for iso in isolated_ids:
        assert iso in neutral_out, (
            f"{theory_name} neutral layout={layout} dropped isolated {iso!r}: {neutral_out}"
        )
    assert prose_checks.check(neutral_out, _UNION_LEAK_PATTERNS, layout=layout) == []
    run_pre_extract_invariants(neutral_out, spec, {}, theory_name=theory_name)

    # Also test single isolated entity (singular grammar branch)
    single_iso_spec = copy.deepcopy(spec)
    if theory_name == "bipartite_vertex_cover":
        single_iso_spec["edges"].append(["v2", "v6"])
    elif theory_name == "weighted_exclusion":
        single_iso_spec["conflicts"].append(["v2", "v6"])
    elif theory_name in ("critical_path_scheduling", "parallel_workflow_cover", "step_precedence"):
        single_iso_spec["dependencies"].append(["v5", "v6"])
    elif theory_name == "pair_exclusion":
        single_iso_spec["predation"].append(["v2", "v6"])
    elif theory_name == "binary_clause_logic":
        single_iso_spec["clauses"].append(
            {"type": "assertion", "lit": {"var": "v6", "negated": False}}
        )
    elif theory_name == "temporal_clause_logic":
        single_iso_spec["clauses"].append(
            {"type": "assertion", "lit": {"var": "v6", "negated": False, "step": 0}}
        )
    single_out = render_deterministic(single_iso_spec, neutral_params, theory_name)
    assert "v3" in single_out
    assert prose_checks.check(single_out, _UNION_LEAK_PATTERNS, layout=layout) == []
    run_pre_extract_invariants(single_out, single_iso_spec, {}, theory_name=theory_name)

    # Themed names
    td = load_theme_data(theory_name, "logistics", spec, strict=True)
    themed_params = L2_PRESET.with_layout(layout)
    themed_out = render_deterministic(spec, themed_params, theory_name, theme_data=td)
    assert themed_out.isascii()
    for iso in isolated_ids:
        themed_iso = td["name_map"][iso]
        assert themed_iso in themed_out, (
            f"{theory_name} themed layout={layout} dropped isolated {themed_iso!r}"
        )
    assert prose_checks.check(themed_out, _UNION_LEAK_PATTERNS, layout=layout) == []
    run_pre_extract_invariants(themed_out, spec, td, theory_name=theory_name)


@pytest.mark.parametrize("layout", _ALL_LAYOUTS)
@pytest.mark.parametrize("preset", (L0_PRESET, L1_PRESET, L2_PRESET), ids=_preset_id)
def test_empty_relations_and_single_entity_edge_cases(
    layout: str,
    preset: ProseParameters,
) -> None:
    params = preset.with_layout(layout)
    edge_specs: list[tuple[str, dict[str, Any]]] = [
        # Empty relations on multi-entity specs
        (
            "bipartite_vertex_cover",
            {"theory": "bipartite_vertex_cover", "vertices": ["A", "B"], "edges": [], "k": 0},
        ),
        (
            "weighted_exclusion",
            {
                "theory": "weighted_exclusion",
                "entities": ["A", "B"],
                "conflicts": [],
                "weights": {"A": 1.5, "B": 2.0},
                "budget": 0,
            },
        ),
        (
            "critical_path_scheduling",
            {
                "theory": "critical_path_scheduling",
                "entities": ["A", "B"],
                "durations": {"A": 1, "B": 2},
                "dependencies": [],
                "deadline": 2,
            },
        ),
        (
            "parallel_workflow_cover",
            {
                "theory": "parallel_workflow_cover",
                "entities": ["A", "B"],
                "dependencies": [],
                "workers": 2,
            },
        ),
        (
            "step_precedence",
            {
                "theory": "step_precedence",
                "entities": ["A", "B"],
                "dependencies": [],
            },
        ),
        # Single-entity specs (k=0, k=1, budget=0, float weight 1.5, duration=1, workers=1)
        (
            "bipartite_vertex_cover",
            {"theory": "bipartite_vertex_cover", "vertices": ["OnlyV"], "edges": [], "k": 0},
        ),
        (
            "bipartite_vertex_cover",
            {"theory": "bipartite_vertex_cover", "vertices": ["OnlyV"], "edges": [], "k": 1},
        ),
        (
            "weighted_exclusion",
            {
                "theory": "weighted_exclusion",
                "entities": ["OnlyW"],
                "conflicts": [],
                "weights": {"OnlyW": 1.5},
                "budget": 0,
            },
        ),
        (
            "critical_path_scheduling",
            {
                "theory": "critical_path_scheduling",
                "entities": ["OnlyT"],
                "durations": {"OnlyT": 1},
                "dependencies": [],
                "deadline": 1,
            },
        ),
        (
            "parallel_workflow_cover",
            {
                "theory": "parallel_workflow_cover",
                "entities": ["OnlyP"],
                "dependencies": [],
                "workers": 1,
            },
        ),
        (
            "step_precedence",
            {
                "theory": "step_precedence",
                "entities": ["OnlyS"],
                "dependencies": [],
            },
        ),
        (
            "binary_clause_logic",
            {
                "theory": "binary_clause_logic",
                "propositions": ["OnlyProp"],
                "clauses": [
                    {"type": "assertion", "lit": {"var": "OnlyProp", "negated": False}}
                ],
            },
        ),
        (
            "temporal_clause_logic",
            {
                "theory": "temporal_clause_logic",
                "propositions": ["OnlyTProp"],
                "horizon": 1,
                "clauses": [
                    {
                        "type": "assertion",
                        "lit": {"var": "OnlyTProp", "negated": True, "step": 0},
                    }
                ],
            },
        ),
    ]

    for theory_name, spec in edge_specs:
        out = render_deterministic(spec, params, theory_name)
        assert out.isascii()
        if layout in ("flat", "grouped"):
            assert "\n" not in out
        else:
            assert "\n\n" not in out
        assert prose_checks.check(out, _UNION_LEAK_PATTERNS, layout=layout) == []
        run_pre_extract_invariants(out, spec, {}, theory_name=theory_name)


@pytest.mark.parametrize("layout", _ALL_LAYOUTS)
@pytest.mark.parametrize("preset", (L0_PRESET, L1_PRESET, L2_PRESET), ids=_preset_id)
def test_pair_exclusion_non_uniform_banks_and_empty_objects(
    layout: str,
    preset: ProseParameters,
) -> None:
    params = preset.with_layout(layout)
    non_uniform_spec: dict[str, Any] = {
        "theory": "pair_exclusion",
        "objects": ["Farmer", "Wolf", "Goat", "Cabbage"],
        "escort": "Farmer",
        "start": {"Farmer": "L", "Wolf": "L", "Goat": "R", "Cabbage": "R"},
        "goal": {"Farmer": "R", "Wolf": "R", "Goat": "L", "Cabbage": "R"},
        "predation": [["Wolf", "Goat"], ["Goat", "Cabbage"]],
        "capacity": 1,
    }
    out_nu = render_deterministic(non_uniform_spec, params, "pair_exclusion")
    assert out_nu.isascii()
    assert "left bank" in out_nu and "right bank" in out_nu
    assert prose_checks.check(out_nu, _UNION_LEAK_PATTERNS, layout=layout) == []
    run_pre_extract_invariants(out_nu, non_uniform_spec, {}, theory_name="pair_exclusion")

    if layout in _STRUCTURED_LAYOUTS:
        # Reversing objects list and start/goal dict order must stay byte-identical
        shuffled_nu = {
            **non_uniform_spec,
            "objects": list(reversed(non_uniform_spec["objects"])),
            "start": dict(reversed(list(non_uniform_spec["start"].items()))),
            "goal": dict(reversed(list(non_uniform_spec["goal"].items()))),
            "predation": [["Cabbage", "Goat"], ["Goat", "Wolf"]],
        }
        assert render_deterministic(shuffled_nu, params, "pair_exclusion") == out_nu

    # Empty objects=[] with explicit predation pairs
    empty_objects_spec = {
        "theory": "pair_exclusion",
        "objects": [],
        "escort": "Farmer",
        "predation": [["Wolf", "Goat"]],
        "capacity": 1,
    }
    out_empty = render_deterministic(empty_objects_spec, params, "pair_exclusion")
    assert out_empty.isascii()
    assert "Farmer" in out_empty and "Wolf" in out_empty and "Goat" in out_empty
    assert prose_checks.check(out_empty, _UNION_LEAK_PATTERNS, layout=layout) == []
    run_pre_extract_invariants(out_empty, empty_objects_spec, {}, theory_name="pair_exclusion")


@pytest.mark.parametrize("layout", _ALL_LAYOUTS)
@pytest.mark.parametrize("preset", (L0_PRESET, L1_PRESET, L2_PRESET), ids=_preset_id)
def test_temporal_clause_logic_all_temporal_scopes_and_horizon(
    layout: str,
    preset: ProseParameters,
) -> None:
    spec = {
        "theory": "temporal_clause_logic",
        "propositions": ["Alpha", "Beta", "Gamma", "Delta"],
        "horizon": 4,
        "clauses": [
            # Stepless assertion, implication, disjunction
            {"type": "assertion", "lit": {"var": "Alpha", "negated": False}},
            {
                "type": "implication",
                "ante": {"var": "Alpha", "negated": False},
                "cons": {"var": "Beta", "negated": False},
            },
            {
                "type": "disjunction",
                "literals": [
                    {"var": "Beta", "negated": False},
                    {"var": "Gamma", "negated": True},
                ],
            },
            # Same-step implication and disjunction at step 2
            {
                "type": "implication",
                "ante": {"var": "Beta", "negated": True, "step": 2},
                "cons": {"var": "Delta", "negated": False, "step": 2},
            },
            {
                "type": "disjunction",
                "literals": [
                    {"var": "Alpha", "negated": True, "step": 2},
                    {"var": "Delta", "negated": False, "step": 2},
                ],
            },
            # Forward cross-step implication (0 -> 3) and disjunction (0, 3)
            {
                "type": "implication",
                "ante": {"var": "Alpha", "negated": False, "step": 0},
                "cons": {"var": "Gamma", "negated": False, "step": 3},
            },
            {
                "type": "disjunction",
                "literals": [
                    {"var": "Beta", "negated": False, "step": 0},
                    {"var": "Delta", "negated": False, "step": 3},
                ],
            },
            # Backward cross-step implication (3 -> 1) and cross-step disjunction (3, 1)
            {
                "type": "implication",
                "ante": {"var": "Gamma", "negated": False, "step": 3},
                "cons": {"var": "Beta", "negated": True, "step": 1},
            },
            {
                "type": "disjunction",
                "literals": [
                    {"var": "Delta", "negated": True, "step": 3},
                    {"var": "Alpha", "negated": False, "step": 1},
                ],
            },
        ],
    }
    params = preset.with_layout(layout)
    out = render_deterministic(spec, params, "temporal_clause_logic")
    assert out.isascii()
    assert "4" in out
    if layout == "manifest":
        assert "| all |" in out
        assert "| t=2 |" in out
        assert "| 0->3 |" in out
        assert "| 3->1 |" in out
        assert "| 1->3 |" in out
    elif layout == "grouped":
        assert "0 to 3" in out
        assert "3 to 1" in out
        assert "1 to 3" in out
        assert "\n" not in out

    assert prose_checks.check(out, _UNION_LEAK_PATTERNS, layout=layout) == []
    run_pre_extract_invariants(out, spec, {}, theory_name="temporal_clause_logic")


def test_detect_contiguous_range_unit_cases() -> None:
    assert detect_contiguous_range(["v0", "v1", "v2", "v3", "v4", "v5"]) == ("v0", "v5")
    # Order-independent and supports non-zero start
    assert detect_contiguous_range(["p5", "p2", "p4", "p3"]) == ("p2", "p5")
    # Leading zeros rejected
    assert detect_contiguous_range(["v01", "v02", "v03", "v04"]) is None
    assert detect_contiguous_range(["v00", "v01", "v02", "v03"]) is None
    # Non-contiguous gap rejected
    assert detect_contiguous_range(["v0", "v1", "v3", "v4"]) is None
    # Mixed prefixes rejected
    assert detect_contiguous_range(["v0", "v1", "u2", "v3"]) is None
    # Shorter than min_len rejected by default, accepted with explicit min_len
    assert detect_contiguous_range(["v0", "v1", "v2"]) is None
    assert detect_contiguous_range(["v0", "v1", "v2"], min_len=3) == ("v0", "v2")
    # Duplicates rejected
    assert detect_contiguous_range(["v0", "v1", "v2", "v2", "v3"]) is None
    # Non-indexed strings rejected
    assert detect_contiguous_range(["Alpha", "Beta", "Gamma", "Delta"]) is None


# ---------------------------------------------------------------------------
# 5. Input-order & orientation/flip invariance (all 8 theories x grouped/manifest)
# ---------------------------------------------------------------------------


def _scramble_spec(theory_name: str, spec: dict[str, Any]) -> dict[str, Any]:
    """Return a semantically identical spec with reversed/shuffled lists and flipped pairs."""
    out = copy.deepcopy(spec)
    if theory_name == "bipartite_vertex_cover":
        out["vertices"] = list(reversed(out["vertices"]))
        out["edges"] = [[v, u] for u, v in reversed(out["edges"])]
    elif theory_name == "weighted_exclusion":
        out["entities"] = list(reversed(out["entities"]))
        out["conflicts"] = [[v, u] for u, v in reversed(out["conflicts"])]
        out["weights"] = dict(reversed(list(out["weights"].items())))
    elif theory_name == "critical_path_scheduling":
        out["entities"] = list(reversed(out["entities"]))
        out["durations"] = dict(reversed(list(out["durations"].items())))
        out["dependencies"] = list(reversed(out["dependencies"]))
    elif theory_name == "parallel_workflow_cover":
        out["entities"] = list(reversed(out["entities"]))
        out["dependencies"] = list(reversed(out["dependencies"]))
    elif theory_name == "step_precedence":
        out["entities"] = list(reversed(out["entities"]))
        out["dependencies"] = list(reversed(out["dependencies"]))
    elif theory_name == "pair_exclusion":
        out["objects"] = list(reversed(out["objects"]))
        out["start"] = dict(reversed(list(out["start"].items())))
        out["goal"] = dict(reversed(list(out["goal"].items())))
        out["predation"] = [[v, u] for u, v in reversed(out["predation"])]
    elif theory_name in ("binary_clause_logic", "temporal_clause_logic"):
        out["propositions"] = list(reversed(out["propositions"]))
        flipped_clauses = []
        for clause in reversed(out["clauses"]):
            c = copy.deepcopy(clause)
            if c["type"] == "disjunction":
                c["literals"] = [c["literals"][1], c["literals"][0]]
            flipped_clauses.append(c)
        out["clauses"] = flipped_clauses
    else:
        raise AssertionError(f"Unhandled theory: {theory_name}")
    return out


@pytest.mark.parametrize("theory_name", _CORE_THEORIES)
@pytest.mark.parametrize("layout", _STRUCTURED_LAYOUTS)
@pytest.mark.parametrize("preset", (L0_PRESET, L1_PRESET, L2_PRESET), ids=_preset_id)
def test_input_order_and_orientation_flip_invariance(
    theory_name: str,
    layout: str,
    preset: ProseParameters,
) -> None:
    orig_spec = _REPRESENTATIVE_SPECS[theory_name]
    scrambled_spec = _scramble_spec(theory_name, orig_spec)
    params = preset.with_layout(layout)

    out_orig = render_deterministic(orig_spec, params, theory_name)
    out_scrambled = render_deterministic(scrambled_spec, params, theory_name)
    assert out_orig == out_scrambled, (
        f"{theory_name} {_preset_id(preset)} layout={layout} broke order/flip invariance"
    )

    # Also verify with a deterministic explicit name_map (order-independent mapping)
    if params.thematic_naming:
        td = load_theme_data(theory_name, "logistics", orig_spec, strict=True)
        out_themed_orig = render_deterministic(orig_spec, params, theory_name, theme_data=td)
        out_themed_scrambled = render_deterministic(
            scrambled_spec, params, theory_name, theme_data=td
        )
        assert out_themed_orig == out_themed_scrambled


# ---------------------------------------------------------------------------
# 6. Partition-blindness & anti-leakage tests
# ---------------------------------------------------------------------------


def _count_anchor_sides(
    anchors: list[str],
    left_set: set[str],
    right_set: set[str],
) -> tuple[int, int]:
    left = sum(1 for a in anchors if a in left_set)
    right = sum(1 for a in anchors if a in right_set)
    return left, right


def _extract_undirected_anchors(
    theory_name: str,
    spec: dict[str, Any],
) -> tuple[list[str], list[str]]:
    """Return (manifest_row_anchors, grouped_sentence_anchors) for an undirected theory."""
    manifest = render_deterministic(spec, L0_PRESET.with_layout("manifest"), theory_name)
    grouped = render_deterministic(spec, L0_PRESET.with_layout("grouped"), theory_name)

    if theory_name == "bipartite_vertex_cover":
        m_anchors = [line.split("|")[1].strip() for line in manifest.splitlines()[3:]]
        g_anchors = [
            sent.split("Vertex ", 1)[1].split(" is connected to ", 1)[0]
            for sent in grouped.split(". ")
            if sent.startswith("Vertex ") and " is connected to " in sent
        ]
        return m_anchors, g_anchors

    if theory_name == "weighted_exclusion":
        m_anchors = []
        for line in manifest.splitlines()[3:]:
            cells = [c.strip() for c in line.split("|")[1:-1]]
            if cells[2] != "-":
                m_anchors.append(cells[0])
        g_anchors = [
            sent.split("Item ", 1)[1].split(" conflicts with ", 1)[0]
            for sent in grouped.split(". ")
            if sent.startswith("Item ") and " conflicts with " in sent
        ]
        return m_anchors, g_anchors

    m_anchors = [line.split("|")[1].strip() for line in manifest.splitlines()[3:]]
    g_anchors = [
        sent.split("Without Escort, ", 1)[1].split(" may not be left unattended with ", 1)[0]
        for sent in grouped.split(". ")
        if sent.startswith("Without Escort, ") and " may not be left unattended with " in sent
    ]
    return m_anchors, g_anchors


@pytest.mark.parametrize(
    ("left_names", "right_names"),
    [
        ([f"L{i}" for i in range(8)], [f"R{i}" for i in range(8)]),
        ([f"v{i}" for i in range(8)], [f"v{i}" for i in range(8, 16)]),
    ],
    ids=["L_R_naming", "v0_v15_naming"],
)
def test_partition_blindness_undirected_grouping_and_renderers(
    left_names: list[str],
    right_names: list[str],
) -> None:
    left_set = set(left_names)
    right_set = set(right_names)
    undirected_theories = ("bipartite_vertex_cover", "weighted_exclusion", "pair_exclusion")

    total_left_edges = 0
    total_right_edges = 0
    manifest_counts: dict[str, list[int]] = {t: [0, 0] for t in undirected_theories}
    grouped_counts: dict[str, list[int]] = {t: [0, 0] for t in undirected_theories}

    for graph_idx in range(10):
        rng = random.Random(1000 + graph_idx)
        edges: list[list[str]] = [
            [u, v] for u in left_names for v in rng.sample(right_names, 4)
        ]

        grouped = group_undirected_edges(
            [(u, v) for u, v in edges],
            f"partition_check:{graph_idx}",
        )
        for anchor, partners in grouped:
            if anchor in left_set:
                total_left_edges += len(partners)
            else:
                assert anchor in right_set
                total_right_edges += len(partners)

        all_nodes = [*left_names, *right_names]
        specs = {
            "bipartite_vertex_cover": {
                "theory": "bipartite_vertex_cover",
                "vertices": all_nodes,
                "edges": edges,
                "k": 8,
            },
            "weighted_exclusion": {
                "theory": "weighted_exclusion",
                "entities": all_nodes,
                "conflicts": edges,
                "weights": {n: (1 + (i % 4)) for i, n in enumerate(all_nodes)},
                "budget": 16,
            },
            "pair_exclusion": {
                "theory": "pair_exclusion",
                "objects": ["Escort", *all_nodes],
                "escort": "Escort",
                "predation": edges,
                "capacity": 4,
            },
        }

        for theory_name, spec in specs.items():
            m_anchors, g_anchors = _extract_undirected_anchors(theory_name, spec)
            ml, mr = _count_anchor_sides(m_anchors, left_set, right_set)
            gl, gr = _count_anchor_sides(g_anchors, left_set, right_set)
            manifest_counts[theory_name][0] += ml
            manifest_counts[theory_name][1] += mr
            grouped_counts[theory_name][0] += gl
            grouped_counts[theory_name][1] += gr

    # Direct helper balance near 50% across 320 edges
    total_edges = total_left_edges + total_right_edges
    assert total_edges == 320
    left_frac = total_left_edges / total_edges
    assert 0.35 <= left_frac <= 0.65, f"Biased anchor fraction: {left_frac:.3f}"

    # Every undirected theory's grouped and manifest outputs must pick anchors from BOTH sides
    # and stay balanced across the 10-graph batch.
    for theory_name in undirected_theories:
        m_left, m_right = manifest_counts[theory_name]
        assert m_left > 0 and m_right > 0
        m_frac = m_left / (m_left + m_right)
        assert 0.30 <= m_frac <= 0.70, f"{theory_name} manifest left_frac={m_frac:.3f}"

        g_left, g_right = grouped_counts[theory_name]
        assert g_left > 0 and g_right > 0
        g_frac = g_left / (g_left + g_right)
        assert 0.30 <= g_frac <= 0.70, f"{theory_name} grouped left_frac={g_frac:.3f}"


@pytest.mark.parametrize("layout", _STRUCTURED_LAYOUTS)
def test_appended_cycle_or_contradiction_not_deterministically_last(layout: str) -> None:
    params = L0_PRESET.with_layout(layout)

    # 1. step_precedence: append cycle-closing edge [t5, t0] at end of dependencies across 16 instances
    sp_positions: set[int] = set()
    sp_last_count = 0
    for idx in range(16):
        ents = [f"s{idx}_{i}" for i in range(6)]
        deps = [[ents[i], ents[i + 1]] for i in range(5)]
        cycle_src = ents[5]
        deps.append([cycle_src, ents[0]])
        spec = {"theory": "step_precedence", "entities": ents, "dependencies": deps}
        out = render_deterministic(spec, params, "step_precedence")
        if layout == "manifest":
            items = [row.split("|")[1].strip() for row in out.splitlines()[3:]]
            pos = items.index(cycle_src)
        else:
            sents = out.rstrip(".").split(". ")[1:]
            pos = next(
                i for i, s in enumerate(sents) if s.startswith(f"{cycle_src} must precede")
            )
            items = sents
        sp_positions.add(pos)
        if pos == len(items) - 1:
            sp_last_count += 1
    assert sp_last_count < 16, f"step_precedence {layout}: appended cycle edge always landed last"
    assert len(sp_positions) > 1, f"step_precedence {layout}: fixed position {sp_positions}"

    # 2. binary_clause_logic: append contradicting negative assertion at end of clauses
    bcl_positions: set[int] = set()
    bcl_last_count = 0
    for idx in range(16):
        props = [f"b{idx}_{i}" for i in range(6)]
        clauses = [
            {"type": "assertion", "lit": {"var": props[0], "negated": False}},
            {
                "type": "implication",
                "ante": {"var": props[0], "negated": False},
                "cons": {"var": props[1], "negated": False},
            },
            {
                "type": "implication",
                "ante": {"var": props[1], "negated": False},
                "cons": {"var": props[2], "negated": False},
            },
            {
                "type": "disjunction",
                "literals": [
                    {"var": props[3], "negated": False},
                    {"var": props[4], "negated": False},
                ],
            },
            {
                "type": "implication",
                "ante": {"var": props[4], "negated": False},
                "cons": {"var": props[5], "negated": False},
            },
            # Contradicting negative assertion appended last
            {"type": "assertion", "lit": {"var": props[0], "negated": True}},
        ]
        spec = {"theory": "binary_clause_logic", "propositions": props, "clauses": clauses}
        out = render_deterministic(spec, params, "binary_clause_logic")
        if layout == "manifest":
            rows = out.splitlines()[3:]
            pos = next(i for i, r in enumerate(rows) if f"{props[0]}=false" in r)
            items = rows
        else:
            sents = out.rstrip(".").split(". ")[1:]
            pos = next(i for i, s in enumerate(sents) if f"{props[0]} is false" in s)
            items = sents
        bcl_positions.add(pos)
        if pos == len(items) - 1:
            bcl_last_count += 1
    assert bcl_last_count < 16, f"binary_clause_logic {layout}: appended contradiction always landed last"
    assert len(bcl_positions) > 1, f"binary_clause_logic {layout}: fixed position {bcl_positions}"

    # 3. temporal_clause_logic: append contradicting stepped assertion at step 0
    tcl_positions: set[int] = set()
    tcl_last_count = 0
    for idx in range(16):
        props = [f"tp{idx}_{i}" for i in range(5)]
        clauses = [
            {"type": "assertion", "lit": {"var": props[0], "negated": False, "step": 0}},
            {
                "type": "implication",
                "ante": {"var": props[0], "negated": False, "step": 0},
                "cons": {"var": props[1], "negated": False, "step": 0},
            },
            {
                "type": "implication",
                "ante": {"var": props[1], "negated": False, "step": 0},
                "cons": {"var": props[2], "negated": False, "step": 0},
            },
            {
                "type": "disjunction",
                "literals": [
                    {"var": props[3], "negated": False, "step": 0},
                    {"var": props[4], "negated": False, "step": 0},
                ],
            },
            # Contradicting negative assertion appended last in same scope t=0
            {"type": "assertion", "lit": {"var": props[0], "negated": True, "step": 0}},
        ]
        spec = {
            "theory": "temporal_clause_logic",
            "propositions": props,
            "horizon": 2,
            "clauses": clauses,
        }
        out = render_deterministic(spec, params, "temporal_clause_logic")
        if layout == "manifest":
            rows = out.splitlines()[3:]
            pos = next(i for i, r in enumerate(rows) if f"{props[0]}=false" in r)
            items = rows
        else:
            step0_body = out.split("At step 0, ", 1)[1].rstrip(".")
            frags = step0_body.split("; ")
            pos = next(i for i, f in enumerate(frags) if f"{props[0]} is false" in f)
            items = frags
        tcl_positions.add(pos)
        if pos == len(items) - 1:
            tcl_last_count += 1
    assert tcl_last_count < 16, f"temporal_clause_logic {layout}: appended contradiction always landed last"
    assert len(tcl_positions) > 1, f"temporal_clause_logic {layout}: fixed position {tcl_positions}"


# ---------------------------------------------------------------------------
# 7. MacroDAG explicit & latent invariance across all 3 layouts
# ---------------------------------------------------------------------------

# (twin_stem, downstream_indices_identical_in_latent_mode, upstream_index_differing)
_MACRO_DAG_TWINS: list[tuple[str, tuple[int, ...], int]] = [
    # Scalar-bridge twins
    ("budget_t12_t22a", (1,), 0),
    ("linear_t11_t12b", (1,), 0),
    # ENTITY_SET supergraph twins (including fan-in, diamond, skip, hourglass)
    ("fan_in_t11_t21_t22a", (2,), 1),
    ("diamond_t22b_t11_t21_t22a", (1, 2, 3), 0),
    ("skip_t11_t21_t22a", (1, 2), 0),
    ("hourglass_t31_t11_t22b_t22a_t12b", (1, 2, 3, 4), 0),
]


@pytest.mark.parametrize(
    "twin_stem,identical_downstream_indices,differing_upstream_index",
    _MACRO_DAG_TWINS,
    ids=[t[0] for t in _MACRO_DAG_TWINS],
)
@pytest.mark.parametrize("layout", _ALL_LAYOUTS)
@pytest.mark.parametrize(
    "preset,theme",
    [
        (L0_PRESET, None),
        (L2_PRESET, None),
        (L2_PRESET, "logistics"),
    ],
    ids=["L0-unthemed", "L2-unthemed", "L2-logistics"],
)
def test_macro_dag_explicit_and_latent_invariance_across_layouts(
    twin_stem: str,
    identical_downstream_indices: tuple[int, ...],
    differing_upstream_index: int,
    layout: str,
    preset: ProseParameters,
    theme: str | None,
) -> None:
    sat_spec = json.loads((_MACRO_DAG_DIR / f"{twin_stem}_sat.json").read_text(encoding="utf-8"))
    unsat_spec = json.loads((_MACRO_DAG_DIR / f"{twin_stem}_unsat.json").read_text(encoding="utf-8"))
    validated = validate_macro_dag_spec(sat_spec)
    unit_order = topological_unit_order(validated)
    leak_patterns = collect_macro_dag_leak_patterns(validated)
    params = preset.with_layout(layout)

    # Explicit mode checks on SAT spec
    explicit_prose = render_macro_dag(
        sat_spec, params, theme=theme, hide_bridge_values=False
    )
    assert explicit_prose.isascii()
    assert len(explicit_prose.split("\n\n")) == len(unit_order)
    assert prose_checks.check(
        explicit_prose, constraint_leak_patterns=leak_patterns, layout=params.layout
    ) == []

    # Latent mode checks on SAT and UNSAT twins
    sat_latent = render_macro_dag(
        sat_spec, params, theme=theme, hide_bridge_values=True
    )
    unsat_latent = render_macro_dag(
        unsat_spec, params, theme=theme, hide_bridge_values=True
    )
    assert sat_latent.isascii() and unsat_latent.isascii()
    sat_blocks = sat_latent.split("\n\n")
    unsat_blocks = unsat_latent.split("\n\n")
    assert len(sat_blocks) == len(unit_order)
    assert len(unsat_blocks) == len(unit_order)

    assert prose_checks.check(
        sat_latent, constraint_leak_patterns=leak_patterns, layout=params.layout
    ) == []
    assert prose_checks.check(
        unsat_latent, constraint_leak_patterns=leak_patterns, layout=params.layout
    ) == []

    # Upstream phase differs while every downstream phase is byte-identical
    assert sat_blocks[differing_upstream_index] != unsat_blocks[differing_upstream_index]
    for idx in identical_downstream_indices:
        assert sat_blocks[idx] == unsat_blocks[idx], (
            f"{twin_stem} layout={layout} phase {idx + 1} diverged in latent mode"
        )


# ---------------------------------------------------------------------------
# 8. Prompt-length reduction on dense scaled instances
# ---------------------------------------------------------------------------


def _build_dense_scaled_specs() -> dict[str, dict[str, Any]]:
    """Construct dense scaled specs across all 8 theories for compression benchmarks."""
    # 1. bipartite_vertex_cover: n=20 (10+10), 60 edges
    bvc_left = [f"v{i}" for i in range(10)]
    bvc_right = [f"v{i}" for i in range(10, 20)]
    bvc_edges = [
        [bvc_left[i], bvc_right[(i + offset) % 10]]
        for i in range(10)
        for offset in range(6)
    ]

    # 2. weighted_exclusion: n=16 (8+8), 40 conflicts
    we_left = [f"e{i}" for i in range(8)]
    we_right = [f"e{i}" for i in range(8, 16)]
    we_all = [*we_left, *we_right]
    we_conflicts = [
        [we_left[i], we_right[(i + offset) % 8]]
        for i in range(8)
        for offset in range(5)
    ]

    # 3. critical_path_scheduling: n=16, 48 DAG dependencies
    cps_ents = [f"t{i}" for i in range(16)]
    cps_deps = [
        [cps_ents[i], cps_ents[j]]
        for i in range(12)
        for j in range(i + 1, min(i + 6, 16))
    ]

    # 4. parallel_workflow_cover: n=16, 48 DAG dependencies
    pwc_ents = [f"w{i}" for i in range(16)]
    pwc_deps = [
        [pwc_ents[i], pwc_ents[j]]
        for i in range(12)
        for j in range(i + 1, min(i + 6, 16))
    ]

    # 5. pair_exclusion: dense (16 passengers + escort, 40 predation pairs)
    pe_left = [f"x{i}" for i in range(8)]
    pe_right = [f"x{i}" for i in range(8, 16)]
    pe_objs = ["Escort", *pe_left, *pe_right]
    pe_pairs = [
        [pe_left[i], pe_right[(i + offset) % 8]]
        for i in range(8)
        for offset in range(5)
    ]

    # 6. step_precedence: dense (n=16, 54 DAG dependencies)
    sp_ents = [f"s{i}" for i in range(16)]
    sp_deps = [
        [sp_ents[i], sp_ents[j]]
        for i in range(12)
        for j in range(i + 1, min(i + 6, 16))
    ]

    # 7. binary_clause_logic: n=16, 68 clauses (assertions + implications + disjunctions)
    bcl_props = [f"p{i}" for i in range(16)]
    bcl_clauses: list[dict[str, Any]] = [
        {"type": "assertion", "lit": {"var": bcl_props[i], "negated": bool(i % 2)}}
        for i in range(4)
    ]
    for i in range(8):
        for offset in (1, 2, 3, 4):
            bcl_clauses.append(
                {
                    "type": "implication",
                    "ante": {"var": bcl_props[i], "negated": False},
                    "cons": {"var": bcl_props[(i + offset) % 16], "negated": bool(offset % 2)},
                }
            )
    for i in range(8):
        for offset in (1, 2, 3, 4):
            bcl_clauses.append(
                {
                    "type": "disjunction",
                    "literals": [
                        {"var": bcl_props[i], "negated": True},
                        {"var": bcl_props[8 + ((i + offset) % 8)], "negated": False},
                    ],
                }
            )

    # 8. temporal_clause_logic: n=10, h=5, 68 clauses across stepless, same-step, cross-step
    tcl_props = [f"q{i}" for i in range(10)]
    tcl_clauses: list[dict[str, Any]] = [
        {"type": "assertion", "lit": {"var": tcl_props[i], "negated": bool(i % 2), "step": 0}}
        for i in range(4)
    ]
    for i in range(4):
        for offset in (1, 2, 3, 4):
            tcl_clauses.append(
                {
                    "type": "implication",
                    "ante": {"var": tcl_props[i], "negated": False},
                    "cons": {"var": tcl_props[(i + offset) % 10], "negated": False},
                }
            )
    for step in range(5):
        for i in range(3):
            for offset in (1, 2):
                tcl_clauses.append(
                    {
                        "type": "implication",
                        "ante": {"var": tcl_props[i], "negated": False, "step": step},
                        "cons": {
                            "var": tcl_props[(i + offset) % 10],
                            "negated": bool(offset % 2),
                            "step": step + 1,
                        },
                    }
                )
    for step in (1, 2, 3):
        for i in range(3):
            for offset in (1, 2):
                tcl_clauses.append(
                    {
                        "type": "disjunction",
                        "literals": [
                            {"var": tcl_props[i], "negated": True, "step": step},
                            {"var": tcl_props[5 + ((i + offset) % 5)], "negated": False, "step": step},
                        ],
                    }
                )

    return {
        "bipartite_vertex_cover": {
            "theory": "bipartite_vertex_cover",
            "vertices": [*bvc_left, *bvc_right],
            "edges": bvc_edges,
            "k": 10,
        },
        "weighted_exclusion": {
            "theory": "weighted_exclusion",
            "entities": we_all,
            "conflicts": we_conflicts,
            "weights": {ent: (1 + (i % 5)) for i, ent in enumerate(we_all)},
            "budget": 24,
        },
        "critical_path_scheduling": {
            "theory": "critical_path_scheduling",
            "entities": cps_ents,
            "durations": {ent: (1 + (i % 4)) for i, ent in enumerate(cps_ents)},
            "dependencies": cps_deps,
            "deadline": 40,
        },
        "parallel_workflow_cover": {
            "theory": "parallel_workflow_cover",
            "entities": pwc_ents,
            "dependencies": pwc_deps,
            "workers": 6,
        },
        "pair_exclusion": {
            "theory": "pair_exclusion",
            "objects": pe_objs,
            "escort": "Escort",
            "predation": pe_pairs,
            "capacity": 4,
        },
        "step_precedence": {
            "theory": "step_precedence",
            "entities": sp_ents,
            "dependencies": sp_deps,
        },
        "binary_clause_logic": {
            "theory": "binary_clause_logic",
            "propositions": bcl_props,
            "clauses": bcl_clauses,
        },
        "temporal_clause_logic": {
            "theory": "temporal_clause_logic",
            "propositions": tcl_props,
            "horizon": 5,
            "clauses": tcl_clauses,
        },
    }


_DENSE_SCALED_SPECS = _build_dense_scaled_specs()


@pytest.mark.parametrize("theory_name", _CORE_THEORIES)
def test_dense_scaled_prompt_length_reduction_at_least_2x(theory_name: str) -> None:
    spec = _DENSE_SCALED_SPECS[theory_name]
    td = load_theme_data(theory_name, "logistics", spec, strict=True)

    flat_text = render_deterministic(
        spec, L2_PRESET.with_layout("flat"), theory_name, theme_data=td
    )
    grouped_text = render_deterministic(
        spec, L2_PRESET.with_layout("grouped"), theory_name, theme_data=td
    )
    manifest_text = render_deterministic(
        spec, L2_PRESET.with_layout("manifest"), theory_name, theme_data=td
    )

    grouped_ratio = len(flat_text) / len(grouped_text)
    manifest_ratio = len(flat_text) / len(manifest_text)

    assert grouped_ratio >= 2.0, (
        f"{theory_name} grouped compression {grouped_ratio:.2f}x < 2.0x "
        f"(flat={len(flat_text)}, grouped={len(grouped_text)})"
    )
    assert manifest_ratio >= 2.0, (
        f"{theory_name} manifest compression {manifest_ratio:.2f}x < 2.0x "
        f"(flat={len(flat_text)}, manifest={len(manifest_text)})"
    )

    # Dense compressed outputs remain clean and invariant-preserving
    for layout_name, text in (("grouped", grouped_text), ("manifest", manifest_text)):
        assert text.isascii()
        assert prose_checks.check(text, _UNION_LEAK_PATTERNS, layout=layout_name) == []
        run_pre_extract_invariants(text, spec, td, theory_name=theory_name)


# ---------------------------------------------------------------------------
# 9. Adversarial review regression tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("layout", _STRUCTURED_LAYOUTS)
def test_pair_exclusion_latent_entity_set_wording_and_l2_hard_exclusion(
    layout: str,
) -> None:
    # Single isolated candidate item -> singular "Candidate item"
    spec_single_iso = {
        "theory": "pair_exclusion",
        "objects": ["Farmer", "Wolf", "Goat", "Cabbage"],
        "escort": "Farmer",
        "start": {"Farmer": "L", "Wolf": "L", "Goat": "L", "Cabbage": "L"},
        "goal": {"Farmer": "R", "Wolf": "R", "Goat": "R", "Cabbage": "R"},
        "predation": [["Wolf", "Goat"]],
        "capacity": 1,
    }
    # Two isolated candidate items -> plural "Candidate items"
    spec_multi_iso = {
        "theory": "pair_exclusion",
        "objects": ["Farmer", "Wolf", "Goat", "Cabbage", "Duck"],
        "escort": "Farmer",
        "start": {"Farmer": "L", "Wolf": "L", "Goat": "L", "Cabbage": "L", "Duck": "L"},
        "goal": {"Farmer": "R", "Wolf": "R", "Goat": "R", "Cabbage": "R", "Duck": "R"},
        "predation": [["Wolf", "Goat"]],
        "capacity": 1,
    }

    for preset in (L0_PRESET, L1_PRESET, L2_PRESET):
        params = preset.with_layout(layout)
        out_single = render_deterministic(
            spec_single_iso,
            params,
            "pair_exclusion",
            theme_data={"latent_entity_set": True},
        )
        assert (
            "Farmer and every active item start on the left bank and need to reach the right bank."
            in out_single
        )
        assert "All entities begin" not in out_single
        assert "Candidate item Cabbage has no unattended conflicts." in out_single
        assert "Passenger Cabbage" not in out_single
        assert prose_checks.check(out_single, _UNION_LEAK_PATTERNS, layout=layout) == []
        run_pre_extract_invariants(out_single, spec_single_iso, {}, theory_name="pair_exclusion")

        out_multi = render_deterministic(
            spec_multi_iso,
            params,
            "pair_exclusion",
            theme_data={"latent_entity_set": True},
        )
        assert "Candidate items " in out_multi
        assert " have no unattended conflicts." in out_multi
        assert "Passengers " not in out_multi
        assert prose_checks.check(out_multi, _UNION_LEAK_PATTERNS, layout=layout) == []
        run_pre_extract_invariants(out_multi, spec_multi_iso, {}, theory_name="pair_exclusion")

    if layout == "grouped":
        out_l2 = render_deterministic(
            spec_single_iso,
            L2_PRESET.with_layout("grouped"),
            "pair_exclusion",
            theme_data={"latent_entity_set": True},
        )
        assert "is never safe alongside" in out_l2
        assert "risks disrupting" not in out_l2

        out_l2_normal = render_deterministic(
            spec_single_iso,
            L2_PRESET.with_layout("grouped"),
            "pair_exclusion",
        )
        assert "is never safe alongside" in out_l2_normal
        assert "risks disrupting" not in out_l2_normal


def test_clause_logic_manifest_full_value_words_no_tf_collision() -> None:
    # 1. Real catalog spec 'equivalence_ring_5' containing proposition "T"
    catalog_path = _REPO_ROOT / "catalogs" / "binary_clause_logic" / "canonical.json"
    catalog_entries = json.loads(catalog_path.read_text(encoding="utf-8"))
    ring_spec = next(item for item in catalog_entries if item.get("name") == "equivalence_ring_5")
    assert "T" in ring_spec["propositions"]

    level_words = {
        0: ("true", "false"),
        1: ("active", "inactive"),
        2: ("holds", "absent"),
    }
    for preset in (L0_PRESET, L1_PRESET, L2_PRESET):
        pos_w, neg_w = level_words[preset.distribution_level]
        ring_out = render_deterministic(
            ring_spec, preset.with_layout("manifest"), "binary_clause_logic"
        )
        assert ring_out.isascii()
        assert f"T={pos_w}" in ring_out or f"T={neg_w}" in ring_out
        for bad_tok in ("T=T", "T=F", "T=Y", "T=N", "T=on", "T=off"):
            assert bad_tok not in ring_out
        assert prose_checks.check(ring_out, _UNION_LEAK_PATTERNS, layout="manifest") == []
        run_pre_extract_invariants(ring_out, ring_spec, {}, theory_name="binary_clause_logic")

    # 2. Inline binary_clause_logic & temporal_clause_logic specs with both "T" and "F"
    bcl_tf_spec = {
        "theory": "binary_clause_logic",
        "propositions": ["T", "F"],
        "clauses": [
            {"type": "assertion", "lit": {"var": "T", "negated": False}},
            {"type": "assertion", "lit": {"var": "F", "negated": True}},
            {
                "type": "implication",
                "ante": {"var": "T", "negated": True},
                "cons": {"var": "F", "negated": False},
            },
        ],
    }
    tcl_tf_spec = {
        "theory": "temporal_clause_logic",
        "propositions": ["T", "F"],
        "horizon": 2,
        "clauses": [
            {"type": "assertion", "lit": {"var": "T", "negated": False, "step": 0}},
            {"type": "assertion", "lit": {"var": "F", "negated": True, "step": 1}},
            {
                "type": "implication",
                "ante": {"var": "T", "negated": True, "step": 0},
                "cons": {"var": "F", "negated": False, "step": 2},
            },
        ],
    }
    for theory_name, spec in (
        ("binary_clause_logic", bcl_tf_spec),
        ("temporal_clause_logic", tcl_tf_spec),
    ):
        for preset in (L0_PRESET, L1_PRESET, L2_PRESET):
            pos_w, neg_w = level_words[preset.distribution_level]
            out = render_deterministic(spec, preset.with_layout("manifest"), theory_name)
            assert f"T={pos_w}" in out
            assert f"T={neg_w}" in out
            assert f"F={pos_w}" in out
            assert f"F={neg_w}" in out
            for bad_tok in ("T=T", "T=F", "F=T", "F=F", "T=Y", "T=N", "T=on", "T=off"):
                assert bad_tok not in out
            assert prose_checks.check(out, _UNION_LEAK_PATTERNS, layout="manifest") == []
            run_pre_extract_invariants(out, spec, {}, theory_name=theory_name)


@pytest.mark.parametrize("preset", (L0_PRESET, L1_PRESET, L2_PRESET), ids=_preset_id)
def test_binary_clause_logic_manifest_splits_contradictory_assertions(
    preset: ProseParameters,
) -> None:
    spec = {
        "theory": "binary_clause_logic",
        "propositions": ["P", "Q"],
        "clauses": [
            {"type": "assertion", "lit": {"var": "P", "negated": False}},
            {"type": "assertion", "lit": {"var": "P", "negated": True}},
            {
                "type": "implication",
                "ante": {"var": "P", "negated": False},
                "cons": {"var": "Q", "negated": False},
            },
        ],
    }
    out = render_deterministic(spec, preset.with_layout("manifest"), "binary_clause_logic")
    rows = out.splitlines()[3:]
    always_rows = [
        [c.strip() for c in row.split("|")[1:-1]]
        for row in rows
        if row.split("|")[1].strip() == "always"
    ]
    assert len(always_rows) == 2, f"Expected 2 separate polarity rows, got: {always_rows}"
    pos_w, neg_w = (("true", "false"), ("active", "inactive"), ("holds", "absent"))[
        preset.distribution_level
    ]
    req_cells = {row[1] for row in always_rows}
    assert req_cells == {f"P={pos_w}", f"P={neg_w}"}


@pytest.mark.parametrize("layout", _STRUCTURED_LAYOUTS)
def test_temporal_clause_logic_horizon_step_scope_is_scrambled(layout: str) -> None:
    params = L0_PRESET.with_layout(layout)
    horizon_positions: set[int] = set()
    horizon_last_count = 0

    for idx in range(16):
        props = [f"h{idx}_{i}" for i in range(4)]
        horizon = 2
        spec = {
            "theory": "temporal_clause_logic",
            "propositions": props,
            "horizon": horizon,
            "clauses": [
                # Stepless rule
                {
                    "type": "implication",
                    "ante": {"var": props[0], "negated": False},
                    "cons": {"var": props[1], "negated": False},
                },
                # Step 0 assertion
                {"type": "assertion", "lit": {"var": props[0], "negated": False, "step": 0}},
                # Transition 0 -> 1
                {
                    "type": "implication",
                    "ante": {"var": props[1], "negated": False, "step": 0},
                    "cons": {"var": props[2], "negated": False, "step": 1},
                },
                # Step 1 rule
                {
                    "type": "implication",
                    "ante": {"var": props[2], "negated": False, "step": 1},
                    "cons": {"var": props[3], "negated": False, "step": 1},
                },
                # Transition 1 -> 2
                {
                    "type": "implication",
                    "ante": {"var": props[3], "negated": False, "step": 1},
                    "cons": {"var": props[0], "negated": False, "step": 2},
                },
                # UNSAT-closing assertion at step=horizon (t=2)
                {"type": "assertion", "lit": {"var": props[0], "negated": True, "step": horizon}},
            ],
        }
        out = render_deterministic(spec, params, "temporal_clause_logic")
        if layout == "manifest":
            rows = out.splitlines()[3:]
            pos = next(
                i for i, r in enumerate(rows) if r.split("|")[1].strip() == f"t={horizon}"
            )
            total = len(rows)
        else:
            # Scope sentences start after intro + transition legend
            scope_sents = [
                s
                for s in out.rstrip(".").split(". ")
                if s.startswith(("At every step ", "At step ", "From step "))
            ]
            pos = next(
                i for i, s in enumerate(scope_sents) if s.startswith(f"At step {horizon}, ")
            )
            total = len(scope_sents)

        horizon_positions.add(pos)
        if pos == total - 1:
            horizon_last_count += 1

    assert horizon_last_count < 16, (
        f"temporal_clause_logic {layout}: step=horizon block/row always landed last"
    )
    assert len(horizon_positions) > 1, (
        f"temporal_clause_logic {layout}: step=horizon stuck at fixed position {horizon_positions}"
    )


def test_critical_path_scheduling_l2_grouped_grammar_two_and_three_targets() -> None:
    params = L2_PRESET.with_layout("grouped")

    spec_two = {
        "theory": "critical_path_scheduling",
        "entities": ["A", "B", "C"],
        "durations": {"A": 2, "B": 3, "C": 1},
        "dependencies": [["A", "B"], ["A", "C"]],
        "deadline": 6,
    }
    out_two = render_deterministic(spec_two, params, "critical_path_scheduling")
    assert (
        "Neither B nor C may start before A finishes." in out_two
        or "Neither C nor B may start before A finishes." in out_two
    )
    assert "None of " not in out_two
    assert prose_checks.check(out_two, _UNION_LEAK_PATTERNS, layout="grouped") == []

    spec_three = {
        "theory": "critical_path_scheduling",
        "entities": ["A", "B", "C", "D"],
        "durations": {"A": 2, "B": 3, "C": 1, "D": 2},
        "dependencies": [["A", "B"], ["A", "C"], ["A", "D"]],
        "deadline": 6,
    }
    out_three = render_deterministic(spec_three, params, "critical_path_scheduling")
    assert "None of " in out_three
    assert " may start before A finishes." in out_three
    none_clause = out_three.split("None of ", 1)[1].split(" may start before A finishes.", 1)[0]
    assert ", or " in none_clause
    assert " and " not in none_clause
    assert prose_checks.check(out_three, _UNION_LEAK_PATTERNS, layout="grouped") == []


def test_duplicate_undirected_edges_deduplicated_in_helper_and_renderers() -> None:
    deduped = group_undirected_edges([("v0", "v1"), ("v1", "v0")], "dup_seed")
    assert sum(len(partners) for _, partners in deduped) == 1

    dup_specs: list[tuple[str, dict[str, Any]]] = [
        (
            "bipartite_vertex_cover",
            {
                "theory": "bipartite_vertex_cover",
                "vertices": ["v0", "v1", "v2"],
                "edges": [["v0", "v1"], ["v1", "v0"], ["v0", "v2"]],
                "k": 1,
            },
        ),
        (
            "weighted_exclusion",
            {
                "theory": "weighted_exclusion",
                "entities": ["v0", "v1", "v2"],
                "conflicts": [["v0", "v1"], ["v1", "v0"], ["v0", "v2"]],
                "weights": {"v0": 2, "v1": 1, "v2": 3},
                "budget": 3,
            },
        ),
        (
            "pair_exclusion",
            {
                "theory": "pair_exclusion",
                "objects": ["Escort", "v0", "v1", "v2"],
                "escort": "Escort",
                "predation": [["v0", "v1"], ["v1", "v0"], ["v0", "v2"]],
                "capacity": 1,
            },
        ),
    ]
    for theory_name, spec in dup_specs:
        for layout in _STRUCTURED_LAYOUTS:
            out = render_deterministic(spec, L0_PRESET.with_layout(layout), theory_name)
            for dup_pattern in ("v1, v1", "v0, v0", "v1 and v1", "v0 and v0", "v1 or v1", "v0 or v0"):
                assert dup_pattern not in out, (
                    f"{theory_name} {layout} leaked duplicate partner {dup_pattern!r}: {out}"
                )
            assert prose_checks.check(out, _UNION_LEAK_PATTERNS, layout=layout) == []


def test_escape_md_cell_escapes_pipes_and_collapses_newlines() -> None:
    assert escape_md_cell("a|b") == r"a\|b"
    assert escape_md_cell("a|b|c") == r"a\|b\|c"
    assert escape_md_cell("line1\nline2|x") == r"line1 line2\|x"


def test_prose_checks_manifest_cheat_format_correction_does_not_forbid_tables() -> None:
    findings = prose_checks.check("name: Wolf", layout="manifest")
    cheat = [f for f in findings if f.rule_id == "cheat_format"]
    assert len(cheat) == 1
    assert cheat[0].severity == "CRITICAL"
    assert "Do not use tables" not in cheat[0].correction
    assert "name/alias" in cheat[0].correction

    for strict_layout in ("flat", "grouped"):
        strict_findings = prose_checks.check("name: Wolf", layout=strict_layout)
        strict_cheat = [f for f in strict_findings if f.rule_id == "cheat_format"]
        assert len(strict_cheat) == 1
        assert "Do not use tables" in strict_cheat[0].correction


# Every structured prompt must state its theory's rule, not only list the data. Each
# pattern accepts the wordings used across presets and CRC32-selected templates.
_RULE_STATEMENTS: dict[str, dict[str, str]] = {
    "pair_exclusion": {
        "grouped": (
            r"Without Farmer, \S+ may not be left unattended with "
            r"|Left unsupervised by Farmer, \S+ clashes with "
            r"|Without Farmer, \S+ is never safe alongside "
        ),
        "manifest": (
            r"no listed pair may be left together on either bank without Farmer\."
            r"|dangerous to one another whenever they share a bank without Farmer\."
            r"|no safe state leaves a listed pair together on either bank without Farmer\."
        ),
    },
    "step_precedence": {
        "grouped": r" must precede | is required before | waits? until \S+ finishes",
        "manifest": r"\| Must precede \|",
    },
    "critical_path_scheduling": {
        "grouped": (
            r"must finish before .* can begin"
            r"|is required before starting "
            r"|may (?:not )?start before \S+ finishes"
        ),
        "manifest": r"\| Must finish before start of \|",
    },
    "bipartite_vertex_cover": dict.fromkeys(
        _STRUCTURED_LAYOUTS,
        r"every link has at least one chosen endpoint"
        r"|at least one endpoint of every connection is picked"
        r"|every corridor meets at least one selected node"
        r"|leave no link devoid of a chosen endpoint"
        r"|any link without a chosen endpoint is invalid"
        r"|every shared edge must have at least one chosen member",
    ),
    "weighted_exclusion": dict.fromkeys(
        _STRUCTURED_LAYOUTS,
        r"every conflicting pair requires selecting at least one of its two members",
    ),
    "parallel_workflow_cover": dict.fromkeys(
        _STRUCTURED_LAYOUTS, r"direct(?:ly)? or transitive"
    ),
    "binary_clause_logic": {
        "grouped": r"\b(?:[Ii]f|[Ww]hen|[Ee]ither|[Vv]alid states|never true that)\b",
        "manifest": r"Each condition entails all listed requirements",
    },
    "temporal_clause_logic": {
        "grouped": r"each condition applies at step a and its outcome applies at step b",
        "manifest": (
            r"under 'a->b' the condition is evaluated at step a "
            r"and the requirements at step b"
        ),
    },
}
# Varying the bound changes the CRC32 seed, so every budget template gets exercised.
_BOUND_FIELDS: dict[str, str] = {
    "pair_exclusion": "capacity",
    "critical_path_scheduling": "deadline",
    "bipartite_vertex_cover": "k",
    "weighted_exclusion": "budget",
    "parallel_workflow_cover": "workers",
}


@pytest.mark.parametrize("theory_name", _CORE_THEORIES)
@pytest.mark.parametrize("layout", _STRUCTURED_LAYOUTS)
@pytest.mark.parametrize("preset", _DETERMINISTIC_PRESETS, ids=_preset_id)
def test_structured_layouts_state_the_theory_rule(
    theory_name: str,
    layout: str,
    preset: ProseParameters,
) -> None:
    rule = re.compile(_RULE_STATEMENTS[theory_name][layout])
    bound_field = _BOUND_FIELDS.get(theory_name)
    for bound in range(1, 31) if bound_field else (None,):
        spec = copy.deepcopy(_REPRESENTATIVE_SPECS[theory_name])
        if bound_field:
            spec[bound_field] = bound
        out = render_deterministic(spec, preset.with_layout(layout), theory_name)
        assert rule.search(out), f"{theory_name} {layout} never states its rule: {out}"
        assert prose_checks.check(out, _UNION_LEAK_PATTERNS, layout=layout) == []
