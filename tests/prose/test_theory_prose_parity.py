"""
Unit tests for Core Suite template-prose parity:
bipartite_vertex_cover, weighted_exclusion, parallel_workflow_cover,
binary_clause_logic, and temporal_clause_logic.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path

import pytest
from pydantic import BaseModel

from prose import equivalence_gate, prose_checks
from prose.certify_prose import (
    UnsupportedLevelError,
    _check_supported_config,
    load_theme_data,
)
from prose.prose_params import (
    L0_PRESET,
    L0_THEMED_PRESET,
    L1_PRESET,
    L2_PRESET,
    L3_PRESET,
)
from prose.template_render import render_deterministic
from theories.base import load_theory

_BIPARTITE_SPEC = {
    "theory": "bipartite_vertex_cover",
    "vertices": ["A", "B", "C", "D"],
    "edges": [["A", "B"], ["A", "C"], ["A", "D"]],
    "k": 1,
}

_WEIGHTED_SPEC = {
    "theory": "weighted_exclusion",
    "entities": ["A", "B", "C"],
    "conflicts": [["A", "B"], ["A", "C"]],
    "weights": {"A": 3, "B": 1, "C": 2},
    "budget": 3,
}

_PARALLEL_SPEC = {
    "theory": "parallel_workflow_cover",
    "entities": ["A", "B", "C", "D"],
    "dependencies": [["A", "B"], ["A", "C"], ["B", "D"]],
    "workers": 2,
}

_BINARY_CLAUSE_SPEC = {
    "theory": "binary_clause_logic",
    "propositions": ["P", "Q", "R"],
    "clauses": [
        {"type": "assertion", "lit": {"var": "P", "negated": False}},
        {
            "type": "implication",
            "ante": {"var": "P", "negated": False},
            "cons": {"var": "Q", "negated": False},
        },
        {
            "type": "disjunction",
            "literals": [
                {"var": "Q", "negated": False},
                {"var": "R", "negated": True},
            ],
        },
    ],
}

_TEMPORAL_CLAUSE_SPEC = {
    "theory": "temporal_clause_logic",
    "propositions": ["P", "Q"],
    "horizon": 2,
    "clauses": [
        {"type": "assertion", "lit": {"var": "P", "negated": False, "step": 0}},
        {
            "type": "implication",
            "ante": {"var": "P", "negated": False},
            "cons": {"var": "Q", "negated": False},
        },
        {
            "type": "disjunction",
            "literals": [
                {"var": "P", "negated": True, "step": 1},
                {"var": "Q", "negated": False, "step": 2},
            ],
        },
    ],
}

_NEW_THEORY_SPECS = [
    ("bipartite_vertex_cover", _BIPARTITE_SPEC),
    ("weighted_exclusion", _WEIGHTED_SPEC),
    ("parallel_workflow_cover", _PARALLEL_SPEC),
    ("binary_clause_logic", _BINARY_CLAUSE_SPEC),
    ("temporal_clause_logic", _TEMPORAL_CLAUSE_SPEC),
]


@pytest.mark.parametrize("theory_name,spec", _NEW_THEORY_SPECS)
def test_extractor_schema_validates_and_builds_json_schema(theory_name, spec):
    theory = load_theory(theory_name)
    schema = theory.extractor_schema()
    assert isinstance(schema, type)
    assert issubclass(schema, BaseModel)
    json_schema = schema.model_json_schema()
    assert "properties" in json_schema

    parsed = schema.model_validate(spec)
    dumped = parsed.model_dump()
    assert dumped["theory"] == theory_name
    assert theory.equivalence_check(spec, dumped) is True


def test_temporal_clause_extractor_schema_preserves_stepless_literals():
    theory = load_theory("temporal_clause_logic")
    schema = theory.extractor_schema()
    assert issubclass(schema, BaseModel)
    parsed = schema.model_validate(_TEMPORAL_CLAUSE_SPEC)
    dumped = parsed.model_dump()
    implication_clause = dumped["clauses"][1]
    assert "step" not in implication_clause["ante"]
    assert "step" not in implication_clause["cons"]


@pytest.mark.parametrize("theory_name,spec", _NEW_THEORY_SPECS)
def test_render_deterministic_presets_and_repeatability(theory_name, spec):
    for preset in (L0_PRESET, L0_THEMED_PRESET, L1_PRESET, L2_PRESET):
        out1 = render_deterministic(spec, preset, theory_name)
        out2 = render_deterministic(spec, preset, theory_name)
        assert isinstance(out1, str) and len(out1) > 20
        assert out1 == out2

    with pytest.raises(NotImplementedError):
        render_deterministic(spec, L3_PRESET, theory_name)


@pytest.mark.parametrize("theory_name,spec", _NEW_THEORY_SPECS)
def test_render_deterministic_name_map_and_missing_fields(theory_name, spec):
    if theory_name in ("bipartite_vertex_cover",):
        key_list = "vertices"
        first_key = spec[key_list][0]
    elif theory_name in ("binary_clause_logic", "temporal_clause_logic"):
        key_list = "propositions"
        first_key = spec[key_list][0]
    else:
        key_list = "entities"
        first_key = spec[key_list][0]

    theme_data = {"name_map": {first_key: "CustomNodeAlpha"}}
    rendered = render_deterministic(spec, L1_PRESET, theory_name, theme_data=theme_data)
    assert "CustomNodeAlpha" in rendered

    bad_spec = copy.deepcopy(spec)
    bad_spec.pop(key_list)
    with pytest.raises(ValueError, match="missing required field"):
        render_deterministic(bad_spec, L0_PRESET, theory_name)


def test_render_deterministic_empty_relations():
    bipartite_empty = {"theory": "bipartite_vertex_cover", "vertices": ["A", "B"], "edges": [], "k": 0}
    weighted_empty = {
        "theory": "weighted_exclusion",
        "entities": ["A", "B"],
        "conflicts": [],
        "weights": {"A": 1.5, "B": 2.0},
        "budget": 0,
    }
    parallel_empty = {
        "theory": "parallel_workflow_cover",
        "entities": ["A", "B"],
        "dependencies": [],
        "workers": 1,
    }
    assert "no connections" in render_deterministic(bipartite_empty, L0_PRESET, "bipartite_vertex_cover").lower()
    assert "no conflicts" in render_deterministic(weighted_empty, L1_PRESET, "weighted_exclusion").lower()
    assert "no ordering dependencies" in render_deterministic(parallel_empty, L2_PRESET, "parallel_workflow_cover").lower()


@pytest.mark.parametrize("theory_name,_spec", _NEW_THEORY_SPECS)
def test_supported_configs_registration(theory_name, _spec):
    for level in (0, 1, 2):
        _check_supported_config(theory_name, level, "template")
        _check_supported_config(theory_name, level, "cascade")
        with pytest.raises(UnsupportedLevelError):
            _check_supported_config(theory_name, level, "adapt")
    _check_supported_config(theory_name, 3, "adapt")
    _check_supported_config(theory_name, 3, "cascade")
    with pytest.raises(UnsupportedLevelError):
        _check_supported_config(theory_name, 3, "template")


def test_diagnose_bipartite_vertex_cover():
    theory = load_theory("bipartite_vertex_cover")
    assert theory.diagnose(_BIPARTITE_SPEC, {"vertices": ["A"]}) == "missing_fields"
    assert theory.diagnose(_BIPARTITE_SPEC, {**_BIPARTITE_SPEC, "k": -1}).startswith("invalid_spec:")
    odd_cycle = {
        "vertices": ["A", "B", "C"],
        "edges": [["A", "B"], ["B", "C"], ["A", "C"]],
        "k": 2,
    }
    assert theory.diagnose(_BIPARTITE_SPEC, odd_cycle) == "non_bipartite_graph"
    diff_vertices = {**_BIPARTITE_SPEC, "vertices": ["A", "B", "C", "E"], "edges": [["A", "B"]]}
    assert theory.diagnose(_BIPARTITE_SPEC, diff_vertices).startswith("vertex_set_mismatch:")
    diff_edges = {**_BIPARTITE_SPEC, "edges": [["A", "B"], ["A", "C"]]}
    assert theory.diagnose(_BIPARTITE_SPEC, diff_edges) == "edge_set_mismatch"
    diff_k = {**_BIPARTITE_SPEC, "k": 2}
    assert theory.diagnose(_BIPARTITE_SPEC, diff_k) == "budget_k_mismatch"
    assert theory.diagnose(_BIPARTITE_SPEC, _BIPARTITE_SPEC) == "equivalence_check_passed_but_diagnose_called"


def test_diagnose_weighted_exclusion():
    theory = load_theory("weighted_exclusion")
    assert theory.diagnose(_WEIGHTED_SPEC, {"entities": ["A"]}) == "missing_fields"
    assert theory.diagnose(_WEIGHTED_SPEC, {**_WEIGHTED_SPEC, "budget": -1}).startswith("invalid_spec:")
    odd_cycle = {
        "entities": ["A", "B", "C"],
        "conflicts": [["A", "B"], ["B", "C"], ["A", "C"]],
        "weights": {"A": 1, "B": 1, "C": 1},
        "budget": 2,
    }
    assert theory.diagnose(_WEIGHTED_SPEC, odd_cycle) == "non_bipartite_conflicts"
    diff_entities = {
        "entities": ["A", "B", "D"],
        "conflicts": [["A", "B"]],
        "weights": {"A": 3, "B": 1, "D": 2},
        "budget": 3,
    }
    assert theory.diagnose(_WEIGHTED_SPEC, diff_entities).startswith("entity_set_mismatch:")
    diff_conflicts = {**_WEIGHTED_SPEC, "conflicts": [["A", "B"]]}
    assert theory.diagnose(_WEIGHTED_SPEC, diff_conflicts) == "conflict_set_mismatch"
    diff_weights = {**_WEIGHTED_SPEC, "weights": {"A": 4, "B": 1, "C": 2}}
    assert theory.diagnose(_WEIGHTED_SPEC, diff_weights) == "weight_value_mismatch"
    diff_budget = {**_WEIGHTED_SPEC, "budget": 5}
    assert theory.diagnose(_WEIGHTED_SPEC, diff_budget) == "budget_mismatch"
    assert theory.diagnose(_WEIGHTED_SPEC, _WEIGHTED_SPEC) == "equivalence_check_passed_but_diagnose_called"


def test_diagnose_parallel_workflow_cover():
    theory = load_theory("parallel_workflow_cover")
    assert theory.diagnose(_PARALLEL_SPEC, {"entities": ["A"]}) == "missing_fields"
    assert theory.diagnose(_PARALLEL_SPEC, {**_PARALLEL_SPEC, "workers": 0}).startswith("invalid_spec:")
    cyclic = {**_PARALLEL_SPEC, "dependencies": [["A", "B"], ["B", "A"]]}
    assert theory.diagnose(_PARALLEL_SPEC, cyclic) == "cyclic_dependencies"
    diff_entities = {
        "entities": ["A", "B", "C", "E"],
        "dependencies": [["A", "B"], ["A", "C"]],
        "workers": 2,
    }
    assert theory.diagnose(_PARALLEL_SPEC, diff_entities).startswith("entity_set_mismatch:")
    diff_deps = {**_PARALLEL_SPEC, "dependencies": [["A", "B"], ["A", "C"]]}
    assert theory.diagnose(_PARALLEL_SPEC, diff_deps) == "dependency_mismatch"
    diff_workers = {**_PARALLEL_SPEC, "workers": 1}
    assert theory.diagnose(_PARALLEL_SPEC, diff_workers) == "workers_mismatch"
    assert theory.diagnose(_PARALLEL_SPEC, _PARALLEL_SPEC) == "equivalence_check_passed_but_diagnose_called"


def test_diagnose_and_gate_binary_clause_logic():
    theory = load_theory("binary_clause_logic")
    assert theory.diagnose(_BINARY_CLAUSE_SPEC, {"propositions": ["P"]}) == "missing_fields"
    assert theory.diagnose(_BINARY_CLAUSE_SPEC, {**_BINARY_CLAUSE_SPEC, "clauses": []}).startswith("invalid_spec:")
    assert theory.diagnose(_BINARY_CLAUSE_SPEC, {**_BINARY_CLAUSE_SPEC, "propositions": ["P", "Q", "R", "S"]}) == "proposition_count_mismatch"
    diff_props = {
        "propositions": ["P", "Q", "X"],
        "clauses": [{"type": "assertion", "lit": {"var": "P", "negated": False}}],
    }
    assert theory.diagnose(_BINARY_CLAUSE_SPEC, diff_props).startswith("proposition_set_mismatch:")
    unsat_spec = {
        **_BINARY_CLAUSE_SPEC,
        "clauses": [
            {"type": "assertion", "lit": {"var": "P", "negated": False}},
            {"type": "assertion", "lit": {"var": "P", "negated": True}},
        ],
    }
    assert theory.diagnose(_BINARY_CLAUSE_SPEC, unsat_spec) == "satisfiability_mismatch"
    diff_sat_spec = {
        **_BINARY_CLAUSE_SPEC,
        "clauses": [{"type": "assertion", "lit": {"var": "P", "negated": True}}],
    }
    assert theory.diagnose(_BINARY_CLAUSE_SPEC, diff_sat_spec) == "clause_equivalence_mismatch"

    # Tri-state equivalence gate contract: n=8 renamed propositions -> None -> equivalence_undecidable
    orig_n8 = {
        "propositions": [f"P{i}" for i in range(8)],
        "clauses": [{"type": "assertion", "lit": {"var": "P0", "negated": False}}],
    }
    extr_n8_renamed = {
        "propositions": [f"X{i}" for i in range(8)],
        "clauses": [{"type": "assertion", "lit": {"var": "X0", "negated": False}}],
    }
    assert equivalence_gate.check(theory, orig_n8, extr_n8_renamed) == (False, "equivalence_undecidable")


def test_diagnose_temporal_clause_logic():
    theory = load_theory("temporal_clause_logic")
    assert theory.diagnose(_TEMPORAL_CLAUSE_SPEC, {"propositions": ["P"]}) == "missing_fields"
    assert theory.diagnose(_TEMPORAL_CLAUSE_SPEC, {**_TEMPORAL_CLAUSE_SPEC, "horizon": 0}).startswith("invalid_spec:")
    diff_props = {
        "propositions": ["P", "X"],
        "horizon": 2,
        "clauses": [{"type": "assertion", "lit": {"var": "P", "negated": False}}],
    }
    assert theory.diagnose(_TEMPORAL_CLAUSE_SPEC, diff_props).startswith("proposition_set_mismatch:")
    assert theory.diagnose(_TEMPORAL_CLAUSE_SPEC, {**_TEMPORAL_CLAUSE_SPEC, "horizon": 3}) == "horizon_mismatch"
    unsat_spec = {
        **_TEMPORAL_CLAUSE_SPEC,
        "clauses": [
            {"type": "assertion", "lit": {"var": "P", "negated": False, "step": 0}},
            {"type": "assertion", "lit": {"var": "P", "negated": True, "step": 0}},
        ],
    }
    assert theory.diagnose(_TEMPORAL_CLAUSE_SPEC, unsat_spec) == "satisfiability_mismatch"
    diff_sat_spec = {
        **_TEMPORAL_CLAUSE_SPEC,
        "clauses": [{"type": "assertion", "lit": {"var": "P", "negated": True, "step": 0}}],
    }
    assert theory.diagnose(_TEMPORAL_CLAUSE_SPEC, diff_sat_spec) == "temporal_clause_equivalence_mismatch"


_SHARED_THEMES = ("logistics", "lab_protocol", "server_ops")
_MULTI_THEMED_SPECS: list[tuple[str, dict]] = [
    (
        "pair_exclusion",
        {
            "theory": "pair_exclusion",
            "objects": ["raw_escort", "raw_alpha", "raw_beta", "raw_gamma"],
            "escort": "raw_escort",
            "predation": [["raw_alpha", "raw_beta"], ["raw_beta", "raw_gamma"]],
            "capacity": 1,
        },
    ),
    (
        "step_precedence",
        {
            "theory": "step_precedence",
            "entities": ["raw_step_a", "raw_step_b", "raw_step_c"],
            "dependencies": [["raw_step_a", "raw_step_b"], ["raw_step_b", "raw_step_c"]],
        },
    ),
    (
        "critical_path_scheduling",
        {
            "theory": "critical_path_scheduling",
            "entities": ["raw_task_a", "raw_task_b", "raw_task_c"],
            "dependencies": [["raw_task_a", "raw_task_b"], ["raw_task_b", "raw_task_c"]],
            "durations": {"raw_task_a": 2, "raw_task_b": 3, "raw_task_c": 1},
            "deadline": 6,
        },
    ),
    (
        "bipartite_vertex_cover",
        {
            "theory": "bipartite_vertex_cover",
            "vertices": ["raw_v0", "raw_v1", "raw_v2", "raw_v3"],
            "edges": [["raw_v0", "raw_v1"], ["raw_v0", "raw_v2"], ["raw_v0", "raw_v3"]],
            "k": 1,
        },
    ),
    (
        "weighted_exclusion",
        {
            "theory": "weighted_exclusion",
            "entities": ["raw_w0", "raw_w1", "raw_w2"],
            "conflicts": [["raw_w0", "raw_w1"], ["raw_w0", "raw_w2"]],
            "weights": {"raw_w0": 3, "raw_w1": 1, "raw_w2": 2},
            "budget": 3,
        },
    ),
    (
        "parallel_workflow_cover",
        {
            "theory": "parallel_workflow_cover",
            "entities": ["raw_p0", "raw_p1", "raw_p2", "raw_p3"],
            "dependencies": [["raw_p0", "raw_p1"], ["raw_p0", "raw_p2"], ["raw_p1", "raw_p3"]],
            "workers": 2,
        },
    ),
    (
        "binary_clause_logic",
        {
            "theory": "binary_clause_logic",
            "propositions": ["raw_prop_p", "raw_prop_q", "raw_prop_r"],
            "clauses": [
                {"type": "assertion", "lit": {"var": "raw_prop_p", "negated": False}},
                {
                    "type": "implication",
                    "ante": {"var": "raw_prop_p", "negated": False},
                    "cons": {"var": "raw_prop_q", "negated": False},
                },
                {
                    "type": "disjunction",
                    "literals": [
                        {"var": "raw_prop_q", "negated": False},
                        {"var": "raw_prop_r", "negated": True},
                    ],
                },
            ],
        },
    ),
    (
        "temporal_clause_logic",
        {
            "theory": "temporal_clause_logic",
            "propositions": ["raw_tprop_p", "raw_tprop_q"],
            "horizon": 2,
            "clauses": [
                {"type": "assertion", "lit": {"var": "raw_tprop_p", "negated": False, "step": 0}},
                {
                    "type": "implication",
                    "ante": {"var": "raw_tprop_p", "negated": False},
                    "cons": {"var": "raw_tprop_q", "negated": False},
                },
            ],
        },
    ),
]


@pytest.mark.parametrize(
    "theory_name,spec,theme_name,preset",
    [
        (theory_name, spec, theme_name, preset)
        for theory_name, spec in _MULTI_THEMED_SPECS
        for theme_name in _SHARED_THEMES
        for preset in (L0_THEMED_PRESET, L1_PRESET, L2_PRESET)
    ],
    ids=[
        f"{theory_name}-{theme_name}-L{preset.distribution_level}{'-themed' if preset == L0_THEMED_PRESET else ''}"
        for theory_name, _ in _MULTI_THEMED_SPECS
        for theme_name in _SHARED_THEMES
        for preset in (L0_THEMED_PRESET, L1_PRESET, L2_PRESET)
    ],
)
def test_all_core_suite_themes_pack_hygiene_and_render_clean(
    theory_name: str,
    spec: dict,
    theme_name: str,
    preset,
) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    theme_file = repo_root / "prose" / "prompts" / theory_name / "themes" / f"{theme_name}.json"
    assert theme_file.is_file()
    raw_text = theme_file.read_text(encoding="utf-8")
    assert raw_text.isascii()
    theme_json = json.loads(raw_text)
    pool = theme_json["entity_names"]
    assert len(pool) >= 24
    assert len(set(pool)) == len(pool)
    for token in pool:
        assert re.match(r"^[A-Za-z][A-Za-z0-9]*$", token)

    td = load_theme_data(theory_name, theme_name, spec, strict=True)
    name_map = td["name_map"]
    assert len(set(name_map.values())) == len(name_map)
    prose = render_deterministic(spec, preset, theory_name, theme_data=td)
    for raw_id, themed_id in name_map.items():
        assert raw_id not in prose
        assert themed_id in prose

    theory = load_theory(theory_name)
    findings = prose_checks.check(
        prose, constraint_leak_patterns=theory.constraint_leak_patterns()
    )
    assert findings == [], (
        f"{theory_name} theme={theme_name} L{preset.distribution_level}: {findings}"
    )


@pytest.mark.parametrize(
    "theory_name,first_names_sha256",
    [
        (
            "bipartite_vertex_cover",
            "62ad32b1e8e8339a171c59a0bd0b880fdaf126475b264f6c6bacaf420a852bce",
        ),
        (
            "parallel_workflow_cover",
            "933645b7de3dbb4b1b916017945f4ed458151867eca7be75e837d89c06c9cb4f",
        ),
    ],
)
def test_extended_themes_keep_their_first_24_names(
    theory_name: str, first_names_sha256: str
) -> None:
    """Names are assigned in order, so these names fix the prose of existing records."""
    digest = hashlib.sha256()
    themes_dir = Path(__file__).resolve().parents[2] / "prose" / "prompts" / theory_name / "themes"
    for theme_name in ("lab_protocol", "logistics", "server_ops"):
        theme_json = json.loads((themes_dir / f"{theme_name}.json").read_text(encoding="utf-8"))
        digest.update(json.dumps(theme_json["entity_names"][:24]).encode())
    assert digest.hexdigest() == first_names_sha256


_RELATION_FIELD: dict[str, str] = {
    "pair_exclusion": "predation",
    "step_precedence": "dependencies",
    "critical_path_scheduling": "dependencies",
    "bipartite_vertex_cover": "edges",
    "weighted_exclusion": "conflicts",
    "parallel_workflow_cover": "dependencies",
    "binary_clause_logic": "clauses",
    "temporal_clause_logic": "clauses",
}


@pytest.mark.parametrize(
    "theory_name,spec",
    _MULTI_THEMED_SPECS,
    ids=[t for t, _ in _MULTI_THEMED_SPECS],
)
def test_crc32_constraint_permutation_is_input_order_invariant(
    theory_name: str,
    spec: dict,
) -> None:
    rel_key = _RELATION_FIELD[theory_name]
    reversed_spec = copy.deepcopy(spec)
    reversed_spec[rel_key] = list(reversed(reversed_spec[rel_key]))
    for preset in (L0_PRESET, L1_PRESET, L2_PRESET):
        out_orig = render_deterministic(spec, preset, theory_name)
        out_rev = render_deterministic(reversed_spec, preset, theory_name)
        assert out_orig == out_rev, (
            f"{theory_name} L{preset.distribution_level}: reversing '{rel_key}' changed prose"
        )


def test_parallel_workflow_cover_clarifies_poset_chain_semantics() -> None:
    for preset in (L0_PRESET, L1_PRESET, L2_PRESET):
        explicit = render_deterministic(_PARALLEL_SPEC, preset, "parallel_workflow_cover").lower()
        latent = render_deterministic(
            _PARALLEL_SPEC,
            preset,
            "parallel_workflow_cover",
            theme_data={"latent_bounds": {"workers": "the active count from phase 1"}},
        ).lower()
        for text in (explicit, latent):
            assert "direct or transitive dependency" in text
            assert "separate workers" in text or "distinct workers" in text


def test_pair_exclusion_start_goal_bank_phrasing_uniform_and_non_uniform() -> None:
    theory = load_theory("pair_exclusion")
    leak_patterns = theory.constraint_leak_patterns()

    # 1. Standard uniform L -> R across L0..L2 (unthemed and themed)
    objs = ["Farmer", "Wolf", "Goat", "Cabbage"]
    uniform_lr = {
        "theory": "pair_exclusion",
        "objects": objs,
        "escort": "Farmer",
        "start": {o: "L" for o in objs},
        "goal": {o: "R" for o in objs},
        "predation": [["Wolf", "Goat"], ["Goat", "Cabbage"]],
        "capacity": 1,
        "L_min": 7,
        "tau": 1,
    }
    td = load_theme_data("pair_exclusion", "logistics", uniform_lr, strict=True)
    for preset in (L0_PRESET, L1_PRESET, L2_PRESET):
        prose = render_deterministic(uniform_lr, preset, "pair_exclusion")
        assert prose.isascii()
        assert "Farmer and all passengers start on the left bank and need to reach the right bank." in prose
        assert prose_checks.check(prose, constraint_leak_patterns=leak_patterns) == []
        # No solver metadata leakage
        assert "L_min" not in prose
        assert "tau" not in prose

    for preset in (L0_THEMED_PRESET, L1_PRESET, L2_PRESET):
        themed_prose = render_deterministic(uniform_lr, preset, "pair_exclusion", theme_data=td)
        assert themed_prose.isascii()
        escort_themed = td["name_map"]["Farmer"]
        assert f"{escort_themed} and all passengers start on the left bank and need to reach the right bank." in themed_prose
        assert prose_checks.check(themed_prose, constraint_leak_patterns=leak_patterns) == []

    # 2. Uniform reversed R -> L
    uniform_rl = {
        **uniform_lr,
        "start": {o: "R" for o in objs},
        "goal": {o: "L" for o in objs},
    }
    for preset in (L0_PRESET, L1_PRESET, L2_PRESET):
        prose_rl = render_deterministic(uniform_rl, preset, "pair_exclusion")
        assert "start on the right bank and need to reach the left bank." in prose_rl
        assert prose_checks.check(prose_rl, constraint_leak_patterns=leak_patterns) == []

    # 3. Non-uniform start and goal bank assignments (unthemed and themed)
    non_uniform = {
        "theory": "pair_exclusion",
        "objects": ["Farmer", "Wolf", "Goat", "Cabbage"],
        "escort": "Farmer",
        "start": {"Farmer": "L", "Wolf": "L", "Goat": "R", "Cabbage": "R"},
        "goal": {"Farmer": "R", "Wolf": "R", "Goat": "L", "Cabbage": "R"},
        "predation": [["Wolf", "Goat"], ["Goat", "Cabbage"]],
        "capacity": 1,
    }
    for preset in (L0_PRESET, L1_PRESET, L2_PRESET):
        prose_nu = render_deterministic(non_uniform, preset, "pair_exclusion")
        assert prose_nu.isascii()
        assert (
            "Initially, Farmer, Wolf are on the left bank while Goat, Cabbage are on the right bank."
            in prose_nu
        )
        assert (
            "At the end, Goat needs to be on the left bank while Farmer, Wolf, Cabbage need to be on the right bank."
            in prose_nu
        )
        assert prose_checks.check(prose_nu, constraint_leak_patterns=leak_patterns) == []

    for preset in (L0_THEMED_PRESET, L1_PRESET, L2_PRESET):
        themed_nu = render_deterministic(non_uniform, preset, "pair_exclusion", theme_data=td)
        assert "Farmer" not in themed_nu
        assert "Goat" not in themed_nu
        assert td["name_map"]["Goat"] in themed_nu
        assert prose_checks.check(themed_nu, constraint_leak_patterns=leak_patterns) == []

    # 4. Latent entity set mode uses active-item wording
    latent_prose = render_deterministic(
        uniform_lr,
        L2_PRESET,
        "pair_exclusion",
        theme_data={"latent_entity_set": True},
    )
    assert "Farmer and every active item start on the left bank and need to reach the right bank." in latent_prose
    assert prose_checks.check(latent_prose, constraint_leak_patterns=leak_patterns) == []

    # 5. R7 boundary validation: explicit None, unknown/extra keys, missing keys, invalid/bool values,
    # and malformed start/goal even when objects is empty
    base_start = {o: "L" for o in objs}
    base_goal = {o: "R" for o in objs}
    mixed_goal: dict[object, str] = {**base_goal, 123: "R"}
    bad_specs = [
        {**uniform_lr, "start": None},
        {**uniform_lr, "goal": None},
        {**uniform_lr, "start": ["L", "L", "L", "L"]},
        {**uniform_lr, "goal": "R"},
        {**uniform_lr, "start": {**base_start, "Ghost": "L"}},
        {**uniform_lr, "goal": mixed_goal},
        {**uniform_lr, "start": {k: v for k, v in base_start.items() if k != "Wolf"}},
        {**uniform_lr, "goal": {k: v for k, v in base_goal.items() if k != "Goat"}},
        {**uniform_lr, "start": {**base_start, "Wolf": "M"}},
        {**uniform_lr, "start": {**base_start, "Wolf": True}},
        {**uniform_lr, "goal": {**base_goal, "Goat": None}},
        {**uniform_lr, "goal": {**base_goal, "Goat": 1}},
        {**uniform_lr, "objects": [], "start": None},
        {**uniform_lr, "objects": [], "goal": {"Ghost": "R"}},
        {**uniform_lr, "objects": [], "start": "invalid"},
    ]
    for bad_spec in bad_specs:
        with pytest.raises(ValueError):
            render_deterministic(bad_spec, L2_PRESET, "pair_exclusion")


