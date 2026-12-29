"""
Offline tests for deterministic MacroDAG template composition
(prose/macro_dag_render.py) and rebuilt Template-First Cascade MacroDAG
certifier (scripts/macro_dag/certify_prose_dag.py).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError

from prose import prose_checks
from prose.macro_dag_render import (
    build_macro_dag_unit_themes,
    collect_macro_dag_leak_patterns,
    render_bridge_sentence,
    render_macro_dag,
    topological_unit_order,
    validate_macro_dag_spec,
)
from prose.prose_params import L0_PRESET, L1_PRESET, L2_PRESET
from scripts.macro_dag.certify_prose_dag import (
    MacroDAGCascadeResult,
    _build_unit_instructions,
    main,
    run_macro_dag_cascade,
)
from theories.dimensions import Dimension
from theories.interlock_registry import INTERLOCK_REGISTRY
from theories.macro_dag import (
    _bare_type_from_unit_id,
    _port_from_slug,
    _unit_id_from_slug,
)
from theories.macro_dag_certified import MacroDAGEdge

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MACRO_DAG_DIR = _REPO_ROOT / "generated" / "macro_dag"
_SAT_SPECS = sorted(_MACRO_DAG_DIR.glob("*_sat.json"))
_ALL_MACRO_SPECS = sorted(_MACRO_DAG_DIR.glob("*.json"))


def _make_mock_completion(content: str, finish_reason: str = "stop") -> MagicMock:
    choice = MagicMock()
    choice.finish_reason = finish_reason
    choice.message.content = content
    resp = MagicMock()
    resp.choices = [choice]
    return resp


def test_macro_dag_sat_discovery_is_non_empty() -> None:
    """R4 [internal-invariants]: ensure all 12 MacroDAG SAT specs are discovered."""
    assert len(_SAT_SPECS) >= 12, (
        f"Expected at least 12 *_sat.json specs in {_MACRO_DAG_DIR}, found {len(_SAT_SPECS)}"
    )


@pytest.mark.parametrize(
    "spec_path,preset",
    [(p, preset) for p in _SAT_SPECS for preset in (L0_PRESET, L1_PRESET, L2_PRESET)],
    ids=[
        f"{p.stem}-L{preset.distribution_level}"
        for p in _SAT_SPECS
        for preset in (L0_PRESET, L1_PRESET, L2_PRESET)
    ],
)
def test_all_macro_dag_sat_specs_render_critical_free(
    spec_path: Path,
    preset,
) -> None:
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    validated = validate_macro_dag_spec(spec)
    order = topological_unit_order(validated)
    leak_patterns = collect_macro_dag_leak_patterns(validated)

    prose_a = render_macro_dag(spec, preset)
    prose_b = render_macro_dag(spec, preset)
    assert prose_a == prose_b
    for uid in order:
        assert uid in prose_a

    findings = prose_checks.check(prose_a, constraint_leak_patterns=leak_patterns)
    critical = [f for f in findings if f.severity == "CRITICAL"]
    assert not critical, (
        f"{spec_path.name} L{preset.distribution_level}: CRITICAL findings: {critical}"
    )
    assert findings == [], (
        f"{spec_path.name} L{preset.distribution_level}: unexpected findings: {findings}"
    )


def test_three_unit_macro_dag_topological_order_and_bridges() -> None:
    three_unit_path = _MACRO_DAG_DIR / "antichain_cover_t22b_t11_t12_synth_sat.json"
    spec = json.loads(three_unit_path.read_text(encoding="utf-8"))
    validated = validate_macro_dag_spec(spec)
    order = topological_unit_order(validated)
    assert order == ["u1:T2.2b", "u2:T1.1", "u3:T1.2"]

    prose = render_macro_dag(spec, L2_PRESET)
    paragraphs = prose.split("\n\n")
    assert len(paragraphs) == 3
    assert "u1:T2.2b" in paragraphs[0]
    assert "u2:T1.1" in paragraphs[1]
    assert "u1:T2.2b" in paragraphs[1]
    assert "u3:T1.2" in paragraphs[2]
    assert "u2:T1.1" in paragraphs[2]


def test_topological_order_rejects_cycle_and_malformed_spec() -> None:
    sample = json.loads((_MACRO_DAG_DIR / "linear_min_t12_t22a_sat.json").read_text(encoding="utf-8"))
    bad_format = {**sample, "format": "wrong_format"}
    with pytest.raises(ValidationError):
        validate_macro_dag_spec(bad_format)

    cyclic = copy.deepcopy(sample)
    cyclic["edges"].append(
        {
            "from": "u2:T2.2a.Critical_path_length",
            "to": "u1:T1.2.capacity",
            "scale": 1,
            "offset": 0,
            "causal_primitive": "CAPACITY_ALLOCATION",
        }
    )
    with pytest.raises(ValidationError):
        validate_macro_dag_spec(cyclic)

    validated = validate_macro_dag_spec(sample)
    cyclic_model = validated.model_copy(
        update={
            "edges": [
                *validated.edges,
                MacroDAGEdge.model_validate(cyclic["edges"][-1]),
            ]
        }
    )
    with pytest.raises(ValueError, match="cycle"):
        topological_unit_order(cyclic_model)


def test_bridge_primitives_and_affine_scaling_rendering() -> None:
    sample = json.loads((_MACRO_DAG_DIR / "budget_t12_t22a_sat.json").read_text(encoding="utf-8"))
    validated = validate_macro_dag_spec(sample)
    phase_index = {"u1:T1.2": 1, "u2:T2.2a": 2}

    budget_sentence = render_bridge_sentence(validated, validated.edges[0], phase_index)
    assert "draws down the shared budget" in budget_sentence
    assert "12" in budget_sentence

    handoff_edge = MacroDAGEdge.model_validate(
        {
            "from": "u1:T1.2.Min_solution_steps",
            "to": "u2:T2.2a.deadline",
            "scale": 2,
            "offset": 3,
            "causal_primitive": "SEQUENTIAL_HANDOFF",
        }
    )
    handoff_sentence = render_bridge_sentence(validated, handoff_edge, phase_index)
    assert "sequential handoff" in handoff_sentence
    assert "multiplying" in handoff_sentence
    assert "by 2 and adding 3" in handoff_sentence


@pytest.mark.parametrize(
    ("offset", "expected_phrase"),
    [
        (2, "adding 2 to"),
        (-2, "subtracting 2 from"),
    ],
    ids=["positive_offset", "negative_offset"],
)
@pytest.mark.parametrize("hide_values", [False, True], ids=["explicit", "latent"])
def test_bridge_unit_scale_nonzero_offset_grammar(
    offset: int,
    expected_phrase: str,
    hide_values: bool,
) -> None:
    """scale == 1 and offset != 0 renders natural add/subtract phrasing without 'multiplying ... by 1'."""
    sample = json.loads(
        (_MACRO_DAG_DIR / "linear_min_t12_t22a_sat.json").read_text(encoding="utf-8")
    )
    validated = validate_macro_dag_spec(sample)
    phase_index = {"u1:T1.2": 1, "u2:T2.2a": 2}
    edge = MacroDAGEdge.model_validate(
        {
            "from": "u1:T1.2.Min_solution_steps",
            "to": "u2:T2.2a.deadline",
            "scale": 1,
            "offset": offset,
            "causal_primitive": "TIME_CONSUMPTION",
        }
    )
    sentence = render_bridge_sentence(
        validated, edge, phase_index, hide_values=hide_values
    )
    assert sentence.isascii()
    assert expected_phrase in sentence
    assert "multiplying" not in sentence
    assert "by 1 and adding" not in sentence
    assert "adding -" not in sentence
    assert prose_checks.check(sentence) == []


def test_legacy_macro_dag_wrap_templates_retired() -> None:
    macro_prompts = _REPO_ROOT / "prose" / "prompts" / "macro_dag"
    assert not (macro_prompts / "wrapper_BUDGET_CONSUMPTION.txt").exists()
    assert not (macro_prompts / "wrapper_TIME_CONSUMPTION.txt").exists()
    assert (macro_prompts / "extractor.txt").is_file()


def test_certify_prose_dag_cascade_l2_pass_certificate_fields() -> None:
    spec_path = _MACRO_DAG_DIR / "antichain_cover_t22b_t11_t12_synth_sat.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    extracted_payload = json.dumps(spec["unit_specs"])

    with patch(
        "scripts.macro_dag.certify_prose_dag.litellm.completion",
        return_value=_make_mock_completion(extracted_payload),
    ) as mock_llm:
        result = run_macro_dag_cascade(
            spec=spec,
            target_level=2,
            extract_model="mock-extract",
            wrap_mode="cascade",
        )

    assert isinstance(result, MacroDAGCascadeResult)
    assert result.certified is True
    assert result.winning_mode == "template"
    assert result.output_level == 2
    assert result.target_level_met is True
    assert result.degraded is False
    assert len(result.draft_sha256) == 16
    assert result.unit_order == ["u1:T2.2b", "u2:T1.1", "u3:T1.2"]
    assert mock_llm.call_args.kwargs.get("temperature") == 0.0

    cert = result.to_certificate(spec_path=str(spec_path))
    assert cert["format"] == "macro_dag"
    assert cert["certified"] is True
    assert cert["winning_mode"] == "template"
    assert cert["output_level"] == 2
    assert cert["degraded"] is False
    assert cert["draft_sha256"] == result.draft_sha256
    assert cert["extracted_unit_specs"] == spec["unit_specs"]
    assert cert["cascade_log"][0]["phase"] == "template-L2"
    assert cert["cascade_log"][0]["gate_passed"] is True
    assert result.to_training_pair()["format"] == "macro_dag"


def test_certify_prose_dag_cascade_degrades_without_leaking_errors() -> None:
    spec_path = _MACRO_DAG_DIR / "linear_min_t12_t22a_sat.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    valid_json = json.dumps(spec["unit_specs"])
    wrong_json = json.dumps({"u1:T1.2": spec["unit_specs"]["u1:T1.2"]})

    side_effects = [
        TimeoutError("transient extract timeout"),
        _make_mock_completion(wrong_json),
        _make_mock_completion(valid_json),
    ]
    with patch(
        "scripts.macro_dag.certify_prose_dag.litellm.completion",
        side_effect=side_effects,
    ) as mock_llm:
        result = run_macro_dag_cascade(
            spec=spec,
            target_level=2,
            extract_model="mock-extract",
            wrap_mode="cascade",
        )

    assert result.certified is True
    assert result.winning_mode == "template"
    assert result.output_level == 0
    assert result.degraded is True
    assert [r.phase for r in result.cascade_log] == [
        "template-L2",
        "template-L1",
        "template-L0",
    ]
    assert "TimeoutError" in (result.cascade_log[0].gate_reason or "")
    assert "missing_unit:u2:T2.2a" in (result.cascade_log[1].gate_reason or "")
    assert result.cascade_log[2].gate_passed is True
    # Ensure operational TimeoutError string was not injected into L1/L0 prompts
    for call in mock_llm.call_args_list[1:]:
        prompt_text = str(call.kwargs.get("messages", ""))
        assert "transient extract timeout" not in prompt_text


def test_certify_prose_dag_critical_prose_check_short_circuits_extract() -> None:
    spec_path = _MACRO_DAG_DIR / "linear_min_t12_t22a_sat.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    mock_finding = MagicMock(severity="CRITICAL", rule_id="constraint_leak", message="leaked")

    with patch("scripts.macro_dag.certify_prose_dag.prose_checks.check", return_value=[mock_finding]), \
         patch("scripts.macro_dag.certify_prose_dag.litellm.completion") as mock_llm:
        result = run_macro_dag_cascade(
            spec=spec,
            target_level=0,
            extract_model="mock-extract",
            wrap_mode="template",
        )

    assert result.certified is False
    assert result.winning_mode is None
    assert result.total_cascade_attempts == 0
    mock_llm.assert_not_called()
    with pytest.raises(ValueError, match="certified result"):
        result.to_training_pair()


def test_certify_prose_dag_l3_adapt_escalates_on_invariant_fail() -> None:
    spec_path = _MACRO_DAG_DIR / "linear_min_t12_t22a_sat.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    valid_json = json.dumps(spec["unit_specs"])

    # adapt returns text missing entities -> invariant_fail -> escalates to template-L2
    side_effects = [
        _make_mock_completion("A vague story with no entities or numbers."),
        _make_mock_completion(valid_json),
    ]
    with patch(
        "scripts.macro_dag.certify_prose_dag.litellm.completion",
        side_effect=side_effects,
    ):
        result = run_macro_dag_cascade(
            spec=spec,
            target_level=3,
            extract_model="mock-extract",
            adapt_model="mock-adapt",
            wrap_mode="cascade",
        )

    assert result.certified is True
    assert result.winning_mode == "template"
    assert result.output_level == 2
    assert result.degraded is True
    assert result.cascade_log[0].phase == "adapt-L3"
    assert "invariant_fail" in (result.cascade_log[0].gate_reason or "")
    assert result.cascade_log[1].phase == "template-L2"


def test_certify_prose_dag_cli_no_gate_and_unsat_rejection(tmp_path: Path, capsys) -> None:
    sat_path = _MACRO_DAG_DIR / "linear_t11_t12b_sat.json"
    with patch("scripts.macro_dag.certify_prose_dag.litellm.completion") as mock_llm:
        rc = main([str(sat_path), "--level", "2", "--no-gate"])
    assert rc == 0
    out = capsys.readouterr().out.strip()
    assert "u1:T1.1" in out and "u2:T1.2b" in out
    mock_llm.assert_not_called()

    unsat_path = _MACRO_DAG_DIR / "linear_t11_t12b_unsat.json"
    rc_unsat = main([str(unsat_path), "--level", "0", "--no-gate"])
    assert rc_unsat == 1


@pytest.mark.parametrize(
    "spec_path,preset",
    [(p, preset) for p in _ALL_MACRO_SPECS for preset in (L0_PRESET, L1_PRESET, L2_PRESET)],
    ids=[
        f"{p.stem}-L{preset.distribution_level}"
        for p in _ALL_MACRO_SPECS
        for preset in (L0_PRESET, L1_PRESET, L2_PRESET)
    ],
)
def test_all_macro_dag_specs_render_latent_critical_free(
    spec_path: Path,
    preset,
) -> None:
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    validated = validate_macro_dag_spec(spec)
    leak_patterns = collect_macro_dag_leak_patterns(validated)

    prose = render_macro_dag(spec, preset, hide_bridge_values=True)
    findings = prose_checks.check(prose, constraint_leak_patterns=leak_patterns)
    assert findings == [], (
        f"{spec_path.name} latent L{preset.distribution_level}: unexpected findings: {findings}"
    )


def test_latent_bridge_hides_injected_value_between_sat_and_unsat_twins() -> None:
    sat_spec = json.loads((_MACRO_DAG_DIR / "budget_t12_t22a_sat.json").read_text(encoding="utf-8"))
    unsat_spec = json.loads((_MACRO_DAG_DIR / "budget_t12_t22a_unsat.json").read_text(encoding="utf-8"))

    sat_paras = render_macro_dag(sat_spec, L2_PRESET, hide_bridge_values=True).split("\n\n")
    unsat_paras = render_macro_dag(unsat_spec, L2_PRESET, hide_bridge_values=True).split("\n\n")

    # Phase 2 prose is identical across SAT (deadline=7) and UNSAT (deadline=5) twins
    assert sat_paras[1] == unsat_paras[1]
    assert "allowance of 12" in sat_paras[1]
    assert "7 time units" not in sat_paras[1]
    assert "5 time units" not in unsat_paras[1]
    # Phase 1 differs, forcing sequential reasoning from Phase 1 to Phase 2
    assert sat_paras[0] != unsat_paras[0]


@pytest.mark.parametrize(
    "spec_path,theme_name,preset",
    [
        (p, theme_name, preset)
        for p in _SAT_SPECS
        for theme_name in ("logistics", "lab_protocol", "server_ops")
        for preset in (L1_PRESET, L2_PRESET)
    ],
    ids=[
        f"{p.stem}-{theme_name}-L{preset.distribution_level}"
        for p in _SAT_SPECS
        for theme_name in ("logistics", "lab_protocol", "server_ops")
        for preset in (L1_PRESET, L2_PRESET)
    ],
)
def test_all_macro_dag_sat_specs_render_themed_disjoint_and_clean(
    spec_path: Path,
    theme_name: str,
    preset,
) -> None:
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    validated = validate_macro_dag_spec(spec)
    leak_patterns = collect_macro_dag_leak_patterns(validated)

    import networkx as nx

    unit_themes = build_macro_dag_unit_themes(spec, theme_name, strict=True)
    set_graph: nx.Graph = nx.Graph()
    set_graph.add_nodes_from(unit_themes.keys())
    for edge in validated.edges:
        dst_port = _port_from_slug(edge.to_slug)
        if dst_port is None:
            continue
        dst_bare = _bare_type_from_unit_id(_unit_id_from_slug(edge.to_slug))
        dst_dim = INTERLOCK_REGISTRY.get(dst_bare, {}).get("ports_in", {}).get(dst_port, {}).get("dim")
        if dst_dim == Dimension.ENTITY_SET:
            src_uid = _unit_id_from_slug(edge.from_slug)
            dst_uid = _unit_id_from_slug(edge.to_slug)
            set_graph.add_edge(src_uid, dst_uid)
            src_map = unit_themes[src_uid]["name_map"]
            dst_map = unit_themes[dst_uid]["name_map"]
            for shared in set(src_map) & set(dst_map):
                assert src_map[shared] == dst_map[shared], (
                    f"Coupled ENTITY_SET mismatch on {shared!r} ({src_uid} -> {dst_uid})"
                )

    seen_targets: set[str] = set()
    for comp in nx.connected_components(set_graph):
        comp_canon_to_themed: dict[str, str] = {}
        for uid in sorted(comp):
            for canon, themed in unit_themes[uid]["name_map"].items():
                if canon in comp_canon_to_themed:
                    assert comp_canon_to_themed[canon] == themed
                else:
                    assert themed not in comp_canon_to_themed.values()
                    comp_canon_to_themed[canon] = themed
        comp_names = set(comp_canon_to_themed.values())
        assert not (seen_targets & comp_names), (
            f"Collision across uncoupled components {sorted(comp)}: {seen_targets & comp_names}"
        )
        seen_targets.update(comp_names)

    prose_a = render_macro_dag(spec, preset, theme=theme_name, hide_bridge_values=True)
    prose_b = render_macro_dag(spec, preset, theme=theme_name, hide_bridge_values=True)
    assert prose_a == prose_b
    for target_name in seen_targets:
        assert target_name in prose_a

    findings = prose_checks.check(prose_a, constraint_leak_patterns=leak_patterns)
    assert findings == [], (
        f"{spec_path.name} theme={theme_name} L{preset.distribution_level}: {findings}"
    )

    with pytest.raises(ValueError, match="not both"):
        render_macro_dag(spec, preset, unit_themes=unit_themes, theme=theme_name)


def test_unit_instructions_and_longest_path_hops_clarity() -> None:
    t12_spec = json.loads((_MACRO_DAG_DIR / "linear_min_t12_t22a_sat.json").read_text(encoding="utf-8"))
    t12_val = validate_macro_dag_spec(t12_spec)
    t12_instr = _build_unit_instructions(t12_val, topological_unit_order(t12_val))
    assert "MUST include the escort" in t12_instr
    assert '"L" or "R"' in t12_instr

    t32_spec = json.loads((_MACRO_DAG_DIR / "linear_t32_t11_sat.json").read_text(encoding="utf-8"))
    t32_val = validate_macro_dag_spec(t32_spec)
    t32_instr = _build_unit_instructions(t32_val, topological_unit_order(t32_val))
    assert "maximum step index T" in t32_instr
    assert 'OMIT the "step" key' in t32_instr

    hops_spec = json.loads((_MACRO_DAG_DIR / "budget_t21_t22a_sat.json").read_text(encoding="utf-8"))
    hops_val = validate_macro_dag_spec(hops_spec)
    hops_prose = render_macro_dag(hops_spec, L2_PRESET, hide_bridge_values=True)
    assert "edges (hop count, not task count)" in hops_prose
    assert topological_unit_order(hops_val) == ["u1:T2.1", "u2:T2.2a"]

    t32_prose = render_macro_dag(t32_spec, L2_PRESET, hide_bridge_values=True)
    assert "total count of true proposition-step evaluations across all time steps" in t32_prose


def test_all_macro_dag_configs_matrix_l0_themed_and_bridge_grammar() -> None:
    from prose.prose_params import L0_THEMED_PRESET

    for spec_path in _ALL_MACRO_SPECS:
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        validated = validate_macro_dag_spec(spec)
        leak_patterns = collect_macro_dag_leak_patterns(validated)
        for theme_name in ("logistics", "lab_protocol", "server_ops"):
            for preset in (L0_THEMED_PRESET, L1_PRESET, L2_PRESET):
                for hide in (False, True):
                    prose = render_macro_dag(spec, preset, theme=theme_name, hide_bridge_values=hide)
                    assert prose.isascii()
                    assert prose_checks.check(prose, constraint_leak_patterns=leak_patterns) == []
                    assert "a available worker count" not in prose
                    assert "The available worker count is given by the available worker count" not in prose
                    assert "leaving any more than" not in prose


def test_certify_prose_dag_themed_cascade_remaps_unit_specs() -> None:
    from prose._spec_remap import remap_spec_entities

    spec_path = _MACRO_DAG_DIR / "budget_t31_t22b_sat.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    unit_themes = build_macro_dag_unit_themes(spec, "logistics", strict=True)
    themed_extracted = {
        uid: remap_spec_entities(unit_spec, unit_themes[uid]["name_map"])
        for uid, unit_spec in spec["unit_specs"].items()
    }

    with patch(
        "scripts.macro_dag.certify_prose_dag.litellm.completion",
        return_value=_make_mock_completion(json.dumps(themed_extracted)),
    ):
        result = run_macro_dag_cascade(
            spec=spec,
            target_level=2,
            extract_model="mock-extract",
            wrap_mode="cascade",
            theme="logistics",
        )

    assert result.certified is True
    assert result.output_level == 2
    assert result.degraded is False
    assert result.spec == spec

    # Unmapped raw unit_specs must fail template-L2 and degrade to unthemed template-L0 floor
    with patch(
        "scripts.macro_dag.certify_prose_dag.litellm.completion",
        return_value=_make_mock_completion(json.dumps(spec["unit_specs"])),
    ):
        degraded = run_macro_dag_cascade(
            spec=spec,
            target_level=2,
            extract_model="mock-extract",
            wrap_mode="cascade",
            theme="logistics",
        )
    assert degraded.certified is True
    assert degraded.output_level == 0
    assert degraded.degraded is True


def test_certify_prose_dag_l3_semantic_repair_retry_and_undecidable_stop() -> None:
    spec_path = _MACRO_DAG_DIR / "budget_t31_t22b_sat.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    unit_themes = build_macro_dag_unit_themes(spec, "logistics", strict=True)
    from prose._spec_remap import remap_spec_entities

    themed_units = {
        uid: remap_spec_entities(uspec, unit_themes[uid]["name_map"])
        for uid, uspec in spec["unit_specs"].items()
    }
    wrong_units = copy.deepcopy(themed_units)
    wrong_units["u2:T2.2b"]["workers"] = 99

    adapt_prompts: list[str] = []
    extract_inputs: list[str] = []

    def _fake_completion(**kwargs):
        messages = kwargs.get("messages", [])
        sys_msg = str(messages[0].get("content", ""))
        user_msg = str(messages[1].get("content", ""))
        if "novelist" in sys_msg:
            adapt_prompts.append(user_msg)
            # Include all entity names and numbers to satisfy pre-extract invariants
            names = [
                tok
                for td in unit_themes.values()
                for tok in td["name_map"].values()
            ]
            return _make_mock_completion(
                f"Phase 1 and Phase 2 cover {', '.join(names)} with 2 workers."
            )
        extract_inputs.append(user_msg)
        payload = wrong_units if len(extract_inputs) == 1 else themed_units
        return _make_mock_completion(json.dumps(payload))

    with patch("scripts.macro_dag.certify_prose_dag.prose_checks.check", return_value=[]), \
         patch("scripts.macro_dag.certify_prose_dag.litellm.completion", side_effect=_fake_completion):
        result = run_macro_dag_cascade(
            spec=spec,
            target_level=3,
            extract_model="mock-extract",
            adapt_model="mock-adapt",
            wrap_mode="cascade",
            theme="logistics",
            max_adapt_attempts=2,
        )

    assert result.certified is True
    assert result.output_level == 3
    assert result.attempt_count == 2
    assert result.total_cascade_attempts == 4
    assert len(adapt_prompts) == 2
    assert "Revision focus" not in adapt_prompts[0]
    assert "Scalar workers mismatch" in adapt_prompts[1]
    assert "Revision focus" not in extract_inputs[1]
    assert "Scalar workers mismatch" not in extract_inputs[1]

    # Operational TimeoutError during extract must stop adapt-L3 after 1 attempt without retry
    with patch("scripts.macro_dag.certify_prose_dag.prose_checks.check", return_value=[]), \
         patch("scripts.macro_dag.certify_prose_dag.run_pre_extract_invariants"), \
         patch(
             "scripts.macro_dag.certify_prose_dag.litellm.completion",
             side_effect=[
                 _make_mock_completion("Adapted prose"),
                 TimeoutError("extract timeout"),
                 _make_mock_completion(json.dumps(themed_units)),
             ],
         ):
        op_fail = run_macro_dag_cascade(
            spec=spec,
            target_level=3,
            extract_model="mock-extract",
            adapt_model="mock-adapt",
            wrap_mode="cascade",
            theme="logistics",
            max_adapt_attempts=2,
        )
    assert op_fail.output_level == 2
    assert op_fail.cascade_log[0].phase == "adapt-L3"
    assert "TimeoutError" in (op_fail.cascade_log[0].gate_reason or "")


def test_certify_prose_dag_bridge_mode_preview_and_cascade_parity(capsys) -> None:
    from scripts.macro_dag.certify_prose_dag import (
        _run_no_gate_preview,
        certify_prose_dag,
    )

    sat_path = _MACRO_DAG_DIR / "budget_t12_t22a_sat.json"
    spec = json.loads(sat_path.read_text(encoding="utf-8"))

    # 1. --no-gate --bridge-mode latent vs explicit matches render_macro_dag verbatim (P8.4)
    expected_explicit = render_macro_dag(spec, L2_PRESET, hide_bridge_values=False)
    expected_latent = render_macro_dag(spec, L2_PRESET, hide_bridge_values=True)
    assert expected_explicit != expected_latent
    assert "7 time units" in expected_explicit
    assert "7 time units" not in expected_latent

    with patch("scripts.macro_dag.certify_prose_dag.litellm.completion") as mock_llm:
        rc_exp = main([str(sat_path), "--level", "2", "--bridge-mode", "explicit", "--no-gate"])
        out_exp = capsys.readouterr().out.strip()
        rc_lat = main([str(sat_path), "--level", "2", "--bridge-mode", "latent", "--no-gate"])
        out_lat = capsys.readouterr().out.strip()
    assert rc_exp == 0
    assert rc_lat == 0
    assert out_exp == expected_explicit
    assert out_lat == expected_latent
    mock_llm.assert_not_called()

    # 2. --no-gate L3 adapt preview forwards bridge_mode="latent" to l0_themed draft (P8.4)
    captured_adapt_drafts: list[str] = []

    def _capture_adapt(**kwargs):
        captured_adapt_drafts.append(str(kwargs["messages"][1]["content"]))
        return _make_mock_completion("Adapted latent preview.")

    with patch(
        "scripts.macro_dag.certify_prose_dag.litellm.completion",
        side_effect=_capture_adapt,
    ):
        preview_l3 = _run_no_gate_preview(
            spec,
            target_level=3,
            wrap_mode="adapt",
            adapt_model="mock-adapt",
            adapt_temperature=0.4,
            bridge_mode="latent",
        )
    assert preview_l3 == "Adapted latent preview."
    assert len(captured_adapt_drafts) == 1
    assert "7 time units" not in captured_adapt_drafts[0]
    assert "allowance of 12" in captured_adapt_drafts[0]

    # 3. Gated template-L2 cascade with bridge_mode="latent" passes with honest latent extraction (omitting hidden deadline)
    honest_latent_units = copy.deepcopy(spec["unit_specs"])
    honest_latent_units["u2:T2.2a"].pop("deadline")
    honest_payload = json.dumps(honest_latent_units)
    with patch(
        "scripts.macro_dag.certify_prose_dag.litellm.completion",
        return_value=_make_mock_completion(honest_payload),
    ) as mock_extract:
        res_lat = run_macro_dag_cascade(
            spec=spec,
            target_level=2,
            extract_model="mock-extract",
            wrap_mode="cascade",
            bridge_mode="latent",
        )
    assert res_lat.certified is True
    assert res_lat.output_level == 2
    assert res_lat.bridge_mode == "latent"
    assert res_lat.prose == expected_latent
    assert "7 time units" not in (res_lat.prose or "")
    extract_user_msg = str(mock_extract.call_args.kwargs["messages"][1]["content"])
    assert "7 time units" not in extract_user_msg
    assert res_lat.to_certificate(spec_path=str(sat_path))["bridge_mode"] == "latent"
    assert res_lat.to_training_pair()["bridge_mode"] == "latent"
    assert res_lat.to_eval_record()["bridge_mode"] == "latent"

    # 4. Gated adapt-L3 cascade with bridge_mode="latent" does not trip pre-extract invariant on hidden deadline
    u1_objs = spec["unit_specs"]["u1:T1.2"]["objects"]
    u1_cap = spec["unit_specs"]["u1:T1.2"]["capacity"]
    u2_ents = spec["unit_specs"]["u2:T2.2a"]["entities"]
    u2_durs = " ".join(str(d) for d in spec["unit_specs"]["u2:T2.2a"]["durations"].values())
    # Deliberately omit hidden deadline 7 from adapted prose
    latent_adapted_text = (
        f"Phase one moves {', '.join(u1_objs)} with capacity {u1_cap}. "
        f"Phase two covers {', '.join(u2_ents)} taking durations {u2_durs} "
        "within the remaining allowance from phase one."
    )
    assert "7" not in latent_adapted_text

    # Honest extractor returning explicit null for withheld deadline also passes
    honest_null_units = copy.deepcopy(spec["unit_specs"])
    honest_null_units["u2:T2.2a"]["deadline"] = None
    honest_null_payload = json.dumps(honest_null_units)

    def _latent_l3_llm(**kwargs):
        sys_msg = str(kwargs["messages"][0]["content"])
        if "novelist" in sys_msg:
            return _make_mock_completion(latent_adapted_text)
        return _make_mock_completion(honest_null_payload)

    with patch("scripts.macro_dag.certify_prose_dag.prose_checks.check", return_value=[]), \
         patch("scripts.macro_dag.certify_prose_dag.litellm.completion", side_effect=_latent_l3_llm):
        res_l3 = run_macro_dag_cascade(
            spec=spec,
            target_level=3,
            extract_model="mock-extract",
            adapt_model="mock-adapt",
            wrap_mode="adapt",
            bridge_mode="latent",
        )
    assert res_l3.certified is True
    assert res_l3.output_level == 3
    assert res_l3.bridge_mode == "latent"
    assert res_l3.prose == latent_adapted_text

    # 5. R7 boundary validation: invalid and non-string bridge_mode rejected at every entry point & dataclass init
    for bad_mode in ("unknown", "", None, True, 123, ["latent"]):
        with pytest.raises(ValueError, match="bridge_mode"):
            _run_no_gate_preview(
                spec, 2, "cascade", None, 0.4, bridge_mode=bad_mode  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="bridge_mode"):
            run_macro_dag_cascade(
                spec, 2, "mock-extract", bridge_mode=bad_mode  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="bridge_mode"):
            certify_prose_dag(
                str(sat_path), "mock-extract", bridge_mode=bad_mode  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="bridge_mode"):
            MacroDAGCascadeResult(
                certified=False,
                winning_mode=None,
                output_level=0,
                target_level=0,
                target_level_met=False,
                degraded=True,
                draft_sha256="0" * 16,
                attempt_count=0,
                total_cascade_attempts=0,
                prose_params={},
                prose=None,
                extracted_unit_specs=None,
                cascade_log=[],
                unit_order=[],
                causal_primitives=[],
                spec=spec,
                bridge_mode=bad_mode,  # type: ignore[arg-type]
            )


def test_certify_prose_dag_latent_anti_leak_supergraph_and_repair_safety() -> None:
    # A. Scalar bridge spec (budget_t12_t22a_sat.json, hidden deadline=7)
    budget_spec = json.loads(
        (_MACRO_DAG_DIR / "budget_t12_t22a_sat.json").read_text(encoding="utf-8")
    )
    budget_val = validate_macro_dag_spec(budget_spec)
    budget_order = topological_unit_order(budget_val)

    # 1. Extractor schema under latent mode omits 'deadline' from required and allows null
    lat_instr = _build_unit_instructions(
        budget_val, budget_order, spec=budget_spec, hide_bridge_values=True
    )
    assert 'Latent bridge parameter(s) "deadline" are withheld' in lat_instr
    u2_section = lat_instr.split("Phase 2 key 'u2:T2.2a'")[1]
    u2_schema = json.loads(u2_section.split("JSON schema:\n", 1)[1])
    assert "deadline" not in u2_schema.get("required", [])
    assert {"type": "null"} in u2_schema["properties"]["deadline"].get("anyOf", [])

    # 2. Anti-leak gate rejects leaked concrete deadline (both 7 and 12) under bridge_mode="latent"
    for leaked_val in (7, 12):
        leaked_units = copy.deepcopy(budget_spec["unit_specs"])
        leaked_units["u2:T2.2a"]["deadline"] = leaked_val
        with patch(
            "scripts.macro_dag.certify_prose_dag.litellm.completion",
            return_value=_make_mock_completion(json.dumps(leaked_units)),
        ):
            failed = run_macro_dag_cascade(
                spec=budget_spec,
                target_level=2,
                extract_model="mock-extract",
                wrap_mode="template",
                bridge_mode="latent",
            )
        assert failed.certified is False
        assert failed.cascade_log[0].gate_reason == "u2:T2.2a:latent_bridge_leaked:deadline"

    # 3. Attempt 2 adapt repair summary never leaks withheld deadline=7
    honest_budget = copy.deepcopy(budget_spec["unit_specs"])
    honest_budget["u2:T2.2a"].pop("deadline")
    leaked_budget = copy.deepcopy(budget_spec["unit_specs"])
    leaked_budget["u2:T2.2a"]["deadline"] = 12

    adapt_prompts_budget: list[str] = []
    extract_calls_budget = 0

    def _budget_repair_llm(**kwargs):
        nonlocal extract_calls_budget
        sys_msg = str(kwargs["messages"][0]["content"])
        user_msg = str(kwargs["messages"][1]["content"])
        if "novelist" in sys_msg:
            adapt_prompts_budget.append(user_msg)
            return _make_mock_completion("Clean adapted latent prose.")
        extract_calls_budget += 1
        payload = leaked_budget if extract_calls_budget == 1 else honest_budget
        return _make_mock_completion(json.dumps(payload))

    with patch("scripts.macro_dag.certify_prose_dag.prose_checks.check", return_value=[]), \
         patch("scripts.macro_dag.certify_prose_dag.run_pre_extract_invariants"), \
         patch("scripts.macro_dag.certify_prose_dag.litellm.completion", side_effect=_budget_repair_llm):
        res_budget = run_macro_dag_cascade(
            spec=budget_spec,
            target_level=3,
            extract_model="mock-extract",
            adapt_model="mock-adapt",
            wrap_mode="adapt",
            max_adapt_attempts=2,
            bridge_mode="latent",
        )
    assert res_budget.certified is True
    assert res_budget.output_level == 3
    assert len(adapt_prompts_budget) == 2
    assert "must NOT state a concrete numeric value" in adapt_prompts_budget[1]
    assert "expected 7" not in adapt_prompts_budget[1]
    assert "Scalar deadline mismatch" not in adapt_prompts_budget[1]

    # B. ENTITY_SET + scalar fan-in spec (fan_in_t11_t21_t22a_sat.json: supergraph v0..v6, hidden deadline=5)
    fan_in_spec = json.loads(
        (_MACRO_DAG_DIR / "fan_in_t11_t21_t22a_sat.json").read_text(encoding="utf-8")
    )
    fan_in_val = validate_macro_dag_spec(fan_in_spec)
    fan_in_order = topological_unit_order(fan_in_val)

    fan_in_instr = _build_unit_instructions(
        fan_in_val, fan_in_order, spec=fan_in_spec, hide_bridge_values=True
    )
    assert "candidate supergraph" in fan_in_instr
    assert 'Latent bridge parameter(s) "deadline" are withheld' in fan_in_instr

    # Honest latent extraction for fan_in uses supergraph_unit_specs['u3:T2.2a'] without deadline
    honest_fan_in = {
        "u1:T1.1": copy.deepcopy(fan_in_spec["unit_specs"]["u1:T1.1"]),
        "u2:T2.1": copy.deepcopy(fan_in_spec["unit_specs"]["u2:T2.1"]),
        "u3:T2.2a": {
            k: v
            for k, v in fan_in_spec["supergraph_unit_specs"]["u3:T2.2a"].items()
            if k != "deadline"
        },
    }
    with patch(
        "scripts.macro_dag.certify_prose_dag.litellm.completion",
        return_value=_make_mock_completion(json.dumps(honest_fan_in)),
    ):
        res_fan_in_t = run_macro_dag_cascade(
            spec=fan_in_spec,
            target_level=2,
            extract_model="mock-extract",
            wrap_mode="template",
            bridge_mode="latent",
        )
    assert res_fan_in_t.certified is True
    assert res_fan_in_t.output_level == 2
    assert res_fan_in_t.bridge_mode == "latent"

    # Attempt 1 with duration mismatch + leaked deadline on fan_in must NOT leak deadline=5 or projected subset v0..v2
    bad_fan_in = copy.deepcopy(honest_fan_in)
    bad_fan_in["u3:T2.2a"]["deadline"] = 12
    bad_fan_in["u3:T2.2a"]["durations"]["v0"] = 99

    adapt_prompts_fan_in: list[str] = []
    extract_calls_fan_in = 0

    def _fan_in_repair_llm(**kwargs):
        nonlocal extract_calls_fan_in
        sys_msg = str(kwargs["messages"][0]["content"])
        user_msg = str(kwargs["messages"][1]["content"])
        if "novelist" in sys_msg:
            adapt_prompts_fan_in.append(user_msg)
            return _make_mock_completion("Clean fan-in latent prose.")
        extract_calls_fan_in += 1
        payload = bad_fan_in if extract_calls_fan_in == 1 else honest_fan_in
        return _make_mock_completion(json.dumps(payload))

    with patch("scripts.macro_dag.certify_prose_dag.prose_checks.check", return_value=[]), \
         patch("scripts.macro_dag.certify_prose_dag.run_pre_extract_invariants"), \
         patch("scripts.macro_dag.certify_prose_dag.litellm.completion", side_effect=_fan_in_repair_llm):
        res_fan_in_l3 = run_macro_dag_cascade(
            spec=fan_in_spec,
            target_level=3,
            extract_model="mock-extract",
            adapt_model="mock-adapt",
            wrap_mode="adapt",
            max_adapt_attempts=2,
            bridge_mode="latent",
        )
    assert res_fan_in_l3.certified is True
    assert res_fan_in_l3.output_level == 3
    assert len(adapt_prompts_fan_in) == 2
    repair_prompt = adapt_prompts_fan_in[1]
    assert "Revision focus" in repair_prompt
    repair_section = repair_prompt.split("Revision focus", 1)[1].split("In phase 1", 1)[0]
    assert "must NOT state a concrete numeric value" in repair_section
    assert "expected 5" not in repair_section
    assert "expected 10" not in repair_section
    assert "Scalar deadline mismatch" not in repair_section
    assert "Unexpected entities" not in repair_section
    assert "v3, v4, v5, v6" not in repair_section
    assert "v0" in repair_section


