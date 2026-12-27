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
