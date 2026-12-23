"""
Extended and converging MacroDAG motif prose and eval tests:
  - Exhaustive offline prose matrix across all 10 extended-motif skeletons (L0..L2 x themes x explicit/latent)
  - Coupled cross-boundary theming for ENTITY_SET edges & disjointness for scalar phases
  - Latent invariance on ENTITY_SET downstream phases between SAT/UNSAT twins
  - Motif classification (all 9 motifs across 22 skeletons) and by_motif eval reporting
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from prose import prose_checks
from prose.macro_dag_render import (
    build_macro_dag_unit_themes,
    collect_macro_dag_leak_patterns,
    render_macro_dag,
    topological_unit_order,
    validate_macro_dag_spec,
)
from prose.prose_params import L0_PRESET, L0_THEMED_PRESET, L1_PRESET, L2_PRESET
from scripts.eval.run_receiver_pilot import classify_macro_dag_motif
from scripts.eval.run_receiver_pilot import main as pilot_main
from theories.dimensions import Dimension
from theories.interlock_registry import INTERLOCK_REGISTRY
from theories.macro_dag import (
    _bare_type_from_unit_id,
    _port_from_slug,
    _unit_id_from_slug,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MACRO_DAG_DIR = _REPO_ROOT / "generated" / "macro_dag"

_EXTENDED_MOTIF_STEMS: tuple[str, ...] = (
    "chain4_t31_t22b_t11_t12b",
    "fan_out_t31_t11_t22b",
    "fan_out_t22b_t11_t12b",
    "parallel_t11_t12b__t21_t22a",
    "chain3_t11_t22b_t12b",
    "fan_in_t11_t21_t22a",
    "diamond_t22b_t11_t21_t22a",
    "skip_t11_t21_t22a",
    "n_shape_t22b_t11_t22a_t12b",
    "hourglass_t31_t11_t22b_t22a_t12b",
)

_CONVERGING_STEMS: tuple[str, ...] = (
    "fan_in_t11_t21_t22a",
    "diamond_t22b_t11_t21_t22a",
    "skip_t11_t21_t22a",
    "n_shape_t22b_t11_t22a_t12b",
    "hourglass_t31_t11_t22b_t22a_t12b",
)

_EXPECTED_MOTIFS: dict[str, str] = {
    "antichain_cover_t22b_t11_t12_synth": "chain_deep",
    "antichain_t22b_t12": "linear_2",
    "budget_t12_t22a": "linear_2",
    "budget_t21_t22a": "linear_2",
    "budget_t31_t22b": "linear_2",
    "linear_min_t12_t22a": "linear_2",
    "linear_t11_t12b": "linear_2",
    "linear_t21_t22a": "linear_2",
    "linear_t31_t11": "linear_2",
    "linear_t31_t12": "linear_2",
    "linear_t32_t11": "linear_2",
    "proposition_count_t31_t22b": "linear_2",
    "chain4_t31_t22b_t11_t12b": "chain_deep",
    "fan_out_t31_t11_t22b": "fan_out",
    "fan_out_t22b_t11_t12b": "fan_out",
    "parallel_t11_t12b__t21_t22a": "parallel_chains",
    "chain3_t11_t22b_t12b": "chain_deep",
    "fan_in_t11_t21_t22a": "fan_in",
    "diamond_t22b_t11_t21_t22a": "diamond",
    "skip_t11_t21_t22a": "skip",
    "n_shape_t22b_t11_t22a_t12b": "n_shape",
    "hourglass_t31_t11_t22b_t22a_t12b": "hourglass",
}


def _entity_set_dst_units(spec: dict) -> set[str]:
    dsts: set[str] = set()
    for edge in spec.get("edges", []):
        to_port = _port_from_slug(edge["to"])
        if to_port is None:
            continue
        to_bare = _bare_type_from_unit_id(_unit_id_from_slug(edge["to"]))
        dim = INTERLOCK_REGISTRY.get(to_bare, {}).get("ports_in", {}).get(to_port, {}).get("dim")
        if dim == Dimension.ENTITY_SET:
            dsts.add(_unit_id_from_slug(edge["to"]))
    return dsts


@pytest.mark.parametrize("stem", _EXTENDED_MOTIF_STEMS)
def test_exhaustive_motif_prose_matrix_zero_findings(stem: str) -> None:
    for suffix in ("sat", "unsat"):
        spec = json.loads((_MACRO_DAG_DIR / f"{stem}_{suffix}.json").read_text(encoding="utf-8"))
        validated = validate_macro_dag_spec(spec)
        leak_patterns = collect_macro_dag_leak_patterns(validated)

        for theme_name in (None, "logistics", "lab_protocol", "server_ops"):
            presets = (
                (L0_THEMED_PRESET, L1_PRESET, L2_PRESET)
                if theme_name is not None
                else (L0_PRESET, L1_PRESET, L2_PRESET)
            )
            for preset in presets:
                for hide in (False, True):
                    prose = render_macro_dag(
                        spec, preset, theme=theme_name, hide_bridge_values=hide
                    )
                    assert prose.isascii()
                    findings = prose_checks.check(
                        prose, constraint_leak_patterns=leak_patterns
                    )
                    assert findings == [], (
                        f"{stem}_{suffix} theme={theme_name} L{preset.distribution_level} "
                        f"hide={hide}: {findings}"
                    )


@pytest.mark.parametrize("stem", _CONVERGING_STEMS)
def test_coupled_theming_explicit_bridges_and_latent_invariance(stem: str) -> None:
    sat_spec = json.loads((_MACRO_DAG_DIR / f"{stem}_sat.json").read_text(encoding="utf-8"))
    unsat_spec = json.loads((_MACRO_DAG_DIR / f"{stem}_unsat.json").read_text(encoding="utf-8"))
    validated_sat = validate_macro_dag_spec(sat_spec)
    order = topological_unit_order(validated_sat)
    entity_set_dsts = _entity_set_dst_units(sat_spec)

    # 1. Coupled cross-boundary theming + scalar-only disjointness
    unit_themes = build_macro_dag_unit_themes(sat_spec, "logistics", strict=True)
    for edge in validated_sat.edges:
        src_uid = _unit_id_from_slug(edge.from_slug)
        dst_uid = _unit_id_from_slug(edge.to_slug)
        src_vals = set(unit_themes[src_uid]["name_map"].values())
        dst_vals = set(unit_themes[dst_uid]["name_map"].values())
        if dst_uid in entity_set_dsts and _port_from_slug(edge.to_slug) in ("entities", "objects"):
            src_map = unit_themes[src_uid]["name_map"]
            dst_map = unit_themes[dst_uid]["name_map"]
            shared = set(src_map) & set(dst_map)
            assert shared
            for canon in shared:
                assert src_map[canon] == dst_map[canon]
        elif dst_uid not in entity_set_dsts and src_uid not in entity_set_dsts:
            assert not (src_vals & dst_vals)

    # 2. Explicit themed bridge names active subset using dst_idx's themed names
    explicit_themed = render_macro_dag(
        sat_spec, L2_PRESET, theme="logistics", hide_bridge_values=False
    )
    explicit_paragraphs = explicit_themed.split("\n\n")
    for uid in entity_set_dsts:
        idx = order.index(uid)
        para = explicit_paragraphs[idx]
        dst_map = unit_themes[uid]["name_map"]
        for canon in sat_spec["unit_specs"][uid]["entities"]:
            assert dst_map[canon] in para
            assert canon not in para

    # 3. Latent mode: downstream ENTITY_SET phases are byte-identical between SAT/UNSAT twins
    for theme_name, preset in ((None, L2_PRESET), ("logistics", L2_PRESET)):
        sat_latent = render_macro_dag(
            sat_spec, preset, theme=theme_name, hide_bridge_values=True
        ).split("\n\n")
        unsat_latent = render_macro_dag(
            unsat_spec, preset, theme=theme_name, hide_bridge_values=True
        ).split("\n\n")
        for uid in entity_set_dsts:
            idx = order.index(uid)
            assert sat_latent[idx] == unsat_latent[idx], (
                f"Latent leak on {stem} phase {uid} (theme={theme_name})"
            )


def test_classify_motif_all_22_skeletons_and_pilot_by_motif(tmp_path: Path) -> None:
    seen_motifs: set[str] = set()
    for stem, expected_motif in _EXPECTED_MOTIFS.items():
        for suffix in ("sat", "unsat"):
            spec = json.loads(
                (_MACRO_DAG_DIR / f"{stem}_{suffix}.json").read_text(encoding="utf-8")
            )
            motif = classify_macro_dag_motif(spec)
            assert motif == expected_motif, f"{stem}_{suffix}: got {motif!r}"
            seen_motifs.add(motif)
    assert seen_motifs == {
        "linear_2",
        "chain_deep",
        "fan_out",
        "parallel_chains",
        "fan_in",
        "diamond",
        "skip",
        "n_shape",
        "hourglass",
    }

    out_json = tmp_path / "all_latent_l2.json"
    out_md = tmp_path / "all_latent_l2.md"
    rc = pilot_main([
        "--canonical-suite",
        "--eval-suite",
        "all",
        "--level",
        "2",
        "--bridge-mode",
        "latent",
        "--theme",
        "logistics",
        "--oracle",
        "--diagnostic-trace",
        "--output",
        str(out_json),
        "--markdown-output",
        str(out_md),
    ])
    assert rc == 0
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["summary"]["overall"]["total_trials"] == 60
    assert report["summary"]["overall"]["passed_trials"] == 60
    by_motif = report["summary"]["macro_dag_yield"]["by_motif"]
    assert set(by_motif.keys()) == seen_motifs
    assert all(bucket["pass_rate"] == pytest.approx(1.0) for bucket in by_motif.values())
    assert "### By Topology Motif" in out_md.read_text(encoding="utf-8")

    prompts_path = tmp_path / "prompts_extended_motifs.json"
    assert pilot_main([
        "--canonical-suite",
        "--eval-suite",
        "advanced_motifs",
        "--level",
        "2",
        "--bridge-mode",
        "latent",
        "--theme",
        "logistics",
        "--dump-prompts",
        str(prompts_path),
    ]) == 0
    dumped = json.loads(prompts_path.read_text(encoding="utf-8"))
    assert len(dumped) == 20


@pytest.mark.parametrize("stem", _CONVERGING_STEMS)
def test_entity_set_induced_subgraph_rule_and_supergraph_intro(stem: str) -> None:
    sat_spec = json.loads((_MACRO_DAG_DIR / f"{stem}_sat.json").read_text(encoding="utf-8"))
    validated = validate_macro_dag_spec(sat_spec)
    order = topological_unit_order(validated)
    entity_set_dsts = _entity_set_dst_units(sat_spec)
    assert entity_set_dsts

    for theme_name in (None, "logistics"):
        for hide in (False, True):
            paragraphs = render_macro_dag(
                sat_spec, L2_PRESET, theme=theme_name, hide_bridge_values=hide
            ).split("\n\n")
            for uid in entity_set_dsts:
                para = paragraphs[order.index(uid)]
                theory = sat_spec["unit_specs"][uid]["theory"]
                assert "Only items in this selected subset participate in phase" in para
                assert "omitted rather than inherited transitively" in para
                assert "tasks from phase" not in para or "tasks from phase" in para and "select " in para
                assert "tasks selects " not in para
                if hide:
                    assert "candidate supergraph rules are listed below" in para
                    assert "the following rules apply." not in para
                    if theory == "critical_path_scheduling":
                        assert "The candidate schedule lists tasks" in para
                        assert "every active task must finish" in para
                        assert "The schedule covers tasks" not in para
                        assert "every task must finish" not in para
                    elif theory == "parallel_workflow_cover":
                        assert "The candidate workflow lists tasks" in para
                        assert "each active task" in para
                        assert "The workflow covers tasks" not in para
                    elif theory == "step_precedence":
                        assert "The candidate tasks to filter and order are" in para
                        assert "The tasks to order are" not in para
                else:
                    assert "candidate supergraph rules" not in para
