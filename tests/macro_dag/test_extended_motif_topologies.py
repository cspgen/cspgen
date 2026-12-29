"""
Extended MacroDAG motif integration and unit tests:
  - Multi-edge source scale resolution & mixed-sign contradiction detection
  - Intermediate synthesis for critical_path_scheduling and step_precedence
  - sink_local and negative-scale upstream_induced UNSAT isolation
  - CertifiedMacroDAGSpec, TC4 [single-unsat-core], upstream-induced UNSAT zero terminal-sink diff,
    parallel track invariance, prose checks matrix, theme pool overflow safety,
    and offline --oracle receiver pilot across all 5 extended-motif skeletons.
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
    validate_macro_dag_spec,
)
from prose.prose_params import L0_PRESET, L0_THEMED_PRESET, L1_PRESET, L2_PRESET
from scripts.eval.run_receiver_pilot import load_canonical_suite
from scripts.eval.run_receiver_pilot import main as pilot_main
from scripts.macro_dag.synthesize_dag import (
    _get_source_edge_scale,
    _synthesize_intermediates,
    _unit_sat_map,
    _validate_skeleton,
    synthesize_dag,
)
from theories.macro_dag_certified import CertifiedMacroDAGSpec

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MACRO_DAG_DIR = _REPO_ROOT / "generated" / "macro_dag"

_EXTENDED_MOTIF_TARGETS: dict[str, str] = {
    "chain4_t31_t22b_t11_t12b": "u2:T2.2b",
    "fan_out_t31_t11_t22b": "u2:T1.1",
    "fan_out_t22b_t11_t12b": "u2:T1.1",
    "parallel_t11_t12b__t21_t22a": "u2:T1.2b",
    "chain3_t11_t22b_t12b": "u2:T2.2b",
}


# ---------------------------------------------------------------------------
# Unit tests: multi-edge scale & intermediate synthesis
# ---------------------------------------------------------------------------


def test_get_source_edge_scale_multi_edge_and_mixed_sign() -> None:
    same_sign_skeleton = {
        "edges": [
            {"from": "u1:T2.2b.Antichain_size", "to": "u2:T1.1.k", "scale": 1, "offset": 0},
            {"from": "u1:T2.2b.Antichain_size", "to": "u3:T1.2b.budget", "scale": 2, "offset": 0},
        ],
        "units": {
            "u1:T2.2b": {"synthesizer_params": {}},
            "u2:T1.1": {"synthesizer_params": {"target_tau": 2}},
            "u3:T1.2b": {"synthesizer_params": {"target_cut_weight": 3}},
        },
    }
    assert _get_source_edge_scale(same_sign_skeleton, "u1:T2.2b") == 1

    mixed_sign_skeleton = {
        "edges": [
            {"from": "u1:T2.2b.Antichain_size", "to": "u2:T1.1.k", "scale": 1, "offset": 0},
            {"from": "u1:T2.2b.Antichain_size", "to": "u3:T1.2b.budget", "scale": -1, "offset": 6},
        ],
        "units": same_sign_skeleton["units"],
    }
    with pytest.raises(ValueError, match="contradictory source-level sign constraints"):
        _get_source_edge_scale(mixed_sign_skeleton, "u1:T2.2b")

    assert _get_source_edge_scale(mixed_sign_skeleton, "u1:T2.2b", target_unit="u2:T1.1") == 1
    assert _get_source_edge_scale(mixed_sign_skeleton, "u1:T2.2b", target_unit="u3:T1.2b") == -1


def test_synthesize_intermediates_critical_path_and_step_precedence() -> None:
    skeleton = {
        "edges": [],
        "units": {
            "u2:T2.2a": {"synthesizer_params": {"target_n": 4, "duration_range": [1, 3], "budget": 500}},
            "u3:T2.1": {"synthesizer_params": {"budget": 500}},
        },
    }
    seed_iter = iter([11, 17])
    specs = _synthesize_intermediates(
        skeleton=skeleton,
        intermediate_unit_ids={"u2:T2.2a", "u3:T2.1"},
        targets={"u2:T2.2a": 4, "u3:T2.1": 3},
        next_seed=lambda: next(seed_iter),
    )
    assert specs["u2:T2.2a"]["critical_path_length"] == 4
    assert specs["u3:T2.1"]["longest_path_hops"] == 3

    with pytest.raises(ValueError, match="x_star=1 < 2"):
        _synthesize_intermediates(
            skeleton=skeleton,
            intermediate_unit_ids={"u2:T2.2a"},
            targets={"u2:T2.2a": 1},
            next_seed=lambda: 1,
        )
    with pytest.raises(ValueError, match="x_star=0 < 1"):
        _synthesize_intermediates(
            skeleton=skeleton,
            intermediate_unit_ids={"u3:T2.1"},
            targets={"u3:T2.1": 0},
            next_seed=lambda: 1,
        )


# ---------------------------------------------------------------------------
# Unit tests: sink_local and negative-scale upstream_induced synthesis
# ---------------------------------------------------------------------------


def test_sink_local_fan_out_isolates_target_sink_and_validates_non_sink(tmp_path: Path) -> None:
    bad_skeleton = {
        "unsat_pattern": "sink_local",
        "unsat_target_unit": "u1:T2.2b",
        "edges": [
            {"from": "u1:T2.2b.Antichain_size", "to": "u2:T1.1.k", "scale": 1, "offset": 0},
        ],
        "units": {
            "u1:T2.2b": {"synthesizer_params": {}},
            "u2:T1.1": {"synthesizer_params": {"target_tau": 3}},
        },
    }
    with pytest.raises(ValueError, match="must be a sink|to be a sink"):
        _validate_skeleton(bad_skeleton)

    fan_out_sink_local = {
        "unsat_pattern": "sink_local",
        "unsat_target_unit": "u2:T1.1",
        "edges": [
            {"from": "u1:T2.2b.Antichain_size", "to": "u2:T1.1.k", "scale": 1, "offset": 0},
            {"from": "u1:T2.2b.Antichain_size", "to": "u3:T1.2b.budget", "scale": 1, "offset": 0},
        ],
        "units": {
            "u1:T2.2b": {"synthesizer_params": {}},
            "u2:T1.1": {"synthesizer_params": {"target_tau": 3}},
            "u3:T1.2b": {"synthesizer_params": {"target_cut_weight": 3}},
        },
    }
    skel_path = tmp_path / "fan_out_sink_local.json"
    skel_path.write_text(json.dumps(fan_out_sink_local), encoding="utf-8")

    sat_out, unsat_out = synthesize_dag(
        str(skel_path), "fan_out_sink_local", seed=42, output_dir=tmp_path
    )
    sat_doc = json.loads(Path(sat_out).read_text(encoding="utf-8"))
    unsat_doc = json.loads(Path(unsat_out).read_text(encoding="utf-8"))
    CertifiedMacroDAGSpec.model_validate(sat_doc)
    CertifiedMacroDAGSpec.model_validate(unsat_doc)

    assert sat_doc["unit_specs"]["u1:T2.2b"] == unsat_doc["unit_specs"]["u1:T2.2b"]
    assert sat_doc["unit_specs"]["u3:T1.2b"] == unsat_doc["unit_specs"]["u3:T1.2b"]
    unsat_map = _unit_sat_map(unsat_doc["formal_records"])
    assert {u for u, ok in unsat_map.items() if not ok} == {"u2:T1.1"}


def test_negative_scale_upstream_induced_mixed_sign_fan_out(tmp_path: Path) -> None:
    skeleton = {
        "unsat_pattern": "upstream_induced",
        "unsat_target_unit": "u3:T1.2b",
        "edges": [
            {"from": "u1:T2.2b.Antichain_size", "to": "u2:T1.1.k", "scale": 1, "offset": 0},
            {"from": "u1:T2.2b.Antichain_size", "to": "u3:T1.2b.budget", "scale": -1, "offset": 6},
        ],
        "units": {
            "u1:T2.2b": {"synthesizer_params": {}},
            "u2:T1.1": {"synthesizer_params": {"target_tau": 2}},
            "u3:T1.2b": {"synthesizer_params": {"target_cut_weight": 3}},
        },
    }
    skel_path = tmp_path / "neg_fan_out.json"
    skel_path.write_text(json.dumps(skeleton), encoding="utf-8")

    sat_out, unsat_out = synthesize_dag(
        str(skel_path), "neg_fan_out", seed=42, output_dir=tmp_path
    )
    sat_doc = json.loads(Path(sat_out).read_text(encoding="utf-8"))
    unsat_doc = json.loads(Path(unsat_out).read_text(encoding="utf-8"))
    CertifiedMacroDAGSpec.model_validate(sat_doc)
    CertifiedMacroDAGSpec.model_validate(unsat_doc)

    # SAT u1 uses hi=3 so u3 gets budget=6-3=3 (tight SAT) and u2 gets k=3 >= 2 (SAT).
    assert sat_doc["formal_records"]["u1:T2.2b"]["Antichain_size"] == 3
    # UNSAT u1 outputs hi+1=4 (SAT) -> u3 gets budget=6-4=2 < 3 (UNSAT), u2 gets k=4 >= 2 (SAT).
    assert unsat_doc["formal_records"]["u1:T2.2b"]["Antichain_size"] == 4
    assert unsat_doc["unit_specs"]["u1:T2.2b"]["workers"] == 4
    unsat_map = _unit_sat_map(unsat_doc["formal_records"])
    assert unsat_map == {"u1:T2.2b": True, "u2:T1.1": True, "u3:T1.2b": False}


# ---------------------------------------------------------------------------
# Generated extended-motif artifact verification & prose / oracle checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("stem", "expected_target"), sorted(_EXTENDED_MOTIF_TARGETS.items()))
def test_extended_motif_twins_certified_single_core_and_anti_shortcut(
    stem: str, expected_target: str
) -> None:
    sat_doc = json.loads((_MACRO_DAG_DIR / f"{stem}_sat.json").read_text(encoding="utf-8"))
    unsat_doc = json.loads((_MACRO_DAG_DIR / f"{stem}_unsat.json").read_text(encoding="utf-8"))

    CertifiedMacroDAGSpec.model_validate(sat_doc)
    CertifiedMacroDAGSpec.model_validate(unsat_doc)
    assert sat_doc["sat"] is True
    assert unsat_doc["sat"] is False

    sat_map = _unit_sat_map(sat_doc["formal_records"])
    assert all(sat_map.values())

    unsat_map = _unit_sat_map(unsat_doc["formal_records"])
    unsat_cores = {u for u, ok in unsat_map.items() if not ok}
    assert unsat_cores == {expected_target}

    if stem in ("chain4_t31_t22b_t11_t12b", "chain3_t11_t22b_t12b"):
        sink_id = "u4:T1.2b" if stem.startswith("chain4") else "u3:T1.2b"
        assert sat_doc["unit_specs"][sink_id] == unsat_doc["unit_specs"][sink_id]

    if stem == "parallel_t11_t12b__t21_t22a":
        assert sat_doc["unit_specs"]["u3:T2.1"] == unsat_doc["unit_specs"]["u3:T2.1"]
        assert sat_doc["unit_specs"]["u4:T2.2a"] == unsat_doc["unit_specs"]["u4:T2.2a"]


@pytest.mark.parametrize("stem", sorted(_EXTENDED_MOTIF_TARGETS))
def test_extended_motif_prose_matrix_zero_warnings_and_disjoint_themes(stem: str) -> None:
    for suffix in ("sat", "unsat"):
        spec = json.loads((_MACRO_DAG_DIR / f"{stem}_{suffix}.json").read_text(encoding="utf-8"))
        validated = validate_macro_dag_spec(spec)
        leak_patterns = collect_macro_dag_leak_patterns(validated)

        for theme_name in (None, "logistics", "lab_protocol", "server_ops"):
            if theme_name is not None:
                unit_themes = build_macro_dag_unit_themes(spec, theme_name, strict=True)
                seen_names: set[str] = set()
                for uid, td in unit_themes.items():
                    names = set(td["name_map"].values())
                    assert not (seen_names & names), f"Theme collision in {stem} {uid}"
                    seen_names.update(names)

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
                    assert prose_checks.check(prose, constraint_leak_patterns=leak_patterns) == []


def test_theme_pool_overflow_never_leaks_raw_canonical_ids() -> None:
    entities = [f"step_{i}" for i in range(28)]
    deps = [[entities[i], entities[i + 1]] for i in range(len(entities) - 1)]
    spec = {
        "format": "macro_dag",
        "sat": True,
        "edges": [],
        "unit_specs": {
            "u1:T2.1": {
                "theory": "step_precedence",
                "entities": entities,
                "dependencies": deps,
            }
        },
        "formal_records": {
            "u1:T2.1": {
                "is_dag": True,
                "N_ord": 1,
                "Order": list(entities),
                "longest_path_hops": len(entities) - 1,
                "sat_certificate": "SAT",
                "unsat_certificate": None,
            }
        },
    }
    themes = build_macro_dag_unit_themes(spec, "logistics", strict=True)
    name_map = themes["u1:T2.1"]["name_map"]
    assert len(set(name_map.values())) == 28
    assert all(not val.startswith("step_") for val in name_map.values())


def test_eval_suite_filtering_and_oracle_pass_rate(tmp_path: Path) -> None:
    canonical_1 = load_canonical_suite(level=2, bridge_mode="latent", include_macro_dag=True)
    assert len(canonical_1) == 40

    canonical_5 = load_canonical_suite(
        level=2, bridge_mode="latent", include_macro_dag=True, per_theory_pairs=5
    )
    assert len(canonical_5) == 104

    advanced = load_canonical_suite(
        level=2, bridge_mode="latent", eval_suite="advanced_motifs", theme="logistics"
    )
    assert len(advanced) == 20

    all_1 = load_canonical_suite(level=2, bridge_mode="latent", eval_suite="all")
    assert len(all_1) == 60

    for bridge_mode in ("explicit", "latent"):
        for theme in (None, "logistics"):
            out_json = tmp_path / f"pilot_{bridge_mode}_{theme or 'unthemed'}.json"
            argv = [
                "--canonical-suite",
                "--eval-suite",
                "advanced_motifs",
                "--level",
                "2",
                "--bridge-mode",
                bridge_mode,
                "--oracle",
                "--output",
                str(out_json),
            ]
            if theme is not None:
                argv.extend(["--theme", theme])
            assert pilot_main(argv) == 0
            report = json.loads(out_json.read_text(encoding="utf-8"))
            assert report["summary"]["overall"]["total_trials"] == 20
            assert report["summary"]["overall"]["passed_trials"] == 20
            assert report["summary"]["macro_dag_yield"]["observed_composed_pass_rate"] == pytest.approx(1.0)
