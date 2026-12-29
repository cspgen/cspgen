"""Deterministic unit and integration tests for MacroDAG sink-side calibration."""
from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from scripts.macro_dag.synthesize_dag import (
    _align_pair_exclusion_sat_target,
    _calibrate_intermediate_params,
    _compute_unsat_source_target,
    _parse_int_range,
    _solve_unsat_x,
    _solve_upstream_x,
    _synthesize_unsat_source_unit,
    _validate_skeleton,
    _validate_skeleton_units,
    synthesize_dag,
)
from theories.base import load_theory
from theories.macro_dag import MacroDAG
from theories.macro_dag_certified import CertifiedMacroDAGSpec
from tools.verify_puzzle import _verify_macro_dag

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONFIGS_DIR = _REPO_ROOT / "configs" / "macro_dag"
_SYNTH_SCRIPT = _REPO_ROOT / "scripts" / "macro_dag" / "synthesize_dag.py"


def _t22a_sink_spec(durations: dict[str, int] | None = None) -> dict:
    """Build a deterministic 2-node chain T2.2a sink spec (CP = sum of durations)."""
    durs = durations or {"s0": 2, "s1": 3}
    nodes = list(durs.keys())
    return {
        "theory": "critical_path_scheduling",
        "entities": nodes,
        "dependencies": [[nodes[0], nodes[1]]],
        "durations": durs,
        "deadline": 100,
    }


def _t21_source_placeholder() -> dict:
    """Minimal T2.1 source spec placeholder for backward_bounds tests."""
    return {
        "theory": "step_precedence",
        "entities": ["a", "b"],
        "dependencies": [["a", "b"]],
        "N_ord": 1,
    }


def _t22b_source_placeholder() -> dict:
    """Minimal T2.2b source spec placeholder for backward_bounds tests."""
    return {
        "theory": "parallel_workflow_cover",
        "entities": ["t0", "t1"],
        "dependencies": [],
        "workers": 2,
    }


def _t12b_sink_spec() -> dict:
    """Minimal T1.2b sink spec (cut_weight = 3.0) for backward_bounds tests."""
    return {
        "theory": "weighted_exclusion",
        "entities": ["a", "b"],
        "conflicts": [["a", "b"]],
        "weights": {"a": 3.0, "b": 4.0},
        "budget": 100.0,
    }


def _t12_spec(capacity: int = 2) -> dict:
    """Minimal T1.2 spec for intermediate passive/non-passive guard tests."""
    return {
        "theory": "pair_exclusion",
        "objects": ["E", "a", "b", "c"],
        "escort": "E",
        "start": {"E": "L", "a": "L", "b": "L", "c": "L"},
        "goal": {"E": "R", "a": "R", "b": "R", "c": "R"},
        "predation": [["a", "b"], ["b", "c"]],
        "capacity": capacity,
    }


# ---------------------------------------------------------------------------
# MacroDAG.backward_bounds / backward_targets with sink_slack
# ---------------------------------------------------------------------------


def test_backward_bounds_sink_slack_positive_and_negative_scales() -> None:
    """k_eff = k_star + s is applied before _solve_for_x for both scale > 0 and scale < 0."""
    # Positive scale=2, offset=1, k_star=5:
    #   s=0 -> ceil((5-1)/2) = 2 (injects 5)
    #   s=2 -> ceil((7-1)/2) = 3 (injects 7 >= 5+2)
    #   s=3 -> ceil((8-1)/2) = 4 (injects 9 >= 5+3)
    pos_edges = [
        {
            "from": "u1:T2.1.Longest_path_hops",
            "to": "u2:T2.2a.deadline",
            "scale": 2,
            "offset": 1,
        }
    ]
    pos_dag = MacroDAG.from_edge_list(
        pos_edges,
        {"u1:T2.1": _t21_source_placeholder(), "u2:T2.2a": _t22a_sink_spec()},
    )
    assert pos_dag.backward_targets() == {"u1:T2.1": 2}
    assert pos_dag.backward_targets(sink_slack={"u2:T2.2a": 0}) == {"u1:T2.1": 2}
    assert pos_dag.backward_targets(sink_slack={"u2:T2.2a": 2}) == {"u1:T2.1": 3}
    assert pos_dag.backward_targets(sink_slack={"u2:T2.2a": 3}) == {"u1:T2.1": 4}
    assert pos_dag.backward_bounds(sink_slack={"u2:T2.2a": 3}) == {
        "u1:T2.1": (4, None)
    }

    # Negative scale=-2, offset=20, k_star=5:
    #   s=0 -> floor((5-20)/-2) = 7 (injects -2*7+20 = 6 >= 5)
    #   s=2 -> floor((7-20)/-2) = 6 (injects -2*6+20 = 8 >= 7)
    #   s=4 -> floor((9-20)/-2) = 5 (injects -2*5+20 = 10 >= 9)
    neg_edges = [
        {
            "from": "u1:T2.1.Longest_path_hops",
            "to": "u2:T2.2a.deadline",
            "scale": -2,
            "offset": 20,
        }
    ]
    neg_dag = MacroDAG.from_edge_list(
        neg_edges,
        {"u1:T2.1": _t21_source_placeholder(), "u2:T2.2a": _t22a_sink_spec()},
    )
    assert neg_dag.backward_targets() == {"u1:T2.1": 7}
    assert neg_dag.backward_targets(sink_slack={"u2:T2.2a": 2}) == {"u1:T2.1": 6}
    assert neg_dag.backward_targets(sink_slack={"u2:T2.2a": 4}) == {"u1:T2.1": 5}
    assert neg_dag.backward_bounds(sink_slack={"u2:T2.2a": 4}) == {
        "u1:T2.1": (None, 5)
    }


def test_backward_bounds_sink_slack_multihop_applies_only_at_terminal_sink() -> None:
    """In u1 -> u2 -> u3, sink_slack is added once at u3 and relayed through u2."""
    edges = [
        {"from": "u1:T1.1.Vertex_cover_size", "to": "u2:T2.2b.workers", "scale": 1, "offset": 0},
        {"from": "u2:T2.2b.Antichain_size", "to": "u3:T1.2b.budget", "scale": 1, "offset": 0},
    ]
    dag = MacroDAG.from_edge_list(
        edges,
        {
            "u1:T1.1": {"theory": "bipartite_vertex_cover", "vertices": ["a", "b"], "edges": [["a", "b"]], "k": 1},
            "u2:T2.2b": _t22b_source_placeholder(),
            "u3:T1.2b": _t12b_sink_spec(),
        },
    )
    # k_star(u3) = 3.0, sink_slack=2 -> u2 target=5, u1 target=5 (NOT 3+2+2=7)
    bounds = dag.backward_bounds(include_intermediates=True, sink_slack={"u3:T1.2b": 2})
    assert bounds == {"u1:T1.1": (5, None), "u2:T2.2b": (5, None)}


def test_backward_bounds_sink_slack_validation_errors() -> None:
    """Reject invalid types, negative slack, non-sink/unknown IDs, structural/set-only sinks, and T1.2 intermediates."""
    edges = [
        {"from": "u1:T1.1.Vertex_cover_size", "to": "u2:T2.2b.workers", "scale": 1, "offset": 0},
        {"from": "u2:T2.2b.Antichain_size", "to": "u3:T1.2b.budget", "scale": 1, "offset": 0},
    ]
    dag = MacroDAG.from_edge_list(
        edges,
        {
            "u1:T1.1": {"theory": "bipartite_vertex_cover", "vertices": ["a", "b"], "edges": [["a", "b"]], "k": 1},
            "u2:T2.2b": _t22b_source_placeholder(),
            "u3:T1.2b": _t12b_sink_spec(),
        },
    )

    with pytest.raises(TypeError, match="dict"):
        dag.backward_bounds(sink_slack=[("u3:T1.2b", 1)])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="int"):
        dag.backward_bounds(sink_slack={"u3:T1.2b": True})
    with pytest.raises(TypeError, match="int"):
        dag.backward_bounds(sink_slack={"u3:T1.2b": 1.5})
    with pytest.raises(ValueError, match=">= 0"):
        dag.backward_bounds(sink_slack={"u3:T1.2b": -1})
    with pytest.raises(ValueError, match="unknown unit_id"):
        dag.backward_bounds(sink_slack={"u9:T1.2b": 1})
    with pytest.raises(ValueError, match="not a terminal sink"):
        dag.backward_bounds(sink_slack={"u2:T2.2b": 1})

    # Structural sink rejection for slack > 0 (while slack=0 is harmless)
    struct_edges = [
        {"from": "u1:T1.1.Vertex_cover_size", "to": "u2:T3.2.horizon", "scale": 1, "offset": 0}
    ]
    struct_dag = MacroDAG.from_edge_list(
        struct_edges,
        {
            "u1:T1.1": {"theory": "bipartite_vertex_cover", "vertices": ["a", "b"], "edges": [["a", "b"]], "k": 1},
            "u2:T3.2": {
                "theory": "temporal_clause_logic",
                "propositions": ["p0"],
                "clauses": [
                    {"type": "assertion", "lit": {"var": "p0", "negated": False, "step": 0}},
                ],
                "horizon": 1,
            },
        },
    )
    assert struct_dag.backward_bounds(sink_slack={"u2:T3.2": 0}) == {}
    with pytest.raises(ValueError, match="structural sink"):
        struct_dag.backward_bounds(sink_slack={"u2:T3.2": 1})

    # ENTITY_SET-only incoming sink rejection for slack > 0 (while slack=0 is harmless)
    eset_edges = [
        {"from": "u1:T1.1.Vertex_cover", "to": "u2:T2.2a.entities", "scale": 1, "offset": 0}
    ]
    eset_dag = MacroDAG.from_edge_list(
        eset_edges,
        {
            "u1:T1.1": {"theory": "bipartite_vertex_cover", "vertices": ["a", "b"], "edges": [["a", "b"]], "k": 1},
            "u2:T2.2a": _t22a_sink_spec(),
        },
    )
    assert eset_dag.backward_bounds(sink_slack={"u2:T2.2a": 0}) == {}
    with pytest.raises(ValueError, match="scalar incoming edge"):
        eset_dag.backward_bounds(sink_slack={"u2:T2.2a": 1})

    # Non-passive T1.2 intermediate feeding downstream sink with slack > 0 (while slack=0 is harmless)
    t12_edges = [
        {"from": "u1:T2.2b.Antichain_size", "to": "u2:T1.2.capacity", "scale": 1, "offset": 0},
        {"from": "u2:T1.2.Min_solution_steps", "to": "u3:T2.2a.deadline", "scale": 1, "offset": 0},
    ]
    t12_dag = MacroDAG.from_edge_list(
        t12_edges,
        {
            "u1:T2.2b": _t22b_source_placeholder(),
            "u2:T1.2": _t12_spec(),
            "u3:T2.2a": _t22a_sink_spec(),
        },
    )
    assert t12_dag.backward_bounds(sink_slack={"u3:T2.2a": 0}) == {"u1:T2.2b": (5, None)}
    with pytest.raises(ValueError, match="T1.2 intermediate"):
        t12_dag.backward_bounds(sink_slack={"u3:T2.2a": 1})


# ---------------------------------------------------------------------------
# Benchmark parity & training mode calibration
# ---------------------------------------------------------------------------


def test_benchmark_mode_preserves_legacy_output_and_rejects_nonzero_curriculum(
    tmp_path: Path,
) -> None:
    """Default benchmark mode matches explicit mode='benchmark' byte-for-byte without curriculum_metadata."""
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    sat_a, unsat_a = synthesize_dag(
        str(_CONFIGS_DIR / "linear_t21_t22a.json"),
        name="bench_check",
        seed=42,
        output_dir=dir_a,
    )
    sat_b, unsat_b = synthesize_dag(
        str(_CONFIGS_DIR / "linear_t21_t22a.json"),
        name="bench_check",
        seed=42,
        output_dir=dir_b,
        mode="benchmark",
        slack=0,
        deficit=1,
    )
    assert Path(sat_a).read_text(encoding="utf-8") == Path(sat_b).read_text(encoding="utf-8")
    assert Path(unsat_a).read_text(encoding="utf-8") == Path(unsat_b).read_text(encoding="utf-8")
    sat_spec = json.loads(Path(sat_a).read_text(encoding="utf-8"))
    unsat_spec = json.loads(Path(unsat_a).read_text(encoding="utf-8"))
    assert "curriculum_metadata" not in sat_spec
    assert "curriculum_metadata" not in unsat_spec
    assert _verify_macro_dag(sat_spec, Path(sat_a)) is True
    assert _verify_macro_dag(unsat_spec, Path(unsat_a)) is True

    with pytest.raises(ValueError, match="mode='training'"):
        synthesize_dag(
            str(_CONFIGS_DIR / "linear_t21_t22a.json"),
            name="bad",
            seed=42,
            output_dir=tmp_path,
            slack=1,
        )
    with pytest.raises(ValueError, match="mode='training'"):
        synthesize_dag(
            str(_CONFIGS_DIR / "linear_t21_t22a.json"),
            name="bad",
            seed=42,
            output_dir=tmp_path,
            deficit=2,
        )
    with pytest.raises(ValueError, match="mode='training'"):
        synthesize_dag(
            str(_CONFIGS_DIR / "linear_t21_t22a.json"),
            name="bad",
            seed=42,
            output_dir=tmp_path,
            slack_range=(0, 1),
        )


def test_training_mode_linear_curriculum_metadata_and_gate4(tmp_path: Path) -> None:
    """Training mode records curriculum_metadata, realizes slack/deficit, and passes Gate 4 [nontriviality-cliff]."""
    sat_str, unsat_str = synthesize_dag(
        str(_CONFIGS_DIR / "linear_t11_t12b.json"),
        name="train_linear",
        seed=42,
        output_dir=tmp_path,
        mode="training",
        slack=1,
        deficit=1,
        check_nontriviality=True,
    )
    sat_path, unsat_path = Path(sat_str), Path(unsat_str)
    sat_spec = json.loads(sat_path.read_text(encoding="utf-8"))
    unsat_spec = json.loads(unsat_path.read_text(encoding="utf-8"))

    expected_meta = {
        "mode": "training",
        "sink_slack": {"u2:T1.2b": 1},
        "sink_deficit": {"u2:T1.2b": 1},
    }
    assert sat_spec["curriculum_metadata"] == expected_meta
    assert unsat_spec["curriculum_metadata"] == expected_meta
    CertifiedMacroDAGSpec.model_validate(sat_spec)
    CertifiedMacroDAGSpec.model_validate(unsat_spec)

    # Anti-shortcut check: u1:T1.1 has tau=4 in SAT (k=4), tau=2 in UNSAT with k == x_sat == 4!
    assert sat_spec["formal_records"]["u1:T1.1"]["tau"] == 4
    assert sat_spec["unit_specs"]["u1:T1.1"]["k"] == 4
    assert unsat_spec["formal_records"]["u1:T1.1"]["tau"] == 2
    assert unsat_spec["unit_specs"]["u1:T1.1"]["k"] == 4
    assert sat_spec["unit_specs"]["u2:T1.2b"]["budget"] == 4.0
    assert unsat_spec["unit_specs"]["u2:T1.2b"]["budget"] == 2.0

    assert _verify_macro_dag(sat_spec, sat_path, check_nontriviality=True) is True
    assert _verify_macro_dag(unsat_spec, unsat_path, check_nontriviality=True) is True


def test_training_mode_ranges_and_negative_scale_budget_consumption(
    tmp_path: Path,
) -> None:
    """--slack-range/--deficit-range and negative-scale BUDGET_CONSUMPTION calibrate properly."""
    sat_str, unsat_str = synthesize_dag(
        str(_CONFIGS_DIR / "budget_t21_t22a.json"),
        name="train_budget",
        seed=42,
        output_dir=tmp_path,
        mode="training",
        slack_range=(1, 2),
        deficit_range=(1, 2),
        check_nontriviality=True,
    )
    sat_path, unsat_path = Path(sat_str), Path(unsat_str)
    sat_spec = json.loads(sat_path.read_text(encoding="utf-8"))
    unsat_spec = json.loads(unsat_path.read_text(encoding="utf-8"))

    meta = sat_spec["curriculum_metadata"]
    assert meta["mode"] == "training"
    s_val = meta["sink_slack"]["u2:T2.2a"]
    d_val = meta["sink_deficit"]["u2:T2.2a"]
    assert 1 <= s_val <= 2
    assert 1 <= d_val <= 2

    cp_star = sat_spec["formal_records"]["u2:T2.2a"]["critical_path_length"]
    assert sat_spec["unit_specs"]["u2:T2.2a"]["deadline"] >= cp_star + s_val
    assert unsat_spec["unit_specs"]["u2:T2.2a"]["deadline"] <= cp_star - d_val
    # Negative scale: SAT hops < UNSAT hops
    assert (
        sat_spec["formal_records"]["u1:T2.1"]["longest_path_hops"]
        < unsat_spec["formal_records"]["u1:T2.1"]["longest_path_hops"]
    )
    assert _verify_macro_dag(sat_spec, sat_path, check_nontriviality=True) is True
    assert _verify_macro_dag(unsat_spec, unsat_path, check_nontriviality=True) is True


def test_scale_gt_one_unsat_stepping_unit_and_e2e(tmp_path: Path) -> None:
    """When |scale| > 1 prevents _solve_for_x from dropping below k_star, step x by -1/+1."""
    # Positive |scale| > 1: k_star=8, deficit=1, scale=2, offset=0 -> ceil(7/2)=4 -> 2*4=8 >= 8!
    # Stepping drops to x=3 (2*3 = 6 <= 7 < 8).
    assert _solve_unsat_x(8, 1, 2, 0) == 3
    # Negative |scale| > 1: k_star=7, deficit=1, scale=-2, offset=15 -> floor(-9/-2)=4 -> -2*4+15=7 >= 7!
    # Stepping raises to x=5 (-2*5+15 = 5 <= 6 < 7).
    assert _solve_unsat_x(7, 1, -2, 15) == 5
    # Deficit >= 2 with |scale| > 1: k_star=10, deficit=2, scale=3, offset=1 -> ceil(7/3)=3 -> 3*3+1=10!
    # Stepping drops to x=2 (3*2+1 = 7 <= 8 < 10).
    assert _solve_unsat_x(10, 2, 3, 1) == 2

    # End-to-end skeleton with scale=2, offset=0, k_star=8, deficit=1
    skeleton = {
        "unsat_pattern": "upstream_induced",
        "unsat_target_unit": "u2:T2.2a",
        "edges": [
            {
                "from": "u1:T2.1.Longest_path_hops",
                "to": "u2:T2.2a.deadline",
                "scale": 2,
                "offset": 0,
                "causal_primitive": "TIME_CONSUMPTION",
            }
        ],
        "units": {
            "u1:T2.1": {"synthesizer_params": {"budget": 500}},
            "u2:T2.2a": {
                "synthesizer_params": {
                    "target_n": 7,
                    "duration_range": [1, 3],
                    "target_critical_path_min": 8,
                    "target_critical_path_max": 8,
                    "budget": 500,
                }
            },
        },
    }
    skel_path = tmp_path / "scale2_skel.json"
    skel_path.write_text(json.dumps(skeleton), encoding="utf-8")
    sat_str, unsat_str = synthesize_dag(
        str(skel_path),
        name="scale2_e2e",
        seed=42,
        output_dir=tmp_path,
        mode="training",
        slack=0,
        deficit=1,
        check_nontriviality=True,
    )
    sat_spec = json.loads(Path(sat_str).read_text(encoding="utf-8"))
    unsat_spec = json.loads(Path(unsat_str).read_text(encoding="utf-8"))
    assert sat_spec["formal_records"]["u1:T2.1"]["longest_path_hops"] == 4
    assert sat_spec["unit_specs"]["u2:T2.2a"]["deadline"] == 8
    assert unsat_spec["formal_records"]["u1:T2.1"]["longest_path_hops"] == 3
    assert unsat_spec["unit_specs"]["u2:T2.2a"]["deadline"] == 6
    assert _verify_macro_dag(sat_spec, Path(sat_str), check_nontriviality=True) is True
    assert _verify_macro_dag(unsat_spec, Path(unsat_str), check_nontriviality=True) is True


def test_t12_odd_parity_alignment_positive_and_negative_scales(tmp_path: Path) -> None:
    """T1.2 source aligns even targets to valid odd integers >= 3 for both scales."""
    # Unit-level odd-parity checks for scale > 0 and scale < 0
    assert _align_pair_exclusion_sat_target("u1:T1.2", 1, 6) == 7
    assert _align_pair_exclusion_sat_target("u1:T1.2", -1, 6) == 5
    with pytest.raises(ValueError, match="< 5"):
        _align_pair_exclusion_sat_target("u1:T1.2", 1, 2)

    # UNSAT odd-parity bump:
    # scale > 0, k_star=7, deficit=1 -> k_unsat=6 (even) -> bumped down to 5
    pos_skel = {
        "unsat_pattern": "upstream_induced",
        "unsat_target_unit": "u2:T2.2a",
        "edges": [
            {
                "from": "u1:T1.2.Min_solution_steps",
                "to": "u2:T2.2a.deadline",
                "scale": 1,
                "offset": 0,
            }
        ],
        "units": {
            "u1:T1.2": {"synthesizer_params": {"target_tau": 2, "n_objects": 7, "budget": 500}},
            "u2:T2.2a": {
                "synthesizer_params": {
                    "target_n": 6,
                    "duration_range": [1, 2],
                    "target_critical_path_min": 6,
                    "target_critical_path_max": 6,
                    "budget": 500,
                }
            },
        },
    }
    # scale < 0, k_star=7, deficit=2 -> k_unsat=5 -> _solve_for_x(5, -1, 13)=8 (even) -> bumped up to 9
    neg_skel = {
        "unsat_pattern": "upstream_induced",
        "unsat_target_unit": "u2:T2.2a",
        "edges": [
            {
                "from": "u1:T1.2.Min_solution_steps",
                "to": "u2:T2.2a.deadline",
                "scale": -1,
                "offset": 13,
            }
        ],
        "units": {
            "u1:T1.2": {"synthesizer_params": {"target_tau": 2, "n_objects": 7, "budget": 500}},
            "u2:T2.2a": {
                "synthesizer_params": {
                    "target_n": 6,
                    "duration_range": [1, 2],
                    "target_critical_path_min": 7,
                    "target_critical_path_max": 7,
                    "budget": 500,
                }
            },
        },
    }
    assert (
        _compute_unsat_source_target(
            neg_skel, "u1:T1.2", "pair_exclusion", 5, "u2:T2.2a", {"u2:T2.2a": 7}, {"u2:T2.2a": 2}
        )
        == 9
    )

    # Integration: pos_skel has k_star=6 (even) -> SAT L_min=7 (odd), UNSAT k_unsat=5 -> L_min=5 (odd)
    pos_path = tmp_path / "t12_pos.json"
    pos_path.write_text(json.dumps(pos_skel), encoding="utf-8")
    sat_pos, unsat_pos = synthesize_dag(
        str(pos_path),
        name="t12_pos",
        seed=42,
        output_dir=tmp_path,
        mode="training",
        slack=0,
        deficit=1,
        check_nontriviality=False,
    )
    sat_pos_spec = json.loads(Path(sat_pos).read_text(encoding="utf-8"))
    unsat_pos_spec = json.loads(Path(unsat_pos).read_text(encoding="utf-8"))
    assert sat_pos_spec["formal_records"]["u1:T1.2"]["L_min"] == 7
    assert unsat_pos_spec["formal_records"]["u1:T1.2"]["L_min"] == 5
    assert _verify_macro_dag(sat_pos_spec, Path(sat_pos)) is True
    assert _verify_macro_dag(unsat_pos_spec, Path(unsat_pos)) is True

    # Integration: neg_skel has k_star=7, offset=13 -> _solve_for_x=6 (even) -> bumped down to SAT L_min=5 (odd)!
    neg_path = tmp_path / "t12_neg.json"
    neg_path.write_text(json.dumps(neg_skel), encoding="utf-8")
    sat_neg, unsat_neg = synthesize_dag(
        str(neg_path),
        name="t12_neg",
        seed=42,
        output_dir=tmp_path,
        mode="training",
        slack=0,
        deficit=1,
        check_nontriviality=False,
    )
    sat_neg_spec = json.loads(Path(sat_neg).read_text(encoding="utf-8"))
    unsat_neg_spec = json.loads(Path(unsat_neg).read_text(encoding="utf-8"))
    assert sat_neg_spec["formal_records"]["u1:T1.2"]["L_min"] == 5
    assert unsat_neg_spec["formal_records"]["u1:T1.2"]["L_min"] == 7
    assert _verify_macro_dag(sat_neg_spec, Path(sat_neg)) is True
    assert _verify_macro_dag(unsat_neg_spec, Path(unsat_neg)) is True


def test_training_rejects_non_passive_t12_intermediate_both_synth_and_fixed(
    tmp_path: Path,
) -> None:
    """Positive training slack rejects T1.2 intermediate (synthesized or fixed_spec)."""
    synth_skel: dict[str, Any] = {
        "edges": [
            {"from": "u1:T2.2b.Antichain_size", "to": "u2:T1.2.capacity", "scale": 1, "offset": 0},
            {"from": "u2:T1.2.Min_solution_steps", "to": "u3:T2.2a.deadline", "scale": 1, "offset": 0},
        ],
        "units": {
            "u1:T2.2b": {"synthesizer_params": {}},
            "u2:T1.2": {"synthesizer_params": {"target_tau": 2, "n_objects": 7}},
            "u3:T2.2a": {
                "synthesizer_params": {
                    "target_n": 6,
                    "duration_range": [1, 2],
                    "target_critical_path_min": 5,
                    "target_critical_path_max": 5,
                    "budget": 500,
                }
            },
        },
    }
    p1 = tmp_path / "t12_mid_synth.json"
    p1.write_text(json.dumps(synth_skel), encoding="utf-8")
    with pytest.raises(ValueError, match="T1.2 intermediate"):
        synthesize_dag(str(p1), name="mid1", seed=42, output_dir=tmp_path, mode="training", slack=1)

    fixed_skel = copy.deepcopy(synth_skel)
    fixed_skel["units"]["u2:T1.2"] = {
        "fixed_spec": _t12_spec(capacity=2),
        "fixed_spec_unsat": _t12_spec(capacity=1),
    }
    p2 = tmp_path / "t12_mid_fixed.json"
    p2.write_text(json.dumps(fixed_skel), encoding="utf-8")
    with pytest.raises(ValueError, match="T1.2 intermediate"):
        synthesize_dag(str(p2), name="mid2", seed=42, output_dir=tmp_path, mode="training", slack=1)


def test_fanout_tc4_sibling_safety_and_fixed_source_checks(tmp_path: Path) -> None:
    """Reject incompatible fan-out sibling deficits; accept safe fan-out under Gate 4 [nontriviality-cliff]."""
    # Sibling collision: u1:T1.1 -> u2:T1.2b (target, k*=3, deficit=2 => x_unsat=1 feasible for T1.1)
    # and u1:T1.1 -> u3:T2.2b (sibling, k*=2 => y_u3=1 < 2!).
    sibling_skel = {
        "unsat_pattern": "upstream_induced",
        "unsat_target_unit": "u2:T1.2b",
        "edges": [
            {"from": "u1:T1.1.Vertex_cover_size", "to": "u2:T1.2b.budget", "scale": 1, "offset": 0},
            {"from": "u1:T1.1.Vertex_cover_size", "to": "u3:T2.2b.workers", "scale": 1, "offset": 0},
        ],
        "units": {
            "u1:T1.1": {"synthesizer_params": {}},
            "u2:T1.2b": {"synthesizer_params": {"target_cut_weight": 3.0}},
            "u3:T2.2b": {"synthesizer_params": {"n": 2, "target_antichain_size": 2}},
        },
    }
    sib_path = tmp_path / "fanout_sibling_collision.json"
    sib_path.write_text(json.dumps(sibling_skel), encoding="utf-8")
    with pytest.raises(ValueError, match="TC4 fan-out sibling safety"):
        synthesize_dag(
            str(sib_path),
            name="fanout_bad",
            seed=42,
            output_dir=tmp_path,
            mode="training",
            slack=0,
            deficit=2,
        )

    fanout_cfg = str(_CONFIGS_DIR / "fan_out_t22b_t11_t12b.json")
    sat_str, unsat_str = synthesize_dag(
        fanout_cfg,
        name="fanout_ok",
        seed=42,
        output_dir=tmp_path,
        mode="training",
        slack=0,
        deficit=1,
        check_nontriviality=True,
    )
    sat_spec = json.loads(Path(sat_str).read_text(encoding="utf-8"))
    unsat_spec = json.loads(Path(unsat_str).read_text(encoding="utf-8"))
    assert _verify_macro_dag(sat_spec, Path(sat_str), check_nontriviality=True) is True
    assert _verify_macro_dag(unsat_spec, Path(unsat_str), check_nontriviality=True) is True

    # Fixed-spec source cannot satisfy arbitrary positive training slack
    with pytest.raises(ValueError, match="Training slack"):
        synthesize_dag(
            str(_CONFIGS_DIR / "linear_t31_t11.json"),
            name="fixed_fail",
            seed=42,
            output_dir=tmp_path,
            mode="training",
            slack=2,
        )


def test_sink_local_training_mode_multi_deficit_and_gate4(tmp_path: Path) -> None:
    """sink_local UNSAT raises target sink threshold to y_inj + deficit and passes Gate 4 [nontriviality-cliff]."""
    skel = {
        "unsat_pattern": "sink_local",
        "unsat_target_unit": "u2:T2.2a",
        "edges": [
            {"from": "u1:T2.1.Longest_path_hops", "to": "u2:T2.2a.deadline", "scale": 1, "offset": 0}
        ],
        "units": {
            "u1:T2.1": {"synthesizer_params": {"budget": 500}},
            "u2:T2.2a": {
                "synthesizer_params": {
                    "target_n": 6,
                    "duration_range": [1, 2],
                    "target_critical_path_min": 4,
                    "target_critical_path_max": 4,
                    "budget": 500,
                }
            },
        },
    }
    skel_path = tmp_path / "sink_local_skel.json"
    skel_path.write_text(json.dumps(skel), encoding="utf-8")
    sat_str, unsat_str = synthesize_dag(
        str(skel_path),
        name="sink_local_train",
        seed=42,
        output_dir=tmp_path,
        mode="training",
        slack=1,
        deficit=2,
        check_nontriviality=True,
    )
    sat_spec = json.loads(Path(sat_str).read_text(encoding="utf-8"))
    unsat_spec = json.loads(Path(unsat_str).read_text(encoding="utf-8"))
    y_inj = sat_spec["unit_specs"]["u2:T2.2a"]["deadline"]
    assert y_inj == 5
    assert unsat_spec["formal_records"]["u2:T2.2a"]["critical_path_length"] == y_inj + 2
    assert unsat_spec["unit_specs"]["u2:T2.2a"]["deadline"] == y_inj
    th = load_theory("critical_path_scheduling")
    assert y_inj >= th.trivial_unsat_bound(unsat_spec["unit_specs"]["u2:T2.2a"])
    assert _verify_macro_dag(sat_spec, Path(sat_str), check_nontriviality=True) is True
    assert _verify_macro_dag(unsat_spec, Path(unsat_str), check_nontriviality=True) is True


def test_synthesize_dag_cli_training_mode_smoke(tmp_path: Path) -> None:
    """CLI flags --mode training --slack --deficit --output-dir --check-nontriviality succeed."""
    proc = subprocess.run(
        [
            sys.executable,
            str(_SYNTH_SCRIPT),
            str(_CONFIGS_DIR / "linear_t21_t22a.json"),
            "--name",
            "cli_train",
            "--seed",
            "42",
            "--mode",
            "training",
            "--slack",
            "1",
            "--deficit",
            "2",
            "--output-dir",
            str(tmp_path),
            "--check-nontriviality",
        ],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    sat_path = Path(payload["sat"])
    unsat_path = Path(payload["unsat"])
    assert sat_path.parent == tmp_path
    assert unsat_path.parent == tmp_path
    sat_spec = json.loads(sat_path.read_text(encoding="utf-8"))
    unsat_spec = json.loads(unsat_path.read_text(encoding="utf-8"))
    assert sat_spec["curriculum_metadata"]["sink_slack"] == {"u2:T2.2a": 1}
    assert unsat_spec["curriculum_metadata"]["sink_deficit"] == {"u2:T2.2a": 2}
    assert _verify_macro_dag(sat_spec, sat_path, check_nontriviality=True) is True
    assert _verify_macro_dag(unsat_spec, unsat_path, check_nontriviality=True) is True


def test_multihop_solve_upstream_x_and_sign_inversion_paths() -> None:
    """_solve_upstream_x and _compute_unsat_source_target preserve UNSAT across multi-hop sign changes."""
    # Direct _solve_upstream_x: want_upper=True steps down for scale>0, up for scale<0
    assert _solve_upstream_x(5, 2, 0, want_upper=True) == (2, True)
    assert _solve_upstream_x(5, -2, 10, want_upper=True) == (3, False)
    assert _solve_upstream_x(5, 2, 0, want_upper=False) == (3, False)
    assert _solve_upstream_x(5, -2, 10, want_upper=False) == (2, True)

    # 3-hop same-sign (+2 -> +1): k_star=8, deficit=1 -> req_u2=7 -> u1 <= 3 (2*3 <= 7)
    same_sign_skel = {
        "unsat_pattern": "upstream_induced",
        "unsat_target_unit": "u3:T2.2a",
        "edges": [
            {"from": "u1:T1.2.Min_solution_steps", "to": "u2:T2.2a.deadline", "scale": 2, "offset": 0},
            {"from": "u2:T2.2a.Critical_path_length", "to": "u3:T2.2a.deadline", "scale": 1, "offset": 0},
        ],
    }
    assert (
        _compute_unsat_source_target(
            same_sign_skel, "u1:T1.2", "pair_exclusion", 5, "u3:T2.2a", {"u3:T2.2a": 8}, {"u3:T2.2a": 1}
        )
        == 3
    )

    # Sign-inverting path (+2 -> -1, offset=15): k_star=7, deficit=1 -> u2 >= 8 -> u1 >= 4 (even -> bumped UP to 5!)
    inv_skel = {
        "unsat_pattern": "upstream_induced",
        "unsat_target_unit": "u3:T2.2a",
        "edges": [
            {"from": "u1:T1.2.Min_solution_steps", "to": "u2:T2.2a.deadline", "scale": 2, "offset": 0},
            {"from": "u2:T2.2a.Critical_path_length", "to": "u3:T2.2a.deadline", "scale": -1, "offset": 15},
        ],
    }
    assert (
        _compute_unsat_source_target(
            inv_skel, "u1:T1.2", "pair_exclusion", 3, "u3:T2.2a", {"u3:T2.2a": 7}, {"u3:T2.2a": 1}
        )
        == 5
    )

    # Positive scale=1 UNSAT odd-parity bump down: k_star=7, deficit=1 -> k_unsat=6 (even) -> bumped down to 5!
    pos_odd_skel = {
        "unsat_pattern": "upstream_induced",
        "unsat_target_unit": "u2:T2.2a",
        "edges": [
            {"from": "u1:T1.2.Min_solution_steps", "to": "u2:T2.2a.deadline", "scale": 1, "offset": 0},
        ],
    }
    assert (
        _compute_unsat_source_target(
            pos_odd_skel, "u1:T1.2", "pair_exclusion", 7, "u2:T2.2a", {"u2:T2.2a": 7}, {"u2:T2.2a": 1}
        )
        == 5
    )


def test_anti_shortcut_bounds_for_t22b_t12b_and_t22a_with_slack(tmp_path: Path) -> None:
    """UNSAT source keeps spec[bound] == x_sat (distinct from x_star and x_unsat) across scalar theories."""
    # T2.2b source (workers == x_sat == 6, while Antichain_size_unsat=4 and x_star=5)
    t22b_skel = {
        "unsat_pattern": "upstream_induced",
        "unsat_target_unit": "u2:T1.2b",
        "edges": [
            {"from": "u1:T2.2b.Antichain_size", "to": "u2:T1.2b.budget", "scale": 1, "offset": 0},
        ],
        "units": {
            "u1:T2.2b": {"synthesizer_params": {}},
            "u2:T1.2b": {"synthesizer_params": {"target_cut_weight": 5.0}},
        },
    }
    p_t22b = tmp_path / "t22b_src.json"
    p_t22b.write_text(json.dumps(t22b_skel), encoding="utf-8")
    sat_w, unsat_w = synthesize_dag(
        str(p_t22b),
        name="anti_t22b",
        seed=42,
        output_dir=tmp_path,
        mode="training",
        slack=1,
        deficit=1,
        check_nontriviality=True,
    )
    unsat_w_spec = json.loads(Path(unsat_w).read_text(encoding="utf-8"))
    assert unsat_w_spec["formal_records"]["u1:T2.2b"]["Antichain_size"] == 4
    assert unsat_w_spec["unit_specs"]["u1:T2.2b"]["workers"] == 6
    assert _verify_macro_dag(unsat_w_spec, Path(unsat_w), check_nontriviality=True) is True
    assert Path(sat_w).exists()

    # T1.2b source (budget == float(x_sat) == 4.0, while cut_weight_unsat=2.0, passing Gate 4a [sat-upper-cliff])
    t12b_skel = {
        "edges": [
            {"from": "u1:T1.2b.Cut_weight", "to": "u2:T1.2b.budget", "scale": 1, "offset": 0},
        ],
    }
    unsat_t12b_unit, _ = _synthesize_unsat_source_unit(
        skeleton=t12b_skel,
        unit_id="u1:T1.2b",
        theory="weighted_exclusion",
        x_sat=4,
        x_unsat=2,
        sat_source_spec={},
        params={},
        next_seed=lambda: 42,
        check_nontriviality=True,
    )
    assert unsat_t12b_unit["cut_weight"] == 2.0
    assert unsat_t12b_unit["budget"] == 4.0
    assert unsat_t12b_unit["budget"] < load_theory("weighted_exclusion").trivial_sat_bound(
        unsat_t12b_unit
    )

    # T2.2a source (deadline == x_sat == 5, while CP_unsat=3)
    t22a_skel = {
        "unsat_pattern": "upstream_induced",
        "unsat_target_unit": "u2:T2.2a",
        "edges": [
            {"from": "u1:T2.2a.Critical_path_length", "to": "u2:T2.2a.deadline", "scale": 1, "offset": 0},
        ],
        "units": {
            "u1:T2.2a": {"synthesizer_params": {"target_n": 6, "duration_range": [1, 2], "budget": 500}},
            "u2:T2.2a": {
                "synthesizer_params": {
                    "target_n": 6,
                    "duration_range": [1, 2],
                    "target_critical_path_min": 4,
                    "target_critical_path_max": 4,
                    "budget": 500,
                }
            },
        },
    }
    p_t22a = tmp_path / "t22a_src.json"
    p_t22a.write_text(json.dumps(t22a_skel), encoding="utf-8")
    _, unsat_d = synthesize_dag(
        str(p_t22a),
        name="anti_t22a",
        seed=42,
        output_dir=tmp_path,
        mode="training",
        slack=1,
        deficit=1,
        check_nontriviality=True,
    )
    unsat_d_spec = json.loads(Path(unsat_d).read_text(encoding="utf-8"))
    assert unsat_d_spec["formal_records"]["u1:T2.2a"]["critical_path_length"] == 3
    assert unsat_d_spec["unit_specs"]["u1:T2.2a"]["deadline"] == 5
    assert _verify_macro_dag(unsat_d_spec, Path(unsat_d), check_nontriviality=True) is True


def test_synthesize_dag_api_and_cli_validation_error_paths(tmp_path: Path) -> None:
    """Validate _parse_int_range, invalid mode/ranges/types, and CLI --slack-range/--deficit-range."""
    for bad in ("1", "1,2,3", ",2", "1,", "a,b", "3,1"):
        with pytest.raises(ValueError):
            _parse_int_range(bad, "--slack-range")
    assert _parse_int_range("1,3", "--slack-range") == (1, 3)

    cfg = str(_CONFIGS_DIR / "linear_t21_t22a.json")
    with pytest.raises(ValueError, match="mode"):
        synthesize_dag(cfg, "bad", seed=42, output_dir=tmp_path, mode="invalid")
    with pytest.raises(ValueError, match="mutually exclusive"):
        synthesize_dag(cfg, "bad", seed=42, output_dir=tmp_path, mode="training", slack=1, slack_range=(0, 1))
    with pytest.raises(ValueError, match="mutually exclusive"):
        synthesize_dag(cfg, "bad", seed=42, output_dir=tmp_path, mode="training", deficit=1, deficit_range=(1, 2))
    with pytest.raises(ValueError, match=">= 0"):
        synthesize_dag(cfg, "bad", seed=42, output_dir=tmp_path, mode="training", slack=-1)
    with pytest.raises(ValueError, match=">= 1"):
        synthesize_dag(cfg, "bad", seed=42, output_dir=tmp_path, mode="training", deficit=0)
    with pytest.raises(TypeError, match="int or None"):
        synthesize_dag(cfg, "bad", seed=42, output_dir=tmp_path, mode="training", slack=True)
    with pytest.raises(TypeError, match="bool"):
        synthesize_dag(cfg, "bad", seed=42, output_dir=tmp_path, check_nontriviality="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="output_dir"):
        synthesize_dag(cfg, "bad", seed=42, output_dir="")

    # CLI --slack-range and --deficit-range happy path + bad range exit code
    proc_ok = subprocess.run(
        [
            sys.executable,
            str(_SYNTH_SCRIPT),
            cfg,
            "--name",
            "cli_ranges",
            "--seed",
            "42",
            "--mode",
            "training",
            "--slack-range",
            "1,2",
            "--deficit-range",
            "1,2",
            "--output-dir",
            str(tmp_path),
            "--check-nontriviality",
        ],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ok.returncode == 0, proc_ok.stderr

    proc_bad = subprocess.run(
        [sys.executable, str(_SYNTH_SCRIPT), cfg, "--mode", "training", "--slack-range", "3,1"],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bad.returncode != 0


def test_non_fixed_t12_intermediate_rejected_in_skeleton_validation() -> None:
    """Issue #26: non-fixed_spec T1.2 intermediates and malformed configs fail cleanly."""
    base_skeleton: dict[str, Any] = {
        "edges": [
            {"from": "u1:T2.2b.Antichain_size", "to": "u2:T1.2.capacity", "scale": 1, "offset": 0},
            {"from": "u2:T1.2.Min_solution_steps", "to": "u3:T2.2a.deadline", "scale": 1, "offset": 0},
        ],
        "units": {
            "u1:T2.2b": {"synthesizer_params": {}},
            "u2:T1.2": {"synthesizer_params": {"target_tau": 2, "n_objects": 7}},
            "u3:T2.2a": {
                "synthesizer_params": {
                    "target_n": 6,
                    "duration_range": [1, 2],
                    "target_critical_path_min": 5,
                    "target_critical_path_max": 5,
                    "budget": 500,
                }
            },
        },
    }
    for t12_cfg in (
        {"synthesizer_params": {"target_tau": 2, "n_objects": 7}},
        {"synthesizer_params": {}},
        {"fixed_spec": None, "fixed_spec_unsat": None},
    ):
        skeleton = copy.deepcopy(base_skeleton)
        skeleton["units"]["u2:T1.2"] = t12_cfg
        with pytest.raises(ValueError, match="non-passive T1.2 intermediate") as exc_info:
            _validate_skeleton(skeleton)
        msg = str(exc_info.value)
        assert "pair_exclusion" in msg
        assert "Min_solution_steps" in msg
        assert "weighted_exclusion" not in msg

    # Non-dict unit_cfg must raise ValueError cleanly (never TypeError).
    for bad_cfg in (None, "not-a-dict", ["bad"]):
        bad_mid = copy.deepcopy(base_skeleton)
        bad_mid["units"]["u2:T1.2"] = bad_cfg
        with pytest.raises(ValueError, match="must be a dict"):
            _validate_skeleton(bad_mid)
        with pytest.raises(ValueError, match="must be a dict"):
            _validate_skeleton_units({"u1:T2.2b": bad_cfg})

    # Valid dict fixed_spec without fixed_spec_unsat falls through to _validate_skeleton_units.
    missing_unsat = copy.deepcopy(base_skeleton)
    missing_unsat["units"]["u2:T1.2"] = {"fixed_spec": _t12_spec(capacity=1)}
    with pytest.raises(ValueError, match="fixed_spec_unsat"):
        _validate_skeleton(missing_unsat)

    # Non-dict fixed_spec / fixed_spec_unsat values raise ValueError in _validate_skeleton_units.
    none_unsat = copy.deepcopy(base_skeleton)
    none_unsat["units"]["u2:T1.2"] = {
        "fixed_spec": _t12_spec(capacity=1),
        "fixed_spec_unsat": None,
    }
    with pytest.raises(ValueError, match="'fixed_spec_unsat' must be a dict"):
        _validate_skeleton(none_unsat)

    none_src_fixed = copy.deepcopy(base_skeleton)
    none_src_fixed["units"]["u1:T2.2b"] = {
        "fixed_spec": None,
        "fixed_spec_unsat": None,
    }
    none_src_fixed["units"]["u2:T1.2"] = {
        "fixed_spec": _t12_spec(capacity=1),
        "fixed_spec_unsat": _t12_spec(capacity=1),
    }
    with pytest.raises(ValueError, match="'fixed_spec' must be a dict"):
        _validate_skeleton(none_src_fixed)

    with pytest.raises(NotImplementedError, match="pair_exclusion") as cal_exc:
        _calibrate_intermediate_params("u2:T1.2", "pair_exclusion", 5, {})
    assert "weighted_exclusion" not in str(cal_exc.value)


def _fixed_t12_intermediate_skeleton(
    unsat_pattern: str = "upstream_induced",
) -> dict[str, Any]:
    """Build a valid skeleton with a fixed_spec T1.2 intermediate."""
    return {
        "unsat_pattern": unsat_pattern,
        "unsat_target_unit": "u3:T2.2a",
        "edges": [
            {"from": "u1:T1.1.Vertex_cover_size", "to": "u2:T1.2.capacity", "scale": 1, "offset": 0},
            {"from": "u2:T1.2.Min_solution_steps", "to": "u3:T2.2a.deadline", "scale": 1, "offset": 0},
        ],
        "units": {
            "u1:T1.1": {
                "fixed_spec": {
                    "theory": "bipartite_vertex_cover",
                    "vertices": ["L1", "R1"],
                    "edges": [["L1", "R1"]],
                    "k": 1,
                },
                "fixed_spec_unsat": {
                    "theory": "bipartite_vertex_cover",
                    "vertices": ["L1", "L2", "R1", "R2"],
                    "edges": [["L1", "R1"], ["L2", "R2"]],
                    "k": 2,
                },
            },
            "u2:T1.2": {
                "fixed_spec": _t12_spec(capacity=1),
                "fixed_spec_unsat": _t12_spec(capacity=1),
            },
            "u3:T2.2a": {
                "synthesizer_params": {
                    "target_n": 6,
                    "duration_range": [1, 2],
                    "target_critical_path_min": 5,
                    "target_critical_path_max": 5,
                    "budget": 500,
                }
            },
        },
    }


@pytest.mark.parametrize(
    ("mode", "slack", "unsat_pattern", "expected_unsat_l_min"),
    [
        ("benchmark", None, "upstream_induced", 3),
        ("training", 0, "upstream_induced", 3),
        ("training", 0, "sink_local", 7),
    ],
)
def test_fixed_t12_intermediate_synthesizes_under_zero_slack(
    tmp_path: Path,
    mode: str,
    slack: int | None,
    unsat_pattern: str,
    expected_unsat_l_min: int,
) -> None:
    """Issue #26: fixed_spec T1.2 intermediates synthesize under slack=0 and reject slack>0."""
    skeleton = _fixed_t12_intermediate_skeleton(unsat_pattern=unsat_pattern)
    _validate_skeleton(skeleton)
    skel_path = tmp_path / f"fixed_t12_mid_{mode}_{unsat_pattern}.json"
    skel_path.write_text(json.dumps(skeleton), encoding="utf-8")

    sat_path_str, unsat_path_str = synthesize_dag(
        str(skel_path),
        name=f"fixed_t12_{mode}_{unsat_pattern}",
        seed=42,
        output_dir=tmp_path,
        mode=mode,
        slack=slack,
    )
    sat_path = Path(sat_path_str)
    unsat_path = Path(unsat_path_str)
    sat_doc = json.loads(sat_path.read_text(encoding="utf-8"))
    unsat_doc = json.loads(unsat_path.read_text(encoding="utf-8"))

    CertifiedMacroDAGSpec.model_validate(sat_doc)
    CertifiedMacroDAGSpec.model_validate(unsat_doc)
    assert sat_doc["formal_records"]["u2:T1.2"]["L_min"] == 7
    assert unsat_doc["formal_records"]["u2:T1.2"]["L_min"] == expected_unsat_l_min
    assert _verify_macro_dag(sat_doc, sat_path) is True
    assert _verify_macro_dag(unsat_doc, unsat_path) is True

    # Positive training slack must still be rejected on the same valid fixed_spec skeleton.
    with pytest.raises(ValueError, match="non-passive T1.2 intermediate"):
        synthesize_dag(
            str(skel_path),
            name=f"fixed_t12_pos_slack_{unsat_pattern}",
            seed=42,
            output_dir=tmp_path,
            mode="training",
            slack=1,
        )
