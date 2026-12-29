"""
Tests for dynamic binary_clause_logic and temporal_clause_logic synthesis in synthesize_dag.

Covers:
  1. Skeleton validation for dynamic binary_clause_logic and temporal_clause_logic units
     (rejecting incoming edges, outgoing-edge unsat_target_unit, and invalid/bool params).
  2. Backward target calibration and UNSAT source feasibility checks.
  3. End-to-end synthesize_dag and CLI synthesize-dag without fixed_spec/fixed_spec_unsat
     across upstream_induced (positive and negative scale), sink_local, mixed-sign fan-out,
     training mode with check_nontriviality=True, and standalone unsat_target_unit twins.
  4. Independent MacroDAG.run(), CertifiedMacroDAGSpec, TC4 [single-unsat-core] isolation,
     and verifiers.rlvr_reward oracle grading on synthesized SAT and UNSAT twins.
  5. Backwards-compatible fixed_spec/fixed_spec_unsat override precedence.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from scripts.eval.run_receiver_pilot import load_eval_item
from scripts.macro_dag.synthesize_dag import (
    _calibrate_source_params,
    _select_active_unsat_sources,
    _unit_sat_map,
    _validate_skeleton,
    _validate_unsat_source_feasibility,
    _verify_unsat_core_isolation,
    synthesize_dag,
)
from theories.base import load_theory
from theories.macro_dag import MacroDAG
from theories.macro_dag_certified import CertifiedMacroDAGSpec
from verifiers.gates import run_gates
from verifiers.rlvr_reward import build_oracle_response, score_completion

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_skeleton(tmp_path: Path, name: str, skeleton: dict[str, Any]) -> Path:
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(skeleton, indent=2), encoding="utf-8")
    return path


def _assert_certified_and_oracle_graded(
    sat_path: Path,
    unsat_path: Path,
    *,
    expected_unsat_units: set[str],
    require_unsat_cert: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    sat_doc = json.loads(sat_path.read_text(encoding="utf-8"))
    unsat_doc = json.loads(unsat_path.read_text(encoding="utf-8"))

    CertifiedMacroDAGSpec.model_validate(sat_doc)
    CertifiedMacroDAGSpec.model_validate(unsat_doc)

    assert sat_doc["sat"] is True
    assert unsat_doc["sat"] is False

    # Independent replay via MacroDAG.run()
    sat_replay = MacroDAG.from_edge_list(sat_doc["edges"], sat_doc["unit_specs"]).run()
    sat_replay_map = _unit_sat_map(sat_replay)
    assert all(sat_replay_map.values()), f"SAT replay failed: {sat_replay_map}"

    unsat_replay = MacroDAG.from_edge_list(
        unsat_doc["edges"], unsat_doc["unit_specs"]
    ).run()
    unsat_replay_map = _unit_sat_map(unsat_replay)
    actual_unsat = {uid for uid, ok in unsat_replay_map.items() if not ok}
    assert actual_unsat == expected_unsat_units

    # Zero-LLM RLVR oracle grading on both twins
    for spec_path, is_sat in ((sat_path, True), (unsat_path, False)):
        item = load_eval_item(spec_path, level=0)
        assert item.expected_sat is is_sat
        response = build_oracle_response(item, require_unsat_cert=require_unsat_cert)
        reward = score_completion(
            item, response, require_unsat_cert=require_unsat_cert
        )
        assert reward.passed is True, (
            f"Oracle grading failed on {spec_path.name}: {reward.reason}"
        )
        assert reward.reward == 1.0

    return sat_doc, unsat_doc


# ---------------------------------------------------------------------------
# Skeleton validation and calibration unit tests
# ---------------------------------------------------------------------------


def test_validate_skeleton_accepts_dynamic_clause_logic_sources() -> None:
    binary_skeleton = {
        "edges": [
            {
                "from": "u1:T3.1.True_count",
                "to": "u2:T1.1.k",
                "scale": 1,
                "offset": 0,
                "causal_primitive": "POPULATION_CAPACITY",
            }
        ],
        "units": {
            "u1:T3.1": {"synthesizer_params": {}},
            "u2:T1.1": {"synthesizer_params": {"target_tau": 3}},
        },
    }
    temporal_skeleton = {
        "edges": [
            {
                "from": "u1:T3.2.True_count",
                "to": "u2:T1.1.k",
                "scale": 1,
                "offset": 0,
                "causal_primitive": "POPULATION_CAPACITY",
            }
        ],
        "units": {
            "u1:T3.2": {"synthesizer_params": {"n": 3, "horizon": 1}},
            "u2:T1.1": {"synthesizer_params": {"target_tau": 3}},
        },
    }
    _validate_skeleton(binary_skeleton)
    _validate_skeleton(temporal_skeleton)


@pytest.mark.parametrize(
    ("target_slug", "target_unit"),
    [
        ("u2:T3.1.propositions", "u2:T3.1"),
        ("u2:T3.2.horizon", "u2:T3.2"),
    ],
)
def test_validate_skeleton_rejects_incoming_edges_into_clause_logic(
    target_slug: str,
    target_unit: str,
) -> None:
    from_slug = (
        "u1:T1.1.Vertex_cover"
        if target_slug.endswith("propositions")
        else "u1:T1.1.Vertex_cover_size"
    )
    skeleton = {
        "edges": [
            {
                "from": from_slug,
                "to": target_slug,
                "scale": 1,
                "offset": 0,
                "causal_primitive": "POPULATION_CAPACITY",
            }
        ],
        "units": {
            "u1:T1.1": {"synthesizer_params": {"target_tau": 2}},
            target_unit: {"synthesizer_params": {}},
        },
    }
    with pytest.raises(ValueError, match="cannot receive incoming edges"):
        _validate_skeleton(skeleton)


@pytest.mark.parametrize("source_unit", ["u1:T3.1", "u1:T3.2"])
def test_validate_skeleton_rejects_clause_logic_unsat_target_with_outgoing_edges(
    source_unit: str,
) -> None:
    skeleton = {
        "unsat_target_unit": source_unit,
        "edges": [
            {
                "from": f"{source_unit}.True_count",
                "to": "u2:T1.1.k",
                "scale": 1,
                "offset": 0,
                "causal_primitive": "POPULATION_CAPACITY",
            }
        ],
        "units": {
            source_unit: {"synthesizer_params": {}},
            "u2:T1.1": {"synthesizer_params": {"target_tau": 3}},
        },
    }
    with pytest.raises(ValueError, match="has outgoing edges"):
        _validate_skeleton(skeleton)


def test_calibrate_source_params_clause_logic_bounds_and_errors() -> None:
    pos_skeleton = {
        "edges": [
            {
                "from": "u1:T3.1.True_count",
                "to": "u2:T1.1.k",
                "scale": 1,
                "offset": 0,
                "causal_primitive": "POPULATION_CAPACITY",
            }
        ],
        "units": {
            "u1:T3.1": {"synthesizer_params": {"n": 4}},
            "u2:T1.1": {"synthesizer_params": {"target_tau": 3}},
        },
    }
    calibrated = _calibrate_source_params(
        pos_skeleton,
        "u1:T3.1",
        "binary_clause_logic",
        3,
        {"n": 4},
        bound_interval=(2, 4),
    )
    assert calibrated == {"n": 4, "target_true_count": 3}

    # Positive scale upstream_induced requires x_star >= 1 for binary_clause_logic
    with pytest.raises(ValueError, match="x_star=0 < 1"):
        _calibrate_source_params(
            pos_skeleton, "u1:T3.1", "binary_clause_logic", 0, {"n": 4}
        )

    # Configured n too small or bool
    with pytest.raises(ValueError, match="exceeds configured n=3"):
        _calibrate_source_params(
            pos_skeleton, "u1:T3.1", "binary_clause_logic", 4, {"n": 3}
        )
    with pytest.raises(ValueError, match="n must be an integer >= 2"):
        _calibrate_source_params(
            pos_skeleton, "u1:T3.1", "binary_clause_logic", 2, {"n": True}
        )

    # Bound interval violation
    with pytest.raises(ValueError, match="violates upper bound"):
        _calibrate_source_params(
            pos_skeleton,
            "u1:T3.1",
            "binary_clause_logic",
            4,
            {"n": 4},
            bound_interval=(1, 3),
        )

    # sink_local allows x_star == 0 for binary_clause_logic and x_star == 1 for temporal_clause_logic
    sink_local_binary = {**pos_skeleton, "unsat_pattern": "sink_local"}
    assert _calibrate_source_params(
        sink_local_binary, "u1:T3.1", "binary_clause_logic", 0, {"n": 3}
    ) == {"n": 3, "target_true_count": 0}

    temporal_skeleton = {
        "edges": [
            {
                "from": "u1:T3.2.True_count",
                "to": "u2:T1.1.k",
                "scale": 1,
                "offset": 0,
                "causal_primitive": "POPULATION_CAPACITY",
            }
        ],
        "units": {
            "u1:T3.2": {"synthesizer_params": {}},
            "u2:T1.1": {"synthesizer_params": {"target_tau": 2}},
        },
    }
    with pytest.raises(ValueError, match="x_star=1 < 2"):
        _calibrate_source_params(
            temporal_skeleton, "u1:T3.2", "temporal_clause_logic", 1, {}
        )
    assert _calibrate_source_params(
        {**temporal_skeleton, "unsat_pattern": "sink_local"},
        "u1:T3.2",
        "temporal_clause_logic",
        1,
        {},
    ) == {"target_true_count": 1}


def test_validate_unsat_source_feasibility_clause_logic() -> None:
    _validate_unsat_source_feasibility("u1:T3.1", "binary_clause_logic", 0)
    with pytest.raises(ValueError, match="infeasible target -1 < 0"):
        _validate_unsat_source_feasibility("u1:T3.1", "binary_clause_logic", -1)

    _validate_unsat_source_feasibility("u1:T3.2", "temporal_clause_logic", 1)
    with pytest.raises(ValueError, match="infeasible target 0 < 1"):
        _validate_unsat_source_feasibility("u1:T3.2", "temporal_clause_logic", 0)


# ---------------------------------------------------------------------------
# End-to-end dynamic MacroDAG synthesis tests (no fixed_spec boilerplate)
# ---------------------------------------------------------------------------


def test_synthesize_dag_dynamic_binary_clause_logic_upstream_induced(
    tmp_path: Path,
) -> None:
    skeleton = {
        "unsat_pattern": "upstream_induced",
        "unsat_target_unit": "u2:T1.1",
        "edges": [
            {
                "from": "u1:T3.1.True_count",
                "to": "u2:T1.1.k",
                "scale": 1,
                "offset": 0,
                "causal_primitive": "POPULATION_CAPACITY",
            }
        ],
        "units": {
            "u1:T3.1": {"synthesizer_params": {"n": 5}},
            "u2:T1.1": {"synthesizer_params": {"target_tau": 3}},
        },
    }
    skel_path = _write_skeleton(tmp_path, "dynamic_binary_linear", skeleton)
    sat_out, unsat_out = synthesize_dag(
        str(skel_path), "dynamic_binary_linear", seed=42, output_dir=tmp_path
    )
    sat_doc, unsat_doc = _assert_certified_and_oracle_graded(
        Path(sat_out), Path(unsat_out), expected_unsat_units={"u2:T1.1"}
    )

    assert len(sat_doc["unit_specs"]["u1:T3.1"]["propositions"]) == 5
    assert sat_doc["formal_records"]["u1:T3.1"]["true_count"] == 3
    assert sat_doc["unit_specs"]["u2:T1.1"]["k"] == 3
    assert unsat_doc["formal_records"]["u1:T3.1"]["true_count"] == 2
    assert unsat_doc["unit_specs"]["u2:T1.1"]["k"] == 2


def test_synthesize_dag_dynamic_temporal_clause_logic_upstream_induced(
    tmp_path: Path,
) -> None:
    skeleton = {
        "unsat_pattern": "upstream_induced",
        "unsat_target_unit": "u2:T1.1",
        "edges": [
            {
                "from": "u1:T3.2.True_count",
                "to": "u2:T1.1.k",
                "scale": 1,
                "offset": 0,
                "causal_primitive": "POPULATION_CAPACITY",
            }
        ],
        "units": {
            "u1:T3.2": {"synthesizer_params": {"n": 3, "horizon": 1}},
            "u2:T1.1": {"synthesizer_params": {"target_tau": 3}},
        },
    }
    skel_path = _write_skeleton(tmp_path, "dynamic_temporal_linear", skeleton)
    sat_out, unsat_out = synthesize_dag(
        str(skel_path), "dynamic_temporal_linear", seed=17, output_dir=tmp_path
    )
    sat_doc, unsat_doc = _assert_certified_and_oracle_graded(
        Path(sat_out), Path(unsat_out), expected_unsat_units={"u2:T1.1"}
    )

    assert sat_doc["unit_specs"]["u1:T3.2"]["horizon"] == 1
    assert sat_doc["formal_records"]["u1:T3.2"]["true_count"] == 3
    assert sat_doc["unit_specs"]["u2:T1.1"]["k"] == 3
    assert unsat_doc["formal_records"]["u1:T3.2"]["true_count"] == 2
    assert unsat_doc["unit_specs"]["u2:T1.1"]["k"] == 2


def test_synthesize_dag_dynamic_binary_clause_logic_negative_scale(
    tmp_path: Path,
) -> None:
    skeleton = {
        "unsat_pattern": "upstream_induced",
        "unsat_target_unit": "u2:T2.2b",
        "edges": [
            {
                "from": "u1:T3.1.True_count",
                "to": "u2:T2.2b.workers",
                "scale": -1,
                "offset": 7,
                "causal_primitive": "BUDGET_CONSUMPTION",
            }
        ],
        "units": {
            "u1:T3.1": {"synthesizer_params": {}},
            "u2:T2.2b": {"synthesizer_params": {"n": 6, "target_antichain_size": 3}},
        },
    }
    skel_path = _write_skeleton(tmp_path, "dynamic_binary_budget", skeleton)
    sat_out, unsat_out = synthesize_dag(
        str(skel_path), "dynamic_binary_budget", seed=11, output_dir=tmp_path
    )
    sat_doc, unsat_doc = _assert_certified_and_oracle_graded(
        Path(sat_out), Path(unsat_out), expected_unsat_units={"u2:T2.2b"}
    )

    assert sat_doc["formal_records"]["u1:T3.1"]["true_count"] == 4
    assert sat_doc["unit_specs"]["u2:T2.2b"]["workers"] == 3
    assert unsat_doc["formal_records"]["u1:T3.1"]["true_count"] == 5
    assert unsat_doc["unit_specs"]["u2:T2.2b"]["workers"] == 2


def test_synthesize_dag_dynamic_temporal_clause_logic_sink_local(
    tmp_path: Path,
) -> None:
    skeleton = {
        "unsat_pattern": "sink_local",
        "unsat_target_unit": "u2:T1.2b",
        "edges": [
            {
                "from": "u1:T3.2.True_count",
                "to": "u2:T1.2b.budget",
                "scale": 1,
                "offset": 0,
                "causal_primitive": "POPULATION_CAPACITY",
            }
        ],
        "units": {
            "u1:T3.2": {"synthesizer_params": {}},
            "u2:T1.2b": {"synthesizer_params": {"target_cut_weight": 3}},
        },
    }
    skel_path = _write_skeleton(tmp_path, "dynamic_temporal_sink_local", skeleton)
    sat_out, unsat_out = synthesize_dag(
        str(skel_path), "dynamic_temporal_sink_local", seed=23, output_dir=tmp_path
    )
    sat_doc, unsat_doc = _assert_certified_and_oracle_graded(
        Path(sat_out), Path(unsat_out), expected_unsat_units={"u2:T1.2b"}
    )

    # Under sink_local, upstream T3.2 source is byte-identical across SAT and UNSAT twins.
    assert sat_doc["unit_specs"]["u1:T3.2"] == unsat_doc["unit_specs"]["u1:T3.2"]
    assert sat_doc["formal_records"]["u1:T3.2"]["true_count"] == 3
    assert unsat_doc["formal_records"]["u1:T3.2"]["true_count"] == 3
    assert unsat_doc["formal_records"]["u2:T1.2b"]["cut_weight"] == 4.0


def test_synthesize_dag_dynamic_binary_clause_logic_mixed_sign_fan_out_tc4(
    tmp_path: Path,
) -> None:
    skeleton = {
        "unsat_pattern": "upstream_induced",
        "unsat_target_unit": "u3:T1.2b",
        "edges": [
            {
                "from": "u1:T3.1.True_count",
                "to": "u2:T1.1.k",
                "scale": 1,
                "offset": 0,
                "causal_primitive": "POPULATION_CAPACITY",
            },
            {
                "from": "u1:T3.1.True_count",
                "to": "u3:T1.2b.budget",
                "scale": -1,
                "offset": 7,
                "causal_primitive": "BUDGET_CONSUMPTION",
            },
        ],
        "units": {
            "u1:T3.1": {"synthesizer_params": {"n": 6}},
            "u2:T1.1": {"synthesizer_params": {"target_tau": 3}},
            "u3:T1.2b": {"synthesizer_params": {"target_cut_weight": 3}},
        },
    }
    skel_path = _write_skeleton(tmp_path, "dynamic_binary_fanout", skeleton)
    sat_out, unsat_out = synthesize_dag(
        str(skel_path), "dynamic_binary_fanout", seed=31, output_dir=tmp_path
    )
    sat_doc, unsat_doc = _assert_certified_and_oracle_graded(
        Path(sat_out), Path(unsat_out), expected_unsat_units={"u3:T1.2b"}
    )

    assert sat_doc["formal_records"]["u1:T3.1"]["true_count"] == 4
    assert unsat_doc["formal_records"]["u1:T3.1"]["true_count"] == 5
    # Sibling u2:T1.1 remains SAT (k=5 >= tau=3) while u3:T1.2b becomes UNSAT (budget=2 < 3).
    assert unsat_doc["unit_specs"]["u2:T1.1"]["k"] == 5
    assert unsat_doc["unit_specs"]["u3:T1.2b"]["budget"] == 2


@pytest.mark.parametrize(
    ("source_unit", "source_params"),
    [
        ("u1:T3.1", {"n": 6}),
        ("u1:T3.2", {"n": 3, "horizon": 2}),
    ],
)
def test_synthesize_dag_dynamic_clause_logic_training_mode_nontriviality(
    tmp_path: Path,
    source_unit: str,
    source_params: dict[str, Any],
) -> None:
    skeleton = {
        "unsat_pattern": "upstream_induced",
        "unsat_target_unit": "u2:T1.1",
        "edges": [
            {
                "from": f"{source_unit}.True_count",
                "to": "u2:T1.1.k",
                "scale": 1,
                "offset": 0,
                "causal_primitive": "POPULATION_CAPACITY",
            }
        ],
        "units": {
            source_unit: {"synthesizer_params": source_params},
            "u2:T1.1": {"synthesizer_params": {"target_tau": 4}},
        },
    }
    stem = f"train_{source_unit.replace(':', '_').replace('.', '_')}"
    skel_path = _write_skeleton(tmp_path, stem, skeleton)
    sat_out, unsat_out = synthesize_dag(
        str(skel_path),
        stem,
        seed=55,
        output_dir=tmp_path,
        mode="training",
        slack=1,
        deficit=2,
        check_nontriviality=True,
    )
    sat_doc, unsat_doc = _assert_certified_and_oracle_graded(
        Path(sat_out), Path(unsat_out), expected_unsat_units={"u2:T1.1"}
    )

    assert sat_doc["formal_records"][source_unit]["true_count"] == 5
    assert sat_doc["unit_specs"]["u2:T1.1"]["k"] == 5
    assert unsat_doc["formal_records"][source_unit]["true_count"] == 2
    assert unsat_doc["unit_specs"]["u2:T1.1"]["k"] == 2


@pytest.mark.parametrize(
    ("target_unit", "target_params"),
    [
        ("u3:T3.1", {"n": 4}),
        ("u3:T3.2", {"n": 3, "horizon": 1}),
    ],
)
def test_synthesize_dag_dynamic_clause_logic_as_standalone_unsat_target_unit(
    tmp_path: Path,
    target_unit: str,
    target_params: dict[str, Any],
) -> None:
    skeleton = {
        "unsat_target_unit": target_unit,
        "edges": [
            {
                "from": "u1:T1.1.Vertex_cover_size",
                "to": "u2:T1.2b.budget",
                "scale": 1,
                "offset": 0,
                "causal_primitive": "POPULATION_CAPACITY",
            }
        ],
        "units": {
            "u1:T1.1": {"synthesizer_params": {}},
            "u2:T1.2b": {"synthesizer_params": {"target_cut_weight": 2}},
            target_unit: {"synthesizer_params": target_params},
        },
    }
    stem = f"standalone_target_{target_unit.replace(':', '_').replace('.', '_')}"
    skel_path = _write_skeleton(tmp_path, stem, skeleton)
    sat_out, unsat_out = synthesize_dag(
        str(skel_path), stem, seed=19, output_dir=tmp_path
    )
    sat_doc, unsat_doc = _assert_certified_and_oracle_graded(
        Path(sat_out), Path(unsat_out), expected_unsat_units={target_unit}
    )

    # Disconnected linked chain stays unchanged and SAT; target clause-logic unit flips UNSAT.
    assert sat_doc["unit_specs"]["u1:T1.1"] == unsat_doc["unit_specs"]["u1:T1.1"]
    assert sat_doc["unit_specs"]["u2:T1.2b"] == unsat_doc["unit_specs"]["u2:T1.2b"]
    assert unsat_doc["formal_records"][target_unit]["unsat_certificate"] is not None


def test_synthesize_dag_cli_dynamic_clause_logic_json_roundtrip(tmp_path: Path) -> None:
    skeleton = {
        "edges": [
            {
                "from": "u1:T3.2.True_count",
                "to": "u2:T1.1.k",
                "scale": 1,
                "offset": 0,
                "causal_primitive": "POPULATION_CAPACITY",
            }
        ],
        "units": {
            "u1:T3.2": {"synthesizer_params": {}},
            "u2:T1.1": {"synthesizer_params": {"target_tau": 3}},
        },
    }
    skel_path = _write_skeleton(tmp_path, "cli_dynamic_temporal", skeleton)
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "cspgen",
            "synthesize-dag",
            str(skel_path),
            "--name",
            "cli_dynamic_temporal",
            "--seed",
            "7",
            "--output-dir",
            str(tmp_path),
            "--json",
        ],
        capture_output=True,
        text=True,
        cwd=_REPO_ROOT,
        check=False,
    )
    assert proc.returncode == 0, f"CLI failed:\n{proc.stdout}\n{proc.stderr}"
    payload = json.loads(proc.stdout)
    assert payload["ok"] is True
    _assert_certified_and_oracle_graded(
        Path(payload["sat"]), Path(payload["unsat"]), expected_unsat_units={"u2:T1.1"}
    )


def test_fixed_spec_overrides_preserve_exact_precedence_for_clause_logic(
    tmp_path: Path,
) -> None:
    for config_name, source_unit, expected_sat_tc, expected_unsat_tc in (
        ("linear_t31_t11.json", "u1:T3.1", 2, 1),
        ("linear_t32_t11.json", "u1:T3.2", 3, 2),
    ):
        cfg_path = _REPO_ROOT / "configs" / "macro_dag" / config_name
        raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        sat_out, unsat_out = synthesize_dag(
            str(cfg_path),
            f"fixed_override_{cfg_path.stem}",
            seed=42,
            output_dir=tmp_path,
        )
        sat_doc, unsat_doc = _assert_certified_and_oracle_graded(
            Path(sat_out), Path(unsat_out), expected_unsat_units={"u2:T1.1"}
        )
        assert sat_doc["unit_specs"][source_unit] == raw_cfg["units"][source_unit]["fixed_spec"]
        assert (
            unsat_doc["unit_specs"][source_unit]
            == raw_cfg["units"][source_unit]["fixed_spec_unsat"]
        )
        assert sat_doc["formal_records"][source_unit]["true_count"] == expected_sat_tc
        assert unsat_doc["formal_records"][source_unit]["true_count"] == expected_unsat_tc


# ---------------------------------------------------------------------------
# Adversarial review regressions (TC4 [single-unsat-core] multi-sink, balanced standalone sinks,
# R7 [boundary-validation] calibration boundary guards, and isolated non-clause-logic gating)
# ---------------------------------------------------------------------------


def test_validate_skeleton_rejects_multi_sink_standalone_clause_logic_without_target() -> None:
    linked_plus_standalone = {
        "edges": [
            {
                "from": "u1:T1.1.Vertex_cover_size",
                "to": "u2:T1.2b.budget",
                "scale": 1,
                "offset": 0,
                "causal_primitive": "POPULATION_CAPACITY",
            }
        ],
        "units": {
            "u1:T1.1": {"synthesizer_params": {}},
            "u2:T1.2b": {"synthesizer_params": {"target_cut_weight": 2}},
            "u3:T3.1": {"synthesizer_params": {"n": 4}},
        },
    }
    with pytest.raises(ValueError, match="requires explicit 'unsat_target_unit'"):
        _validate_skeleton(linked_plus_standalone)

    two_standalone = {
        "edges": [],
        "units": {
            "u1:T3.1": {"synthesizer_params": {"n": 4}},
            "u2:T3.2": {"synthesizer_params": {"n": 3, "horizon": 1}},
        },
    }
    with pytest.raises(ValueError, match="requires explicit 'unsat_target_unit'"):
        _validate_skeleton(two_standalone)


def test_verify_unsat_core_isolation_rejects_multi_core_when_target_none() -> None:
    skeleton = {"edges": [], "units": {"u1:T3.1": {}, "u2:T3.2": {}}}
    two_unsat_records = {
        "u1:T3.1": {"unsat_certificate": {"type": "contradiction"}},
        "u2:T3.2": {"unsat_certificate": {"type": "contradiction"}},
    }
    with pytest.raises(RuntimeError, match="TC4 violation: expected single UNSAT core"):
        _verify_unsat_core_isolation(skeleton, set(), two_unsat_records)


@pytest.mark.parametrize(
    ("unit_id", "theory_name", "params"),
    [
        ("u1:T3.1", "binary_clause_logic", {"n": 4}),
        ("u1:T3.2", "temporal_clause_logic", {"n": 3, "horizon": 1}),
    ],
)
def test_standalone_clause_logic_sinks_balanced_tc1_gates_across_twenty_seeds(
    tmp_path: Path,
    unit_id: str,
    theory_name: str,
    params: dict[str, Any],
) -> None:
    skeleton = {
        "edges": [],
        "units": {unit_id: {"synthesizer_params": params}},
    }
    skel_path = _write_skeleton(tmp_path, f"standalone_{theory_name}", skeleton)
    theory = load_theory(theory_name)

    for seed in range(20):
        sat_out, unsat_out = synthesize_dag(
            str(skel_path),
            f"standalone_{theory_name}_s{seed}",
            seed=seed,
            output_dir=tmp_path,
        )
        sat_path = Path(sat_out)
        unsat_path = Path(unsat_out)
        sat_doc = json.loads(sat_path.read_text(encoding="utf-8"))
        unsat_doc = json.loads(unsat_path.read_text(encoding="utf-8"))
        CertifiedMacroDAGSpec.model_validate(sat_doc)
        CertifiedMacroDAGSpec.model_validate(unsat_doc)

        sat_unit = sat_doc["unit_specs"][unit_id]
        unsat_unit = unsat_doc["unit_specs"][unit_id]
        # Exact clause-count parity (no +1 assertion shortcut)
        assert len(unsat_unit["clauses"]) == len(sat_unit["clauses"])
        # Non-trivial TC1 [unit-propagation-prefilter] prefilter on UNSAT twin
        assert theory.prefilter(unsat_unit) is True
        # Full gate chain verification
        res_sat = theory.solve(sat_unit)
        res_unsat = theory.solve(unsat_unit)
        assert res_sat.sat is True
        assert res_unsat.sat is False
        assert run_gates(sat_unit, res_sat, res_unsat).passed is True
        if theory_name == "temporal_clause_logic":
            scc_steps = {
                node["step"] for node in unsat_doc["formal_records"][unit_id]["contradiction_scc"]
            }
            assert len(scc_steps) >= 2
        if seed in (0, 7, 19):
            _assert_certified_and_oracle_graded(
                sat_path, unsat_path, expected_unsat_units={unit_id}
            )


def test_calibrate_clause_logic_source_r7_boundary_validation() -> None:
    pos_binary = {
        "edges": [
            {
                "from": "u1:T3.1.True_count",
                "to": "u2:T1.1.k",
                "scale": 1,
                "offset": 0,
                "causal_primitive": "POPULATION_CAPACITY",
            }
        ],
        "units": {
            "u1:T3.1": {"synthesizer_params": {"n": 4}},
            "u2:T1.1": {"synthesizer_params": {"target_tau": 3}},
        },
    }
    neg_binary = {
        "edges": [
            {
                "from": "u1:T3.1.True_count",
                "to": "u2:T1.1.k",
                "scale": -1,
                "offset": 7,
                "causal_primitive": "BUDGET_CONSUMPTION",
            }
        ],
        "units": {
            "u1:T3.1": {"synthesizer_params": {"n": 4}},
            "u2:T1.1": {"synthesizer_params": {"target_tau": 3}},
        },
    }
    pos_temporal = {
        "edges": [
            {
                "from": "u1:T3.2.True_count",
                "to": "u2:T1.1.k",
                "scale": 1,
                "offset": 0,
                "causal_primitive": "POPULATION_CAPACITY",
            }
        ],
        "units": {
            "u1:T3.2": {"synthesizer_params": {"n": 2, "horizon": 1}},
            "u2:T1.1": {"synthesizer_params": {"target_tau": 2}},
        },
    }
    neg_temporal = {
        "edges": [
            {
                "from": "u1:T3.2.True_count",
                "to": "u2:T1.1.k",
                "scale": -1,
                "offset": 6,
                "causal_primitive": "BUDGET_CONSUMPTION",
            }
        ],
        "units": {
            "u1:T3.2": {"synthesizer_params": {"n": 2, "horizon": 1}},
            "u2:T1.1": {"synthesizer_params": {"target_tau": 3}},
        },
    }

    # Bool / non-int x_star rejected
    for bad_x in (True, False, 2.5):
        with pytest.raises(ValueError, match="x_star must be an integer"):
            _calibrate_source_params(
                pos_binary, "u1:T3.1", "binary_clause_logic", bad_x, {"n": 4}  # type: ignore[arg-type]
            )

    # Explicit target_true_count validation: bool, negative, conflict rejected; matching allowed
    with pytest.raises(ValueError, match="target_true_count must be an integer"):
        _calibrate_source_params(
            pos_binary, "u1:T3.1", "binary_clause_logic", 2, {"n": 4, "target_true_count": True}
        )
    with pytest.raises(ValueError, match="target_true_count must be >= 0"):
        _calibrate_source_params(
            pos_binary, "u1:T3.1", "binary_clause_logic", 2, {"n": 4, "target_true_count": -1}
        )
    with pytest.raises(ValueError, match="conflicts with backward-calibrated target"):
        _calibrate_source_params(
            pos_binary, "u1:T3.1", "binary_clause_logic", 3, {"n": 4, "target_true_count": 2}
        )
    assert _calibrate_source_params(
        pos_binary, "u1:T3.1", "binary_clause_logic", 3, {"n": 4, "target_true_count": 3}
    ) == {"n": 4, "target_true_count": 3}

    # Negative-scale UNSAT headroom checks (binary and temporal)
    with pytest.raises(ValueError, match="negative-scale UNSAT requires"):
        _calibrate_source_params(
            neg_binary, "u1:T3.1", "binary_clause_logic", 4, {"n": 4}
        )
    # Under sink_local, no UNSAT raise is needed so x_star == n is valid
    assert _calibrate_source_params(
        {**neg_binary, "unsat_pattern": "sink_local"},
        "u1:T3.1",
        "binary_clause_logic",
        4,
        {"n": 4},
    ) == {"n": 4, "target_true_count": 4}

    with pytest.raises(ValueError, match="negative-scale UNSAT requires"):
        _calibrate_source_params(
            neg_temporal, "u1:T3.2", "temporal_clause_logic", 3, {"n": 2, "horizon": 1}
        )
    assert _calibrate_source_params(
        {**neg_temporal, "unsat_pattern": "sink_local"},
        "u1:T3.2",
        "temporal_clause_logic",
        3,
        {"n": 2, "horizon": 1},
    ) == {"n": 2, "horizon": 1, "target_true_count": 3}

    # Temporal n, horizon, and max_slots validation inside _calibrate_clause_logic_source
    for bad_params, match in (
        ({"n": True, "horizon": 1}, "n must be an integer"),
        ({"n": 1, "horizon": 1}, "n must be an integer"),
        ({"n": 2, "horizon": True}, "horizon must be an integer"),
        ({"n": 2, "horizon": 0}, "horizon must be an integer"),
        ({"n": 2, "horizon": 6}, "horizon must be an integer"),
        ({"n": 11, "horizon": 5}, "infeasible temporal_clause_logic parameters"),
        ({"n": 31}, "infeasible temporal_clause_logic parameters"),
        ({"n": 2, "horizon": 1, "target_true_count": 0}, "target_true_count must be >= 1"),
    ):
        with pytest.raises(ValueError, match=match):
            _calibrate_source_params(
                pos_temporal, "u1:T3.2", "temporal_clause_logic", 2, bad_params
            )
    with pytest.raises(ValueError, match="exceeds max non-static true slots"):
        _calibrate_source_params(
            pos_temporal, "u1:T3.2", "temporal_clause_logic", 4, {"n": 2, "horizon": 1}
        )


def test_select_active_unsat_sources_rejects_isolated_non_clause_logic_unit() -> None:
    isolated_non_clause = {
        "unsat_target_unit": "u3:T1.1",
        "edges": [
            {
                "from": "u1:T1.1.Vertex_cover_size",
                "to": "u2:T1.2b.budget",
                "scale": 1,
                "offset": 0,
                "causal_primitive": "POPULATION_CAPACITY",
            }
        ],
        "units": {
            "u1:T1.1": {"synthesizer_params": {}},
            "u2:T1.2b": {"synthesizer_params": {"target_cut_weight": 2}},
            "u3:T1.1": {"synthesizer_params": {"target_tau": 2}},
        },
    }
    with pytest.raises(ValueError, match="has no ancestor source unit"):
        _select_active_unsat_sources(isolated_non_clause, {"u1:T1.1"})

    # Isolated clause-logic unit under upstream_induced also fails cleanly
    isolated_clause_upstream = {
        **isolated_non_clause,
        "unsat_pattern": "upstream_induced",
        "unsat_target_unit": "u3:T3.1",
        "units": {
            "u1:T1.1": {"synthesizer_params": {}},
            "u2:T1.2b": {"synthesizer_params": {"target_cut_weight": 2}},
            "u3:T3.1": {"synthesizer_params": {"n": 4}},
        },
    }
    with pytest.raises(ValueError, match="has no ancestor source unit"):
        _select_active_unsat_sources(isolated_clause_upstream, {"u1:T1.1"})

