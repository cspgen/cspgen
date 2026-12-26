"""Adversarial & hygiene regression suite for extended MacroDAG topologies."""
from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from theories.critical_path_scheduling.solver import CriticalPathTheory
from theories.interlock import (
    DuplicateInputPortError,
    InjectContract,
    ScaleConstraintError,
    inject,
    validate_inline_edge_list,
)
from theories.macro_dag import MacroDAG
from theories.macro_dag_certified import CertifiedMacroDAGSpec, MacroDAGEdge
from theories.macro_dag_witness import audit_macro_dag_entity_set_uniqueness
from tools.verify_puzzle import _unit_is_sat, _verify_macro_dag

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MACRO_DAG_DIR = _REPO_ROOT / "generated" / "macro_dag"
_CONVERGING_STEMS = (
    "fan_in_t11_t21_t22a",
    "skip_t11_t21_t22a",
    "diamond_t22b_t11_t21_t22a",
    "hourglass_t31_t11_t22b_t22a_t12b",
    "n_shape_t22b_t11_t22a_t12b",
)


def _load_twin(stem: str, suffix: str) -> dict[str, Any]:
    path = _MACRO_DAG_DIR / f"{stem}_{suffix}.json"
    return dict(json.loads(path.read_text(encoding="utf-8")))


@pytest.mark.parametrize("stem", _CONVERGING_STEMS)
@pytest.mark.parametrize("suffix", ("sat", "unsat"))
def test_converging_twins_unique_witnesses_and_verdict_invariance(
    stem: str,
    suffix: str,
) -> None:
    """Every converging twin has unique ENTITY_SET witnesses and invariant verdicts."""
    spec = _load_twin(stem, suffix)
    audit = audit_macro_dag_entity_set_uniqueness(spec["edges"], spec["unit_specs"])
    assert audit, f"{stem}_{suffix}: expected non-empty ENTITY_SET audit"
    for src_uid, src_port, theory, count in audit:
        assert count == 1, f"{stem}_{suffix}: {src_uid}.{src_port} ({theory}) count={count}"

    supergraphs = spec["supergraph_unit_specs"]
    replay_specs = {
        uid: copy.deepcopy(supergraphs[uid] if uid in supergraphs else spec["unit_specs"][uid])
        for uid in spec["unit_specs"]
    }
    fresh = MacroDAG.from_edge_list(spec["edges"], replay_specs).run()
    for uid, unit_spec in spec["unit_specs"].items():
        theory = str(unit_spec["theory"])
        assert _unit_is_sat(theory, fresh[uid]) == _unit_is_sat(
            theory, spec["formal_records"][uid]
        )


def test_supergraph_unit_specs_tamper_rejection(tmp_path: Path) -> None:
    """Certifier and verify_puzzle must reject any tampered supergraph_unit_specs."""
    for stem, suffix, dst_uid in (
        ("fan_in_t11_t21_t22a", "sat", "u3:T2.2a"),
        ("hourglass_t31_t11_t22b_t22a_t12b", "unsat", "u3:T2.2b"),
    ):
        base = _load_twin(stem, suffix)
        twin_name = base["twin_path"]
        (tmp_path / twin_name).write_text(
            (_MACRO_DAG_DIR / twin_name).read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        target_path = tmp_path / f"{stem}_{suffix}.json"

        # Case A: missing ENTITY_SET target key
        missing = copy.deepcopy(base)
        del missing["supergraph_unit_specs"][dst_uid]
        with pytest.raises(ValidationError):
            CertifiedMacroDAGSpec.model_validate(missing)
        assert _verify_macro_dag(missing, target_path) is False

        # Case B: extraneous non-ENTITY_SET unit key
        extra = copy.deepcopy(base)
        extra["supergraph_unit_specs"]["extra:T1.1"] = {"theory": "bipartite_vertex_cover"}
        with pytest.raises(ValidationError):
            CertifiedMacroDAGSpec.model_validate(extra)
        assert _verify_macro_dag(extra, target_path) is False

        # Case C: mutated supergraph relation
        mutated = copy.deepcopy(base)
        mutated["supergraph_unit_specs"][dst_uid]["dependencies"] = []
        with pytest.raises(ValidationError, match="projection mismatch"):
            CertifiedMacroDAGSpec.model_validate(mutated)
        assert _verify_macro_dag(mutated, target_path) is False

    # Case D: supergraph_unit_specs attached to scalar-only twin
    scalar_sat = _load_twin("linear_t11_t12b", "sat")
    (tmp_path / scalar_sat["twin_path"]).write_text(
        (_MACRO_DAG_DIR / scalar_sat["twin_path"]).read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    scalar_sat["supergraph_unit_specs"] = {
        "u2:T1.2b": copy.deepcopy(scalar_sat["unit_specs"]["u2:T1.2b"])
    }
    with pytest.raises(ValidationError, match="only permitted when ENTITY_SET"):
        CertifiedMacroDAGSpec.model_validate(scalar_sat)
    assert _verify_macro_dag(scalar_sat, tmp_path / "linear_t11_t12b_sat.json") is False


def test_inject_entity_set_boundary_and_malformed_inputs() -> None:
    """Exercise escort preservation, dedup, empty relations, malformed pairs, and purity."""
    t12_target = {
        "theory": "pair_exclusion",
        "objects": ["E", "A", "B", "C"],
        "escort": "E",
        "predation": [["A", "B"], ["B", "C"], ["E", "A"], ["bad"], "stray"],
        "start": {"E": "L", "A": "L", "B": "L", "C": "L"},
        "goal": {"E": "R", "A": "R", "B": "R", "C": "R"},
        "capacity": 2,
    }
    source_record = {"Vertex_cover": ["A", "A", "C"]}
    src_snap = copy.deepcopy(source_record)
    tgt_snap = copy.deepcopy(t12_target)

    contract = InjectContract(
        from_port="u1:T1.1.Vertex_cover",
        to_port="u2:T1.2.objects",
        from_record_key="Vertex_cover",
    )
    projected = inject(source_record, contract, t12_target)

    # Escort E is preserved even when omitted from S; duplicates are collapsed;
    # malformed predation entries are filtered out.
    assert projected["objects"] == ["E", "A", "C"]
    assert set(projected["start"]) == {"E", "A", "C"}
    assert set(projected["goal"]) == {"E", "A", "C"}
    assert projected["predation"] == [["E", "A"]]
    assert source_record == src_snap
    assert t12_target == tgt_snap

    # Empty induced relation set (no edge between A and C)
    no_rel_target = copy.deepcopy(t12_target)
    no_rel_target["predation"] = [["A", "B"], ["B", "C"]]
    assert inject(source_record, contract, no_rel_target)["predation"] == []

    # Malformed active sets & non-identity scale/offset
    for bad_set in ([], [""], [123], ["UNKNOWN"]):
        with pytest.raises(ValueError):
            inject({"Vertex_cover": bad_set}, contract, t12_target)

    for bad_scale, bad_offset in ((2, 0), (1, 1), (True, 0), (1, False)):
        bad_contract = InjectContract(
            from_port="u1:T1.1.Vertex_cover",
            to_port="u2:T1.2.objects",
            scale=bad_scale,
            offset=bad_offset,
            from_record_key="Vertex_cover",
        )
        with pytest.raises(ScaleConstraintError):
            inject(source_record, bad_contract, t12_target)


def test_macro_dag_run_and_backward_bounds_deepcopy_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In-place solver mutations must not leak into caller unit_specs or dag._unit_specs."""
    orig_solve = CriticalPathTheory.solve

    def mutating_solve(self: CriticalPathTheory, spec: dict[str, Any]):
        spec["dependencies"].append(["v0", "v2"])
        spec["durations"]["v0"] = spec["durations"]["v0"]
        return orig_solve(self, spec)

    monkeypatch.setattr(CriticalPathTheory, "solve", mutating_solve)

    unit_specs: dict[str, Any] = {
        "u1:T2.1": {
            "theory": "step_precedence",
            "entities": ["a", "b"],
            "dependencies": [["a", "b"]],
        },
        "u2:T2.2a": {
            "theory": "critical_path_scheduling",
            "entities": ["v0", "v1", "v2"],
            "dependencies": [["v0", "v1"], ["v1", "v2"]],
            "durations": {"v0": 1, "v1": 1, "v2": 1},
            "deadline": 5,
        },
    }
    edges = [
        {
            "from": "u1:T2.1.Longest_path_hops",
            "to": "u2:T2.2a.deadline",
            "scale": 1,
            "offset": 0,
            "causal_primitive": "TIME_CONSUMPTION",
        }
    ]
    caller_snap = copy.deepcopy(unit_specs)
    dag = MacroDAG.from_edge_list(edges, unit_specs)
    dag.backward_bounds(include_intermediates=True)
    dag.run()

    assert unit_specs == caller_snap
    assert dag._unit_specs == caller_snap


def test_numeric_edge_adversarial_bool_nan_inf_and_mixed_sign_infeasibility() -> None:
    """Reject bool-as-int, NaN/inf, and contradictory mixed-sign diamond/hourglass bounds."""
    base_edge = {
        "from": "u1:T2.1.Longest_path_hops",
        "to": "u2:T2.2a.deadline",
        "scale": 1,
        "offset": 0,
        "causal_primitive": "TIME_CONSUMPTION",
    }

    for key, bad_val in (("scale", True), ("scale", False), ("offset", True), ("offset", False)):
        with pytest.raises(ScaleConstraintError):
            validate_inline_edge_list([{**base_edge, key: bad_val}])
        with pytest.raises(ValidationError):
            MacroDAGEdge.model_validate({**base_edge, key: bad_val})

    for bad_scale, bad_offset in ((True, 0), (1, False)):
        bad_c = InjectContract(
            from_port="u1:T2.1.Longest_path_hops",
            to_port="u2:T2.2a.deadline",
            scale=bad_scale,
            offset=bad_offset,
            from_record_key="longest_path_hops",
        )
        with pytest.raises(ScaleConstraintError):
            inject({"longest_path_hops": 2}, bad_c, {"deadline": 5})

    scalar_c = InjectContract(
        from_port="u1:T2.1.Longest_path_hops",
        to_port="u2:T2.2a.deadline",
        from_record_key="longest_path_hops",
    )
    for bad_num in (True, False, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            inject({"longest_path_hops": bad_num}, scalar_c, {"deadline": 5})

    # Mixed-sign diamond infeasibility: u1 -> {u2 (+1), u3 (-1)} -> u4
    diamond_edges = [
        {"from": "u1:T2.2b.Antichain_size", "to": "u2:T1.1.k", "scale": 1, "offset": 0},
        {"from": "u1:T2.2b.Antichain_size", "to": "u3:T1.2b.budget", "scale": -1, "offset": 7},
        {"from": "u2:T1.1.Vertex_cover_size", "to": "u4:T2.2b.workers", "scale": 1, "offset": 0},
        {"from": "u3:T1.2b.Cut_weight", "to": "u4:T2.2b.workers", "scale": 1, "offset": 0},
    ]
    diamond_specs = {
        "u1:T2.2b": {"theory": "parallel_workflow_cover", "entities": ["t0"], "dependencies": [], "workers": 1},
        "u2:T1.1": {"theory": "bipartite_vertex_cover", "vertices": ["a", "b"], "edges": [["a", "b"]], "k": 1},
        "u3:T1.2b": {"theory": "weighted_exclusion", "entities": ["x"], "conflicts": [], "weights": {"x": 1.0}, "budget": 1.0},
        "u4:T2.2b": {"theory": "parallel_workflow_cover", "entities": ["p0", "p1", "p2", "p3", "p4"], "dependencies": []},
    }
    with pytest.raises(DuplicateInputPortError, match=r"u4:T2\.2b\.workers"):
        MacroDAG.from_edge_list(diamond_edges, diamond_specs)

    # Identical sinks preserve the bounds (x >= 5 and 7 - x >= 5) without
    # binding both branches to the same workers port.
    diamond_specs["u5:T2.2b"] = copy.deepcopy(diamond_specs["u4:T2.2b"])
    diamond_edges[-1]["to"] = "u5:T2.2b.workers"
    diamond_dag = MacroDAG.from_edge_list(diamond_edges, diamond_specs)
    with pytest.raises(ValueError, match="contradictory outgoing bounds"):
        diamond_dag.backward_bounds(include_intermediates=True)

    # Mixed-sign hourglass infeasibility: {u1, u2} -> u3 -> {u4 (+1), u5 (-1)}
    hourglass_edges = [
        {"from": "u1:T3.1.True_count", "to": "u3:T2.2b.workers", "scale": 1, "offset": 0},
        {"from": "u2:T1.1.Vertex_cover", "to": "u3:T2.2b.entities", "scale": 1, "offset": 0},
        {"from": "u3:T2.2b.Antichain_size", "to": "u4:T1.1.k", "scale": 1, "offset": 0},
        {"from": "u3:T2.2b.Antichain_size", "to": "u5:T1.2b.budget", "scale": -1, "offset": 4},
    ]
    hourglass_specs = {
        "u1:T3.1": {"theory": "binary_clause_logic", "propositions": ["p"], "clauses": []},
        "u2:T1.1": {"theory": "bipartite_vertex_cover", "vertices": ["v0", "v1"], "edges": [["v0", "v1"]], "k": 1},
        "u3:T2.2b": {"theory": "parallel_workflow_cover", "entities": ["v0", "v1"], "dependencies": []},
        "u4:T1.1": {
            "theory": "bipartite_vertex_cover",
            "vertices": ["a0", "b0", "a1", "b1", "a2", "b2", "a3", "b3", "a4", "b4"],
            "edges": [["a0", "b0"], ["a1", "b1"], ["a2", "b2"], ["a3", "b3"], ["a4", "b4"]],
        },
        "u5:T1.2b": {"theory": "weighted_exclusion", "entities": ["x", "y"], "conflicts": [["x", "y"]], "weights": {"x": 2.0, "y": 2.0}},
    }
    hourglass_dag = MacroDAG.from_edge_list(hourglass_edges, hourglass_specs)
    with pytest.raises(ValueError, match="contradictory outgoing bounds"):
        hourglass_dag.backward_bounds(include_intermediates=True)


def test_verify_puzzle_cli_44_twin_regression_gate() -> None:
    """CLI verify_puzzle.py must exit 0 across all 44 generated MacroDAG twins."""
    twins = sorted(_MACRO_DAG_DIR.glob("*.json"))
    assert len(twins) >= 44
    result = subprocess.run(
        [sys.executable, "tools/verify_puzzle.py", *(str(p) for p in twins)],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"stderr={result.stderr}\nstdout={result.stdout}"
    assert "All PASS." in result.stdout
