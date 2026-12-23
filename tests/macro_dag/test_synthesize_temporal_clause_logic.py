"""
Focused unit tests for T3.2 (temporal_clause_logic) support in scripts/macro_dag/synthesize_dag.py.

Tests cover:
  1. _get_theory_from_unit_id mapping for u1:T3.2.
  2. _strip_certified_fields for temporal_clause_logic (strips all 14 certified fields,
     preserves authoring fields, and does not mutate input).
  3. _validate_skeleton accepting fixed_spec + fixed_spec_unsat for u1:T3.2 and
     rejecting missing fixed_spec_unsat.
  4. End-to-end synthesize_dag on configs/macro_dag/linear_t32_t11.json into tmp_path.
"""

import copy
import json
from pathlib import Path

import pytest

from scripts.macro_dag.synthesize_dag import (
    _get_theory_from_unit_id,
    _strip_certified_fields,
    _validate_skeleton,
    synthesize_dag,
)
from theories.macro_dag_certified import CertifiedMacroDAGSpec


def _sample_temporal_specs() -> tuple[dict, dict]:
    fixed_sat = {
        "theory": "temporal_clause_logic",
        "propositions": ["a", "b"],
        "horizon": 1,
        "clauses": [
            {"type": "assertion", "lit": {"var": "a", "negated": False, "step": 0}},
            {
                "type": "implication",
                "ante": {"var": "a", "negated": False, "step": 0},
                "cons": {"var": "b", "negated": False, "step": 1},
            },
        ],
    }
    fixed_unsat = {
        "theory": "temporal_clause_logic",
        "propositions": ["a", "b"],
        "horizon": 1,
        "clauses": [
            {"type": "assertion", "lit": {"var": "a", "negated": False, "step": 0}},
            {"type": "assertion", "lit": {"var": "a", "negated": True, "step": 0}},
        ],
    }
    return fixed_sat, fixed_unsat


def test_get_theory_from_unit_id_t32() -> None:
    assert _get_theory_from_unit_id("u1:T3.2") == "temporal_clause_logic"


def test_strip_certified_fields_temporal_clause_logic() -> None:
    fixed_sat, _ = _sample_temporal_specs()
    full_spec = {
        **fixed_sat,
        "Model": {"a": [True, False], "b": [False, True]},
        "true_count": 2,
        "uniqueness_by": "generator_admission",
        "contradiction_var": None,
        "contradiction_step": None,
        "contradiction_scc": None,
        "unsat_reason": None,
        "sat_certificate": {
            "type": "truth_assignment",
            "assignment": {"a": [True, False], "b": [False, True]},
        },
        "unsat_certificate": None,
        "sat": True,
        "n": 2,
        "solver_agreement": "NetworkX+BF",
        "twin_path": "twin_001.json",
        "name": "tcl_001",
    }
    snapshot = copy.deepcopy(full_spec)
    stripped = _strip_certified_fields(full_spec, "temporal_clause_logic")

    assert full_spec == snapshot
    assert set(stripped.keys()) == {"theory", "propositions", "horizon", "clauses"}
    assert stripped == fixed_sat


def test_validate_skeleton_accepts_fixed_spec_t32() -> None:
    fixed_sat, fixed_unsat = _sample_temporal_specs()
    skeleton = {
        "edges": [],
        "units": {
            "u1:T3.2": {
                "fixed_spec": fixed_sat,
                "fixed_spec_unsat": fixed_unsat,
            },
        },
    }
    _validate_skeleton(skeleton)


def test_validate_skeleton_rejects_t32_missing_fixed_spec_unsat() -> None:
    fixed_sat, _ = _sample_temporal_specs()
    skeleton = {
        "edges": [],
        "units": {
            "u1:T3.2": {
                "fixed_spec": fixed_sat,
            },
        },
    }
    with pytest.raises(ValueError, match="fixed_spec_unsat"):
        _validate_skeleton(skeleton)


def test_synthesize_dag_linear_t32_t11_end_to_end(tmp_path: Path) -> None:
    skeleton_path = (
        Path(__file__).resolve().parents[2]
        / "configs"
        / "macro_dag"
        / "linear_t32_t11.json"
    )
    sat_out, unsat_out = synthesize_dag(
        skeleton_path=str(skeleton_path),
        name="linear_t32_t11",
        seed=42,
        output_dir=tmp_path,
    )
    sat_path = Path(sat_out)
    unsat_path = Path(unsat_out)
    assert sat_path.parent == tmp_path
    assert unsat_path.parent == tmp_path

    sat_doc = json.loads(sat_path.read_text(encoding="utf-8"))
    unsat_doc = json.loads(unsat_path.read_text(encoding="utf-8"))
    CertifiedMacroDAGSpec.model_validate(sat_doc)
    CertifiedMacroDAGSpec.model_validate(unsat_doc)

    assert sat_doc["sat"] is True
    assert sat_doc["formal_records"]["u1:T3.2"]["true_count"] == 3
    assert sat_doc["unit_specs"]["u2:T1.1"]["k"] == 3
    assert sat_doc["formal_records"]["u2:T1.1"]["tau"] == 3

    assert unsat_doc["sat"] is False
    assert unsat_doc["formal_records"]["u1:T3.2"]["true_count"] == 2
    assert unsat_doc["unit_specs"]["u2:T1.1"]["k"] == 2
    assert unsat_doc["formal_records"]["u2:T1.1"]["tau"] == 3
