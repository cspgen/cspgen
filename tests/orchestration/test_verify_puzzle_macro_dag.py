"""Tests for tools/verify_puzzle.py MacroDAG verification."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from theories.macro_dag import MacroDAG
from tools.verify_puzzle import (
    _check_macro_dag_spec,
    _check_unit_formal_record,
    _verify_macro_dag,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MACRO_DAG_DIR = _REPO_ROOT / "generated" / "macro_dag"
_ALL_TWINS = sorted(_MACRO_DAG_DIR.glob("*.json"))


@pytest.mark.parametrize("twin_path", _ALL_TWINS, ids=lambda p: p.name)
def test_verify_macro_dag_passes_all_generated_twins(twin_path: Path) -> None:
    """Every generated MacroDAG twin must pass _verify_macro_dag()."""
    spec = json.loads(twin_path.read_text(encoding="utf-8"))
    assert _verify_macro_dag(spec, twin_path) is True


def test_verify_macro_dag_rejects_tc4_violations(tmp_path: Path) -> None:
    """Reject SAT twin with UNSAT unit and UNSAT twin with != 1 UNSAT unit."""
    sat_src = _MACRO_DAG_DIR / "linear_min_t12_t22a_sat.json"
    unsat_src = _MACRO_DAG_DIR / "linear_min_t12_t22a_unsat.json"
    (tmp_path / sat_src.name).write_text(sat_src.read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / unsat_src.name).write_text(unsat_src.read_text(encoding="utf-8"), encoding="utf-8")

    # SAT twin whose sink is actually UNSAT
    bad_sat = json.loads(unsat_src.read_text(encoding="utf-8"))
    bad_sat["sat"] = True
    bad_sat["twin_path"] = unsat_src.name
    with pytest.raises(RuntimeError, match="SAT twin has UNSAT unit"):
        _check_macro_dag_spec(bad_sat, tmp_path / "bad_sat.json")

    # UNSAT twin whose sink is actually SAT (0 UNSAT units)
    bad_unsat_zero = json.loads(sat_src.read_text(encoding="utf-8"))
    bad_unsat_zero["sat"] = False
    bad_unsat_zero["twin_path"] = sat_src.name
    with pytest.raises(RuntimeError, match="isolate UNSAT to 1 unit"):
        _check_macro_dag_spec(bad_unsat_zero, tmp_path / "bad_unsat.json")

    # UNSAT twin with 2 UNSAT units (multi-core TC4 violation)
    fan_out_sat = _MACRO_DAG_DIR / "fan_out_t31_t11_t22b_sat.json"
    fan_out_unsat = _MACRO_DAG_DIR / "fan_out_t31_t11_t22b_unsat.json"
    (tmp_path / fan_out_sat.name).write_text(fan_out_sat.read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / fan_out_unsat.name).write_text(fan_out_unsat.read_text(encoding="utf-8"), encoding="utf-8")
    multi_core = json.loads(fan_out_unsat.read_text(encoding="utf-8"))
    multi_core["unit_specs"]["u3:T2.2b"]["dependencies"] = []
    multi_core["formal_records"] = MacroDAG.from_edge_list(
        multi_core["edges"], multi_core["unit_specs"]
    ).run()
    with pytest.raises(RuntimeError, match="isolate UNSAT to 1 unit"):
        _check_macro_dag_spec(multi_core, tmp_path / fan_out_unsat.name)


def test_verify_macro_dag_rejects_bad_matching_edit_distance_and_supergraph(
    tmp_path: Path,
) -> None:
    """Reject forged Max_matching, invalid edit_distance, and tampered supergraph_unit_specs."""
    fan_in_sat = _MACRO_DAG_DIR / "fan_in_t11_t21_t22a_sat.json"
    fan_in_unsat = _MACRO_DAG_DIR / "fan_in_t11_t21_t22a_unsat.json"
    (tmp_path / fan_in_sat.name).write_text(fan_in_sat.read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / fan_in_unsat.name).write_text(fan_in_unsat.read_text(encoding="utf-8"), encoding="utf-8")

    # Invalid Max_matching (not a graph edge)
    bad_match = json.loads(fan_in_sat.read_text(encoding="utf-8"))
    bad_match["formal_records"]["u1:T1.1"]["Max_matching"][0] = ["v0", "v0"]
    with pytest.raises(RuntimeError, match="not a graph edge"):
        _check_macro_dag_spec(bad_match, tmp_path / fan_in_sat.name)

    # Tampered supergraph_unit_specs (caught by CertifiedMacroDAGSpec Pass 3)
    bad_sup = json.loads(fan_in_sat.read_text(encoding="utf-8"))
    bad_sup["supergraph_unit_specs"]["u3:T2.2a"]["durations"]["v0"] = 99
    with pytest.raises(ValueError, match="projection mismatch"):
        _check_macro_dag_spec(bad_sup, tmp_path / fan_in_sat.name)

    # Invalid edit_distance (bool or negative)
    lin_sat = _MACRO_DAG_DIR / "linear_min_t12_t22a_sat.json"
    lin_unsat = _MACRO_DAG_DIR / "linear_min_t12_t22a_unsat.json"
    (tmp_path / lin_sat.name).write_text(lin_sat.read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / lin_unsat.name).write_text(lin_unsat.read_text(encoding="utf-8"), encoding="utf-8")

    bad_ed = json.loads(lin_unsat.read_text(encoding="utf-8"))
    bad_ed["formal_records"]["u1:T1.2"]["edit_distance"] = True
    with pytest.raises(ValueError, match="edit_distance"):
        _check_macro_dag_spec(bad_ed, tmp_path / lin_unsat.name)
    with pytest.raises(RuntimeError, match="invalid edit_distance"):
        _check_unit_formal_record(
            "u1:T1.2",
            bad_ed["unit_specs"]["u1:T1.2"],
            bad_ed["formal_records"]["u1:T1.2"],
            {k: v for k, v in bad_ed["formal_records"]["u1:T1.2"].items() if k != "edit_distance"},
        )

    # Stale/corrupted unsat_certificate proof
    t31_sat = _MACRO_DAG_DIR / "linear_t31_t11_sat.json"
    t31_unsat = _MACRO_DAG_DIR / "linear_t31_t11_unsat.json"
    (tmp_path / t31_sat.name).write_text(t31_sat.read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / t31_unsat.name).write_text(t31_unsat.read_text(encoding="utf-8"), encoding="utf-8")

    bad_proof = json.loads(t31_unsat.read_text(encoding="utf-8"))
    bad_proof["formal_records"]["u2:T1.1"]["unsat_certificate"]["proof"] = "stale proof"
    with pytest.raises(RuntimeError, match="unsat_certificate"):
        _check_macro_dag_spec(bad_proof, tmp_path / t31_unsat.name)
