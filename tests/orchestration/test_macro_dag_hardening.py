"""Regression tests for Ticket 2 (cspgen/cspgen#56) MacroDAG validation hardening."""
from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from theories.interlock import (
    ConflictingTypeError,
    MnemonicAxisMismatchError,
    PortTypeMismatchError,
    UnregisteredTheoryError,
    validate_inline_edge_list,
    validate_unit_id,
)
from theories.interlock import MacroDAGValidationError as InterlockValidationError
from theories.macro_dag import MacroDAG
from theories.macro_dag import MacroDAGValidationError as TopologyValidationError
from theories.macro_dag_certified import CertifiedMacroDAGSpec
from tools.verify_puzzle import (
    _check_macro_dag_spec,
    _verify_macro_dag,
    _verify_scalar_materialization,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MACRO_DAG_DIR = _REPO_ROOT / "generated" / "macro_dag"
_ALL_TWINS = sorted(_MACRO_DAG_DIR.glob("*.json"))


def _load_twin(name: str) -> dict[str, Any]:
    return json.loads((_MACRO_DAG_DIR / name).read_text(encoding="utf-8"))


def _copy_twin_pair(tmp_path: Path, filename: str) -> tuple[dict[str, Any], Path]:
    src = _MACRO_DAG_DIR / filename
    spec = json.loads(src.read_text(encoding="utf-8"))
    dst = tmp_path / filename
    dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    twin_name = spec.get("twin_path")
    if isinstance(twin_name, str) and twin_name:
        twin_src = _MACRO_DAG_DIR / twin_name
        (tmp_path / twin_name).write_text(
            twin_src.read_text(encoding="utf-8"), encoding="utf-8"
        )
    return spec, dst


# ---------------------------------------------------------------------------
# 56.1 Scalar materialization enforcement
# ---------------------------------------------------------------------------


def test_all_44_generated_macro_dag_twins_pass() -> None:
    assert len(_ALL_TWINS) == 44
    for path in _ALL_TWINS:
        raw = json.loads(path.read_text(encoding="utf-8"))
        CertifiedMacroDAGSpec.model_validate(raw)
        assert _verify_macro_dag(raw, path) is True


@pytest.mark.parametrize(
    ("filename", "dst_uid", "port", "mutated_val"),
    [
        ("budget_t12_t22a_sat.json", "u2:T2.2a", "deadline", 999),
        ("linear_t32_t11_sat.json", "u2:T1.1", "k", 999),
        ("linear_t11_t12b_sat.json", "u2:T1.2b", "budget", 999.0),
        ("antichain_cover_t22b_t11_t12_synth_sat.json", "u3:T1.2", "capacity", 999),
        ("budget_t31_t22b_sat.json", "u2:T2.2b", "workers", 999),
        ("linear_t32_t11_sat.json", "u2:T1.1", "k", True),
        ("linear_t32_t11_sat.json", "u2:T1.1", "k", 3.0),
        ("linear_t11_t12b_sat.json", "u2:T1.2b", "budget", True),
        ("linear_t11_t12b_sat.json", "u2:T1.2b", "budget", float("nan")),
    ],
)
def test_scalar_materialization_rejects_mutated_bounds(
    tmp_path: Path,
    filename: str,
    dst_uid: str,
    port: str,
    mutated_val: Any,
) -> None:
    spec, path = _copy_twin_pair(tmp_path, filename)
    spec["unit_specs"][dst_uid][port] = mutated_val
    path.write_text(json.dumps(spec), encoding="utf-8")

    with pytest.raises(ValidationError, match="scalar materialization mismatch"):
        CertifiedMacroDAGSpec.model_validate(spec)

    with pytest.raises(ValidationError, match="scalar materialization mismatch"):
        _check_macro_dag_spec(spec, path)

    proc = subprocess.run(
        [sys.executable, "-m", "cspgen", "verify", "--allow-unpaired", str(path)],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0


def test_scalar_materialization_rejects_missing_scalar_key(tmp_path: Path) -> None:
    spec, path = _copy_twin_pair(tmp_path, "linear_t11_t12b_sat.json")
    del spec["unit_specs"]["u2:T1.2b"]["budget"]
    path.write_text(json.dumps(spec), encoding="utf-8")

    with pytest.raises(ValidationError, match="scalar materialization mismatch"):
        CertifiedMacroDAGSpec.model_validate(spec)
    with pytest.raises(ValidationError, match="scalar materialization mismatch"):
        _check_macro_dag_spec(spec, path)

    proc = subprocess.run(
        [sys.executable, "-m", "cspgen", "verify", "--allow-unpaired", str(path)],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0


def test_verify_scalar_materialization_rejects_stale_unit_spec_directly() -> None:
    spec = _load_twin("linear_t32_t11_sat.json")
    fresh_records = MacroDAG.from_edge_list(spec["edges"], spec["unit_specs"]).run()

    stale_int = copy.deepcopy(spec)
    stale_int["unit_specs"]["u2:T1.1"]["k"] = 999
    with pytest.raises(RuntimeError, match="scalar materialization mismatch"):
        _verify_scalar_materialization(stale_int, fresh_records)

    float_on_int = copy.deepcopy(spec)
    float_on_int["unit_specs"]["u2:T1.1"]["k"] = 3.0
    with pytest.raises(RuntimeError, match="scalar materialization mismatch"):
        _verify_scalar_materialization(float_on_int, fresh_records)

    bool_on_int = copy.deepcopy(spec)
    bool_on_int["unit_specs"]["u2:T1.1"]["k"] = True
    with pytest.raises(RuntimeError, match="scalar materialization mismatch"):
        _verify_scalar_materialization(bool_on_int, fresh_records)


@pytest.mark.parametrize("budget_val", [3, 3.0])
def test_valid_int_to_float_materialization_passes(budget_val: int | float) -> None:
    spec = _load_twin("linear_t11_t12b_sat.json")
    assert spec["formal_records"]["u1:T1.1"]["tau"] == 3
    spec["unit_specs"]["u2:T1.2b"]["budget"] = budget_val
    CertifiedMacroDAGSpec.model_validate(spec)
    fresh_records = MacroDAG.from_edge_list(spec["edges"], spec["unit_specs"]).run()
    _verify_scalar_materialization(spec, fresh_records)


# ---------------------------------------------------------------------------
# 56.2 float -> int port bindings
# ---------------------------------------------------------------------------


def _minimal_certified_pair(
    from_slug: str,
    to_slug: str,
    dst_uid: str,
    dst_spec: dict[str, Any],
    dst_record: dict[str, Any],
) -> dict[str, Any]:
    return {
        "format": "macro_dag_v1",
        "sat": True,
        "edges": [{"from": from_slug, "to": to_slug, "scale": 1, "offset": 0}],
        "unit_specs": {
            "u1:T1.2b": {
                "theory": "weighted_exclusion",
                "entities": ["a", "b"],
                "conflicts": [["a", "b"]],
                "weights": {"a": 1.0, "b": 1.0},
                "budget": 1.0,
            },
            dst_uid: dst_spec,
        },
        "formal_records": {
            "u1:T1.2b": {
                "cut_weight": 1.0,
                "Cut_weight": 1.0,
                "cover": ["a"],
                "bipartition": [["a"], ["b"]],
                "flow_dict": {"a": {"b": 1.0}, "b": {}},
                "sat_certificate": "SAT",
                "unsat_certificate": None,
            },
            dst_uid: dst_record,
        },
    }


@pytest.mark.parametrize(
    ("to_slug", "dst_uid", "src_file", "src_uid"),
    [
        ("u2:T1.1.k", "u2:T1.1", "linear_t32_t11_sat.json", "u2:T1.1"),
        ("u2:T1.2.capacity", "u2:T1.2", "budget_t12_t22a_sat.json", "u1:T1.2"),
        ("u2:T2.2b.workers", "u2:T2.2b", "budget_t31_t22b_sat.json", "u2:T2.2b"),
        ("u2:T3.2.horizon", "u2:T3.2", "linear_t32_t11_sat.json", "u1:T3.2"),
    ],
)
def test_float_to_int_port_binding_rejected(
    to_slug: str,
    dst_uid: str,
    src_file: str,
    src_uid: str,
) -> None:
    edge = {"from": "u1:T1.2b.Cut_weight", "to": to_slug, "scale": 1, "offset": 0}
    with pytest.raises(PortTypeMismatchError):
        validate_inline_edge_list([edge])
    assert issubclass(PortTypeMismatchError, InterlockValidationError)

    with pytest.raises(PortTypeMismatchError):
        MacroDAG.from_edge_list([edge], {"u1:T1.2b": {}, dst_uid: {}})

    src_doc = _load_twin(src_file)
    dst_spec = copy.deepcopy(src_doc["unit_specs"][src_uid])
    dst_record = copy.deepcopy(src_doc["formal_records"][src_uid])
    doc = _minimal_certified_pair(
        "u1:T1.2b.Cut_weight", to_slug, dst_uid, dst_spec, dst_record
    )
    with pytest.raises(ValidationError, match="Port type mismatch"):
        CertifiedMacroDAGSpec.model_validate(doc)


def test_allowed_scalar_and_dim_none_bindings_still_pass() -> None:
    edges = [
        {"from": "u1:T1.1.Vertex_cover_size", "to": "u2:T1.2b.budget"},
        {"from": "u3:T1.2b.Cut_weight", "to": "u4:T1.2b.budget"},
        {"from": "u5:T1.2.Shortest_path_count", "to": "u6:T2.2a.dependencies"},
    ]
    registry = validate_inline_edge_list(edges)
    assert registry == {
        "1": "T1.1",
        "2": "T1.2b",
        "3": "T1.2b",
        "4": "T1.2b",
        "5": "T1.2",
        "6": "T2.2a",
    }


# ---------------------------------------------------------------------------
# 56.3 Orphan units, key parity, duplicate portless edges, malformed inputs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("edges", "unit_specs", "expected_exc"),
    [
        ([], {"bad_id": {}}, InterlockValidationError),
        ([], {"u9:T9.9": {}}, UnregisteredTheoryError),
        ([], {"u1:T1.2.Min_solution_steps": {}}, InterlockValidationError),
        ([], {"u3:T1_prec.1": {}}, MnemonicAxisMismatchError),
        (
            [{"from": "u1:T1.2.Min_solution_steps", "to": "u2:T2.2a.deadline"}],
            {"u1:T1.1": {}, "u1:T1.2": {}, "u2:T2.2a": {}},
            ConflictingTypeError,
        ),
        (
            [],
            {"u1:T1.2": {}, "u1:T1_excl.2": {}},
            TopologyValidationError,
        ),
        (
            [],
            {"u1:T1.2": "not_a_dict"},
            TopologyValidationError,
        ),
    ],
)
def test_orphan_and_invalid_unit_specs_rejected_in_macro_dag(
    edges: list[dict[str, Any]],
    unit_specs: dict[str, Any],
    expected_exc: type[BaseException],
) -> None:
    with pytest.raises(expected_exc):
        MacroDAG.from_edge_list(edges, unit_specs)


def test_edgeless_single_and_parallel_units_still_pass() -> None:
    dag_single = MacroDAG.from_edge_list([], {"u1:T1.1": {}})
    assert list(dag_single._graph.nodes()) == ["u1:T1.1"]

    dag_parallel = MacroDAG.from_edge_list([], {"u1:T1.1": {}, "u2:T1.2b": {}})
    assert set(dag_parallel._graph.nodes()) == {"u1:T1.1", "u2:T1.2b"}


def test_certified_spec_rejects_mismatched_and_invalid_unit_keys() -> None:
    base = _load_twin("linear_t32_t11_sat.json")

    extra_spec = copy.deepcopy(base)
    extra_spec["unit_specs"]["u9:T1.1"] = copy.deepcopy(base["unit_specs"]["u2:T1.1"])
    with pytest.raises(ValidationError, match="key mismatch"):
        CertifiedMacroDAGSpec.model_validate(extra_spec)

    extra_record = copy.deepcopy(base)
    extra_record["formal_records"]["u9:T1.1"] = copy.deepcopy(
        base["formal_records"]["u2:T1.1"]
    )
    with pytest.raises(ValidationError, match="key mismatch"):
        CertifiedMacroDAGSpec.model_validate(extra_record)

    bad_uid = copy.deepcopy(base)
    bad_uid["unit_specs"]["bad_id"] = copy.deepcopy(base["unit_specs"]["u2:T1.1"])
    bad_uid["formal_records"]["bad_id"] = copy.deepcopy(
        base["formal_records"]["u2:T1.1"]
    )
    with pytest.raises(ValidationError, match="Malformed unit ID"):
        CertifiedMacroDAGSpec.model_validate(bad_uid)


def test_duplicate_portless_edges_and_reversal() -> None:
    dup_edges = [
        {"from": "u1:T3.1", "to": "u2:T1.2b"},
        {"from": "u1:T3_impl.1", "to": "u2:T1_excl.2b"},
    ]
    with pytest.raises(InterlockValidationError, match="Duplicate portless edge"):
        validate_inline_edge_list(dup_edges)

    reversed_edges = [
        {"from": "u1:T3.1", "to": "u2:T1.2b"},
        {"from": "u2:T1.2b", "to": "u1:T3.1"},
    ]
    registry = validate_inline_edge_list(reversed_edges)
    assert registry == {"1": "T3.1", "2": "T1.2b"}


@pytest.mark.parametrize(
    "bad_edges",
    [
        None,
        "bad",
        [123],
        [{}],
        [{"from": "u1:T1.1"}],
        [{"to": "u2:T1.1"}],
        [{"from": 123, "to": "u2:T1.1.k"}],
        [{"from": "u1:T1.1.Vertex_cover_size", "to": 456}],
        [{"from": "u1:T1.1", "to": "u2:T1.2b", "causal_primitive": 123}],
        [{"from": "u1:T1.1", "to": "u2:T1.2b", "from_record_key": []}],
    ],
)
def test_malformed_edge_lists_and_dicts_raise_validation_error(
    bad_edges: Any,
) -> None:
    with pytest.raises(InterlockValidationError):
        validate_inline_edge_list(bad_edges)


@pytest.mark.parametrize("bad_uid", ["u1:T1.1\n", "u\u0661:T1.1"])
def test_slug_regex_rejects_trailing_newline_and_unicode_digits_in_unit_id(
    tmp_path: Path,
    bad_uid: str,
) -> None:
    with pytest.raises(InterlockValidationError, match="Malformed unit ID"):
        validate_unit_id(bad_uid)

    src_doc = _load_twin("linear_t32_t11_sat.json")
    unit_spec = copy.deepcopy(src_doc["unit_specs"]["u2:T1.1"])
    unit_record = copy.deepcopy(src_doc["formal_records"]["u2:T1.1"])

    with pytest.raises(InterlockValidationError, match="Malformed unit ID"):
        MacroDAG.from_edge_list([], {bad_uid: unit_spec})

    edgeless_doc = {
        "format": "macro_dag_v1",
        "sat": True,
        "edges": [],
        "unit_specs": {bad_uid: unit_spec},
        "formal_records": {bad_uid: unit_record},
    }
    with pytest.raises(ValidationError, match="Malformed unit ID"):
        CertifiedMacroDAGSpec.model_validate(edgeless_doc)

    path = tmp_path / "bad_uid.json"
    path.write_text(json.dumps(edgeless_doc), encoding="utf-8")
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "cspgen",
            "verify",
            "--allow-unpaired",
            "--json",
            str(path),
        ],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0


@pytest.mark.parametrize(
    "bad_slug",
    ["u1:T1.1\n", "u1:T1.1.Vertex_cover_size\n", "u\u0661:T1.1"],
)
def test_slug_regex_rejects_trailing_newline_and_unicode_digits_in_edges(
    bad_slug: str,
) -> None:
    with pytest.raises(InterlockValidationError, match="Malformed slug"):
        validate_inline_edge_list([{"from": bad_slug, "to": "u2:T1.2b"}])
    with pytest.raises(InterlockValidationError, match="Malformed slug"):
        validate_inline_edge_list([{"from": "u2:T1.2b", "to": bad_slug}])
