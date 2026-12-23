"""
Post-execution validation tests for CertifiedMacroDAGSpec.

Validates all four generated MacroDAG files against CertifiedMacroDAGSpec:
  - Pass 1: theory record dispatch (pair_exclusion via PairExclusionUnitResult,
    critical_path_scheduling via merged doc + CertifiedCriticalPathSchedulingSpec)
  - Pass 2: port linkage (inject edge integer source ports resolve to non-null ints)

Also tests targeted failure cases for each pass.
"""
import copy
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from theories.bipartite_vertex_cover.spec_models import BipartiteVertexCoverSpec
from theories.macro_dag_certified import CertifiedMacroDAGSpec
from theories.temporal_clause_logic.spec_models import TemporalClauseLogicSpec
from theories.weighted_exclusion.spec_models import WeightedExclusionSpec

_MACRO_DAG_DIR = (
    Path(__file__).parent.parent.parent / "generated" / "macro_dag"
)

_ALL_FILES = sorted(_MACRO_DAG_DIR.glob("*.json"))


def test_discovery_is_non_empty() -> None:
    assert len(_ALL_FILES) > 0
    names = {p.name for p in _ALL_FILES}
    assert "linear_t11_t12b_sat.json" in names
    assert "linear_t11_t12b_unsat.json" in names
    assert "linear_t32_t11_sat.json" in names
    assert "linear_t32_t11_unsat.json" in names


@pytest.mark.parametrize("path", _ALL_FILES, ids=[p.name for p in _ALL_FILES])
def test_all_generated_files_pass(path: Path) -> None:
    raw = json.loads(path.read_text())
    CertifiedMacroDAGSpec.model_validate(raw)


class TestPass1TheoryDispatch:
    def _base_sat(self) -> dict:
        return json.loads((_MACRO_DAG_DIR / "budget_t12_t22a_sat.json").read_text())

    def test_pair_exclusion_formal_record_validates(self) -> None:
        raw = self._base_sat()
        CertifiedMacroDAGSpec.model_validate(raw)

    def test_critical_path_scheduling_sat_validates(self) -> None:
        raw = json.loads((_MACRO_DAG_DIR / "budget_t12_t22a_sat.json").read_text())
        CertifiedMacroDAGSpec.model_validate(raw)

    def test_critical_path_scheduling_unsat_validates(self) -> None:
        raw = json.loads((_MACRO_DAG_DIR / "budget_t12_t22a_unsat.json").read_text())
        CertifiedMacroDAGSpec.model_validate(raw)

    def test_unknown_theory_raises(self) -> None:
        raw = self._base_sat()
        raw["unit_specs"]["u1:T1.2"]["theory"] = "nonexistent_theory"
        with pytest.raises(ValidationError, match="nonexistent_theory"):
            CertifiedMacroDAGSpec.model_validate(raw)

    def test_missing_theory_key_raises(self) -> None:
        raw = self._base_sat()
        del raw["unit_specs"]["u1:T1.2"]["theory"]
        with pytest.raises(ValidationError, match="missing 'theory'"):
            CertifiedMacroDAGSpec.model_validate(raw)

    def test_corrupt_pair_exclusion_record_raises(self) -> None:
        raw = self._base_sat()
        del raw["formal_records"]["u1:T1.2"]["L_min"]
        with pytest.raises(ValidationError, match=r"L_min"):
            CertifiedMacroDAGSpec.model_validate(raw)

    def test_corrupt_critical_path_scheduling_record_raises(self) -> None:
        raw = self._base_sat()
        raw["formal_records"]["u2:T2.2a"]["sat_certificate"] = None
        raw["formal_records"]["u2:T2.2a"]["unsat_certificate"] = {
            "type": "deadline_exceeded",
            "critical_path": ["step_6", "step_4", "step_5"],
            "critical_path_duration": 7,
            "proof": "forced",
        }
        with pytest.raises(ValidationError, match=r"sat_certificate"):
            CertifiedMacroDAGSpec.model_validate(raw)


class TestPass2PortLinkage:
    def _base_sat(self) -> dict:
        return json.loads((_MACRO_DAG_DIR / "budget_t12_t22a_sat.json").read_text())

    def test_valid_linkage_passes(self) -> None:
        raw = self._base_sat()
        CertifiedMacroDAGSpec.model_validate(raw)

    def test_null_source_port_value_raises(self) -> None:
        raw = self._base_sat()
        # Corrupt L_min so the inject edge source port is null
        raw["formal_records"]["u1:T1.2"]["L_min"] = None
        with pytest.raises(ValidationError, match="L_min"):
            CertifiedMacroDAGSpec.model_validate(raw)

    def test_missing_source_port_value_raises(self) -> None:
        raw = self._base_sat()
        del raw["formal_records"]["u1:T1.2"]["L_min"]
        with pytest.raises(ValidationError, match="L_min"):
            CertifiedMacroDAGSpec.model_validate(raw)

    def test_bool_source_port_value_raises(self) -> None:
        raw = self._base_sat()
        raw["formal_records"]["u1:T1.2"]["L_min"] = True
        with pytest.raises(ValidationError, match="L_min"):
            CertifiedMacroDAGSpec.model_validate(raw)


def _weighted_exclusion_sat_doc() -> dict:
    return {
        "format": "macro_dag_v1",
        "sat": True,
        "edges": [
            {
                "from": "u1:T1.2b.Cut_weight",
                "to": "u2:T1.2b.budget",
                "scale": 1,
                "offset": 0,
            }
        ],
        "unit_specs": {
            "u1:T1.2b": {
                "theory": "weighted_exclusion",
                "entities": ["a", "b", "c", "d"],
                "conflicts": [["a", "c"], ["a", "d"], ["b", "c"], ["b", "d"]],
                "weights": {"a": 1, "b": 1, "c": 1, "d": 1},
                "budget": 2.0,
            },
            "u2:T1.2b": {
                "theory": "weighted_exclusion",
                "entities": ["x", "y"],
                "conflicts": [["x", "y"]],
                "weights": {"x": 2, "y": 3},
                "budget": 2.0,
            },
        },
        "formal_records": {
            "u1:T1.2b": {
                "cut_weight": 2.0,
                "Cut_weight": 2.0,
                "cover": ["a", "b"],
                "bipartition": [["a", "b"], ["c", "d"]],
                "flow_dict": {"a": {"c": 1.0}, "b": {"d": 1.0}, "c": {}, "d": {}},
                "sat_certificate": "SAT",
                "unsat_certificate": None,
            },
            "u2:T1.2b": {
                "cut_weight": 2.0,
                "Cut_weight": 2.0,
                "cover": ["x"],
                "bipartition": [["x"], ["y"]],
                "flow_dict": {"x": {"y": 2.0}, "y": {}},
                "sat_certificate": "SAT",
                "unsat_certificate": None,
            },
        },
    }


class TestWeightedExclusionMacroDAG:
    def test_valid_weighted_exclusion_macro_dag_passes(self) -> None:
        raw = _weighted_exclusion_sat_doc()
        CertifiedMacroDAGSpec.model_validate(raw)

    def test_corrupt_weighted_exclusion_unit_result_raises(self) -> None:
        raw = _weighted_exclusion_sat_doc()
        del raw["formal_records"]["u1:T1.2b"]["bipartition"]
        with pytest.raises(ValidationError, match="bipartition"):
            CertifiedMacroDAGSpec.model_validate(raw)

    @pytest.mark.parametrize("bad_cut_weight", [None, True, float("nan")])
    def test_invalid_float_port_linkage_raises(self, bad_cut_weight) -> None:
        raw = _weighted_exclusion_sat_doc()
        # Keep Pass 1 valid where possible or trigger Pass 1/Pass 2 rejection
        raw["formal_records"]["u1:T1.2b"]["Cut_weight"] = bad_cut_weight
        with pytest.raises(ValidationError, match="Cut_weight"):
            CertifiedMacroDAGSpec.model_validate(raw)

    def test_pass2_float_port_linkage_rejects_bad_values_directly(self) -> None:
        raw = _weighted_exclusion_sat_doc()
        spec = CertifiedMacroDAGSpec.model_validate(raw)
        for bad_val in (None, True, float("nan"), float("inf")):
            spec.formal_records["u1:T1.2b"]["Cut_weight"] = bad_val
            with pytest.raises(ValueError, match="Cut_weight"):
                spec._pass2_port_linkage()

    def test_generated_linear_t11_t12b_sat_twin_validates(self) -> None:
        raw = json.loads((_MACRO_DAG_DIR / "linear_t11_t12b_sat.json").read_text())
        CertifiedMacroDAGSpec.model_validate(raw)
        assert raw["sat"] is True

        r1 = raw["formal_records"]["u1:T1.1"]
        assert r1["tau"] == 3
        assert r1["unsat_certificate"] is None

        u2_spec = raw["unit_specs"]["u2:T1.2b"]
        assert u2_spec["budget"] == 3
        r2 = raw["formal_records"]["u2:T1.2b"]
        assert r2["cut_weight"] == 3.0
        assert r2["Cut_weight"] == 3.0
        assert r2["sat_certificate"] == "SAT"
        assert r2["unsat_certificate"] is None

    def test_generated_linear_t11_t12b_unsat_twin_tc4_and_anti_shortcut(self) -> None:
        sat_raw = json.loads((_MACRO_DAG_DIR / "linear_t11_t12b_sat.json").read_text())
        unsat_raw = json.loads((_MACRO_DAG_DIR / "linear_t11_t12b_unsat.json").read_text())
        CertifiedMacroDAGSpec.model_validate(unsat_raw)
        assert unsat_raw["sat"] is False

        u1_spec_sat = sat_raw["unit_specs"]["u1:T1.1"]
        u1_spec_unsat = unsat_raw["unit_specs"]["u1:T1.1"]
        r1 = unsat_raw["formal_records"]["u1:T1.1"]
        assert r1["tau"] == 2
        assert u1_spec_unsat["k"] == 3
        assert u1_spec_unsat["k"] == u1_spec_sat["k"]
        assert r1["unsat_certificate"] is None

        u2_spec_sat = sat_raw["unit_specs"]["u2:T1.2b"]
        u2_spec_unsat = unsat_raw["unit_specs"]["u2:T1.2b"]
        assert u2_spec_unsat["budget"] == 2
        for field in ("theory", "entities", "conflicts", "weights"):
            assert u2_spec_sat[field] == u2_spec_unsat[field]

        r2 = unsat_raw["formal_records"]["u2:T1.2b"]
        assert r2["cut_weight"] == 3.0
        assert r2["Cut_weight"] is None
        assert r2["cover"] is None
        assert r2["unsat_certificate"] is not None
        assert r2["unsat_certificate"]["type"] == "min_cut"

    @pytest.mark.parametrize("filename", ["linear_t11_t12b_sat.json", "linear_t11_t12b_unsat.json"])
    def test_generated_linear_t11_t12b_sink_spec_has_no_leaked_cert_fields(
        self, filename: str
    ) -> None:
        raw = json.loads((_MACRO_DAG_DIR / filename).read_text())
        u2_spec = raw["unit_specs"]["u2:T1.2b"]
        WeightedExclusionSpec.model_validate(u2_spec)
        leaked_fields = {
            "cut_weight",
            "Cut_weight",
            "cover",
            "bipartition",
            "cut_partition",
            "flow_dict",
            "sat_certificate",
            "unsat_certificate",
            "sat",
            "n",
            "solver_agreement",
        }
        assert leaked_fields.isdisjoint(u2_spec.keys())


def _temporal_clause_logic_sat_doc() -> dict[str, Any]:
    return {
        "format": "macro_dag_v1",
        "sat": True,
        "edges": [],
        "unit_specs": {
            "u1:T3.2": {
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
            },
        },
        "formal_records": {
            "u1:T3.2": {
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
            },
        },
    }


def _temporal_clause_logic_unsat_doc() -> dict[str, Any]:
    scc = [
        {"var": "a", "step": 0, "negated": False},
        {"var": "a", "step": 0, "negated": True},
    ]
    return {
        "format": "macro_dag_v1",
        "sat": False,
        "edges": [],
        "unit_specs": {
            "u1:T3.2": {
                "theory": "temporal_clause_logic",
                "propositions": ["a", "b"],
                "horizon": 1,
                "clauses": [
                    {"type": "assertion", "lit": {"var": "a", "negated": False, "step": 0}},
                    {"type": "assertion", "lit": {"var": "a", "negated": True, "step": 0}},
                ],
            },
        },
        "formal_records": {
            "u1:T3.2": {
                "Model": None,
                "true_count": None,
                "uniqueness_by": None,
                "contradiction_var": "a",
                "contradiction_step": 0,
                "contradiction_scc": scc,
                "unsat_reason": "contradiction",
                "sat_certificate": None,
                "unsat_certificate": {
                    "type": "contradiction",
                    "var": "a",
                    "step": 0,
                    "scc": [dict(node) for node in scc],
                    "proof": "variable 'a' at step 0 and its negation are in the same SCC",
                },
            },
        },
    }


class TestTemporalClauseLogicMacroDAG:
    def test_valid_temporal_clause_logic_sat_record_passes(self) -> None:
        raw = _temporal_clause_logic_sat_doc()
        CertifiedMacroDAGSpec.model_validate(raw)

    def test_valid_temporal_clause_logic_unsat_record_passes(self) -> None:
        raw = _temporal_clause_logic_unsat_doc()
        CertifiedMacroDAGSpec.model_validate(raw)

    def test_corrupt_temporal_clause_logic_sat_record_raises(self) -> None:
        raw_missing_model = _temporal_clause_logic_sat_doc()
        raw_missing_model["formal_records"]["u1:T3.2"]["Model"] = None
        with pytest.raises(ValidationError, match="Model"):
            CertifiedMacroDAGSpec.model_validate(raw_missing_model)

        raw_missing_tc = _temporal_clause_logic_sat_doc()
        raw_missing_tc["formal_records"]["u1:T3.2"]["true_count"] = None
        with pytest.raises(ValidationError, match="true_count"):
            CertifiedMacroDAGSpec.model_validate(raw_missing_tc)

        raw_wrong_tc = _temporal_clause_logic_sat_doc()
        raw_wrong_tc["formal_records"]["u1:T3.2"]["true_count"] = 3
        with pytest.raises(ValidationError, match="true_count"):
            CertifiedMacroDAGSpec.model_validate(raw_wrong_tc)

        raw_mismatch = _temporal_clause_logic_sat_doc()
        raw_mismatch["formal_records"]["u1:T3.2"]["sat_certificate"]["assignment"]["a"] = [
            False,
            False,
        ]
        with pytest.raises(ValidationError, match="sat_certificate.assignment"):
            CertifiedMacroDAGSpec.model_validate(raw_mismatch)

        raw_contaminated = _temporal_clause_logic_sat_doc()
        raw_contaminated["formal_records"]["u1:T3.2"]["contradiction_var"] = "a"
        with pytest.raises(ValidationError, match="contradiction_var"):
            CertifiedMacroDAGSpec.model_validate(raw_contaminated)

    def test_corrupt_temporal_clause_logic_unsat_record_raises(self) -> None:
        raw_missing_step = _temporal_clause_logic_unsat_doc()
        raw_missing_step["formal_records"]["u1:T3.2"]["contradiction_step"] = None
        with pytest.raises(ValidationError, match="contradiction_step"):
            CertifiedMacroDAGSpec.model_validate(raw_missing_step)

        raw_mismatch_scc = _temporal_clause_logic_unsat_doc()
        raw_mismatch_scc["formal_records"]["u1:T3.2"]["contradiction_scc"].append(
            {"var": "b", "step": 0, "negated": False}
        )
        with pytest.raises(ValidationError, match="contradiction_scc"):
            CertifiedMacroDAGSpec.model_validate(raw_mismatch_scc)

        raw_contaminated = _temporal_clause_logic_unsat_doc()
        raw_contaminated["formal_records"]["u1:T3.2"]["Model"] = {
            "a": [True, False],
            "b": [False, True],
        }
        with pytest.raises(ValidationError, match="Model"):
            CertifiedMacroDAGSpec.model_validate(raw_contaminated)

        raw_contam_tc = _temporal_clause_logic_unsat_doc()
        raw_contam_tc["formal_records"]["u1:T3.2"]["true_count"] = 0
        with pytest.raises(ValidationError, match="true_count"):
            CertifiedMacroDAGSpec.model_validate(raw_contam_tc)

    def test_pass2_t32_true_count_port_linkage(self) -> None:
        raw = json.loads((_MACRO_DAG_DIR / "linear_t32_t11_sat.json").read_text())
        spec = CertifiedMacroDAGSpec.model_validate(raw)
        for bad_val in (None, True):
            spec.formal_records["u1:T3.2"]["true_count"] = bad_val
            with pytest.raises(ValueError, match="true_count"):
                spec._pass2_port_linkage()

    def test_generated_linear_t32_t11_sat_twin_validates(self) -> None:
        raw = json.loads((_MACRO_DAG_DIR / "linear_t32_t11_sat.json").read_text())
        CertifiedMacroDAGSpec.model_validate(raw)
        assert raw["sat"] is True

        r1 = raw["formal_records"]["u1:T3.2"]
        assert r1["Model"] == {"prop_0": [True, True], "prop_1": [True, False]}
        assert r1["true_count"] == 3
        assert r1["unsat_certificate"] is None

        u2_spec = raw["unit_specs"]["u2:T1.1"]
        assert u2_spec["k"] == 3
        r2 = raw["formal_records"]["u2:T1.1"]
        assert r2["tau"] == 3
        assert r2["sat_certificate"] is not None
        assert r2["unsat_certificate"] is None

    def test_generated_linear_t32_t11_unsat_twin_tc4_and_anti_shortcut(self) -> None:
        sat_raw = json.loads((_MACRO_DAG_DIR / "linear_t32_t11_sat.json").read_text())
        unsat_raw = json.loads((_MACRO_DAG_DIR / "linear_t32_t11_unsat.json").read_text())
        CertifiedMacroDAGSpec.model_validate(unsat_raw)
        assert unsat_raw["sat"] is False

        r1 = unsat_raw["formal_records"]["u1:T3.2"]
        assert r1["Model"] == {"prop_0": [True, False], "prop_1": [True, False]}
        assert r1["true_count"] == 2
        assert r1["sat_certificate"] is not None
        assert r1["unsat_certificate"] is None

        u2_spec_sat = sat_raw["unit_specs"]["u2:T1.1"]
        u2_spec_unsat = unsat_raw["unit_specs"]["u2:T1.1"]
        assert u2_spec_unsat["k"] == 2
        for field in ("theory", "vertices", "edges"):
            assert u2_spec_sat[field] == u2_spec_unsat[field]

        r2 = unsat_raw["formal_records"]["u2:T1.1"]
        assert r2["tau"] == 3
        assert r2["sat_certificate"] is None
        assert r2["unsat_certificate"] is not None
        assert r2["unsat_certificate"]["type"] == "matching"


def test_macro_dag_edge_and_header_reject_invalid_values() -> None:
    doc = _weighted_exclusion_sat_doc()
    zero_scale = {**doc, "edges": [{**doc["edges"][0], "scale": 0}]}
    with pytest.raises(ValidationError, match="non-zero"):
        CertifiedMacroDAGSpec.model_validate(zero_scale)

    bool_sat = {**doc, "sat": 1}
    with pytest.raises(ValidationError):
        CertifiedMacroDAGSpec.model_validate(bool_sat)

    bad_format = {**doc, "format": "unknown_format"}
    with pytest.raises(ValidationError):
        CertifiedMacroDAGSpec.model_validate(bad_format)

    @pytest.mark.parametrize("filename", ["linear_t32_t11_sat.json", "linear_t32_t11_unsat.json"])
    def test_generated_linear_t32_t11_specs_have_no_leaked_cert_fields(
        self, filename: str
    ) -> None:
        raw = json.loads((_MACRO_DAG_DIR / filename).read_text())
        u1_spec = raw["unit_specs"]["u1:T3.2"]
        TemporalClauseLogicSpec.model_validate(u1_spec)
        t32_leaked = {
            "Model",
            "true_count",
            "uniqueness_by",
            "contradiction_var",
            "contradiction_step",
            "contradiction_scc",
            "unsat_reason",
            "sat_certificate",
            "unsat_certificate",
            "sat",
            "n",
            "solver_agreement",
            "twin_path",
            "name",
        }
        assert t32_leaked.isdisjoint(u1_spec.keys())

        u2_spec = raw["unit_specs"]["u2:T1.1"]
        BipartiteVertexCoverSpec.model_validate(u2_spec)
        t11_leaked = {
            "tau",
            "Vertex_cover",
            "Max_matching",
            "sat_certificate",
            "unsat_certificate",
            "sat",
            "n",
            "solver_agreement",
        }
        assert t11_leaked.isdisjoint(u2_spec.keys())


class TestPass3SupergraphProjection:
    def test_missing_supergraph_unit_specs_raises(self) -> None:
        raw = json.loads((_MACRO_DAG_DIR / "fan_in_t11_t21_t22a_sat.json").read_text())
        del raw["supergraph_unit_specs"]
        with pytest.raises(ValidationError, match="require 'supergraph_unit_specs'"):
            CertifiedMacroDAGSpec.model_validate(raw)

    def test_missing_and_extra_supergraph_keys_raise(self) -> None:
        raw = json.loads((_MACRO_DAG_DIR / "diamond_t22b_t11_t21_t22a_sat.json").read_text())
        missing_key = copy.deepcopy(raw)
        del missing_key["supergraph_unit_specs"]["u4:T2.2a"]
        with pytest.raises(ValidationError, match="missing ENTITY_SET target"):
            CertifiedMacroDAGSpec.model_validate(missing_key)

        extra_key = copy.deepcopy(raw)
        extra_key["supergraph_unit_specs"]["u1:T2.2b"] = copy.deepcopy(raw["unit_specs"]["u1:T2.2b"])
        with pytest.raises(ValidationError, match="non-ENTITY_SET unit"):
            CertifiedMacroDAGSpec.model_validate(extra_key)

    def test_supergraph_unit_specs_on_scalar_dag_raises(self) -> None:
        raw = _weighted_exclusion_sat_doc()
        raw["supergraph_unit_specs"] = {"u2:T1.2b": copy.deepcopy(raw["unit_specs"]["u2:T1.2b"])}
        with pytest.raises(ValidationError, match="only permitted when ENTITY_SET"):
            CertifiedMacroDAGSpec.model_validate(raw)

    def test_tampered_supergraph_or_unit_spec_raises(self) -> None:
        raw = json.loads((_MACRO_DAG_DIR / "fan_in_t11_t21_t22a_sat.json").read_text())
        tampered_sup = copy.deepcopy(raw)
        tampered_sup["supergraph_unit_specs"]["u3:T2.2a"]["durations"]["v0"] = 99
        with pytest.raises(ValidationError, match="projection mismatch"):
            CertifiedMacroDAGSpec.model_validate(tampered_sup)

        tampered_unit = copy.deepcopy(raw)
        tampered_unit["unit_specs"]["u3:T2.2a"]["dependencies"].append(["v0", "v2"])
        with pytest.raises(ValidationError, match="projection mismatch"):
            CertifiedMacroDAGSpec.model_validate(tampered_unit)
