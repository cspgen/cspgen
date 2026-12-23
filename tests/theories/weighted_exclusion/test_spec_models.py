"""
Unit tests for theories/weighted_exclusion/spec_models.py.

Validates authoring, sub-model, unit-result, and certified invariants across
WeightedExclusionSpec, MinCutUnsatCertificate, WeightedExclusionSatCertificate,
WeightedExclusionUnitResult, and CertifiedWeightedExclusionSpec.
"""

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from generators.weighted_exclusion.backward_synthesizer import synthesize_pair
from generators.weighted_exclusion.build_annotated_catalog import build as build_catalog
from theories.weighted_exclusion import certifying_verifier, verifier
from theories.weighted_exclusion.solver import WeightedExclusionTheory
from theories.weighted_exclusion.spec_models import (
    CertifiedWeightedExclusionSpec,
    MinCutUnsatCertificate,
    WeightedExclusionSatCertificate,
    WeightedExclusionSemantics,
    WeightedExclusionSpec,
    WeightedExclusionUnitResult,
)

# ---------------------------------------------------------------------------
# Fixture builders
# ---------------------------------------------------------------------------


def _authoring(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "theory": "weighted_exclusion",
        "entities": ["a", "b"],
        "conflicts": [["a", "b"]],
        "weights": {"a": 2.0, "b": 3.0},
        "budget": 2.0,
    }
    data.update(overrides)
    return data


def _unsat_cert(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "type": "min_cut",
        "cut_weight": 2.0,
        "bipartition": [["a"], ["b"]],
        "cut_partition": [[], ["a", "b"]],
        "flow_dict": {"a": {"b": 2.0}, "b": {}},
        "proof": "Max-Flow Min-Cut: tau_w(G) = 2.0 > budget = 1.0",
        "argument": "Minimum weighted cover has weight 2.0 > 1.0.",
    }
    data.update(overrides)
    return data


def _sat_cert(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "type": "min_cover",
        "cover": ["a"],
        "cover_weight": 2.0,
        "proof": "Cover ['a'] has weight 2.0 <= budget 2.0.",
    }
    data.update(overrides)
    return data


def _unit_sat(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "cut_weight": 2.0,
        "Cut_weight": 2.0,
        "cover": ["a"],
        "bipartition": [["a"], ["b"]],
        "flow_dict": {"a": {"b": 2.0}, "b": {}},
        "sat_certificate": "SAT",
        "unsat_certificate": None,
    }
    data.update(overrides)
    return data


def _unit_unsat(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "cut_weight": 2.0,
        "Cut_weight": None,
        "cover": None,
        "bipartition": [["a"], ["b"]],
        "flow_dict": {"a": {"b": 2.0}, "b": {}},
        "sat_certificate": None,
        "unsat_certificate": _unsat_cert(),
    }
    data.update(overrides)
    return data


def _certified_sat(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "theory": "weighted_exclusion",
        "entities": ["a", "b"],
        "conflicts": [["a", "b"]],
        "weights": {"a": 2.0, "b": 3.0},
        "budget": 2.0,
        "cut_weight": 2.0,
        "sat": True,
        "twin_path": None,
        "cover": ["a"],
        "bipartition": [["a"], ["b"]],
        "cut_partition": None,
        "flow_dict": {"a": {"b": 2.0}, "b": {}},
        "sat_certificate": _sat_cert(),
        "unsat_certificate": None,
        "n": 2,
        "solver_agreement": "NetworkX",
    }
    data.update(overrides)
    return data


def _certified_unsat(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "theory": "weighted_exclusion",
        "entities": ["a", "b"],
        "conflicts": [["a", "b"]],
        "weights": {"a": 2.0, "b": 3.0},
        "budget": 1.0,
        "cut_weight": 2.0,
        "sat": False,
        "twin_path": None,
        "cover": None,
        "bipartition": [["a"], ["b"]],
        "cut_partition": [[], ["a", "b"]],
        "flow_dict": {"a": {"b": 2.0}, "b": {}},
        "sat_certificate": None,
        "unsat_certificate": _unsat_cert(),
        "n": 2,
        "solver_agreement": "NetworkX",
    }
    data.update(overrides)
    return data


# ---------------------------------------------------------------------------
# WeightedExclusionSpec
# ---------------------------------------------------------------------------


def test_authoring_valid_float_and_int_weights():
    WeightedExclusionSpec.model_validate(_authoring())
    WeightedExclusionSpec.model_validate(
        _authoring(weights={"a": 2, "b": 3}, budget=2)
    )


def test_authoring_valid_empty_conflicts_and_zero_budget():
    WeightedExclusionSpec.model_validate(_authoring(conflicts=[], budget=0.0))


def test_authoring_extra_allow():
    spec = WeightedExclusionSpec.model_validate(
        _authoring(target_n=2, seed=42, custom_tag="alpha")
    )
    assert spec.model_extra == {"target_n": 2, "seed": 42, "custom_tag": "alpha"}


@pytest.mark.parametrize("entities", [[], ["a"]])
def test_authoring_rejects_fewer_than_two_entities(entities: list[str]):
    with pytest.raises(ValidationError):
        WeightedExclusionSpec.model_validate(
            _authoring(entities=entities, conflicts=[], weights={e: 1.0 for e in entities})
        )


def test_authoring_rejects_duplicate_entities():
    with pytest.raises(ValidationError, match="duplicates"):
        WeightedExclusionSpec.model_validate(
            _authoring(entities=["a", "a"], conflicts=[], weights={"a": 1.0})
        )


@pytest.mark.parametrize("bad_conflict", [[], ["a"], ["a", "b", "c"]])
def test_authoring_rejects_invalid_conflict_arity(bad_conflict: list[str]):
    with pytest.raises(ValidationError, match="2-element"):
        WeightedExclusionSpec.model_validate(
            _authoring(entities=["a", "b", "c"], weights={"a": 1.0, "b": 1.0, "c": 1.0}, conflicts=[bad_conflict])
        )


def test_authoring_rejects_self_loop():
    with pytest.raises(ValidationError, match="self-loop"):
        WeightedExclusionSpec.model_validate(_authoring(conflicts=[["a", "a"]]))


def test_authoring_rejects_unknown_conflict_endpoint():
    with pytest.raises(ValidationError, match="not in entities"):
        WeightedExclusionSpec.model_validate(_authoring(conflicts=[["a", "z"]]))


@pytest.mark.parametrize(
    "conflicts",
    [
        [["a", "b"], ["b", "a"]],
        [["a", "b"], ["a", "b"]],
    ],
)
def test_authoring_rejects_undirected_duplicate_conflicts(conflicts: list[list[str]]):
    with pytest.raises(ValidationError, match="duplicate conflict"):
        WeightedExclusionSpec.model_validate(_authoring(conflicts=conflicts))


def test_authoring_rejects_missing_and_extra_weight_keys():
    with pytest.raises(ValidationError, match="missing="):
        WeightedExclusionSpec.model_validate(_authoring(weights={"a": 2.0}))
    with pytest.raises(ValidationError, match="extra="):
        WeightedExclusionSpec.model_validate(
            _authoring(weights={"a": 2.0, "b": 3.0, "c": 1.0})
        )


@pytest.mark.parametrize("bad_weight", [0, 0.0, -1.0])
def test_authoring_rejects_non_positive_weights(bad_weight: Any):
    with pytest.raises(ValidationError):
        WeightedExclusionSpec.model_validate(
            _authoring(weights={"a": bad_weight, "b": 3.0})
        )


def test_authoring_rejects_negative_budget():
    with pytest.raises(ValidationError):
        WeightedExclusionSpec.model_validate(_authoring(budget=-0.1))


@pytest.mark.parametrize(
    "bad_val",
    [True, False, "2.0", float("nan"), float("inf"), float("-inf")],
)
def test_authoring_rejects_bool_str_nonfinite_on_weights_and_budget(bad_val: Any):
    with pytest.raises(ValidationError):
        WeightedExclusionSpec.model_validate(
            _authoring(weights={"a": bad_val, "b": 3.0})
        )
    with pytest.raises(ValidationError):
        WeightedExclusionSpec.model_validate(_authoring(budget=bad_val))


# ---------------------------------------------------------------------------
# MinCutUnsatCertificate
# ---------------------------------------------------------------------------


def test_unsat_cert_valid_dense_and_sparse_and_empty_sides():
    # Dense flow with V_R: {} and explicit zero edge
    MinCutUnsatCertificate.model_validate(
        _unsat_cert(
            cut_weight=3.0,
            bipartition=[["a", "b"], ["c", "d"]],
            cut_partition=[["b"], ["a", "c", "d"]],
            flow_dict={"a": {"c": 3.0, "d": 0.0}, "b": {}, "c": {}, "d": {}},
        )
    )
    # Sparse flow omitting V_R and zero-flow keys
    MinCutUnsatCertificate.model_validate(
        _unsat_cert(
            cut_weight=3.0,
            bipartition=[["a", "b"], ["c", "d"]],
            cut_partition=[["b"], ["a", "c", "d"]],
            flow_dict={"a": {"c": 3.0}},
        )
    )
    # Empty S (cut_partition[0] == [])
    MinCutUnsatCertificate.model_validate(
        _unsat_cert(cut_partition=[[], ["a", "b"]])
    )
    # Empty T (cut_partition[1] == [])
    MinCutUnsatCertificate.model_validate(
        _unsat_cert(cut_partition=[["a", "b"], []])
    )


@pytest.mark.parametrize("bad_cw", [0, 0.0, -1.0])
def test_unsat_cert_rejects_non_positive_cut_weight(bad_cw: Any):
    with pytest.raises(ValidationError):
        MinCutUnsatCertificate.model_validate(
            _unsat_cert(cut_weight=bad_cw, flow_dict={"a": {"b": 0.0}})
        )


@pytest.mark.parametrize(
    "bad_bp",
    [
        [["a", "a"], ["b"]],
        [["a"], ["b", "b"]],
        [["a", "b"], ["b"]],
        [[], ["a", "b"]],
        [["a", "b"], []],
    ],
)
def test_unsat_cert_rejects_invalid_bipartition(bad_bp: list[list[str]]):
    with pytest.raises(ValidationError):
        MinCutUnsatCertificate.model_validate(_unsat_cert(bipartition=bad_bp))


@pytest.mark.parametrize(
    "bad_cp",
    [
        [["a", "a"], ["b"]],
        [["a"], ["b", "b"]],
        [["a"], ["a", "b"]],
        [["a"], []],
        [["a"], ["b", "z"]],
    ],
)
def test_unsat_cert_rejects_invalid_cut_partition(bad_cp: list[list[str]]):
    with pytest.raises(ValidationError):
        MinCutUnsatCertificate.model_validate(_unsat_cert(cut_partition=bad_cp))


@pytest.mark.parametrize("right_outflow", [{"a": 1.0}, {"a": 0.0}])
def test_unsat_cert_rejects_vr_nonempty_outflow(right_outflow: dict[str, float]):
    with pytest.raises(ValidationError, match="right-side"):
        MinCutUnsatCertificate.model_validate(
            _unsat_cert(flow_dict={"a": {"b": 2.0}, "b": right_outflow})
        )


def test_unsat_cert_rejects_unknown_flow_keys_and_vl_target():
    with pytest.raises(ValidationError, match="not in bipartition"):
        MinCutUnsatCertificate.model_validate(
            _unsat_cert(flow_dict={"a": {"b": 2.0}, "z": {}})
        )
    with pytest.raises(ValidationError, match="not in V_R"):
        MinCutUnsatCertificate.model_validate(
            _unsat_cert(flow_dict={"a": {"b": 1.0, "z": 1.0}})
        )
    with pytest.raises(ValidationError, match="not in V_R"):
        MinCutUnsatCertificate.model_validate(
            _unsat_cert(
                bipartition=[["a", "c"], ["b"]],
                cut_partition=[[], ["a", "b", "c"]],
                flow_dict={"a": {"c": 1.0, "b": 1.0}},
            )
        )


def test_unsat_cert_rejects_flow_sum_mismatch():
    with pytest.raises(ValidationError, match="total flow"):
        MinCutUnsatCertificate.model_validate(
            _unsat_cert(cut_weight=2.0, flow_dict={"a": {"b": 1.0}, "b": {}})
        )


def test_unsat_cert_rejects_negative_flow():
    with pytest.raises(ValidationError):
        MinCutUnsatCertificate.model_validate(
            _unsat_cert(flow_dict={"a": {"b": -1.0}, "b": {}})
        )


@pytest.mark.parametrize(
    "bad_val",
    [True, False, "2.0", float("nan"), float("inf"), float("-inf")],
)
def test_unsat_cert_rejects_bool_str_nonfinite(bad_val: Any):
    with pytest.raises(ValidationError):
        MinCutUnsatCertificate.model_validate(_unsat_cert(cut_weight=bad_val))
    with pytest.raises(ValidationError):
        MinCutUnsatCertificate.model_validate(
            _unsat_cert(flow_dict={"a": {"b": bad_val}, "b": {}})
        )


# ---------------------------------------------------------------------------
# WeightedExclusionSatCertificate
# ---------------------------------------------------------------------------


def test_sat_cert_valid_positive_and_empty_cover():
    WeightedExclusionSatCertificate.model_validate(_sat_cert())
    WeightedExclusionSatCertificate.model_validate(_sat_cert(cover_weight=2))
    WeightedExclusionSatCertificate.model_validate(
        _sat_cert(cover=[], cover_weight=0.0)
    )


def test_sat_cert_rejects_duplicate_cover():
    with pytest.raises(ValidationError, match="duplicate"):
        WeightedExclusionSatCertificate.model_validate(
            _sat_cert(cover=["a", "a"])
        )


def test_sat_cert_rejects_empty_cover_with_nonzero_weight():
    with pytest.raises(ValidationError, match="empty cover requires"):
        WeightedExclusionSatCertificate.model_validate(
            _sat_cert(cover=[], cover_weight=1.0)
        )


def test_sat_cert_rejects_nonempty_cover_with_zero_weight():
    with pytest.raises(ValidationError, match="non-empty cover requires"):
        WeightedExclusionSatCertificate.model_validate(
            _sat_cert(cover=["a"], cover_weight=0.0)
        )


def test_sat_cert_rejects_negative_cover_weight():
    with pytest.raises(ValidationError):
        WeightedExclusionSatCertificate.model_validate(
            _sat_cert(cover_weight=-1.0)
        )


@pytest.mark.parametrize(
    "bad_val",
    [True, False, "2.0", float("nan"), float("inf"), float("-inf")],
)
def test_sat_cert_rejects_bool_str_nonfinite(bad_val: Any):
    with pytest.raises(ValidationError):
        WeightedExclusionSatCertificate.model_validate(
            _sat_cert(cover_weight=bad_val)
        )


# ---------------------------------------------------------------------------
# WeightedExclusionUnitResult
# ---------------------------------------------------------------------------


def test_unit_result_valid_sat_unsat_and_empty_conflicts():
    WeightedExclusionUnitResult.model_validate(_unit_sat())
    WeightedExclusionUnitResult.model_validate(_unit_unsat())
    WeightedExclusionUnitResult.model_validate(
        _unit_sat(
            cut_weight=0.0,
            Cut_weight=0.0,
            cover=[],
            bipartition=[["a", "b"], []],
            flow_dict={},
        )
    )


def test_unit_result_rejects_dual_and_zero_certificates():
    with pytest.raises(ValidationError, match="exactly one"):
        WeightedExclusionUnitResult.model_validate(
            _unit_sat(unsat_certificate=_unsat_cert())
        )
    with pytest.raises(ValidationError, match="exactly one"):
        WeightedExclusionUnitResult.model_validate(
            _unit_sat(sat_certificate=None, unsat_certificate=None)
        )


def test_unit_result_sat_rejects_missing_mismatched_and_invalid_fields():
    with pytest.raises(ValidationError, match="Cut_weight required"):
        WeightedExclusionUnitResult.model_validate(_unit_sat(Cut_weight=None))
    with pytest.raises(ValidationError, match="cover required"):
        WeightedExclusionUnitResult.model_validate(_unit_sat(cover=None))
    with pytest.raises(ValidationError, match="Cut_weight"):
        WeightedExclusionUnitResult.model_validate(_unit_sat(Cut_weight=1.5))
    with pytest.raises(ValidationError, match="duplicate"):
        WeightedExclusionUnitResult.model_validate(_unit_sat(cover=["a", "a"]))
    with pytest.raises(ValidationError, match="unknown entities"):
        WeightedExclusionUnitResult.model_validate(_unit_sat(cover=["z"]))
    with pytest.raises(ValidationError, match="empty cover iff"):
        WeightedExclusionUnitResult.model_validate(_unit_sat(cover=[]))
    with pytest.raises(ValidationError, match="empty cover iff"):
        WeightedExclusionUnitResult.model_validate(
            _unit_sat(cut_weight=0.0, Cut_weight=0.0, cover=["a"], flow_dict={})
        )
    with pytest.raises(ValidationError, match="total flow"):
        WeightedExclusionUnitResult.model_validate(
            _unit_sat(flow_dict={"a": {"b": 1.0}, "b": {}})
        )


def test_unit_result_unsat_rejects_nonnull_sat_fields_and_mismatches():
    with pytest.raises(ValidationError, match="Cut_weight must be None"):
        WeightedExclusionUnitResult.model_validate(_unit_unsat(Cut_weight=2.0))
    with pytest.raises(ValidationError, match="cover must be None"):
        WeightedExclusionUnitResult.model_validate(_unit_unsat(cover=["a"]))
    with pytest.raises(ValidationError, match="cut_weight must be > 0"):
        WeightedExclusionUnitResult.model_validate(_unit_unsat(cut_weight=0.0))
    with pytest.raises(ValidationError, match="unsat_certificate.cut_weight"):
        WeightedExclusionUnitResult.model_validate(_unit_unsat(cut_weight=3.0))
    with pytest.raises(ValidationError, match="bipartition mismatch"):
        WeightedExclusionUnitResult.model_validate(
            _unit_unsat(bipartition=[["b"], ["a"]])
        )
    with pytest.raises(ValidationError, match="flow_dict mismatch"):
        WeightedExclusionUnitResult.model_validate(
            _unit_unsat(flow_dict={"a": {"b": 1.0}, "b": {}})
        )


@pytest.mark.parametrize(
    "bad_bp",
    [None, [], [["a"]], [["a"], ["b"], ["c"]], [["a", "a"], ["b"]], [["a", "b"], ["b"]]],
)
def test_unit_result_rejects_invalid_bipartition(bad_bp: Any):
    with pytest.raises(ValidationError):
        WeightedExclusionUnitResult.model_validate(_unit_sat(bipartition=bad_bp))


# ---------------------------------------------------------------------------
# CertifiedWeightedExclusionSpec - Valid cases
# ---------------------------------------------------------------------------


def test_certified_valid_sat_and_catalog_name():
    CertifiedWeightedExclusionSpec.model_validate(_certified_sat())
    CertifiedWeightedExclusionSpec.model_validate(
        _certified_sat(name="pair_minimal_sat", flow_dict={"a": {"b": 2.0}})
    )


def test_certified_valid_unsat_dense_and_sparse():
    CertifiedWeightedExclusionSpec.model_validate(_certified_unsat())
    sparse_flow = {"a": {"b": 2.0}}
    CertifiedWeightedExclusionSpec.model_validate(
        _certified_unsat(
            flow_dict=sparse_flow,
            unsat_certificate=_unsat_cert(flow_dict=sparse_flow),
        )
    )
    # Cross-representation equivalence: dense top-level vs sparse cert
    CertifiedWeightedExclusionSpec.model_validate(
        _certified_unsat(
            flow_dict={"a": {"b": 2.0}, "b": {}},
            unsat_certificate=_unsat_cert(flow_dict={"a": {"b": 2.0}}),
        )
    )


def test_certified_valid_unsat_empty_s_and_empty_t():
    # Empty S: C* = V_L = {"a"}
    flow_l = {"a": {"b": 0.5, "c": 0.5}, "b": {}, "c": {}}
    CertifiedWeightedExclusionSpec.model_validate(
        _certified_unsat(
            entities=["a", "b", "c"],
            conflicts=[["a", "b"], ["a", "c"]],
            weights={"a": 1.0, "b": 2.0, "c": 2.0},
            budget=0.5,
            cut_weight=1.0,
            bipartition=[["a"], ["b", "c"]],
            cut_partition=[[], ["a", "b", "c"]],
            flow_dict=flow_l,
            unsat_certificate=_unsat_cert(
                cut_weight=1.0,
                bipartition=[["a"], ["b", "c"]],
                cut_partition=[[], ["a", "b", "c"]],
                flow_dict=flow_l,
            ),
            n=3,
        )
    )
    # Empty T: C* = V_R = {"c"}
    flow_r = {"a": {"c": 0.5}, "b": {"c": 0.5}, "c": {}}
    CertifiedWeightedExclusionSpec.model_validate(
        _certified_unsat(
            entities=["a", "b", "c"],
            conflicts=[["a", "c"], ["b", "c"]],
            weights={"a": 2.0, "b": 2.0, "c": 1.0},
            budget=0.5,
            cut_weight=1.0,
            bipartition=[["a", "b"], ["c"]],
            cut_partition=[["a", "b", "c"], []],
            flow_dict=flow_r,
            unsat_certificate=_unsat_cert(
                cut_weight=1.0,
                bipartition=[["a", "b"], ["c"]],
                cut_partition=[["a", "b", "c"], []],
                flow_dict=flow_r,
            ),
            n=3,
        )
    )


def test_certified_valid_empty_conflicts_sat():
    CertifiedWeightedExclusionSpec.model_validate(
        _certified_sat(
            conflicts=[],
            budget=0.0,
            cut_weight=0.0,
            cover=[],
            bipartition=[["a", "b"], []],
            flow_dict={},
            sat_certificate=_sat_cert(cover=[], cover_weight=0.0),
        )
    )


def test_certified_extra_forbid_rejects_unknown_field():
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        CertifiedWeightedExclusionSpec.model_validate(
            _certified_sat(unknown_field="forged")
        )


# ---------------------------------------------------------------------------
# CertifiedWeightedExclusionSpec - Bipartition & UNSAT proof forgeries
# ---------------------------------------------------------------------------


def test_certified_rejects_non_bipartite_k3_on_sat():
    with pytest.raises(ValidationError, match="does not cross bipartition"):
        CertifiedWeightedExclusionSpec.model_validate(
            _certified_sat(
                entities=["a", "b", "c"],
                conflicts=[["a", "b"], ["b", "c"], ["a", "c"]],
                weights={"a": 1.0, "b": 1.0, "c": 1.0},
                budget=2.0,
                cut_weight=2.0,
                cover=["a", "b"],
                bipartition=[["a", "b"], ["c"]],
                sat_certificate=_sat_cert(cover=["a", "b"], cover_weight=2.0),
                n=3,
            )
        )


@pytest.mark.parametrize(
    "bad_bp",
    [
        [["a"], []],
        [["a"], ["b", "z"]],
        [["a", "b"], ["b"]],
        [["a", "a"], ["b"]],
    ],
)
def test_certified_rejects_bad_bipartition(bad_bp: list[list[str]]):
    with pytest.raises(ValidationError):
        CertifiedWeightedExclusionSpec.model_validate(
            _certified_sat(bipartition=bad_bp)
        )


def test_certified_rejects_forged_unsat_empty_partitions():
    with pytest.raises(ValidationError):
        CertifiedWeightedExclusionSpec.model_validate(
            {
                "theory": "weighted_exclusion",
                "entities": ["a", "b", "c", "d"],
                "conflicts": [["a", "c"], ["a", "d"], ["b", "c"], ["b", "d"]],
                "weights": {"a": 1.0, "b": 1.0, "c": 1.0, "d": 1.0},
                "budget": 10.0,
                "cut_weight": 999.0,
                "sat": False,
                "bipartition": [[], []],
                "cut_partition": [[], []],
                "flow_dict": {"a": {"b": -500.0}},
                "unsat_certificate": {
                    "type": "min_cut",
                    "cut_weight": 999.0,
                    "bipartition": [[], []],
                    "cut_partition": [[], []],
                    "flow_dict": {},
                    "proof": "forged",
                    "argument": "forged",
                },
            }
        )


@pytest.mark.parametrize(
    "bad_cp",
    [
        [["a"], []],
        [["a"], ["a", "b"]],
        [["a", "a"], ["b"]],
    ],
)
def test_certified_rejects_bad_unsat_cut_partition(bad_cp: list[list[str]]):
    with pytest.raises(ValidationError):
        CertifiedWeightedExclusionSpec.model_validate(
            _certified_unsat(
                cut_partition=bad_cp,
                unsat_certificate=_unsat_cert(cut_partition=bad_cp),
            )
        )


def test_certified_rejects_unsat_c_star_leaving_conflict_uncovered():
    # cut_partition = [["a"], ["b"]] => C* = (V_L & T) | (V_R & S) = empty
    with pytest.raises(ValidationError, match="does not cover conflict"):
        CertifiedWeightedExclusionSpec.model_validate(
            _certified_unsat(
                cut_partition=[["a"], ["b"]],
                unsat_certificate=_unsat_cert(cut_partition=[["a"], ["b"]]),
            )
        )


def test_certified_rejects_unsat_c_star_weight_mismatch():
    # cut_partition = [["a", "b"], []] => C* = {"b"} has weight 3.0 != cut_weight 2.0
    with pytest.raises(ValidationError, match="reconstructed C\\* weight"):
        CertifiedWeightedExclusionSpec.model_validate(
            _certified_unsat(
                cut_partition=[["a", "b"], []],
                unsat_certificate=_unsat_cert(cut_partition=[["a", "b"], []]),
            )
        )


def test_certified_rejects_unsat_non_conflict_flow_edge():
    # K_{2,2} missing edge (a, d); flow placed on non-conflict (a, d)
    flow = {"a": {"c": 0.5, "d": 0.5}, "b": {"d": 1.0}, "c": {}, "d": {}}
    with pytest.raises(ValidationError, match="not a declared conflict"):
        CertifiedWeightedExclusionSpec.model_validate(
            _certified_unsat(
                entities=["a", "b", "c", "d"],
                conflicts=[["a", "c"], ["b", "c"], ["b", "d"]],
                weights={"a": 1.0, "b": 1.0, "c": 2.0, "d": 2.0},
                budget=1.0,
                cut_weight=2.0,
                bipartition=[["a", "b"], ["c", "d"]],
                cut_partition=[[], ["a", "b", "c", "d"]],
                flow_dict=flow,
                unsat_certificate=_unsat_cert(
                    cut_weight=2.0,
                    bipartition=[["a", "b"], ["c", "d"]],
                    cut_partition=[[], ["a", "b", "c", "d"]],
                    flow_dict=flow,
                ),
                n=4,
            )
        )


def test_certified_rejects_unsat_vr_outflow():
    flow = {"a": {"b": 2.0}, "b": {"a": 1.0}}
    with pytest.raises(ValidationError, match="right-side"):
        CertifiedWeightedExclusionSpec.model_validate(
            _certified_unsat(
                flow_dict=flow,
                unsat_certificate=_unsat_cert(flow_dict=flow),
            )
        )


def test_certified_rejects_unsat_vertex_capacity_exceeded():
    # C* = V_R = {"b", "c"} gives w(C*) = 1.6, while out(a) = 1.6 > w(a) = 1.0
    flow_out = {"a": {"b": 0.8, "c": 0.8}, "b": {}, "c": {}}
    with pytest.raises(ValidationError, match="outflow from 'a'"):
        CertifiedWeightedExclusionSpec.model_validate(
            _certified_unsat(
                entities=["a", "b", "c"],
                conflicts=[["a", "b"], ["a", "c"]],
                weights={"a": 1.0, "b": 0.8, "c": 0.8},
                budget=0.5,
                cut_weight=1.6,
                bipartition=[["a"], ["b", "c"]],
                cut_partition=[["a", "b", "c"], []],
                flow_dict=flow_out,
                unsat_certificate=_unsat_cert(
                    cut_weight=1.6,
                    bipartition=[["a"], ["b", "c"]],
                    cut_partition=[["a", "b", "c"], []],
                    flow_dict=flow_out,
                ),
                n=3,
            )
        )

    # C* = V_L = {"a", "b"} gives w(C*) = 1.6, while in(c) = 1.6 > w(c) = 1.0
    flow_in = {"a": {"c": 0.8}, "b": {"c": 0.8}, "c": {}}
    with pytest.raises(ValidationError, match="inflow to 'c'"):
        CertifiedWeightedExclusionSpec.model_validate(
            _certified_unsat(
                entities=["a", "b", "c"],
                conflicts=[["a", "c"], ["b", "c"]],
                weights={"a": 0.8, "b": 0.8, "c": 1.0},
                budget=0.5,
                cut_weight=1.6,
                bipartition=[["a", "b"], ["c"]],
                cut_partition=[[], ["a", "b", "c"]],
                flow_dict=flow_in,
                unsat_certificate=_unsat_cert(
                    cut_weight=1.6,
                    bipartition=[["a", "b"], ["c"]],
                    cut_partition=[[], ["a", "b", "c"]],
                    flow_dict=flow_in,
                ),
                n=3,
            )
        )


def test_certified_rejects_unsat_flow_sum_mismatch():
    flow = {"a": {"b": 1.0}, "b": {}}
    with pytest.raises(ValidationError, match="total flow"):
        CertifiedWeightedExclusionSpec.model_validate(
            _certified_unsat(
                flow_dict=flow,
                unsat_certificate=_unsat_cert(flow_dict=flow),
            )
        )


def test_certified_rejects_unsat_flow_dict_cert_mismatch():
    # Two valid flow_dicts that sum to 2.0 on K_{2,2}, but disagree on edges
    flow1 = {"a": {"c": 1.0, "d": 0.0}, "b": {"c": 0.0, "d": 1.0}, "c": {}, "d": {}}
    flow2 = {"a": {"c": 0.0, "d": 1.0}, "b": {"c": 1.0, "d": 0.0}, "c": {}, "d": {}}
    with pytest.raises(ValidationError, match="flow_dict mismatch"):
        CertifiedWeightedExclusionSpec.model_validate(
            _certified_unsat(
                entities=["a", "b", "c", "d"],
                conflicts=[["a", "c"], ["a", "d"], ["b", "c"], ["b", "d"]],
                weights={"a": 1.0, "b": 1.0, "c": 2.0, "d": 2.0},
                budget=1.0,
                cut_weight=2.0,
                bipartition=[["a", "b"], ["c", "d"]],
                cut_partition=[[], ["a", "b", "c", "d"]],
                flow_dict=flow1,
                unsat_certificate=_unsat_cert(
                    cut_weight=2.0,
                    bipartition=[["a", "b"], ["c", "d"]],
                    cut_partition=[[], ["a", "b", "c", "d"]],
                    flow_dict=flow2,
                ),
                n=4,
            )
        )


# ---------------------------------------------------------------------------
# CertifiedWeightedExclusionSpec - Non-finite floats
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_num", [float("nan"), float("inf"), float("-inf")])
def test_certified_rejects_nonfinite_floats(bad_num: float):
    with pytest.raises(ValidationError):
        CertifiedWeightedExclusionSpec.model_validate(
            _certified_sat(weights={"a": bad_num, "b": 3.0})
        )
    with pytest.raises(ValidationError):
        CertifiedWeightedExclusionSpec.model_validate(_certified_sat(budget=bad_num))
    with pytest.raises(ValidationError):
        CertifiedWeightedExclusionSpec.model_validate(
            _certified_sat(cut_weight=bad_num)
        )
    with pytest.raises(ValidationError):
        CertifiedWeightedExclusionSpec.model_validate(
            _certified_sat(sat_certificate=_sat_cert(cover_weight=bad_num))
        )
    with pytest.raises(ValidationError):
        CertifiedWeightedExclusionSpec.model_validate(
            _certified_unsat(flow_dict={"a": {"b": bad_num}, "b": {}})
        )


def test_certified_rejects_nan_counterexample():
    with pytest.raises(ValidationError):
        CertifiedWeightedExclusionSpec.model_validate(
            {
                "theory": "weighted_exclusion",
                "entities": ["a", "b"],
                "conflicts": [["a", "b"]],
                "weights": {"a": float("nan"), "b": 1.0},
                "budget": 0.0,
                "cut_weight": 42.0,
                "sat": True,
                "cover": ["a"],
                "bipartition": [["a"], ["b"]],
                "sat_certificate": {
                    "type": "min_cover",
                    "cover": ["a"],
                    "cover_weight": float("nan"),
                    "proof": "forged",
                },
            }
        )


# ---------------------------------------------------------------------------
# CertifiedWeightedExclusionSpec - Duplicate entities in cover
# ---------------------------------------------------------------------------


def test_certified_rejects_duplicate_cover_counterexample():
    with pytest.raises(ValidationError, match="duplicate"):
        CertifiedWeightedExclusionSpec.model_validate(
            {
                "theory": "weighted_exclusion",
                "entities": ["a", "b"],
                "conflicts": [["a", "b"]],
                "weights": {"a": 1.0, "b": 5.0},
                "budget": 2.0,
                "cut_weight": 2.0,
                "sat": True,
                "cover": ["a", "a"],
                "bipartition": [["a"], ["b"]],
                "flow_dict": {"a": {"b": 1.0}, "b": {}},
                "sat_certificate": {
                    "type": "min_cover",
                    "cover": ["a", "a"],
                    "cover_weight": 2.0,
                    "proof": "forged",
                },
            }
        )


def test_certified_rejects_unknown_cover_entity():
    with pytest.raises(ValidationError, match="unknown entities"):
        CertifiedWeightedExclusionSpec.model_validate(_certified_sat(cover=["z"]))


# ---------------------------------------------------------------------------
# CertifiedWeightedExclusionSpec - Empty-conflict baseline consistency
# ---------------------------------------------------------------------------


def test_certified_rejects_nonempty_cover_on_empty_conflicts():
    with pytest.raises(ValidationError, match="empty conflict graph"):
        CertifiedWeightedExclusionSpec.model_validate(
            _certified_sat(
                conflicts=[],
                weights={"a": 1.0, "b": 1.0},
                budget=1.0,
                cut_weight=1.0,
                cover=["a"],
                bipartition=[["a", "b"], []],
                flow_dict={},
                sat_certificate=_sat_cert(cover=["a"], cover_weight=1.0),
            )
        )


def test_certified_rejects_zero_cut_weight_on_nonempty_conflicts():
    with pytest.raises(ValidationError, match="non-empty conflict graph"):
        CertifiedWeightedExclusionSpec.model_validate(
            _certified_sat(
                cut_weight=0.0,
                cover=[],
                flow_dict={},
                sat_certificate=_sat_cert(cover=[], cover_weight=0.0),
            )
        )


def test_certified_rejects_unsat_on_empty_conflicts():
    with pytest.raises(ValidationError, match="empty conflict graph must have sat=True"):
        CertifiedWeightedExclusionSpec.model_validate(
            _certified_unsat(
                conflicts=[],
                budget=0.0,
                cut_weight=1.0,
                bipartition=[["a", "b"], []],
            )
        )


def test_certified_accepts_solver_empty_conflict_output():
    spec = {
        "theory": "weighted_exclusion",
        "entities": ["a", "b"],
        "conflicts": [],
        "weights": {"a": 1.0, "b": 2.0},
        "budget": 0.0,
    }
    res = WeightedExclusionTheory().solve(spec)
    assert res.sat is True
    unit = WeightedExclusionUnitResult.model_validate(res.formal_record)
    assert unit.cover == []
    assert unit.cut_weight == 0.0
    CertifiedWeightedExclusionSpec.model_validate(
        {
            **spec,
            "cut_weight": res.formal_record["cut_weight"],
            "sat": res.sat,
            "cover": res.formal_record["cover"],
            "bipartition": res.formal_record["bipartition"],
            "flow_dict": res.formal_record["flow_dict"],
            "sat_certificate": {
                "type": "min_cover",
                "cover": res.formal_record["cover"],
                "cover_weight": res.formal_record["cut_weight"],
                "proof": "No conflicts exist.",
            },
            "unsat_certificate": None,
        }
    )


# ---------------------------------------------------------------------------
# CertifiedWeightedExclusionSpec - Bool and string coercion rejections
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_val", [True, False, "2.0"])
def test_certified_rejects_bool_and_str_on_numeric_fields(bad_val: Any):
    with pytest.raises(ValidationError):
        CertifiedWeightedExclusionSpec.model_validate(
            _certified_sat(weights={"a": bad_val, "b": 3.0})
        )
    with pytest.raises(ValidationError):
        CertifiedWeightedExclusionSpec.model_validate(_certified_sat(budget=bad_val))
    with pytest.raises(ValidationError):
        CertifiedWeightedExclusionSpec.model_validate(
            _certified_sat(cut_weight=bad_val)
        )
    with pytest.raises(ValidationError):
        CertifiedWeightedExclusionSpec.model_validate(
            _certified_sat(sat_certificate=_sat_cert(cover_weight=bad_val))
        )
    with pytest.raises(ValidationError):
        CertifiedWeightedExclusionSpec.model_validate(
            _certified_unsat(flow_dict={"a": {"b": bad_val}, "b": {}})
        )


@pytest.mark.parametrize("bad_sat", [1, 0, "true", "false"])
def test_certified_rejects_non_bool_sat(bad_sat: Any):
    with pytest.raises(ValidationError):
        CertifiedWeightedExclusionSpec.model_validate(_certified_sat(sat=bad_sat))


def test_certified_rejects_bool_on_n():
    with pytest.raises(ValidationError):
        CertifiedWeightedExclusionSpec.model_validate(_certified_sat(n=True))


# ---------------------------------------------------------------------------
# CertifiedWeightedExclusionSpec - Boundary exactness & large weights
# ---------------------------------------------------------------------------


def test_certified_tight_unsat_point_one_plus_point_two_accepted():
    cw = 0.1 + 0.2
    flow = {"a": {"c": 0.1}, "b": {"c": 0.2}, "c": {}}
    CertifiedWeightedExclusionSpec.model_validate(
        _certified_unsat(
            entities=["a", "b", "c"],
            conflicts=[["a", "c"], ["b", "c"]],
            weights={"a": 0.1, "b": 0.2, "c": 1.0},
            budget=0.3,
            cut_weight=cw,
            bipartition=[["a", "b"], ["c"]],
            cut_partition=[[], ["a", "b", "c"]],
            flow_dict=flow,
            unsat_certificate=_unsat_cert(
                cut_weight=cw,
                bipartition=[["a", "b"], ["c"]],
                cut_partition=[[], ["a", "b", "c"]],
                flow_dict=flow,
            ),
            n=3,
        )
    )


def test_certified_tight_sat_budget_below_cut_weight_rejected():
    with pytest.raises(ValidationError, match="exceeds budget"):
        CertifiedWeightedExclusionSpec.model_validate(
            _certified_sat(
                weights={"a": 1.0, "b": 2.0},
                cut_weight=1.0,
                budget=1.0 - 5e-10,
                flow_dict={"a": {"b": 1.0}, "b": {}},
                sat_certificate=_sat_cert(cover=["a"], cover_weight=1.0),
            )
        )


def test_certified_large_weights_pass_isclose():
    third = 1e12 / 3.0
    total_cw = 1e12
    # Sum of three thirds (999999999999.9999) differs from 1e12 by ~1.2e-4 > 1e-9,
    # so only relative tolerance math.isclose accepts it.
    CertifiedWeightedExclusionSpec.model_validate(
        _certified_sat(
            entities=["a", "b", "c", "d"],
            conflicts=[["a", "d"], ["b", "d"], ["c", "d"]],
            weights={"a": third, "b": third, "c": third, "d": 1e13},
            budget=total_cw,
            cut_weight=total_cw,
            cover=["a", "b", "c"],
            bipartition=[["a", "b", "c"], ["d"]],
            flow_dict={"a": {"d": third}, "b": {"d": third}, "c": {"d": third}, "d": {}},
            sat_certificate=_sat_cert(cover=["a", "b", "c"], cover_weight=total_cw),
            n=4,
        )
    )


# ---------------------------------------------------------------------------
# CertifiedWeightedExclusionSpec - Order-invariant partitions
# ---------------------------------------------------------------------------


def test_certified_permuted_entity_order_accepted():
    flow = {"a": {"c": 1.0}, "b": {"d": 1.0}, "c": {}, "d": {}}
    CertifiedWeightedExclusionSpec.model_validate(
        _certified_unsat(
            entities=["a", "b", "c", "d"],
            conflicts=[["a", "c"], ["b", "d"]],
            weights={"a": 1.0, "b": 1.0, "c": 2.0, "d": 2.0},
            budget=1.0,
            cut_weight=2.0,
            bipartition=[["a", "b"], ["c", "d"]],
            cut_partition=[[], ["a", "b", "c", "d"]],
            flow_dict=flow,
            unsat_certificate=_unsat_cert(
                cut_weight=2.0,
                bipartition=[["b", "a"], ["d", "c"]],
                cut_partition=[[], ["d", "c", "b", "a"]],
                flow_dict=flow,
            ),
            n=4,
        )
    )


def test_certified_swapped_partition_sides_rejected():
    with pytest.raises(ValidationError, match="bipartition mismatch"):
        CertifiedWeightedExclusionSpec.model_validate(
            _certified_unsat(
                unsat_certificate=_unsat_cert(
                    bipartition=[["b"], ["a"]],
                    flow_dict={"b": {"a": 2.0}, "a": {}},
                )
            )
        )
    with pytest.raises(ValidationError, match="cut_partition mismatch"):
        CertifiedWeightedExclusionSpec.model_validate(
            _certified_unsat(
                unsat_certificate=_unsat_cert(cut_partition=[["a", "b"], []])
            )
        )


# ---------------------------------------------------------------------------
# CertifiedWeightedExclusionSpec - Required bipartition
# ---------------------------------------------------------------------------


def test_certified_rejects_missing_or_null_bipartition():
    spec_missing = _certified_sat()
    del spec_missing["bipartition"]
    with pytest.raises(ValidationError):
        CertifiedWeightedExclusionSpec.model_validate(spec_missing)
    with pytest.raises(ValidationError):
        CertifiedWeightedExclusionSpec.model_validate(_certified_sat(bipartition=None))


# ---------------------------------------------------------------------------
# CertifiedWeightedExclusionSpec - Exact SAT optimality via flow_dict
# ---------------------------------------------------------------------------


def test_certified_rejects_suboptimal_heavy_side_cover():
    with pytest.raises(ValidationError, match="suboptimal cover weight"):
        CertifiedWeightedExclusionSpec.model_validate(
            _certified_sat(
                entities=["a", "b", "c", "d"],
                conflicts=[["a", "c"], ["a", "d"], ["b", "c"], ["b", "d"]],
                weights={"a": 3.0, "b": 3.0, "c": 1.0, "d": 1.0},
                budget=6.0,
                cut_weight=6.0,
                cover=["a", "b"],
                bipartition=[["a", "b"], ["c", "d"]],
                flow_dict={"a": {"c": 1.0}, "b": {"d": 1.0}, "c": {}, "d": {}},
                sat_certificate=_sat_cert(cover=["a", "b"], cover_weight=6.0),
                n=4,
            )
        )


def test_certified_rejects_isolated_degree_zero_entity_in_cover():
    with pytest.raises(ValidationError, match="isolated degree-0"):
        CertifiedWeightedExclusionSpec.model_validate(
            _certified_sat(
                entities=["a", "b", "iso"],
                conflicts=[["a", "b"]],
                weights={"a": 2.0, "b": 3.0, "iso": 0.5},
                budget=3.0,
                cut_weight=2.5,
                cover=["a", "iso"],
                bipartition=[["a", "iso"], ["b"]],
                flow_dict={"a": {"b": 2.0}, "iso": {}, "b": {}},
                sat_certificate=_sat_cert(cover=["a", "iso"], cover_weight=2.5),
                n=3,
            )
        )


def test_certified_rejects_suboptimal_cover_and_forged_sat_flow():
    # Path a-b-c-d with weights a:3, b:1, c:1, d:3 -> true tau_w = 2.0 via ["b", "c"].
    # Forgery claims cover=["a", "c"] (weight 4.0 == min(w(V_L), w(V_R)) and no isolated
    # vertices, so a side-weight bound alone would miss it). Flow validation rejects it with
    # both true max-flow (|f*| = 2 != 4) and over-capacity forged flow (|f*| = 4 > cap).
    with pytest.raises(ValidationError, match="total flow"):
        CertifiedWeightedExclusionSpec.model_validate(
            _certified_sat(
                entities=["a", "b", "c", "d"],
                conflicts=[["a", "b"], ["b", "c"], ["c", "d"]],
                weights={"a": 3.0, "b": 1.0, "c": 1.0, "d": 3.0},
                budget=4.0,
                cut_weight=4.0,
                cover=["a", "c"],
                bipartition=[["a", "c"], ["b", "d"]],
                flow_dict={"a": {"b": 1.0}, "c": {"d": 1.0}, "b": {}, "d": {}},
                sat_certificate=_sat_cert(cover=["a", "c"], cover_weight=4.0),
                n=4,
            )
        )
    with pytest.raises(ValidationError, match="exceeds weight"):
        CertifiedWeightedExclusionSpec.model_validate(
            _certified_sat(
                entities=["a", "b", "c", "d"],
                conflicts=[["a", "b"], ["b", "c"], ["c", "d"]],
                weights={"a": 3.0, "b": 1.0, "c": 1.0, "d": 3.0},
                budget=4.0,
                cut_weight=4.0,
                cover=["a", "c"],
                bipartition=[["a", "c"], ["b", "d"]],
                flow_dict={"a": {"b": 3.0}, "c": {"d": 1.0}, "b": {}, "d": {}},
                sat_certificate=_sat_cert(cover=["a", "c"], cover_weight=4.0),
                n=4,
            )
        )
    # Non-conflict edge on SAT flow_dict
    with pytest.raises(ValidationError, match="not a declared conflict"):
        CertifiedWeightedExclusionSpec.model_validate(
            _certified_sat(
                entities=["a", "b", "c", "d"],
                conflicts=[["a", "b"], ["b", "c"], ["c", "d"]],
                weights={"a": 1.0, "b": 1.0, "c": 1.0, "d": 1.0},
                budget=2.0,
                cut_weight=2.0,
                cover=["b", "c"],
                bipartition=[["a", "c"], ["b", "d"]],
                flow_dict={"a": {"d": 1.0}, "c": {"b": 1.0}, "b": {}, "d": {}},
                sat_certificate=_sat_cert(cover=["b", "c"], cover_weight=2.0),
                n=4,
            )
        )
    # Right-side outflow on SAT flow_dict
    with pytest.raises(ValidationError, match="must not have outgoing flow"):
        CertifiedWeightedExclusionSpec.model_validate(
            _certified_sat(flow_dict={"a": {"b": 2.0}, "b": {"a": 0.0}})
        )


# ---------------------------------------------------------------------------
# CertifiedWeightedExclusionSpec - Entity count & modality linkage checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_n", [1, 3])
def test_certified_rejects_invalid_n(bad_n: int):
    with pytest.raises(ValidationError):
        CertifiedWeightedExclusionSpec.model_validate(_certified_sat(n=bad_n))


def test_certified_sat_and_unsat_gating_and_linkage_rejections():
    # SAT gating failures
    with pytest.raises(ValidationError, match="cover required"):
        CertifiedWeightedExclusionSpec.model_validate(_certified_sat(cover=None))
    with pytest.raises(ValidationError, match="cut_partition must be None"):
        CertifiedWeightedExclusionSpec.model_validate(
            _certified_sat(cut_partition=[[], ["a", "b"]])
        )
    with pytest.raises(ValidationError):
        CertifiedWeightedExclusionSpec.model_validate(_certified_sat(flow_dict=None))
    with pytest.raises(ValidationError, match="sat_certificate required"):
        CertifiedWeightedExclusionSpec.model_validate(
            _certified_sat(sat_certificate=None)
        )
    with pytest.raises(ValidationError, match="unsat_certificate must be None"):
        CertifiedWeightedExclusionSpec.model_validate(
            _certified_sat(unsat_certificate=_unsat_cert())
        )
    with pytest.raises(ValidationError, match="not covered by cover"):
        CertifiedWeightedExclusionSpec.model_validate(
            _certified_sat(
                entities=["a", "b", "c"],
                conflicts=[["a", "b"], ["a", "c"]],
                weights={"a": 5.0, "b": 1.0, "c": 1.0},
                budget=5.0,
                cut_weight=1.0,
                cover=["b"],
                bipartition=[["a"], ["b", "c"]],
                flow_dict={"a": {"b": 1.0}, "b": {}, "c": {}},
                sat_certificate=_sat_cert(cover=["b"], cover_weight=1.0),
                n=3,
            )
        )
    with pytest.raises(ValidationError, match="!= sat_certificate.cover"):
        CertifiedWeightedExclusionSpec.model_validate(
            _certified_sat(
                weights={"a": 2.0, "b": 2.0},
                sat_certificate=_sat_cert(cover=["b"], cover_weight=2.0),
            )
        )

    # UNSAT gating failures
    with pytest.raises(ValidationError, match="budget < cut_weight"):
        CertifiedWeightedExclusionSpec.model_validate(_certified_unsat(budget=2.0))
    with pytest.raises(ValidationError, match="cover must be None"):
        CertifiedWeightedExclusionSpec.model_validate(_certified_unsat(cover=["a"]))
    with pytest.raises(ValidationError, match="cut_partition required"):
        CertifiedWeightedExclusionSpec.model_validate(
            _certified_unsat(cut_partition=None)
        )
    with pytest.raises(ValidationError):
        CertifiedWeightedExclusionSpec.model_validate(_certified_unsat(flow_dict=None))
    with pytest.raises(ValidationError, match="unsat_certificate required"):
        CertifiedWeightedExclusionSpec.model_validate(
            _certified_unsat(unsat_certificate=None)
        )
    with pytest.raises(ValidationError, match="sat_certificate must be None"):
        CertifiedWeightedExclusionSpec.model_validate(
            _certified_unsat(sat_certificate=_sat_cert())
        )
    with pytest.raises(ValidationError, match="unsat_certificate.cut_weight"):
        CertifiedWeightedExclusionSpec.model_validate(
            _certified_unsat(unsat_certificate=_unsat_cert(cut_weight=3.0, flow_dict={"a": {"b": 3.0}, "b": {}}))
        )


# ---------------------------------------------------------------------------
# Generator round-trip
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_generator_synthesize_pair_round_trip(seed: int):
    sat_dict, unsat_dict = synthesize_pair(seed=seed)
    sat_model = CertifiedWeightedExclusionSpec.model_validate(sat_dict)
    unsat_model = CertifiedWeightedExclusionSpec.model_validate(unsat_dict)
    assert sat_model.sat is True
    assert unsat_model.sat is False


# ---------------------------------------------------------------------------
# Group 2: Optional generated/*.json discovery sweep
# ---------------------------------------------------------------------------

_ROOT = Path(__file__).resolve().parents[3]
_GENERATED_DIR = _ROOT / "generated" / "weighted_exclusion"
_GENERATED_FILES = (
    sorted(_GENERATED_DIR.glob("*.json")) if _GENERATED_DIR.exists() else []
)


@pytest.mark.parametrize(
    "path",
    _GENERATED_FILES if _GENERATED_FILES else [pytest.param(None, id="absent")],
)
def test_generated_files_validate_if_present(path: Path | None) -> None:
    if path is None:
        pytest.skip("generated/weighted_exclusion/*.json not present")
    data = json.loads(path.read_text(encoding="utf-8"))
    CertifiedWeightedExclusionSpec.model_validate(data)


# ---------------------------------------------------------------------------
# Group 3: Catalog validation
# ---------------------------------------------------------------------------

_CATALOG = (
    Path(__file__).parent.parent.parent.parent
    / "catalogs"
    / "weighted_exclusion"
    / "canonical.json"
)
_catalog_entries: list[dict[str, Any]] = (
    json.loads(_CATALOG.read_text(encoding="utf-8")) if _CATALOG.exists() else []
)


def test_catalog_entries_is_non_empty():
    assert _CATALOG.exists(), f"Missing catalog at {_CATALOG}"
    assert len(_catalog_entries) == 20


@pytest.mark.parametrize(
    "entry",
    _catalog_entries,
    ids=[e["name"] for e in _catalog_entries],
)
def test_catalog_entry_validates(entry: dict[str, Any]):
    CertifiedWeightedExclusionSpec.model_validate(entry)
    ok_cand, reason = certifying_verifier.verify_candidate(entry)
    assert ok_cand, f"verify_candidate failed for {entry['name']}: {reason}"
    assert verifier.verify(entry, require_cert=True)


def test_build_catalog_expected_topologies_and_count():
    entries = build_catalog([3, 4, 5])
    assert len(entries) == 14
    expected_bases = [
        "path_3_unit",
        "star_k1_3_unit",
        "k22_unit",
        "k22_weighted",
        "disjoint_k2_pair_unit",
        "path_4_weighted_bridge",
        "k23_unit",
    ]
    expected_names = [
        name for base in expected_bases for name in (f"{base}_sat", f"{base}_unsat")
    ]
    assert [e["name"] for e in entries] == expected_names


def test_build_catalog_full_canonical_matches_disk():
    entries = build_catalog([3, 4, 5, 6, 7])
    assert len(entries) == 20
    assert _catalog_entries == entries
    expected_new_bases = [
        "weighted_bridge_6",
        "weighted_double_star_6",
        "weighted_asymmetric_7",
    ]
    expected_new_names = [
        name for base in expected_new_bases for name in (f"{base}_sat", f"{base}_unsat")
    ]
    assert [e["name"] for e in entries[14:]] == expected_new_names


def test_build_catalog_deterministic():
    first = json.dumps(
        build_catalog([3, 4, 5]), indent=2, sort_keys=True, ensure_ascii=True
    )
    second = json.dumps(
        build_catalog([3, 4, 5]), indent=2, sort_keys=True, ensure_ascii=True
    )
    assert first == second


def test_build_catalog_unknown_n_returns_empty():
    assert build_catalog([99]) == []


# ---------------------------------------------------------------------------
# Explicit semantics (WeightedExclusionSemantics)
# ---------------------------------------------------------------------------


def test_semantics_defaults_when_absent_and_matches_explicit():
    legacy = WeightedExclusionSpec.model_validate(_authoring())
    assert legacy.semantics.budget_inclusive is True
    assert legacy.semantics.conflicts_undirected is True
    assert (
        legacy.semantics.cover_requirement
        == "at_least_one_endpoint_per_conflict"
    )

    explicit = WeightedExclusionSpec.model_validate({
        **_authoring(),
        "semantics": {
            "budget_inclusive": True,
            "conflicts_undirected": True,
            "cover_requirement": "at_least_one_endpoint_per_conflict",
        },
    })
    assert explicit.semantics == legacy.semantics

    cert_legacy = CertifiedWeightedExclusionSpec.model_validate(_certified_sat())
    assert cert_legacy.semantics == explicit.semantics
    cert_unsat_legacy = CertifiedWeightedExclusionSpec.model_validate(
        _certified_unsat()
    )
    assert cert_unsat_legacy.semantics == explicit.semantics


@pytest.mark.parametrize(
    "bad_sem",
    [
        None,
        "invalid",
        {"budget_inclusive": False},
        {"budget_inclusive": 1},
        {"conflicts_undirected": False},
        {"conflicts_undirected": "yes"},
        {"cover_requirement": "both_endpoints"},
        {"cover_requirement": 1},
        {"cover_requirement": True},
        {"unknown_rule": True},
    ],
)
def test_semantics_rejects_contradictory_or_non_canonical_values(bad_sem: Any):
    with pytest.raises(ValidationError):
        WeightedExclusionSemantics.model_validate(bad_sem)
    with pytest.raises(ValidationError):
        WeightedExclusionSpec.model_validate(_authoring(semantics=bad_sem))
    with pytest.raises(ValidationError):
        CertifiedWeightedExclusionSpec.model_validate(
            _certified_sat(semantics=bad_sem)
        )
    with pytest.raises(ValidationError):
        CertifiedWeightedExclusionSpec.model_validate(
            _certified_unsat(semantics=bad_sem)
        )

