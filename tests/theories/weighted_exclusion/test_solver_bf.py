"""Unit tests for theories/weighted_exclusion/solver_bf.py."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import pytest

from tests.theories.weighted_exclusion.conftest import path_spec
from theories.base import SpecContractError, TheoryBase
from theories.weighted_exclusion import solver_bf
from theories.weighted_exclusion.solver import WeightedExclusionTheory
from theories.weighted_exclusion.solver_bf import BF_CAP, solve_bf

_THEORY = WeightedExclusionTheory()

_CATALOG_PATH = (
    Path(__file__).resolve().parents[3]
    / "catalogs"
    / "weighted_exclusion"
    / "canonical.json"
)
_CATALOG: list[dict[str, Any]] = (
    json.loads(_CATALOG_PATH.read_text(encoding="utf-8"))
    if _CATALOG_PATH.exists()
    else []
)


def _star_spec(n: int, budget: float = 1.0) -> dict[str, Any]:
    entities = [f"e{i}" for i in range(n)]
    conflicts = [["e0", f"e{i}"] for i in range(1, n)]
    weights = {e: 1.0 for e in entities}
    return {
        "theory": "weighted_exclusion",
        "entities": entities,
        "conflicts": conflicts,
        "weights": weights,
        "budget": budget,
    }


def test_no_theory_base_subclass_in_solver_bf() -> None:
    for obj in vars(solver_bf).values():
        if isinstance(obj, type):
            assert not issubclass(obj, TheoryBase)


# ---------------------------------------------------------------------------
# Regression pins
# ---------------------------------------------------------------------------


def test_bf_k22_unit_sat(k22_unit_spec: dict[str, Any]) -> None:
    res = solve_bf(k22_unit_spec)
    assert res is not None
    assert res.sat is True
    assert res.formal_record["cut_weight"] == 2.0
    assert res.model is not None
    assert len(res.model["cover"]) == 2
    assert len(res.formal_record["cover"]) == 2


def test_bf_k22_unsat(k22_unsat_spec: dict[str, Any]) -> None:
    res = solve_bf(k22_unsat_spec)
    assert res is not None
    assert res.sat is False
    assert res.model is None
    assert res.formal_record["cut_weight"] == 2.0
    assert res.formal_record["cover"] is None


def test_bf_k22_weighted_sat(k22_weighted_spec: dict[str, Any]) -> None:
    res = solve_bf(k22_weighted_spec)
    assert res is not None
    assert res.sat is True
    assert res.formal_record["cut_weight"] == 2.0
    assert res.model is not None
    assert set(res.model["cover"]) == {"c", "d"}
    assert set(res.formal_record["cover"]) == {"c", "d"}


def test_bf_path_sat() -> None:
    res = solve_bf(path_spec(1.0))
    assert res is not None
    assert res.sat is True
    assert res.formal_record["cut_weight"] == 1.0
    assert res.model is not None
    assert res.model["cover"] == ["b"]
    assert res.formal_record["cover"] == ["b"]


def test_bf_empty_conflicts_sat() -> None:
    spec = {
        "theory": "weighted_exclusion",
        "entities": ["a", "b"],
        "conflicts": [],
        "weights": {"a": 1.0, "b": 1.0},
        "budget": 0.0,
    }
    res = solve_bf(spec)
    assert res is not None
    assert res.sat is True
    assert res.formal_record["cut_weight"] == 0.0
    assert res.model is not None
    assert res.model["cover"] == []
    assert res.formal_record["cover"] == []


# ---------------------------------------------------------------------------
# BF_CAP = 15 boundary
# ---------------------------------------------------------------------------


def test_bf_cap_boundary_15_conclusive_and_16_none() -> None:
    assert BF_CAP == 15

    spec_15 = _star_spec(BF_CAP, budget=1.0)
    res_15 = solve_bf(spec_15)
    assert res_15 is not None
    assert res_15.sat is True
    assert res_15.formal_record["cut_weight"] == 1.0
    assert res_15.model == {"cover": ["e0"]}

    spec_16 = _star_spec(BF_CAP + 1, budget=1.0)
    assert solve_bf(spec_16) is None


# ---------------------------------------------------------------------------
# Validation runs BEFORE BF_CAP
# ---------------------------------------------------------------------------


def test_bf_validates_schema_before_cap() -> None:
    base_16 = _star_spec(BF_CAP + 1, budget=1.0)

    missing_key = copy.deepcopy(base_16)
    del missing_key["budget"]
    with pytest.raises(KeyError):
        solve_bf(missing_key)

    odd_cycle_16 = copy.deepcopy(base_16)
    odd_cycle_16["conflicts"].append(["e1", "e2"])
    with pytest.raises(SpecContractError):
        solve_bf(odd_cycle_16)

    bool_budget_16 = copy.deepcopy(base_16)
    bool_budget_16["budget"] = True
    with pytest.raises(ValueError, match="budget"):
        solve_bf(bool_budget_16)

    dup_conflict_16 = copy.deepcopy(base_16)
    dup_conflict_16["conflicts"].append(["e1", "e0"])
    with pytest.raises(ValueError, match="duplicate conflict"):
        solve_bf(dup_conflict_16)

    unhashable_entity_16 = copy.deepcopy(base_16)
    unhashable_entity_16["entities"][0] = ["unhashable"]
    with pytest.raises(ValueError, match="hashable"):
        solve_bf(unhashable_entity_16)

    bad_semantics_16 = {**base_16, "semantics": {"budget_inclusive": False}}
    with pytest.raises(ValueError, match="semantics"):
        solve_bf(bad_semantics_16)


# ---------------------------------------------------------------------------
# Cross-solver boundary domain parity
# ---------------------------------------------------------------------------

_PARITY_BASE: dict[str, Any] = {
    "theory": "weighted_exclusion",
    "entities": ["a", "b", "c"],
    "conflicts": [["a", "b"], ["b", "c"]],
    "weights": {"a": 1.0, "b": 1.0, "c": 1.0},
    "budget": 1.0,
}

_INVALID_SPECS: list[tuple[dict[str, Any], type[Exception], type[Exception]]] = [
    # Missing required keys
    ({k: v for k, v in _PARITY_BASE.items() if k != "entities"}, KeyError, KeyError),
    ({k: v for k, v in _PARITY_BASE.items() if k != "conflicts"}, KeyError, KeyError),
    ({k: v for k, v in _PARITY_BASE.items() if k != "weights"}, KeyError, KeyError),
    ({k: v for k, v in _PARITY_BASE.items() if k != "budget"}, KeyError, KeyError),
    # len(entities) < 2
    ({**_PARITY_BASE, "entities": [], "conflicts": [], "weights": {}}, ValueError, ValueError),
    (
        {**_PARITY_BASE, "entities": ["a"], "conflicts": [], "weights": {"a": 1.0}},
        ValueError,
        ValueError,
    ),
    # Duplicate entities
    (
        {**_PARITY_BASE, "entities": ["a", "a"], "conflicts": [], "weights": {"a": 1.0}},
        ValueError,
        ValueError,
    ),
    # Unhashable entities
    (
        {**_PARITY_BASE, "entities": [["a"], "b"], "conflicts": [], "weights": {"b": 1.0}},
        ValueError,
        ValueError,
    ),
    # Non-2-tuple conflicts
    ({**_PARITY_BASE, "conflicts": [["a"]]}, ValueError, ValueError),
    ({**_PARITY_BASE, "conflicts": [["a", "b", "c"]]}, ValueError, ValueError),
    ({**_PARITY_BASE, "conflicts": ["ab"]}, ValueError, ValueError),
    # Unhashable conflict endpoints
    ({**_PARITY_BASE, "conflicts": [[{}, "b"]]}, ValueError, ValueError),
    ({**_PARITY_BASE, "conflicts": [["a", []]]}, ValueError, ValueError),
    # Unknown conflict endpoints
    ({**_PARITY_BASE, "conflicts": [["a", "ghost"]]}, ValueError, ValueError),
    # Self-loop conflict
    ({**_PARITY_BASE, "conflicts": [["a", "a"]]}, ValueError, ValueError),
    # Duplicate and mirror duplicate conflicts
    ({**_PARITY_BASE, "conflicts": [["a", "b"], ["a", "b"]]}, ValueError, ValueError),
    ({**_PARITY_BASE, "conflicts": [["a", "b"], ["b", "a"]]}, ValueError, ValueError),
    # Non-bipartite odd cycle
    (
        {**_PARITY_BASE, "conflicts": [["a", "b"], ["b", "c"], ["c", "a"]]},
        SpecContractError,
        SpecContractError,
    ),
    # Missing and extra weight keys
    ({**_PARITY_BASE, "weights": {"a": 1.0, "b": 1.0}}, ValueError, ValueError),
    (
        {**_PARITY_BASE, "weights": {"a": 1.0, "b": 1.0, "c": 1.0, "extra": 1.0}},
        ValueError,
        ValueError,
    ),
    # Bool / zero / negative / NaN / Inf weights
    ({**_PARITY_BASE, "weights": {"a": True, "b": 1.0, "c": 1.0}}, TypeError, ValueError),
    ({**_PARITY_BASE, "weights": {"a": False, "b": 1.0, "c": 1.0}}, TypeError, ValueError),
    ({**_PARITY_BASE, "weights": {"a": 0.0, "b": 1.0, "c": 1.0}}, ValueError, ValueError),
    ({**_PARITY_BASE, "weights": {"a": -1.0, "b": 1.0, "c": 1.0}}, ValueError, ValueError),
    (
        {**_PARITY_BASE, "weights": {"a": math.nan, "b": 1.0, "c": 1.0}},
        ValueError,
        ValueError,
    ),
    (
        {**_PARITY_BASE, "weights": {"a": math.inf, "b": 1.0, "c": 1.0}},
        ValueError,
        ValueError,
    ),
    (
        {**_PARITY_BASE, "weights": {"a": -math.inf, "b": 1.0, "c": 1.0}},
        ValueError,
        ValueError,
    ),
    # Bool / negative / NaN / Inf budget
    ({**_PARITY_BASE, "budget": True}, TypeError, ValueError),
    ({**_PARITY_BASE, "budget": False}, TypeError, ValueError),
    ({**_PARITY_BASE, "budget": -0.5}, ValueError, ValueError),
    ({**_PARITY_BASE, "budget": math.nan}, ValueError, ValueError),
    ({**_PARITY_BASE, "budget": math.inf}, ValueError, ValueError),
    ({**_PARITY_BASE, "budget": -math.inf}, ValueError, ValueError),
    # Invalid semantics
    ({**_PARITY_BASE, "semantics": None}, ValueError, ValueError),
    ({**_PARITY_BASE, "semantics": {"unknown_rule": True}}, ValueError, ValueError),
    ({**_PARITY_BASE, "semantics": {"budget_inclusive": False}}, ValueError, ValueError),
    ({**_PARITY_BASE, "semantics": {"budget_inclusive": 1}}, ValueError, ValueError),
    ({**_PARITY_BASE, "semantics": {"conflicts_undirected": False}}, ValueError, ValueError),
    (
        {**_PARITY_BASE, "semantics": {"cover_requirement": "both_endpoints"}},
        ValueError,
        ValueError,
    ),
]


@pytest.mark.parametrize(("bad_spec", "primary_exc", "bf_exc"), _INVALID_SPECS)
def test_cross_solver_boundary_domain_parity(
    bad_spec: dict[str, Any],
    primary_exc: type[Exception],
    bf_exc: type[Exception],
) -> None:
    with pytest.raises(primary_exc):
        _THEORY.solve(bad_spec)
    with pytest.raises(bf_exc):
        solve_bf(bad_spec)


# ---------------------------------------------------------------------------
# Catalog sweep
# ---------------------------------------------------------------------------


def test_catalog_is_non_empty() -> None:
    assert _CATALOG_PATH.exists(), f"Missing catalog at {_CATALOG_PATH}"
    assert len(_CATALOG) > 0, "canonical catalog must contain at least one entry"


@pytest.mark.parametrize(
    "entry",
    _CATALOG,
    ids=[e["name"] for e in _CATALOG],
)
def test_catalog_agreement_with_primary_solver(entry: dict[str, Any]) -> None:
    primary = _THEORY.solve(entry)
    bf_res = solve_bf(entry)
    assert bf_res is not None
    assert bf_res.sat == primary.sat
    assert math.isclose(
        float(bf_res.formal_record["cut_weight"]),
        float(primary.formal_record["cut_weight"]),
        rel_tol=1e-9,
        abs_tol=1e-9,
    )
