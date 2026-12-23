"""
Unit tests for ParallelWorkflowCoverTheory.equivalence_check and equivalence_check().

Checks:
  1. Entity-set equality (order-independent)
  2. Reduced edge-set equality after transitive reduction
  3. Worker budget equality

Malformed, cyclic, and unhashable specs must return False without raising.
"""

from __future__ import annotations

import copy
from typing import Any

import pytest

from theories.parallel_workflow_cover.solver import (
    ParallelWorkflowCoverTheory,
    equivalence_check,
)

_THEORY = ParallelWorkflowCoverTheory()

_CHAIN_3: dict[str, Any] = {
    "entities": ["A", "B", "C"],
    "dependencies": [["A", "B"], ["B", "C"]],
    "workers": 2,
}


# ---------------------------------------------------------------------------
# Accepts
# ---------------------------------------------------------------------------

def test_accepts_identical_spec(regression_spec: dict[str, Any]) -> None:
    assert _THEORY.equivalence_check(regression_spec, copy.deepcopy(regression_spec)) is True
    assert equivalence_check(regression_spec, copy.deepcopy(regression_spec)) is True


def test_accepts_reordered_entities_and_dependencies() -> None:
    spec_a: dict[str, Any] = {
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "C"], ["B", "C"]],
        "workers": 2,
    }
    spec_b: dict[str, Any] = {
        "entities": ["C", "A", "B"],
        "dependencies": [["B", "C"], ["A", "C"]],
        "workers": 2,
    }
    assert equivalence_check(spec_a, spec_b) is True
    assert equivalence_check(spec_b, spec_a) is True


def test_accepts_transitively_equivalent_dags() -> None:
    spec_reduced = {**_CHAIN_3, "dependencies": [["A", "B"], ["B", "C"]]}
    spec_with_tc = {**_CHAIN_3, "dependencies": [["A", "B"], ["B", "C"], ["A", "C"]]}
    assert equivalence_check(spec_reduced, spec_with_tc) is True
    assert equivalence_check(spec_with_tc, spec_reduced) is True


def test_accepts_empty_dependencies() -> None:
    spec_a: dict[str, Any] = {"entities": ["A", "B"], "dependencies": [], "workers": 2}
    spec_b: dict[str, Any] = {"entities": ["B", "A"], "dependencies": [], "workers": 2}
    assert equivalence_check(spec_a, spec_b) is True


# ---------------------------------------------------------------------------
# Rejects - entity, edge, workers, cycle
# ---------------------------------------------------------------------------

def test_rejects_different_entities() -> None:
    extra = {"entities": ["A", "B", "C", "D"], "dependencies": [["A", "B"], ["B", "C"]], "workers": 2}
    missing = {"entities": ["A", "B"], "dependencies": [["A", "B"]], "workers": 2}
    renamed = {"entities": ["A", "B", "X"], "dependencies": [["A", "B"], ["B", "X"]], "workers": 2}
    assert equivalence_check(_CHAIN_3, extra) is False
    assert equivalence_check(_CHAIN_3, missing) is False
    assert equivalence_check(_CHAIN_3, renamed) is False


def test_rejects_reversed_edge_direction() -> None:
    reversed_edge = {**_CHAIN_3, "dependencies": [["B", "A"], ["B", "C"]]}
    assert equivalence_check(_CHAIN_3, reversed_edge) is False


def test_rejects_missing_edge() -> None:
    missing_edge = {**_CHAIN_3, "dependencies": [["A", "B"]]}
    assert equivalence_check(_CHAIN_3, missing_edge) is False


def test_rejects_different_workers() -> None:
    diff_workers = {**_CHAIN_3, "workers": 1}
    assert equivalence_check(_CHAIN_3, diff_workers) is False


def test_rejects_cyclic_graphs() -> None:
    cyclic: dict[str, Any] = {
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "B"], ["B", "C"], ["C", "A"]],
        "workers": 2,
    }
    assert equivalence_check(_CHAIN_3, cyclic) is False
    assert equivalence_check(cyclic, _CHAIN_3) is False
    assert equivalence_check(cyclic, copy.deepcopy(cyclic)) is False


# ---------------------------------------------------------------------------
# Malformed / unhashable inputs return False without raising
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "bad_spec",
    [
        None,
        "not-a-dict",
        ["A", "B"],
        {},
        {"entities": ["A", "B"], "dependencies": []},  # missing workers
        {"entities": ["A", "B"], "workers": 1},  # missing dependencies
        {"dependencies": [], "workers": 1},  # missing entities
        {"entities": [], "dependencies": [], "workers": 1},  # empty entities
        {"entities": ["A", "A"], "dependencies": [], "workers": 1},  # duplicate entities
        {"entities": ["A", "B"], "dependencies": [["A", "A"]], "workers": 1},  # self-loop
        {"entities": ["A", "B"], "dependencies": [], "workers": True},  # bool workers
        {"entities": ["A", "B"], "dependencies": [], "workers": False},  # bool workers
        {"entities": ["A", "B"], "dependencies": [], "workers": 0},  # workers=0
        {"entities": [["A"], "B"], "dependencies": [], "workers": 1},  # unhashable entity
        {"entities": ["A", "B"], "dependencies": [[{}, "B"]], "workers": 1},  # unhashable dep
    ],
)
def test_malformed_spec_returns_false_without_raising(bad_spec: Any) -> None:
    assert equivalence_check(_CHAIN_3, bad_spec) is False
    assert equivalence_check(bad_spec, _CHAIN_3) is False
