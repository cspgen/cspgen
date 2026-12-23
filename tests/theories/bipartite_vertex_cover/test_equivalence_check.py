"""Unit tests for BipartiteVertexCoverTheory.equivalence_check."""

from __future__ import annotations

import copy
from typing import Any

import pytest

from theories.bipartite_vertex_cover.solver import BipartiteVertexCoverTheory

_THEORY = BipartiteVertexCoverTheory()

_BASE_SPEC: dict[str, Any] = {
    "theory": "bipartite_vertex_cover",
    "vertices": ["a", "b", "c", "d"],
    "edges": [["a", "c"], ["a", "d"], ["b", "c"], ["b", "d"]],
    "k": 2,
}


# ---------------------------------------------------------------------------
# Accepts
# ---------------------------------------------------------------------------


def test_accepts_identical_spec() -> None:
    assert _THEORY.equivalence_check(_BASE_SPEC, copy.deepcopy(_BASE_SPEC)) is True


def test_accepts_reordered_vertices_and_edges_and_reversed_endpoints() -> None:
    permuted = {
        "theory": "bipartite_vertex_cover",
        "vertices": ["d", "b", "a", "c"],
        "edges": [["d", "b"], ["c", "a"], ["b", "c"], ["d", "a"]],
        "k": 2,
    }
    assert _THEORY.equivalence_check(_BASE_SPEC, permuted) is True
    assert _THEORY.equivalence_check(permuted, _BASE_SPEC) is True


def test_accepts_empty_edges_zero_k() -> None:
    spec1 = {
        "theory": "bipartite_vertex_cover",
        "vertices": ["a", "b"],
        "edges": [],
        "k": 0,
    }
    spec2 = {
        "theory": "bipartite_vertex_cover",
        "vertices": ["b", "a"],
        "edges": [],
        "k": 0,
    }
    assert _THEORY.equivalence_check(spec1, copy.deepcopy(spec1)) is True
    assert _THEORY.equivalence_check(spec1, spec2) is True


# ---------------------------------------------------------------------------
# Rejects - structural and metric differences
# ---------------------------------------------------------------------------


def test_rejects_extra_vertex() -> None:
    extra = {
        "theory": "bipartite_vertex_cover",
        "vertices": ["a", "b", "c", "d", "e"],
        "edges": [["a", "c"], ["a", "d"], ["b", "c"], ["b", "d"]],
        "k": 2,
    }
    assert _THEORY.equivalence_check(_BASE_SPEC, extra) is False


def test_rejects_missing_vertex() -> None:
    missing = {
        "theory": "bipartite_vertex_cover",
        "vertices": ["a", "b", "c"],
        "edges": [["a", "c"], ["b", "c"]],
        "k": 2,
    }
    assert _THEORY.equivalence_check(_BASE_SPEC, missing) is False


def test_rejects_renamed_vertex() -> None:
    renamed = {
        "theory": "bipartite_vertex_cover",
        "vertices": ["a", "b", "c", "x"],
        "edges": [["a", "c"], ["a", "x"], ["b", "c"], ["b", "x"]],
        "k": 2,
    }
    assert _THEORY.equivalence_check(_BASE_SPEC, renamed) is False


def test_rejects_different_edges() -> None:
    fewer_edges = copy.deepcopy(_BASE_SPEC)
    fewer_edges["edges"] = [["a", "c"], ["b", "d"]]
    assert _THEORY.equivalence_check(_BASE_SPEC, fewer_edges) is False

    different_edges = copy.deepcopy(_BASE_SPEC)
    different_edges["edges"] = [["a", "b"], ["a", "c"], ["b", "d"], ["c", "d"]]
    assert _THEORY.equivalence_check(_BASE_SPEC, different_edges) is False


def test_rejects_different_k() -> None:
    diff_k = copy.deepcopy(_BASE_SPEC)
    diff_k["k"] = 1
    assert _THEORY.equivalence_check(_BASE_SPEC, diff_k) is False


# ---------------------------------------------------------------------------
# Rejects - malformed specs return False without raising
# ---------------------------------------------------------------------------

_MALFORMED_SPECS: list[Any] = [
    None,
    "not_a_dict",
    [],
    42,
    {},
    {k: v for k, v in _BASE_SPEC.items() if k != "vertices"},
    {k: v for k, v in _BASE_SPEC.items() if k != "edges"},
    {k: v for k, v in _BASE_SPEC.items() if k != "k"},
    # Non-bipartite triangle
    {
        "vertices": ["a", "b", "c"],
        "edges": [["a", "b"], ["b", "c"], ["c", "a"]],
        "k": 2,
    },
    # Bool k and negative k
    {**_BASE_SPEC, "k": True},
    {**_BASE_SPEC, "k": False},
    {**_BASE_SPEC, "k": -1},
    # Duplicate vertices
    {**_BASE_SPEC, "vertices": ["a", "a", "c", "d"]},
    # Unhashable vertices and edge endpoints
    {**_BASE_SPEC, "vertices": [["a"], "b", "c", "d"]},
    {**_BASE_SPEC, "edges": [[{}, "c"]]},
    {**_BASE_SPEC, "edges": [["a", ["c"]]]},
    # Self-loop and duplicate / mirror edges
    {**_BASE_SPEC, "edges": [["a", "a"]]},
    {**_BASE_SPEC, "edges": [["a", "c"], ["a", "c"]]},
    {**_BASE_SPEC, "edges": [["a", "c"], ["c", "a"]]},
]


@pytest.mark.parametrize("malformed", _MALFORMED_SPECS)
def test_malformed_spec_returns_false_without_raising(malformed: Any) -> None:
    assert _THEORY.equivalence_check(malformed, _BASE_SPEC) is False
    assert _THEORY.equivalence_check(_BASE_SPEC, malformed) is False
    assert _THEORY.equivalence_check(malformed, malformed) is False
