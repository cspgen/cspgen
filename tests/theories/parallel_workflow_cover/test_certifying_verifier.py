"""
Tests for theories/parallel_workflow_cover/certifying_verifier.py (Pattern 2).

Covers:
  - Valid SAT, valid UNSAT-antichain, valid UNSAT-cycle
  - Full canonical catalog sweep (verify_candidate + CertifiedParallelWorkflowCoverSpec)
  - Tampered chain cover (non-comparable consecutive pair, budget overflow, duplicate/missing)
  - Tampered ordering (violated dependency, non-permutation)
  - Tampered antichain (comparable pair, size <= workers, cyclic graph spoofing antichain)
  - Tampered cycle (non-edge, broken continuity, repeated vertex)
  - Cross-modality contamination
  - Malformed / unhashable inputs returning (False, reason) without raising
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from theories.parallel_workflow_cover.certifying_verifier import verify_candidate
from theories.parallel_workflow_cover.spec_models import (
    CertifiedParallelWorkflowCoverSpec,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]
_CATALOG_PATH = _REPO_ROOT / "catalogs" / "parallel_workflow_cover" / "canonical.json"
_CATALOG_ENTRIES: list[dict[str, Any]] = json.loads(
    _CATALOG_PATH.read_text(encoding="utf-8")
)

_SAT_BASE: dict[str, Any] = {
    "theory": "parallel_workflow_cover",
    "entities": ["A", "B", "C"],
    "dependencies": [["A", "C"], ["B", "C"]],
    "workers": 2,
    "Antichain_size": 2,
    "Antichain_members": ["A", "B"],
    "Chain_cover": [["A", "C"], ["B"]],
    "Order": ["A", "B", "C"],
    "sat_certificate": {"type": "chain_cover", "cover": [["A", "C"], ["B"]]},
    "unsat_certificate": None,
    "sat": True,
}

_UNSAT_ANTICHAIN_BASE: dict[str, Any] = {
    "theory": "parallel_workflow_cover",
    "entities": ["A", "B", "C"],
    "dependencies": [["A", "C"], ["B", "C"]],
    "workers": 1,
    "Antichain_size": 2,
    "Antichain_members": ["A", "B"],
    "Chain_cover": None,
    "Order": None,
    "sat_certificate": None,
    "unsat_certificate": {
        "type": "antichain",
        "members": ["A", "B"],
        "proof": "antichain of size 2 > workers 1",
    },
    "sat": False,
}

_UNSAT_CYCLE_BASE: dict[str, Any] = {
    "theory": "parallel_workflow_cover",
    "entities": ["A", "B", "C"],
    "dependencies": [["A", "B"], ["B", "C"], ["C", "A"]],
    "workers": 2,
    "Antichain_size": None,
    "Antichain_members": None,
    "Chain_cover": None,
    "Order": None,
    "sat_certificate": None,
    "unsat_certificate": {
        "type": "cycle",
        "cycle": [["A", "B"], ["B", "C"], ["C", "A"]],
        "proof": "directed cycle of length 3",
    },
    "sat": False,
}


# ---------------------------------------------------------------------------
# Valid SAT / UNSAT-antichain / UNSAT-cycle
# ---------------------------------------------------------------------------

def test_accepts_valid_sat() -> None:
    ok, msg = verify_candidate(_SAT_BASE)
    assert ok is True, msg
    assert msg == ""


def test_accepts_valid_sat_with_transitive_chain_and_reordered_cover() -> None:
    spec: dict[str, Any] = {
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "B"], ["B", "C"]],
        "workers": 1,
        "Antichain_size": None,
        "Antichain_members": None,
        "Chain_cover": [["A", "B", "C"]],
        "Order": ["A", "B", "C"],
        "sat_certificate": {"type": "chain_cover", "cover": [["A", "B", "C"]]},
        "unsat_certificate": None,
        "sat": True,
        "n": 3,
    }
    ok, msg = verify_candidate(spec)
    assert ok is True, msg

    # Transitive jump A -> C within a chain when A -> B -> C
    spec_jump: dict[str, Any] = {
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "B"], ["B", "C"]],
        "workers": 2,
        "Chain_cover": [["A", "C"], ["B"]],
        "Order": ["A", "B", "C"],
        "sat_certificate": {"type": "chain_cover", "cover": [["B"], ["A", "C"]]},
        "unsat_certificate": None,
        "sat": True,
    }
    ok2, msg2 = verify_candidate(spec_jump)
    assert ok2 is True, msg2


def test_accepts_valid_unsat_antichain() -> None:
    ok, msg = verify_candidate(_UNSAT_ANTICHAIN_BASE)
    assert ok is True, msg


def test_accepts_valid_unsat_antichain_without_optional_metadata() -> None:
    spec = {
        **_UNSAT_ANTICHAIN_BASE,
        "Antichain_size": None,
        "Antichain_members": None,
    }
    ok, msg = verify_candidate(spec)
    assert ok is True, msg


def test_accepts_valid_unsat_cycle() -> None:
    ok, msg = verify_candidate(_UNSAT_CYCLE_BASE)
    assert ok is True, msg


# ---------------------------------------------------------------------------
# Canonical catalog validation (non-emptiness + dual check)
# ---------------------------------------------------------------------------

def test_catalog_discovery_is_non_empty() -> None:
    assert len(_CATALOG_ENTRIES) == 10


@pytest.mark.parametrize("entry", _CATALOG_ENTRIES, ids=lambda e: e["name"])
def test_canonical_catalog_entries_pass_verifier_and_spec_model(entry: dict[str, Any]) -> None:
    assert entry.get("sat") is True

    ok, msg = verify_candidate(entry)
    assert ok is True, f"{entry['name']} failed verify_candidate: {msg}"

    stripped = {k: v for k, v in entry.items() if k != "unsat_twin"}
    CertifiedParallelWorkflowCoverSpec.model_validate(stripped)


# ---------------------------------------------------------------------------
# Tampered chain cover
# ---------------------------------------------------------------------------

def test_rejects_chain_cover_non_comparable_consecutive_pair() -> None:
    # A and B are incomparable in A->C, B->C (even though Order=["A","B","C"] has pos[A]<pos[B])
    bad = {
        **_SAT_BASE,
        "Chain_cover": [["A", "B"], ["C"]],
        "sat_certificate": {"type": "chain_cover", "cover": [["A", "B"], ["C"]]},
    }
    ok, _ = verify_candidate(bad)
    assert ok is False


def test_rejects_chain_cover_budget_overflow() -> None:
    bad = {
        **_SAT_BASE,
        "workers": 1,
        "Chain_cover": [["A", "C"], ["B"]],
        "sat_certificate": {"type": "chain_cover", "cover": [["A", "C"], ["B"]]},
        "Antichain_size": 1,
        "Antichain_members": ["A"],
    }
    ok, _ = verify_candidate(bad)
    assert ok is False


def test_rejects_chain_cover_duplicate_or_missing_entity() -> None:
    dup = {
        **_SAT_BASE,
        "Chain_cover": [["A", "C"], ["B", "C"]],
        "sat_certificate": {"type": "chain_cover", "cover": [["A", "C"], ["B", "C"]]},
    }
    missing = {
        **_SAT_BASE,
        "Chain_cover": [["A", "C"]],
        "sat_certificate": {"type": "chain_cover", "cover": [["A", "C"]]},
    }
    mismatch = {
        **_SAT_BASE,
        "Chain_cover": [["A", "C"], ["B"]],
        "sat_certificate": {"type": "chain_cover", "cover": [["A"], ["B", "C"]]},
    }
    assert verify_candidate(dup)[0] is False
    assert verify_candidate(missing)[0] is False
    assert verify_candidate(mismatch)[0] is False


# ---------------------------------------------------------------------------
# Tampered ordering
# ---------------------------------------------------------------------------

def test_rejects_tampered_ordering_violates_dependency() -> None:
    bad = {**_SAT_BASE, "Order": ["C", "A", "B"]}
    ok, _ = verify_candidate(bad)
    assert ok is False


def test_rejects_tampered_ordering_wrong_permutation() -> None:
    assert verify_candidate({**_SAT_BASE, "Order": ["A", "B"]})[0] is False
    assert verify_candidate({**_SAT_BASE, "Order": ["A", "B", "B"]})[0] is False
    assert verify_candidate({**_SAT_BASE, "Order": ["A", "B", "X"]})[0] is False


# ---------------------------------------------------------------------------
# Tampered antichain
# ---------------------------------------------------------------------------

def test_rejects_antichain_comparable_pair_direct_and_transitive() -> None:
    direct = {
        **_UNSAT_ANTICHAIN_BASE,
        "Antichain_members": ["A", "C"],
        "unsat_certificate": {"type": "antichain", "members": ["A", "C"], "proof": "bad"},
    }
    transitive = {
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "B"], ["B", "C"]],
        "workers": 1,
        "Antichain_size": 2,
        "Antichain_members": ["A", "C"],
        "Chain_cover": None,
        "Order": None,
        "sat_certificate": None,
        "unsat_certificate": {"type": "antichain", "members": ["A", "C"], "proof": "bad"},
        "sat": False,
    }
    sat_comparable = {
        **_SAT_BASE,
        "Antichain_size": 2,
        "Antichain_members": ["A", "C"],
    }
    assert verify_candidate(direct)[0] is False
    assert verify_candidate(transitive)[0] is False
    assert verify_candidate(sat_comparable)[0] is False


def test_rejects_unsat_antichain_size_not_exceeding_workers() -> None:
    bad = {
        **_UNSAT_ANTICHAIN_BASE,
        "workers": 2,
    }
    ok, _ = verify_candidate(bad)
    assert ok is False


def test_rejects_cyclic_graph_spoofing_antichain() -> None:
    # A, B, C form a cycle, D is isolated; {A, D} has size 2 > workers=1 and no path
    # between A and D, wait: D is unrelated to cycle {A, B, C}!
    # Without _is_acyclic check, {D, E} on a graph with cycle A->B->A would pass antichain!
    bad: dict[str, Any] = {
        "entities": ["A", "B", "D", "E"],
        "dependencies": [["A", "B"], ["B", "A"]],
        "workers": 1,
        "Antichain_size": 2,
        "Antichain_members": ["D", "E"],
        "Chain_cover": None,
        "Order": None,
        "sat_certificate": None,
        "unsat_certificate": {
            "type": "antichain",
            "members": ["D", "E"],
            "proof": "spoofed antichain on cyclic graph",
        },
        "sat": False,
    }
    ok, _ = verify_candidate(bad)
    assert ok is False


def test_rejects_unsat_antichain_metadata_mismatch() -> None:
    bad_size = {**_UNSAT_ANTICHAIN_BASE, "Antichain_size": 3}
    bad_members = {**_UNSAT_ANTICHAIN_BASE, "Antichain_members": ["B", "C"]}
    assert verify_candidate(bad_size)[0] is False
    assert verify_candidate(bad_members)[0] is False


# ---------------------------------------------------------------------------
# Tampered cycle
# ---------------------------------------------------------------------------

def test_rejects_cycle_non_edge() -> None:
    bad = copy.deepcopy(_UNSAT_CYCLE_BASE)
    bad["unsat_certificate"]["cycle"] = [["A", "C"], ["C", "A"]]
    ok, _ = verify_candidate(bad)
    assert ok is False


def test_rejects_cycle_broken_continuity() -> None:
    # Wrap-around closure broken: A->B, B->C (C != A)
    bad = copy.deepcopy(_UNSAT_CYCLE_BASE)
    bad["unsat_certificate"]["cycle"] = [["A", "B"], ["B", "C"]]
    ok, _ = verify_candidate(bad)
    assert ok is False


def test_rejects_cycle_repeated_vertex() -> None:
    # Non-simple continuous walk on declared edges: A->B, B->C, C->A, A->B, B->C, C->A
    bad = copy.deepcopy(_UNSAT_CYCLE_BASE)
    bad["unsat_certificate"]["cycle"] = [
        ["A", "B"], ["B", "C"], ["C", "A"],
        ["A", "B"], ["B", "C"], ["C", "A"],
    ]
    ok, _ = verify_candidate(bad)
    assert ok is False


def test_rejects_cycle_with_antichain_metadata() -> None:
    bad = {**_UNSAT_CYCLE_BASE, "Antichain_size": 1, "Antichain_members": ["A"]}
    ok, _ = verify_candidate(bad)
    assert ok is False


# ---------------------------------------------------------------------------
# Cross-modality contamination
# ---------------------------------------------------------------------------

def test_rejects_cross_modality_contamination() -> None:
    sat_with_unsat_cert = {
        **_SAT_BASE,
        "unsat_certificate": {"type": "antichain", "members": ["A", "B"], "proof": "x"},
    }
    unsat_with_sat_cert = {
        **_UNSAT_ANTICHAIN_BASE,
        "sat_certificate": {"type": "chain_cover", "cover": [["A", "C"], ["B"]]},
    }
    unsat_with_chain_cover = {
        **_UNSAT_ANTICHAIN_BASE,
        "Chain_cover": [["A", "C"], ["B"]],
    }
    unsat_with_order = {
        **_UNSAT_ANTICHAIN_BASE,
        "Order": ["A", "B", "C"],
    }
    assert verify_candidate(sat_with_unsat_cert)[0] is False
    assert verify_candidate(unsat_with_sat_cert)[0] is False
    assert verify_candidate(unsat_with_chain_cover)[0] is False
    assert verify_candidate(unsat_with_order)[0] is False


# ---------------------------------------------------------------------------
# Malformed / unhashable inputs (must return (False, reason), never raise)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "bad_input",
    [
        None,
        "not-a-dict",
        123,
        [],
        {},
        {"entities": ["A"], "dependencies": [], "workers": 1},  # missing sat
        {**_SAT_BASE, "entities": []},
        {**_SAT_BASE, "entities": [""]},
        {**_SAT_BASE, "entities": [1, 2, 3]},
        {**_SAT_BASE, "entities": [["A"], "B", "C"]},
        {**_SAT_BASE, "entities": ["A", "A", "C"]},
        {**_SAT_BASE, "dependencies": [["A", "A"]]},
        {**_SAT_BASE, "dependencies": [["A", "C"], ["A", "C"]]},
        {**_SAT_BASE, "dependencies": [["A"]]},
        {**_SAT_BASE, "dependencies": [[{}, "C"]]},
        {**_SAT_BASE, "workers": True},
        {**_SAT_BASE, "workers": 0},
        {**_SAT_BASE, "sat": 1},
        {**_SAT_BASE, "n": True},
        {**_SAT_BASE, "n": 99},
        {**_SAT_BASE, "Chain_cover": [[{}]]},
        {**_SAT_BASE, "Chain_cover": [[]], "sat_certificate": {"type": "chain_cover", "cover": [[]]}},
        {**_SAT_BASE, "Order": [{}]},
        {**_SAT_BASE, "Antichain_size": True, "Antichain_members": ["A"]},
        {**_SAT_BASE, "Antichain_size": 2, "Antichain_members": None},
        {**_UNSAT_ANTICHAIN_BASE, "unsat_certificate": {"type": "antichain", "members": [{}]}},
        {**_UNSAT_CYCLE_BASE, "unsat_certificate": {"type": "cycle", "cycle": [["A"]]}},
        {**_UNSAT_CYCLE_BASE, "unsat_certificate": {"type": "cycle", "cycle": [[{}, "B"]]}},
        {**_UNSAT_CYCLE_BASE, "unsat_certificate": {"type": "unknown"}},
    ],
)
def test_malformed_and_unhashable_inputs_return_false_without_raising(bad_input: Any) -> None:
    result = verify_candidate(bad_input)
    assert isinstance(result, tuple)
    assert len(result) == 2
    ok, msg = result
    assert ok is False
    assert isinstance(msg, str) and len(msg) > 0
