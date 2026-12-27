"""
Unit and regression tests for theories/parallel_workflow_cover/verifier.py (Pattern 1).

Covers: SAT Order enforcement, UNSAT-budget unsat_certificate validation,
UNSAT-structural cycle checks, skip-vs-reject behavior when require_cert=False,
and full canonical catalog verification through THEORY_REGISTRY.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from theories.parallel_workflow_cover import verifier
from theories.parallel_workflow_cover.solver import ParallelWorkflowCoverTheory
from theories.registry import THEORY_REGISTRY

_REPO_ROOT = Path(__file__).resolve().parents[3]
_CATALOG_PATH = _REPO_ROOT / "catalogs" / "parallel_workflow_cover" / "canonical.json"
_THEORY = ParallelWorkflowCoverTheory()
_REGISTRY_VERIFY: Any = THEORY_REGISTRY["parallel_workflow_cover"]


def _certified_spec(base_spec: dict[str, Any]) -> dict[str, Any]:
    res = _THEORY.solve(base_spec)
    return {
        **copy.deepcopy(base_spec),
        "sat": res.sat,
        **copy.deepcopy(res.formal_record),
    }


def _sat_base() -> dict[str, Any]:
    return {
        "theory": "parallel_workflow_cover",
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "C"], ["B", "C"]],
        "workers": 2,
    }


def _unsat_budget_base() -> dict[str, Any]:
    # Ticket #55 Repro #1: antichain of size 3 exceeds workers=2
    return {
        "theory": "parallel_workflow_cover",
        "entities": ["a", "b", "c"],
        "dependencies": [],
        "workers": 2,
    }


def _unsat_budget_with_deps_base() -> dict[str, Any]:
    # Antichain {b, c} has size 2 > workers=1; a->b->d provides direct and transitive edges
    return {
        "theory": "parallel_workflow_cover",
        "entities": ["a", "b", "c", "d"],
        "dependencies": [["a", "b"], ["b", "d"]],
        "workers": 1,
    }


def _unsat_cycle_base() -> dict[str, Any]:
    return {
        "theory": "parallel_workflow_cover",
        "entities": ["a", "b", "c"],
        "dependencies": [["a", "b"], ["b", "c"], ["c", "a"]],
        "workers": 2,
    }


# ---------------------------------------------------------------------------
# Valid SAT, UNSAT-budget, and UNSAT-structural specs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "base_factory",
    [_sat_base, _unsat_budget_base, _unsat_cycle_base],
    ids=["sat", "unsat_budget", "unsat_cycle"],
)
def test_valid_specs_pass_with_and_without_require_cert(base_factory: Any) -> None:
    bare = base_factory()
    assert verifier.verify(bare, require_cert=False) is True
    assert verifier.verify(bare, require_cert=True) is False
    assert _REGISTRY_VERIFY(bare) is False

    certified = _certified_spec(bare)
    assert verifier.verify(certified, require_cert=False) is True
    assert verifier.verify(certified, require_cert=True) is True
    assert _REGISTRY_VERIFY(certified) is True


# ---------------------------------------------------------------------------
# Ticket #55 Repro #1: UNSAT-budget unsat_certificate validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_cert",
    [
        {},
        {"type": "antichain", "proof": "fake"},
        {"type": "tampered", "members": ["a", "b", "c"], "proof": "fake"},
        {"type": "cycle", "members": ["a", "b", "c"], "proof": "fake"},
        {"type": "antichain", "members": ["a", "b"], "proof": "truncated"},
        {"type": "antichain", "members": None, "proof": "none"},
        "fake",
        [],
        123,
        {"type": "antichain", "members": ["a", "b", "c"], "proof": 123},
        {"type": "antichain", "members": ["a", "b", "c"], "proof": None},
        {"type": "antichain", "members": ["a", "a", "b"], "proof": "dup"},
        {"type": "antichain", "members": ["a", "b", "z"], "proof": "unknown"},
        {"type": "antichain", "members": [["a"], "b", "c"], "proof": "unhashable"},
    ],
    ids=[
        "empty_dict",
        "missing_members",
        "type_tampered",
        "type_cycle",
        "truncated_members",
        "none_members",
        "str_cert",
        "list_cert",
        "int_cert",
        "int_proof",
        "none_proof",
        "duplicate_members",
        "unknown_entity",
        "unhashable_member",
    ],
)
def test_unsat_budget_rejects_corrupted_unsat_certificate(bad_cert: Any) -> None:
    certified = _certified_spec(_unsat_budget_base())
    certified["unsat_certificate"] = copy.deepcopy(bad_cert)
    assert verifier.verify(certified, require_cert=True) is False
    assert _REGISTRY_VERIFY(certified) is False

    # Even with require_cert=False and Antichain_members omitted, corrupted cert must fail
    bare_with_bad_cert = _unsat_budget_base()
    bare_with_bad_cert["unsat_certificate"] = copy.deepcopy(bad_cert)
    assert verifier.verify(bare_with_bad_cert, require_cert=False) is False


@pytest.mark.parametrize(
    "bad_members",
    [
        ["a", "b"],  # direct dependency a -> b
        ["a", "d"],  # transitive dependency a -> b -> d
    ],
    ids=["direct_comparable", "transitive_comparable"],
)
def test_unsat_budget_rejects_comparable_members_in_unsat_certificate(
    bad_members: list[str],
) -> None:
    certified = _certified_spec(_unsat_budget_with_deps_base())
    certified["unsat_certificate"]["members"] = bad_members
    assert verifier.verify(certified, require_cert=True) is False
    assert _REGISTRY_VERIFY(certified) is False

    bare_with_bad_cert = _unsat_budget_with_deps_base()
    bare_with_bad_cert["unsat_certificate"] = {
        "type": "antichain",
        "members": bad_members,
        "proof": "comparable",
    }
    assert verifier.verify(bare_with_bad_cert, require_cert=False) is False


def test_unsat_budget_rejects_valid_antichain_mismatched_with_fields() -> None:
    # Entities a, b, c, d with edge a -> b: workers=1, alpha=3.
    # Valid antichains of size 2 > workers=1 exist ({a, c}, {b, c}, {c, d}).
    base = {
        "theory": "parallel_workflow_cover",
        "entities": ["a", "b", "c", "d"],
        "dependencies": [["a", "b"], ["a", "d"]],
        "workers": 1,
    }
    certified = _certified_spec(base)
    assert certified["Antichain_size"] == 3

    # Size 2 > workers=1 but != Antichain_size=3
    bad_size = copy.deepcopy(certified)
    bad_size["unsat_certificate"]["members"] = ["b", "c"]
    assert verifier.verify(bad_size, require_cert=True) is False
    assert _REGISTRY_VERIFY(bad_size) is False

    # Size 2 > workers=1 with no Antichain_size, but != Antichain_members
    mismatch_members = copy.deepcopy(base)
    mismatch_members["Antichain_members"] = ["b", "c"]
    mismatch_members["unsat_certificate"] = {
        "type": "antichain",
        "members": ["b", "d"],
        "proof": "mismatch",
    }
    assert verifier.verify(mismatch_members, require_cert=True) is False
    assert _REGISTRY_VERIFY(mismatch_members) is False
    assert verifier.verify(mismatch_members, require_cert=False) is False

    # Size 2 > workers=1 matching Antichain_size=2 fails against true alpha=3;
    # test direct size mismatch against stored Antichain_size without Antichain_members
    bare_size_mismatch = copy.deepcopy(base)
    bare_size_mismatch["Antichain_size"] = 3
    bare_size_mismatch["unsat_certificate"] = {
        "type": "antichain",
        "members": ["b", "c"],
        "proof": "too_small_for_stored_alpha",
    }
    assert verifier.verify(bare_size_mismatch, require_cert=False) is False

    # Two distinct valid maximum antichains of size 3: {a, c, d} and {b, c, d}
    four_node = {
        "theory": "parallel_workflow_cover",
        "entities": ["a", "b", "c", "d"],
        "dependencies": [["a", "b"]],
        "workers": 1,
    }
    cert_four = _certified_spec(four_node)
    assert cert_four["Antichain_size"] == 3
    other_max_antichain = ["a", "c", "d"] if set(cert_four["Antichain_members"]) != {"a", "c", "d"} else ["b", "c", "d"]
    cert_four["unsat_certificate"]["members"] = other_max_antichain
    assert verifier.verify(cert_four, require_cert=True) is False
    assert _REGISTRY_VERIFY(cert_four) is False
    assert verifier.verify(cert_four, require_cert=False) is False


def test_unsat_budget_rejects_missing_unsat_certificate_when_required() -> None:
    certified = _certified_spec(_unsat_budget_base())
    certified["unsat_certificate"] = None
    assert verifier.verify(certified, require_cert=True) is False
    assert _REGISTRY_VERIFY(certified) is False
    assert verifier.verify(certified, require_cert=False) is True


# ---------------------------------------------------------------------------
# Ticket #55: SAT Order enforcement
# ---------------------------------------------------------------------------


def test_sat_missing_or_none_order_fails_when_required_and_skips_otherwise() -> None:
    missing_order = _certified_spec(_sat_base())
    missing_order.pop("Order", None)
    assert verifier.verify(missing_order, require_cert=True) is False
    assert _REGISTRY_VERIFY(missing_order) is False
    assert verifier.verify(missing_order, require_cert=False) is True

    none_order = _certified_spec(_sat_base())
    none_order["Order"] = None
    assert verifier.verify(none_order, require_cert=True) is False
    assert _REGISTRY_VERIFY(none_order) is False
    assert verifier.verify(none_order, require_cert=False) is True


@pytest.mark.parametrize(
    "bad_order",
    [
        "ABC",
        ("A", "B", "C"),
        123,
        {},
        ["A", "A", "C"],
        ["A", "B"],
        ["A", "B", "D"],
        ["C", "A", "B"],
        [["A"], "B", "C"],
    ],
    ids=[
        "str",
        "tuple",
        "int",
        "dict",
        "duplicate",
        "truncated",
        "extra_entity",
        "dependency_violation",
        "unhashable",
    ],
)
def test_sat_corrupted_order_rejected_with_and_without_require_cert(bad_order: Any) -> None:
    certified = _certified_spec(_sat_base())
    certified["Order"] = bad_order
    assert verifier.verify(certified, require_cert=True) is False
    assert _REGISTRY_VERIFY(certified) is False
    assert verifier.verify(certified, require_cert=False) is False

    # Even when Chain_cover is absent and require_cert=False, corrupted Order must fail
    bare_with_bad_order = _sat_base()
    bare_with_bad_order["Order"] = bad_order
    assert verifier.verify(bare_with_bad_order, require_cert=False) is False


# ---------------------------------------------------------------------------
# Canonical catalog sweep
# ---------------------------------------------------------------------------


def test_canonical_catalog_passes_registry_verifier() -> None:
    entries = json.loads(_CATALOG_PATH.read_text(encoding="utf-8"))
    assert len(entries) > 0
    for idx, entry in enumerate(entries):
        name = entry.get("name", f"entry_{idx}")
        assert _REGISTRY_VERIFY(entry, name=name) is True, f"catalog entry {name!r} failed"
