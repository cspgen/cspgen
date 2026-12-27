"""
Unit tests for Pattern 1 (verifier.py), Pattern 2 (certifying_verifier.py),
and secondary cross-check engines (solver_z3.py, solver_bf.py) for bipartite_vertex_cover.
"""

from __future__ import annotations

import copy
from typing import Any

import pytest

from theories.base import SpecContractError
from theories.bipartite_vertex_cover import certifying_verifier, verifier
from theories.bipartite_vertex_cover.solver import BipartiteVertexCoverTheory
from theories.bipartite_vertex_cover.solver_bf import BF_CAP, solve_bf
from theories.bipartite_vertex_cover.solver_z3 import solve_z3

_THEORY = BipartiteVertexCoverTheory()

_SAT_SPEC: dict[str, Any] = {
    "theory": "bipartite_vertex_cover",
    "vertices": ["a", "b", "c", "d"],
    "edges": [["a", "c"], ["a", "d"], ["b", "c"], ["b", "d"]],
    "k": 2,
}

_UNSAT_SPEC: dict[str, Any] = {
    **_SAT_SPEC,
    "k": 1,
}


def _certified_sat() -> dict[str, Any]:
    res = _THEORY.solve(_SAT_SPEC)
    rec = res.formal_record
    return {
        **_SAT_SPEC,
        "tau": rec["tau"],
        "sat": True,
        "Vertex_cover": rec["Vertex_cover"],
        "Max_matching": rec["Max_matching"],
        "sat_certificate": {
            "type": "vertex_cover",
            "cover": rec["Vertex_cover"],
            "proof": "Koenig",
        },
        "unsat_certificate": None,
    }


def _certified_unsat() -> dict[str, Any]:
    res = _THEORY.solve(_UNSAT_SPEC)
    rec = res.formal_record
    return {
        **_UNSAT_SPEC,
        "tau": rec["tau"],
        "sat": False,
        "Vertex_cover": None,
        "Max_matching": rec["Max_matching"],
        "sat_certificate": None,
        "unsat_certificate": rec["unsat_certificate"],
    }


# ---------------------------------------------------------------------------
# Cross-solver agreement & boundary parity (Z3 and BF)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "spec,expected_sat,expected_tau",
    [
        (_SAT_SPEC, True, 2),
        (_UNSAT_SPEC, False, 2),
        ({"vertices": ["a", "b", "c"], "edges": [["a", "b"], ["b", "c"]], "k": 1}, True, 1),
        ({"vertices": ["a", "b", "c"], "edges": [["a", "b"], ["b", "c"]], "k": 0}, False, 1),
        ({"vertices": ["a", "b"], "edges": [], "k": 0}, True, 0),
        ({"vertices": ["a", "b"], "edges": [], "k": 1}, True, 0),
    ],
)
def test_nx_z3_bf_agreement(spec: dict[str, Any], expected_sat: bool, expected_tau: int) -> None:
    nx_res = _THEORY.solve(spec)
    z3_res = solve_z3(spec)
    bf_res = solve_bf(spec)

    assert nx_res.sat is expected_sat
    assert z3_res.sat is expected_sat
    assert bf_res.sat is expected_sat

    assert nx_res.formal_record["tau"] == expected_tau
    assert z3_res.formal_record["tau"] == expected_tau
    assert bf_res.formal_record["tau"] == expected_tau


@pytest.mark.parametrize(
    "bad_spec,expected_exc",
    [
        ({"edges": [], "k": 1}, KeyError),
        ({"vertices": ["a", "b"], "k": 1}, KeyError),
        ({"vertices": ["a", "b"], "edges": []}, KeyError),
        ({"vertices": [["a"], "b"], "edges": [], "k": 1}, ValueError),
        ({"vertices": ["a", "a"], "edges": [], "k": 1}, ValueError),
        ({"vertices": ["a", "b"], "edges": [[{}, "b"]], "k": 1}, ValueError),
        ({"vertices": ["a", "b"], "edges": [["a", "GHOST"]], "k": 1}, ValueError),
        ({"vertices": ["a", "b"], "edges": [["a", "a"]], "k": 1}, ValueError),
        ({"vertices": ["a", "b"], "edges": [["a", "b"], ["a", "b"]], "k": 1}, ValueError),
        ({"vertices": ["a", "b"], "edges": [["a", "b"], ["b", "a"]], "k": 1}, ValueError),
        ({"vertices": ["a", "b"], "edges": [], "k": -1}, ValueError),
        ({"vertices": ["a", "b"], "edges": [], "k": True}, (TypeError, ValueError)),
        (
            {"vertices": ["a", "b", "c"], "edges": [["a", "b"], ["b", "c"], ["c", "a"]], "k": 2},
            SpecContractError,
        ),
    ],
)
def test_cross_solver_boundary_parity(bad_spec: dict[str, Any], expected_exc: Any) -> None:
    with pytest.raises(expected_exc):
        _THEORY.solve(bad_spec)
    with pytest.raises(expected_exc):
        solve_z3(bad_spec)
    with pytest.raises(expected_exc):
        solve_bf(bad_spec)


def test_solve_bf_exceeds_cap_raises_runtime_error() -> None:
    vertices = [f"v{i}" for i in range(BF_CAP + 1)]
    with pytest.raises(RuntimeError, match="BF_CAP"):
        solve_bf({"vertices": vertices, "edges": [], "k": 0})


def test_solve_z3_unknown_raises_runtime_error(monkeypatch: pytest.MonkeyPatch) -> None:
    import theories.bipartite_vertex_cover.solver_z3 as z3_mod

    class _FakeOpt:
        def add(self, *_args: Any) -> None:
            pass

        def minimize(self, *_args: Any) -> None:
            pass

        def check(self) -> Any:
            return z3_mod._z3_unknown

        def reason_unknown(self) -> str:
            return "timeout"

    monkeypatch.setattr(z3_mod, "Optimize", _FakeOpt)
    with pytest.raises(RuntimeError, match="unknown"):
        solve_z3(_SAT_SPEC)


def test_solve_z3_mixed_type_vertices_sorted_safely() -> None:
    spec = {"vertices": [0, "a"], "edges": [[0, "a"]], "k": 1}
    res = solve_z3(spec)
    assert res.sat is True
    assert res.formal_record["tau"] == 1


# ---------------------------------------------------------------------------
# Pattern 1: verifier.py
# ---------------------------------------------------------------------------


def test_verifier_passes_sat_and_unsat_with_and_without_certs() -> None:
    assert verifier.verify(_SAT_SPEC, require_cert=False) is True
    assert verifier.verify(_UNSAT_SPEC, require_cert=False) is True
    assert verifier.verify(_certified_sat(), require_cert=True) is True
    assert verifier.verify(_certified_unsat(), require_cert=True) is True


def test_verifier_passes_tau1_unsat_twin_k_zero() -> None:
    spec = {"vertices": ["a", "b", "c"], "edges": [["a", "b"], ["b", "c"]], "k": 0}
    assert verifier.verify(spec, require_cert=False) is True


def test_verifier_rejects_missing_cert_when_required() -> None:
    assert verifier.verify(_SAT_SPEC, require_cert=True) is False
    assert verifier.verify(_UNSAT_SPEC, require_cert=True) is False


def test_verifier_rejects_duplicate_cover_and_bad_matching() -> None:
    bad_sat = _certified_sat()
    bad_sat["Vertex_cover"] = ["a", "a"]
    assert verifier.verify(bad_sat, require_cert=True) is False

    bad_unsat = _certified_unsat()
    bad_unsat["unsat_certificate"]["matching"] = [["a", "c"], ["a", "d"]]
    assert verifier.verify(bad_unsat, require_cert=True) is False


def test_verifier_all_inconclusive_raises_runtime_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(verifier, "_nx_solve", lambda _s: (None, None))
    monkeypatch.setattr(verifier, "_z3_solve", lambda _s: (None, None, False))
    monkeypatch.setattr(verifier, "_bf_solve", lambda _s: (None, None, False))
    with pytest.raises(RuntimeError, match="inconclusive"):
        verifier.verify(_SAT_SPEC, require_cert=False)


def test_verifier_tau_disagreement_returns_false(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(verifier, "_bf_solve", lambda _s: (False, None, True))
    assert verifier.verify(_UNSAT_SPEC, require_cert=False) is False


@pytest.mark.parametrize(
    "bad_spec,expected_exc",
    [
        ("not_a_dict", ValueError),
        ({"vertices": ["a", "b"], "edges": []}, KeyError),
        ({"vertices": ["a"], "edges": [], "k": 1}, ValueError),
        ({"vertices": [["a"], "b"], "edges": [], "k": 1}, ValueError),
        ({"vertices": ["a", "b"], "edges": [], "k": True}, ValueError),
        ({"vertices": ["a", "b"], "edges": [], "k": -1}, ValueError),
        ({"vertices": ["a", "b"], "edges": [["a", "b"], ["b", "a"]], "k": 1}, ValueError),
    ],
)
def test_verifier_boundary_validation(bad_spec: Any, expected_exc: Any) -> None:
    with pytest.raises(expected_exc):
        verifier.verify(bad_spec)


# ---------------------------------------------------------------------------
# Pattern 2: certifying_verifier.py (never raises)
# ---------------------------------------------------------------------------


def test_certifying_verifier_accepts_valid_sat_and_unsat() -> None:
    ok_sat, reason_sat = certifying_verifier.verify_candidate(_certified_sat())
    assert ok_sat is True, reason_sat

    ok_unsat, reason_unsat = certifying_verifier.verify_candidate(_certified_unsat())
    assert ok_unsat is True, reason_unsat


@pytest.mark.parametrize(
    "bad_candidate",
    [
        None,
        42,
        "not_a_dict",
        {},
        {**_certified_sat(), "vertices": ["a"]},
        {**_certified_sat(), "vertices": ["a", "a", "c", "d"]},
        {**_certified_sat(), "vertices": [["a"], "b", "c", "d"]},
        {**_certified_sat(), "edges": [[{}, "c"]]},
        {**_certified_sat(), "edges": [["a", "a"]]},
        {**_certified_sat(), "edges": [["a", "c"], ["c", "a"]]},
        {**_certified_sat(), "k": True},
        {**_certified_sat(), "k": -1},
        {**_certified_sat(), "sat": 1},
        {**_certified_sat(), "Vertex_cover": None},
        {**_certified_sat(), "Vertex_cover": [["a"]]},
        {**_certified_sat(), "Vertex_cover": ["a", "a"]},
        {**_certified_sat(), "Vertex_cover": ["a"]},
        {**_certified_sat(), "tau": True},
        {**_certified_sat(), "sat_certificate": "INVALID"},
        {**_certified_sat(), "sat_certificate": {"type": "vertex_cover", "cover": ["a"]}},
        {**_certified_unsat(), "unsat_certificate": None},
        {**_certified_unsat(), "unsat_certificate": {"type": "wrong"}},
        {
            **_certified_unsat(),
            "unsat_certificate": {
                "type": "matching",
                "matching": [["a", "c"], ["a", "d"]],
                "tau": 2,
            },
        },
        {
            **_certified_unsat(),
            "unsat_certificate": {
                "type": "matching",
                "matching": [[{}, "c"]],
                "tau": 1,
            },
        },
        {**_certified_unsat(), "k": 2},
        {
            **_certified_sat(),
            "edges": [],
            "k": 1,
            "tau": 1,
            "Vertex_cover": ["a"],
            "sat_certificate": {"type": "vertex_cover", "cover": ["a"]},
        },
    ],
)
def test_certifying_verifier_never_raises(bad_candidate: Any) -> None:
    ok, reason = certifying_verifier.verify_candidate(copy.deepcopy(bad_candidate))
    assert ok is False
    assert isinstance(reason, str) and len(reason) > 0


# ---------------------------------------------------------------------------
# Ticket #55 regressions: unsat_certificate.tau strict int and equality check
# ---------------------------------------------------------------------------


def _certified_unsat_tau_one() -> dict[str, Any]:
    spec = {
        "theory": "bipartite_vertex_cover",
        "vertices": ["a", "b", "c"],
        "edges": [["a", "b"], ["b", "c"]],
        "k": 0,
    }
    res = _THEORY.solve(spec)
    rec = res.formal_record
    assert rec["tau"] == 1
    return {
        **spec,
        "tau": rec["tau"],
        "sat": False,
        "Vertex_cover": None,
        "Max_matching": rec["Max_matching"],
        "sat_certificate": None,
        "unsat_certificate": copy.deepcopy(rec["unsat_certificate"]),
    }


def _with_bad_unsat_tau(base: dict[str, Any], bad_tau: Any, *, omit: bool = False) -> dict[str, Any]:
    candidate = copy.deepcopy(base)
    if omit:
        candidate["unsat_certificate"].pop("tau", None)
    else:
        candidate["unsat_certificate"]["tau"] = bad_tau
    return candidate


@pytest.mark.parametrize(
    "bad_tau,omit",
    [
        (3, False),
        (1, False),
        (None, True),
        (None, False),
        (True, False),
        (False, False),
        (2.0, False),
        ("2", False),
        ([2], False),
    ],
    ids=[
        "too_high",
        "too_low",
        "missing_key",
        "none",
        "bool_true",
        "bool_false",
        "float_eq",
        "str",
        "list",
    ],
)
def test_unsat_certificate_tau_rejected_pattern1_and_pattern2(
    bad_tau: Any,
    omit: bool,
) -> None:
    from theories.registry import THEORY_REGISTRY

    registry_verify: Any = THEORY_REGISTRY["bipartite_vertex_cover"]
    candidate = _with_bad_unsat_tau(_certified_unsat(), bad_tau, omit=omit)

    assert verifier.verify(candidate, require_cert=True) is False
    assert registry_verify(candidate) is False
    assert verifier.verify(candidate, require_cert=False) is False

    ok, reason = certifying_verifier.verify_candidate(candidate)
    assert ok is False
    assert isinstance(reason, str) and len(reason) > 0


def test_unsat_certificate_tau_bool_true_rejected_when_tau_is_one() -> None:
    from theories.registry import THEORY_REGISTRY

    registry_verify: Any = THEORY_REGISTRY["bipartite_vertex_cover"]
    candidate = _with_bad_unsat_tau(_certified_unsat_tau_one(), True)

    assert verifier.verify(candidate, require_cert=True) is False
    assert registry_verify(candidate) is False
    assert verifier.verify(candidate, require_cert=False) is False

    ok, reason = certifying_verifier.verify_candidate(candidate)
    assert ok is False
    assert isinstance(reason, str) and len(reason) > 0


def test_bare_unsat_spec_still_passes_without_require_cert() -> None:
    assert verifier.verify(_UNSAT_SPEC, require_cert=False) is True
    assert verifier.verify(_UNSAT_SPEC, require_cert=True) is False
