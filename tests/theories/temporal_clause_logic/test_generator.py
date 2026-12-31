"""
Tests for generators/temporal_clause_logic/backward_synthesizer.py (T3.2).
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import networkx as nx
import pytest

from generators.temporal_clause_logic import backward_synthesizer
from generators.temporal_clause_logic.backward_synthesizer import (
    _preserves_critical_disjunction,
    synthesize,
    synthesize_pair,
)
from theories.base import GateResult, SolveResult
from theories.temporal_clause_logic.certifying_verifier import verify_candidate
from theories.temporal_clause_logic.solver import TemporalClauseLogicTheory
from theories.temporal_clause_logic.solver_bf import BF_CAP
from theories.temporal_clause_logic.spec_models import (
    CertifiedTemporalClauseLogicSpec,
    TemporalClauseLogicSemantics,
)
from theories.temporal_clause_logic.verifier import verify as verify_spec

_THEORY = TemporalClauseLogicTheory()
_REPO_ROOT = Path(__file__).resolve().parents[3]

_EXPECTED_CERTIFIED_KEYS = frozenset(
    {
        "theory",
        "propositions",
        "horizon",
        "clauses",
        "semantics",
        "sat",
        "n",
        "twin_path",
        "name",
        "solver_agreement",
        "Model",
        "true_count",
        "uniqueness_by",
        "contradiction_var",
        "contradiction_step",
        "contradiction_scc",
        "unsat_reason",
        "sat_certificate",
        "unsat_certificate",
    }
)


def _has_cross_step_clause(clauses: list[dict[str, Any]]) -> bool:
    for clause in clauses:
        ctype = clause["type"]
        if ctype == "implication":
            ante, cons = clause["ante"], clause["cons"]
            if "step" in ante and ante["step"] != cons["step"]:
                return True
        elif ctype == "disjunction":
            l0, l1 = clause["literals"]
            if "step" in l0 and l0["step"] != l1["step"]:
                return True
    return False


def _effective_clause_count(clauses: list[dict[str, Any]], horizon: int) -> int:
    total = 0
    for clause in clauses:
        ctype = clause["type"]
        if ctype == "assertion":
            total += 1 if "step" in clause["lit"] else horizon + 1
        elif ctype == "implication":
            total += 1 if "step" in clause["ante"] else horizon + 1
        elif ctype == "disjunction":
            total += 1 if "step" in clause["literals"][0] else horizon + 1
        else:
            raise ValueError(f"unknown clause type {ctype!r}")
    return total


def test_roundtrip_synthesize_and_synthesize_pair() -> None:
    sat_only = synthesize(seed=11)
    assert sat_only is not None
    assert set(sat_only.keys()) == _EXPECTED_CERTIFIED_KEYS
    assert sat_only["sat"] is True
    assert sat_only["semantics"] == TemporalClauseLogicSemantics().model_dump()
    assert sat_only["n"] * (sat_only["horizon"] + 1) <= BF_CAP
    assert sat_only["solver_agreement"] == "NetworkX+BF"
    ok, reason = verify_candidate(sat_only)
    assert ok, reason
    assert verify_spec(sat_only, require_cert=True) is True
    CertifiedTemporalClauseLogicSpec.model_validate(sat_only)

    sat_spec, unsat_spec = synthesize_pair(seed=12)
    expected_semantics = TemporalClauseLogicSemantics().model_dump()
    for spec, expected_sat in ((sat_spec, True), (unsat_spec, False)):
        assert set(spec.keys()) == _EXPECTED_CERTIFIED_KEYS
        assert spec["semantics"] == expected_semantics
        assert spec["sat"] is expected_sat
        assert spec["n"] == len(spec["propositions"])
        assert spec["twin_path"] is None
        assert spec["name"] is None
        assert spec["n"] * (spec["horizon"] + 1) <= BF_CAP
        assert spec["solver_agreement"] == "NetworkX+BF"
        c_ok, c_reason = verify_candidate(spec)
        assert c_ok, c_reason
        assert verify_spec(spec, require_cert=True) is True
        CertifiedTemporalClauseLogicSpec.model_validate(spec)


def test_large_horizon_above_bf_cap() -> None:
    sat_spec, unsat_spec = synthesize_pair(n=4, horizon=4, seed=3)
    assert sat_spec["n"] * (sat_spec["horizon"] + 1) == 20 > BF_CAP
    assert sat_spec["solver_agreement"] == "NetworkX"
    assert unsat_spec["solver_agreement"] == "NetworkX"
    for spec in (sat_spec, unsat_spec):
        ok, reason = verify_candidate(spec)
        assert ok, reason
        assert verify_spec(spec, require_cert=True) is True
        CertifiedTemporalClauseLogicSpec.model_validate(spec)


@pytest.mark.parametrize("seed", [0, 1, 7, 42])
def test_structural_invariants_across_seeds(seed: int) -> None:
    sat_spec, unsat_spec = synthesize_pair(seed=seed)

    props: list[str] = sat_spec["propositions"]
    horizon: int = sat_spec["horizon"]
    clauses: list[dict[str, Any]] = sat_spec["clauses"]
    model: dict[str, list[bool]] = sat_spec["Model"]

    for p in props:
        for t in range(horizon + 1):
            flipped_spec = {
                "theory": "temporal_clause_logic",
                "propositions": props,
                "horizon": horizon,
                "clauses": [
                    *clauses,
                    {
                        "type": "assertion",
                        "lit": {"var": p, "negated": model[p][t], "step": t},
                    },
                ],
            }
            assert _THEORY.solve(flipped_spec).sat is False

    disjunctions = [c for c in clauses if c["type"] == "disjunction"]
    assert len(disjunctions) >= 1
    non_disj = [c for c in clauses if c["type"] != "disjunction"]
    assert any(
        _THEORY.solve(
            {
                "theory": "temporal_clause_logic",
                "propositions": props,
                "horizon": horizon,
                "clauses": [
                    *non_disj,
                    {
                        "type": "assertion",
                        "lit": {"var": p, "negated": model[p][t], "step": t},
                    },
                ],
            }
        ).sat
        is True
        for p in props
        for t in range(horizon + 1)
    )

    assert _has_cross_step_clause(clauses) is True

    assert any(len(set(vals)) > 1 for vals in model.values())

    assert _effective_clause_count(clauses, horizon) <= 60

    assert _THEORY.prefilter(unsat_spec) is True
    scc_steps = {node["step"] for node in unsat_spec["contradiction_scc"]}
    assert len(scc_steps) >= 2


def test_seeded_reproducibility() -> None:
    pair_a = synthesize_pair(n=3, horizon=2, seed=42)
    pair_b = synthesize_pair(n=3, horizon=2, seed=42)
    assert pair_a == pair_b

    sat_a = synthesize(seed=7)
    sat_b = synthesize(seed=7)
    assert sat_a == sat_b


def test_global_rng_isolation() -> None:
    state_before = random.getstate()
    synthesize_pair(seed=42)
    state_after = random.getstate()
    assert state_before == state_after


def test_budget_exhaustion(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        backward_synthesizer,
        "run_gates",
        lambda spec, r_sat, r_unsat: GateResult(passed=False, gate=1, signal="forced fail"),
    )
    assert synthesize(n=3, horizon=1, budget=5, seed=0) is None
    with pytest.raises(RuntimeError, match="budget=5"):
        synthesize_pair(n=3, horizon=1, budget=5, seed=0)


def test_solver_polarity_guard_twin_sat_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    orig_solve = TemporalClauseLogicTheory.solve
    calls = 0

    def _fake_solve(self: TemporalClauseLogicTheory, spec: dict[str, Any]) -> SolveResult:
        nonlocal calls
        calls += 1
        if calls % 2 == 0:
            return SolveResult(sat=True, model={"Model": {}}, formal_record={})
        return orig_solve(self, spec)

    monkeypatch.setattr(TemporalClauseLogicTheory, "solve", _fake_solve)
    assert synthesize(n=3, horizon=1, budget=5, seed=0) is None
    assert calls >= 2


def test_bf_disagreement_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        backward_synthesizer,
        "solve_bf",
        lambda spec: (False, None),
    )
    assert synthesize(n=2, horizon=1, budget=5, seed=0) is None


@pytest.mark.parametrize("bad_n", [1, 0, -2, True, False, 2.5, "3"])
def test_invalid_n_rejected(bad_n: Any) -> None:
    with pytest.raises(ValueError, match="n"):
        synthesize(n=bad_n)


@pytest.mark.parametrize("bad_horizon", [0, -1, 6, True, False, "1"])
def test_invalid_horizon_rejected(bad_horizon: Any) -> None:
    with pytest.raises(ValueError, match="horizon"):
        synthesize(horizon=bad_horizon)


@pytest.mark.parametrize("bad_budget", [0, -1, True, False, 1.5])
def test_invalid_budget_rejected(bad_budget: Any) -> None:
    with pytest.raises(ValueError, match="budget"):
        synthesize(budget=bad_budget)


@pytest.mark.parametrize("bad_seed", [True, False, "42"])
def test_invalid_seed_rejected(bad_seed: Any) -> None:
    with pytest.raises(ValueError, match="seed"):
        synthesize(seed=bad_seed)


@pytest.mark.parametrize(
    ("bad_n", "bad_horizon"),
    [(11, 5), (31, None)],
)
def test_infeasible_dimensions_raise_immediately(
    bad_n: int,
    bad_horizon: int | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _fail_solve(self: TemporalClauseLogicTheory, spec: dict[str, Any]) -> SolveResult:
        raise AssertionError("solve should not be called for infeasible dimensions")

    monkeypatch.setattr(TemporalClauseLogicTheory, "solve", _fail_solve)
    with pytest.raises(ValueError, match="infeasible"):
        synthesize(n=bad_n, horizon=bad_horizon)


def test_cli_roundtrip(tmp_path: Path) -> None:
    out_sat = tmp_path / "puzzle.json"
    out_unsat = tmp_path / "puzzle_unsat.json"

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "cspgen",
            "synthesize",
            "--theory",
            "temporal_clause_logic",
            "--n",
            "3",
            "--horizon",
            "1",
            "--seed",
            "42",
            "--output",
            str(out_sat),
        ],
        capture_output=True,
        text=True,
        cwd=_REPO_ROOT,
    )
    assert proc.returncode == 0, f"CLI failed: {proc.stderr}"
    assert out_sat.exists()
    assert out_unsat.exists()

    sat_disk = json.loads(out_sat.read_text(encoding="utf-8"))
    unsat_disk = json.loads(out_unsat.read_text(encoding="utf-8"))
    sat_stdout = json.loads(proc.stdout)

    assert sat_stdout == sat_disk
    assert sat_disk["twin_path"] == out_unsat.name
    assert unsat_disk["twin_path"] == out_sat.name

    for spec in (sat_disk, unsat_disk):
        ok, reason = verify_candidate(spec)
        assert ok, reason
        assert verify_spec(spec, require_cert=True) is True
        CertifiedTemporalClauseLogicSpec.model_validate(spec)


@pytest.mark.parametrize(
    ("n", "horizon", "target_true_count"),
    [
        (2, 1, 1),
        (2, 1, 2),
        (2, 1, 3),
        (3, 2, 1),
        (3, 2, 4),
        (3, 2, 8),
        (4, 4, 17),
    ],
)
def test_target_true_count_exact_and_non_static(
    n: int,
    horizon: int,
    target_true_count: int,
) -> None:
    sat_spec, unsat_spec = synthesize_pair(
        n=n, horizon=horizon, seed=5, target_true_count=target_true_count
    )
    sat_only = synthesize(
        n=n, horizon=horizon, seed=5, target_true_count=target_true_count
    )
    assert sat_only == sat_spec
    assert sat_spec["true_count"] == target_true_count
    assert sum(sum(vals) for vals in sat_spec["Model"].values()) == target_true_count
    assert any(len(set(vals)) > 1 for vals in sat_spec["Model"].values())
    scc_steps = {node["step"] for node in unsat_spec["contradiction_scc"]}
    assert len(scc_steps) >= 2
    for spec in (sat_spec, unsat_spec):
        ok, reason = verify_candidate(spec)
        assert ok, reason
        assert verify_spec(spec, require_cert=True) is True
        CertifiedTemporalClauseLogicSpec.model_validate(spec)


@pytest.mark.parametrize(
    ("n", "horizon", "target_true_count"),
    [
        (None, None, 3),
        (None, None, 10),
        (None, None, 20),
        (2, None, 7),
        (None, 2, 10),
    ],
)
def test_target_true_count_with_omitted_dimensions(
    n: int | None,
    horizon: int | None,
    target_true_count: int,
) -> None:
    spec_a = synthesize(
        n=n, horizon=horizon, seed=9, target_true_count=target_true_count
    )
    spec_b = synthesize(
        n=n, horizon=horizon, seed=9, target_true_count=target_true_count
    )
    assert spec_a is not None
    assert spec_a == spec_b
    assert spec_a["true_count"] == target_true_count
    assert any(len(set(vals)) > 1 for vals in spec_a["Model"].values())
    ok, reason = verify_candidate(spec_a)
    assert ok, reason
    CertifiedTemporalClauseLogicSpec.model_validate(spec_a)


@pytest.mark.parametrize(
    ("n", "horizon", "bad_target"),
    [
        (2, 1, True),
        (2, 1, False),
        (2, 1, 0),
        (2, 1, -1),
        (2, 1, 1.5),
        (2, 1, "2"),
        (2, 1, 4),
        (2, 1, 5),
        (2, None, 12),
        (None, 1, 60),
        (None, None, 60),
    ],
)
def test_invalid_target_true_count_rejected_immediately(
    n: int | None,
    horizon: int | None,
    bad_target: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _fail_solve(self: TemporalClauseLogicTheory, spec: dict[str, Any]) -> SolveResult:
        raise AssertionError("solve should not be called for invalid target_true_count")

    monkeypatch.setattr(TemporalClauseLogicTheory, "solve", _fail_solve)
    with pytest.raises(ValueError, match="target_true_count"):
        synthesize(n=n, horizon=horizon, target_true_count=bad_target)
    with pytest.raises(ValueError, match="target_true_count"):
        synthesize_pair(n=n, horizon=horizon, target_true_count=bad_target)


def test_cli_target_true_count_roundtrip(tmp_path: Path) -> None:
    out_sat = tmp_path / "temporal_target.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "cspgen",
            "synthesize",
            "--theory",
            "temporal_clause_logic",
            "--n",
            "3",
            "--horizon",
            "1",
            "--target-true-count",
            "4",
            "--seed",
            "0",
            "--output",
            str(out_sat),
            "--json",
        ],
        capture_output=True,
        text=True,
        cwd=_REPO_ROOT,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["ok"] is True
    assert payload["spec"]["true_count"] == 4
    ok, reason = verify_candidate(payload["spec"])
    assert ok, reason


def test_paired_decoys_requires_balanced_twin() -> None:
    with pytest.raises(ValueError, match="paired_decoys requires balanced_twin"):
        synthesize_pair(n=5, horizon=3, seed=0, paired_decoys=True)


@pytest.mark.parametrize(("n", "horizon"), [(2, 2), (3, 2), (5, 3), (8, 4)])
def test_paired_decoys_differ_only_in_two_antecedent_polarities(n: int, horizon: int) -> None:
    for seed in range(5):
        sat, unsat = synthesize_pair(
            n=n, horizon=horizon, seed=seed, balanced_twin=True, paired_decoys=True
        )
        assert _THEORY.solve(sat).sat is True
        assert _THEORY.solve(unsat).sat is False
        changed = [
            (a, b) for a, b in zip(sat["clauses"], unsat["clauses"], strict=True) if a != b
        ]
        assert len(changed) == 2
        for before, after in changed:
            key = "ante" if before["type"] == "implication" else "literals"
            first = before[key] if key == "ante" else before[key][0]
            other = after[key] if key == "ante" else after[key][0]
            assert first == {**other, "negated": not other["negated"]}
            assert first["step"] == horizon - 1


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"n": 4, "horizon": 3}, "requires balanced_twin=True"),
        (
            {"n": 4, "horizon": 3, "balanced_twin": True, "paired_decoys": True},
            "and no paired_decoys",
        ),
        ({"n": 4, "horizon": 1, "balanced_twin": True}, "horizon >= 2"),
        ({"n": 2, "horizon": 3, "balanced_twin": True}, "requires n >= 3"),
        ({"balanced_twin": True}, "requires n >= 3"),
    ],
)
def test_mirrored_twins_rejects_unsupported_arguments(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        synthesize_pair(seed=0, mirrored_twins=True, **kwargs)


def _clause_literals(clause: dict[str, Any]) -> list[tuple[str, int | None, bool]]:
    """Return a clause as 2-CNF literals, which reads implications and disjunctions alike."""
    if clause["type"] == "implication":
        ante = clause["ante"]
        lits = [{**ante, "negated": not ante["negated"]}, clause["cons"]]
    else:
        lits = clause.get("literals") or [clause["lit"]]
    return [(lit["var"], lit.get("step"), lit["negated"]) for lit in lits]


def _stepped_graph_without_assertion(spec: dict[str, Any]) -> nx.Graph:
    """Join the literals of each stepped clause, and each literal with its negation."""
    graph = nx.Graph()
    for name in spec["propositions"]:
        for step in range(spec["horizon"] + 1):
            graph.add_edge((name, step, True), (name, step, False), kind="negation")
    for clause in spec["clauses"]:
        lits = _clause_literals(clause)
        if len(lits) == 2 and lits[0][1] is not None:
            graph.add_edge(*lits, kind="clause")
    return graph


@pytest.mark.parametrize(("n", "horizon"), [(3, 2), (3, 3), (4, 2), (4, 3), (8, 4)])
def test_mirrored_twins_differ_only_in_two_antecedent_signs(n: int, horizon: int) -> None:
    for seed in range(5):
        sat, unsat = synthesize_pair(
            n=n, horizon=horizon, seed=seed, balanced_twin=True, mirrored_twins=True
        )
        assert _THEORY.solve(sat).sat is True
        assert _THEORY.solve(unsat).sat is False
        assert _preserves_critical_disjunction(
            sat["propositions"], sat["horizon"], sat["clauses"]
        )
        assert sum(a != b for a, b in zip(sat["clauses"], unsat["clauses"], strict=True)) == 2
        mentions = [
            Counter(lit for c in spec["clauses"] for lit in _clause_literals(c))
            for spec in (sat, unsat)
        ]
        assert mentions[0] == mentions[1]
        if n > 3:
            # Every count of triangles, diamonds or longer patterns is therefore equal.
            assert nx.is_isomorphic(
                _stepped_graph_without_assertion(sat),
                _stepped_graph_without_assertion(unsat),
                edge_match=lambda a, b: a["kind"] == b["kind"],
            )
