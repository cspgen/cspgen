"""
Integration tests for generators/binary_clause_logic/backward_synthesizer.py.

Verifies the generator round-trip -- certified output passes CertifiedBinaryClauseLogicSpec
validation, includes at least one disjunction clause (OR coverage), and has all variables
forced (admission gate invariant 5). Also verifies seeded reproducibility, global RNG
isolation, boundary validation, and the solver polarity guard regression.
"""

import random
from collections import Counter

import networkx as nx
import pytest

from generators.binary_clause_logic import backward_synthesizer
from generators.binary_clause_logic.backward_synthesizer import (
    _all_variables_forced,
    _preserves_critical_disjunction,
    synthesize,
    synthesize_pair,
)
from theories.base import SolveResult
from theories.binary_clause_logic.certifying_verifier import verify_candidate
from theories.binary_clause_logic.solver import (
    BinaryClauseLogicTheory,
    _build_implication_graph,
)
from theories.binary_clause_logic.spec_models import CertifiedBinaryClauseLogicSpec
from verifiers.gates import GateResult


def test_generator_round_trip():
    certified = synthesize(n=3, seed=0)
    assert certified is not None
    CertifiedBinaryClauseLogicSpec.model_validate(certified)


def test_generator_or_coverage():
    certified = synthesize(n=3, seed=0)
    assert certified is not None
    assert any(c["type"] == "disjunction" for c in certified["clauses"])


def test_generator_admission_gate():
    certified = synthesize(n=3, seed=0)
    assert certified is not None
    for prop in certified["propositions"]:
        assert prop in certified["Model"]
        assert isinstance(certified["Model"][prop], bool)


def test_generator_budget_exhausted_returns_none(monkeypatch):
    monkeypatch.setattr(
        backward_synthesizer,
        "run_gates",
        lambda *a, **kw: GateResult(passed=False, gate=1, signal="forced fail"),
    )
    result = synthesize(n=3, budget=5, seed=0)
    assert result is None


def test_generator_seeded_reproducibility():
    spec1 = synthesize(n=3, seed=42)
    spec2 = synthesize(n=3, seed=42)
    assert spec1 == spec2


def test_generator_does_not_mutate_global_rng():
    state_before = random.getstate()
    synthesize(n=3, seed=42)
    state_after = random.getstate()
    assert state_before == state_after


def test_solver_polarity_guard_regression(monkeypatch):
    fake_sat = SolveResult(
        sat=True,
        model={"Model": {}},
        formal_record={
            "Model": {},
            "uniqueness_by": "generator_admission",
            "contradiction_var": None,
            "contradiction_scc": None,
            "unsat_reason": None,
            "sat_certificate": {"type": "truth_assignment", "assignment": {}},
            "unsat_certificate": None,
        },
    )
    monkeypatch.setattr(BinaryClauseLogicTheory, "solve", lambda self, spec: fake_sat)
    result = synthesize(n=3, budget=5, seed=0)
    assert result is None


@pytest.mark.parametrize("bad_kwargs, match", [
    ({"n": 1}, "n must be an integer >= 2"),
    ({"n": True}, "n must be an integer >= 2"),
    ({"n": 3, "budget": 0}, "budget must be >= 1"),
    ({"n": 3, "budget": True}, "budget must be >= 1"),
])
def test_generator_boundary_validation_rejects(bad_kwargs, match):
    with pytest.raises(ValueError, match=match):
        synthesize(**bad_kwargs)


def test_generator_no_self_implications():
    for seed in range(10):
        certified = synthesize(n=4, seed=seed)
        assert certified is not None
        for clause in certified["clauses"]:
            if clause["type"] == "implication":
                assert clause["ante"]["var"] != clause["cons"]["var"]


def test_generator_disjunction_is_critical_path():
    # At n=2 and n=3, there is exactly one disjunction clause and it forces order[1].
    for n in (2, 3):
        certified = synthesize(n=n, seed=0)
        assert certified is not None
        disjs = [c for c in certified["clauses"] if c["type"] == "disjunction"]
        assert len(disjs) == 1
        without_disj = [c for c in certified["clauses"] if c["type"] != "disjunction"]
        H = _build_implication_graph(certified["propositions"], without_disj)
        assert _all_variables_forced(H, certified["propositions"]) is False


def test_generator_all_three_clause_types_present_for_n_ge_3():
    for seed in range(5):
        certified = synthesize(n=3, seed=seed)
        assert certified is not None
        ctypes = {c["type"] for c in certified["clauses"]}
        assert ctypes == {"assertion", "disjunction", "implication"}


def test_generator_synthesize_pair_passes_certifying_verifier_and_spec_model():
    sat_spec, unsat_spec = synthesize_pair(n=3, seed=0)
    ok_sat, reason_sat = verify_candidate(sat_spec)
    assert ok_sat is True, reason_sat
    ok_unsat, reason_unsat = verify_candidate(unsat_spec)
    assert ok_unsat is True, reason_unsat
    CertifiedBinaryClauseLogicSpec.model_validate(sat_spec)
    CertifiedBinaryClauseLogicSpec.model_validate(unsat_spec)


def test_generator_n_equals_2_succeeds():
    certified = synthesize(n=2, seed=0)
    assert certified is not None
    assert len(certified["propositions"]) == 2
    ok, reason = verify_candidate(certified)
    assert ok is True, reason
    CertifiedBinaryClauseLogicSpec.model_validate(certified)


@pytest.mark.parametrize("target_true_count", [0, 1, 2, 3, 4])
def test_generator_target_true_count_exact_across_full_range(target_true_count: int):
    certified = synthesize(n=4, seed=7, target_true_count=target_true_count)
    assert certified is not None
    assert len(certified["propositions"]) == 4
    assert certified["true_count"] == target_true_count
    assert sum(certified["Model"].values()) == target_true_count
    assert any(c["type"] == "disjunction" for c in certified["clauses"])
    H = _build_implication_graph(certified["propositions"], certified["clauses"])
    assert _all_variables_forced(H, certified["propositions"]) is True
    ok, reason = verify_candidate(certified)
    assert ok is True, reason
    CertifiedBinaryClauseLogicSpec.model_validate(certified)

    sat_spec, unsat_spec = synthesize_pair(
        n=4, seed=7, target_true_count=target_true_count
    )
    assert sat_spec == certified
    assert sat_spec["true_count"] == target_true_count
    ok_unsat, reason_unsat = verify_candidate(unsat_spec)
    assert ok_unsat is True, reason_unsat
    CertifiedBinaryClauseLogicSpec.model_validate(unsat_spec)


@pytest.mark.parametrize("target_true_count", [0, 2, 5, 7])
def test_generator_target_true_count_with_n_none(target_true_count: int):
    spec_a = synthesize(n=None, seed=13, target_true_count=target_true_count)
    spec_b = synthesize(n=None, seed=13, target_true_count=target_true_count)
    assert spec_a is not None
    assert spec_a == spec_b
    assert len(spec_a["propositions"]) >= max(2, target_true_count)
    assert spec_a["true_count"] == target_true_count
    ok, reason = verify_candidate(spec_a)
    assert ok is True, reason
    CertifiedBinaryClauseLogicSpec.model_validate(spec_a)


@pytest.mark.parametrize(
    ("bad_kwargs", "match"),
    [
        ({"n": 4, "target_true_count": True}, "target_true_count"),
        ({"n": 4, "target_true_count": False}, "target_true_count"),
        ({"n": 4, "target_true_count": -1}, "target_true_count"),
        ({"n": 4, "target_true_count": 1.5}, "target_true_count"),
        ({"n": 4, "target_true_count": "2"}, "target_true_count"),
        ({"n": 3, "target_true_count": 4}, "exceeds n"),
        ({"n": None, "target_true_count": -2}, "target_true_count"),
    ],
)
def test_generator_invalid_target_true_count_rejected(bad_kwargs, match):
    with pytest.raises(ValueError, match=match):
        synthesize(**bad_kwargs)
    with pytest.raises(ValueError, match=match):
        synthesize_pair(**bad_kwargs)


def test_generator_cli_target_true_count_roundtrip():
    import json
    import subprocess
    import sys
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[3]
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "cspgen",
            "synthesize",
            "--theory",
            "binary_clause_logic",
            "--n",
            "4",
            "--target-true-count",
            "3",
            "--seed",
            "0",
            "--json",
        ],
        capture_output=True,
        text=True,
        cwd=repo_root,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["ok"] is True
    assert payload["spec"]["true_count"] == 3
    ok, reason = verify_candidate(payload["spec"])
    assert ok is True, reason


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"n": 7}, "requires balanced_twin=True"),
        ({"n": 5, "balanced_twin": True}, "requires n >= 6"),
        ({"balanced_twin": True}, "requires n >= 6"),
    ],
)
def test_mirrored_twins_rejects_unsupported_arguments(kwargs, match):
    with pytest.raises(ValueError, match=match):
        synthesize_pair(seed=0, mirrored_twins=True, **kwargs)


def _clause_literals(clause: dict) -> list[tuple[str, bool]]:
    """Return a clause as a list of 2-CNF literals (variable, negated)."""
    if clause["type"] == "assertion":
        return [(clause["lit"]["var"], clause["lit"]["negated"])]
    if clause["type"] == "implication":
        ante, cons = clause["ante"], clause["cons"]
        return [(ante["var"], not ante["negated"]), (cons["var"], cons["negated"])]
    return [(lit["var"], lit["negated"]) for lit in clause["literals"]]


def _graph_without_assertion(spec: dict) -> nx.Graph:
    """Join the literals of each clause, and each literal with its negation."""
    graph = nx.Graph()
    for name in spec["propositions"]:
        graph.add_edge((name, True), (name, False), kind="negation")
    for clause in spec["clauses"]:
        if clause["type"] != "assertion":
            graph.add_edge(*_clause_literals(clause), kind="clause")
    return graph


@pytest.mark.parametrize("n", [6, 7, 8, 14])
def test_mirrored_twins_differ_only_in_two_antecedent_signs(n):
    theory = BinaryClauseLogicTheory()
    for seed in range(8):
        sat, unsat = synthesize_pair(
            n=n, seed=seed, balanced_twin=True, mirrored_twins=True
        )
        assert theory.solve(sat).sat is True
        assert theory.solve(unsat).sat is False
        assert _all_variables_forced(
            _build_implication_graph(sat["propositions"], sat["clauses"]), sat["propositions"]
        )
        assert _preserves_critical_disjunction(sat["propositions"], sat["clauses"])
        assert [c["type"] for c in sat["clauses"]] == [c["type"] for c in unsat["clauses"]]
        assert sum(a != b for a, b in zip(sat["clauses"], unsat["clauses"], strict=True)) == 2
        literals = [
            Counter(lit for c in spec["clauses"] for lit in _clause_literals(c))
            for spec in (sat, unsat)
        ]
        assert literals[0] == literals[1]
        if n > 6:
            # Every count of triangles, diamonds or longer patterns is therefore equal.
            assert nx.is_isomorphic(
                _graph_without_assertion(sat),
                _graph_without_assertion(unsat),
                edge_match=lambda a, b: a["kind"] == b["kind"],
            )
