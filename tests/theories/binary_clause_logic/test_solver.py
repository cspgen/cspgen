"""
Unit tests for theories/binary_clause_logic/solver.py - SAT path, UNSAT path,
and lifecycle helpers (make_twin).
"""

import copy

import pytest

from theories.binary_clause_logic.solver import BinaryClauseLogicTheory

_THEORY = BinaryClauseLogicTheory()


# --- SAT path ----------------------------------------------------------------


def test_regression_pin(regression_spec):
    result = _THEORY.solve(regression_spec)
    assert result.sat is True
    assert result.formal_record["Model"] == {
        "north_gate_breached": False,
        "alarm_silent": True,
        "south_gate_breached": True,
    }
    assert result.formal_record["uniqueness_by"] == "generator_admission"
    assert result.formal_record["true_count"] == 2
    assert result.model == {
        "Model": {
            "north_gate_breached": False,
            "alarm_silent": True,
            "south_gate_breached": True,
        }
    }


def test_formal_record_sat_fields(regression_spec):
    result = _THEORY.solve(regression_spec)
    assert result.sat is True
    assert result.formal_record["Model"] is not None
    assert result.formal_record["contradiction_var"] is None
    assert result.formal_record["contradiction_scc"] is None
    assert result.formal_record["unsat_reason"] is None
    assert result.formal_record["true_count"] == 2
    sat_cert = result.formal_record["sat_certificate"]
    assert isinstance(sat_cert, dict)
    assert sat_cert["type"] == "truth_assignment"


# --- UNSAT path --------------------------------------------------------------


def test_unsat_twin(unsat_twin):
    result = _THEORY.solve(unsat_twin)
    assert result.sat is False
    assert result.formal_record["unsat_reason"] == "contradiction"
    assert result.formal_record["contradiction_var"] == "alarm_silent"
    assert result.formal_record["true_count"] is None
    scc = result.formal_record["contradiction_scc"]
    assert "alarm_silent" in scc
    assert "¬alarm_silent" in scc


def test_structural_unsat_mutual_implication():
    # assertion(A) adds edge -A->A; implication(A->-A) adds edges A->-A and A->A
    # combined: -A->A and A->-A collapse A and -A into the same SCC
    spec = {
        "theory": "binary_clause_logic",
        "propositions": ["A"],
        "clauses": [
            {"type": "assertion", "lit": {"var": "A", "negated": False}},
            {
                "type": "implication",
                "ante": {"var": "A", "negated": False},
                "cons": {"var": "A", "negated": True},
            },
        ],
    }
    result = _THEORY.solve(spec)
    assert result.sat is False
    assert result.formal_record["unsat_reason"] == "contradiction"
    cert = result.formal_record["unsat_certificate"]
    assert cert is not None
    assert "var" in cert


def test_tc1_bypass_binary_clause_contradiction():
    # TC1 sees only assertion(A, negated=False) - no polarity conflict in assertions.
    # Binary clauses build path A->B->-A and -A->A, collapsing A and -A.
    spec = {
        "theory": "binary_clause_logic",
        "propositions": ["A", "B"],
        "clauses": [
            {
                "type": "implication",
                "ante": {"var": "A", "negated": False},
                "cons": {"var": "B", "negated": False},
            },
            {
                "type": "implication",
                "ante": {"var": "B", "negated": False},
                "cons": {"var": "A", "negated": True},
            },
            {"type": "assertion", "lit": {"var": "A", "negated": False}},
        ],
    }
    result = _THEORY.solve(spec)
    assert result.sat is False
    assert result.formal_record["unsat_reason"] == "contradiction"


# --- make_twin ---------------------------------------------------------------


def test_make_twin_gives_unsat(regression_spec):
    twin = _THEORY.make_twin(regression_spec)
    result = _THEORY.solve(twin)
    assert result.sat is False
    assert result.formal_record["contradiction_var"] == "alarm_silent"


def test_make_twin_does_not_mutate_original(regression_spec):
    original_clauses = copy.deepcopy(regression_spec["clauses"])
    _THEORY.make_twin(regression_spec)
    assert regression_spec["clauses"] == original_clauses


def test_make_twin_raises_on_free_variables():
    # disjunction A or B: edges -A->B and -B->A; no path -A->*A or -B->*B
    spec = {
        "theory": "binary_clause_logic",
        "propositions": ["A", "B"],
        "clauses": [
            {
                "type": "disjunction",
                "literals": [
                    {"var": "A", "negated": False},
                    {"var": "B", "negated": False},
                ],
            }
        ],
    }
    with pytest.raises(ValueError, match="no forced variable"):
        _THEORY.make_twin(spec)


# --- schema validation -------------------------------------------------------


def test_solve_raises_on_missing_propositions():
    with pytest.raises(KeyError, match="propositions"):
        _THEORY.solve({"clauses": []})


def test_solve_raises_on_missing_clauses():
    with pytest.raises(KeyError, match="clauses"):
        _THEORY.solve({"propositions": ["A"]})


def test_solve_raises_on_empty_propositions():
    with pytest.raises(ValueError, match="propositions"):
        _THEORY.solve({"propositions": [], "clauses": []})


def test_solve_raises_on_unknown_clause_type():
    spec = {
        "propositions": ["A"],
        "clauses": [{"type": "unknown_type", "lit": {"var": "A", "negated": False}}],
    }
    with pytest.raises(ValueError, match="unknown"):
        _THEORY.solve(spec)


# --- True_count out-port ---------------------------------------------------------


def test_true_count_sat():
    # assertion(P) forces P=True, assertion(Q) forces Q=True,
    # implication(R -> ¬R) forces R=False (edge R->¬R and ¬¬R->¬R,
    # so ¬R has earlier SCC order than R -- R is assigned False).
    # Expected: P=True, Q=True, R=False -> true_count == 2.
    spec = {
        "theory": "binary_clause_logic",
        "propositions": ["P", "Q", "R"],
        "clauses": [
            {"type": "assertion", "lit": {"var": "P", "negated": False}},
            {"type": "assertion", "lit": {"var": "Q", "negated": False}},
            {
                "type": "implication",
                "ante": {"var": "R", "negated": False},
                "cons": {"var": "R", "negated": True},
            },
        ],
    }
    result = _THEORY.solve(spec)
    assert result.sat is True
    assert result.formal_record["true_count"] == 2


def test_true_count_unsat():
    # assert A and assert ¬A: edges ¬A->A and A->¬A collapse A and ¬A into one SCC
    spec = {
        "theory": "binary_clause_logic",
        "propositions": ["A"],
        "clauses": [
            {"type": "assertion", "lit": {"var": "A", "negated": False}},
            {"type": "assertion", "lit": {"var": "A", "negated": True}},
        ],
    }
    result = _THEORY.solve(spec)
    assert result.sat is False
    assert result.formal_record["true_count"] is None


def test_true_count_all_false():
    # assert ¬X, ¬Y, ¬Z: each negated assertion forces the variable to False.
    # edge X->¬X for each; ¬X has earlier SCC than X in topo order -> X=False.
    # true_count == 0.
    spec = {
        "theory": "binary_clause_logic",
        "propositions": ["X", "Y", "Z"],
        "clauses": [
            {"type": "assertion", "lit": {"var": "X", "negated": True}},
            {"type": "assertion", "lit": {"var": "Y", "negated": True}},
            {"type": "assertion", "lit": {"var": "Z", "negated": True}},
        ],
    }
    result = _THEORY.solve(spec)
    assert result.sat is True
    assert result.formal_record["true_count"] == 0


def test_true_count_all_true():
    # assert X, assert Y, assert Z: each assertion forces the variable to True.
    # edge ¬X->X for each; X has earlier SCC than ¬X -> X=True.
    # true_count == 3 (number of propositions).
    spec = {
        "theory": "binary_clause_logic",
        "propositions": ["X", "Y", "Z"],
        "clauses": [
            {"type": "assertion", "lit": {"var": "X", "negated": False}},
            {"type": "assertion", "lit": {"var": "Y", "negated": False}},
            {"type": "assertion", "lit": {"var": "Z", "negated": False}},
        ],
    }
    result = _THEORY.solve(spec)
    assert result.sat is True
    assert result.formal_record["true_count"] == 3
