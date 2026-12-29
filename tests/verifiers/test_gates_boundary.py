"""
Boundary validation tests for verifiers/gates.py.

Phase 1 (framework boundary): raises SpecContractError when 'theory' is missing.
Phase 2 (theory boundary): raises SpecContractError when theory-required fields are missing.
Pre-gate: returns GateResult(gate=0) when boundary conditions are violated.
"""

import pytest

from theories.base import SolveResult, SpecContractError
from verifiers.gates import run_gates

_DUMMY_SAT = SolveResult(sat=True, model={}, formal_record={})
_DUMMY_UNSAT = SolveResult(sat=False, model=None, formal_record={})

_VALID_SPEC = {
    "theory": "pair_exclusion",
    "objects": ["E", "A", "B"],
    "escort": "E",
    "capacity": 1,
    "start": {"E": "L", "A": "L", "B": "L"},
    "goal":  {"E": "R", "A": "R", "B": "R"},
    "predation": [["A", "B"]],
}


def _spec_without(*keys):
    return {k: v for k, v in _VALID_SPEC.items() if k not in keys}


def test_missing_theory_raises():
    with pytest.raises(SpecContractError, match="theory"):
        run_gates(_spec_without("theory"), _DUMMY_SAT, _DUMMY_UNSAT)


def test_missing_domain_field_raises():
    spec = _spec_without("objects")
    with pytest.raises(SpecContractError, match="objects"):
        run_gates(spec, _DUMMY_SAT, _DUMMY_UNSAT)


def test_invalid_start_state_returns_gate0():
    # Escort on L, A and B both on R unattended - predation rule fires, start is invalid.
    spec = {
        **_VALID_SPEC,
        "start": {"E": "L", "A": "R", "B": "R"},
    }
    result = run_gates(spec, _DUMMY_SAT, _DUMMY_UNSAT)
    assert not result.passed
    assert result.gate == 0


@pytest.mark.parametrize("bad_spec", [None, 123, "spec", ["a"]])
def test_non_dict_spec_raises_spec_contract_error(bad_spec):
    with pytest.raises(SpecContractError, match="dict"):
        run_gates(bad_spec, _DUMMY_SAT, _DUMMY_UNSAT)


@pytest.mark.parametrize(
    "bad_theory",
    ["nonexistent_theory_xyz", "", "   ", None, 123, "foo..bar", "a.b"],
)
def test_invalid_or_unknown_theory_raises_spec_contract_error(bad_theory):
    with pytest.raises(SpecContractError, match="theory"):
        run_gates({"theory": bad_theory}, _DUMMY_SAT, _DUMMY_UNSAT)


def test_load_theory_internal_import_error_propagates_unchanged(monkeypatch):
    def _missing_dependency(_name: str):
        cause = ModuleNotFoundError("No module named 'z3'", name="z3")
        raise ImportError(
            "Cannot load module for theory 'pair_exclusion': No module named 'z3'"
        ) from cause

    monkeypatch.setattr("verifiers.gates.load_theory", _missing_dependency)
    with pytest.raises(ImportError, match="z3") as exc_info:
        run_gates(_VALID_SPEC, _DUMMY_SAT, _DUMMY_UNSAT)
    assert not isinstance(exc_info.value, SpecContractError)

    def _multiple_subclasses(_name: str):
        raise ImportError(
            "Multiple TheoryBase subclasses found in theories.pair_exclusion.solver: ['A', 'B']"
        )

    monkeypatch.setattr("verifiers.gates.load_theory", _multiple_subclasses)
    with pytest.raises(ImportError, match="Multiple TheoryBase subclasses") as exc_info:
        run_gates(_VALID_SPEC, _DUMMY_SAT, _DUMMY_UNSAT)
    assert not isinstance(exc_info.value, SpecContractError)


_SCALAR_CASES = [
    (
        "pair_exclusion",
        "capacity",
        {
            "theory": "pair_exclusion",
            "objects": ["E", "A", "B", "C"],
            "escort": "E",
            "capacity": 1,
            "start": {"E": "L", "A": "L", "B": "L", "C": "L"},
            "goal": {"E": "R", "A": "R", "B": "R", "C": "R"},
            "predation": [["A", "B"], ["B", "C"]],
        },
    ),
    (
        "bipartite_vertex_cover",
        "k",
        {
            "theory": "bipartite_vertex_cover",
            "vertices": ["L1", "L2", "R1", "R2"],
            "edges": [["L1", "R1"], ["L2", "R2"]],
            "k": 2,
        },
    ),
    (
        "weighted_exclusion",
        "budget",
        {
            "theory": "weighted_exclusion",
            "entities": ["L1", "L2", "R1", "R2"],
            "conflicts": [["L1", "R1"], ["L2", "R2"]],
            "weights": {"L1": 1.0, "L2": 2.0, "R1": 2.0, "R2": 1.0},
            "budget": 2.0,
        },
    ),
    (
        "critical_path_scheduling",
        "deadline",
        {
            "theory": "critical_path_scheduling",
            "entities": ["A", "B", "C"],
            "dependencies": [["A", "B"], ["B", "C"]],
            "durations": {"A": 2, "B": 3, "C": 1},
            "deadline": 6,
        },
    ),
    (
        "parallel_workflow_cover",
        "workers",
        {
            "theory": "parallel_workflow_cover",
            "entities": ["A", "B", "C", "D"],
            "dependencies": [["A", "C"], ["B", "D"]],
            "workers": 2,
        },
    ),
]

_GATE4_PASSING_SCALAR_CASES = [
    (
        "pair_exclusion",
        "capacity",
        {
            "theory": "pair_exclusion",
            "objects": ["E", "A", "B", "C", "D"],
            "escort": "E",
            "capacity": 1,
            "start": {"E": "L", "A": "L", "B": "L", "C": "L", "D": "L"},
            "goal": {"E": "R", "A": "R", "B": "R", "C": "R", "D": "R"},
            "predation": [["A", "B"], ["B", "C"]],
        },
    ),
    (
        "bipartite_vertex_cover",
        "k",
        {
            "theory": "bipartite_vertex_cover",
            "vertices": ["a", "b", "c", "d", "e", "f"],
            "edges": [["a", "d"], ["a", "e"], ["a", "f"], ["b", "d"], ["c", "d"]],
            "k": 2,
        },
    ),
    (
        "weighted_exclusion",
        "budget",
        {
            "theory": "weighted_exclusion",
            "entities": ["L1", "L2", "R1", "R2"],
            "conflicts": [["L1", "R1"], ["L2", "R2"], ["L1", "R2"]],
            "weights": {"L1": 1.0, "L2": 2.0, "R1": 3.0, "R2": 1.0},
            "budget": 2.0,
        },
    ),
    (
        "critical_path_scheduling",
        "deadline",
        {
            "theory": "critical_path_scheduling",
            "entities": ["A", "B", "C"],
            "dependencies": [["A", "B"]],
            "durations": {"A": 2, "B": 3, "C": 1},
            "deadline": 5,
        },
    ),
    (
        "parallel_workflow_cover",
        "workers",
        {
            "theory": "parallel_workflow_cover",
            "entities": ["A1", "A2", "A3", "B1", "B2", "B3"],
            "dependencies": [
                ["A1", "A2"],
                ["A2", "A3"],
                ["B1", "B2"],
                ["B2", "B3"],
                ["A2", "B2"],
            ],
            "workers": 2,
        },
    ),
]


@pytest.mark.parametrize(
    ("theory_name", "bound_key", "sat_spec"),
    _SCALAR_CASES,
    ids=[case[0] for case in _SCALAR_CASES],
)
@pytest.mark.parametrize(
    "bad_bound",
    [True, False, float("nan"), float("inf"), float("-inf"), None, "5"],
)
@pytest.mark.parametrize("check_nontriviality", [False, True])
def test_malformed_scalar_bounds_raise_spec_contract_error(
    theory_name,
    bound_key,
    sat_spec,
    bad_bound,
    check_nontriviality,
):
    from theories.base import load_theory

    theory = load_theory(theory_name)
    res_sat = theory.solve(sat_spec)
    res_unsat = theory.solve(theory.make_twin(sat_spec))
    bad_spec = {**sat_spec, bound_key: bad_bound}
    with pytest.raises(SpecContractError):
        run_gates(
            bad_spec,
            res_sat,
            res_unsat,
            check_nontriviality=check_nontriviality,
        )


@pytest.mark.parametrize(
    ("theory_name", "bound_key", "sat_spec"),
    _GATE4_PASSING_SCALAR_CASES,
    ids=[case[0] for case in _GATE4_PASSING_SCALAR_CASES],
)
@pytest.mark.parametrize(
    "bad_bound",
    [True, False, float("nan"), float("inf"), float("-inf"), None, "5"],
)
def test_malformed_twin_spec_scalar_bounds_raise_spec_contract_error(
    theory_name,
    bound_key,
    sat_spec,
    bad_bound,
):
    from theories.base import load_theory

    theory = load_theory(theory_name)
    assert theory.scalar_bound(sat_spec) < theory.trivial_sat_bound(sat_spec)
    res_sat = theory.solve(sat_spec)
    twin_spec = theory.make_twin(sat_spec)
    res_unsat = theory.solve(twin_spec)
    bad_twin = {**twin_spec, bound_key: bad_bound}
    with pytest.raises(SpecContractError):
        run_gates(
            sat_spec,
            res_sat,
            res_unsat,
            check_nontriviality=True,
            twin_spec=bad_twin,
        )


@pytest.mark.parametrize(
    "bad_bound",
    [True, False, float("nan"), float("inf"), float("-inf"), None, "5"],
)
def test_malformed_twin_spec_bound_raises_even_when_gate4a_fails(bad_bound):
    from theories.base import load_theory

    theory = load_theory("bipartite_vertex_cover")
    # k=2 == U_triv=2 for 2 disjoint edges -> Gate 4a would fail.
    sat_spec = {
        "theory": "bipartite_vertex_cover",
        "vertices": ["L1", "L2", "R1", "R2"],
        "edges": [["L1", "R1"], ["L2", "R2"]],
        "k": 2,
    }
    assert theory.scalar_bound(sat_spec) >= theory.trivial_sat_bound(sat_spec)
    res_sat = theory.solve(sat_spec)
    twin_spec = theory.make_twin(sat_spec)
    res_unsat = theory.solve(twin_spec)
    bad_twin = {**twin_spec, "k": bad_bound}
    with pytest.raises(SpecContractError):
        run_gates(
            sat_spec,
            res_sat,
            res_unsat,
            check_nontriviality=True,
            twin_spec=bad_twin,
        )


@pytest.mark.parametrize(
    "bad_spec",
    [
        {
            "theory": "step_precedence",
            "entities": ["A", "B"],
            "dependencies": [["A", "GHOST"]],
        },
        {
            "theory": "step_precedence",
            "entities": [],
            "dependencies": [],
        },
        {
            "theory": "binary_clause_logic",
            "propositions": ["p", "q"],
            "clauses": [{"type": "unknown", "lit": {"var": "p", "negated": False}}],
        },
        {
            "theory": "binary_clause_logic",
            "propositions": ["p"],
            "clauses": [{"type": "assertion", "lit": {"var": "missing", "negated": False}}],
        },
        {
            "theory": "temporal_clause_logic",
            "propositions": ["p"],
            "horizon": 0,
            "clauses": [{"type": "assertion", "lit": {"var": "p", "negated": False, "step": 0}}],
        },
        {
            "theory": "temporal_clause_logic",
            "propositions": ["p"],
            "horizon": 1,
            "clauses": [{"type": "assertion", "lit": {"var": "p", "negated": False, "step": 5}}],
        },
    ],
    ids=[
        "step_precedence_ghost_dep",
        "step_precedence_empty_entities",
        "binary_clause_logic_unknown_type",
        "binary_clause_logic_unknown_var",
        "temporal_clause_logic_zero_horizon",
        "temporal_clause_logic_step_oob",
    ],
)
def test_malformed_structural_specs_raise_spec_contract_error_at_pregate(bad_spec):
    with pytest.raises(SpecContractError):
        run_gates(bad_spec, _DUMMY_SAT, _DUMMY_UNSAT)


def test_defective_step_precedence_witness_not_masked_as_spec_contract_error():
    spec = {
        "theory": "step_precedence",
        "entities": ["A", "B"],
        "dependencies": [["A", "B"]],
    }
    defective_sat = SolveResult(sat=True, model={}, formal_record={})
    with pytest.raises(RuntimeError, match="CRITICAL SOLVER DEFECT") as exc_info:
        run_gates(spec, defective_sat, _DUMMY_UNSAT)
    assert not isinstance(exc_info.value, SpecContractError)
