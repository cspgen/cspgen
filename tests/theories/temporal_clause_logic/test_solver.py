"""Unit tests for theories/temporal_clause_logic/solver.py."""

from __future__ import annotations

import copy

import pytest

from theories.base import load_theory
from theories.temporal_clause_logic.solver import TemporalClauseLogicTheory

_THEORY = TemporalClauseLogicTheory()

_EXPECTED_RECORD_KEYS = {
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


def test_load_theory_and_metadata() -> None:
    loaded = load_theory("temporal_clause_logic")
    assert isinstance(loaded, TemporalClauseLogicTheory)
    assert loaded.has_scalar_bound() is False
    assert loaded.required_fields() == frozenset({"propositions", "clauses", "horizon"})
    assert loaded.solve_required_fields() == frozenset({"propositions", "clauses", "horizon"})
    assert loaded.out_port_keys() == frozenset({"Model", "True_count"})
    with pytest.raises(NotImplementedError):
        loaded.make_unconstrained({})
    with pytest.raises(NotImplementedError):
        loaded.target_threshold("horizon")


def test_regression_pin_sat_and_formal_record(temporal_pin_3_h1: dict) -> None:
    result = _THEORY.solve(temporal_pin_3_h1)
    assert result.sat is True
    expected_model = {"a": [True, False], "b": [True, True], "c": [False, True]}
    assert result.model == {"Model": expected_model}
    assert set(result.formal_record.keys()) == _EXPECTED_RECORD_KEYS
    assert result.formal_record["Model"] == expected_model
    assert result.formal_record["true_count"] == 4
    assert result.formal_record["uniqueness_by"] == "generator_admission"
    assert result.formal_record["contradiction_var"] is None
    assert result.formal_record["contradiction_step"] is None
    assert result.formal_record["contradiction_scc"] is None
    assert result.formal_record["unsat_reason"] is None
    assert result.formal_record["unsat_certificate"] is None
    assert result.formal_record["sat_certificate"] == {
        "type": "truth_assignment",
        "assignment": expected_model,
    }
    assert _THEORY.validate_witness(temporal_pin_3_h1, result.model) is True

    # Fresh copies: mutating result.model must not alias formal_record
    result.model["Model"]["a"][0] = False
    assert result.formal_record["Model"]["a"][0] is True
    assert result.formal_record["sat_certificate"]["assignment"]["a"][0] is True


def test_cross_step_unsat_scc(temporal_pin_3_h1_unsat_twin: dict) -> None:
    result = _THEORY.solve(temporal_pin_3_h1_unsat_twin)
    assert result.sat is False
    assert result.model is None
    assert set(result.formal_record.keys()) == _EXPECTED_RECORD_KEYS
    assert result.formal_record["Model"] is None
    assert result.formal_record["true_count"] is None
    assert result.formal_record["uniqueness_by"] is None
    assert result.formal_record["sat_certificate"] is None
    assert result.formal_record["unsat_reason"] == "contradiction"
    assert result.formal_record["contradiction_var"] == "a"
    assert result.formal_record["contradiction_step"] == 0

    scc = result.formal_record["contradiction_scc"]
    assert isinstance(scc, list)
    assert len(scc) == 6
    expected_triples = [
        ("a", 0, False),
        ("a", 0, True),
        ("a", 1, False),
        ("a", 1, True),
        ("b", 0, False),
        ("b", 0, True),
    ]
    assert [(d["var"], d["step"], d["negated"]) for d in scc] == expected_triples

    cert = result.formal_record["unsat_certificate"]
    assert cert == {
        "type": "contradiction",
        "var": "a",
        "step": 0,
        "scc": scc,
        "proof": "variable 'a' at step 0 and its negation are in the same SCC",
    }
    # Non-aliasing between contradiction_scc and unsat_certificate["scc"]
    scc[0]["step"] = 99
    assert cert["scc"][0]["step"] == 0


def test_stepless_expansion_and_mutual_dep(
    stepless_spec: dict, mutual_dep_spec: dict
) -> None:
    res_stepless = _THEORY.solve(stepless_spec)
    assert res_stepless.sat is True
    assert res_stepless.model == {"Model": {"a": [True, True, True], "b": [True, True, True]}}

    res_mutual = _THEORY.solve(mutual_dep_spec)
    assert res_mutual.sat is True
    assert _THEORY.validate_witness(mutual_dep_spec, res_mutual.model) is True  # type: ignore[arg-type]


def test_tc1_bypass_binary_contradiction() -> None:
    spec = {
        "propositions": ["x", "y"],
        "horizon": 1,
        "clauses": [
            {"type": "assertion", "lit": {"var": "x", "negated": False, "step": 0}},
            {
                "type": "implication",
                "ante": {"var": "x", "negated": False, "step": 0},
                "cons": {"var": "y", "negated": False, "step": 1},
            },
            {
                "type": "implication",
                "ante": {"var": "y", "negated": False, "step": 1},
                "cons": {"var": "x", "negated": True, "step": 0},
            },
        ],
    }
    assert _THEORY.prefilter(spec) is True
    res = _THEORY.solve(spec)
    assert res.sat is False
    assert res.formal_record["contradiction_var"] == "x"
    assert res.formal_record["contradiction_step"] == 0


def test_make_twin_tier1_and_immutability(temporal_pin_3_h1: dict) -> None:
    original = copy.deepcopy(temporal_pin_3_h1)
    original["custom_meta"] = "preserve_me"
    snapshot = copy.deepcopy(original)

    twin = _THEORY.make_twin(original)
    assert original == snapshot
    assert twin["custom_meta"] == "preserve_me"
    # Tier 1 picks highest t=1 and first non-unit-asserted variable 'a' (forced False -> assert a(1))
    assert twin["clauses"][-1] == {
        "type": "assertion",
        "lit": {"var": "a", "negated": False, "step": 1},
    }
    assert _THEORY.prefilter(twin) is True
    res_unsat = _THEORY.solve(twin)
    assert res_unsat.sat is False


def test_make_twin_tier2_fallback() -> None:
    # Only forced variable is unit-asserted 'a' at step 0 and stepless 'a'
    spec = {
        "propositions": ["a", "b"],
        "horizon": 1,
        "clauses": [
            {"type": "assertion", "lit": {"var": "a", "negated": False}},
            {
                "type": "disjunction",
                "literals": [
                    {"var": "b", "negated": False, "step": 0},
                    {"var": "b", "negated": False, "step": 1},
                ],
            },
        ],
    }
    twin = _THEORY.make_twin(spec)
    assert twin["clauses"][-1] == {
        "type": "assertion",
        "lit": {"var": "a", "negated": True, "step": 1},
    }
    assert _THEORY.solve(twin).sat is False


def test_make_twin_raises_on_already_unsat(temporal_pin_3_h1_unsat_twin: dict) -> None:
    with pytest.raises(ValueError, match="already UNSAT"):
        _THEORY.make_twin(temporal_pin_3_h1_unsat_twin)


def test_make_twin_raises_on_no_forced_variable() -> None:
    spec = {
        "propositions": ["a", "b"],
        "horizon": 1,
        "clauses": [
            {
                "type": "disjunction",
                "literals": [
                    {"var": "a", "negated": False, "step": 0},
                    {"var": "b", "negated": False, "step": 1},
                ],
            }
        ],
    }
    with pytest.raises(ValueError, match="no forced"):
        _THEORY.make_twin(spec)


@pytest.mark.parametrize("missing_key", ["propositions", "clauses", "horizon"])
def test_solve_missing_required_keys_raises_key_error(
    temporal_pin_3_h1: dict, missing_key: str
) -> None:
    bad = copy.deepcopy(temporal_pin_3_h1)
    del bad[missing_key]
    with pytest.raises(KeyError):
        _THEORY.solve(bad)


def test_solve_schema_error_matrix(temporal_pin_3_h1: dict) -> None:
    with pytest.raises(ValueError):
        _THEORY.solve("not_a_dict")  # type: ignore[arg-type]

    for bad_h in (0, -1, True, False, "1"):
        s = copy.deepcopy(temporal_pin_3_h1)
        s["horizon"] = bad_h
        with pytest.raises(ValueError):
            _THEORY.solve(s)

    for bad_props in ([], ["a", "a"], [""], [123], [["a"]]):
        s = copy.deepcopy(temporal_pin_3_h1)
        s["propositions"] = bad_props
        with pytest.raises(ValueError):
            _THEORY.solve(s)

    # explicit "step": None
    s_none = copy.deepcopy(temporal_pin_3_h1)
    s_none["clauses"][0]["lit"]["step"] = None
    with pytest.raises(ValueError):
        _THEORY.solve(s_none)

    # bool step and bool negated
    s_bstep = copy.deepcopy(temporal_pin_3_h1)
    s_bstep["clauses"][0]["lit"]["step"] = True
    with pytest.raises(ValueError):
        _THEORY.solve(s_bstep)

    s_bneg = copy.deepcopy(temporal_pin_3_h1)
    s_bneg["clauses"][0]["lit"]["negated"] = 1
    with pytest.raises(ValueError):
        _THEORY.solve(s_bneg)

    # out-of-range step
    for bad_step in (-1, 2):
        s_oor = copy.deepcopy(temporal_pin_3_h1)
        s_oor["clauses"][0]["lit"]["step"] = bad_step
        with pytest.raises(ValueError):
            _THEORY.solve(s_oor)

    # asymmetric binary clauses
    s_asym_imp = copy.deepcopy(temporal_pin_3_h1)
    del s_asym_imp["clauses"][2]["cons"]["step"]
    with pytest.raises(ValueError):
        _THEORY.solve(s_asym_imp)

    s_asym_disj = copy.deepcopy(temporal_pin_3_h1)
    del s_asym_disj["clauses"][1]["literals"][1]["step"]
    with pytest.raises(ValueError):
        _THEORY.solve(s_asym_disj)

    # unknown extra keys and missing type
    s_extra = copy.deepcopy(temporal_pin_3_h1)
    s_extra["clauses"][0]["extra"] = 1
    with pytest.raises(ValueError):
        _THEORY.solve(s_extra)

    s_no_type = copy.deepcopy(temporal_pin_3_h1)
    del s_no_type["clauses"][2]["type"]
    with pytest.raises(ValueError):
        _THEORY.solve(s_no_type)

    # unhashable var
    s_unhash_var = copy.deepcopy(temporal_pin_3_h1)
    s_unhash_var["clauses"][0]["lit"]["var"] = ["a"]
    with pytest.raises(ValueError):
        _THEORY.solve(s_unhash_var)


def test_solve_and_make_twin_semantics_accepts_and_rejects(
    temporal_pin_3_h1: dict,
) -> None:
    canonical_sem = {
        "horizon_steps_inclusive": True,
        "stepless_quantification": "forall_steps_0_to_horizon",
        "implication_direction": "ante_implies_cons",
    }
    with_sem = {**copy.deepcopy(temporal_pin_3_h1), "semantics": canonical_sem}
    res = _THEORY.solve(with_sem)
    assert res.sat is True
    twin = _THEORY.make_twin(with_sem)
    assert twin["semantics"] == canonical_sem
    assert _THEORY.solve(twin).sat is False

    for bad_sem in (
        "canonical",
        {"unknown_rule": True},
        {"horizon_steps_inclusive": False},
        {"horizon_steps_inclusive": 1},
        {"stepless_quantification": "exists_step"},
        {"implication_direction": "cons_implies_ante"},
    ):
        bad_spec = {**copy.deepcopy(temporal_pin_3_h1), "semantics": bad_sem}
        with pytest.raises(ValueError, match="semantics"):
            _THEORY.solve(bad_spec)
        with pytest.raises(ValueError, match="semantics"):
            _THEORY.make_twin(bad_spec)


def test_horizon_exceeding_max_rejected_and_boundary_accepted() -> None:
    import time

    from theories.base import SpecContractError
    from theories.temporal_clause_logic.solver import _build_implication_graph
    from theories.temporal_clause_logic.valid_state import MAX_HORIZON

    propositions: list[str] = ["p"]
    clauses: list[dict[str, object]] = [
        {"type": "assertion", "lit": {"var": "p", "negated": False}}
    ]
    repro_base = {
        "theory": "temporal_clause_logic",
        "propositions": propositions,
        "clauses": clauses,
    }
    valid_orig = {**repro_base, "horizon": 1}

    for bad_horizon in (MAX_HORIZON + 1, 10**6, 10**12):
        bad_spec = {**repro_base, "horizon": bad_horizon}
        t0 = time.perf_counter()
        with pytest.raises(ValueError, match="horizon"):
            _THEORY.solve(bad_spec)
        with pytest.raises(ValueError, match="horizon"):
            _THEORY.make_twin(bad_spec)
        with pytest.raises(ValueError, match="horizon"):
            _build_implication_graph(propositions, clauses, bad_horizon)
        with pytest.raises(SpecContractError):
            _THEORY.validate_boundary_conditions(bad_spec)
        diag = _THEORY.diagnose(valid_orig, bad_spec)
        assert diag.startswith("invalid_spec:")
        assert time.perf_counter() - t0 < 0.5

    boundary_spec = {**repro_base, "horizon": MAX_HORIZON}
    res = _THEORY.solve(boundary_spec)
    assert res.sat is True
    assert res.model is not None
    assert len(res.model["Model"]["p"]) == MAX_HORIZON + 1

