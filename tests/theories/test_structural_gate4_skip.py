"""
Regression tests: structural theories skip the Gate 4 cliff check.

Covers the three structural core-suite theories (has_scalar_bound() == False):
- T2.1 step_precedence       (StepPrecedenceTheory)
- T3.1 binary_clause_logic   (BinaryClauseLogicTheory)
- T3.2 temporal_clause_logic (TemporalClauseLogicTheory)

For each theory, verifies on real solver output (no stubs):
- has_scalar_bound() is False.
- scalar_bound / trivial_sat_bound / trivial_unsat_bound raise NotImplementedError.
- make_twin(spec, deficit=1) succeeds and yields a solver-confirmed UNSAT twin.
- make_twin rejects bool / non-numeric / non-finite / non-positive deficit with
  ValueError, and non-unit positive deficit with NotImplementedError, before
  any spec validation.
- run_gates passes on real solved SAT + UNSAT twins with check_nontriviality
  False, and True with twin_spec=twin / twin_spec=None, while spies prove that
  scalar_bound, trivial_sat_bound, trivial_unsat_bound, and make_unconstrained
  are never invoked.
- Malformed twin_spec values are ignored because run_gates returns before
  Gate 3/4 for structural theories (no SpecContractError, no cliff calls).
"""

from __future__ import annotations

import copy
import inspect
from collections.abc import Callable
from typing import Any, cast

import pytest

from theories.base import SolveResult, TheoryBase, load_theory
from theories.binary_clause_logic.solver import BinaryClauseLogicTheory
from theories.registry import THEORY_REGISTRY
from theories.step_precedence.solver import StepPrecedenceTheory
from theories.temporal_clause_logic.solver import TemporalClauseLogicTheory
from verifiers.gates import run_gates

_STEP_PRECEDENCE_SPEC: dict[str, Any] = {
    "theory": "step_precedence",
    "entities": ["A", "B", "C", "D"],
    "dependencies": [["A", "B"], ["A", "C"], ["B", "D"], ["C", "D"]],
}

_BINARY_CLAUSE_LOGIC_SPEC: dict[str, Any] = {
    "theory": "binary_clause_logic",
    "propositions": ["north_gate_breached", "alarm_silent", "south_gate_breached"],
    "clauses": [
        {
            "type": "disjunction",
            "literals": [
                {"var": "north_gate_breached", "negated": False},
                {"var": "south_gate_breached", "negated": False},
            ],
        },
        {
            "type": "implication",
            "ante": {"var": "north_gate_breached", "negated": False},
            "cons": {"var": "alarm_silent", "negated": True},
        },
        {"type": "assertion", "lit": {"var": "alarm_silent", "negated": False}},
    ],
}

_TEMPORAL_CLAUSE_LOGIC_SPEC: dict[str, Any] = {
    "theory": "temporal_clause_logic",
    "propositions": ["a", "b", "c"],
    "horizon": 1,
    "clauses": [
        {"type": "assertion", "lit": {"var": "a", "negated": False, "step": 0}},
        {
            "type": "disjunction",
            "literals": [
                {"var": "a", "negated": True, "step": 0},
                {"var": "b", "negated": False, "step": 0},
            ],
        },
        {
            "type": "implication",
            "ante": {"var": "b", "negated": False, "step": 0},
            "cons": {"var": "c", "negated": True, "step": 0},
        },
        {
            "type": "implication",
            "ante": {"var": "b", "negated": False, "step": 0},
            "cons": {"var": "a", "negated": True, "step": 1},
        },
        {
            "type": "disjunction",
            "literals": [
                {"var": "c", "negated": False, "step": 0},
                {"var": "b", "negated": False, "step": 1},
            ],
        },
        {
            "type": "implication",
            "ante": {"var": "c", "negated": True, "step": 0},
            "cons": {"var": "c", "negated": False, "step": 1},
        },
    ],
}

_CASES: list[tuple[type[TheoryBase], dict[str, Any]]] = [
    (StepPrecedenceTheory, _STEP_PRECEDENCE_SPEC),
    (BinaryClauseLogicTheory, _BINARY_CLAUSE_LOGIC_SPEC),
    (TemporalClauseLogicTheory, _TEMPORAL_CLAUSE_LOGIC_SPEC),
]
_CASE_IDS = ["step_precedence", "binary_clause_logic", "temporal_clause_logic"]

_CLIFF_METHODS = ("scalar_bound", "trivial_sat_bound", "trivial_unsat_bound")
_FORBIDDEN_METHODS = (*_CLIFF_METHODS, "make_unconstrained")

_INVALID_DEFICITS: tuple[Any, ...] = (
    True,
    False,
    0,
    -1,
    0.0,
    -0.5,
    float("nan"),
    float("inf"),
    float("-inf"),
    "1",
    None,
)
_NON_UNIT_DEFICITS: tuple[int | float, ...] = (0.5, 0.999999, 2, 3, 1.5, 1.000001)

structural_cases = pytest.mark.parametrize(
    ("theory_cls", "base_spec"), _CASES, ids=_CASE_IDS
)


def _install_spies(
    monkeypatch: pytest.MonkeyPatch, theory_cls: type[TheoryBase]
) -> dict[str, Any]:
    """Patch forbidden methods on theory_cls to record and fail; count has_scalar_bound.

    run_gates instantiates a fresh theory via load_theory, so spies are
    installed on the class rather than on an instance.
    """
    calls: dict[str, Any] = {"forbidden": [], "has_scalar_bound": 0}

    def _make_forbidden(name: str) -> Callable[..., Any]:
        def _forbidden(self: TheoryBase, *args: Any, **kwargs: Any) -> Any:
            calls["forbidden"].append(name)
            raise AssertionError(
                f"{type(self).__name__}.{name} must not be called for a structural theory"
            )

        return _forbidden

    for name in _FORBIDDEN_METHODS:
        monkeypatch.setattr(theory_cls, name, _make_forbidden(name))

    original_has_scalar_bound = theory_cls.has_scalar_bound

    def _counting_has_scalar_bound(self: TheoryBase) -> bool:
        calls["has_scalar_bound"] += 1
        return original_has_scalar_bound(self)

    monkeypatch.setattr(theory_cls, "has_scalar_bound", _counting_has_scalar_bound)
    return calls


def _solved_pair(
    theory_cls: type[TheoryBase], base_spec: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any], SolveResult, SolveResult]:
    theory = theory_cls()
    spec = copy.deepcopy(base_spec)
    twin = theory.make_twin(spec, deficit=1)
    result_sat = theory.solve(spec)
    result_unsat = theory.solve(twin)
    assert result_sat.sat is True
    assert result_sat.model is not None
    assert result_unsat.sat is False
    return spec, twin, result_sat, result_unsat


# --- interface contract -------------------------------------------------------


def test_structural_theories_are_exactly_the_non_scalar_registry_entries() -> None:
    non_scalar = {
        name for name in THEORY_REGISTRY if not load_theory(name).has_scalar_bound()
    }
    assert non_scalar == set(_CASE_IDS)
    for (theory_cls, base_spec), case_id in zip(_CASES, _CASE_IDS, strict=True):
        assert base_spec["theory"] == case_id
        assert type(load_theory(case_id)) is theory_cls


@structural_cases
def test_has_scalar_bound_is_false(
    theory_cls: type[TheoryBase], base_spec: dict[str, Any]
) -> None:
    assert theory_cls().has_scalar_bound() is False


@structural_cases
@pytest.mark.parametrize("method_name", _CLIFF_METHODS)
def test_cliff_methods_raise_not_implemented(
    theory_cls: type[TheoryBase], base_spec: dict[str, Any], method_name: str
) -> None:
    theory = theory_cls()
    spec = copy.deepcopy(base_spec)
    twin = theory.make_twin(spec)
    for target in (spec, twin, {}):
        with pytest.raises(NotImplementedError, match=method_name):
            getattr(theory, method_name)(target)


@structural_cases
def test_target_threshold_raises_not_implemented(
    theory_cls: type[TheoryBase], base_spec: dict[str, Any]
) -> None:
    with pytest.raises(NotImplementedError):
        theory_cls().target_threshold("threshold")


@structural_cases
def test_make_twin_signature_preserves_base_contract(
    theory_cls: type[TheoryBase], base_spec: dict[str, Any]
) -> None:
    # eval_str=True normalizes modules that use `from __future__ import annotations`.
    base_sig = inspect.signature(TheoryBase.make_twin, eval_str=True)
    sub_sig = inspect.signature(theory_cls.make_twin, eval_str=True)
    assert sub_sig == base_sig
    deficit_param = sub_sig.parameters["deficit"]
    assert deficit_param.kind is inspect.Parameter.KEYWORD_ONLY
    assert deficit_param.default == 1


# --- make_twin deficit guard --------------------------------------------------


@structural_cases
def test_make_twin_unit_deficit_yields_unsat_twin(
    theory_cls: type[TheoryBase], base_spec: dict[str, Any]
) -> None:
    theory = theory_cls()
    spec = copy.deepcopy(base_spec)
    original = copy.deepcopy(spec)

    twin_default = theory.make_twin(spec)
    twin_int = theory.make_twin(spec, deficit=1)
    twin_float = theory.make_twin(spec, deficit=1.0)

    assert spec == original
    assert twin_int == twin_default
    assert twin_float == twin_default
    assert twin_int != spec
    assert twin_int["theory"] == spec["theory"]
    assert theory.solve(spec).sat is True
    assert theory.solve(twin_int).sat is False

    # Mutating nested containers inside twin_int must not alias spec.
    if "entities" in twin_int:
        twin_int["entities"].append("Z")
        twin_int["dependencies"][0].append("Z")
    else:
        twin_int["propositions"].append("z")
        twin_int["clauses"][0]["type"] = "mutated"
    assert spec == original


@structural_cases
@pytest.mark.parametrize("bad_deficit", _INVALID_DEFICITS, ids=repr)
def test_make_twin_rejects_invalid_deficit_with_value_error(
    theory_cls: type[TheoryBase], base_spec: dict[str, Any], bad_deficit: Any
) -> None:
    theory = theory_cls()
    with pytest.raises(ValueError, match="deficit"):
        theory.make_twin(copy.deepcopy(base_spec), deficit=cast(Any, bad_deficit))
    # Guard runs before spec validation: an empty spec still reports the deficit.
    with pytest.raises(ValueError, match="deficit"):
        theory.make_twin({}, deficit=cast(Any, bad_deficit))


@structural_cases
@pytest.mark.parametrize("non_unit", _NON_UNIT_DEFICITS, ids=repr)
def test_make_twin_rejects_non_unit_positive_deficit(
    theory_cls: type[TheoryBase], base_spec: dict[str, Any], non_unit: int | float
) -> None:
    theory = theory_cls()
    with pytest.raises(NotImplementedError, match="non-unit deficit"):
        theory.make_twin(copy.deepcopy(base_spec), deficit=non_unit)
    # Guard runs before spec validation: an empty spec still reports the deficit.
    with pytest.raises(NotImplementedError, match="non-unit deficit"):
        theory.make_twin({}, deficit=non_unit)


# --- run_gates end-to-end on real solved twins --------------------------------


@structural_cases
@pytest.mark.parametrize(
    ("check_nontriviality", "pass_twin"),
    [(False, False), (False, True), (True, True), (True, False)],
    ids=["default", "twin_without_check", "check_with_twin", "check_without_twin"],
)
def test_run_gates_passes_without_calling_cliff_methods(
    monkeypatch: pytest.MonkeyPatch,
    theory_cls: type[TheoryBase],
    base_spec: dict[str, Any],
    check_nontriviality: bool,
    pass_twin: bool,
) -> None:
    spec, twin, result_sat, result_unsat = _solved_pair(theory_cls, base_spec)
    calls = _install_spies(monkeypatch, theory_cls)

    gate_result = run_gates(
        spec,
        result_sat,
        result_unsat,
        check_nontriviality=check_nontriviality,
        twin_spec=twin if pass_twin else None,
    )

    assert gate_result.passed is True
    assert gate_result.gate is None
    assert gate_result.signal is None
    assert calls["forbidden"] == []
    assert calls["has_scalar_bound"] == 1


@structural_cases
def test_run_gates_default_matches_explicit_check_disabled(
    theory_cls: type[TheoryBase], base_spec: dict[str, Any]
) -> None:
    spec, twin, result_sat, result_unsat = _solved_pair(theory_cls, base_spec)
    default = run_gates(spec, result_sat, result_unsat)
    disabled = run_gates(spec, result_sat, result_unsat, check_nontriviality=False)
    enabled = run_gates(
        spec, result_sat, result_unsat, check_nontriviality=True, twin_spec=twin
    )
    assert default == disabled == enabled


@structural_cases
def test_run_gates_ignores_twin_spec_contents(
    monkeypatch: pytest.MonkeyPatch,
    theory_cls: type[TheoryBase],
    base_spec: dict[str, Any],
) -> None:
    """Structural theories return before Gate 3, so twin_spec is never inspected.

    For scalar-bounded theories the malformed values below raise
    SpecContractError (see test_gate4_nontriviality.py); for structural
    theories Gate 4 is skipped entirely, including the twin_spec contract
    check. This test pins that behavior on purpose: if run_gates ever starts
    validating twin_spec before the structural early return, it will fail.
    """
    spec, _twin, result_sat, result_unsat = _solved_pair(theory_cls, base_spec)
    calls = _install_spies(monkeypatch, theory_cls)

    ignored_twins: list[Any] = [
        "not_a_dict",  # malformed: not a dict
        {},  # malformed: missing every required field
        {**copy.deepcopy(spec), "theory": "critical_path_scheduling"},  # mismatched theory
        copy.deepcopy(spec),  # contract-valid but SAT (not a real UNSAT twin)
    ]
    for ignored_twin in ignored_twins:
        gate_result = run_gates(
            spec,
            result_sat,
            result_unsat,
            check_nontriviality=True,
            twin_spec=cast(Any, ignored_twin),
        )
        assert gate_result.passed is True
        assert gate_result.gate is None
        assert gate_result.signal is None

    assert calls["forbidden"] == []
    assert calls["has_scalar_bound"] == len(ignored_twins)


@structural_cases
def test_earlier_gate_failures_still_reported_with_check_enabled(
    monkeypatch: pytest.MonkeyPatch,
    theory_cls: type[TheoryBase],
    base_spec: dict[str, Any],
) -> None:
    spec, twin, result_sat, result_unsat = _solved_pair(theory_cls, base_spec)
    calls = _install_spies(monkeypatch, theory_cls)

    res_g1 = run_gates(
        spec, result_unsat, result_unsat, check_nontriviality=True, twin_spec=twin
    )
    assert res_g1.passed is False
    assert res_g1.gate == 1

    res_g2 = run_gates(
        spec, result_sat, result_sat, check_nontriviality=True, twin_spec=twin
    )
    assert res_g2.passed is False
    assert res_g2.gate == 2

    with pytest.raises(RuntimeError, match="model is None"):
        run_gates(
            spec,
            SolveResult(sat=True, model=None, formal_record={}),
            result_unsat,
            check_nontriviality=True,
            twin_spec=twin,
        )

    invalid_model: dict[str, Any]
    if "entities" in spec:
        invalid_model = {"Order": list(reversed(spec["entities"]))}
    elif "horizon" in spec:
        invalid_model = {
            "Model": {p: [False] * (spec["horizon"] + 1) for p in spec["propositions"]}
        }
    else:
        invalid_model = {"Model": {p: False for p in spec["propositions"]}}

    with pytest.raises(RuntimeError, match="replay validation"):
        run_gates(
            spec,
            SolveResult(sat=True, model=invalid_model, formal_record={}),
            result_unsat,
            check_nontriviality=True,
            twin_spec=twin,
        )

    assert calls["forbidden"] == []
    assert calls["has_scalar_bound"] == 0
