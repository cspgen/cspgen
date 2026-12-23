"""
Unit tests for shared cliff interface on TheoryBase and opt-in Gate 4
in verifiers/gates.py.

Uses minimal stub TheoryBase subclasses (injected via load_theory monkeypatch)
to verify:
- Backwards compatibility when check_nontriviality=False (default).
- Gate 4a (SAT upper cliff U_triv) and Gate 4b (UNSAT lower cliff L_triv).
- Exact boundary behavior (int and float).
- Structural theory skipping (has_scalar_bound() == False).
- twin_spec=None handling.
- Non-finite (NaN, +inf, -inf), bool, and non-numeric bound rejection.
- Invalid twin_spec contract rejection.
- Gate 1-3 short-circuiting before Gate 4.
- TheoryBase default NotImplementedError and make_twin deficit guard.
"""

from typing import Any, cast

import pytest

from theories.base import (
    SolveResult,
    SpecContractError,
    TheoryBase,
    TheoryBoundaryError,
    load_theory,
)
from theories.registry import THEORY_REGISTRY
from verifiers.gates import run_gates

_DUMMY_SAT = SolveResult(sat=True, model={"ok": True}, formal_record={})
_DUMMY_UNSAT = SolveResult(sat=False, model=None, formal_record={})
_UNSET = object()


class _ScalarStubTheory(TheoryBase):
    """Minimal scalar-bounded TheoryBase stub for theory-agnostic Gate 4 tests."""

    def __init__(
        self,
        *,
        triv_sat: Any = 10,
        triv_unsat: Any = 2,
        sat_bound_override: Any = _UNSET,
        unsat_bound_override: Any = _UNSET,
        unconstrained_sat: bool = True,
        boundary_error: str | None = None,
    ) -> None:
        self.triv_sat = triv_sat
        self.triv_unsat = triv_unsat
        self.sat_bound_override = sat_bound_override
        self.unsat_bound_override = unsat_bound_override
        self.unconstrained_sat = unconstrained_sat
        self.boundary_error = boundary_error
        self.scalar_bound_calls = 0
        self.trivial_sat_calls = 0
        self.trivial_unsat_calls = 0

    def validate_boundary_conditions(self, spec: dict) -> None:
        if self.boundary_error is not None:
            raise TheoryBoundaryError(self.boundary_error)

    def solve_required_fields(self) -> frozenset:
        return frozenset({"bound"})

    def has_scalar_bound(self) -> bool:
        return True

    def validate_witness(self, spec: dict, model: dict) -> bool:
        return True

    def make_unconstrained(self, spec: dict) -> dict:
        return {**spec, "bound": 999}

    def solve(self, spec: dict) -> SolveResult:
        if not self.unconstrained_sat:
            return SolveResult(sat=False, model=None, formal_record={})
        return SolveResult(sat=True, model={"ok": True}, formal_record={})

    def scalar_bound(self, spec: dict) -> Any:
        self.scalar_bound_calls += 1
        if spec.get("role") == "unsat" and self.unsat_bound_override is not _UNSET:
            return self.unsat_bound_override
        if spec.get("role") != "unsat" and self.sat_bound_override is not _UNSET:
            return self.sat_bound_override
        return spec["bound"]

    def trivial_sat_bound(self, spec: dict) -> Any:
        self.trivial_sat_calls += 1
        return self.triv_sat

    def trivial_unsat_bound(self, spec: dict) -> Any:
        self.trivial_unsat_calls += 1
        return self.triv_unsat


class _StructuralStubTheory(TheoryBase):
    """Minimal structural TheoryBase stub (has_scalar_bound() == False)."""

    def __init__(self) -> None:
        self.scalar_bound_calls = 0
        self.trivial_sat_calls = 0
        self.trivial_unsat_calls = 0

    def solve_required_fields(self) -> frozenset:
        return frozenset({"items"})

    def has_scalar_bound(self) -> bool:
        return False

    def validate_witness(self, spec: dict, model: dict) -> bool:
        return True

    def scalar_bound(self, spec: dict) -> int | float:
        self.scalar_bound_calls += 1
        raise AssertionError("scalar_bound must not be called for structural theories")

    def trivial_sat_bound(self, spec: dict) -> int | float:
        self.trivial_sat_calls += 1
        raise AssertionError("trivial_sat_bound must not be called for structural theories")

    def trivial_unsat_bound(self, spec: dict) -> int | float:
        self.trivial_unsat_calls += 1
        raise AssertionError("trivial_unsat_bound must not be called for structural theories")


class _UnimplementedCliffStubTheory(TheoryBase):
    """Scalar-bounded TheoryBase stub that omits Gate 4 cliff methods."""

    def solve_required_fields(self) -> frozenset:
        return frozenset({"bound"})

    def has_scalar_bound(self) -> bool:
        return True

    def validate_witness(self, spec: dict, model: dict) -> bool:
        return True

    def make_unconstrained(self, spec: dict) -> dict:
        return {**spec, "bound": 999}

    def solve(self, spec: dict) -> SolveResult:
        return SolveResult(sat=True, model={"ok": True}, formal_record={})


def _make_spec(bound: Any = 5, *, role: str = "sat", theory: str = "stub_theory") -> dict:
    return {"theory": theory, "bound": bound, "role": role}


def test_default_check_nontriviality_false_preserves_legacy_behavior(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub = _ScalarStubTheory(triv_sat=10, triv_unsat=5)
    monkeypatch.setattr("verifiers.gates.load_theory", lambda _name: stub)

    sat_spec = _make_spec(bound=10, role="sat")
    unsat_twin = _make_spec(bound=1, role="unsat")

    res_no_twin = run_gates(sat_spec, _DUMMY_SAT, _DUMMY_UNSAT)
    res_with_twin = run_gates(
        sat_spec,
        _DUMMY_SAT,
        _DUMMY_UNSAT,
        twin_spec=unsat_twin,
    )

    assert res_no_twin.passed
    assert res_no_twin.gate is None
    assert res_with_twin.passed
    assert res_with_twin.gate is None
    assert stub.scalar_bound_calls == 0
    assert stub.trivial_sat_calls == 0
    assert stub.trivial_unsat_calls == 0


def test_unimplemented_cliff_methods_ignored_by_default_and_raise_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub = _UnimplementedCliffStubTheory()
    monkeypatch.setattr("verifiers.gates.load_theory", lambda _name: stub)
    spec = _make_spec(bound=5)

    legacy = run_gates(spec, _DUMMY_SAT, _DUMMY_UNSAT)
    assert legacy.passed

    with pytest.raises(NotImplementedError):
        run_gates(spec, _DUMMY_SAT, _DUMMY_UNSAT, check_nontriviality=True)


class _PartialCliffStubTheory(_UnimplementedCliffStubTheory):
    """Scalar-bounded stub implementing Gate 4a methods but omitting Gate 4b."""

    def scalar_bound(self, spec: dict) -> int | float:
        return spec["bound"]

    def trivial_sat_bound(self, spec: dict) -> int | float:
        return 10


def test_partial_cliff_implementation_raises_on_gate4b_when_twin_given(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub = _PartialCliffStubTheory()
    monkeypatch.setattr("verifiers.gates.load_theory", lambda _name: stub)

    res_no_twin = run_gates(
        _make_spec(bound=5),
        _DUMMY_SAT,
        _DUMMY_UNSAT,
        check_nontriviality=True,
        twin_spec=None,
    )
    assert res_no_twin.passed

    with pytest.raises(NotImplementedError):
        run_gates(
            _make_spec(bound=5),
            _DUMMY_SAT,
            _DUMMY_UNSAT,
            check_nontriviality=True,
            twin_spec=_make_spec(bound=3, role="unsat"),
        )


@pytest.mark.parametrize(
    ("sat_bound", "unsat_bound", "triv_sat", "triv_unsat"),
    [
        (5, 3, 10, 2),
        (9, 2, 10, 2),
        (4.5, 2.5, 5.0, 2.0),
        (4.99, 2.0, 5.0, 2.0),
    ],
)
def test_gate4_passes_inside_nontrivial_window(
    monkeypatch: pytest.MonkeyPatch,
    sat_bound: int | float,
    unsat_bound: int | float,
    triv_sat: int | float,
    triv_unsat: int | float,
) -> None:
    stub = _ScalarStubTheory(triv_sat=triv_sat, triv_unsat=triv_unsat)
    monkeypatch.setattr("verifiers.gates.load_theory", lambda _name: stub)

    res = run_gates(
        _make_spec(bound=sat_bound, role="sat"),
        _DUMMY_SAT,
        _DUMMY_UNSAT,
        check_nontriviality=True,
        twin_spec=_make_spec(bound=unsat_bound, role="unsat"),
    )

    assert res.passed
    assert res.gate is None
    assert res.signal is None


@pytest.mark.parametrize(
    ("sat_bound", "unsat_bound", "triv_sat", "triv_unsat", "expected_pass", "signal_tag"),
    [
        (10, 3, 10, 2, False, "Gate 4a"),
        (11, 3, 10, 2, False, "Gate 4a"),
        (9, 3, 10, 2, True, None),
        (6, 1, 10, 2, False, "Gate 4b"),
        (6, 2, 10, 2, True, None),
        (5.0, 2.5, 5.0, 2.0, False, "Gate 4a"),
        (4.5, 2.5, 5.0, 2.0, True, None),
        (4.5, 1.9, 5.0, 2.0, False, "Gate 4b"),
        (4.5, 2.0, 5.0, 2.0, True, None),
    ],
)
def test_gate4_exact_cliff_boundaries(
    monkeypatch: pytest.MonkeyPatch,
    sat_bound: int | float,
    unsat_bound: int | float,
    triv_sat: int | float,
    triv_unsat: int | float,
    expected_pass: bool,
    signal_tag: str | None,
) -> None:
    stub = _ScalarStubTheory(triv_sat=triv_sat, triv_unsat=triv_unsat)
    monkeypatch.setattr("verifiers.gates.load_theory", lambda _name: stub)

    res = run_gates(
        _make_spec(bound=sat_bound, role="sat"),
        _DUMMY_SAT,
        _DUMMY_UNSAT,
        check_nontriviality=True,
        twin_spec=_make_spec(bound=unsat_bound, role="unsat"),
    )

    assert res.passed is expected_pass
    if expected_pass:
        assert res.gate is None
        assert res.signal is None
        return
    assert res.gate == 4
    assert res.signal is not None
    assert signal_tag is not None and signal_tag in res.signal


def test_gate4_skips_structural_theory_without_calling_cliffs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub = _StructuralStubTheory()
    monkeypatch.setattr("verifiers.gates.load_theory", lambda _name: stub)

    spec = {"theory": "structural_stub", "items": ["a", "b"]}
    twin_spec = {"theory": "structural_stub", "items": ["a", "b"]}

    res_no_twin = run_gates(spec, _DUMMY_SAT, _DUMMY_UNSAT, check_nontriviality=True)
    res_with_twin = run_gates(
        spec,
        _DUMMY_SAT,
        _DUMMY_UNSAT,
        check_nontriviality=True,
        twin_spec=twin_spec,
    )

    assert res_no_twin.passed
    assert res_with_twin.passed
    assert stub.scalar_bound_calls == 0
    assert stub.trivial_sat_calls == 0
    assert stub.trivial_unsat_calls == 0


def test_gate4_twin_spec_none_checks_gate4a_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub = _ScalarStubTheory(triv_sat=10, triv_unsat=2)
    monkeypatch.setattr("verifiers.gates.load_theory", lambda _name: stub)

    res_pass = run_gates(
        _make_spec(bound=9),
        _DUMMY_SAT,
        _DUMMY_UNSAT,
        check_nontriviality=True,
        twin_spec=None,
    )
    assert res_pass.passed
    assert stub.trivial_unsat_calls == 0

    res_fail = run_gates(
        _make_spec(bound=10),
        _DUMMY_SAT,
        _DUMMY_UNSAT,
        check_nontriviality=True,
        twin_spec=None,
    )
    assert not res_fail.passed
    assert res_fail.gate == 4
    assert res_fail.signal is not None and "Gate 4a" in res_fail.signal
    assert stub.trivial_unsat_calls == 0


@pytest.mark.parametrize(
    "bad_value",
    [
        True,
        False,
        float("nan"),
        float("inf"),
        float("-inf"),
        None,
        "5",
    ],
)
@pytest.mark.parametrize(
    "position",
    ["sat_bound", "triv_sat", "unsat_bound", "triv_unsat"],
)
def test_gate4_rejects_nonfinite_bool_and_nonnumeric_values(
    monkeypatch: pytest.MonkeyPatch,
    bad_value: Any,
    position: str,
) -> None:
    kwargs: dict[str, Any] = {"triv_sat": 10, "triv_unsat": 2}
    if position == "sat_bound":
        kwargs["sat_bound_override"] = bad_value
    elif position == "triv_sat":
        kwargs["triv_sat"] = bad_value
    elif position == "unsat_bound":
        kwargs["unsat_bound_override"] = bad_value
    else:
        kwargs["triv_unsat"] = bad_value

    stub = _ScalarStubTheory(**kwargs)
    monkeypatch.setattr("verifiers.gates.load_theory", lambda _name: stub)

    with pytest.raises(SpecContractError):
        run_gates(
            _make_spec(bound=5, role="sat"),
            _DUMMY_SAT,
            _DUMMY_UNSAT,
            check_nontriviality=True,
            twin_spec=_make_spec(bound=3, role="unsat"),
        )


def test_gate4_rejects_invalid_twin_spec_contracts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub = _ScalarStubTheory(triv_sat=10, triv_unsat=2)
    monkeypatch.setattr("verifiers.gates.load_theory", lambda _name: stub)
    sat_spec = _make_spec(bound=5, role="sat")

    with pytest.raises(SpecContractError, match="dict"):
        run_gates(
            sat_spec,
            _DUMMY_SAT,
            _DUMMY_UNSAT,
            check_nontriviality=True,
            twin_spec=cast(Any, "not_a_dict"),
        )

    with pytest.raises(SpecContractError, match="theory"):
        run_gates(
            sat_spec,
            _DUMMY_SAT,
            _DUMMY_UNSAT,
            check_nontriviality=True,
            twin_spec=_make_spec(bound=3, role="unsat", theory="other_theory"),
        )

    with pytest.raises(SpecContractError, match="bound"):
        run_gates(
            sat_spec,
            _DUMMY_SAT,
            _DUMMY_UNSAT,
            check_nontriviality=True,
            twin_spec={"theory": "stub_theory", "role": "unsat"},
        )

    # Contract violation is caught even when Gate 4a would also fail.
    with pytest.raises(SpecContractError, match="theory"):
        run_gates(
            _make_spec(bound=99, role="sat"),
            _DUMMY_SAT,
            _DUMMY_UNSAT,
            check_nontriviality=True,
            twin_spec=_make_spec(bound=3, role="unsat", theory="other_theory"),
        )

    # twin_spec omitting "theory" is permitted when required fields are present.
    res_no_theory_key = run_gates(
        sat_spec,
        _DUMMY_SAT,
        _DUMMY_UNSAT,
        check_nontriviality=True,
        twin_spec={"bound": 3, "role": "unsat"},
    )
    assert res_no_theory_key.passed


def test_gate4_does_not_run_when_earlier_gates_fail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub = _ScalarStubTheory(triv_sat=10, triv_unsat=2, boundary_error="bad start")
    monkeypatch.setattr("verifiers.gates.load_theory", lambda _name: stub)
    sat_spec = _make_spec(bound=99, role="sat")
    unsat_twin = _make_spec(bound=0, role="unsat")

    res_g0 = run_gates(
        sat_spec,
        _DUMMY_SAT,
        _DUMMY_UNSAT,
        check_nontriviality=True,
        twin_spec=unsat_twin,
    )
    assert not res_g0.passed and res_g0.gate == 0

    stub.boundary_error = None

    res_g1 = run_gates(
        sat_spec,
        _DUMMY_UNSAT,
        _DUMMY_UNSAT,
        check_nontriviality=True,
        twin_spec=unsat_twin,
    )
    assert not res_g1.passed and res_g1.gate == 1

    res_g2 = run_gates(
        sat_spec,
        _DUMMY_SAT,
        _DUMMY_SAT,
        check_nontriviality=True,
        twin_spec=unsat_twin,
    )
    assert not res_g2.passed and res_g2.gate == 2

    stub.unconstrained_sat = False
    res_g3 = run_gates(
        sat_spec,
        _DUMMY_SAT,
        _DUMMY_UNSAT,
        check_nontriviality=True,
        twin_spec=unsat_twin,
    )
    assert not res_g3.passed and res_g3.gate == 3
    assert stub.scalar_bound_calls == 0
    assert stub.trivial_sat_calls == 0
    assert stub.trivial_unsat_calls == 0


def test_theory_base_defaults_and_make_twin_deficit_guard() -> None:
    base = TheoryBase()
    with pytest.raises(NotImplementedError):
        base.make_twin({})
    with pytest.raises(NotImplementedError):
        base.scalar_bound({})
    with pytest.raises(NotImplementedError):
        base.trivial_sat_bound({})
    with pytest.raises(NotImplementedError):
        base.trivial_unsat_bound({})

    structural = load_theory("step_precedence")
    spec = {
        "theory": "step_precedence",
        "entities": ["A", "B"],
        "dependencies": [["A", "B"]],
    }
    twin_int = structural.make_twin(spec, deficit=1)
    twin_float = structural.make_twin(spec, deficit=1.0)
    assert twin_int["dependencies"] == [["A", "B"], ["B", "A"]]
    assert twin_float["dependencies"] == [["A", "B"], ["B", "A"]]

    for bad_deficit in (
        True,
        False,
        float("nan"),
        float("inf"),
        float("-inf"),
        "1",
        None,
        0,
        -1,
        0.0,
        -0.5,
    ):
        with pytest.raises(ValueError, match="deficit"):
            structural.make_twin(spec, deficit=cast(Any, bad_deficit))

    for non_unit in (0.5, 2, 1.5):
        with pytest.raises(NotImplementedError, match="non-unit deficit"):
            structural.make_twin(spec, deficit=non_unit)

    for theory_name in sorted(THEORY_REGISTRY):
        theory = load_theory(theory_name)
        with pytest.raises(ValueError, match="deficit"):
            theory.make_twin({}, deficit=cast(Any, True))
        if not theory.has_scalar_bound():
            with pytest.raises(NotImplementedError, match="non-unit deficit"):
                theory.make_twin({}, deficit=2)
