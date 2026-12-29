"""
1-unit quality gate pipeline for generated puzzle specs.

Runs pre-gate and Gates 1-3 (plus optional Gate 4 [nontriviality-cliff]) in order against a
(spec, SAT result, UNSAT result) triple. Returns on the first failure with
a diagnostic signal for the generator.

Gate sequence:
  Pre  -- start and goal are valid states under theory constraints
  1    -- SAT twin (capacity = tau) is solvable
  2    -- UNSAT twin (capacity = tau-1) is unsolvable
           replay validator runs between Gates 2 and 3 as an independent check
  3    -- UNSAT twin is unsolvable only due to scalar bound, not structural unreachability
  4    -- (opt-in via check_nontriviality=True) scalar bounds stay inside the
          non-trivial cliff window: sat_bound < U_triv and (if twin_spec given)
          unsat_bound >= L_triv
"""

import math
from collections.abc import Callable

from theories.base import (
    GateResult,
    SolveResult,
    SpecContractError,
    TheoryBase,
    TheoryBoundaryError,
    load_theory,
)


def _require_finite_scalar(value: object, label: str) -> int | float:
    """Validate that a Gate 4 [nontriviality-cliff] scalar bound or cliff value is a finite non-bool number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SpecContractError(
            f"run_gates Gate 4: {label} must be a finite int or float (not bool), "
            f"got {value!r}"
        )
    if not math.isfinite(value):
        raise SpecContractError(
            f"run_gates Gate 4: {label} must be finite, got {value!r}"
        )
    return value


def _read_finite_scalar(
    fn: Callable[[dict], object],
    spec: dict,
    label: str,
) -> int | float:
    """Call a Gate 4 [nontriviality-cliff] scalar/cliff accessor and require a finite non-bool numeric value."""
    try:
        value = fn(spec)
    except SpecContractError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise SpecContractError(
            f"run_gates Gate 4: {label} rejected malformed spec: {exc}"
        ) from exc
    return _require_finite_scalar(value, label)


def _validate_twin_spec(theory: TheoryBase, spec: dict, twin_spec: object) -> dict:
    """Validate that twin_spec is a dict matching spec's theory and field contract."""
    if not isinstance(twin_spec, dict):
        raise SpecContractError(
            f"run_gates Gate 4: twin_spec must be a dict, got {type(twin_spec).__name__}"
        )
    if "theory" in twin_spec and twin_spec["theory"] != spec["theory"]:
        raise SpecContractError(
            f"run_gates Gate 4: twin_spec theory {twin_spec['theory']!r} "
            f"does not match spec theory {spec['theory']!r}"
        )
    missing = theory.solve_required_fields() - twin_spec.keys()
    if missing:
        raise SpecContractError(
            f"run_gates Gate 4: twin_spec for theory {spec['theory']!r} "
            f"missing required fields: {sorted(missing)}"
        )
    return twin_spec


def _run_gate4_nontriviality(
    theory: TheoryBase,
    spec: dict,
    twin_spec: dict | None,
) -> GateResult | None:
    """Run opt-in Gate 4a [sat-upper-cliff] (SAT) and Gate 4b [unsat-lower-cliff] (UNSAT) triviality cliff checks."""
    validated_twin = (
        _validate_twin_spec(theory, spec, twin_spec)
        if twin_spec is not None
        else None
    )
    sat_bound = _read_finite_scalar(theory.scalar_bound, spec, "scalar_bound(spec)")
    unsat_bound = (
        _read_finite_scalar(
            theory.scalar_bound, validated_twin, "scalar_bound(twin_spec)"
        )
        if validated_twin is not None
        else None
    )
    triv_sat = _read_finite_scalar(
        theory.trivial_sat_bound, spec, "trivial_sat_bound(spec)"
    )
    if not (sat_bound < triv_sat):
        return GateResult(
            passed=False,
            gate=4,
            signal=(
                f"Gate 4a failed: SAT scalar bound {sat_bound} >= trivial SAT cliff "
                f"{triv_sat} -- trivially SAT; re-propose"
            ),
        )
    if validated_twin is None or unsat_bound is None:
        return None
    triv_unsat = _read_finite_scalar(
        theory.trivial_unsat_bound, validated_twin, "trivial_unsat_bound(twin_spec)"
    )
    if unsat_bound < triv_unsat:
        return GateResult(
            passed=False,
            gate=4,
            signal=(
                f"Gate 4b failed: UNSAT scalar bound {unsat_bound} < trivial UNSAT cliff "
                f"{triv_unsat} -- trivially UNSAT; re-propose"
            ),
        )
    return None


def run_gates(
    spec: dict,
    result_sat: SolveResult,
    result_unsat: SolveResult,
    *,
    check_nontriviality: bool = False,
    twin_spec: dict | None = None,
) -> GateResult:
    """
    1-unit baseline: pre-gate then Gates 1-3 (and optional Gate 4 [nontriviality-cliff]) in order.
    Returns GateResult(passed=True) if all pass.
    Returns GateResult(passed=False, gate=N, signal=...) on the first failure.

    Gate sequence:
      Pre  (P-time) -- start and goal are valid states
      1    -- SAT twin is SAT
      2    -- UNSAT twin is UNSAT
             validate_witness called on the SAT witness before Gate 3 [bound-sole-cause]
      3    -- scalar bound is the sole cause of UNSAT: solver on instance with
             bound relaxed to a non-binding value must return SAT; if still UNSAT,
             goal is structurally unreachable independent of the scalar bound
      4    -- (when check_nontriviality=True and theory.has_scalar_bound() is True)
             Gate 4a [sat-upper-cliff] verifies scalar_bound(spec) < trivial_sat_bound(spec);
             Gate 4b [unsat-lower-cliff] (when twin_spec is provided) verifies
             scalar_bound(twin_spec) >= trivial_unsat_bound(twin_spec).
    """
    # Phase 1: framework boundary -- 'theory' is the only framework-level key
    if not isinstance(spec, dict):
        raise SpecContractError(
            f"run_gates: spec must be a dict, got {type(spec).__name__}"
        )
    if "theory" not in spec:
        raise SpecContractError("run_gates: missing required framework key 'theory'")
    theory_name = spec["theory"]
    if not isinstance(theory_name, str) or not theory_name.isidentifier():
        raise SpecContractError(
            f"run_gates: 'theory' must be a valid identifier string, got {theory_name!r}"
        )
    try:
        theory = load_theory(theory_name)
    except ImportError as exc:
        cause = exc.__cause__
        if (
            isinstance(cause, ModuleNotFoundError)
            and cause.name
            in {f"theories.{theory_name}", f"theories.{theory_name}.solver"}
        ):
            raise SpecContractError(
                f"run_gates: unknown theory {theory_name!r}: {exc}"
            ) from exc
        raise

    # Phase 2: theory boundary -- delegate field contract to the theory
    missing = theory.solve_required_fields() - spec.keys()
    if missing:
        raise SpecContractError(
            f"run_gates: spec for theory {theory_name!r} missing required fields: "
            f"{sorted(missing)}"
        )

    # --- Pre-gate ---
    try:
        theory.validate_boundary_conditions(spec)
    except TheoryBoundaryError as exc:
        return GateResult(passed=False, gate=0, signal=str(exc))

    # --- Gate 1 [sat-twin] ---
    if not result_sat.sat:
        return GateResult(
            passed=False,
            gate=1,
            signal="SAT twin returned UNSAT -- candidate inconsistent; re-propose",
        )

    # --- Gate 2 [unsat-twin] ---
    if result_unsat.sat:
        return GateResult(
            passed=False,
            gate=2,
            signal="UNSAT twin returned SAT -- twin construction may be incorrect for this spec; re-propose",
        )

    # --- Replay validator (between Gates 2 and 3) ---
    # Independent of Z3 -- if this disagrees with result_sat, the solver is wrong.
    # Explicit RuntimeError, not assert -- assert is compiled away under python -O.
    if result_sat.model is None:
        raise RuntimeError(
            "CRITICAL SOLVER DEFECT: solver returned sat=True but model is None"
        )
    if not theory.validate_witness(spec, result_sat.model):
        raise RuntimeError(
            f"CRITICAL SOLVER DEFECT: solver returned SAT but witness failed replay validation. "
            f"model={result_sat.model}"
        )

    # --- Gate 3 [bound-sole-cause] ---
    # Verify the scalar bound is the sole cause of UNSAT.
    # Run solver on spec with scalar bound relaxed to a trivial upper bound.
    # Must return SAT. If still UNSAT, goal/target is structurally unreachable
    # independent of the scalar bound.
    if not theory.has_scalar_bound():
        return GateResult(passed=True, gate=None, signal=None)

    result_unconstrained = theory.solve(theory.make_unconstrained(spec))

    if not result_unconstrained.sat:
        return GateResult(
            passed=False,
            gate=3,
            signal=(
                "UNSAT twin is UNSAT even with scalar bound relaxed -- "
                "instance is structurally unreachable independent of bound; re-propose"
            ),
        )

    # --- Gate 4 [nontriviality-cliff] (opt-in non-triviality cliff check) ---
    if check_nontriviality:
        gate4_failure = _run_gate4_nontriviality(theory, spec, twin_spec)
        if gate4_failure is not None:
            return gate4_failure

    return GateResult(passed=True, gate=None, signal=None)
