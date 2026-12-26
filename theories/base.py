"""
shared data classes and abstract interface for all theories.

GateResult and SolveResult are the canonical return types used throughout the
gate pipeline and catalog builder. TheoryBase defines the interface every theory
module must implement; gates.py and build_annotated_catalog.py program against
this interface exclusively.
"""

import importlib
import math
from dataclasses import dataclass


@dataclass
class GateResult:
    passed: bool
    gate: int | None    # 0 = pre-gate, 1-4; None if all gates passed
    signal: str | None  # failure description returned to generator; None on pass


@dataclass
class SolveResult:
    sat: bool
    model: dict | None      # step-by-step state assignment; None if UNSAT
    formal_record: dict     # tau, L_min, N_paths, sat_certificate / unsat_certificate


class SpecContractError(ValueError):
    """Raised when a spec violates the structural schema contract at a system boundary."""


class TheoryBoundaryError(ValueError):
    """Raised by validate_boundary_conditions when domain boundary constraints are violated."""


class TheoryBase:

    def prefilter(self, spec: dict) -> bool:
        raise NotImplementedError

    def solve(self, spec: dict) -> SolveResult:
        raise NotImplementedError

    def make_twin(self, spec: dict, *, deficit: int | float = 1) -> dict:
        """Return an UNSAT twin of spec by tightening the constraint by deficit.

        Default deficit=1 preserves canonical Benchmark/Eval behavior.
        Scalar-bounded theories (has_scalar_bound() returns True) may support
        positive non-unit deficit values to synthesize UNSAT twins with a
        controlled deficit below the feasibility threshold. Structural theories
        only accept the default deficit=1 (see _require_unit_deficit): they
        raise ValueError for invalid deficits (bool, non-finite, <= 0) and
        NotImplementedError for any other positive value (e.g. 2 or 1.5).
        Scalar-bounded theories apply their own validators, which may reject
        non-integer floats such as 1.5 with ValueError.
        """
        raise NotImplementedError

    def _require_unit_deficit(self, deficit: int | float) -> None:
        """Validate that deficit is a finite unit value (1 or 1.0, not bool).

        Shared guard for structural theories and scalar-bounded theories that
        do not yet support non-unit deficit values. Must be called before any
        spec validation so malformed deficits are reported first.

        Raises ValueError for bool, non-numeric, non-finite, or non-positive
        deficit values (invalid input for every theory). Raises
        NotImplementedError for valid positive deficit values other than 1.
        """
        if (
            isinstance(deficit, bool)
            or not isinstance(deficit, (int, float))
            or not math.isfinite(deficit)
            or deficit <= 0
        ):
            raise ValueError(
                f"{self.__class__.__name__}.make_twin: deficit must be a positive "
                f"finite int or float (not bool), got {deficit!r}"
            )
        if deficit != 1:
            raise NotImplementedError(
                f"{self.__class__.__name__}.make_twin: non-unit deficit={deficit!r} "
                "is not supported"
            )

    def has_scalar_bound(self) -> bool:
        """
        Return True if satisfiability is constrained by a finite scalar bound
        (e.g. capacity, workstation count, path budget) subject to Gate 3.
        Default True. Override to False for purely structural theories
        (acyclicity, 2-SAT, Eulerian parity, planarity) where no relaxing scalar exists.
        """
        return True

    def make_unconstrained(self, spec: dict) -> dict:
        """
        Return a copy of spec with the scalar bound relaxed to a non-binding value
        (e.g. capacity = len(objects), budget = |E|).
        Only called by run_gates when has_scalar_bound() is True.
        Raises NotImplementedError for scalar-bounded theories that omit this.
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} declares has_scalar_bound()=True "
            "but does not implement make_unconstrained()."
        )

    def valid_state(self, spec: dict, state: dict) -> bool:
        """
        Returns True iff `state` satisfies all structural constraints for this theory.
        Called by gates.py pre-gate on spec['start'] and spec['goal'].
        """
        raise NotImplementedError

    def validate_boundary_conditions(self, spec: dict) -> None:
        """
        Validate spec schema invariants and (when applicable) initial/terminal
        boundaries of spec. Called by run_gates at the pre-gate, before any
        solver runs. Base default is a no-op for minimal test stubs; Core Suite
        theories override this to enforce deeper schema validation at Pre-gate
        (and explicit start/goal state checks for state-transition theories).

        Raise TheoryBoundaryError for domain boundary violations (valid schema, but
        start/goal states break exclusion rules or similar). run_gates catches this
        and returns GateResult(gate=0) -- a soft re-propose signal to the generator.

        Raise SpecContractError for schema violations that the top-level
        key-presence check does not cover (e.g. sub-key mismatches, type errors,
        malformed nested structures). These propagate through run_gates uncaught --
        a hard abort. Do NOT raise TheoryBoundaryError for these cases; that would
        misclassify a generator programming defect as a recoverable state proposal.
        """
        return

    def validate_witness(self, spec: dict, model: dict) -> bool:
        """
        Pure Python (no solver) replay of a SAT witness.
        Called by gates.py between Gates 2 and 3 on result_sat.model.
        Returns True iff the witness satisfies all constraints at every step.
        If this returns False on a witness the solver called SAT, that is a
        solver error -- the caller must hard-fail, not certify.
        """
        raise NotImplementedError

    def equivalence_check(self, spec_orig: dict, spec_extr: dict) -> bool | None:
        # Prose pipeline only -- not called by run_gates or the solver tests
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Prose pipeline interface (spec_to_prose, prose_to_spec, equivalence_gate)
    # ------------------------------------------------------------------

    def format_template_vars(self, spec: dict, theme_data: dict) -> dict:
        """Return the variable dict for str.format(**vars) in spec_to_prose.wrap()."""
        raise NotImplementedError

    def extractor_schema(self) -> type:
        """Return the Pydantic BaseModel class used as response_format in prose_to_spec.extract()."""
        raise NotImplementedError

    def required_fields(self) -> frozenset:
        """Fields the equivalence gate pre-checks before calling equivalence_check()."""
        raise NotImplementedError

    def out_port_keys(self) -> frozenset:
        """Macro-DAG out-port names (UpperSnakeCase) emitted by this theory's solver."""
        raise NotImplementedError

    def target_threshold(self, in_port: str) -> int | float:
        """Return the in-port value at which this theory crosses SAT/UNSAT.
        Defined for metric-overlay theories (has_scalar_bound() returns True).
        Call solve() on a spec before querying - returns the cached structural
        threshold derived from that spec's problem instance.
        Raises NotImplementedError for structural theories (no monotone scalar threshold).
        """
        raise NotImplementedError

    def scalar_bound(self, spec: dict) -> int | float:
        """Return the active scalar bound carried by spec.

        Defined for metric-overlay theories (has_scalar_bound() returns True),
        enabling theory-agnostic inspection in verifiers/gates.py (Gate 4)
        without branching on theory-specific spec field names.
        Raises NotImplementedError for structural theories or subclasses that
        have not implemented the cliff interface.
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement scalar_bound()."
        )

    def trivial_sat_bound(self, spec: dict) -> int | float:
        """Return the tightest trivial SAT upper cliff U_triv(G) for spec.

        Defined for metric-overlay theories (has_scalar_bound() returns True).
        A SAT spec with scalar_bound(spec) >= trivial_sat_bound(spec) is
        trivially satisfiable without solving the underlying problem and fails
        Gate 4a when check_nontriviality=True.
        Raises NotImplementedError for structural theories (no scalar bound).
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement trivial_sat_bound()."
        )

    def trivial_unsat_bound(self, spec: dict) -> int | float:
        """Return the tightest trivial UNSAT lower cliff L_triv(G) for spec.

        Defined for metric-overlay theories (has_scalar_bound() returns True).
        An UNSAT twin with scalar_bound(twin_spec) < trivial_unsat_bound(twin_spec)
        is trivially unsatisfiable by a local scan and fails Gate 4b when
        check_nontriviality=True and twin_spec is provided.
        Raises NotImplementedError for structural theories (no scalar bound).
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement trivial_unsat_bound()."
        )

    def solve_required_fields(self) -> frozenset:
        """
        Fields required in spec for solving and gate validation.
        Defaults to required_fields(). Override when the solve contract differs
        from the equivalence-gate contract.
        """
        try:
            return self.required_fields()
        except NotImplementedError:
            raise NotImplementedError(
                f"{self.__class__.__name__} must implement solve_required_fields() "
                "(or required_fields()) to define its required spec contract."
            ) from None

    def diagnose(self, spec_orig: dict, spec_extr: dict) -> str:
        """Return an actionable error code when equivalence_check() returned False."""
        raise NotImplementedError

    def preprocess_spec(self, spec: dict, cli_args: dict) -> dict:
        """
        Apply theory-specific pre-processing to a spec before the prose pipeline runs.

        cli_args is a dict of extra CLI arguments forwarded from certify_prose __main__
        (e.g. {"vocab": "forge"}). Default implementation is the identity.

        Override to apply a presentation-layer transformation (e.g. vocab substitution
        for step_precedence) that should not persist to the spec file on disk.
        """
        return spec

    def constraint_leak_patterns(self) -> list[tuple[str, str]]:
        """
        Regex patterns for the constraint_leak check that are specific to this theory's prose style.

        Each entry is (regex_pattern, label). certify_prose passes these to prose_checks.check().
        Default: empty - no constraint-language check. Theories that require narrative encoding
        (e.g. pair_exclusion L3) override this with their forbidden-language patterns.
        """
        return []


def load_theory(theory_name: str) -> "TheoryBase":
    try:
        mod = importlib.import_module(f"theories.{theory_name}.solver")
    except ModuleNotFoundError as e:
        raise ImportError(f"Cannot load module for theory '{theory_name}': {e}") from e
    candidates = {
        obj for attr in dir(mod)
        if isinstance(obj := getattr(mod, attr, None), type)
        and issubclass(obj, TheoryBase)
        and obj is not TheoryBase
        and obj.__module__ == mod.__name__
    }
    if not candidates:
        raise ImportError(f"No TheoryBase subclass found in theories.{theory_name}.solver")
    if len(candidates) > 1:
        names = sorted(c.__name__ for c in candidates)
        raise ImportError(
            f"Multiple TheoryBase subclasses found in theories.{theory_name}.solver: {names}"
        )
    return next(iter(candidates))()
