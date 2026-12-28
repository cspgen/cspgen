"""
Pydantic v2 models for pair_exclusion puzzle specs.

Two model classes:
  PairExclusionSpec   -- minimal authoring input (what humans / upstream generators write)
  CertifiedPuzzleSpec -- enriched output from backward_synthesizer.py and catalog pipeline

Use model_json_schema() to regenerate schemas/pair_exclusion/certified_puzzle_spec.json.
See docs/guides/spec_model_guide.md for spec model design patterns.
"""

from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    model_validator,
)


def _reject_bool_fields(data: Any, fields: tuple[str, ...]) -> Any:
    """Reject bool inputs on integer fields before Pydantic v2 lax int coercion (R7)."""
    if isinstance(data, dict):
        for field in fields:
            if isinstance(data.get(field), bool):
                raise ValueError(f"{field} must be an integer, not bool; got {data[field]!r}")
    return data


# ---------------------------------------------------------------------------
# Sub-models
# ---------------------------------------------------------------------------

class WitnessStep(BaseModel):
    model_config = ConfigDict(extra="forbid")

    step: int = Field(ge=1, description="1-indexed crossing number.")
    cargo: list[str] = Field(description="Non-escort objects on the boat. Empty = escort crosses alone.")
    dir: Literal["L->R", "R->L"] = Field(description="Crossing direction.")

    @model_validator(mode="before")
    @classmethod
    def _reject_bool_for_int_fields(cls, data: Any) -> Any:
        return _reject_bool_fields(data, ("step",))


class PairExclusionSemantics(BaseModel):
    """Explicit operational semantics for pair_exclusion specs."""

    model_config = ConfigDict(extra="forbid")

    capacity_excludes_escort: Literal[True] = Field(
        default=True,
        description=(
            "True: capacity bounds non-escort cargo only "
            "(boat holds escort plus up to capacity non-escort objects)."
        ),
    )
    escort_suppresses_predation_on_bank_and_boat: Literal[True] = Field(
        default=True,
        description=(
            "True: predation pairs are forbidden only on the unattended bank "
            "where the escort is absent (suppressed on escort's bank and in the boat)."
        ),
    )
    predation_undirected: Literal[True] = Field(
        default=True,
        description="True: each [u, v] pair in predation is symmetric / unordered.",
    )

    @model_validator(mode="before")
    @classmethod
    def _reject_non_bool_flags(cls, data: Any) -> Any:
        if isinstance(data, dict):
            for field in (
                "capacity_excludes_escort",
                "escort_suppresses_predation_on_bank_and_boat",
                "predation_undirected",
            ):
                if field in data and not isinstance(data[field], bool):
                    raise ValueError(f"{field} must be boolean True, got {data[field]!r}")
        return data


class PuzzleGrade(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tier: Literal["S", "A", "B", "REJECT"] = Field(
        description="Quality tier. S = top-grade; REJECT = degenerate or trivially easy."
    )
    score: int = Field(ge=0, le=100, description="Numeric score underlying the tier.")
    n_backtracking_steps: int = Field(
        ge=0,
        description=(
            "Number of non-empty R->L return crossings (len(cargo) > 0) in the witness. "
            "Empty returns are structural necessities; non-empty returns are deliberate "
            "backtracking to avoid predation violations. Higher = harder."
        ),
    )
    unique_solution: StrictBool = Field(description="True iff N_paths = 1.")
    rejection_reasons: list[str] = Field(
        default_factory=list,
        description="Non-empty only when tier is REJECT.",
    )

    @model_validator(mode="before")
    @classmethod
    def _reject_bool_for_int_fields(cls, data: Any) -> Any:
        return _reject_bool_fields(data, ("score", "n_backtracking_steps"))


class UnsatCertificate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["structural"]
    theorem: Literal["Koenig"]
    capacity: int = Field(description="Capacity of the UNSAT twin (0 <= capacity < tau).")
    tau: int = Field(description="Vertex cover number / maximum matching size used in the proof.")
    matching: list[tuple[str, str]] = Field(
        description="Koenig maximum matching: tau disjoint predation pairs with no shared object."
    )
    proof: str = Field(description="One-line proof statement.")
    argument: str = Field(description="Plain-language explanation of the UNSAT proof.")

    @model_validator(mode="before")
    @classmethod
    def _reject_bool_for_int_fields(cls, data: Any) -> Any:
        return _reject_bool_fields(data, ("capacity", "tau"))

    @model_validator(mode="after")
    def _check_matching_structure(self) -> "UnsatCertificate":
        if self.capacity < 0 or self.capacity >= self.tau:
            raise ValueError(
                f"UnsatCertificate capacity ({self.capacity}) must satisfy 0 <= capacity < tau ({self.tau})"
            )
        if len(self.matching) != self.tau:
            raise ValueError(
                f"matching length ({len(self.matching)}) does not match tau ({self.tau})"
            )
        # Defense-in-depth: tuple arity is enforced by Pydantic's tuple[str, str] core validator,
        # but asserted here defensively against manual validator calls or schema widening.
        for pair in self.matching:
            if len(pair) != 2:
                raise ValueError(
                    f"each matching pair must be a 2-tuple (u, v); got {pair!r}"
                )
        matching_nodes = [x for pair in self.matching for x in pair]
        if len(set(matching_nodes)) != 2 * len(self.matching):
            raise ValueError(
                f"matching pairs must be disjoint with no shared vertices; got {self.matching}"
            )
        return self


class StructuralOptimalityCertificate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["structural"]
    theorem: str = Field(description="Named Q-theorem (e.g. Q7 for empty-predation shuttle bound).")
    preconditions: dict | None = None
    lower_bound_formula: str | None = None
    proven_lower_bound: int
    witness_length: int | None = None
    parity: Literal["odd", "even"] | None = None
    claim: str

    @model_validator(mode="before")
    @classmethod
    def _reject_bool_for_int_fields(cls, data: Any) -> Any:
        return _reject_bool_fields(data, ("proven_lower_bound", "witness_length"))


class ComputationalOptimalityCertificate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["computational"]
    solver: Literal["Z3_BMC", "BFS", "Z3+BFS"]
    depth_checked: int = Field(
        description="All crossing counts up to and including this value were proved unreachable. Equals L_min - 1."
    )
    proven_lower_bound: int
    claim: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _reject_bool_for_int_fields(cls, data: Any) -> Any:
        return _reject_bool_fields(data, ("depth_checked", "proven_lower_bound"))


class BFSFrontierOptimalityCertificate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["bfs_frontier"]
    proven_lower_bound: int
    witness_length: int | None = None
    frontier_sizes: list[int] | None = None
    frontier_store: None = Field(
        default=None,
        description="Ephemeral in-memory search store; permanently null in serialized specs.",
    )
    parity: Literal["odd", "even"] | None = None

    @model_validator(mode="before")
    @classmethod
    def _reject_bool_for_int_fields(cls, data: Any) -> Any:
        _reject_bool_fields(data, ("proven_lower_bound", "witness_length"))
        if isinstance(data, dict) and isinstance(data.get("frontier_sizes"), list):
            for idx, item in enumerate(data["frontier_sizes"]):
                if isinstance(item, bool):
                    raise ValueError(
                        f"frontier_sizes[{idx}] must be an integer, not bool; got {item!r}"
                    )
        return data


OptimalityCertificate = Annotated[
    StructuralOptimalityCertificate | ComputationalOptimalityCertificate | BFSFrontierOptimalityCertificate,
    Field(discriminator="type"),
]


class PairExclusionUnitResult(BaseModel):
    """Minimal MacroDAG formal record - bare solver output for SAT and UNSAT pair_exclusion units."""

    model_config = ConfigDict(extra="forbid")

    tau: int = Field(ge=0, description="Vertex cover number of the predation graph.")
    L_min: int | None = Field(default=None, description="Certified minimum number of crossings. Null on UNSAT.")
    N_paths: int = Field(ge=0, description="Number of distinct optimal solutions at L_min. Zero on UNSAT.")
    sat_certificate: Literal["SAT"] | None = Field(default=None, description="Constant confirming SAT at the given capacity.")
    unsat_certificate: Literal["UNSAT"] | None = Field(default=None, description="Constant confirming UNSAT. Present when no crossing sequence exists.")
    edit_distance: int | None = Field(default=None, description="Edit distance from a reference spec. Null when not computed.")

    @model_validator(mode="before")
    @classmethod
    def _reject_bool_for_int_fields(cls, data: Any) -> Any:
        if isinstance(data, dict):
            for field in ("tau", "N_paths", "L_min", "edit_distance"):
                if isinstance(data.get(field), bool):
                    raise ValueError(
                        f"{field} must be an integer, not bool; got {data[field]!r}"
                    )
        return data

    @model_validator(mode="after")
    def _check_modality(self) -> "PairExclusionUnitResult":
        sat = self.sat_certificate is not None
        unsat = self.unsat_certificate is not None
        if sat == unsat:
            raise ValueError(
                "exactly one of sat_certificate/unsat_certificate must be non-null"
            )
        if sat:
            if self.L_min is None:
                raise ValueError("sat_certificate='SAT' requires L_min to be non-null")
            if self.L_min < 1:
                raise ValueError(f"sat_certificate='SAT' requires L_min >= 1, got {self.L_min}")
            if self.N_paths < 1:
                raise ValueError(f"sat_certificate='SAT' requires N_paths >= 1, got {self.N_paths}")
        else:
            if self.L_min is not None:
                raise ValueError("unsat_certificate='UNSAT' requires L_min to be null")
            if self.N_paths != 0:
                raise ValueError(f"unsat_certificate='UNSAT' requires N_paths == 0, got {self.N_paths}")
        return self


# ---------------------------------------------------------------------------
# Core models
# ---------------------------------------------------------------------------

class PairExclusionSpec(BaseModel):
    """Minimal authoring spec. All fields required except tau, _description, _convention."""

    model_config = ConfigDict(extra="allow")

    theory: Literal["pair_exclusion"] = "pair_exclusion"
    objects: list[str] = Field(min_length=2, description="All objects including the escort.")
    escort: str = Field(description="The object always present on the boat.")
    start: dict[str, Literal["L", "R"]] = Field(description="Starting bank for each object.")
    goal: dict[str, Literal["L", "R"]] = Field(description="Target bank for each object.")
    predation: list[tuple[str, str]] = Field(
        default_factory=list,
        description="Forbidden unsupervised pairs. Order within a pair is irrelevant.",
    )
    capacity: int = Field(
        ge=1,
        description=(
            "Maximum non-escort cargo objects per crossing "
            "(excludes escort; boat holds escort plus up to capacity objects)."
        ),
    )
    semantics: PairExclusionSemantics = Field(
        default_factory=PairExclusionSemantics,
        description=(
            "Explicit operational semantics disambiguating cargo capacity (excludes escort), "
            "unattended-bank predation suppression, and undirected predation pairs."
        ),
    )
    tau: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Vertex cover number of the predation graph (= maximum matching size nu(G) by "
            "Koenig's theorem). Computed automatically if absent."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _reject_bool_for_numeric_fields(cls, data: Any) -> Any:
        if isinstance(data, dict):
            for field in ("capacity", "tau"):
                if isinstance(data.get(field), bool):
                    raise ValueError(
                        f"{field} must be an integer, not bool; got {data[field]!r}"
                    )
        return data

    @model_validator(mode="after")
    def _check_authoring_invariants(self) -> "PairExclusionSpec":
        obj_set = set(self.objects)
        if len(self.objects) != len(obj_set):
            duplicates = {x for x in self.objects if self.objects.count(x) > 1}
            raise ValueError(
                f"objects list must contain unique elements; duplicates found: {sorted(duplicates, key=str)}"
            )
        if self.escort not in obj_set:
            raise ValueError(f"escort '{self.escort}' must be in objects")
        if set(self.start) != obj_set:
            raise ValueError("start keys must exactly match objects")
        if set(self.goal) != obj_set:
            raise ValueError("goal keys must exactly match objects")
        if self.start == self.goal:
            raise ValueError("start and goal states must differ")

        seen_predation: set[frozenset] = set()
        for u, v in self.predation:
            if u not in obj_set or v not in obj_set:
                missing = [x for x in (u, v) if x not in obj_set]
                raise ValueError(
                    f"predation pair ({u!r}, {v!r}) references non-existent object(s): {missing}"
                )
            if u == v:
                raise ValueError(f"predation pair ({u!r}, {v!r}) cannot link an object to itself")
            if self.escort in (u, v):
                raise ValueError(
                    f"predation pair ({u!r}, {v!r}) must not include the escort"
                )
            key = frozenset({u, v})
            if key in seen_predation:
                raise ValueError(f"duplicate predation pair ({u!r}, {v!r})")
            seen_predation.add(key)

        return self


class CertifiedPuzzleSpec(PairExclusionSpec):
    """
    Enriched spec written by backward_synthesizer.py and the catalog pipeline.
    Inherits all PairExclusionSpec fields; tau becomes required (ge=0).
    """

    model_config = ConfigDict(extra="forbid")

    tau: int = Field(
        ge=0,
        description=(
            "Vertex cover number of the predation graph (= maximum matching size nu(G) by "
            "Koenig's theorem). Necessary lower bound: any SAT puzzle satisfies capacity >= tau "
            "(not sufficient when deadlocked or for K_{1,k>=3} stars)."
        ),
    )
    sat: StrictBool = Field(description="True for the SAT twin (capacity >= tau); False for the UNSAT twin (capacity < tau).")
    twin_path: str | None = Field(default=None, description="Filename of the paired spec (SAT<->UNSAT). Null for standalone entries.")
    L_min: int | None = Field(default=None, ge=1, description="Certified minimum number of crossings. Required for SAT twin; null for UNSAT twin.")
    N_paths: int | None = Field(default=None, ge=1, description="Number of distinct optimal solutions at L_min. Required for SAT twin; null for UNSAT twin.")
    sat_certificate: Literal["SAT"] | None = Field(default=None, description="Constant confirming SAT at the given capacity. Required for SAT twin; null for UNSAT twin.")
    unsat_certificate: UnsatCertificate | None = Field(
        default=None,
        description="Koenig matching proof that the UNSAT twin (0 <= capacity < tau) is unsolvable. Required for UNSAT twin when tau > 0; null for SAT twin.",
    )
    witness: list[WitnessStep] | None = Field(default=None, description="BFS-shortest solution path. Required for SAT twin; null for UNSAT twin.")
    puzzle_grade: PuzzleGrade | None = Field(default=None, description="Grade of the puzzle. Required for SAT twin; null for UNSAT twin.")
    optimality_certificate: OptimalityCertificate | None = Field(
        default=None,
        description="Lower-bound proof that no shorter solution exists. Structural (Q-theorem) or computational (Z3 BMC).",
    )
    # Optional metadata -- present in synthesizer output and post-rebuild catalog entries.
    # May be absent in older or externally-authored certified specs.
    n: StrictInt | None = Field(default=None, title="n", ge=1, description="Non-escort object count. Equals len(objects) - 1.")
    N: StrictInt | None = Field(default=None, ge=2, description="Total object count including escort.")
    regime: Literal["split", "shuttle", "unsolvable"] | None = Field(
        default=None, description="Structural class of the predation graph."
    )
    alcuin: StrictInt | None = Field(
        default=None, ge=1,
        description="Minimum capacity at which the puzzle is SAT. Equals tau for synthesized specs.",
    )
    solvable_at_tau: StrictBool | None = Field(
        default=None, description="True iff the puzzle is SAT at capacity = tau."
    )
    solver_agreement: str | None = Field(
        default=None,
        description="Solver ensemble that certified the spec. 'Z3+BFS' for the standard path.",
    )

    @model_validator(mode="before")
    @classmethod
    def _reject_bool_for_certified_numeric_fields(cls, data: Any) -> Any:
        # For metadata 'N', Field(ge=2) already rejects bool True (=1), but guarded
        # here defensively to prevent silent R7 regression if ge is ever relaxed.
        if isinstance(data, dict):
            for field in ("L_min", "N_paths", "alcuin"):
                if isinstance(data.get(field), bool):
                    raise ValueError(
                        f"{field} must be an integer, not bool; got {data[field]!r}"
                    )
            for field in ("n", "N"):
                if isinstance(data.get(field), bool):
                    raise ValueError(
                        f"metadata '{field}' must be an integer, not bool; got {data[field]!r}"
                    )
        return data

    def _check_sat_capacity(self) -> None:
        """Enforce capacity >= tau satisfiability invariant."""
        if self.capacity < self.tau:
            raise ValueError(
                f"sat_certificate='SAT' violates Koenig's theorem: capacity ({self.capacity}) "
                f"cannot be less than tau ({self.tau})"
            )

    def _check_witness_length(self) -> None:
        """Enforce witness path length equals L_min."""
        if self.witness is None:
            raise ValueError("witness must not be None when _check_witness_length is called")
        if len(self.witness) != self.L_min:
            raise ValueError(
                f"witness length mismatch: len(witness)={len(self.witness)} does not equal L_min={self.L_min}"
            )

    def _check_witness_steps(self) -> None:
        """Enforce step-by-step witness cargo bounds, uniqueness, escort exclusion, and object membership."""
        if self.witness is None:
            raise ValueError("witness must not be None when _check_witness_steps is called")
        obj_set = set(self.objects)
        for i, step in enumerate(self.witness, start=1):
            if step.step != i:
                raise ValueError(
                    f"witness step numbers must be sequential 1-indexed crossings; "
                    f"index {i} has step.step={step.step}"
                )
            if len(step.cargo) > self.capacity:
                raise ValueError(
                    f"witness step {i} cargo count ({len(step.cargo)}) exceeds capacity ({self.capacity}): {step.cargo}"
                )
            if len(step.cargo) != len(set(step.cargo)):
                raise ValueError(f"witness step {i} contains duplicate objects in cargo: {step.cargo}")
            if self.escort in step.cargo:
                raise ValueError(f"witness step {i} cargo must not include escort '{self.escort}'")
            invalid = set(step.cargo) - obj_set
            if invalid:
                raise ValueError(
                    f"witness step {i} cargo references non-existent object(s): {sorted(invalid)}"
                )

    def _check_witness_direction(self) -> None:
        """Enforce witness departure bank and alternating crossing directions."""
        if self.witness is None:
            raise ValueError("witness must not be None when _check_witness_direction is called")
        expected_first_dir = "L->R" if self.start[self.escort] == "L" else "R->L"
        if self.witness[0].dir != expected_first_dir:
            raise ValueError(
                f"witness step 1 direction ({self.witness[0].dir!r}) must depart from "
                f"escort start bank {self.start[self.escort]!r} (expected {expected_first_dir!r})"
            )
        for i in range(len(self.witness) - 1):
            if self.witness[i].dir == self.witness[i + 1].dir:
                raise ValueError(
                    f"witness steps {i + 1} and {i + 2} have non-alternating direction "
                    f"{self.witness[i].dir!r}"
                )

    def _check_optimality_certificate(self) -> None:
        """Enforce optimality certificate presence and lower-bound validity."""
        if self.solvable_at_tau is True and self.optimality_certificate is None:
            raise ValueError(
                "solvable_at_tau=True requires optimality_certificate; "
                "use computational cert if no Q-theorem applies"
            )

        if self.optimality_certificate is not None:
            if self.optimality_certificate.proven_lower_bound != self.L_min:
                raise ValueError(
                    f"optimality_certificate.proven_lower_bound ({self.optimality_certificate.proven_lower_bound}) "
                    f"does not match certified L_min ({self.L_min})"
                )
            if isinstance(self.optimality_certificate, ComputationalOptimalityCertificate):
                if self.optimality_certificate.depth_checked != self.L_min - 1:
                    raise ValueError(
                        f"computational certificate depth_checked ({self.optimality_certificate.depth_checked}) "
                        f"must equal L_min - 1 ({self.L_min - 1})"
                    )
            elif isinstance(
                self.optimality_certificate,
                (StructuralOptimalityCertificate, BFSFrontierOptimalityCertificate),
            ):
                if self.optimality_certificate.witness_length is not None:
                    if self.optimality_certificate.witness_length != self.L_min:
                        raise ValueError(
                            f"optimality_certificate.witness_length ({self.optimality_certificate.witness_length}) "
                            f"does not match certified L_min ({self.L_min})"
                        )
            else:
                raise ValueError(
                    f"unsupported optimality certificate type: {type(self.optimality_certificate).__name__}"
                )

    def _check_puzzle_grade_consistency(self) -> None:
        """Enforce PuzzleGrade uniqueness, backtracking count, and tier consistency."""
        if self.puzzle_grade is None:
            raise ValueError("puzzle_grade must not be None when _check_puzzle_grade_consistency is called")
        if self.witness is None:
            raise ValueError("witness must not be None when _check_puzzle_grade_consistency is called")
        expected_unique = (self.N_paths == 1)
        if self.puzzle_grade.unique_solution != expected_unique:
            raise ValueError(
                f"puzzle_grade.unique_solution ({self.puzzle_grade.unique_solution}) "
                f"conflicts with N_paths={self.N_paths} (expected {expected_unique})"
            )
        actual_backtracking = sum(
            1 for step in self.witness if step.dir == "R->L" and len(step.cargo) > 0
        )
        if self.puzzle_grade.n_backtracking_steps != actual_backtracking:
            raise ValueError(
                f"puzzle_grade.n_backtracking_steps ({self.puzzle_grade.n_backtracking_steps}) "
                f"does not match witness count ({actual_backtracking})"
            )
        if self.puzzle_grade.tier == "REJECT" and not self.puzzle_grade.rejection_reasons:
            raise ValueError("puzzle_grade.rejection_reasons must be non-empty when tier is REJECT")
        if self.puzzle_grade.tier != "REJECT" and self.puzzle_grade.rejection_reasons:
            raise ValueError(
                f"puzzle_grade.rejection_reasons must be empty when tier is "
                f"'{self.puzzle_grade.tier}'; got {self.puzzle_grade.rejection_reasons}"
            )

    def _check_unsat_certificate_consistency(self) -> None:
        """Enforce UnsatCertificate tau/capacity consistency and matching validity."""
        if self.tau == 0:
            if self.unsat_certificate is not None:
                raise ValueError("unsat_certificate must be null when tau = 0")
        elif self.unsat_certificate is not None:
            if self.unsat_certificate.tau != self.tau:
                raise ValueError(
                    f"unsat_certificate.tau ({self.unsat_certificate.tau}) does not match spec tau ({self.tau})"
                )
            if self.unsat_certificate.capacity < 0 or self.unsat_certificate.capacity >= self.tau:
                raise ValueError(
                    f"unsat_certificate.capacity ({self.unsat_certificate.capacity}) "
                    f"must satisfy 0 <= capacity < tau ({self.tau})"
                )
            if not self.sat and self.unsat_certificate.capacity != self.capacity:
                raise ValueError(
                    f"unsat_certificate.capacity ({self.unsat_certificate.capacity}) "
                    f"does not match UNSAT spec capacity ({self.capacity})"
                )
            pred_set = {frozenset({u, v}) for u, v in self.predation}
            for u, v in self.unsat_certificate.matching:
                if frozenset({u, v}) not in pred_set:
                    raise ValueError(
                        f"unsat_certificate matching pair ({u!r}, {v!r}) is not in predation"
                    )

    def _check_regime_metadata(self, is_standard: bool, min_cap: int) -> None:
        """Enforce regime='unsolvable' consistency against tau, sat, solvable_at_tau, and alcuin."""
        if self.regime != "unsolvable":
            return
        if self.tau == 0:
            raise ValueError("metadata 'regime' cannot be 'unsolvable' when tau == 0")
        if self.sat:
            raise ValueError("metadata 'regime' cannot be 'unsolvable' when sat=True")
        if is_standard and self.solvable_at_tau is True:
            raise ValueError(
                "metadata 'regime' cannot be 'unsolvable' when solvable_at_tau=True"
            )
        if is_standard and self.alcuin is not None and self.alcuin <= min_cap:
            raise ValueError(
                f"metadata 'regime' cannot be 'unsolvable' when alcuin ({self.alcuin}) <= {min_cap}"
            )

    def _check_count_metadata(self) -> None:
        """Enforce redundant object count, alcuin, solvable_at_tau, and regime metadata consistency."""
        if self.n is not None and self.n != len(self.objects) - 1:
            raise ValueError(
                f"metadata 'n' ({self.n}) does not match len(objects) - 1 ({len(self.objects) - 1})"
            )
        if self.N is not None and self.N != len(self.objects):
            raise ValueError(
                f"metadata 'N' ({self.N}) does not match len(objects) ({len(self.objects)})"
            )
        min_cap = max(self.tau, 1)
        start_banks = set(self.start.values())
        goal_banks = set(self.goal.values())
        is_standard = (start_banks == {"L"} and goal_banks == {"R"}) or (
            start_banks == {"R"} and goal_banks == {"L"}
        )
        if self.tau == 0:
            if self.alcuin is not None and self.alcuin != 1:
                raise ValueError(
                    f"metadata 'alcuin' ({self.alcuin}) must equal 1 when tau == 0"
                )
            if self.solvable_at_tau is False:
                raise ValueError(
                    "metadata 'solvable_at_tau' must be True when tau == 0"
                )
        if self.solvable_at_tau is not None:
            if self.sat and self.capacity <= min_cap and self.solvable_at_tau is not True:
                raise ValueError(
                    f"metadata 'solvable_at_tau' must be True when sat=True and capacity ({self.capacity}) <= {min_cap}"
                )
            if not self.sat and self.capacity >= min_cap and self.solvable_at_tau is not False:
                raise ValueError(
                    f"metadata 'solvable_at_tau' must be False when sat=False and capacity ({self.capacity}) >= {min_cap}"
                )
        if self.alcuin is not None:
            if is_standard and self.tau >= 1 and self.alcuin not in (self.tau, self.tau + 1):
                raise ValueError(
                    f"metadata 'alcuin' ({self.alcuin}) must be in ({self.tau}, {self.tau + 1}) on standard boundary"
                )
            if self.solvable_at_tau is not None and self.solvable_at_tau is not (
                self.alcuin <= min_cap
            ):
                raise ValueError(
                    f"metadata 'alcuin' ({self.alcuin}) conflicts with solvable_at_tau={self.solvable_at_tau}"
                )
            if self.sat and self.alcuin > self.capacity:
                raise ValueError(
                    f"metadata 'alcuin' ({self.alcuin}) exceeds capacity ({self.capacity}) on SAT spec"
                )
            if not self.sat and self.alcuin <= self.capacity:
                raise ValueError(
                    f"metadata 'alcuin' ({self.alcuin}) must exceed capacity ({self.capacity}) on UNSAT spec"
                )
        self._check_regime_metadata(is_standard, min_cap)

    @model_validator(mode="after")
    def _check_certified_invariants(self) -> "CertifiedPuzzleSpec":
        if self.sat:
            if self.sat_certificate is None:
                raise ValueError("sat_certificate='SAT' is required when sat=True")
            if self.L_min is None:
                raise ValueError("L_min is required when sat=True")
            if self.N_paths is None:
                raise ValueError("N_paths is required when sat=True")
            if self.witness is None:
                raise ValueError("witness is required when sat=True")
            if self.puzzle_grade is None:
                raise ValueError("puzzle_grade is required when sat=True")
            self._check_sat_capacity()
            self._check_witness_length()
            self._check_witness_steps()
            self._check_witness_direction()
            self._check_optimality_certificate()
            self._check_puzzle_grade_consistency()
            self._check_unsat_certificate_consistency()
        else:
            if self.capacity >= self.tau:
                raise ValueError(
                    f"sat=False but capacity ({self.capacity}) >= tau ({self.tau}); "
                    "UNSAT twin requires capacity < tau"
                )
            if self.L_min is not None:
                raise ValueError("L_min must be None for UNSAT twin (sat=False)")
            if self.N_paths is not None:
                raise ValueError("N_paths must be None for UNSAT twin (sat=False)")
            if self.witness is not None:
                raise ValueError("witness must be None for UNSAT twin (sat=False)")
            if self.puzzle_grade is not None:
                raise ValueError("puzzle_grade must be None for UNSAT twin (sat=False)")
            if self.sat_certificate is not None:
                raise ValueError("sat_certificate must be None for UNSAT twin (sat=False)")
            if self.optimality_certificate is not None:
                raise ValueError("optimality_certificate must be None for UNSAT twin (sat=False)")
            if self.tau > 0 and self.unsat_certificate is None:
                raise ValueError(
                    "unsat_certificate is required for UNSAT twin when tau > 0"
                )
            self._check_unsat_certificate_consistency()
        self._check_count_metadata()
        return self


# ---------------------------------------------------------------------------
# Schema generation
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    import json
    import sys
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Generate JSON schemas for pair exclusion puzzle specs.")
    parser.add_argument(
        "target",
        choices=["input", "certified"],
        nargs="?",
        default="certified",
        help="Target schema: 'input' (authoring) or 'certified' (pipeline output)",
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="Write schema directly to schemas/pair_exclusion/ directory",
    )
    args = parser.parse_args()

    schemas_dir = Path(__file__).parent.parent.parent / "schemas" / "pair_exclusion"

    if args.target == "input":
        schema = PairExclusionSpec.model_json_schema()
        out = schemas_dir / "pair_exclusion_spec.json"
    else:
        schema = CertifiedPuzzleSpec.model_json_schema()
        out = schemas_dir / "certified_puzzle_spec.json"

    formatted = json.dumps(schema, indent=2, ensure_ascii=True)

    if args.write:
        schemas_dir.mkdir(parents=True, exist_ok=True)
        out.write_text(formatted + "\n", encoding="utf-8")
        print(f"Schema written to {out}", file=sys.stderr)
    else:
        print(formatted)
        print(f"\n# To write to disk: python3 -m theories.pair_exclusion.spec_models {args.target} --write", file=sys.stderr)
