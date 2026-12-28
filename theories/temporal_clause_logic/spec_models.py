"""
Pydantic v2 models for temporal_clause_logic puzzle specs (T3.2).

Three primary model classes:
  TemporalClauseLogicSpec           -- minimal authoring input
  CertifiedTemporalClauseLogicSpec  -- enriched output from backward_synthesizer.py
                                       and the catalog pipeline
  TemporalClauseLogicUnitResult     -- bare solver formal_record for MacroDAG units

Use model_json_schema() to regenerate schemas/temporal_clause_logic/*.json.
"""

from collections import deque
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    StrictBool,
    StrictInt,
    model_serializer,
    model_validator,
)

from theories.temporal_clause_logic.valid_state import MAX_HORIZON

LitNode = tuple[str, int, bool]
SteplessNode = tuple[str, bool]
SteppedAdj = dict[LitNode, list[LitNode]]
SteplessAdj = dict[SteplessNode, list[SteplessNode]]


def _find_duplicates(items: list[str]) -> list[str]:
    """Return sorted duplicate entries from items in a single O(n) pass."""
    seen: set[str] = set()
    dups: set[str] = set()
    for item in items:
        if item in seen:
            dups.add(item)
        else:
            seen.add(item)
    return sorted(dups, key=str)


def _neg_node(node: LitNode) -> LitNode:
    return (node[0], node[1], not node[2])


def _check_literal_domain(
    lit: "ClauseLiteral",
    prop_set: set[str],
    horizon: int,
    label: str,
) -> None:
    """Validate that a literal references a declared proposition and valid step."""
    if lit.var not in prop_set:
        raise ValueError(f"{label}.var {lit.var!r} not in propositions")
    if lit.step is not None and (lit.step < 0 or lit.step > horizon):
        raise ValueError(f"{label}.step {lit.step} out of range 0..{horizon}")


def _eval_literal(
    lit: "ClauseLiteral",
    step: int,
    model: dict[str, list[bool]],
) -> bool:
    """Evaluate a literal at a concrete time step against model."""
    return model[lit.var][step] != lit.negated


def _assertion_satisfied(
    clause: "AssertionClause",
    horizon: int,
    model: dict[str, list[bool]],
) -> bool:
    lit = clause.lit
    if lit.step is not None:
        return _eval_literal(lit, lit.step, model)
    return all(_eval_literal(lit, t, model) for t in range(horizon + 1))


def _implication_satisfied(
    clause: "ImplicationClause",
    horizon: int,
    model: dict[str, list[bool]],
) -> bool:
    ante, cons = clause.ante, clause.cons
    if ante.step is not None and cons.step is not None:
        return (not _eval_literal(ante, ante.step, model)) or _eval_literal(
            cons, cons.step, model
        )
    if ante.step is None and cons.step is None:
        return all(
            (not _eval_literal(ante, t, model)) or _eval_literal(cons, t, model)
            for t in range(horizon + 1)
        )
    raise ValueError("implication clause must not mix stepped and stepless literals")


def _disjunction_satisfied(
    clause: "DisjunctionClause",
    horizon: int,
    model: dict[str, list[bool]],
) -> bool:
    if len(clause.literals) != 2:
        raise ValueError(
            f"disjunction 'literals' must have length 2, got {len(clause.literals)}"
        )
    l0, l1 = clause.literals
    if l0.step is not None and l1.step is not None:
        return _eval_literal(l0, l0.step, model) or _eval_literal(l1, l1.step, model)
    if l0.step is None and l1.step is None:
        return all(
            _eval_literal(l0, t, model) or _eval_literal(l1, t, model)
            for t in range(horizon + 1)
        )
    raise ValueError("disjunction clause must not mix stepped and stepless literals")


def _clause_satisfied_by_model(
    clause: "TemporalClause",
    horizon: int,
    model: dict[str, list[bool]],
) -> bool:
    """Evaluate whether a temporal clause holds across all required time steps."""
    if isinstance(clause, AssertionClause):
        return _assertion_satisfied(clause, horizon, model)
    if isinstance(clause, ImplicationClause):
        return _implication_satisfied(clause, horizon, model)
    if isinstance(clause, DisjunctionClause):
        return _disjunction_satisfied(clause, horizon, model)
    raise ValueError(f"unsupported clause type: {type(clause).__name__}")


def _add_stepped_edge(
    fwd: SteppedAdj,
    bwd: SteppedAdj,
    src: LitNode,
    dst: LitNode,
) -> None:
    fwd.setdefault(src, []).append(dst)
    bwd.setdefault(dst, []).append(src)


def _add_stepless_edge(
    fwd: SteplessAdj,
    bwd: SteplessAdj,
    src: SteplessNode,
    dst: SteplessNode,
) -> None:
    fwd.setdefault(src, []).append(dst)
    bwd.setdefault(dst, []).append(src)


def _add_assertion_adj(
    clause: "AssertionClause",
    stepped_fwd: SteppedAdj,
    stepped_bwd: SteppedAdj,
    stepless_fwd: SteplessAdj,
    stepless_bwd: SteplessAdj,
) -> None:
    lit = clause.lit
    if lit.step is not None:
        u: LitNode = (lit.var, lit.step, lit.negated)
        _add_stepped_edge(stepped_fwd, stepped_bwd, _neg_node(u), u)
        return
    u0: SteplessNode = (lit.var, lit.negated)
    neg_u0: SteplessNode = (lit.var, not lit.negated)
    _add_stepless_edge(stepless_fwd, stepless_bwd, neg_u0, u0)


def _add_implication_adj(
    clause: "ImplicationClause",
    stepped_fwd: SteppedAdj,
    stepped_bwd: SteppedAdj,
    stepless_fwd: SteplessAdj,
    stepless_bwd: SteplessAdj,
) -> None:
    ante, cons = clause.ante, clause.cons
    if ante.step is not None and cons.step is not None:
        u: LitNode = (ante.var, ante.step, ante.negated)
        v: LitNode = (cons.var, cons.step, cons.negated)
        _add_stepped_edge(stepped_fwd, stepped_bwd, u, v)
        _add_stepped_edge(stepped_fwd, stepped_bwd, _neg_node(v), _neg_node(u))
        return
    if ante.step is None and cons.step is None:
        u0: SteplessNode = (ante.var, ante.negated)
        v0: SteplessNode = (cons.var, cons.negated)
        _add_stepless_edge(stepless_fwd, stepless_bwd, u0, v0)
        _add_stepless_edge(
            stepless_fwd,
            stepless_bwd,
            (cons.var, not cons.negated),
            (ante.var, not ante.negated),
        )
        return
    raise ValueError("implication clause must not mix stepped and stepless literals")


def _add_disjunction_adj(
    clause: "DisjunctionClause",
    stepped_fwd: SteppedAdj,
    stepped_bwd: SteppedAdj,
    stepless_fwd: SteplessAdj,
    stepless_bwd: SteplessAdj,
) -> None:
    if len(clause.literals) != 2:
        raise ValueError(
            f"disjunction 'literals' must have length 2, got {len(clause.literals)}"
        )
    l0, l1 = clause.literals
    if l0.step is not None and l1.step is not None:
        u: LitNode = (l0.var, l0.step, l0.negated)
        v: LitNode = (l1.var, l1.step, l1.negated)
        _add_stepped_edge(stepped_fwd, stepped_bwd, _neg_node(u), v)
        _add_stepped_edge(stepped_fwd, stepped_bwd, _neg_node(v), u)
        return
    if l0.step is None and l1.step is None:
        u0: SteplessNode = (l0.var, l0.negated)
        v0: SteplessNode = (l1.var, l1.negated)
        _add_stepless_edge(
            stepless_fwd, stepless_bwd, (l0.var, not l0.negated), v0
        )
        _add_stepless_edge(
            stepless_fwd, stepless_bwd, (l1.var, not l1.negated), u0
        )
        return
    raise ValueError("disjunction clause must not mix stepped and stepless literals")


def _build_lazy_implication_adjacency(
    clauses: list["TemporalClause"],
) -> tuple[SteppedAdj, SteppedAdj, SteplessAdj, SteplessAdj]:
    """Build symbolic forward and backward adjacency maps without unrolling horizon."""
    stepped_fwd: SteppedAdj = {}
    stepped_bwd: SteppedAdj = {}
    stepless_fwd: SteplessAdj = {}
    stepless_bwd: SteplessAdj = {}

    for clause in clauses:
        if isinstance(clause, AssertionClause):
            _add_assertion_adj(
                clause, stepped_fwd, stepped_bwd, stepless_fwd, stepless_bwd
            )
        elif isinstance(clause, ImplicationClause):
            _add_implication_adj(
                clause, stepped_fwd, stepped_bwd, stepless_fwd, stepless_bwd
            )
        elif isinstance(clause, DisjunctionClause):
            _add_disjunction_adj(
                clause, stepped_fwd, stepped_bwd, stepless_fwd, stepless_bwd
            )
        else:
            raise ValueError(f"unsupported clause type: {type(clause).__name__}")

    return stepped_fwd, stepped_bwd, stepless_fwd, stepless_bwd


def _bfs_reachable(
    start: LitNode,
    stepped_adj: SteppedAdj,
    stepless_adj: SteplessAdj,
) -> set[LitNode]:
    """Return all literal nodes reachable from start via stepped and stepless edges."""
    visited: set[LitNode] = {start}
    queue: deque[LitNode] = deque([start])
    while queue:
        cur = queue.popleft()
        for nxt in stepped_adj.get(cur, ()):
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
        var, step, negated = cur
        for n_var, n_neg in stepless_adj.get((var, negated), ()):
            nxt = (n_var, step, n_neg)
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
    return visited


def _compute_exact_scc(
    clauses: list["TemporalClause"],
    var: str,
    step: int,
) -> set[LitNode]:
    """Compute the exact maximal SCC containing (var, step, False) lazily."""
    stepped_fwd, stepped_bwd, stepless_fwd, stepless_bwd = (
        _build_lazy_implication_adjacency(clauses)
    )
    start: LitNode = (var, step, False)
    fwd = _bfs_reachable(start, stepped_fwd, stepless_fwd)
    bwd = _bfs_reachable(start, stepped_bwd, stepless_bwd)
    return fwd & bwd


def _scc_items_to_set(
    scc: list["TimeStampedLiteral"],
    label: str,
    prop_set: set[str] | None = None,
    horizon: int | None = None,
) -> set[LitNode]:
    """Convert TimeStampedLiteral list to a duplicate-free set of LitNodes."""
    nodes: set[LitNode] = set()
    for idx, item in enumerate(scc):
        if prop_set is not None and item.var not in prop_set:
            raise ValueError(f"{label}[{idx}].var {item.var!r} not in propositions")
        if horizon is not None and (item.step < 0 or item.step > horizon):
            raise ValueError(
                f"{label}[{idx}].step {item.step} out of range 0..{horizon}"
            )
        node: LitNode = (item.var, item.step, item.negated)
        if node in nodes:
            raise ValueError(f"{label} contains duplicate entry {node!r}")
        nodes.add(node)
    return nodes


def _check_clause_domain(
    idx: int,
    clause: "TemporalClause",
    prop_set: set[str],
    horizon: int,
) -> None:
    """Validate proposition membership, step bounds, and step symmetry for one clause."""
    if isinstance(clause, AssertionClause):
        _check_literal_domain(clause.lit, prop_set, horizon, f"clause[{idx}].lit")
        return
    if isinstance(clause, ImplicationClause):
        # Defense-in-depth: step symmetry is enforced in ImplicationClause._check_step_symmetry,
        # asserted here against manual validator calls or schema widening.
        if (clause.ante.step is None) != (clause.cons.step is None):
            raise ValueError(
                f"clause[{idx}] implication must not mix stepped and stepless literals"
            )
        _check_literal_domain(clause.ante, prop_set, horizon, f"clause[{idx}].ante")
        _check_literal_domain(clause.cons, prop_set, horizon, f"clause[{idx}].cons")
        return
    if isinstance(clause, DisjunctionClause):
        # Defense-in-depth: arity and step symmetry are enforced in DisjunctionClause,
        # asserted here against manual validator calls or schema widening.
        if len(clause.literals) != 2:
            raise ValueError(
                f"clause[{idx}] disjunction 'literals' must have length 2, "
                f"got {len(clause.literals)}"
            )
        if (clause.literals[0].step is None) != (clause.literals[1].step is None):
            raise ValueError(
                f"clause[{idx}] disjunction must not mix stepped and stepless literals"
            )
        _check_literal_domain(
            clause.literals[0], prop_set, horizon, f"clause[{idx}].literals[0]"
        )
        _check_literal_domain(
            clause.literals[1], prop_set, horizon, f"clause[{idx}].literals[1]"
        )
        return
    raise ValueError(f"clause[{idx}] unsupported clause type: {type(clause).__name__}")


_SAT_REQUIRED_FIELDS = ("Model", "true_count", "sat_certificate")
_SAT_ONLY_FIELDS = ("Model", "true_count", "uniqueness_by", "sat_certificate")
_UNSAT_REQUIRED_FIELDS = (
    "contradiction_var",
    "contradiction_step",
    "contradiction_scc",
    "unsat_reason",
    "unsat_certificate",
)


def _require_non_null_fields(
    obj: BaseModel, fields: tuple[str, ...], prefix: str
) -> None:
    """Raise ValueError if any field in fields is None on obj."""
    for field in fields:
        if getattr(obj, field) is None:
            raise ValueError(f"{prefix} missing required '{field}'")


def _forbid_non_null_fields(
    obj: BaseModel, fields: tuple[str, ...], prefix: str
) -> None:
    """Raise ValueError if any field in fields is non-None on obj."""
    for field in fields:
        if getattr(obj, field) is not None:
            raise ValueError(f"{prefix} '{field}'")


# ---------------------------------------------------------------------------
# Sub-models
# ---------------------------------------------------------------------------


class TemporalClauseLogicSemantics(BaseModel):
    """Explicit operational semantics for temporal_clause_logic specs."""

    model_config = ConfigDict(extra="forbid")

    horizon_steps_inclusive: Literal[True] = Field(
        default=True,
        description="True: discrete time steps are 0..horizon inclusive (horizon + 1 total time points).",
    )
    stepless_quantification: Literal["forall_steps_0_to_horizon"] = Field(
        default="forall_steps_0_to_horizon",
        description="Clauses whose literals omit step (step=null) must hold at every time step t in 0..horizon.",
    )
    implication_direction: Literal["ante_implies_cons"] = Field(
        default="ante_implies_cons",
        description="Implication clauses enforce (not ante) or cons.",
    )

    @model_validator(mode="before")
    @classmethod
    def _reject_non_canonical_flag_types(cls, data: Any) -> Any:
        if isinstance(data, dict):
            if "horizon_steps_inclusive" in data and not isinstance(
                data["horizon_steps_inclusive"], bool
            ):
                raise ValueError(
                    "horizon_steps_inclusive must be boolean True, "
                    f"got {data['horizon_steps_inclusive']!r}"
                )
            if "stepless_quantification" in data and not isinstance(
                data["stepless_quantification"], str
            ):
                raise ValueError(
                    "stepless_quantification must be 'forall_steps_0_to_horizon', "
                    f"got {data['stepless_quantification']!r}"
                )
            if "implication_direction" in data and not isinstance(
                data["implication_direction"], str
            ):
                raise ValueError(
                    "implication_direction must be 'ante_implies_cons', "
                    f"got {data['implication_direction']!r}"
                )
        return data


class ClauseLiteral(BaseModel):
    """A temporal literal referencing a proposition, polarity, and optional step."""

    model_config = ConfigDict(extra="forbid")

    var: str = Field(min_length=1, description="Proposition name.")
    negated: StrictBool = Field(description="True when the literal is negated.")
    step: StrictInt | None = Field(
        default=None,
        ge=0,
        le=MAX_HORIZON,
        description=f"Optional discrete time step in 0..{MAX_HORIZON}; omit for stepless clauses.",
    )

    @model_validator(mode="before")
    @classmethod
    def _reject_explicit_null_step(cls, data: Any) -> Any:
        if isinstance(data, dict) and "step" in data and data["step"] is None:
            raise ValueError("'step' must be an integer >= 0 when present, not null")
        return data

    @model_serializer(mode="wrap")
    def _omit_none_step(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, Any]:
        d = handler(self)
        if d.get("step") is None:
            d.pop("step", None)
        return d


class ImplicationClause(BaseModel):
    """Directed temporal implication ante -> cons."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["implication"]
    ante: ClauseLiteral
    cons: ClauseLiteral

    @model_validator(mode="after")
    def _check_step_symmetry(self) -> "ImplicationClause":
        if (self.ante.step is None) != (self.cons.step is None):
            raise ValueError(
                "implication clause must not mix stepped and stepless literals"
            )
        return self


class DisjunctionClause(BaseModel):
    """Binary temporal disjunction literals[0] or literals[1]."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["disjunction"]
    literals: tuple[ClauseLiteral, ClauseLiteral]

    @model_validator(mode="after")
    def _check_step_symmetry(self) -> "DisjunctionClause":
        # Defense-in-depth: tuple arity is enforced by Pydantic's tuple[ClauseLiteral, ClauseLiteral]
        # core validator, asserted here against manual validator calls or schema widening.
        if len(self.literals) != 2:
            raise ValueError(
                f"disjunction 'literals' must have length 2, got {len(self.literals)}"
            )
        if (self.literals[0].step is None) != (self.literals[1].step is None):
            raise ValueError(
                "disjunction clause must not mix stepped and stepless literals"
            )
        return self


class AssertionClause(BaseModel):
    """Unit temporal assertion forcing lit to hold."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["assertion"]
    lit: ClauseLiteral


TemporalClause = Annotated[
    ImplicationClause | DisjunctionClause | AssertionClause,
    Field(discriminator="type"),
]


class TimeStampedLiteral(BaseModel):
    """Concrete time-stamped literal node in an UNSAT contradiction SCC."""

    model_config = ConfigDict(extra="forbid")

    var: str = Field(min_length=1, description="Proposition name.")
    step: StrictInt = Field(
        ge=0,
        le=MAX_HORIZON,
        description=f"Discrete time step in 0..{MAX_HORIZON}.",
    )
    negated: StrictBool = Field(description="True when the literal is negated.")


class TemporalClauseLogicSatCertificate(BaseModel):
    """SAT witness certificate storing per-proposition truth trajectories."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["truth_assignment"]
    assignment: dict[str, list[StrictBool]] = Field(
        description="Mapping from proposition name to boolean list of length horizon + 1."
    )

    @model_validator(mode="after")
    def _check_assignment_structure(self) -> "TemporalClauseLogicSatCertificate":
        if not self.assignment:
            raise ValueError("sat_certificate.assignment must not be empty")
        lengths: set[int] = set()
        for var, vals in self.assignment.items():
            if not var:
                raise ValueError(
                    "sat_certificate.assignment keys must be non-empty strings"
                )
            if len(vals) < 2:
                raise ValueError(
                    f"sat_certificate.assignment[{var!r}] must have length >= 2 "
                    f"(horizon >= 1), got {len(vals)}"
                )
            if len(vals) > MAX_HORIZON + 1:
                raise ValueError(
                    f"sat_certificate.assignment[{var!r}] length {len(vals)} "
                    f"exceeds MAX_HORIZON + 1 ({MAX_HORIZON + 1})"
                )
            lengths.add(len(vals))
        if len(lengths) != 1:
            raise ValueError(
                f"sat_certificate.assignment trajectories must have uniform length, "
                f"got {sorted(lengths)}"
            )
        return self


class TemporalClauseLogicUnsatCertificate(BaseModel):
    """UNSAT certificate storing a contradiction node and its closed SCC."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["contradiction"]
    var: str = Field(min_length=1, description="Contradictory proposition name.")
    step: StrictInt = Field(
        ge=0,
        le=MAX_HORIZON,
        description=f"Contradictory time step in 0..{MAX_HORIZON}.",
    )
    scc: list[TimeStampedLiteral] = Field(
        min_length=2,
        description="Maximal strongly connected component containing var(step) and ~var(step).",
    )
    proof: str = Field(min_length=1, description="Human-readable ASCII proof statement.")

    @model_validator(mode="after")
    def _check_scc_structure(self) -> "TemporalClauseLogicUnsatCertificate":
        scc_set = _scc_items_to_set(self.scc, "unsat_certificate.scc")
        if (self.var, self.step, False) not in scc_set:
            raise ValueError(
                f"unsat_certificate.scc must contain ({self.var!r}, {self.step}, False)"
            )
        if (self.var, self.step, True) not in scc_set:
            raise ValueError(
                f"unsat_certificate.scc must contain ({self.var!r}, {self.step}, True)"
            )
        for v, s, neg in scc_set:
            if (v, s, not neg) not in scc_set:
                raise ValueError(
                    f"unsat_certificate.scc must be closed under complementation: "
                    f"missing ({v!r}, {s}, {not neg})"
                )
        return self


class TemporalClauseLogicUnitResult(BaseModel):
    """Bare solver output -- what MacroDAG formal_records contain for temporal_clause_logic units."""

    model_config = ConfigDict(extra="forbid")

    Model: dict[str, list[StrictBool]] | None = None
    true_count: StrictInt | None = Field(default=None, ge=0)
    uniqueness_by: str | None = None
    contradiction_var: str | None = None
    contradiction_step: StrictInt | None = Field(
        default=None,
        ge=0,
        le=MAX_HORIZON,
        description=f"Contradictory time step in 0..{MAX_HORIZON} on UNSAT. None on SAT.",
    )
    contradiction_scc: list[TimeStampedLiteral] | None = None
    unsat_reason: Literal["contradiction"] | None = None
    sat_certificate: TemporalClauseLogicSatCertificate | None = None
    unsat_certificate: TemporalClauseLogicUnsatCertificate | None = None

    def _check_certificate_xor(self) -> None:
        """Verify that exactly one of sat_certificate or unsat_certificate is non-null."""
        if (self.sat_certificate is None) == (self.unsat_certificate is None):
            raise ValueError(
                "exactly one of sat_certificate/unsat_certificate must be non-null"
            )

    def _check_sat_result(self) -> None:
        """Validate SAT unit result fields and linkage with sat_certificate."""
        if self.sat_certificate is None:
            return
        if self.Model is None:
            raise ValueError("Model required when sat_certificate is present")
        if self.true_count is None:
            raise ValueError("true_count required when sat_certificate is present")
        if self.Model != self.sat_certificate.assignment:
            raise ValueError("Model does not match sat_certificate.assignment")
        expected_true_count = sum(sum(vals) for vals in self.Model.values())
        if self.true_count != expected_true_count:
            raise ValueError(
                f"true_count ({self.true_count}) does not match sum of Model values ({expected_true_count})"
            )
        for field in (
            "contradiction_var",
            "contradiction_step",
            "contradiction_scc",
            "unsat_reason",
        ):
            if getattr(self, field) is not None:
                raise ValueError(
                    f"{field} must be None when sat_certificate is present"
                )

    def _check_unsat_result(self) -> None:
        """Validate UNSAT unit result fields and linkage with unsat_certificate."""
        if self.unsat_certificate is None:
            return
        for field in ("Model", "true_count", "uniqueness_by"):
            if getattr(self, field) is not None:
                raise ValueError(
                    f"{field} must be None when unsat_certificate is present"
                )
        for field in (
            "contradiction_var",
            "contradiction_step",
            "contradiction_scc",
            "unsat_reason",
        ):
            if getattr(self, field) is None:
                raise ValueError(
                    f"{field} required when unsat_certificate is present"
                )
        if self.contradiction_var != self.unsat_certificate.var:
            raise ValueError(
                "contradiction_var does not match unsat_certificate.var"
            )
        if self.contradiction_step != self.unsat_certificate.step:
            raise ValueError(
                "contradiction_step does not match unsat_certificate.step"
            )
        if self.contradiction_scc is None:
            raise ValueError(
                "contradiction_scc required when unsat_certificate is present"
            )
        scc_set = _scc_items_to_set(self.contradiction_scc, "contradiction_scc")
        cert_scc_set = _scc_items_to_set(
            self.unsat_certificate.scc, "unsat_certificate.scc"
        )
        if scc_set != cert_scc_set:
            raise ValueError(
                "contradiction_scc does not match unsat_certificate.scc"
            )

    @model_validator(mode="after")
    def _check_modality(self) -> "TemporalClauseLogicUnitResult":
        self._check_certificate_xor()
        self._check_sat_result()
        self._check_unsat_result()
        return self


# ---------------------------------------------------------------------------
# Core models
# ---------------------------------------------------------------------------


class TemporalClauseLogicSpec(BaseModel):
    """Minimal authoring spec. Propositions, discrete horizon, and temporal clauses."""

    model_config = ConfigDict(extra="allow")

    theory: Literal["temporal_clause_logic"] = "temporal_clause_logic"
    propositions: list[str] = Field(
        min_length=1,
        description="All proposition names. Must be non-empty unique strings.",
    )
    horizon: StrictInt = Field(
        ge=1,
        le=MAX_HORIZON,
        description=f"Discrete time horizon T in 1..{MAX_HORIZON} (steps 0..T).",
    )
    clauses: list[TemporalClause] = Field(
        min_length=1,
        description="Temporal 2-SAT clauses over propositions.",
    )
    semantics: TemporalClauseLogicSemantics = Field(
        default_factory=TemporalClauseLogicSemantics,
        description=(
            "Explicit operational semantics disambiguating inclusive 0..horizon steps, "
            "universal quantification of stepless clauses, and ante -> cons implication direction."
        ),
    )

    def _check_propositions_unique(self) -> None:
        """Verify propositions are non-empty and free of duplicates."""
        for idx, prop in enumerate(self.propositions):
            if not prop:
                raise ValueError(
                    f"propositions[{idx}] must be a non-empty string"
                )
        duplicates = _find_duplicates(self.propositions)
        if duplicates:
            raise ValueError(f"propositions must be unique; duplicates: {duplicates}")

    def _check_clauses_schema(self) -> None:
        """Verify every clause literal references a valid proposition and step <= horizon."""
        prop_set = set(self.propositions)
        for idx, clause in enumerate(self.clauses):
            _check_clause_domain(idx, clause, prop_set, self.horizon)

    @model_validator(mode="after")
    def _check_authoring_invariants(self) -> "TemporalClauseLogicSpec":
        self._check_propositions_unique()
        self._check_clauses_schema()
        return self


class CertifiedTemporalClauseLogicSpec(TemporalClauseLogicSpec):
    """
    Enriched spec written by backward_synthesizer.py and the catalog pipeline.
    Inherits all TemporalClauseLogicSpec fields.
    """

    model_config = ConfigDict(extra="forbid")

    Model: dict[str, list[StrictBool]] | None = Field(
        default=None,
        description="Satisfying truth trajectory per proposition (length horizon + 1). None on UNSAT.",
    )
    true_count: StrictInt | None = Field(
        default=None,
        ge=0,
        description="Total count of True time-stamped variables across all propositions and steps. None on UNSAT.",
    )
    sat: StrictBool = Field(
        description="True when the temporal 2-SAT instance is satisfiable."
    )
    name: str | None = Field(
        default=None,
        description="Catalog entry name (catalog only).",
    )
    twin_path: str | None = Field(
        default=None,
        description="Filename of the companion twin file. None for catalog entries.",
    )
    uniqueness_by: str | None = Field(
        default=None,
        description="Mechanism establishing SAT model uniqueness. None on UNSAT.",
    )
    contradiction_var: str | None = Field(
        default=None,
        description="Contradictory proposition name on UNSAT. None on SAT.",
    )
    contradiction_step: StrictInt | None = Field(
        default=None,
        ge=0,
        le=MAX_HORIZON,
        description=f"Contradictory time step in 0..{MAX_HORIZON} on UNSAT. None on SAT.",
    )
    contradiction_scc: list[TimeStampedLiteral] | None = Field(
        default=None,
        description="Maximal contradiction SCC on UNSAT. None on SAT.",
    )
    unsat_reason: Literal["contradiction"] | None = Field(
        default=None,
        description="UNSAT reason tag ('contradiction'). None on SAT.",
    )
    sat_certificate: TemporalClauseLogicSatCertificate | None = Field(
        default=None,
        description="Truth-assignment certificate proving SAT. None on UNSAT.",
    )
    unsat_certificate: TemporalClauseLogicUnsatCertificate | None = Field(
        default=None,
        description="SCC contradiction certificate proving UNSAT. None on SAT.",
    )
    n: StrictInt | None = Field(
        default=None,
        ge=1,
        description="Proposition count metadata. Equals len(propositions) when present.",
    )
    solver_agreement: str | None = Field(
        default=None,
        description="Solvers that certified this entry (e.g. 'NetworkX+BF').",
    )

    def _check_modality(self) -> None:
        """Verify strict mutual exclusion between sat=True and sat=False fields."""
        if self.sat:
            _require_non_null_fields(self, _SAT_REQUIRED_FIELDS, "SAT spec")
            _forbid_non_null_fields(
                self, _UNSAT_REQUIRED_FIELDS, "SAT spec has non-null UNSAT field"
            )
            return
        _forbid_non_null_fields(
            self, _SAT_ONLY_FIELDS, "UNSAT spec has non-null SAT field"
        )
        _require_non_null_fields(self, _UNSAT_REQUIRED_FIELDS, "UNSAT spec")

    def _check_sat_branch(self) -> None:
        """Validate SAT Model domain, certificate equality, and clause satisfaction."""
        if not self.sat:
            return
        if self.Model is None or self.true_count is None or self.sat_certificate is None:
            raise ValueError(
                "SAT spec missing required 'Model', 'true_count', or 'sat_certificate'"
            )
        prop_set = set(self.propositions)
        model_keys = set(self.Model.keys())
        if model_keys != prop_set:
            missing = sorted(prop_set - model_keys, key=str)
            extra = sorted(model_keys - prop_set, key=str)
            raise ValueError(
                f"Model keys must match propositions; missing={missing!r}, extra={extra!r}"
            )
        expected_len = self.horizon + 1
        for prop, vals in self.Model.items():
            if len(vals) != expected_len:
                raise ValueError(
                    f"Model[{prop!r}] must have length {expected_len}, got {len(vals)}"
                )
        if self.sat_certificate.assignment != self.Model:
            raise ValueError("sat_certificate.assignment does not match Model")
        expected_true_count = sum(sum(vals) for vals in self.Model.values())
        if self.true_count != expected_true_count:
            raise ValueError(
                f"true_count ({self.true_count}) does not match sum of Model values ({expected_true_count})"
            )
        for idx, clause in enumerate(self.clauses):
            if not _clause_satisfied_by_model(clause, self.horizon, self.Model):
                raise ValueError(f"Model violates clause[{idx}]")

    def _check_unsat_scc(self) -> None:
        """Validate UNSAT contradiction target and exact maximal SCC equality."""
        if self.sat:
            return
        if (
            self.contradiction_var is None
            or self.contradiction_step is None
            or self.contradiction_scc is None
        ):
            raise ValueError("UNSAT spec missing contradiction target or SCC")
        prop_set = set(self.propositions)
        if self.contradiction_var not in prop_set:
            raise ValueError(
                f"contradiction_var {self.contradiction_var!r} not in propositions"
            )
        if self.contradiction_step < 0 or self.contradiction_step > self.horizon:
            raise ValueError(
                f"contradiction_step {self.contradiction_step} out of range 0..{self.horizon}"
            )
        scc_set = _scc_items_to_set(
            self.contradiction_scc,
            "contradiction_scc",
            prop_set=prop_set,
            horizon=self.horizon,
        )
        if (self.contradiction_var, self.contradiction_step, False) not in scc_set:
            raise ValueError(
                f"contradiction_scc must contain "
                f"({self.contradiction_var!r}, {self.contradiction_step}, False)"
            )
        if (self.contradiction_var, self.contradiction_step, True) not in scc_set:
            raise ValueError(
                f"contradiction_scc must contain "
                f"({self.contradiction_var!r}, {self.contradiction_step}, True)"
            )
        exact_scc = _compute_exact_scc(
            self.clauses, self.contradiction_var, self.contradiction_step
        )
        if (self.contradiction_var, self.contradiction_step, True) not in exact_scc:
            raise ValueError(
                f"({self.contradiction_var!r}, {self.contradiction_step}) "
                f"and its negation do not share an SCC"
            )
        if scc_set != exact_scc:
            raise ValueError("contradiction_scc does not match exact maximal SCC")

    def _check_unsat_certificate_linkage(self) -> None:
        """Validate linkage between top-level UNSAT fields and unsat_certificate."""
        if self.sat:
            return
        if (
            self.unsat_certificate is None
            or self.contradiction_var is None
            or self.contradiction_step is None
            or self.contradiction_scc is None
        ):
            raise ValueError("UNSAT spec missing unsat_certificate or contradiction fields")
        if self.unsat_certificate.var != self.contradiction_var:
            raise ValueError(
                "unsat_certificate.var does not match contradiction_var"
            )
        if self.unsat_certificate.step != self.contradiction_step:
            raise ValueError(
                "unsat_certificate.step does not match contradiction_step"
            )
        cert_scc_set = _scc_items_to_set(
            self.unsat_certificate.scc, "unsat_certificate.scc"
        )
        top_scc_set = _scc_items_to_set(
            self.contradiction_scc, "contradiction_scc"
        )
        if cert_scc_set != top_scc_set:
            raise ValueError(
                "unsat_certificate.scc does not match contradiction_scc"
            )

    def _check_metadata(self) -> None:
        """Validate optional proposition count metadata n against len(propositions)."""
        if self.n is None:
            return
        if self.n != len(self.propositions):
            raise ValueError(
                f"metadata 'n' ({self.n}) does not match "
                f"len(propositions) ({len(self.propositions)})"
            )

    @model_validator(mode="after")
    def _check_certified_invariants(self) -> "CertifiedTemporalClauseLogicSpec":
        self._check_modality()
        self._check_sat_branch()
        self._check_unsat_scc()
        self._check_unsat_certificate_linkage()
        self._check_metadata()
        return self


# ---------------------------------------------------------------------------
# Schema generation
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    import json
    import sys
    from pathlib import Path

    parser = argparse.ArgumentParser(
        description="Generate JSON schemas for temporal_clause_logic puzzle specs."
    )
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
        help="Write schema directly to schemas/temporal_clause_logic/ directory",
    )
    args = parser.parse_args()

    schemas_dir = (
        Path(__file__).resolve().parent.parent.parent
        / "schemas"
        / "temporal_clause_logic"
    )

    if args.target == "input":
        schema = TemporalClauseLogicSpec.model_json_schema()
        out = schemas_dir / "temporal_clause_logic_spec.json"
    else:
        schema = CertifiedTemporalClauseLogicSpec.model_json_schema()
        out = schemas_dir / "certified_puzzle_spec.json"

    formatted = json.dumps(schema, indent=2, ensure_ascii=True)

    if args.write:
        schemas_dir.mkdir(parents=True, exist_ok=True)
        out.write_text(formatted + "\n", encoding="utf-8")
        print(f"Schema written to {out}", file=sys.stderr)
    else:
        print(formatted)
        print(
            f"\n# To write to disk: "
            f"python3 -m theories.temporal_clause_logic.spec_models {args.target} --write",
            file=sys.stderr,
        )
