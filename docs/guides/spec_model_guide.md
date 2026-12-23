# Spec Model Guide

Design patterns for `spec_models.py` across all 8 Core Suite theories (`pair_exclusion`, `bipartite_vertex_cover`, `weighted_exclusion`, `step_precedence`, `critical_path_scheduling`, `parallel_workflow_cover`, `binary_clause_logic`, `temporal_clause_logic`).

For scaffolding steps (file creation, schema generation commands, test structure) see [Theory Guide §Step 5](theory_implementation_guide.md#step-5---spec-models-and-json-schema). This guide covers the design decisions inside those files.

---

## Role in the pipeline

The spec model is a **certificate verifier**, not a solver. The distinction matters:

| | Solver / synthesizer | Spec model |
|---|---|---|
| What it does | Searches for a solution or proof (Z3 BMC, BFS, maximum matching) | Given a solution and proof, checks they are correct |
| Complexity class | NP - exponential search in the worst case | P - linear-time arithmetic and set lookups |
| Dependencies | Z3, NetworkX, BFS state space | Pure Python + Pydantic |
| Determinism | Subject to timeouts, heuristics, search order | Fully deterministic: passes or raises `ValueError` |

`tools/verify_puzzle.py` dispatches to `theories/{theory}/verifier.py`, which re-runs multiple independent solvers on the raw spec dict to check agreement. That is re-computation - expensive, solver-class work. The spec model does none of this: it reads the pre-computed certificates already stored in the JSON and checks the mathematical invariants hold.

**Consequence for debugging.** If a generated puzzle is suspect, pass its JSON to `CertifiedSpec.model_validate(raw_json)` first. If that fails, Pydantic immediately names the broken invariant. If it passes, the structural and proof layers are sound - investigate the solver or synthesizer next.

**Consequence for auditing.** The spec model can be audited against the mathematical definition alone, without reading any solver code. If the spec model correctly encodes the theory's invariants, and the catalog passes model validation, the solver output is empirically verified without re-running it. This is how zero violations across 7,044 enumerated graphs in the catalog (of which 1,151 are graded S/A/B puzzles; the remainder are REJECT-tier entries kept for completeness) provides confidence without re-running thousands of solver calls.

---

## 1. Two-layer hierarchy

Every theory defines two primary spec classes, an optional twin subtype if constraint relaxation is required, and a MacroDAG unit-result model for bare solver outputs:

```
BaseSpec(BaseModel)              # authoring boundary - what humans / generators write
CertifiedSpec(BaseSpec)          # pipeline output - what the synthesizer and catalog builder write
UnsatTwinSpec(BaseSpec)          # optional - only when the twin must relax a base field constraint
*UnitResult(BaseModel)           # bare SolveResult.formal_record output for MacroDAG units
```

**`BaseSpec`** uses `ConfigDict(extra="allow")`: downstream pipeline stages add fields incrementally, so unknown fields must pass through without error.

**`CertifiedSpec`** uses `ConfigDict(extra="forbid")`: every field in the enriched output is declared and validated. Extra fields here are a pipeline bug.

**`*UnitResult`** uses `ConfigDict(extra="forbid")` and validates bare `SolveResult.formal_record` dictionaries produced by `solver.py` for MacroDAG unit records without authoring keys (`theory`, `entities`, etc.), enforcing single-modality certificate presence (`(sat_certificate is None) != (unsat_certificate is None)`). Registered unit models in `theories/macro_dag_certified.py`:
- `PairExclusionUnitResult`
- `StepPrecedenceUnitResult` (uses `is_dag: StrictBool`)
- `WeightedExclusionUnitResult`
- `TemporalClauseLogicUnitResult`
- `BipartiteVertexCoverUnitResult`
- `ParallelWorkflowCoverUnitResult`
- `BinaryClauseLogicUnitResult`
- Exception (`_MERGED_MODELS`): `critical_path_scheduling` emits `sat: bool` in `formal_record`, so MacroDAG merges `unit_specs[id] | formal_records[id]` and validates directly against `CertifiedCriticalPathSchedulingSpec`.

**Schema file naming convention:** Every theory writes its authoring schema to `schemas/<theory>/<theory>_spec.json` and its certified schema to the standard filename `schemas/<theory>/certified_puzzle_spec.json` (never `certified_<theory>_spec.json`). MacroDAG likewise writes `schemas/macro_dag/certified_puzzle_spec.json` via `python -m theories.macro_dag_certified --write` (`CertifiedMacroDAGSpec` includes optional `curriculum_metadata: dict[str, Any] | None = None`, emitted only for non-default training-mode specs).

Sub-models (certificates, grades, witness steps) are separate `BaseModel` classes. They do not follow this pattern - they are strict by default.

### 1.1 Declarative field constraints: eliminate bugs at the schema level

Leverage Pydantic's type system to enforce boundary invariants declaratively:

1. **Tagged union discriminator (`theory`):** Always type the `theory` field as an exact literal, not a bare `str`:
   ```python
   theory: Literal["critical_path_scheduling"] = "critical_path_scheduling"
   ```
   This guarantees exact string matching, prevents typos, and enables Pydantic tagged union deserialization across multi-theory catalog tools.

2. **Certificate enum strings (P7 [cert-coercion]):** Never type certificate outcome strings as bare `str`. Use `Literal`:
   ```python
   # Correct - invalid strings like "UNKNOWN" or "INVALID" fail at deserialization
   outcome: Literal["SAT", "UNSAT"]

   # Wrong - bare str admits unexpected strings that get silently coerced downstream
   outcome: str
   ```

3. **Numeric bounds, union types, and the bool coercion trap (R7 [boundary-validation]):**
   In Python, `bool` is a subclass of `int` (`True == 1`, `False == 0`). In Pydantic v2 under default lax parsing:
   - Scalar `int` fields with `ge=2` reject booleans at the schema boundary because `1 < 2`.
   - Scalar fields with `ge=0` or `ge=1`, and union fields (`int | str`, `int | None`), silently admit booleans.
   - **`NonNegativeInt` pitfall:** `pydantic.NonNegativeInt` is simply `Annotated[int, Ge(0)]` with **no strictness**. Contrary to common assumption, `NonNegativeInt` alone does **not** close the R7 [boundary-validation] bool trap - it silently admits both `True` and `False`.
   - **The `mode="after"` dead-code trap:** Once a boolean passes field parsing, Pydantic coerces it to an `int` primitive (`1` or `0`) before `@model_validator(mode="after")` runs. Placing `if isinstance(self.field, bool):` inside a `mode="after"` validator is **dead code that will never fire** *(enforced in CI via `tests/meta/test_code_invariants.py`).*

   *How to close the trap across all field types:*

   * **Scalar integer fields (`ge <= 1`):** Explicitly require strictness. Retire bare `NonNegativeInt` in favor of `strict=True`:
     ```python
     # Correct - rejects bool at schema boundary (input_type=bool error)
     deadline: int = Field(ge=0, strict=True)
     capacity: int = Field(ge=1, strict=True)

     # Also valid if using Annotated / NonNegativeInt:
     deadline: Annotated[NonNegativeInt, Field(strict=True)]

     # Wrong - silently admits True and False
     deadline: NonNegativeInt
     capacity: int = Field(ge=1)
     ```

   * **Union fields (`int | str`):** In unions like `N_ord: int | str`, Pydantic's union matching admits `bool` under lax evaluation. Intercept booleans before framework coercion using a `mode="before"` field validator:
     ```python
     @field_validator("N_ord", mode="before")
     @classmethod
     def _reject_bool_n_ord(cls, v: Any) -> Any:
         if isinstance(v, bool):
             raise ValueError("N_ord must be an integer or '>10000', not bool")
         return v
     ```

   * **Optional integer fields (`int | None`):** Optional fields with bounds (e.g. `n: int | None = Field(default=None, ge=1)`) also silently admit `True` under default lax parsing. Close this by either setting `strict=True` on the field or adding a dedicated `mode="before"` validator:
     ```python
     # Option A: strict field declaration
     n: int | None = Field(default=None, ge=1, strict=True)

     # Option B: mode="before" field validator
     @field_validator("n", mode="before")
     @classmethod
     def _reject_bool_n(cls, v: Any) -> Any:
         if isinstance(v, bool):
             raise ValueError(f"metadata 'n' must be an integer, not bool; got {v!r}")
         return v
     ```

   * **Strict finite float fields (`PosFloat` / `NonNegFloat`):** For real-valued weights, budgets, and flows (e.g. `weighted_exclusion` T1.2b), prohibit `bool`, `int` coercion (when strict), and non-finite IEEE values (`NaN`, `Inf`, `-Inf`) at schema ingress:
     ```python
     PosFloat = Annotated[float, Field(gt=0, strict=True, allow_inf_nan=False)]
     NonNegFloat = Annotated[float, Field(ge=0, strict=True, allow_inf_nan=False)]
     ```
     Also set `allow_inf_nan=False` on `ConfigDict` for models carrying float fields so JSON serialization never emits invalid `NaN`/`Infinity` tokens.

   * **Union type dispatch in validators:** In downstream multi-type dispatch (e.g. inside `_check_certified_invariants`), place an explicit boolean check at the head of the dispatch chain rather than combining it inline, enabling clean static type narrowing:
     ```python
     if isinstance(self.N_ord, bool):
         raise ValueError(...)
     elif isinstance(self.N_ord, int):
         ...
     elif isinstance(self.N_ord, str):
         ...
     else:
         raise ValueError(...)
     ```

---

### 1.2 Subclass field narrowing and parent validator coverage (R7 [boundary-validation])

A common pattern in `spec_models.py` is narrowing an optional authoring field in `BaseSpec` to a required field in `CertifiedSpec`:

```python
class PairExclusionSpec(BaseModel):
    # Optional at authoring boundary; synthesizer computes if absent
    tau: int | None = Field(default=None, ge=0)

class CertifiedPuzzleSpec(PairExclusionSpec):
    # Required in pipeline output
    tau: int = Field(ge=0, description="...")
```

**Interaction with `mode="before"` type guards:**
Because `ge=0` silently admits booleans under Pydantic lax parsing, `BaseSpec` protects `tau` with a `mode="before"` validator (`_reject_bool_for_numeric_fields`). When `CertifiedPuzzleSpec` inherits from `BaseSpec` and re-declares `tau`:
1. **Parent `mode="before"` validators still execute:** Pydantic v2 executes inherited `mode="before"` model validators over the raw payload before child field constraints run.
2. **Guard new numeric fields added in the subclass:** If `CertifiedSpec` introduces *new* integer fields with `ge <= 1` (such as `L_min`, `N_paths`, `alcuin`), they must be guarded against booleans. Add a subclass-level `mode="before"` model validator that inspects those specific fields before Pydantic coerces them:

   ```python
   @model_validator(mode="before")
   @classmethod
   def _reject_bool_for_certified_numeric_fields(cls, data: Any) -> Any:
       if isinstance(data, dict):
           for field in ("L_min", "N_paths", "alcuin"):
               if isinstance(data.get(field), bool):
                   raise ValueError(f"{field} must be an integer, not bool; got {data[field]!r}")
       return data
   ```
   *(Alternatively, declare each field with `strict=True` if no type coercion is desired).*

---

### 1.3 Semantic Disambiguation (`*Semantics` sub-model + `validate_semantics()`)

Bare parameter names (`capacity`, `dependencies`, `budget`, `horizon`) are operationally ambiguous without explicit semantic flags (the "Simulator Problem": e.g., whether `capacity` counts the escort, whether `[u, v]` means `u` before `v` or vice versa, or whether `horizon` is `0..T` inclusive).

To eliminate ambiguity without breaking existing JSON specs, theories implementing explicit `*Semantics` sub-models pair a Pydantic sub-model with a pure-Python `validate_semantics()` helper:

1. **Backwards-compatible optional `semantics` block in `BaseSpec`:**
   ```python
   semantics: PairExclusionSemantics = Field(
       default_factory=PairExclusionSemantics,
       description="Explicit operational semantics ...",
   )
   ```
   Specs omitting `"semantics"` receive canonical defaults automatically. When `"semantics"` is supplied, `ConfigDict(extra="forbid")`, `Literal[...]` field types, and a `mode="before"` type guard (`_reject_non_bool_flags` / `_reject_non_canonical_flag_types`) reject unknown keys, `None`, non-dict payloads, or contradictory/unsupported flags (e.g., `capacity_excludes_escort: False` or `1` instead of `True`).
2. **Pure-Python `validate_semantics(spec)` at non-Pydantic boundaries:**
   Defined in `theories/<theory>/valid_state.py` and invoked by `solver.py`, `prefilter.py`, `verifier.py`, `certifying_verifier.py`, `replay_validator.py`, and `solver_*.py`. It allows `"semantics"` to be absent, and fails fast with `ValueError` (or `(False, reason)` in Pattern 2 `verify_candidate`) on any unknown key or non-canonical flag.

**Registered `*Semantics` models:**

| Theory | Sub-model | Canonical fields (`extra="forbid"`) |
|---|---|---|
| `pair_exclusion` | `PairExclusionSemantics` | `capacity_excludes_escort: Literal[True]`, `escort_suppresses_predation_on_bank_and_boat: Literal[True]`, `predation_undirected: Literal[True]` |
| `step_precedence` | `StepPrecedenceSemantics` | `dependency_direction: Literal["prerequisite_before_dependent"]`, `strict_total_order: Literal[True]` |
| `critical_path_scheduling` | `CriticalPathSchedulingSemantics` | `dependency_direction: Literal["finish_to_start"]`, `deadline_inclusive: Literal[True]`, `unlimited_parallelism: Literal[True]` |
| `weighted_exclusion` | `WeightedExclusionSemantics` | `budget_inclusive: Literal[True]`, `conflicts_undirected: Literal[True]`, `cover_requirement: Literal["at_least_one_endpoint_per_conflict"]` |
| `temporal_clause_logic` | `TemporalClauseLogicSemantics` | `horizon_steps_inclusive: Literal[True]`, `stepless_quantification: Literal["forall_steps_0_to_horizon"]`, `implication_direction: Literal["ante_implies_cons"]` |

---

## 2. Authoring boundary: what to check and what not to check

`BaseSpec._check_authoring_invariants` validates what an author or upstream generator can get wrong. Four categories:

| Category | Examples |
|---|---|
| Entity uniqueness | objects list, entities list - must not contain duplicates |
| Relation endpoint validity | each dependency/predation pair - both endpoints must be in the entity set |
| Relation structural constraints | self-loops, directed duplicates, undirected mirrors |
| **Mapping domain coverage** | `durations`, `start` states - mapping keys must bidirectionally cover the entity set |

Mapping domain coverage requires a bidirectional check ($\text{dom}(m) = V$): keys missing from the mapping and keys absent from the entity set are separate errors. Use `key=str` in `sorted()` to prevent `TypeError` if the entity set ever contains mixed integer and string keys (R6 [error-handling]):

```python
duration_keys = set(self.durations.keys())
entity_set = set(self.entities)
if duration_keys != entity_set:
    missing = entity_set - duration_keys
    extra = duration_keys - entity_set
    reasons = []
    if missing:
        reasons.append(f"missing entities {sorted(missing, key=str)}")
    if extra:
        reasons.append(f"unknown entities {sorted(extra, key=str)}")
    raise ValueError(f"'durations' keys must match 'entities': {', '.join(reasons)}")
```

**Arity pre-validation before tuple unpacking:** Relation fields declared as `list[list[str]]` (JSON arrays-of-arrays) must have element arity validated before destructuring. Directly unpacking `for a, b in self.dependencies:` crashes with an unhandled `ValueError: not enough values to unpack` if an author or malformed upstream stage supplies a 1-element or 3-element list. Validate arity explicitly first:

```python
for dep in self.dependencies:
    if len(dep) != 2:
        raise ValueError(
            f"each dependency must be a 2-element list [before, after]; got {dep!r}"
        )
    a, b = dep
```

**Critical constraint**: Do not add checks that the UNSAT twin needs to violate.

The UNSAT twin for `step_precedence` is a cyclic dependency graph - its existence is how the UNSAT proof works. Adding Kahn's cycle detection to `StepPrecedenceSpec._check_authoring_invariants` would make the twin unrepresentable. `CriticalPathSchedulingSpec` adds Kahn's because its twin is still a DAG (deadline is decremented, not a cycle). The rule: if the UNSAT construction requires violating a candidate check, that check belongs only on the certified layer (where twin specs appear as typed optional fields), not on the base spec.

---

## 3. Directed vs. undirected relation duplicate detection

Use the semantics of the relation to pick the deduplication key:

- **Directed** (dependencies, ordering constraints): `(a, b)` and `(b, a)` are distinct edges. Use `tuple` in a set.
- **Undirected** (predation pairs, matching pairs): `(A, B)` and `(B, A)` are the same pair. Use `frozenset({a, b})` in a set.

```python
# directed
dep_set: set[tuple[str, str]] = set()
if (a, b) in dep_set:
    raise ValueError(f"duplicate dependency [{a!r}, {b!r}]")
dep_set.add((a, b))

# undirected
seen: set[frozenset[str]] = set()
key = frozenset({u, v})
if key in seen:
    raise ValueError(f"duplicate predation pair ({u!r}, {v!r})")
seen.add(key)
```

The same `frozenset` key pattern applies later in the certified validator when checking whether matching edges exist in the predation set.

---

## 3.1 Sequence witness validation: simplicity and adjacency (R4 [internal-invariants])

Whenever a certificate or spec contains a sequence witness (a critical path, a cycle, a topological ordering, or a simulation crossing sequence), validate three independent properties:

1. **Non-emptiness**: The sequence must be non-empty ($k \ge 1$). An empty list `[]` vacuously satisfies simplicity and adjacency but cannot serve as a valid path, cycle, or ordering witness.

2. **Simplicity - vertex uniqueness**: Elements along the sequence must not contain unconstrained duplicates. Duplicate vertices in a supposed simple path, cycle, or ordering indicate a generator bug.

3. **Adjacency / Continuity**: Transitions between step $i$ and $i+1$ must be valid in the domain:
   - *Topological walks* (`critical_path_scheduling`, `step_precedence`): each consecutive pair `(seq[i], seq[i+1])` must exist in the precomputed relation set (`dep_pairs`).
   - *Simulation sequences* (`pair_exclusion`): step 1 direction must depart from the escort's starting bank; subsequent steps must strictly alternate direction.

These three checks are independent - a sequence can be non-empty but fail simplicity, pass simplicity but fail adjacency, or have valid adjacency with a repeated vertex. Check all three explicitly.

4. **Lookahead dereference safety and the two-pass pattern (R4 [internal-invariants]):**
   Checking step continuity ($v_i = u_{(i+1) \bmod k}$) requires looking ahead to the next edge. If an edge has fewer than 2 elements, indexing `seq[(i+1) % k][0]` causes an unhandled `IndexError` crash. Always validate sequence witnesses using a **two-pass pattern**:
   - **Pass 1 (Structure & Arity):** Validate that every element is a well-formed 2-element sequence before any cross-element indexing.
   - **Pass 2 (Topology):** Verify continuity, closure, and simplicity.

   ```python
   # Pass 1: Arity validation across all elements
   for edge in self.cycle:
       if len(edge) != 2:
           raise ValueError(f"each cycle edge must be a 2-element list [u, v]; got {edge!r}")

   # Pass 2: Continuity and simplicity
   k = len(self.cycle)
   for i in range(k):
       if self.cycle[i][1] != self.cycle[(i + 1) % k][0]:
           raise ValueError(
               f"cycle is not continuous at position {i}: {self.cycle[i]!r} -> {self.cycle[(i+1)%k]!r}"
           )

   nodes = [edge[0] for edge in self.cycle]
   if len(nodes) != len(set(nodes)):
       raise ValueError(f"cycle must be simple (no repeated vertices); got {nodes}")
   ```

---

## 3.2 Bidirectional metric baseline consistency (R7 [boundary-validation])

When boundary specs define scalar metrics derived from graph relations or collection cardinality (e.g. `longest_path_hops`, `critical_path_length`, `duration`, `cost`, `path_count`), boundary validation must enforce bidirectional consistency against container cardinality:

$$\text{len}(E) = 0 \iff \text{metric} = 0$$

$$\text{len}(E) > 0 \implies \text{metric} \ge 1$$

*(unless zero-weight transitions or vertex-weight baselines are explicitly defined by the theory — e.g. in `critical_path_scheduling`, an empty dependency graph has `critical_path_length == max(durations.values()) >= 1`).*

Validating only the empty case while permitting non-empty structures to claim a zero metric allows topologically impossible specs to pass:

```python
# wrong - asymmetric validation allows len(dependencies) > 0 with longest_path_hops == 0
if not self.dependencies and self.longest_path_hops != 0:
    raise ValueError("longest_path_hops must be 0 when dependencies is empty")

# correct - bidirectional enforcement (step_precedence)
if not self.dependencies and self.longest_path_hops != 0:
    raise ValueError("longest_path_hops must be 0 when dependencies is empty")
if self.dependencies and self.longest_path_hops == 0:
    raise ValueError(
        "longest_path_hops must be >= 1 when dependencies is non-empty; got 0"
    )
```

---

## 4. Certified validator: check ordering & modality gating (P6 [solver-consensus])

`CertifiedSpec._check_certified_invariants` follows a fixed sequence. Checks later in the sequence may rely on fields validated earlier.

In single-verdict theories, because certified puzzles represent either SAT or UNSAT outcomes, **all certificate checks must be guarded by presence**:

```python
# 1. Structural invariants (topology, acyclicity / DAG properties)
...

# 2. SAT certificate (when present)
if self.sat_certificate is not None:
    # validate schedule, witness path, makespan bounds
    ...

# 3. UNSAT certificate (when present)
if self.unsat_certificate is not None:
    # validate infeasibility proof, cycle completeness, or deadline violation
    ...
```

*Rule (single-verdict theories - `bipartite_vertex_cover`, `weighted_exclusion`, `step_precedence`, `critical_path_scheduling`, `parallel_workflow_cover`, `binary_clause_logic`, `temporal_clause_logic`):* Certified entries use `sat: StrictBool` to gate mutual exclusivity between `sat_certificate` and `unsat_certificate` (`(sat_certificate is None) != (unsat_certificate is None)`). Never require both certificates to be non-null on the same entry; unconditional dual-certificate requirements force a benchmark to prove a contradiction. (`critical_path_scheduling` and `step_precedence` catalog entries may optionally carry `unsat_twin` as paired metadata, `None` when absent.)

*Dual-modality `pair_exclusion` with catalog coexistence:* `CertifiedPuzzleSpec` uses `sat: StrictBool` + optional `twin_path: str | None` to distinguish SAT twins (`sat=True`, requiring `L_min`, `N_paths`, `witness`, `puzzle_grade`, `sat_certificate`) from UNSAT twins (`sat=False`, requiring `0 <= capacity < tau`, `L_min=None`, `N_paths=None`, `witness=None`, `puzzle_grade=None`, `sat_certificate=None`, `optimality_certificate=None`, and Koenig `unsat_certificate` with matching `unsat_certificate.capacity == self.capacity` when `tau > 0`). In `pair_exclusion` catalogs (`annotated_n*.json`), solvable `tau > 0` entries retain `unsat_certificate` coexistence (a Koenig matching proof for a smaller capacity `0 <= capacity < tau`, e.g. `tau - 1` or `tau - deficit`), so `_check_unsat_certificate_consistency()` runs on both branches when `unsat_certificate` is present and enforces `unsat_certificate.capacity == self.capacity` on the UNSAT branch.

1. **SAT structural invariants** - entity set coverage, ordering validity, DAG/graph properties. For theories where the SAT certificate includes a chain cover (sequences of entities assigned to parallel workers, e.g. `parallel_workflow_cover`), validate three things: (a) the `Order` field encodes a valid topological sort of `self.dependencies`; (b) consecutive elements `(u, v) = (chain[i], chain[i+1])` in each chain satisfy **transitive reachability** in `self.dependencies` (`v in _reachable_from(u, adj)`), alongside topological consistency `pos[u] < pos[v]` in `Order`; and (c) when SAT `Antichain_members` is present, all members are pairwise incomparable via BFS/DFS reachability over `self.dependencies` (`_reachable_from(m, adj) & members_set == set()`) and `Antichain_size <= workers`. Checking `pos[u] < pos[v]` in `Order` alone is unsound: two incomparable tasks `A` and `B` can satisfy `pos[A] < pos[B]` in a linearisation while not forming a valid dependency chain.
2. **SAT certificate & optimality** - path edges exist in declared relations, computed quantities (sums, lengths) match declared values.
   * **MFMC strong duality (`weighted_exclusion` T1.2b):** Validate `bipartition` ($V_L, V_R$) and `flow_dict` on both SAT and UNSAT branches. On SAT, strong duality (`|f*| == cover_weight == cut_weight <= budget`) certifies exact cover optimality in $O(|V| + |E|)$ without re-running a solver; on UNSAT, `cut_partition` $(S \setminus \{s\}, T \setminus \{t\})$ + `flow_dict` $f^*$ verify $\text{cap}(S, T) = \text{cut\_weight} = |f^*| > \text{budget}$.
   * **Symbolic lazy-BFS SCC & explicit-null step rejection (`temporal_clause_logic` T3.2):** `ClauseLiteral` rejects explicit `"step": null` via a `mode="before"` validator (`_reject_explicit_null_step`; stepless literals omit `"step"` altogether). On UNSAT, `_compute_exact_scc` builds symbolic stepped/stepless forward and backward adjacency maps without unrolling the horizon and intersects forward/backward BFS reachability (`fwd & bwd`) to verify the maximal contradiction SCC in pure Python.
3. **UNSAT certificate cross-spec linkage** - certificate's structural parameters match spec's (tau, deadline, etc.), certificate edges/pairs exist in declared spec data. When the UNSAT certificate claims a set of entities forms an antichain, validate pairwise incomparability using BFS reachability over the full dependency DAG — not just direct-edge membership in `dep_pairs`. Direct-edge-only checking is unsound: `members=["A","C"]` with `A→B→C` (no direct `A→C` edge) passes a `dep_pairs` scan but `{A,C}` is not an antichain. Build an adjacency map from `self.dependencies` and for each member `m`, BFS all reachable nodes; if any reachable node is also a member, raise. Because the loop runs over all members, both `A-reaches-C` and `C-reaches-A` are caught in separate iterations.
4. **Derived metadata consistency** - cross-check redundant scalar records against concrete witnesses:
   * **Path weight vs. metric:** $\sum_{v \in P} w(v) == \text{CP\_length}$ (sum of durations along `critical_path` equals optimal record).
   * **Step count vs. metric:** `len(witness) == L_min` (each `WitnessStep` in `pair_exclusion` represents one crossing transition, so list length equals shortest crossing count).
   * **Uniqueness vs. solution count:** `unique_solution == (N_paths == 1)` or `unique_solution == (N_ord == 1)`.
   * **Makespan vs. objective:** `sat_certificate.makespan == critical_path_length`.
   * **Schedule tightness (scheduling theories):** For theories where the certificate must be an *optimal* schedule and not merely a feasible one, feasibility (`S_v >= S_u + d_u` for all edges) is necessary but not sufficient. Verify the forward-pass tightness condition: each task must start at the earliest time permitted by its predecessors. The general form is $S_v = \max_{u \in \text{preds}(v)}(S_u + d_u)$ (or 0 when $v$ has no predecessors). Without this check, a valid but non-optimal schedule with unconstrained slack passes as a CPM certificate.
5. **Redundant count metadata** - `n`, `N` consistency - last, since they are the weakest checks

Number checks sequentially with brief comments (`# 1.`, `# 2.`, `# 3a.`). Sub-checks within a numbered block use letter suffixes (`3a`, `6b`).

### 4.1 Discriminated union certificate dispatch: explicit typing over duck-typing (R4 [internal-invariants])

When inspecting polymorphic sub-models or discriminated unions (`Annotated[Union[...], Field(discriminator=...)]`), **never dispatch using `hasattr()` duck-typing**.

Dispatch using explicit `isinstance()` checks against the concrete member classes (or match on the discriminator literal tag), and always provide a defensive fallback `else: raise ValueError(...)`:

```python
# wrong - fragile duck-typing across union variants
if isinstance(self.optimality_certificate, ComputationalOptimalityCertificate):
    ...
elif hasattr(self.optimality_certificate, "witness_length"):
    ...

# correct - exhaustive isinstance dispatch with defensive backstop
if isinstance(self.optimality_certificate, ComputationalOptimalityCertificate):
    if self.optimality_certificate.depth_checked != self.L_min - 1:
        raise ValueError(...)
elif isinstance(
    self.optimality_certificate,
    (StructuralOptimalityCertificate, BFSFrontierOptimalityCertificate),
):
    if self.optimality_certificate.witness_length is not None:
        if self.optimality_certificate.witness_length != self.L_min:
            raise ValueError(...)
else:
    raise ValueError(
        f"unsupported optimality certificate type: {type(self.optimality_certificate).__name__}"
    )
```

---

### 4.2 Decomposing `_check_certified_invariants` for C901 compliance (R2 [bounded-loops], R3 [abstraction-level])

As certified validators accumulate invariant checks across structural topology, certificates, grades, and metadata, keeping all checks in a single flat method quickly exceeds the McCabe complexity threshold (Ruff C901).

**The sequenced dispatcher pattern:**
Structure `_check_certified_invariants` as a flat dispatcher calling single-responsibility private helper methods in sequence (branching on `if self.sat:` when SAT and UNSAT twins require mutually exclusive checks), concluding with `return self`:

```python
@model_validator(mode="after")
def _check_certified_invariants(self) -> "CertifiedPuzzleSpec":
    if self.sat:
        # validate required SAT fields (sat_certificate, L_min, N_paths, witness, puzzle_grade)
        ...
        self._check_sat_capacity()
        self._check_witness_length()
        self._check_witness_steps()
        self._check_witness_direction()
        self._check_optimality_certificate()
        self._check_puzzle_grade_consistency()
        self._check_unsat_certificate_consistency()  # checks 0 <= capacity < tau; matches spec capacity when sat=False
    else:
        # validate capacity < tau and null SAT-only fields; require unsat_certificate when tau > 0
        ...
        self._check_unsat_certificate_consistency()
    self._check_count_metadata()
    return self
```

**Constraints on extracted helpers (R4 [internal-invariants]):**
1. **No validator decorators on helpers:** Extracted helpers must be plain, un-decorated instance methods (`def _check_*(self) -> None:`). Never decorate extracted helpers with `@model_validator(mode="after")` - Pydantic registers decorated methods as independent pipeline steps, causing double execution alongside the dispatcher call.
   *(Enforced mechanically by AST meta-test: `tests/meta/test_code_invariants.py`.)*
2. **Implicit `None` return:** Helpers communicate failure strictly by raising `ValueError`. They do not return `self` or boolean sentinels; the dispatcher calls each unconditionally. Never use bare `assert` in helpers - assertions are compiled out under `-O`. *(Enforced in CI via `tests/meta/test_code_invariants.py`.)*

   **Type-narrowing without `assert`:** When two sequential guards in a helper establish that a field is non-`None` (e.g. `if self.x is None: return` followed by `if self.y is None: return`), the static type checker may still report the field as `T | None` on lines that follow if the narrowing was originally provided by a single compound guard that was later split. Do not restore the banned `assert` to recover narrowing. Use `# type: ignore[arg-type]` on the specific call that triggers the false-positive instead:

   ```python
   # wrong - banned in validation logic; compiled out under -O
   assert self.Antichain_size is not None and self.Antichain_members is not None

   # correct - prior guards already establish both are non-None; suppress the false-positive
   if self.Antichain_size != len(self.Antichain_members):  # type: ignore[arg-type]
       raise ValueError(...)
   ```
3. **Local set derivation:** Re-derive small local lookup sets (such as `obj_set = set(self.objects)` or `pred_set`) inside each helper that needs them (see §5). Derive only what the helper actually reads - do not re-derive all variables that the original monolithic method derived at its top. A helper that checks ordering coverage needs only `entity_set`; one that checks dependency order needs only `dep_pairs`. Unused derivations violate R5 [variable-scope] and are flagged as Ruff F841. Do not pass sets as arguments through the dispatcher or cache mutable sets on `self`.
4. **Position above the dispatcher:** Place all extracted helper methods immediately above `_check_certified_invariants` in the class body so the class reads top-down.
5. **Early-return guard for optional catalog fields:** When a helper checks an optional field (e.g. `unsat_twin`, `n`), never put the `if self.field is not None:` guard in the dispatcher. Dispatcher-level branching inflates the dispatcher's McCabe score and violates the flat-dispatcher invariant. Instead, call the helper unconditionally from the dispatcher and invert the condition into an early return at the top of the helper:

   ```python
   # Correct - dispatcher remains flat (score 1); guard lives inside the helper
   def _check_unsat_twin(self) -> None:
       """Validate unsat_twin structural consistency and cycle containment."""
       if self.unsat_twin is None:
           return
       ...

   # Wrong - dispatcher branch inflates McCabe score
   if self.unsat_twin is not None:
       self._check_unsat_twin()

   # Wrong - R4 [internal-invariants] violation: helpers must return None implicitly, never return self
   if self.unsat_twin is None:
       return self
   ```

*Complexity estimation note:* McCabe complexity counts every boolean operator (`and`, `or`) in a condition as a separate branch point. `if self.n is not None and self.n != k:` scores 3 (base 1 + `if` + `and`), not 2. Factor this into per-helper budget estimates when planning extractions. Full counting rules are in R2 [bounded-loops] in the audit criteria.

---

## 5. Normalized relation set derivation

Converting raw lists (`self.dependencies` or `self.predation`) to normalized sets avoids $O(n)$ list scans inside loops and makes the intent of each check explicit (comparing against canonical edge sets, not serialized lists):

```python
dep_pairs = {(a, b) for a, b in self.dependencies}
# or for undirected:
pred_set = {frozenset({u, v}) for u, v in self.predation}
```

* **In monolithic validators:** Precompute the set once at the top of the method and reuse it across all check blocks.
* **In decomposed dispatchers (§4.2):** Re-derive the set locally inside each helper method that requires it (e.g. inside `_check_witness_steps` and `_check_unsat_certificate_consistency`). Because there is no shared dispatcher scope, local derivation maintains method self-containment, avoids passing ephemeral state through the dispatcher, and has negligible $O(n)$ overhead for puzzle graph sizes.

---

## 6. Sub-model self-consistency vs. cross-spec linkage

Split certificate validation across two locations:

**In the sub-model's own `model_validator`**: invariants that depend only on the sub-model's own fields.

```python
class UnsatCertificate(BaseModel):
    @model_validator(mode="after")
    def _check_matching_structure(self):
        # 0 <= capacity < tau and len(matching) == tau: depend only on UnsatCertificate fields
        # vertex disjointness: depends only on UnsatCertificate fields
        return self
```

**The Pydantic v2 `return self` invariant:** Every `@model_validator(mode="after")` method must conclude with `return self`:

```python
class UnsatCertificate(BaseModel):
    @model_validator(mode="after")
    def _check_matching_structure(self) -> Self:
        # validate invariants ...
        return self
```

*Failure mode to avoid:* Omitting `return self` causes Python to implicitly return `None`. Pydantic v2 replaces the validated instance with the validator's return value, causing `CertifiedSpec.model_validate(...)` to return `None` silently rather than the instantiated model.

**In `CertifiedSpec._check_certified_invariants`**: invariants that require both the certificate and the enclosing spec.

```python
# matching pairs must exist in self.predation - requires both
for u, v in self.unsat_certificate.matching:
    if frozenset({u, v}) not in pred_set:
        raise ValueError(...)
```

Why this split matters: Pydantic v2 validates nested sub-model fields before running the enclosing model's `mode="after"` validator. This means sub-model validators provide fast-fail with precise error locality. If the certificate is internally malformed, the error surfaces at the certificate level, not buried inside the spec validator.

The corollary: do not duplicate a sub-model's own invariant in the certified validator. The two layers check different relationships.

### 6.1 Schema validation vs. `mode="after"` demarcation

Understand the boundary between Pydantic's core parser and `@model_validator(mode="after")`:

1. **Core schema parser runs first:** Field annotations (e.g. `tuple[str, str]`, `min_length=2`, `list[str]`) are strictly enforced at field ingress. If an author supplies a 1-tuple or an integer, Pydantic raises a `ValidationError` before the model validator is ever reached.
2. **Defensive pre-assertions in `mode="after"` are defense-in-depth:** Re-checking tuple length (`len(pair) == 2`) inside `mode="after"` protects against schema widening (e.g. someone changing `tuple[str, str]` to `list[str]` later) or untyped in-memory calls.
3. **Document defense-in-depth:** Always label redundant structural checks with a comment so future maintainers do not delete them as dead code:
   ```python
   # Defense-in-depth: tuple arity is enforced by Pydantic's tuple[str, str] core validator,
   # but asserted here defensively against manual validator calls or schema widening.
   for pair in self.matching:
       if len(pair) != 2:
           raise ValueError(f"each matching pair must be a 2-tuple (u, v); got {pair!r}")
   ```

   When the comment references an upstream check that makes the branch unreachable, use the helper method name rather than a source line number. Line numbers become stale immediately when the validator is decomposed for C901. Prefer `# Check 6b (in _check_unsat_certificate) always fires first` over `# Check 6b (line 275) always fires first`.

---

## 7. Twin spec field: when to subtype

Four patterns, depending on the theory:

| Pattern | Example theory | When to use |
|---|---|---|
| Sub-typed twin field | `critical_path_scheduling` | The twin must relax one base field constraint (`deadline >= 0` vs. `>= 1`) in optional `unsat_twin` catalog metadata. Create a subclass, override only that field. |
| Same-typed twin field | `step_precedence` | Optional `unsat_twin` catalog metadata uses the base spec unchanged (`BaseSpec \| None`). No subclass needed. |
| Dual-modality with catalog coexistence | `pair_exclusion` | Uses `sat: StrictBool` and optional `twin_path: str \| None` (no `unsat_twin` spec object); `sat=False` enforces `0 <= capacity < tau` and `unsat_certificate.capacity == self.capacity`; `annotated_n*.json` catalog entries also retain a paired Koenig `0 <= capacity < tau` `unsat_certificate` on solvable `tau > 0` entries. |
| No twin field (single-verdict) | `weighted_exclusion`, `temporal_clause_logic`, `bipartite_vertex_cover`, `parallel_workflow_cover`, `binary_clause_logic` | Each spec holds a single verdict (`sat: StrictBool`) with a self-contained SAT or UNSAT certificate and an optional `twin_path` filename pointer; no embedded `unsat_twin` spec object is stored. |

For the subtype case, override only the relaxed field - inherit all validators. The subtype exists solely to permit the relaxed value at the boundary; it does not weaken the base spec itself.

---

## 7.1 Twin comparison: always use set semantics

JSON serializes sets as arrays. Serialization order for entities and relations can vary across pipeline runs, NetworkX edge iterations, or dictionary hash ordering. Never compare twin collections using list equality - it will produce spurious rejections on valid entries that happen to serialize in a different order.

```python
# wrong - list equality is order-sensitive
if self.unsat_twin.entities != self.entities:
    raise ValueError(...)

# correct - set semantics, order-invariant
if set(self.unsat_twin.entities) != entity_set:
    raise ValueError(...)
if {tuple(d) for d in self.unsat_twin.dependencies} != dep_pairs:
    raise ValueError(...)
```

For undirected relations, use `frozenset` elements: `{frozenset(p) for p in self.unsat_twin.predation}`.

---

## 8. Optional fields for catalog-only or training-mode data

Fields present in catalog entries or training-mode outputs (but absent in raw/benchmark output) must be explicitly optional:

```python
name: str | None = Field(default=None, description="... (catalog only).")
unsat_twin: BaseSpec | None = Field(default=None, description="... (catalog only).")
curriculum_metadata: dict[str, Any] | None = Field(default=None, description="... (MacroDAG training mode only).")
```

Any certified validator check that reads these fields must apply the early-return guard pattern inside the extracted helper (`if self.field is None: return`; see §4.2 constraint 5), keeping the dispatcher branch-free. A check inside such a guard runs only when the field is present - correct, since raw synthesizer output will not have it.

**Fallback bounds when the twin is absent.** For certificates that prove infeasibility against a threshold (such as a deadline), validation needs a bound to compare against. When `unsat_twin` is `None`, use the theoretically tightest possible bound for any UNSAT instance of that graph - not an authoring parameter.

For `critical_path_scheduling`: the tightest UNSAT deadline is `critical_path_length - 1` (any deadline strictly below the critical path length makes the puzzle UNSAT). Do not use `self.deadline - 1` - that is the authoring deadline, which may be loose (larger than `critical_path_length`), producing a weaker and potentially incorrect bound.

```python
twin_deadline = (
    self.unsat_twin.deadline
    if self.unsat_twin is not None
    else self.critical_path_length - 1   # tightest UNSAT bound, not self.deadline - 1
)
if self.unsat_certificate.critical_path_duration <= twin_deadline:
    raise ValueError(...)
```

---

## 9. Backward compatibility discipline

Before adding any new check to a certified validator, run it against the full catalog first. Zero violations are required - a check that rejects existing catalog entries is either wrong or requires a migration pass.

This is not optional. Catalog entries are produced by older pipeline versions. New validator checks can only tighten the envelope relative to what was already correct - they cannot retroactively invalidate records.

**Catalog & schema regeneration checklist:** Whenever required certified fields change (e.g. adding or tightening `sat`, `true_count`, or certificate sub-fields):
1. Update `Certified*Spec` and `*UnitResult` in `theories/<theory>/spec_models.py` (and `solver.py` `formal_record` if solver outputs changed).
2. Regenerate both JSON schemas: `python -m theories.<theory>.spec_models input --write` and `python -m theories.<theory>.spec_models certified --write` (always writing `schemas/<theory>/certified_puzzle_spec.json`).
3. Update `generators/<theory>/build_annotated_catalog.py` and `backward_synthesizer.py` to emit the updated fields and validate through `verify_candidate` and `Certified*Spec.model_validate`.
4. Regenerate `catalogs/<theory>/canonical.json` (or `catalogs/pair_exclusion/annotated_n4..10.json` via `build_annotated_catalog.py`; `annotated_n4..8.json` are bundled while `annotated_n9.json` and `annotated_n10.json` are externalized in `cspgen/cspgen-datasets` and fetched via `make fetch-catalogs`) and run `test_spec_models.py`, `test_certifying_verifier.py` / `test_verifiers.py`, and `tests/meta/test_spec_model_contracts.py`.

---

## 10. Cross-reference

* **Audit criteria invariants enforced by spec models:**
  * R1 [control-flow] - Flat guard clauses without dead `else:` blocks after `return`/`raise` (enforced via `tests/meta/test_code_invariants.py`).
  * R2 [bounded-loops] - Sequenced dispatcher pattern for McCabe C901 complexity reduction (§4.2).
  * R4 [internal-invariants] - Topological proof soundness: sequence witness non-emptiness, simplicity, step continuity, and lookahead dereference safety (§3.1); exhaustive discriminated union certificate dispatch (§4.1); un-decorated extracted validator helper contract and bare `assert` ban in validation logic (§4.2, enforced via `tests/meta/test_code_invariants.py`); early-return guard for optional catalog fields keeping the dispatcher flat (§4.2 constraint 5).
  * R6 [error-handling] - Presentation and error-formatting crash immunity: safe diff sorting with `key=str` (§2).
  * R7 [boundary-validation] - Boundary validation: `model_config = ConfigDict(extra="forbid")` on `CertifiedSpec` preventing unvalidated metadata ingress (§1); mapping domain coverage, entity uniqueness, declarative bounds with `strict=True`, and `mode="before"` bool coercion guards including `int | None` optional fields (§1.1, §2; dead `mode="after"` bool checks enforced via `tests/meta/test_code_invariants.py`); subclass field narrowing and `mode="before"` guard coverage (§1.2); bidirectional metric baseline consistency (§3.2).
  * P4 [spec-contract-layering] - Spec contract layering: strict boundary separation between `BaseSpec` and `CertifiedSpec` (§1).
  * P6 [solver-consensus] - Verdict-gated certificate dispatch: presence-guarded modality checks preventing dual-certificate contradictions (§4).
  * P7 [cert-coercion] - Certificate string coercion: declarative validation via `Literal["SAT", "UNSAT"]` eliminating silent coercion (§1.1).
* **Scaffolding sequence:** `docs/guides/theory_implementation_guide.md` §Step 5 - file structure, schema generation, test groups.
