# Code Audit Criteria

---

## Table of contents

- [Severity scale](#severity-scale)
- [Universal Rules R1–R12](#universal-rules)
  - R1 `control-flow` — Control flow simplicity
  - R2 `bounded-loops` — Bounded loops
  - R3 `abstraction-level` — Single level of abstraction
  - R4 `internal-invariants` — Internal assertion and check density
  - R5 `variable-scope` — Minimal variable scope
  - R6 `error-handling` — Return value and exception handling
  - R7 `boundary-validation` — Parameter validation at system boundaries
  - R8 `single-responsibility` — Single responsibility
  - R9 `dependency-direction` — Dependency direction
  - R10 `multistate-propagation` — Completeness of multi-state propagation
  - R11 `mutable-input` — Mutable input integrity
  - R12 `audit-searchability` — Identifier and comment grep-safety
- [Project-specific invariants P1–P8](#project-specific-invariants)
  - P1 `theory-substitution` — Theory substitution (extends R9)
  - P2 `z3-tristate` — Z3 three-state propagation (extends R10)
  - P3 `z3-ast-truthiness` — Z3 AST comparison (extends R6)
  - P4 `spec-contract-layering` — Spec contract layering (extends R7)
  - P5 `candidate-contract` — Verifier candidate vs. spec contract duality (extends R6, R7)
  - P6 `solver-consensus` — Multi-solver consensus & degraded state propagation (extends R10)
  - P7 `cert-coercion` — Certificate string coercion (extends R7)
  - P8 `prose-cert-loop` — LLM prose wrap-extract-gate certification (extends R4, R6, R10)
- [Applying the criteria](#applying-the-criteria)
- [Output format](#output-format)

---

**Audience:** You are an AI agent. This is your adversarial review protocol for the cspgen codebase.

Apply this document when you are asked to audit a module, review a pull request, or verify that a verifier, boundary function, or certifying utility meets the cspgen quality standard. It is not a constructive guide - the constructive patterns are in `docs/guides/`. This document is the adversarial complement: it tells you what to look for, how to classify what you find, and how to report it.

**Scope:** Apply R1-R12 to any file in the codebase. Apply P1-P7 additionally to files under `theories/`, `verifiers/`, or `generators/`. Apply P8 additionally to files under `prose/` or any prose certification script (e.g. `certify_prose.py`).

**Conflict handling:** If applying a rule would add unnecessary complexity or violate a performance constraint, stop. Name the conflict explicitly and ask before forcing a refactor.

**Relationship to the test suite:** `tests/adversarial/` actively tests whether the invariants in R4, R6, R7, P5, P6, P7, and P8.3 (training data leakage) are enforced. Behavioral mock-based tests for P8.1, P8.2, and P8.4 (hint routing, operational invalidation, bypass fidelity) live under `tests/prose/`. If an audit finds a new violation class, a corresponding adversarial or behavioral test should follow.

**Test string preservation on boundary repairs:** When repairing boundary type guards (e.g. adding `bool` exclusion where `False` previously failed a numeric check like `< 1`), the error message for pre-existing rejection paths may inadvertently shift. Before choosing an error string:
1. **Verify existing assertions:** Check whether any test in `tests/adversarial/` or `tests/theories/` asserts a specific substring or regex token for that failure mode (e.g. `pytest.raises(..., match="must be >= 1")`).
2. **If no test matches the token:** Option 2 (semantically correct rejection reason, e.g. `"must be an int, not bool"`) is unconditionally available and preferred.
3. **If tests assert the token:** Either preserve the contiguous match pattern in the revised message (e.g. `"must be >= 1 when an integer, not bool"`) or atomically update the companion test expectations alongside the code fix.

**Output contract:** Every audit session produces output in the format at the bottom of this document. Produce all four sections (CRITICAL, SIGNIFICANT, MINOR, SUMMARY). Write `none found` for any level with no findings. Do not skip levels.

---

## Severity scale

| Level | Meaning |
|---|---|
| **CRITICAL** | Silent incorrect behaviour, undetected failure, cross-call state contamination, or a broken invariant the pipeline claims to guarantee. |
| **SIGNIFICANT** | A condition that will cause a visible failure, unhandled crash, or severe maintenance hazard under plausible inputs or extensions. |
| **MINOR** | A style, nesting, or clarity issue that does not affect correctness but degrades readability, testability, or future maintainability. |

---

## Universal Rules

**R1 [`control-flow`] - Control flow simplicity.**
No function should have more than 2 levels of nesting without a guard clause. Hidden control flow via exceptions used as signals, and non-obvious early returns, are MINOR findings. Use guard clauses to flatten: validate and return/raise at the top rather than nesting the happy path.

*Python note:* `else` after `return`/`raise` adds dead nesting with no benefit - flag it. (Enforced in CI via `tests/meta/test_code_invariants.py`.)

*Python note:* A variable reassigned to a different type within the same function body is a MINOR finding. Both assignments may look correct in isolation; the conflict is only visible across the function scope. Common pattern: a set computed by difference early in the function, then a list comprehension of the same name later. Use a distinct name for each type. Mypy catches this mechanically (`[assignment]` error); manual inspection must read across the full function body.

---

**R2 [`bounded-loops`] - Bounded loops.**
Every loop must have a demonstrably finite upper bound. The bound may be explicit (a counter against a fixed value) or implicit (a visited-set guard that prevents re-enqueuing states from a finite state space). An implicit bound must be justified by construction, not assumed.

*Python note:* `while queue:` is bounded if and only if the queue draws from a finite set and each element is enqueued at most once - a visited-set guard (`if item not in seen`) satisfies this. A `while` loop with no such guard and a mutable termination condition is a SIGNIFICANT finding. Path-reconstruction loops following parent-pointer trees are bounded by the acyclicity of the tree structure; no explicit cap is required if acyclicity is provable from construction.

*Heuristic bounds:* Depth or iteration bounds (e.g. `4 * n`) lacking a formal diameter proof are MINOR if: (a) a comment documents the heuristic status, and (b) exhaustion of the bound raises rather than silently returning a misleading result.

*Active enforcement (C90 / C901):* Ruff C90 (`max-complexity = 18`) is actively enforced in `pyproject.toml` for production modules (matching `docs/guides/static_analysis_guide.md`). Production functions scoring > 18 must either be refactored into helpers <= 18 or carry an explicit `# noqa: C901` comment naming the structural class (flat R7 boundary checklist, budget search loop, or decision cascade). Newly introduced functions > 18 without structural justification are MINOR findings.

*Common C901 contributors (non-obvious):* Every `and`/`or` operator inside an `if` condition counts as a separate branch toward the McCabe score - compound guards like `if a and b and c` contribute 2 branch points, not 1. Extracting compound conditions into a named predicate function (`_is_valid_bounded_int(...)`) removes those branches from the caller's score and makes the predicate independently testable.

---

**R3 [`abstraction-level`] - Single level of abstraction.**
A function should operate at one conceptual level throughout its body. Flag functions that mix orchestration (dispatching, search loops) with mechanical work (tuple serialisation, bitwise manipulation, dict formatting). Line count is secondary - a flat 70-line pipeline is cleaner than a 30-line function with four nesting levels.

*Python note:* Nested helper functions are acceptable for short closures capturing local state. They become a MINOR finding when the nested function exceeds ~10 lines or contains domain logic that warrants independent unit testing. Assess whether decomposition produces independently testable units or merely scatters a linear narrative into argument-heavy helpers.

---

**R4 [`internal-invariants`] - Internal assertion and check density.**
Functions operating downstream of validated boundaries must assert their internal invariants before computation. Assertions inside pure-computation functions aid debugging; their absence is MINOR unless a violated invariant causes silent state corruption downstream (which is SIGNIFICANT).

*Python note:* Do not use `assert` for boundary parameter validation - assertions are compiled out under `-O` and cannot be relied on for correctness gates. Use `assert` strictly for internal sanity checks and impossible states. Boundary validation belongs in R7. Bare `assert` is also banned in all `@model_validator` / `@field_validator` bodies and `_check_*` helper methods; raise `ValueError` or `TypeError` instead. (Enforced in CI via `tests/meta/test_code_invariants.py`.)

*Topological Proof Soundness:* Certificate checkers verifying structural graph properties (cycles, simple paths, matchings) must verify the structural topology, not merely set membership of elements:
- **Cycles:** Must verify non-emptiness ($k \ge 1$), continuity ($v_i = u_{(i+1) \bmod k}$), and edge membership.
- **Paths:** Must verify non-emptiness, simplicity ($\text{len}(P) == \text{len}(\text{set}(P))$), and step continuity.
- **Lookahead dereference safety in walk/cycle checkers:** Certificate checkers verifying step continuity ($v_i = u_{(i+1) \bmod k}$) must validate the tuple structure and length of *all* elements in advance (or defensively index). Accessing `seq[(i+1) % k][0]` during an element-by-element loop without prior sequence-wide structure validation causes unhandled `IndexError` or `TypeError` on malformed candidate inputs (**SIGNIFICANT** per P5).
Accepting an arbitrary subset of valid edges as proof of a cycle or path is **CRITICAL** (broken pipeline guarantee).

*Exhaustive type dispatch:* In multi-type branches (e.g. handling a union like `int | str`), omitting an explicit `else: raise ...` fallback is an **R4** violation (missing internal defensive invariant), not an R10 violation. R10 is reserved strictly for operational solver/pipeline outcome states. An un-terminated type dispatch allows unhandled types or bypass instances to fall through silently (**MINOR**, or **SIGNIFICANT** if on an unvalidated system boundary per R7).

*Discriminated union dispatch:* When validating polymorphic models or discriminated unions (`Annotated[Union[...], Field(discriminator=...)]`), dispatching via attribute duck-typing (`hasattr(...)`) instead of explicit `isinstance` checks or matching on the discriminator tag (`cert.type == ...`) is an **R4** violation (**MINOR**). Duck-typing obscures union membership, fails to enforce exhaustive coverage of all declared variants, and risks silent mis-routing if fields overlap across variants.

*Extracted Pydantic validator helpers:* When decomposing complex `@model_validator` methods into private helper methods to reduce cyclomatic complexity (C901), extracted helpers must remain plain, un-decorated instance methods called sequentially by the dispatcher. Applying `@model_validator(mode="after")` to an extracted helper causes Pydantic v2 to register and execute it as an independent model validation step in addition to the dispatcher's call, resulting in redundant execution, duplicate log emissions, and unpredictable state interactions. Flagging any validator decorator on an extracted helper is **SIGNIFICANT**. (Enforced in CI via `tests/meta/test_code_invariants.py`.) Extracted helpers must also communicate failure solely by raising `ValueError` and exit via bare `return` (returning `None` implicitly). Returning `self` from a helper - typically from a guard clause originally written for the dispatcher - creates signature confusion and misrepresents which method owns the validated model instance (**MINOR**).

*Dynamic parametrization non-emptiness:* In test modules where test cases are dynamically generated from filesystem scans, introspection, or schema parsing, the module must include a dedicated test function asserting that the discovery collection is non-empty (`def test_discovery_is_non_empty(): assert len(cases) > 0`). Silently allowing a parameterized contract or meta-test suite to evaluate over an empty case set is **SIGNIFICANT** (silent evasion of test enforcement).

---

**R5 [`variable-scope`] - Minimal variable scope.**
Variables should be declared as close to their use as possible. Module-level mutable state is CRITICAL if it can affect results across calls.

*Python-specific findings:*
- **Mutable default arguments:** `def f(x=[])` or `def f(x={})` shares the default object across all calls - CRITICAL for any default that accumulates state. Use `None` sentinel and initialise inside the function body.
- **Late-binding closures in loops:** Defining functions or lambdas inside a loop that capture the loop variable by reference (not by value). Flag as CRITICAL if the callable outlives the iteration (e.g. appended to a list, returned, stored); MINOR if called and discarded immediately within the same iteration. The correct fix is a default-arg binding: `def fn(x, _v=loop_var): ...`.
- **Loop variable leakage:** Flag any use of a loop variable outside its loop body where the post-loop value is ambiguous or relies on the iterable being non-empty.
- **Import-time environment binding:** Binding `os.environ.get(...)` to module-level constants snapshots the environment once at import time. In test suites, batch runners, or persistent workers, subsequent modifications to `os.environ` are silently ignored by functions relying on those constants. Functions must either query `os.environ` dynamically at call time or accept explicit configuration objects. Flag static module snapshots of dynamic environment variables as **MINOR** (or **SIGNIFICANT** if used in test-facing libraries).
- **Dead local assignments (Ruff F841):** Derived or computed local variables that are never read within the same scope are dead assignments. This most commonly arises during helper extraction, when shared derivations from the original function (e.g. `dep_pairs = {(a, b) for a, b in self.dependencies}`) are copied wholesale into a helper that reads only a subset. Each helper must derive only the variables it consumes (**MINOR**).
- **Global RNG state mutation:** Calling `random.seed(...)` or invoking module-level `random` functions (`random.choice`, `random.shuffle`) inside generators, synthesis utilities, or library functions mutates interpreter-wide state. This leaks side effects across test runs and concurrent workers (**CRITICAL**). All stochastic operations must draw exclusively from an isolated, explicitly passed instance (e.g. `rng = random.Random(seed)`).
- **Seeded generator determinism:** A generator function accepting a `seed` parameter guarantees reproducible synthesis: invoking the generator with identical parameters and seed must produce identical spec output. Sourcing entropy from outside the isolated PRNG (e.g. unseeded helpers, iteration over randomized hash sets, or system clocks) breaks this contract (**SIGNIFICANT**).
- **Instance attribute cache retention across calls:** Intermediate computation metrics or solver outputs cached on instance attributes (e.g. `self._critical_path_length`, `self._cached_cost`) that are written only on specific outcome paths (such as non-cyclic or SAT paths) and survive across sequential invocations on a reused instance.

  *The initialized-but-stale blind spot:* A defensive sentinel check (`if self._metric is None: raise ...`) catches only the uninitialized/never-called state; on instance reuse following an early-return, failure, or alternative-outcome path, the sentinel guard passes cleanly and downstream inspectors silently return stale data from the prior run (**CRITICAL** - cross-call state contamination).

---

**R6 [`error-handling`] - Return value and exception handling.**
Every function call that can raise must be either caught with a specific exception type or allowed to propagate deliberately. A function that returns `None` on failure must have every call site checked for `None` before dereferencing. More generally, when a function returns a result object carrying a state-discriminating field (a boolean `.ok` / `.sat` / `.success`, an error flag, or an enum tag), every call site must assert the expected discriminant before accessing state-dependent fields. Acting on dependent fields without first checking the discriminant is CRITICAL when doing so produces false certification or silent wrong output; SIGNIFICANT otherwise.

*Python note:* `except Exception: pass` or bare `except:` that swallows errors without logging or re-raising is CRITICAL. Comparing singletons with `==` instead of `is` (`if x == None`, `if flag == True`) is MINOR - equality can be overloaded; identity cannot.

*Semantic exception smuggling at boundaries:* Catching standard generic exceptions (`ValueError`, `TypeError`, `KeyError`) around compound orchestration functions masks internal logic bugs, bad assertions, and corrupted state as user-input errors. Outer CLI and task boundaries must only catch targeted, domain-specific exception types or validate inputs *prior* to invoking deep execution. Catching generic exceptions around multi-stage computation is **SIGNIFICANT**.

*Presentation Crash Immunity:* Logging, diagnostic printing, and report-formatting routines must never unpack or index optional spec fields without defensive guards. An unhandled exception in formatting code that converts a computed success into a caller-facing failure or aborts execution is **SIGNIFICANT**. Additionally:
- **Delimited joins:** Sequences joined into display strings (`" -> ".join(...)`) must cast elements explicitly (`str(x) for x in seq`) to support non-string entity identifiers.
- **Sorting heterogeneous sets:** Diff reporting that sorts extra/missing keys (`sorted(diff)`) must supply an explicit key function (`sorted(diff, key=str)`) to prevent unhandled `TypeError` crashes on mixed-type entity sets.

*Test-harness graceful degradation / `xfail` scoping:* In contract tests and meta-verifiers, catching generic exceptions (`ImportError`, `KeyError`, `Exception`) to trigger `pytest.xfail()` or `pytest.skip()` is prohibited. Broad catches swallow syntax errors, missing sub-dependencies (`ModuleNotFoundError`), and internal registry defects inside existing implementations, falsely reporting broken code as "unimplemented." Harnesses must either:
1. **(Preferred)** Pre-check component or module existence before invoking the loader (e.g., via `importlib.util.find_spec` or an explicit registry membership check), allowing any load-time exception to propagate as a hard test failure; or
2. Target exact, custom sentinel exceptions (e.g., `UnregisteredTheoryError`); or
3. Verify that the exception's target origin (`e.name` or module key) matches the absent component rather than a transitive dependency before marking `xfail`.

Violating this discipline is **SIGNIFICANT**.

---

**R7 [`boundary-validation`] - Parameter validation at system boundaries.**
The first function in a call chain that receives untrusted input (spec dict, user payload, raw file) must validate required schema, keys, and value domains. Downstream internal functions may trust prior validation only if that validation exists and is reachable on all ingress paths.

*Relational & Cross-Field Integrity:* Checking key presence and standalone types is insufficient. The boundary must enforce relational invariants between fields:
- **Referential integrity:** Endpoints of relations (edges, pairs) must belong to the declared entity set ($E \subseteq V \times V$).
- **Domain coverage:** Mapping fields must cover the declared entity set bidirectionally ($\text{dom}(w) = V$, $\text{dom}(\text{start}) = V$) unless partial maps have an explicit default contract.
- **Undirected relation canonicalization:** When relational constraints represent an undirected graph (e.g. mutual exclusion, conflict pairs, symmetric predation where order within a pair is irrelevant), boundary validation and consuming verifiers must enforce symmetric equivalence. Ingesting or querying directed representations (`(u, v) in E`) without canonicalization (such as `frozenset({u, v})` or canonical sorting `tuple(sorted((u, v)))`) causes edge existence checks to depend arbitrarily on endpoint order. Flag asymmetric lookups against an undirected relation as **SIGNIFICANT** (boundary ingestion per R7, candidate verification per P5).
Missing relational integrity at a system boundary is **SIGNIFICANT** because it inevitably surfaces as unhandled `KeyError` crashes downstream.

*Failure-mode-gated severity:* The SIGNIFICANT default assumes the defect produces a noisy downstream crash. When the same relational omission, type coercion (`1 == True`), or coverage gap instead produces **silent wrong output** - a validation or comparison function returns an incorrect `True` or `False` without raising - classify as **CRITICAL** (silent incorrect behaviour per the severity scale). The canonical trigger is a domain-coverage gap in an equivalence check or extraction gate that causes a non-equivalent spec to pass as equivalent.
- **Order-sensitive equality on set-semantic collections:** Comparing fields that represent mathematical sets (entity lists, dependency pairs, edge sets) using sequence equality (`a == b`) is order-dependent. JSON serializes sets as lists; differing serialization orders across Python runs, library versions, or dict iteration orders cause spurious rejections of valid specifications. Boundary and structural-consistency validators must enforce set semantics: `set(twin.entities) != entity_set`, `{tuple(d) for d in twin.dependencies} != dep_pairs`. See also the undirected canonicalization rule above for the directional analogue (**SIGNIFICANT**).
- **Bidirectional metric baseline consistency:** When boundary specs define metrics derived from graph or collection topology (e.g. `critical_path_length`, `duration`, `cost`, `path_count`), boundary validation must enforce bidirectional consistency against container cardinality:
  - $\text{len}(E) = 0 \iff \text{metric} = 0$ (empty base case)
  - $\text{len}(E) > 0 \implies \text{metric} \ge 1$ (strictly positive baseline, unless zero-weight elements are explicitly supported in the domain)
  Enforcing only the empty case while permitting non-empty structures to claim a zero metric allows topologically impossible specs to pass as valid (**MINOR** sanity check, or **SIGNIFICANT** if consumed by downstream cost/capacity allocators). *Note: when implementing this rule in a secondary or cross-check solver, primary solver domain invariants take precedence - see P6.6 permissive divergence.*

*Optional and nested sub-spec contracts:* Boundary validation must extend to recognized optional sub-spec containers (e.g. `unsat_twin`, `variant_metadata`). If an optional dictionary is present, its internal numeric fields (`deadline`, `capacity`) must enforce the same type guards (excluding booleans) as primary fields. Leaving nested numeric fields unvalidated at the boundary is **SIGNIFICANT**.

*Python note:* Flag missing key or domain validation at the boundary as SIGNIFICANT. Distinguish structural absence (`KeyError`) from domain errors (`ValueError`). A lightweight function (e.g. a structural pre-filter) should validate only the fields it reads - enforcing a full pipeline contract on a lighter entry point is a false boundary and will break callers with narrower specs.

*Python-specific findings:*
- **Bool/int subclass trap:** `bool` is a subclass of `int`. Numeric parameter validation using `isinstance(x, int)` must explicitly exclude booleans: `not isinstance(x, bool) and isinstance(x, int)`. Allowing `True` or `False` to pass as a numeric parameter (`capacity`, `deadline`, `durations`) is **SIGNIFICANT**.
- **Dead bool guards on collection types:** `bool` is a subclass of `int`, but **not** of `list`, `dict`, `set`, or `tuple` (`isinstance(True, list)` evaluates to `False`). Adding `isinstance(x, bool)` prior to a collection type check (`not isinstance(x, list)`) is unreachable dead code. Explicit boolean rejection must be applied strictly to scalar numeric parameters, dictionary numeric values, and primitive unions containing numeric types - not to collection container checks.
- **Early bool pruning vs. inline exclusion in unions:** When validating parameters typed as unions containing numeric types (e.g., `int | str`, `float | None`), do not rely solely on inline guards like `not isinstance(x, bool) and isinstance(x, int)`. **Prefer an explicit, early rejection branch at the head of the dispatch:**
  ```python
  if isinstance(x, bool):
      raise ValueError(...)
  elif isinstance(x, int):
      ...
  elif isinstance(x, str):
      ...
  else:
      raise ValueError(...)  # Genuinely unreachable under strict typing; safe backstop
  ```
  This enables clean type narrowing in the `int` branch, makes the `else` backstop self-evidently intentional rather than removable dead code, and documents deliberate `bool` exclusion for future maintainers.
- **Pydantic numeric constraint bound interaction and coercion trap:** In Pydantic schema models, default lax parsing evaluates booleans numerically against `Field` bounds (`True == 1`, `False == 0`):
  - `Field(ge=0)` silently admits both `True` and `False`.
  - `Field(ge=1)` silently admits `True` (while rejecting `False`).
  - Only lower bounds of `ge=2` or higher reject booleans at the field schema boundary.

  *Auditor error prevention:* Auditors must verify bound arithmetic before reporting a bool-admission scenario (e.g. claiming a `ge=2` field admits `True` is a false finding).

  *Coercion & dead-code trap:* In Pydantic v2 lax parsing, booleans passing field bounds are coerced to `int` primitives *before* `mode="after"` validation runs. Therefore, placing `isinstance(self.field, bool)` inside a `mode="after"` model validator is **dead code that will never fire**. Integer fields with `ge <= 1` (or no lower bound) must be protected using `strict=True` on the field or an explicit `mode="before"` validator (`@field_validator(..., mode="before")` / `@model_validator(mode="before")`) that rejects `bool` inputs prior to framework coercion. Proposing or accepting a `mode="after"` boolean guard for a coerced integer field is an auditor defect. (Enforced in CI via `tests/meta/test_code_invariants.py`.)
- **Subclass field narrowing and parent validator coverage:** When a child model narrows an optional parent field to a required type (e.g. `tau: int | None = None` -> `tau: int = Field(ge=0)`), verify that any `@model_validator(mode="before")` type guards on the parent model continue to cover the narrowed field. In Pydantic v2, parent `mode="before"` validators execute over the raw input payload before child field constraints run; verify that the parent's raw rejection logic (such as `bool` exclusion) does not assume the presence of default values or alternate branches that the child's schema has eliminated.
- **Certified model schema strictness (`extra="forbid"`):** Certified benchmark specification models that represent final, pipeline-certified artifacts must enforce `model_config = ConfigDict(extra="forbid")`. Permitting extra or ignored fields (`extra="allow"` or `extra="ignore"`) on a certified model allows misspelled verification metadata (e.g. `n_ord` instead of `N_ord`) or rogue fields from unvalidated upstream stages to pass validation silently without verification (**SIGNIFICANT**).
- **Bool/numeric comparison trap:** Python evaluates `0.0 <= True <= 1.0` as `True`. Range checks on float/numeric parameters (`min_val <= x <= max_val`) without an explicit type guard (`type(x) in (float, int)` or `not isinstance(x, bool)`) silently admit booleans as `0.0` or `1.0`. Allowing boolean flags to pass as temperatures, probabilities, weights, or ratios is **SIGNIFICANT**.
- **Annotation-guard consistency:** Runtime type guards must match declared static type annotations. If an annotation is widened (e.g. `float | None` -> `float | int | None`), the guard must be updated to match - and vice versa. A mismatch where the annotation accepts a type the guard rejects (or the guard silently accepts a type the annotation excludes) is **SIGNIFICANT**.
- **Check ordering on untrusted sequences:** Operations that assume hashability (`set(seq)`) must run *after* validating element types and entity membership, or be guarded against unhashable inputs (`try...except TypeError`).
- **Relational query hashability:** Querying membership in a validated entity set (`u not in entity_set`) assumes hashability of the query operand. When validating untrusted relational pairs or mappings, endpoint lookups must be guarded (`try...except TypeError`) to ensure unhashable endpoints raise `ValueError` rather than escaping as an unhandled `TypeError`.
- **Set iteration order instability during spec serialization:** Converting internal sets directly to lists (`list(entity_set)`, `[u for u in edge_set]`) when populating benchmark specs or dumping to JSON introduces non-deterministic key/element ordering across Python processes due to hash seed randomization (`PYTHONHASHSEED`). Spec builders and serializers must sort set-derived collections (`sorted(...)`) before sequence conversion or JSON export to prevent noisy, non-deterministic diff churn across catalog regeneration runs (**MINOR**).
- **Fast-path / bypass parameter parity:** If a boundary entry point (CLI, API router) accepts configuration flags and offers alternative execution paths (e.g. `--no-gate`, `--dry-run`, preview modes), every shared parameter must either be forwarded to the underlying worker or explicitly rejected with an error on incompatible paths. Silently dropping accepted parameters on an alternative branch is **CRITICAL** if it alters output behaviour without warning, and **SIGNIFICANT** otherwise.
- **Line-ending normalization on raw text ingress:** Regexes matching across multiple lines (using `re.MULTILINE` or `re.DOTALL`) must not assume single `\n` boundaries when parsing disk-sourced files (`read_text()`). Lookaheads or paragraph breaks matching `\n\n` fail silently on CRLF files (`\r\n\r\n`), capturing past paragraph boundaries into trailing sections. Text ingress must either explicitly normalize line endings prior to matching (`text.replace("\r\n", "\n")`) or use CRLF-tolerant expressions (`\r?\n\r?\n`). Flagging un-normalized multiline regex boundaries on raw file content is **SIGNIFICANT**.
- **Semantic Disambiguation (`*Semantics` sub-model + `validate_semantics()`):** Bare parameter names (`capacity`, `dependencies`, `budget`, `horizon`) are operationally ambiguous without explicit semantic flags ("Simulator Problem"). Each theory defines an optional backwards-compatible `semantics` sub-model (`*Semantics` in `spec_models.py` with `extra="forbid"`, `Literal` canonical values, and `mode="before"` type guards) plus a pure-Python `validate_semantics(spec)` helper in `valid_state.py` called at every solver/prefilter/verifier/replay boundary. When `semantics` is absent, canonical defaults apply; when present, unknown keys, non-dict values, or non-canonical/contradictory flags must fail fast with `ValueError` (or `(False, reason)` in Pattern 2 `verify_candidate`). Silently ignoring an unsupported `semantics` override is **SIGNIFICANT**.

---

**R8 [`single-responsibility`] - Single responsibility.**
Each function should do one thing. A function that both computes a result and has observable side effects (I/O, global mutation, printing) is SIGNIFICANT unless the side effect is its documented purpose. A function whose name describes one operation but performs two distinct transformations is MINOR.

---

**R9 [`dependency-direction`] - Dependency direction.**
Framework and core layers must never import from concrete theory or plugin subdirectories. Any direct domain import in a framework dispatch file breaks the substitution principle and is CRITICAL. Dynamic dispatch (reflection, registry, `importlib`) is the required mechanism.

*Python note:* Verify that `__init__.py` files in framework packages do not inadvertently re-export domain symbols. A wildcard import (`from theories.pair_exclusion import *`) in a framework file is CRITICAL even if no imported symbol is directly used.

---

**R10 [`multistate-propagation`] - Completeness of multi-state propagation.**
Any function returning or consuming a multi-state outcome (success, failure, unknown/timeout) must handle all states explicitly at every call site. Treating an unknown or resource-exhaustion outcome as failure is CRITICAL. Disagreements between two independent verification engines must be hard failures - never silently resolved by trusting one over the other.

*Python note:* Verify that `else` branches after explicit state checks do not silently fall through to the failure path. A missing branch that reaches the failure case is not a Python syntax error and will not be caught at parse time.

*Tiered dispatcher fall-through & sentinel conflation:*
In any tiered dispatcher with a fall-through default (e.g. fast-path lookup $\to$ bounded enumeration $\to$ costly fallback search), helper functions must never overload a single return sentinel (such as `None`) to represent both:
1. *Unapplicable / Miss:* The tier has no candidate or applies no strategy for the input - execution must fall through to subsequent tiers.
2. *Terminal Rejection:* The tier claimed the input, executed its strategy, and rejected the candidate (e.g. validation failure, gate violation, or unsatisfiable constraints) - execution must abort immediately and return failure (or raise).

*Defect mechanism:* A helper that collapses miss and rejection into the same sentinel makes a correct consuming guard impossible to write. The dispatcher misinterprets an upstream rejection as a cache/strategy miss and falls through to expensive fallback tiers.

*Severity:* **SIGNIFICANT** in the general case (unnecessary budget or computational resource exhaustion on an already-resolved input). Escalates to **CRITICAL** if the dispatcher's documented contract guarantees early termination on known-infeasible inputs, or if the fallback search produces an altered outcome or false positive on an input already proven invalid by the upstream tier.

*Concrete failure scenario:* A synthesis router checks a pre-solved catalog before falling through to an expensive random-search loop. For an input with a catalog entry but impossible post-tightening constraints (`n=8, tau=2, tighten=True, target_N_paths=100`), the catalog helper attempts tightening, fails the gate check, and returns `None`. The dispatcher treats `None` as a catalog miss and invokes the planted search loop to exhaustion rather than terminating immediately.

*Required contract:* Tier helper functions that can both miss and reject must return distinct states (e.g. `None` for miss/fall-through vs. an explicit terminal sentinel such as `False`, `Reject`, or a structured result type), and the dispatcher must explicitly handle both branches before reaching any fall-through invocation.

*Tri-state `equivalence_check` (`bool | None`):* Theories where equivalence checking can encounter intractable bijection search (e.g. `binary_clause_logic` with `n > 7` non-canonical proposition names) return `bool | None` per `theories/base.py`. Here `None` means *undecidable / cannot establish*, distinct from `False` (*established non-equivalent*). Callers must check identity (`result is True`, `result is None`, `result is False`) rather than Python truthiness (`if not result:`), which silently collapses `None` into `False`.

---

**R11 [`mutable-input`] - Mutable input integrity.**
A function receiving mutable containers (lists, dicts, sets) must not mutate them in place unless that is its explicit, documented contract.

*Python note:* In-place mutation (e.g. `spec['capacity'] = ...` on a passed-in dict) leaks side effects to the caller silently. The function must either operate on a copy (`copy.deepcopy` or shallow `{**spec, 'key': value}`) or document the mutation contract in its name (`update_*`) and docstring. Undocumented in-place mutation is SIGNIFICANT. `copy.deepcopy` is always safe but may be costly for deeply nested structures; prefer targeted spread syntax for shallow spec modifications.

---

**R12 [`audit-searchability`] - Identifier and comment grep-safety.**
The audit protocol verifies findings by text search. Code that defeats grep corrupts the audit process itself.

*Identifiers (variable, function, class, module names) - MINOR:*
- No Unicode characters in any Python identifier.
- No LaTeX control sequences in identifiers.
- Theory and domain names must not be abbreviated: `pair_exclusion` -> `pe_` is a violation.
- **Function verb-to-failure-contract convention (new and refactored code):**
  - `is_*` / `has_*` / `can_*`: pure predicates returning `bool`; never raise on normal domain inputs.
  - `validate_*`: fail-fast R7 spec/semantics boundary guards that **raise** `ValueError` or `KeyError` on invalid input (e.g., `validate_semantics`, `_validate_spec`).
  - `verify_*`: verdict functions returning `bool`, `(bool, str)`, or a structured `dict` (Pattern 1 `verify()`, Pattern 2 P5 `verify_candidate()`); never raise on malformed candidate input.
  - Prefer `verb_noun` names for public functions (reserve nouns for modules/classes) and keep sibling theory entry points symmetric across `theories/<name>/` and `generators/<name>/`.
- **Mathematical metric symbol exception:** Abbreviations used as mathematical symbols in inline comment equations or formula definitions (e.g., `CP = max(...)`, `CP(G, w)`, `L_min`, `N_paths`) are permitted. The test is whether the symbol denotes a computed quantity in a formula rather than an informal prose shorthand for the theory name.

*Comments and docstrings - MINOR, case-by-case:*
Apply the ASCII-substitute test. A Unicode symbol is **not allowed** if a competent reader would instinctively write the ASCII form: use `<=`, `>=`, `!=`, `->`, `=>` - not Unicode symbols such as `U+2264` (less-than or equal), `U+2265` (greater-than or equal), `U+2260` (not equal), `U+2192` (rightwards arrow), or `U+21D2` / `U+27F9` (rightwards double arrow). Typographical punctuation also applies: use ASCII `-` instead of `U+2014` (em-dash). A symbol with no ASCII idiom is **allowed** when it adds genuine mathematical precision: `∈`, `∉`, `∅`, `∀`, `∃`, `∑`, `∏`, `∞`, `∂`.

When a permitted Unicode symbol is used, its name or contextual meaning must appear in parentheses immediately after it: `∑ (sigma)`, `∀ (for all)`, or a context-specific gloss such as `∑ (sum over all nodes)`. Omitting the parenthetical is a MINOR finding - it defeats text search on the name and assumes symbol literacy the reader may not have.

LaTeX syntax in comments (`\frac{...}`, `\mathcal{...}`) is a MINOR finding regardless - it is non-renderable in a code context. Math that requires LaTeX belongs in a linked spec document, not inline.

- **Volatile source line references in comments:** Comments documenting invariants, defense-in-depth proofs, or cross-check relationships must reference semantic targets (helper or function names such as `(in _check_unsat_certificate)`, or invariant names), never ephemeral source line numbers (e.g. `(line 275)`). Line number references rot immediately upon refactoring, defeating grep-safety and misleading audit traces (**MINOR**).

*Automated check:* `pyproject.toml` configures Ruff rules RUF001-RUF003 and PLC2401, and `tests/meta/test_code_invariants.py` enforces the R12 theory-abbreviation ban (Check 8), cross-theory public entry-point parity (Check 9), and file-naming / artifact contracts (Check 10). Run `ruff check <path>` before filing R12 Unicode findings - Ruff catches confirmed; everything else (missing parentheticals, non-confusable Unicode with ASCII idioms such as `->` vs `U+2192`) requires manual inspection.

*Scope note - JSON data files:* The same banned-character set applies to `specs/`, `catalogs/`, `generated/`, and `schemas/`. These are certified benchmark artifacts: a single `U+00A0` or BOM changes the SHA256 checksum of a puzzle file and corrupts catalog regression pins. LLM-generated specs are the primary vector - model output bypasses developer Unicode habits entirely. Enforced by `tests/meta/test_unicode_hygiene.py`.

---

## Project-specific invariants

These constraints apply to this codebase only. Apply them in addition to R1-R12 when auditing files in `theories/`, `verifiers/`, or `generators/`.

**P1 [`theory-substitution`] - Theory substitution (extends R9).**
`verifiers/gates.py` must acquire all theory behaviour through `theories/base.py:load_theory` dynamic dispatch only. Any direct import from concrete theory packages (such as `theories/pair_exclusion/`) in `gates.py` is CRITICAL. Verify that `load_theory` handles: module not found or no `TheoryBase` subclass defined in `theories.<name>.solver` (raises `ImportError`, never silently returns `None`), and module found with multiple `TheoryBase` subclasses (raises `ImportError`, strict error with no tie-breaking).

**P2 [`z3-tristate`] - Z3 three-state propagation (extends R10).**
`Solver.check()` (and `Optimize.check()`) returns `z3.sat`, `z3.unsat`, or `z3.unknown`; `_solve_z3_incremental` (and Z3 solver wrappers like `solve_z3`) handles all three states and raises `RuntimeError` on `unknown`. All three outcomes must be handled at every call site. Specifically:
- `unknown` must raise `RuntimeError`, never fall through to UNSAT treatment.
- Z3/BFS SAT disagreement must be a hard `ValueError`.
- Z3/BFS L_min mismatch must be a hard `ValueError`.
- **`CheckSatResult` identity trap (`is` vs. `==`):** Never compare `solver.check()` or `opt.check()` results to `z3.sat`, `z3.unsat`, or `z3.unknown` using `is` / `is not`. Z3's Python bindings return fresh `CheckSatResult` instances on each `check()` call, so `result is z3.sat` and `result is z3.unknown` always evaluate to `False` (silently misrouting `unknown` or `sat` into the wrong branch). Always use value equality (`==` / `!=`).
Any path where `unknown` reaches a `SolveResult` without raising, or where `is`/`is not` misroutes a `CheckSatResult`, is CRITICAL.

**P3 [`z3-ast-truthiness`] - Z3 AST comparison (extends R6).**
Z3 expression objects override `__eq__` to return a Z3 formula, not a Python bool. Never evaluate a Z3 expression as a Python truth value directly (`if pos[o][t]:`, `pos[o][t] == True`). Always use `is_true(m.eval(expr))` to extract a concrete boolean from a model. Direct Python boolean evaluation of a Z3 AST is a CRITICAL finding because it silently produces a non-boolean formula object that is always truthy in a Python `if` context. (Contrast with `CheckSatResult` in P2, where `==` / `!=` is required and `is` / `is not` fails.)

**P4 [`spec-contract-layering`] - Spec contract layering (extends R7).**
This rule is scoped to `pair_exclusion`. The full spec contract requires: `objects`, `escort`, `capacity`, `start`, `goal`, `predation`. Methods that perform structural pre-filtering (`prefilter`) use a subset contract (`objects`, `escort`, `predation` only). Applying the full contract to a subset-contract entry point is a false boundary (SIGNIFICANT). Applying no contract at a full-contract `pair_exclusion` entry point (`solve`, `make_twin`, `validate_witness`) is also SIGNIFICANT (a specific application of R7). For other theories without a declared subset/full split, missing boundary validation at any full-contract entry point is an R7 violation - do not cite P4.

**P5 [`candidate-contract`] - Verifier candidate vs. spec contract duality (extends R6, R7).**
In Pattern 2 certifying verifiers and candidate grading utilities, two contract shapes appear:
1. **Split grading functions (`(candidate, spec) -> dict`, e.g. `critical_path_scheduling`):**
   - **The Spec (`spec`):** The benchmark rulebook. Structural or relational defects mean the benchmark file is corrupt -> must **raise** `KeyError` or `ValueError`.
   - **The Candidate (`schedule`, `path`, `ordering`):** Untrusted submission data from an agent, solver, or student. Defective, malformed, or out-of-domain submissions must **never raise** an unhandled exception -> must return a structured machine-readable failure dictionary (`{"valid": False, "violation": ...}`).
2. **Standalone full-spec verifiers (`verify_candidate(spec: dict) -> tuple[bool, str]`):**
   - Used across all 6 `certifying_verifier.py` theories (`bipartite_vertex_cover`, `parallel_workflow_cover`, `weighted_exclusion`, `critical_path_scheduling`, `binary_clause_logic`, and `temporal_clause_logic`) to validate an entire pre-certified spec dict without `pydantic`, `spec_models`, or solver imports (`critical_path_scheduling` exposes Variant A `verify_candidate` alongside Variant B `verify_schedule`/`verify_unsat_path`).
   - The entire `spec` is treated as untrusted candidate input: `verify_candidate` must **never raise** on missing keys, wrong types, `bool` passed as `int`, or unhashable elements - returning `(True, "")` on pass or `(False, reason)` on any defect.
Raising an unhandled `KeyError`, `IndexError`, or `TypeError` on candidate input in either contract is **SIGNIFICANT** (crashes evaluation harnesses).

**P6 [`solver-consensus`] - Multi-solver consensus & degraded state propagation (extends R10).**
In Pattern 1 consensus verifiers (`verifier.py`):
1. **Graceful solver degradation:** Solvers subject to resource exhaustion (e.g. Clingo/ASP hitting horizon limits) must explicitly catch the exhaustion exception and flag the solver as `INCONCLUSIVE`. The verifier must log a warning and evaluate consensus over the remaining conclusive engines. Falling through to treating a timeout as UNSAT is **CRITICAL** (violates R10/P2). For SMT solvers (Z3): resource exhaustion and timeouts are signalled as `check() == z3.unknown`, not as standard library exceptions - verifiers degrading an SMT engine must rely on the upstream solver raising `RuntimeError` on `unknown` per P2, or catch `z3.Z3Exception` for internal solver-binding failures. Never catch `TimeoutError` on the assumption that Z3 raises it on timeout, and never use bare `except Exception` without logging a warning.
2. **Tri-state certificate contract:** When `require_cert=False` is supported, an absent certificate must evaluate to an explicit `cert_ok = None` (`SKIPPED`) state. It must never masquerade as a verified PASS in stdout or reports.
3. **Disagreements are hard failures:** Any disagreement on satisfiability or optimization metrics (`L_min`, `N_paths`) between conclusive engines must return `False` (`FAIL`), never picking one engine over another.
4. **Verdict-gated certificate dispatch:** Certificate verification must be routed based on the conclusive solver verdict. When solvers determine **SAT**, only satisfiability witnesses (`Order`, `schedule`, `witness`) may be required and validated. When solvers determine **UNSAT**, only unsatisfiability witnesses (`cycle`, `infeasibility_proof`) may be required and validated. Unconditionally requiring both certificate classes on a single verdict forces a benchmark to prove a contradiction and causes `require_cert=True` to fail on every valid benchmark (**CRITICAL** - broken pipeline guarantee). *Sub-modality gating:* Within UNSAT, the certificate type must match the topological failure mode - a path-duration witness cannot certify a cyclic graph where no finite simple critical path exists; routing a cyclic instance to a path-duration checker without a cycle guard is **SIGNIFICANT**. *Single-trace mutual exclusivity vs. catalog coexistence:* Phase 2 unified `step_precedence` (T2.1) and `critical_path_scheduling` (T2.2a) around single-trace mutual exclusivity (`sat: bool` gates `sat_certificate` vs. `unsat_certificate` — never both non-null on the same entry), while `critical_path_scheduling` catalog entries optionally include `unsat_twin` (the decremented-deadline twin spec; `None` when absent on UNSAT entries). Conversely, `pair_exclusion` catalog entries (`annotated_n*.json`) retain `unsat_certificate` coexistence on solvable `tau > 0` entries (carrying both the primary SAT witness and the Koenig `C = tau - 1` `unsat_certificate` proving infeasibility at capacity `tau - 1`, which certifies a distinct capacity rather than contradicting the primary SAT spec). Flagging valid `pair_exclusion` catalog coexistence or `critical_path_scheduling` `unsat_twin` metadata as a P6.4 violation is an auditor defect.
5. **Metric consensus sentinel preservation:** Consensus over optimization metrics or graph invariants (`critical_path_length`, `L_min`, `N_paths`) must compare the raw outcome set (`len(all_metrics) == 1`). Filtering out `None` or sentinel values before the comparison (`{m for m in metrics if m is not None}`) silently masks structural disagreements - an engine detecting a cycle (returning `None`) and an engine finding a finite metric both appear as "agreeing" on one value, resolving contradictory solver outputs as consensus (**CRITICAL** - silent incorrect consensus).
6. **Cross-solver boundary domain parity:** When secondary, certifying, or cross-check solvers (Z3, ASP, BFS) implement the same theory specification as a primary engine, their boundary ingress validations must enforce consistent input domains. Because the risk profile depends on the direction of divergence:
   - **Permissive divergence (SIGNIFICANT):** A secondary solver admitting an input domain that the primary rejects (e.g. secondary accepts $D \ge 0$ while primary enforces $D \ge 1$). When executed standalone or during offline certification, the secondary produces outcomes or certificates for inputs outside the theory contract. A common source of inadvertent permissive divergence is applying R7's bidirectional metric baseline rule to derive secondary solver bounds independently (e.g. `min_deadline = 1 if entities else 0`). If the primary solver enforces an unconditional bound, the secondary must copy that bound exactly - do not re-derive it from cardinality.
   - **Restrictive divergence (MINOR):** A secondary solver enforcing stricter input invariants than the primary (e.g. rejecting duplicate entity declarations or unhashable identifiers that the primary silently coerces). Downstream execution fails fast with an explicit error rather than silently returning an invalid result or masking a consensus disagreement.

**P7 [`cert-coercion`] - Certificate string coercion (extends R7).**
Never compute boolean equivalences from certificate strings without prior enum validation:
```python
# VIOLATION (SIGNIFICANT):
stored_sat = spec.get("sat_certificate") == "SAT"  # "INVALID" or "UNKNOWN" silently coerced to False

# REQUIRED:
cert = spec.get("sat_certificate")
if cert is not None and cert not in ("SAT", "UNSAT"):
    raise ValueError(f"invalid sat_certificate: {cert!r}")
stored_sat = (cert == "SAT") if cert is not None else None
```
Silent coercion of unrecognized certificate strings to `UNSAT` is **SIGNIFICANT**.

---

**P8 [`prose-cert-loop`] - Template-First Cascade prose certification (extends R4, R6, R10).**
In pipelines that verify formal specs through natural-language round-trips (`render/adapt -> prose_checks -> extract -> equivalence_gate`):

1. **Cascade phase escalation:** On prose-check, invariant, or equivalence-gate failure, the cascade must escalate cleanly to the next lower level (`adapt-L3 -> template-L2 -> template-L1 -> template-L0` floor), never retrying or feeding error hints into `extract()`. Routing failure hints into `extract()` is **CRITICAL**.
2. **Operational fault isolation:** Operational errors (API timeouts, network drops, `TokenBudgetExhaustedError`, malformed JSON) must fail the current phase cleanly with `llm_call_count` accounted for and must never leak exception text or stack traces into subsequent `adapt()` prompts. Propagating operational error text into an `adapt()` prompt is **SIGNIFICANT**.
3. **Training data negative leakage:** `CascadeResult.to_training_pair()` must enforce `certified is True` and non-empty `prose` as a hard invariant - raise `ValueError` otherwise. Permitting unverified or failed prose in training data exports is **CRITICAL**.
4. **Bypass preview fidelity:** Preview or fast-path modes (`--no-gate`) must invoke the identical `render_deterministic()` (L0-L2) or `adapt()` (L3+) generation path used in certified runs: same presets, `theme_data`, and `adapt_temperature`. Divergence between preview and certified generation is **CRITICAL** (preview becomes misleading as a development tool).
5. **Extractor greedy decoding:** The LLM provider invocation inside the `EXTRACT` step (`prose -> formal spec`) must explicitly pin `temperature=0.0`. Omitting the temperature parameter allows provider defaults (typically `1.0`) to introduce stochastic decoding jitter into benchmark evaluation, causing identical prose to oscillate randomly between PASS and FAIL on validation gates (**SIGNIFICANT**).

---

## Applying the criteria

1. **Closed-world assumption:** Flag only verifiable flaws in the provided source. Do not speculate on defects in unseen imports (standard library, base classes, external packages). Assume they adhere to their documented contracts unless the supplied code proves otherwise.
2. **Classify by highest severity:** If an issue matches multiple rules, file it under the single most severe rule.
3. **Strict severity threshold:** If silent wrong output or cross-call state contamination cannot occur under any plausible execution, it is not CRITICAL regardless of rule match.
4. **Concrete failure scenario required:** Every CRITICAL finding must include a concrete failure scenario: `<input or state> -> <incorrect behaviour>`. A finding without this is downgraded to SIGNIFICANT.
5. **No unsolicited refactoring:** State the defect and stop. Do not generate fix code unless explicitly asked.
6. **Buffer-anchored verification:** Never report a finding based on assumed history or prior turns. Before emitting a finding, verify that the cited syntax and line numbers exist verbatim in the currently provided code buffer. Reporting a finding against code that has already been refactored or does not exist in the active buffer is an auditor failure.
7. **Pydantic schema vs. model-validator demarcation:** In Pydantic v2 models, `@model_validator(mode="after")` executes downstream of field-level schema validation. Structural constraints guaranteed by static field annotations (e.g. fixed-length tuple arity `tuple[str, str]`, element types `list[str]`, or container constraints `min_length=1`) are enforced at field ingress. Flagging the absence of a redundant structural check in a `mode="after"` validator as a boundary defect is an auditor error; such checks are pure defense-in-depth against schema widening and must be classified at most as **MINOR** (with their defensive nature documented in code).

---

## Output format

```
CRITICAL
  [file:line]  Rule Rx [slug] - defect description. Failure scenario: <concrete input -> wrong outcome>.

SIGNIFICANT
  [file:line]  Rule Rx [slug] - defect description.

MINOR
  [file:line]  Rule Rx [slug] - description.

SUMMARY
  Total: N critical, M significant, P minor
  Highest-risk module: <name>  Reason: <one sentence>
```

If a severity level has no findings, write `none found`. Do not skip any level.
