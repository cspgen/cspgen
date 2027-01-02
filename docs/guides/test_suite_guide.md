# Test Suite Guide

Design patterns and conventions for `tests/` in the cspgen pipeline. These patterns emerged from reviewing the full test suite across all existing theories and cannot be derived from a single theory alone.

For the scaffolding sequence (which test files to create and in what order) see [Theory Guide §Step 2 and §Step 5](theory_implementation_guide.md). This guide covers the conventions and patterns inside those files.

---

## 1. Test file taxonomy

### 1.1 Core files (required for every theory)

| File | What it covers | Runs solver? |
|---|---|---|
| `conftest.py` | Shared fixtures: `regression_spec` (JSON) or `wgc_spec` (inline); factory functions | No |
| `test_valid_state.py` | Pure state predicate: safe and unsafe configurations | No |
| `test_prefilter.py` | Polynomial prefilter: parametrized edge lists, structural rejections | No |
| `test_solver.py` | Full solver: regression pin assertions, SAT/UNSAT paths, `make_twin`, `make_unconstrained` | Yes |
| `test_replay_validator.py` | Replay validator: accepts genuine witness; rejects tampered witnesses | Yes (to generate the witness) |
| `test_gate_chain.py` | `run_gates()`: full-chain pass plus each gate failure in isolation | Yes |
| `test_spec_models.py` | Pydantic models: authoring accepts/rejects, certified validation, catalog sweep | No |

### 1.2 Optional files (theory-specific or lifecycle-gated)

| File | When to add |
|---|---|
| `test_boundary_conditions.py` | Only for theories with explicit start/goal states (`has_boundary_conditions=True`) |
| `test_generator.py` | After `backward_synthesizer.py` is implemented. Beyond end-to-end synthesis smoke tests, must assert sentinel differentiation across dispatcher tier boundaries (R10 [`multistate-propagation`]): monkeypatch expensive downstream fallback loops (e.g. `_synthesize_planted_loop`) to raise or spy-fail, asserting they are never reached when an upstream tier claims an input but rejects it (e.g. catalog hit with unsatisfiable tightened constraints). When the generator accepts a `seed` parameter, also assert **seeded reproducibility**: calling `generate(..., seed=42)` twice must produce bit-for-bit identical spec dictionaries. Also assert **global RNG isolation**: the call must not mutate interpreter-wide `random` state (e.g. snapshot `random.getstate()` before and after the call and assert equality, or verify that an unseeded call made immediately after returns the same sequence as one made before). **Solver polarity guard regression:** When the synthesis loop contains a guard that checks a solver result's discriminant before certifying (e.g. `if result_unsat.sat: continue` after solving the UNSAT twin), integration tests will not detect if the guard is silently deleted — integration tests verify the certified output contract, not that the guard fires on a misbehaving solver. Write a monkeypatch-based regression test that forces the twin solver to return `SolveResult(sat=True, ...)` and asserts that `synthesize()` does not return a certified spec for that candidate. |
| `test_certifying_verifier.py` / `test_verifiers.py` | When the theory has a Pattern 2 certifying verifier (`binary_clause_logic`, `parallel_workflow_cover`, and `critical_path_scheduling` use `test_certifying_verifier.py`; `bipartite_vertex_cover`, `weighted_exclusion`, and `temporal_clause_logic` house `verify_candidate` tests alongside Pattern 1 `verify` tests in `test_verifiers.py`; `pair_exclusion` and `step_precedence` have `test_verifiers.py` for Pattern 1 `verify`). For standalone `verify_candidate(spec) -> tuple[bool, str]`: test valid SAT/UNSAT (all sub-modalities), full `catalogs/<theory>/canonical.json` sweep (where present), cross-modality contamination (SAT fields on UNSAT or `sat` flag mismatch), domain tamper matrix (tampered cover/matching/chain/antichain/cycle/model/`true_count`/SCC; and for `weighted_exclusion` T1.2b, flow/cut tamper matrix covering `bipartition`, `cut_partition`, `flow_dict`, capacity bounds, flow conservation, and strong duality), and P5 [`candidate-contract`] malformed, missing-key, `bool`-as-`int`, and unhashable inputs returning `(False, reason)` without raising. |
| `test_solver_{engine}.py` | Per-engine unit tests (Z3, graphlib, BFS, ASP). Beyond verifying SAT/UNSAT solution agreement with the primary solver (for `pair_exclusion`, against `annotated_n4..10.json` such as `annotated_n4.json`), must include **cross-solver boundary domain parity tests (P6.6 [solver-consensus])** when the secondary implements independent boundary validation with any plausible permissive path: parametrized tests asserting that the secondary engine enforces identical boundary rejection thresholds as the primary engine (e.g. `_THEORY.solve()` and `solve_{engine}()` both raise `ValueError` on identical edge-case inputs like `deadline=0`, non-positive durations, or out-of-domain scalars), guarding against permissive boundary divergence. Omit permissive-divergence parity only when the secondary is demonstrably stricter at every boundary (`solver_graphlib` for `step_precedence` is an example; `solver_asp`/`solver_nx` for `pair_exclusion` now include full boundary parity suites). **Independent ingress boundary coverage:** When a secondary solver accepts raw spec dictionaries directly and implements its own `_validate_spec` (bypassing shared Pydantic models), the unit test file must include a dedicated boundary validation test section. The adversarial suite covers cross-theory unhashable input invariants for enrolled boundary functions but does not cover missing required keys, bool trap on numeric scalars, value domain bounds, or domain coverage - those categories are exclusively the unit test file's responsibility. The complete boundary matrix must test: missing required keys (`KeyError`); bool on numeric scalars (`ValueError` in R7 [`boundary-validation`]/`pair_exclusion`, or engine-specific `TypeError`/`ValueError`); values below the minimum bound (`ValueError`); bidirectional domain coverage (missing and surplus mapping keys); referential integrity (foreign edge endpoints); unhashable entities and endpoints (`ValueError`, not leaking native `TypeError`). `solver_bf.py` for `critical_path_scheduling` is the canonical reference - see `tests/theories/critical_path_scheduling/test_solver_bf.py` `# Boundary validation` section. |
| `test_equivalence_check.py` | When the theory overrides `equivalence_check`. For graph/DAG theories: entity-set, edge-set, duration/weight-per-entity, and scalar bound equality; cyclic/non-bipartite input guard; bool/missing-bound guards. For T3.1 (`binary_clause_logic`): canonical variable sets (`n <= 16` truth-table equivalence and `n > 16` implication-graph equivalence, clause re-encodings, UNSAT-to-UNSAT), non-canonical variable sets (`n <= 7` bijection search returning `True`/`False`; `n = 8 -> None` checked with `is None`, R10 [`multistate-propagation`]), and P5 [`candidate-contract`] malformed-spec rejection returning `False`. For T3.2 (`temporal_clause_logic`): canonical proposition sets only (`n * (horizon + 1) <= 16` bitmask truth-table equivalence and `> 16` implication-graph equivalence), returning `bool` (`True`/`False`; no non-canonical renaming search or `None` return). |

### 1.3 Framework-level (not per-theory)

| File | What it covers |
|---|---|
| `tests/verifiers/test_gates_boundary.py` | Gates framework: `SpecContractError`, missing fields, `_spec_without` pattern |
| `tests/adversarial/` | Cross-theory mutation tests for R4, R6, R7, R10, P5-P8 invariants (see §5 for slugs) |
| `tests/meta/` | Meta-tests: doc/code consistency invariants (slug linter, scope staleness); cross-theory contract guards (Pydantic return-self, model_validate non-None); doc-to-solver port contract verification (`test_theory_doc_contracts.py`); AST structural invariants (`test_code_invariants.py`): bans validator decorators on extracted helpers (R4 [internal-invariants]), flags dead `isinstance(..., bool)` in `mode="after"` (R7 [boundary-validation]), bans bare `assert` in validator and `_check_*` methods (R4 [internal-invariants] / R7 [boundary-validation]), flags dead `else:` after unconditional `return`/`raise` (R1 [control-flow]), bans `return self` in extracted `_check_*(self) -> None:` helpers - the `-> None` return annotation is the discriminator that distinguishes helpers from the top-level dispatcher (R4 [internal-invariants]); canary fixtures for all five checks |
| `tests/cli/` | CLI correctness, flag parsing, manifest parity |
| `tests/prose/` | Prose pipeline correctness; mock-based behavioral unit tests for P8 [prose-cert-loop] (items 1, 2, 4, 5) in `test_certify_prose_unit.py`; live LLM round-trip tests (`test_prose_pipeline.py`, see §1.4) |
| `tests/orchestration/test_threshold_protocol.py` | Cross-theory `target_threshold()` contract testing across all supporting theories (`CriticalPathTheory`, `PairExclusionTheory`, `ParallelWorkflowCoverTheory`, `WeightedExclusionTheory`, `BipartiteVertexCoverTheory`, plus `StepPrecedenceTheory` asserting `NotImplementedError`). Verifies protocol invariants and **instance reuse cache isolation (R5 [variable-scope])**: asserts that sequential invocations on a reused instance (`solve(sat_spec)` -> `solve(structural_unsat_spec)` -> `target_threshold()`) do not leak stale metrics from the prior solve and strictly raise `pytest.raises(ValueError, match=r"solve\(\)")`. |
| `tests/orchestration/test_first_interlock.py` | `inject()` pipeline plumbing: `pair_exclusion` -> `critical_path_scheduling`; active edge contract; `UpstreamUnsatError` halt; affine transform (`scale`, `offset`); parametrized across graph families |
| `tests/orchestration/test_inject_contract.py` | `inject()` and `InjectContract` unit contract: arithmetic transforms (`scale`, `offset`, affine), key handling (`KeyError` on missing port), immutability, `UpstreamUnsatError` upstream guard, ceiling division boundary proof |
| `tests/orchestration/test_validate_inline_edge_list.py` | `validate_inline_edge_list()`: slug syntax, scale constraints, type consistency, port casing, mnemonic-axis check, registry membership, dimension compatibility, and unique input bindings |
| `tests/eval/` | Receiver evaluation analysis tests (`test_analyze_eval.py`: paired twin metrics, yield, failure taxonomy, statistical summaries) |
| `tests/macro_dag/` | MacroDAG synthesis, calibration, motif topology, budget scaling, TC4 [single-unsat-core] / TC5 [minimal-unsat-edit] twin-edit minimization, and nontriviality verification tests |
| `tests/training/` | Stratified curriculum batch builder, dataset audit, and next-batch calibration tests (`test_build_curriculum_dataset.py`, `test_audit_dataset.py`, `test_calibrate_batch.py`) |

P8.5 behavioral unit tests (greedy extraction decoding) must mock or spy on the underlying LLM provider call inside `extract()` - specifically the `litellm.completion(...)` invocation in `prose/prose_to_spec.py` - and assert that `temperature=0.0` is explicitly passed. Testing at the `extract()` function signature alone is insufficient: `extract()` has no `temperature` parameter, so the assertion must reach the provider call boundary. Patch `prose.prose_to_spec.litellm.completion` (not `client.chat.completions.create`; the module uses `litellm`).

**Meta-test dynamic parametrization & loader scoping (R4 [internal-invariants], R6 [error-handling]):**
When writing meta-tests or doc contract tests that dynamically discover cases from disk (e.g. `glob("*.md")`):

1. **Assert discovery non-emptiness (R4 [internal-invariants]):** Always include a standalone test function asserting that the collected parameter list is non-empty (`def test_discovery_non_empty(): assert len(_CASES) > 0`). Never rely solely on parametrized test functions - pytest's default behavior for empty parameter sets (`skip`) does not fail CI, silently passing runs with zero executed assertions.
2. **Pre-check module existence before catching (R6 [error-handling]):** When marking unimplemented components as `xfail`, pre-check component or file existence (e.g. `importlib.util.find_spec` or explicit registry membership) before invoking the loader. Do not wrap loader calls in generic `try: load() except (ImportError, KeyError): pytest.xfail()` - this swallows broken imports (`ModuleNotFoundError`) and runtime initialization errors inside implemented modules, falsely masking regressions as unimplemented features.

See `tests/meta/test_theory_doc_contracts.py` for the live implementation of both patterns (`test_discovery_non_empty()` and `find_spec` pre-check in `test_port_contracts`).

### 1.4 Pytest marks

Three marks are registered in `pytest.ini`:

| Mark | Applied to | Behaviour |
|---|---|---|
| `catalog` | `tests/theories/pair_exclusion/test_csorba_deadlock.py`, `test_golden_synthesizer.py`, `test_spec_models.py` | Optional external catalogs (`annotated_n9.json`, `annotated_n10.json` hosted in `cspgen/cspgen-datasets`). Skips cleanly when absent; fetch via `python3 -m cspgen fetch-catalogs` (or `python3 -m tools.fetch_catalogs`), override location with `CSPGEN_EXTERNAL_CATALOGS_DIR` (resolved via `cspgen/_paths.py:resolve_pair_exclusion_catalog`), and set `CSPGEN_REQUIRE_EXTERNAL_CATALOGS=1` in CI to forbid skipping. |
| `llm` | `tests/prose/test_prose_pipeline.py` | Live external LLM API calls - network-bound, costs money, flaky. Excluded from the default run via `addopts`. |
| `golden` | `tests/theories/pair_exclusion/test_golden_synthesizer.py` | Golden synthesizer regression suite -- frozen fixture (`tests/theories/pair_exclusion/golden/pair_exclusion_golden.json`), verified via `make golden-check`. |

`addopts = -m "not llm"` in `pytest.ini` means bare `pytest` never hits a live API. To run LLM tests explicitly:

```bash
pytest -m llm
```

Requires `PROSE_MODEL` env var (see `tests/prose/test_prose_pipeline.py` docstring for provider-specific credential requirements). Incurs live API token costs.

Any new test file that makes live external calls must carry `pytestmark = pytest.mark.llm` at module level.

---

## 2. Regression pin protocol

The regression pin is the canonical known-answer fixture that guards against solver regressions. A regression pin failure is a **blocker** - never update the pin casually.

### 2.1 Fixture location: JSON vs. inline

Two strategies are in use, chosen by what the pin fixture represents:

**JSON file in `specs/{theory}/` (`step_precedence`, `critical_path_scheduling`).**
Use when the pin is stored as a shared authoring spec fixture on disk (`linear_chain_3.json`, `linear_chain_3_d9.json`) with no solver output fields. Loading from `specs/` exercises JSON deserialization across solver, gate-chain, and verifier tests, while certified output fields are validated separately against `catalogs/<theory>/canonical.json`.

```python
# conftest.py - step_precedence pattern
@pytest.fixture
def regression_spec():
    path = os.path.join(
        os.path.dirname(__file__),
        "..", "..", "..", "specs", "step_precedence", "linear_chain_3.json",
    )
    with open(os.path.normpath(path)) as f:
        return json.load(f)
```

**Inline dict fixture (`pair_exclusion`, `parallel_workflow_cover`, and other inline-fixture theories).**
Use when the pin is an **authoring spec** - a raw input with no solver output fields. `wgc_spec` is a pure authoring spec; solver output fields are asserted separately in `test_solver.py`.

```python
# conftest.py - pair_exclusion pattern
@pytest.fixture
def wgc_spec():
    return {
        "theory": "pair_exclusion",
        "objects": ["F", "W", "G", "C"],
        "escort": "F",
        ...
    }
```

A factory function (not a fixture) is the correct pattern when a spec needs to vary by one parameter (e.g. `path_predation_spec(capacity)`) - use a plain function, not a parametrized fixture, so callers control the parameter.

### 2.2 Required assertions

The regression pin test must assert every optimization invariant, not just satisfiability:

| Invariant | Example field | Why it matters |
|---|---|---|
| Satisfiability verdict | `result.sat == True` | Smoke check |
| Optimal metric | `critical_path_length == 9`, `L_min == 7` | Guards against off-by-one in the objective function |
| Solution count | `N_paths == 2`, `N_ord == 1` | Guards against counting regressions (Z3 loop termination, BFS count) |
| Certificate type | `formal_record["unsat_certificate"]["type"] == "deadline_exceeded"` | Guards against UNSAT structure drift |

```python
# test_gate_chain.py - critical_path_scheduling pattern
def test_full_chain_regression_pin():
    result_sat = _THEORY.solve(_BASE_SPEC)
    assert result_sat.sat is True
    assert result_sat.formal_record["critical_path_length"] == 9
    assert result_sat.formal_record["critical_path"] == ["A", "B", "C"]
```

### 2.2.1 Exception specificity in validation tests

`pytest.raises(Exception)` is a blind catch - it passes even if the wrong code path raised. Use the specific class.

For Pydantic model validation failures, that class is always `ValidationError`:

```python
from pydantic import ValidationError

def test_authoring_rejects_malformed_dep():
    with pytest.raises(ValidationError):
        MySpec.model_validate({**_BASE, "dependencies": [["A"]]})
```

`model_validate` never raises `ValueError` or `TypeError` directly - Pydantic wraps all constraint violations in `ValidationError`. Using bare `Exception` would pass even if the test accidentally hit an unrelated import error or typo.

For non-Pydantic argument validation guards in generator and synthesizer functions (e.g. range checks on `target_n`, `budget`, `duration_range`), the correct class is `ValueError`. Use the argument name as the `match=` token (e.g. `pytest.raises(ValueError, match='duration_range')`) — it appears verbatim in every guard's error message and is the most refactoring-stable token to assert.

### 2.2.2 The unhashable input false-pass trap (`ValueError` vs. native `TypeError`)

When testing that boundary functions reject unhashable entity containers (`entities=[["A"]]`) or relational endpoints (`dependencies=[[{}, "B"]]`), **never** assert `pytest.raises(TypeError)` or `pytest.raises((TypeError, ValueError))`.

Un-defended Python operations (`set(entities)` or `x in entity_set`) naturally crash with `TypeError: unhashable type: '...'`. Asserting `TypeError` creates a false-positive pass on broken code that failed to catch the crash. In accordance with R7 [boundary-validation], boundary functions must intercept unhashable elements via `try...except TypeError` and re-raise as `ValueError`. Boundary tests must strictly assert `pytest.raises(ValueError, match=...)`.

---

### 2.3 Update discipline ("Zero-Drift Policy")

Pin values are **mathematical facts**, not snapshots of implementation details. Updating a pin requires a dedicated commit with an explicit commit message documenting what changed and why the mathematical output legitimately changed (e.g. a tie-breaking rule in topological sort, an optimization change in the objective). Never update a pin to make a failing test pass without first confirming the new value is mathematically correct.

*Refactoring safety - exception message contracts:* Tests that assert on exception messages (e.g. `match=r"missing entities"` in `pytest.raises`) pin the rejection contract of guard clauses. When flattening nested `if/else` into guard clauses, the exception raised and its message must be preserved exactly - refactoring the structure must not silently change which branch raises or what it says. Check for `match=` and `str(exc)` assertions before touching any validation function.

---

### 2.4 Refactoring safety gate protocol

Before undertaking any structural refactoring of complex validators or dispatchers (such as C901 cyclomatic complexity reduction):

1. **Verify branch coverage before editing:** Run pytest with line and branch coverage on the target module:
   ```bash
   python3 -m pytest tests/ --cov=theories/{theory}/spec_models --cov-report=term-missing -m "not llm"
   ```
2. **Halt on coverage gaps:** If any branch targeted for extraction or reorganization shows missing coverage (especially defensive `else: raise` backstops or compound conditional branches), **stop**. Write the missing adversarial or unit test first. Refactoring without branch coverage is unsafe because regression cannot be detected by CI.
3. **Audit string assertions before touching messages:** Grep `tests/adversarial/` and `tests/theories/` for the contiguous message tokens before modifying exception messages. If tests assert the exact substring, preserve the match tokens verbatim (see §2.3 and the *Test String Preservation Protocol* in `code_audit_criteria.md`).
4. **Post-refactor linter and AST verification gate:** After completing structural extractions or C901 refactoring:
   - **Ruff C901 complexity check:** Run `ruff check --select C901 theories/{theory}/spec_models.py` to confirm the dispatcher score is <= 3 and extracted helpers remain <= 12.
   - **Dead variable check (F841 / R5 [variable-scope]):** Run `ruff check theories/{theory}/spec_models.py` to ensure extracted helpers only re-derive the local variables they actually consume.
   - **AST structural invariant test:** Run `pytest tests/meta/test_code_invariants.py` to verify that no extracted helpers carry validator decorators, bare `assert`s, `return self`, or dead `else:` branches.

---

## 3. Solver priority scheme (test build order)

Priority numbers in test file docstrings describe build order during development, not pytest collection order. When implementing a new theory, implement priority 1 first and block on each level before proceeding.

| Priority | Test group | Typical file | Description |
|---|---|---|---|
| 1 | Smoke | `test_valid_state.py` | State predicate: safe/unsafe configs, pure Python |
| 2 | Structural | `test_prefilter.py` | Polynomial prefilter: graph checks, no solver |
| 3 | Unit | `test_spec_models.py` | Pydantic validation: authoring and certified boundaries |
| 4 | SAT path | `test_solver.py` | Solver returns SAT; assert correct `formal_record` values |
| 5 | UNSAT path (deadline/scalar) | `test_solver.py` | Solver returns UNSAT via scalar bound; verify `unsat_certificate` |
| 6 | UNSAT path (structural) | `test_solver.py` | Solver returns UNSAT via structural proof (cycle, matching) |
| 7 | Lifecycle helpers | `test_solver.py` | `make_twin`: deadline = CP-1; raises for CP < 2 and for cyclic input |
| 8 | Lifecycle helpers | `test_solver.py` | `make_unconstrained`: deadline = sum(durations); assert `make_unconstrained(make_twin(spec))` solves SAT; D>=1 baseline when sum(durations)=0 (empty-spec boundary) |
| 9 | Equivalence check | `test_equivalence_check.py` | Theory-specific `equivalence_check` override: graph/DAG checks (entity-set, edge-set, duration/weight-per-step, bound equality, cyclic/non-bipartite and bool guards); T3.1 (`binary_clause_logic`: `n <= 7` non-canonical bijection search, `n = 8 -> None`, canonical `n <= 16` truth table vs `n > 16` implication-graph equivalence, P5 [`candidate-contract`] malformed rejection); T3.2 (`temporal_clause_logic`: canonical-only `n * (horizon + 1) <= 16` bitmask truth table vs `> 16` implication-graph equivalence, `bool` return) |

Priorities 4-6 all live in `test_solver.py`, separated by comment sections. A theory that returns `has_scalar_bound() = False` has no priority-5 tests.

### 3.1 Certified spec forgery tests

The `# Certified spec - rejects` section in `test_spec_models.py` requires a module-level `_CERTIFIED_BASE` dict - the smallest valid certified spec for the theory. Each forgery test overrides exactly one field per test.

**Fixture discipline:** the base fixture must pass `model_validate()` without error. Add a dedicated smoke test asserting this:

```python
def test_certified_base_validates():
    CertifiedCriticalPathSchedulingSpec.model_validate(_CERTIFIED_BASE)
```

Any accidental invariant violation in the base fixture will make every downstream forgery test fail with the wrong error. The smoke test catches this immediately.

**Match string discipline:** `@model_validator(mode="after")` runs its checks top-to-bottom. For a given tampered input, the *first* check whose condition is true fires - not the one that most directly describes the attack. Before writing `match=`, read the validator's guard order and identify which check fires first. A match string targeting a later check will silently pass even when the first check fires for an unrelated reason.

Procedure: write the test with `match="..."`, run it, and read the actual exception message. If the message does not contain the match string, check which guard fires first in the validator and update the match string to match that guard's message.

```python
# Example: _CERTIFIED_BASE is sat=True (unsat_certificate is None), so _check_unsat_twin()
# enforces twin.deadline < critical_path_length directly.
def test_certified_rejects_solvable_twin():
    twin = {..., "deadline": 9}  # >= critical_path_length=9; makes twin SAT
    with pytest.raises(ValidationError, match="must be < critical_path_length"):
        CertifiedCriticalPathSchedulingSpec.model_validate({**_CERTIFIED_BASE, "unsat_twin": twin})
```

**Testing boolean rejection across validation stages (R7 [boundary-validation]):**
When testing that numeric fields reject booleans, match against the specific framework mechanism that guards the field:

1. **Strict scalar fields (`strict=True`):** Pydantic's core type parser rejects `bool` inputs before any range constraints are evaluated. Assert `pydantic.ValidationError` with the core integer type error:
   ```python
   with pytest.raises(ValidationError, match="Input should be a valid integer"):
       SpecModel.model_validate({**_BASE, "capacity": True})
   ```
2. **Bound-guarded fields (`ge=2` with no `strict=True`):** The field parser admits `True` as `1`, but the lower-bound check fails (`1 < 2`). Assert `ValidationError` with the range constraint token:
   ```python
   with pytest.raises(ValidationError, match="greater_than_equal"):
       SpecModel.model_validate({**_BASE, "N": True})
   ```
3. **Union fields (`int | str`) with `mode="before"` validators:** The custom classmethod validator intercepts the raw boolean before framework coercion. Assert the domain error message defined in the validator:
   ```python
   with pytest.raises(ValidationError, match="not bool"):
       SpecModel.model_validate({**_BASE, "N_ord": True})
   ```

*Testing discipline:* **Never** attempt to assert boolean rejection by inspecting a model in `mode="after"` alone. Always test raw payload ingress via `model_validate()` to ensure the guard fires before or during field-level schema parsing.

**Testing defense-in-depth and shadowed validator branches:**
When a model validator contains a defense-in-depth check (e.g. an exhaustive `else: raise` fallback on a union type where Pydantic's core parser intercepts invalid types first, or an internal invariant shadowed by an earlier check during standard parsing):

1. **Instantiate a valid base model:** Call `model_validate(_CERTIFIED_BASE)` so all prerequisite sub-models and fields are properly typed.
2. **Bypass field-level parsing:** Use `object.__setattr__(spec, "field", tampered_value)`.
3. **The cross-field alignment trap:** Before invoking the validator, trace the method's full check ordering from top to bottom. Any check executed *prior* to your target check must be satisfied by your fixture. For example, if testing an unhandled `isinstance` dispatch on an optimality certificate that is preceded by a lower-bound check (`proven_lower_bound == L_min`), your synthetic mock certificate must explicitly set `proven_lower_bound` to match `L_min` in `_CERTIFIED_BASE`, or the bound check will fire first and mask the dispatch under test.
4. **Invoke directly:** Call the validator method directly (e.g. `spec._check_certified_invariants()`) and assert the targeted `ValueError`.

```python
def test_optimality_certificate_discriminated_union_fallback_exhaustion():
    class FakeCertificate(BaseModel):
        type: str = "unknown_engine"
        proven_lower_bound: int = 3  # Must match _CERTIFIED_BASE["L_min"] to pass check #5!

    spec = CertifiedPuzzleSpec.model_validate(_CERTIFIED_PAIR_EXCLUSION_BASE)
    object.__setattr__(spec, "optimality_certificate", FakeCertificate())

    with pytest.raises(ValueError, match=r"unsupported optimality certificate type"):
        spec._check_certified_invariants()
```

*(The live test `test_optimality_certificate_discriminated_union_fallback_exhaustion` in `tests/theories/pair_exclusion/test_spec_models.py` uses the dispatcher form above - calling `_check_certified_invariants()` - and is the preferred pattern. It works because `_CERTIFIED_BASE` satisfies all upstream helpers before the dispatch reaches `_check_optimality_certificate`.)*

**Testing decomposed validator helpers vs. the top-level dispatcher (§4.2 of `spec_model_guide.md`):**
When `_check_certified_invariants` has been decomposed into private helper methods:
- **Dispatcher integration (preferred):** Invoke `spec._check_certified_invariants()`. This verifies dispatcher routing and is the live pattern. The fixture must satisfy all helpers upstream of the target check.
- **Direct helper invocation (for isolated defense-in-depth branches):** If constructing a fixture that satisfies all upstream helpers requires excessive synthetic scaffolding for an unrelated defensive fallback, invoke the helper directly:
  ```python
  with pytest.raises(ValueError, match="unsupported optimality certificate type"):
      spec._check_optimality_certificate()
  ```
  The direct call tests only that helper's internal branching. Use it when per-helper isolation justifies bypassing the full dispatcher sequence.

**Optimization tightness forgery (CPM forward-pass):**
For scheduling theories where the certified spec enforces CPM forward-pass tightness (i.e. each entity's start time equals `max(S_u + d_u)` over its predecessors), include a forgery test that injects artificial slack while preserving topological precedence:

```python
def test_certified_rejects_slack_in_schedule():
    # Shift one non-critical entity later than its CPM earliest start time.
    sched = {**_CERTIFIED_BASE["sat_certificate"]["schedule"], "A": 5}  # earliest is 3
    cert = {**_CERTIFIED_BASE["sat_certificate"], "schedule": sched}
    with pytest.raises(ValidationError, match="CPM forward-pass"):
        CertifiedCriticalPathSchedulingSpec.model_validate(
            {**_CERTIFIED_BASE, "sat_certificate": cert}
        )
```

This confirms the spec model rejects feasible but non-tight schedules - verifying that the tightness check distinguishes optimal from merely feasible solutions. For theories where tightness is enforced in a Pattern 2 `verify_candidate` function rather than the spec model, write the equivalent test in `tests/adversarial/test_candidate_contract.py` (§5.4 item 4) instead.

**Testing schema strictness (`extra="forbid"` on certified models):**
Every theory's `test_spec_models.py` must include a forgery test asserting that injecting an unknown key into `_CERTIFIED_BASE` is strictly rejected:

```python
def test_certified_rejects_extra_fields():
    with pytest.raises(ValidationError, match="extra_forbidden"):
        CertifiedSpec.model_validate({**_CERTIFIED_BASE, "extra_spurious_key": "unexpected"})
```

This confirms `model_config = ConfigDict(extra="forbid")` is active on the certified model, preventing misspelled metadata fields (e.g. `n_ord` instead of `N_ord`) or rogue pipeline artifacts from passing validation silently.

**Regex token stability in adversarial assertions:**
When writing `pytest.raises(..., match=...)` in spec model and adversarial tests:
- **Match the semantic defect, not transient phrasing:** Prefer matching on the core diagnostic token (e.g. `match="not bool"`, `match="greater_than_equal"`, `match="unhashable"`) rather than full sentences that are prone to incidental refactoring.
- **Test string preservation protocol:** Before changing an existing validator's exception message, check whether any existing test in `tests/adversarial/` or `tests/theories/` asserts that specific substring (see *Test String Preservation Protocol* in `code_audit_criteria.md`). Changing message phrasing without updating companion test regexes causes artificial CI test failures.

---

## 4. Mocking and isolation patterns

### 4.1 Gate chain isolation via `monkeypatch`

**Problem:** Testing Gate 3 [bound-sole-cause] behavior on a cyclic spec requires bypassing the replay validator - a cyclic spec has no valid topological ordering, so `validate_witness()` would legitimately fail, but that failure is not what Gate 3 [bound-sole-cause] is testing.

**Pattern:**

```python
def test_gate3_cyclic_spec_caught(monkeypatch):
    cyclic_spec = {
        "theory": "critical_path_scheduling",
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "B"], ["B", "C"], ["C", "A"]],
        "durations": {"A": 1, "B": 1, "C": 1},
        "deadline": 10,
    }

    fake_model = {"Order": ["A", "B", "C"], "critical_path_length": 3, "critical_path": ["A", "B", "C"]}
    result_sat   = SolveResult(sat=True,  model=fake_model, formal_record={})
    result_unsat = SolveResult(sat=False, model=None,       formal_record={})

    # Patch the class, not the instance. run_gates() calls load_theory()
    # which creates a fresh CriticalPathTheory instance each call.
    monkeypatch.setattr(CriticalPathTheory, "validate_witness", lambda self, spec, model: True)

    gate_result = run_gates(cyclic_spec, result_sat, result_unsat)
    assert gate_result.passed is False
    assert gate_result.gate == 3
```

**Three non-negotiable requirements:**

1. **Patch the class, not the instance.** `run_gates()` calls `load_theory()`, which instantiates a fresh `TheoryClass()`. Any patch applied to a pre-existing instance has no effect.
2. **Provide fake `SolveResult` objects that satisfy all gates before the one being tested.** If testing Gate 3 [bound-sole-cause], Gates 1 and 2 must see SAT-True and UNSAT-False respectively.
3. **Fake models need only the fields the targeted gate reads.** Do not reproduce the full solver output format in a fake - only add fields the gate under test actually inspects.

The `monkeypatch` fixture automatically reverses after the test function exits. No explicit teardown is needed.

### 4.2 Tamper function lambda for `replay_validator`

**The problem with hand-crafted dicts:** Constructing a synthetic model by hand decouples the test from the solver's actual output format. If the solver updates its internal model representation, hand-crafted tests continue to pass even when the live code has a defect.

**The correct approach: deep-copy a genuine solver witness, then inject one named violation:**

```python
import copy
from theories.pair_exclusion.replay_validator import replay_validator
from theories.pair_exclusion.solver import PairExclusionTheory

_THEORY = PairExclusionTheory()

# Baseline: confirm the pristine model passes (required before any tamper tests)
def test_replay_validator_valid(wgc_spec):
    result = _THEORY.solve(wgc_spec)
    assert result.model is not None
    assert replay_validator(wgc_spec, result.model)


# Solve once at module scope so the solver (Z3/BFS) runs only once for the
# entire parametrize grid, not once per tamper case.
# assert guards required: SolveResult.model is dict | None; mypy cannot
# infer sat=True implies non-None across a fixture boundary.
@pytest.fixture(scope="module")
def pristine_model(wgc_spec):
    result = _THEORY.solve(wgc_spec)
    assert result.model is not None
    return result.model


@pytest.mark.parametrize("tamper_fn, label", [
    (lambda m: m.__setitem__(1, {**m[1], "W": "R"}) or m, "teleport"),
    (lambda m: m.__setitem__(0, {**m[0], "G": "R"}) or m, "wrong_start"),
    (lambda m: m.__setitem__(1, {**m[1], "C": "R"}) or m, "capacity_violation"),
])
def test_replay_validator_tampered(wgc_spec, pristine_model, tamper_fn, label):
    model = copy.deepcopy(pristine_model)
    tamper_fn(model)
    assert not replay_validator(wgc_spec, model), f"{label} should be rejected"
```

**Why this works:**
1. The base model is a genuine solver output - already known to pass `replay_validator` in its pristine state.
2. Each tamper function injects exactly one domain violation (teleportation, wrong initial state, capacity exceeded).
3. If the solver updates its model representation, the test continues to function correctly; the only thing that changes is the concrete dict values in `model`, which the tamper function reads from `pristine_model`.

**Lambda syntax note:** `lambda m: m.__setitem__(1, {...}) or m` uses `or m` because `dict.__setitem__` (and `list.__setitem__`) returns `None`. `None or m` evaluates to `m`, making the lambda usable as an in-place mutator that returns the modified container for chaining in `parametrize`.

### 4.3 Multi-solver consensus isolation via `monkeypatch` (P6 [solver-consensus] / R10 [multistate-propagation])

**Problem:** Testing Pattern 1 consensus invariants (e.g., verifying that a cycle-vs-DAG disagreement returns `False`, or total solver timeout raises `RuntimeError`) cannot rely on standard specs, because live solvers won't naturally disagree on valid benchmark instances.

**Pattern:** Monkeypatch private solver wrappers (`_nx_solve`, `_z3_solve`, `solve_bf`) at the module level inside `tests/adversarial/test_solver_consensus.py`:

```python
def test_consensus_rejects_cycle_vs_dag_metric_disagreement(monkeypatch):
    # Simulate Engine 1 (NetworkX) detecting a cycle: (sat=False, metric=None)
    monkeypatch.setattr(verifier, "_nx_solve", lambda s: (False, None))

    # Simulate Engine 2 (BruteForce) missing the cycle: (sat=False, metric=10)
    monkeypatch.setattr(verifier, "solve_bf", lambda s: MockResult(sat=False, metric=10))

    # Simulate Engine 3 (Z3) timing out gracefully
    monkeypatch.setattr(verifier, "_z3_solve", lambda s: (None, None, False))

    spec = {"entities": ["A"], "durations": {"A": 1}, "deadline": 5}

    # Invariant: {None, 10} must evaluate to disagreement (False), not filter None to pass
    assert verifier.verify(spec, require_cert=False) is False
```

**Key guidelines:**

1. **Mock the private solver dispatcher functions, not external packages.** Patch `verifier._z3_solve` or `verifier._nx_solve` to isolate the consensus aggregation logic from external solver bindings.
2. **Always test total exhaustion.** Include a test where all engines return inconclusive values (`None` sat, `conclusive=False`) to assert that `verify()` raises `RuntimeError` rather than silently returning `False`.

---

## 5. Adversarial test suite

The adversarial suite (`tests/adversarial/`) tests different things than standard theory tests. Its purpose is to confirm that every verifier invariant documented in [Audit Criteria](code_audit_criteria.md) is **actively enforced** - not just present by coincidence on valid inputs.

### 5.1 Standard vs. adversarial boundary

| Standard theory tests | Adversarial mutation tests |
|---|---|
| Tests in `tests/theories/{theory}/` | Tests in `tests/adversarial/` |
| Correct or well-formed inputs; verify expected output | Deliberately malformed inputs; verify correct rejection |
| Theory-scoped: one theory per test file | Cross-theory: any verifier can appear in any adversarial file |
| Test functional correctness and solver paths | Test boundary and contract invariants (R4, R6, R7, R10, P5-P8; see §6) |
| No direct internal function imports | May import internal functions (`_check_cycle_cert`, `_validate_spec`) for surgical cert-level coverage |

### 5.2 Directory structure

File names use the **invariant concept**, not the audit rule index. Rule numbers (e.g. `R4 [internal-invariants]`, `P5 [candidate-contract]`) are transient review shorthand; concepts ("relational integrity", "candidate contract") are permanent. Traceability to specific audit rules is maintained in each file's module docstring.

```
tests/adversarial/
├-- __init__.py
├-- test_candidate_contract.py             # Pattern 2 & cert helpers NEVER raise on malformed input (P5 [candidate-contract])
├-- test_certificate_coercion.py           # Cert string enum validation, pipeline wiring (P7 [cert-coercion])
├-- test_cliff_soundness_properties.py     # Seeded Gate 4 cliff-soundness properties across 5 scalar-bounded theories (R4 [internal-invariants], R7 [boundary-validation], R12 [audit-searchability])
├-- test_forced_uniqueness_verification.py # Forced-variable uniqueness verification in T3.1 & T3.2 verifiers (R4 [internal-invariants], R7 [boundary-validation], P5 [candidate-contract], P6 [solver-consensus])
├-- test_macro_dag_adversarial.py          # Adversarial & hygiene regressions for extended MacroDAG topologies
├-- test_presentation_safety.py            # Delimited joins (int IDs), unkeyed sorted() diffs (R6 [error-handling])
├-- test_prose_cert_loop.py                # Training data leakage: CascadeResult.to_training_pair contract (P8 [prose-cert-loop])
├-- test_relational_integrity.py           # Bool trap, unhashable ingress/queries, sub-spec containers (R7 [boundary-validation])
├-- test_slack_deficit_adversarial.py      # Triviality-cliff off-by-one, split-cover, multi-deficit, MacroDAG sink calibration (R4 [internal-invariants], R7 [boundary-validation], P6 [solver-consensus])
├-- test_solver_consensus.py               # Metric sentinel preservation, modality gating, exhaustion (P6 [solver-consensus], R10 [multistate-propagation])
└-- test_topological_soundness.py          # Cycle & path certs: continuity, simplicity, lookahead (R4 [internal-invariants])
```

### 5.3 When to write an adversarial test (vs. a standard test)

Write an **adversarial test** when:
- A new audit criterion (Rx or Px) is added that describes a class of input the system must reject.
- A new certifying verifier is added with a P5 [candidate-contract] contract split (spec raises, candidate returns dict).
- A topological cert checker is added with R4 [internal-invariants] requirements (non-empty, continuous, edge-member).
- A boundary validation function is modified to add or remove a guard.

Write a **standard test** when:
- Verifying that a known-good input produces the expected mathematical output.
- Adding coverage for a specific SAT or UNSAT solver path.
- Testing a prefilter's acceptance or rejection of a structurally valid/invalid spec.
- **A tiered dispatcher is implemented or refactored into extracted path helpers:** Add a generator test in `tests/theories/{theory}/test_generator.py` confirming the dispatcher terminates on upstream terminal rejection (sentinel `False`) without falling through to consume fallback loop budget (R10 [`multistate-propagation`]).
- **The generator accepts a `seed` parameter:** Assert seeded reproducibility (identical inputs + seed -> identical spec output) and absence of global `random` state mutation in `test_generator.py` (see §1.2).

### 5.4 Adding a new theory to the adversarial and meta-contract suites

When a new theory is added, enroll it in both `tests/meta/test_spec_model_contracts.py` (register every authoring, certified, `*Semantics`, sub-model, and `*UnitResult` Pydantic class in `_CASES` to enforce `return self` and non-`None` validation) and each applicable file under `tests/adversarial/`:

1. **Import the internal validation function(s):**
   ```python
   from theories.your_theory.verifier import _validate_spec as yt_validate_spec
   # Only if the theory implements Pattern 2 (certifying_verifier.py):
   from theories.your_theory.certifying_verifier import verify_candidate
   ```

2. **Add a module-level inline spec:**
   ```python
   _YT_SPEC = {
       "entities": [...],
       ...
       # canonical SAT regression pin - copy from specs/{theory}/
   }
   ```

3. **In `test_relational_integrity.py` (R7 [boundary-validation]):**
   - Edge endpoints not in entity set.
   - Duplicate entities.
   - **Relational edge arity validation:** Pass malformed arity edges (e.g. `dependencies = [["A"]]` for under-arity, or `predation = [["A", "B", "C"]]` for over-arity) and assert that boundary validation raises `ValidationError` or `ValueError` with an informative arity error, rather than crashing with a bare Python unpack error (`a, b = dep`).
   - **Relational query hashability:** Pass unhashable endpoints (e.g. `dependencies = [[{}, "B"]]`) and assert `ValueError` (not unhandled `TypeError`).
   - **Entity container hashability:** Pass an unhashable item in the `entities`/`objects` container itself (e.g. `entities = [["A", "B"], "C"]`) and assert `ValueError` (not unhandled `TypeError`). The boundary entry point must guard `set(entities)` before any membership test - see §5.5 for the cross-theory parametrized pattern covering this gap.
   - **Bool/int subclass trap (scalar fields):** Pass `True`/`False` for all numeric fields (`deadline`, `durations`, `capacity`, `critical_path_length`).
   - **Bool/int subclass trap (union & optional fields):** In `Certified*Spec` models containing union or optional numeric fields (`N_ord: int | str`, `n: int | None`, `alcuin: int | None`), assert that passing `True`/`False` at `model_validate()` ingress raises `ValidationError` with `match="not bool"`, confirming `mode="before"` classmethod validators intercept booleans before framework coercion.
   - **Optional sub-spec containers:** If the theory supports `unsat_twin` or metadata containers, assert that booleans or malformed strings inside `unsat_twin.deadline` raise `ValueError`.
   - **Undirected relation canonicalization (R7 [boundary-validation]):** For theories with symmetric relations (e.g. `predation`), assert that mirror duplicate pairs (`[[u, v], [v, u]]`) are rejected at boundary ingestion with a duplicate error, confirming undirected deduplication via `frozenset` is active.
   - **Twin collection order invariance (R7 [boundary-validation]):** If the theory supports `unsat_twin`, construct a valid twin where the order of elements in `entities` or `dependencies` is reversed relative to the primary spec. Assert that `CertifiedSpec.model_validate()` passes, confirming twin equality uses set semantics rather than list equality (see *Order-sensitive equality on set-semantic collections* in `code_audit_criteria.md`).
   - **Bidirectional domain coverage:** For theories with a named-entity value map (e.g. `durations` in `critical_path_scheduling`), test both coverage directions: (a) an entity missing from the map raises `ValueError`; (b) a key in the map not present in `entities` also raises `ValueError`. The second direction is the converse gap - boundary validation must enforce set equality, not just the subset-check direction.
   - **Bidirectional metric baseline consistency:**
     - For theories where metrics represent edge-chain counts (e.g. `step_precedence`): test that empty relations require metric $0$, and non-empty relations require metric $\ge 1$. *(Place in `tests/theories/{theory}/test_spec_models.py` if the metric is on `CertifiedSpec` rather than the verifier boundary).*
     - For theories where metrics represent vertex-duration sums (e.g. `critical_path_scheduling`): note that an empty relation is an antichain with $\text{CP\_length} = \max_{v} w(v) \ge 1$. Test that an empty relation rejects `critical_path_length != max(durations)`.

4. **In `test_candidate_contract.py` (P5 [candidate-contract]):**
   - Enroll `verify_candidate` (all 6 `certifying_verifier.py` theories are enrolled: `bipartite_vertex_cover`, `parallel_workflow_cover`, `weighted_exclusion`, `critical_path_scheduling`, `binary_clause_logic`, and `temporal_clause_logic`).
   - Unhashable elements in candidate sequences (e.g. `Order = [{}]`).
   - **Bijection map safety:** Pass candidates omitting entities (e.g. `Order = ["A"]` when entities are `A, B, C`) and assert it returns `(False, ...)` without raising `KeyError` during `pos[u]` indexing.
   - **Distinct scalar type guards:** Pass `makespan: True` or `critical_path_duration: True` and assert rejection due to invalid type, not misdiagnosed inequality (`True != 1`).
   - **Undirected relation symmetric lookup (P5 [candidate-contract]):** For candidate certificates claiming edge membership against an undirected relation, assert that presenting edge `(v, u)` when the spec declared `(u, v)` is recognized as a valid relation member, confirming the lookup is order-invariant.

5. **In `test_topological_soundness.py` (R4 [internal-invariants]):**
   - Non-empty, continuity, and edge-membership invariants.
   - **Lookahead structural poisoning:** Pass cycle sequences where edge $i+1$ is `()` or a scalar to verify lookahead indexing never raises `IndexError` or `TypeError`.
   - **Path simplicity:** For path certificates, pass walks with repeated vertices and assert rejection.
   - **Lookahead structural poisoning (1-tuple arity):** Pass cycle or path sequences containing 1-element edges (e.g. `[["A", "B"], ["B"]]`) and assert `ValueError` - ensuring pass 1 arity check fires before the lookahead index `seq[(i+1)%k][0]` causes `IndexError`.
   - **Cycle closure continuity:** Pass a sequence where internal steps connect but the closing step $(k-1) \to 0$ does not - the wrapping case `seq[k-1][1] != seq[0][0]` must raise `ValueError`.
   - **Discriminated union fallback exhaustion (R4 [internal-invariants]):**
     - If the verifier public entry point (`verify()`) directly inspects polymorphic certificates, test the unhandled fallback tag in `test_topological_soundness.py`.
     - If the discriminated union is validated inside `CertifiedSpec._check_certified_invariants()`, place this test in `tests/theories/{theory}/test_spec_models.py` to preserve the adversarial suite's **verifier-only import boundary**.

6. **In `test_presentation_safety.py` (R6 [error-handling]):**
   - **Delimited joins:** Verify `verify()` with integer entity IDs (`[0, 1, 2]`) formats report strings without raising `TypeError`.
   - **Diff sorting:** Verify boundary validation error reporting with mixed-type sets (`str` and `int`) does not crash on `sorted(..., key=str)`.

7. **In `test_solver_consensus.py` (P6 [solver-consensus] / R10 [multistate-propagation]):**
   - **Metric sentinel preservation:** Verify that conflicting metrics (`{None, 10}`) return `False`.
   - **Modality gating under `require_cert=True`:** Verify that pure SAT specs pass without `unsat_certificate`, and pure UNSAT specs pass without `sat_certificate`. Under single-trace mutual exclusivity (`step_precedence`, `critical_path_scheduling`, `weighted_exclusion`, `temporal_clause_logic`, `bipartite_vertex_cover`, `parallel_workflow_cover`, `binary_clause_logic`), test that certified models reject cross-modality contamination (SAT fields on UNSAT or UNSAT fields on SAT) and missing active-verdict certificates; in `pair_exclusion` catalogs (`annotated_n*.json`), solvable `tau > 0` entries retain paired Koenig `unsat_certificate` coexistence and the consensus verifier validates strictly against the active consensus verdict.

8. **In `test_certificate_coercion.py` (P7 [cert-coercion]):**
   - **Enum validation before boolean equivalence:** If the theory's verifier validates `sat_certificate` at the function boundary (e.g. `_validate_spec` or `verify()` reads `spec.get("sat_certificate")`), verify that unrecognized strings (e.g. `"UNKNOWN"`, `"INVALID"`) and lowercase typos (e.g. `"sat"`) raise `ValueError("invalid sat_certificate")` at the verifier boundary, preventing silent coercion to `False` via `spec.get("sat_certificate") == "SAT"`.
   - **Outcome contradiction:** Pass a valid SAT spec with `"sat_certificate": "UNSAT"` and verify that `verify()` returns `False`.
   *(Note: If a theory's `CertifiedSpec` stores `sat_certificate` but the verifier function never reads or dispatches on it, P7 [cert-coercion] does not apply to that verifier and no test is required).*

### 5.5 Cross-theory gap closure via parametrized test

When a guard is found missing in **one** existing theory (e.g. unhashable endpoint raises `TypeError` instead of `ValueError`), check whether the same class of failure could exist in any theory. If yes, write one parametrized test across all affected theories before fixing anything:

```python
@pytest.mark.parametrize("validate_fn,bad_spec", [
    (pair_exclusion_validate_spec, {"objects": ["A", "B"], "escort": "A", "capacity": 1,
                        "start": {"A": "L", "B": "L"}, "goal": {"A": "R", "B": "R"},
                        "predation": [[{}, "B"]]}),
    (step_precedence_validate_spec, {"entities": ["A", "B"], "dependencies": [[{}, "B"]]}),
    (critical_path_scheduling_verifier_validate_spec, {"entities": ["A", "B"], "durations": {"A": 1, "B": 1},
                                "deadline": 5, "dependencies": [[{}, "B"]]}),
    (critical_path_scheduling_solve_bf, {"entities": ["A", "B"], "durations": {"A": 1, "B": 1},
                            "deadline": 1, "dependencies": [[{}, "B"]]}),
])
def test_relation_unhashable_endpoint_raises_value_error(validate_fn, bad_spec):
    with pytest.raises(ValueError, match="hashable"):
        validate_fn(bad_spec)
```

The companion test for entity container hashability (`set(entities)` unguarded) follows the same structure:

```python
@pytest.mark.parametrize("validate_fn,bad_spec", [
    (pair_exclusion_validate_spec, {"objects": [["A", "B"], "C"], "escort": "C", "capacity": 1,
                        "start": {"C": "L"}, "goal": {"C": "R"}, "predation": []}),
    (step_precedence_prefilter, {"entities": [["A", "B"], "C"], "dependencies": []}),
    (critical_path_scheduling_verifier_validate_spec, {"entities": [["A", "B"], "C"],
                                  "durations": {"C": 1}, "deadline": 1, "dependencies": []}),
    (critical_path_scheduling_solve_bf, {"entities": [["A", "B"], "C"],
                            "durations": {"C": 1}, "deadline": 1}),
])
def test_entity_container_unhashable_raises_value_error(validate_fn, bad_spec):
    with pytest.raises(ValueError, match="hashable"):
        validate_fn(bad_spec)
```

Note: `step_precedence` uses `prefilter` (not `verifier._validate_spec`) because `set(entities)` is first encountered on the prefilter path for that theory. `critical_path_scheduling` enrolls both `verifier._validate_spec` and `solver_bf` because each builds `entity_set` independently at its own boundary.

**Why `(validate_fn, bad_spec)` pairs, not `theory_name`:** Theory spec shapes differ (`pair_exclusion` needs `objects/escort/capacity`, `critical_path_scheduling` needs `entities/durations/deadline`). A `theory_name` dispatch requires per-theory branching inside the test body. Passing the function and spec together keeps each variant self-contained.

**Discipline:** Run each test before applying its fix. It must fail for the deficient theory and pass for theories that already have the guard - this confirms the test exercises the actual gap. Only then apply the fix.

Once each fix is in, its parametrized test acts as permanent CI enforcement: any future theory missing that guard will fail at onboarding time.

---

### 5.6 Direct internal function imports

Adversarial tests may import internal functions (prefixed `_`) from verifier modules. This is **only acceptable in adversarial tests** and for one specific reason: testing a cert checker in isolation, without running the full solver, keeps the adversarial suite fast and its failures precisely localized.

The rule: import an internal function in an adversarial test only when:
- The function implements a certificate check (not business logic or solver state).
- There is no public API that exercises the function in isolation without running the solver.

Standard theory tests must not import internal functions - they test at the public interface boundary.

---

## 6. Cross-reference

* **Audit Criteria Invariants:**
  * R4 `[internal-invariants]` -> `tests/adversarial/test_topological_soundness.py`; §3.1 (decomposed validator helpers and dispatcher testing); `tests/meta/test_theory_doc_contracts.py` (dynamic parametrization non-emptiness: `test_discovery_is_non_empty()`)
  * R5 `[variable-scope]` (instance cache isolation) -> `tests/orchestration/test_threshold_protocol.py` (sequential instance reuse: SAT -> structural UNSAT -> `target_threshold()` raises `pytest.raises(ValueError, match=r"solve\(\)")`).
  * R6 `[error-handling]` -> `tests/adversarial/test_presentation_safety.py`
  * R7 `[boundary-validation]` -> `tests/adversarial/test_relational_integrity.py`; §5.4 item 3 (undirected relation canonicalization tests)
  * P4 `[spec-contract-layering]` -> `tests/theories/pair_exclusion/test_prefilter.py` (subset contract: accepts spec without `capacity`/`start`/`goal`); `tests/theories/pair_exclusion/test_solver.py` (full contract: rejects spec missing `capacity`). Scoped to `pair_exclusion` - see `code_audit_criteria.md` P4 [`spec-contract-layering`] for theory scope qualification.
  * P5 `[candidate-contract]` -> `tests/adversarial/test_candidate_contract.py`
  * P6 `[solver-consensus]` & R10 `[multistate-propagation]` (solver consensus) -> `tests/adversarial/test_solver_consensus.py`
  * P6.6 `[solver-consensus]` (cross-solver boundary domain parity) -> `tests/theories/{theory}/test_solver_{engine}.py` (pairwise boundary rejection parity between primary and secondary engines).
  * R10 `[multistate-propagation]` (tiered dispatcher sentinel propagation) -> `tests/theories/pair_exclusion/test_generator.py`
  * P7 `[cert-coercion]` -> `tests/adversarial/test_certificate_coercion.py`
  * P8 `[prose-cert-loop]` -> `tests/adversarial/test_prose_cert_loop.py` (P8.3) and `tests/prose/` (P8.1, P8.2, P8.4, P8.5)
* **Refactoring Safety:** §2.4 (refactoring safety gate protocol - pre-refactor: branch coverage verification, halt-on-gap rule, string assertion audit; post-refactor: C901 score check, F841 dead variable check, AST structural invariants).
* **Cross-theory contract guards:** `tests/meta/test_spec_model_contracts.py` - parametrized `return self` / `model_validate` non-`None` guard for all registered spec, certificate, and `*UnitResult` model classes across theories.
* **Structural AST invariants:** `tests/meta/test_code_invariants.py` - AST-based enforcement for R1 [control-flow] (dead `else:` after unconditional `return`/`raise`), R4 [internal-invariants] (banning `@model_validator`/`@field_validator` on extracted `_check_*` helpers; banning bare `assert` in validation logic; banning `return self` in extracted `_check_*(self) -> None:` helpers - `-> None` annotation is the dispatcher/helper discriminator), and R7 [boundary-validation] (dead `isinstance(..., bool)` in `mode="after"` validators and extracted helpers); canary fixtures for all five checks.
* **Architectural Blueprint:** `docs/guides/verifier_patterns_guide.md` (Pattern 1/2/3 contracts enforced by §5).
* **Model Validation:** `docs/guides/spec_model_guide.md` §2.
* **Theory scaffolding sequence:** `docs/guides/theory_implementation_guide.md` §Step 2-5.
