# Theory Implementation Guide

How to implement a new theory in the cspgen pipeline, what to test, and how to verify it works end-to-end. Uses `pair_exclusion` as the reference implementation throughout.

See [Architecture](../architecture.md) for pipeline design and spec/interface contracts.

---

## What a theory is

A theory defines one family of constraint-satisfaction puzzles: what a valid state looks like, how to solve a puzzle (e.g., find `L_min` and `N_paths` in `pair_exclusion`, or a minimum cover, schedule, or truth assignment in other theories), and what makes the UNSAT twin structurally UNSAT. The framework (`verifiers/gates.py`) is theory-agnostic - it calls your theory through the `TheoryBase` interface.

---

## Step 1 - File structure

Create a subdirectory under `theories/`, `generators/`, and `tests/theories/`:

```
theories/
  your_theory/
    __init__.py
    prefilter.py
    solver.py
    solver_{nx,asp,graphlib,z3,bf}.py  # optional: independent engines for Pattern 1 cross-checking
    valid_state.py                    # valid_state() + pure-Python validate_semantics()
    replay_validator.py               # Pattern 3 online replay validator
    spec_models.py                    # Pydantic authoring, certified, semantics & *UnitResult models; generates JSON schema
    verifier.py                       # Pattern 1 multi-solver consensus verifier; called by tools/verify_puzzle.py
    certifying_verifier.py            # optional (6/8 theories): Pattern 2 O(|V|+|E|) standalone certifying verifier

generators/
  your_theory/
    __init__.py
    backward_synthesizer.py

tests/
  theories/
    your_theory/
      __init__.py
      conftest.py           # shared fixtures for this theory
      test_valid_state.py
      test_solver.py
      test_replay_validator.py
      test_prefilter.py
      test_generator.py
      test_gate_chain.py
      test_spec_models.py   # validates authoring invariants + synthesizer output + catalog entries

schemas/
  your_theory/
    your_theory_spec.json          # authoring spec schema (generated)
    certified_puzzle_spec.json     # certified spec schema (generated)

specs/
  your_theory/              # certified specs archive

docs/
  theories/
    your_theory.md        # theory reference doc (math model, theorems, Port naming block)
```

**Class discovery contract.** `verifiers/gates.py` loads your theory dynamically: it imports `theories.your_theory.solver` and scans for subclasses of `TheoryBase`. There must be **exactly one** such subclass defined in that module. Zero raises `ImportError`; more than one also raises `ImportError` (no tie-breaking). Do not re-export or import other `TheoryBase` subclasses at module level in `solver.py`.

**Sibling module convention.** The file structure above matches the pair_exclusion reference implementation, which delegates `valid_state`, `prefilter`, and `replay_validator` to sibling modules and imports them into `solver.py`. This is organisational convention, not a framework requirement. A new theory can be implemented entirely in `solver.py` if preferred. The framework only looks for the `TheoryBase` subclass - it does not inspect the other files.

**Spec contract.** Every spec dict passed to `run_gates` must carry `'theory': 'your_theory'` as a framework-level key. This is how `load_theory()` (in `theories/base.py`) and the initial `'theory'` check know which module to load. All other required keys are theory-defined and checked via `solve_required_fields()` (§2i).

**Wider repo wiring.** Step 1 covers solver/verifier scaffolding only. Full Core Suite integration also wires `theories/registry.py`, `theories/interlock_registry.py`, `theories/macro_dag_certified.py`, `theories/dedup.py`, `theories/unsat_grading.py`, `verifiers/rlvr_reward.py`, `prose/`, `cspgen/_manifest.py`, and `scripts/`. See [Pipeline Architecture](../architecture.md#adding-a-new-core-suite-theory) and [CLI Architecture](../cli_architecture.md#adding-a-new-theory----cli-wiring-checklist).

---

**Which verifier pattern?** Before implementing `solve()`, consult the [Verifier Guide Decision Matrix](verifier_patterns_guide.md#decision-matrix-which-patterns-does-a-theory-need) to determine whether your theory needs Pattern 1 (multi-solver consensus, where every solver independently proves SAT/UNSAT) or Pattern 2 (external candidate grader, where an external source provides candidates and the verifier grades them). The pattern determines the structure of `verifier.py` and what P6 [`solver-consensus`] compliance looks like for your theory.

## Step 2 - Implement `TheoryBase`

Your `solver.py` must subclass `TheoryBase` from `theories/base.py` and implement its ten core interface methods (plus the Gate 4 [`nontriviality-cliff`] cliff interface for scalar-bounded theories and `_require_unit_deficit` for structural twins). Seven require an override in the solver pipeline; three have defaults (plus opt-in cliff defaults) and must be reviewed. Implement them in this order - each one gates the next.

**Solver pipeline vs. prose pipeline.** The ten methods below are the solver pipeline - called by `run_gates`, gate tests, and the catalog builder. `TheoryBase` also declares prose/equivalence methods (`equivalence_check`, `extractor_schema`, `diagnose`, and the legacy `format_template_vars` stub) for the prose pipeline; live deterministic prose rendering uses `prose/renderers/<theory>.py` (registered in `prose/renderers/__init__.py`). These raise `NotImplementedError` by default and are never called by `run_gates` or the solver tests. Implement `equivalence_check` (see §2k) when adding extraction equivalence tests or building the prose pipeline; leave the remaining prompt/extractor methods unimplemented until prose work begins.

### 2a. `valid_state(spec, state) -> bool`

The cheapest check. Returns True iff `state` satisfies the theory's structural constraints (no solver needed). Used internally by `validate_boundary_conditions` (§2g below) to check `spec['start']` and `spec['goal']`. Not called directly by the gate pipeline.

**pair_exclusion:** no predated pair `(a, b)` are both on the bank where the escort is absent.

```python
def valid_state(self, spec, state):
    escort_bank = state[spec['escort']]
    for a, b in spec['predation']:
        if state[a] != escort_bank and state[b] != escort_bank:
            if state[a] == state[b]:
                return False
    return True
```

**Test first:** write `test_valid_state.py` with safe and unsafe state configurations before touching the solver.

---

### 2b. `solve(spec) -> SolveResult`

The core solver. Must return:

- `sat=True`, populated `model`, and `formal_record` on SAT.
- `sat=False`, `model=None`, and a populated `formal_record` on UNSAT. UNSAT must be mathematically certified (exhaustive BFS, Z3 UNSAT core, or structural proof) - a search-bound exhaustion that does not constitute proof must `raise RuntimeError`.

**P2 [`z3-tristate`] - SMT tri-state.** Z3 returns one of three outcomes: `sat`, `unsat`, or `unknown` (timeout, resource limit). When Z3 returns `z3.unknown`, your solver must `raise RuntimeError` - never map `unknown` to `sat=False`. An `unknown` outcome means the solver could not determine satisfiability; treating it as UNSAT silently certifies an unproven claim. Check the return value explicitly:

```python
result = solver.check()
if result == z3.sat:
    ...
elif result == z3.unsat:
    ...
else:  # z3.unknown
    raise RuntimeError(f"Z3 returned unknown: {solver.reason_unknown()}")
```

**`model` structure.** `model` is a theory-defined dict encoding the solution. The framework only checks `model is not None` - the content is yours. `validate_witness` (§2e) receives the same dict and replays it, so whatever you put in `model` must be enough to reconstruct every step. For `pair_exclusion`: `{0: {obj: bank, ...}, 1: {...}, ...}` (step-indexed bank maps). For `step_precedence`: `{"Order": ["step_1", "step_2", ...]}`.

**`formal_record` structure.** A plain dict of whatever diagnostic fields your theory produces (e.g. `L_min`, `N_paths`, `N_ord`, `longest_path_hops`, `critical_path_length`, `cut_weight`, `true_count`, UNSAT certificates). The framework does not inspect `formal_record` - it is validated by `*UnitResult` / `CertifiedYourTheorySpec` (Step 5) and consumed by MacroDAG / catalog builders, not by `run_gates`.

**pair_exclusion:** Z3 incremental BMC finds L_min; BFS cross-checks L_min and counts N_paths exactly.

**Regression pin before anything else:** the first spec you write under `specs/your_theory/` should be a known puzzle with a verified answer. For pair_exclusion this is Wolf-Goat-Cabbage (tau=1, L_min=7, N_paths=2). Run your solver against it manually before writing any test.

```python
# Quick smoke test from the repository root
python3 - <<'EOF'
from theories.your_theory.solver import YourTheory  # replace YourTheory with your actual subclass name
theory = YourTheory()
spec = { ... }  # your regression pin
result = theory.solve(spec)
print(result.sat, result.formal_record)
EOF
```

**Test:** `test_solver.py` - verify key formal_record fields on the regression pin (e.g. `tau`, `L_min`, `N_paths` for `pair_exclusion`; `N_ord`, `longest_path_hops`, `Order` for `step_precedence`); verify the UNSAT twin from `make_twin()` solves UNSAT with a valid structural certificate.

---

### 2c. `make_twin(spec, *, deficit: int | float = 1) -> dict`

Returns the UNSAT twin - a minimal tightening mutation that makes the puzzle unsolvable. Default `deficit=1` preserves Benchmark/Eval behavior (`tau(G) - 1`, `alpha(G) - 1`, `deadline = cp_min - 1`, or adding one back-edge that closes a cycle for `step_precedence`). Scalar-bounded theories (`has_scalar_bound()` returns `True`) support positive non-unit `deficit` values for controlled-deficit training twins; structural theories (`has_scalar_bound()` returns `False`) call `self._require_unit_deficit(deficit)`, which raises `ValueError` for invalid/non-positive/`bool`/non-finite inputs and `NotImplementedError` for any positive `deficit != 1`. Raises `ValueError` if no valid mutation exists (e.g. empty predation graph for `pair_exclusion`, no edges in `step_precedence`, or an overshooting deficit that drives capacity negative or leaves no unsatisfiable integer margin).

---

### 2d. `make_unconstrained(spec) -> dict`

Returns a copy with the scalar bound relaxed to a non-binding value (e.g. capacity = len(spec['objects']), path budget = |E|). Gate 3 [`bound-sole-cause`] uses this to confirm that UNSAT is caused by the scalar bound alone, not structural unreachability. For pair_exclusion: `capacity = len(spec['objects'])`.

Only called when `has_scalar_bound()` returns `True` (§2h). Theories that return `False` from `has_scalar_bound()` never have this method called by `run_gates` - Gate 3 [`bound-sole-cause`] short-circuits before reaching it.

---

### 2e. `validate_witness(spec, model) -> bool`

Pure Python (no solver), O(N) in move sequence length. Replays the solver's SAT model against all puzzle rules: start/goal states, constraint satisfaction at every step, escort crossing, cargo eligibility, capacity. `model` is exactly the dict `solve()` returned. Called between Gates 2 and 3. If it returns False on a witness the solver called SAT, that is a solver error -- hard-fail, do not certify.

**Test:** `test_replay_validator.py` - verify it accepts a genuine solver witness; verify it rejects tampered witnesses (teleport, wrong start state, capacity violation, constraint violation mid-path).

---

### 2f. `prefilter(spec) -> bool`

Polynomial check on the candidate spec - returns False to reject before any solver call. A theory with no polynomial invariant returns True unconditionally.

**General rule:** always look for a polynomial pre-filter first. If one exists (as tau(G) does for pair_exclusion), use it to filter before running the solver. If not, the solver fills that role - return True unconditionally and let the solver reject. The methodology does not require every theory to have a polynomial equivalent; it only asks whether one exists before assuming the solver is the only path. Finding a polynomial pre-filter where none was expected is a research result in itself.

**pair_exclusion:** checks bipartiteness (O(V+E)), computes tau(G) via Koenig's theorem, rejects if `tau(G) != spec['target_tau']`. Also rejects pure K_1,k stars at tau=1 (proved UNSAT by Alcuin bound).

If your theory has a structural invariant that is cheaper than the solver, implement it here. If not, skip it (return True) and rely on the solver to reject.

**Test:** `test_prefilter.py` - verify it accepts valid candidates and rejects the invariant-violating cases.

---

### 2g. `validate_boundary_conditions(spec) -> None`

**Base default: no-op.** Override in every Core Suite theory to enforce deeper spec schema validation at Pre-gate (and explicit start/goal state checks for state-transition theories).

Called by `run_gates` at the pre-gate, before any solver runs. Raises `TheoryBoundaryError` if domain boundary states are invalid; `run_gates` catches this and returns `GateResult(gate=0)` with the error message as the signal. A `TheoryBoundaryError` is a generator-fixable re-propose case - it does not indicate a pipeline error.

For theories without explicit `start`/`goal` states (structural and constraint/schedule theories), override `validate_boundary_conditions` to invoke the theory's spec schema validator and wrap `(KeyError, TypeError, ValueError)` as `SpecContractError` so malformed specs hard-abort at Pre-gate before Gates 1-4 or witness replay run.

**pair_exclusion pattern (explicit states + schema check):** delegate to `valid_state` for start and goal. `valid_state` internally calls `_require_spec`, which performs deeper schema checks (capacity type, escort membership, start/goal key-set consistency against objects) that the top-level key-presence check does not cover. Errors from `_require_spec` are schema violations - re-raise as `SpecContractError` so they hard-abort the pipeline rather than masking as a soft gate=0 re-propose signal:

```python
def validate_boundary_conditions(self, spec):
    from theories.base import SpecContractError, TheoryBoundaryError
    try:
        if not self.valid_state(spec, spec['start']):
            raise TheoryBoundaryError("start state violates constraints")
        if not self.valid_state(spec, spec['goal']):
            raise TheoryBoundaryError("goal state violates constraints")
    except TheoryBoundaryError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise SpecContractError(f"spec structure invalid at boundary check: {exc}") from exc
```

**Test:** `test_boundary_conditions.py` / `tests/verifiers/test_gates_boundary.py` - verify that a valid spec raises nothing, that malformed specs raise `SpecContractError`, and (for state-transition theories) that an invalid start and an invalid goal each raise `TheoryBoundaryError`.

---

### 2h. `has_scalar_bound() -> bool`

**Default: `True`.** Override to `False` for structural theories.

Controls whether `run_gates` runs Gate 3 [`bound-sole-cause`] and optional Gate 4 [`nontriviality-cliff`]. When `False`, Gate 3 [`bound-sole-cause`] is skipped entirely (`make_unconstrained` is never called) and opt-in Gate 4 [`nontriviality-cliff`] (`check_nontriviality=True`) is also skipped automatically. Use `False` for theories where UNSAT is a structural property (e.g. a directed cycle in a DAG, unsatisfiable 2-SAT clauses) rather than a scalar-bound violation - there is no scalar to relax.

```python
# step_precedence: solvability = acyclicity; no scalar bound to relax
def has_scalar_bound(self) -> bool:
    return False
```

**Illustrative future-theory note (not implemented in `theories/`).** For a scalar-bounded edge-cut budget theory with upper threshold $K$, return `True` and implement `make_unconstrained` to relax $K$ (`K = |E|`) so Gate 3 [`bound-sole-cause`] still asks whether UNSAT is caused by the $K$-constraint alone.

---

### 2i. `solve_required_fields() -> frozenset` and `required_fields() -> frozenset`

**Always implement both in the solver pipeline.** `required_fields()` is the canonical MacroDAG in-port declaration - implement it with the frozenset of keys your theory needs in the spec. `solve_required_fields()` defaults to `required_fields()` in `TheoryBase`; leave the delegation in place unless the solve contract differs from the equivalence-gate contract (e.g. the solver needs a field the prose pipeline does not).

`run_gates` calls `solve_required_fields()` (after confirming `'theory'` is present) to check that the spec carries all required fields before any method is called. Raises `SpecContractError` if any are missing - hard abort.

`tests/meta/test_theory_doc_contracts.py` calls `required_fields()` directly and asserts it matches the In-ports block in `docs/theories/your_theory.md`. Leaving `required_fields()` unimplemented when the theory doc exists causes this test to fail.

```python
def required_fields(self) -> frozenset:
    return frozenset({'your', 'required', 'fields'})
```

If the solve and equivalence contracts differ, override `solve_required_fields()` explicitly as well:

```python
def solve_required_fields(self) -> frozenset:
    return frozenset({'your', 'required', 'fields'})
```

**Exception protocol.** `SpecContractError(ValueError)` is for structural schema violations (missing required keys, wrong type) - hard abort, the pipeline cannot proceed. `TheoryBoundaryError(ValueError)` is for domain boundary violations (valid schema, but start/goal states are illegal) - soft failure, the generator should re-propose. Both are `ValueError` subclasses but represent different error classes; catch them separately.

---

### 2j. `out_port_keys() -> frozenset`

**Always override this in the solver pipeline.** Return the frozenset of UpperSnakeCase port names this theory emits in `formal_record` (e.g. `CriticalPathTheory.out_port_keys()` returns `frozenset({"Critical_path_length", "Critical_path", "Order"})`).

`tests/meta/test_theory_doc_contracts.py` asserts `out_port_keys()` matches the Out-ports block in `docs/theories/your_theory.md`. Implement this alongside `required_fields()` - the two form the MacroDAG port contract for your theory.

```python
def out_port_keys(self) -> frozenset:
    return frozenset({'YourOutPort1', 'YourOutPort2'})
```

---

### 2k. `equivalence_check(spec_orig, spec_extr) -> bool | None` (prose & extraction gate)

Compares an original authoring spec against an extracted spec for semantic equivalence without running the primary solver:

* **P5 [`candidate-contract`] ingress guard (`_spec_valid`):** Validate both `spec_orig` and `spec_extr` with a non-raising `_spec_valid(spec) -> bool` helper before comparing fields or building graphs. Malformed dicts, missing keys, `bool`-as-`int` scalars, unhashable elements, or domain violations (e.g. non-bipartite or cyclic inputs where disallowed) must return `False` cleanly rather than raising `KeyError`, `TypeError`, or `ValueError`.
* **Tri-state return (`bool | None`, R10 [`multistate-propagation`]):** `TheoryBase.equivalence_check` returns `bool | None`. Return `True` when equivalent, `False` when non-equivalent or invalid, and `None` when equivalence is **undecidable/intractable** (for example, `binary_clause_logic` when `n > 7` with non-canonical proposition names where $n!$ bijection search is infeasible). Callers must inspect identity (`result is True`, `result is None`), never Python truthiness.

```python
def _spec_valid(spec: object) -> bool:
    try:
        if not isinstance(spec, dict):
            return False
        _validate_spec_schema(spec)  # key presence, types, bool exclusion, graph preconditions
        return True
    except (KeyError, TypeError, ValueError):
        return False


def equivalence_check(spec_orig: dict, spec_extr: dict) -> bool | None:
    if not _spec_valid(spec_orig) or not _spec_valid(spec_extr):
        return False
    if intractably_non_canonical(spec_orig, spec_extr):
        return None  # undecidable (distinct from False)
    return canonical_or_bijection_equal(spec_orig, spec_extr)
```

### 2l. `ThresholdProtocol` and cliff bounds (`target_threshold`, `scalar_bound`, `trivial_sat_bound`, `trivial_unsat_bound`)

**Defined for scalar-bounded theories (`has_scalar_bound() == True`).** Enables `MacroDAG.backward_bounds()` / `backward_targets()` and opt-in Gate 4 [`nontriviality-cliff`] non-triviality checks in `verifiers/gates.py` and `tools/verify_puzzle.py --check-nontriviality` without branching on theory-specific field names:

- `target_threshold(in_port) -> int | float`: returns the cached structural threshold for the theory's scalar in-port (set during `solve()`, including on metric UNSAT). Raise `NotImplementedError` for any other `in_port`, raise `ValueError` if called before `solve()`, and clear any prior cached value on structural failure (e.g., cycles or non-bipartite graphs) so reused solver instances never leak stale thresholds. See the per-theory table in [MacroDAG Guide](macro_dag_guide.md#step-5---backward-targets-generator-calibration).
- `scalar_bound(spec) -> int | float`: returns the active scalar budget/bound carried by `spec` (e.g. `capacity`, `deadline`, `budget`, `workers`, `k`).
- `trivial_sat_bound(spec) -> int | float`: returns the tightest trivial SAT upper cliff $U_{\mathrm{triv}}(G)$ above/at which `spec` becomes trivially SAT (`scalar_bound(spec) < U_triv(G)` fails Gate 4a [`sat-upper-cliff`] when violated).
- `trivial_unsat_bound(spec) -> int | float`: returns the tightest trivial UNSAT lower cliff $L_{\mathrm{triv}}(G)$ below which an UNSAT twin becomes trivially UNSAT (`scalar_bound(twin_spec) >= L_triv(twin_spec)` fails Gate 4b [`unsat-lower-cliff`] when `twin_spec` is provided and violated).

Structural theories leave the `TheoryBase` defaults (raising `NotImplementedError`).

---

## Step 2.5 - Verifier consensus and registry binding

After `solver.py` is working, create `verifier.py` and bind your theory in `theories/registry.py`. These two steps connect your theory to `tools/verify_puzzle.py` and the adversarial suite.

**`verifier.py`.** Implements `verify(spec: dict, name: str = "spec", require_cert: bool = False) -> bool` that runs multiple independent solvers on a raw spec dict and checks they agree (P6 [`solver-consensus`]). Both certificate-gated (`require_cert=True` via `partial`) and pure-consensus (`require_cert=False` default) modes are supported across all 8 theories:

1. Run each solver independently (NetworkX, BFS, Z3, Clingo/ASP, `graphlib`, or BF - whichever engines your theory has).
2. Collect the conclusive verdicts (non-`None` booleans, non-`unknown` Z3 results, non-`None` `solve_bf` results within `BF_CAP`).
3. If `conclusive_sats` is empty, raise `RuntimeError("All verification engines inconclusive")`.
4. If the conclusive verdicts disagree, log and return `False`.
5. If they agree, evaluate stored certificate checks (returning `False` on invalid certificates, or `None`/`SKIPPED` when absent with `require_cert=False` and `False`/`FAIL` when absent with `require_cert=True`).

See the [Verifier Guide](verifier_patterns_guide.md) for the full consensus protocol and the P2 [`z3-tristate`] requirement (Z3 `unknown` must be excluded from `conclusive_sats`, not silently mapped to `False`).

**`certifying_verifier.py` (optional — implemented by 6/8 theories).** A single-pass standalone Pattern 2 verifier used by the catalog builder and external grading harnesses when compact polynomial certificates exist (`bipartite_vertex_cover`, `parallel_workflow_cover`, `weighted_exclusion`, `critical_path_scheduling`, `binary_clause_logic`, `temporal_clause_logic`; omitted in `pair_exclusion` and `step_precedence`). It exposes `verify_candidate(spec: dict) -> tuple[bool, str]` (returning `(True, "")` or `(False, reason)`) and validates pre-certified spec dicts in $O(\lvert V \rvert + \lvert E \rvert)$ without calling any solver. **Do NOT import `spec_models` or `pydantic`** (or `solver.py`): implement inline checks in pure Python (plus lightweight graph helpers such as NetworkX SCCs where required by the theory). Must satisfy P5 [`candidate-contract`] (never raises on missing keys, wrong types, bool-as-int, or unhashable inputs) and Ruff `C901 <= 18`. See [Verifier Patterns Guide](verifier_patterns_guide.md#pattern-2-linear-certifying-verification-certifying_verifierpy).

**Registry binding.** Bind your `verifier.py::verify` callable in `theories/registry.py` (`THEORY_REGISTRY` maps theory name -> verifier callable, not solver class):

```python
# theories/registry.py
THEORY_REGISTRY = {
    "pair_exclusion": _pair_exclusion_verify,
    "step_precedence": partial(_step_precedence_verify, require_cert=True),
    "critical_path_scheduling": partial(_critical_path_scheduling_verify, require_cert=True),
    ...
    "your_theory": partial(_your_theory_verify, require_cert=True),  # add this line
}
```

`tools/verify_puzzle.py` reads the `'theory'` (or `'format': 'macro_dag'`) field from each JSON file and dispatches to `THEORY_REGISTRY[theory](spec, name=path.name)`. Without the registry entry, `tools/verify_puzzle.py <spec.json>` prints an unknown-theory error.

**Test.** Run `python3 tools/verify_puzzle.py specs/your_theory/<spec.json>` against your regression pin spec. Expected output: `[PASS]` with solver agreement printed. This is also Step 6.

---

## Step 3 - Gate chain test

Write `test_gate_chain.py` in `tests/theories/your_theory/`. It exercises the gate framework (`verifiers/gates.py`) via your theory as the concrete specimen. Minimum coverage: one full-chain pass (SAT twin SAT, UNSAT twin UNSAT, gates pass), plus one test per gate failure mode (and opt-in Gate 4 [`nontriviality-cliff`] `check_nontriviality=True` with `twin_spec` for scalar-bounded theories).

```python
from theories.your_theory.solver import YourTheory  # replace YourTheory with your actual subclass name
from verifiers.gates import run_gates

_THEORY = YourTheory()

def test_full_gate_chain(regression_spec):  # regression_spec fixture defined in conftest.py
    result_sat   = _THEORY.solve(regression_spec)
    result_unsat = _THEORY.solve(_THEORY.make_twin(regression_spec))
    assert result_sat.sat
    assert not result_unsat.sat
    assert run_gates(
        regression_spec,
        result_sat,
        result_unsat,
        check_nontriviality=True,
        twin_spec=_THEORY.make_twin(regression_spec),
    ).passed

def test_gate1_sat_twin_unsat(regression_spec):
    result_unsat = _THEORY.solve(_THEORY.make_twin(regression_spec))
    gate = run_gates(regression_spec, result_unsat, result_unsat)
    assert not gate.passed and gate.gate == 1

def test_gate2_unsat_twin_sat(regression_spec):
    result_sat = _THEORY.solve(regression_spec)
    gate = run_gates(regression_spec, result_sat, result_sat)
    assert not gate.passed and gate.gate == 2
```

---

## Step 4 - Generator

`generators/your_theory/backward_synthesizer.py` implements the proposal loop: sample a candidate spec, call `prefilter`, set the SAT bound (`threshold + slack`), construct the UNSAT twin (`make_twin(..., deficit=deficit)`), run gates (with optional `check_nontriviality=True`), and certify the first candidate that passes within budget.

The `pair_exclusion` generator is the reference: it samples random bipartite predation graphs, pre-filters by `tau(G)`, solves at `cap = tau + slack` (default `slack = 0` for Benchmark/Eval parity), builds the UNSAT twin at `deficit` (default `deficit = 1`), runs Gates 1-3 (plus optional Gate 4 [`nontriviality-cliff`]), and certifies. Scalar-bounded generators expose `slack`, `deficit`, and `check_nontriviality` so training sets can widen the margin smoothly without changing Benchmark/Eval defaults.

**What is theory-specific here:**

- The sampling strategy (what makes a valid candidate for your theory)
- The structural target (the equivalent of tau for your theory)
- The prefilter check (your `prefilter` method)

**What is shared:**

- The budget loop pattern
- The gate call (`run_gates`)
- The certification step (strip target fields, append formal record)

**Test:** `test_generator.py` - verify round-trip certification (output has correct tau, L_min, N_paths, sat_certificate, unsat_certificate); verify infeasible targets return None within budget.

**Named entity specs (step_precedence pattern).** The default synthesizer uses generic names (`step_0..n`). If the theory's prose wrapper templates inject entity names verbatim (as step_precedence L0 does), generic names produce unreadable prose. The step_precedence synthesizer adds an optional `--vocab DOMAIN` flag: after certification it applies `_apply_vocab()`, which does a topological-sort-ordered name substitution from a domain vocabulary file in `prose/prompts/<theory>/vocab/` (e.g. `prose/prompts/step_precedence/vocab`). The mathematical graph is unchanged - only the presentation layer is updated. Add a `prose/prompts/<theory>/vocab/` directory and follow the same pattern if your theory has the same requirement.

---

## Step 5 - Spec models and JSON schema

`theories/your_theory/spec_models.py` defines three primary Pydantic v2 models (plus a `*Semantics` sub-model) that validate the pipeline's input, output, and MacroDAG boundaries.

**Three primary models (plus `*Semantics`):**

| Model | Fields | Role |
| --- | --- | --- |
| `YourTheorySpec` | `theory`, spec-specific authoring fields, optional `semantics` | Authoring input - what humans and upstream generators write |
| `CertifiedYourTheorySpec` | inherits + adds `sat` and solver output fields (`extra="forbid"`) | Pipeline output - what `backward_synthesizer.py` and the catalog builder write |
| `YourTheoryUnitResult` | bare `SolveResult.formal_record` fields (`extra="forbid"`) | MacroDAG unit validation in `theories/macro_dag_certified.py` (except `critical_path_scheduling`, which uses `_MERGED_MODELS`) |

**Authoring validator** (`model_validator(mode="after")`): check uniqueness constraints and referential integrity (e.g. entity names unique, dependency references in-bounds). These are the errors an author or LLM can introduce.

**Certified validator**: cross-check that the enriched fields are internally consistent (e.g. `Order` covers exactly the entity set, `N_ord` is a valid int or cap string, `longest_path_hops` matches dependency baseline, cycle edges reference known entities). These are errors the pipeline can introduce.

**`model_config = ConfigDict(extra="allow")`** on the authoring model: the certified model inherits and adds fields, so extra fields must pass through without error.

**`__main__` block**: generates JSON schemas via `model_json_schema()`, written to `schemas/your_theory/`. Run after finalising the models:

```bash
python3 -m theories.your_theory.spec_models input --write
python3 -m theories.your_theory.spec_models certified --write
```

**Where to call validation in the pipeline:** at the end of `backward_synthesizer.py` / `build_annotated_catalog.py` (e.g. in newer theories' `build_annotated_catalog.py` / `backward_synthesizer.py`), call `CertifiedYourTheorySpec.model_validate(certified)` before returning (and in `test_spec_models.py` across all catalog and generated JSONs). A validation error here is a pipeline bug, not a bad input.

**`test_spec_models.py`** covers three groups:

1. Inline authoring specs - accept valid inputs; reject duplicates, ghost references, self-links
2. All files under `generated/your_theory/` - parametrized; each must pass `CertifiedYourTheorySpec.model_validate`
3. All catalog entries - parametrized; same validation

For the full test suite conventions - fixture location strategy (JSON vs. inline), regression pin assertions and update discipline, gate isolation via `monkeypatch`, the tamper lambda pattern for `replay_validator`, and the adversarial invariant-class suite - see [Test Suite Guide](test_suite_guide.md).

---

## Step 6 - End-to-end verification checklist

Run these in order. Each one gates the next.

| Step | Command | Expected |
| --- | --- | --- |
| Regression pin smoke test | `python3 -c "..."` (manual) | Correct formal_record values |
| Unit tests | `pytest tests/theories/your_theory/ -v` | All pass |
| Gate chain | `pytest tests/theories/your_theory/test_gate_chain.py -v` | All pass |
| Doc port contracts | `pytest tests/meta/test_theory_doc_contracts.py -v` | Passes; `required_fields()` and `out_port_keys()` match `docs/theories/your_theory.md` |
| Spec models | `pytest tests/theories/your_theory/test_spec_models.py -v` | All pass |
| Schema generation | `python3 -m theories.your_theory.spec_models certified --write` | Schema written to `schemas/` |
| Static analysis (`ruff` + `mypy`) | `make check` | 0 Ruff lint errors (`C901 <= 18`), 0 Mypy errors |
| Meta-contract & hygiene suite | `pytest tests/meta/ -v` | All pass (`test_spec_model_contracts.py`, `test_code_invariants.py`, `test_unicode_hygiene.py`, `test_theory_doc_contracts.py`) |
| Full suite | `pytest` | All pass, count increases |
| Generator round-trip | `python3 -m generators.your_theory.backward_synthesizer` | Certified JSON printed and validates against `CertifiedYourTheorySpec` |
| Adversarial suite | `pytest tests/adversarial/ -v` | All pass (including cross-theory invariants) |
| Catalog verifier | `python3 tools/verify_puzzle.py specs/your_theory/<spec.json>` | `[PASS]`; requires registry binding (Step 2.5) |

---

## What NOT to put in the theory layer

- Gate logic - belongs in `verifiers/gates.py` (theory-agnostic)
- Proposal sampling - belongs in `generators/your_theory/`
- Spec format decisions - belongs in [Spec Model Guide](spec_model_guide.md)

The theory layer is: solve, validate, prefilter. Everything else is upstream (generator) or downstream (verifier).
