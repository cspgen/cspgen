# Verifier Patterns Guide

Design patterns for puzzle verifiers across all 8 Core Suite theories (`pair_exclusion`, `bipartite_vertex_cover`, `weighted_exclusion`, `step_precedence`, `critical_path_scheduling`, `parallel_workflow_cover`, `binary_clause_logic`, `temporal_clause_logic`).

While `spec_models.py` performs static certificate and schema validation via Pydantic (see [Spec Model Guide](spec_model_guide.md)), the verifiers in `theories/{theory}/` provide independent solver cross-validation, grading, and generator simulation across the puzzle lifecycle.

---

## The Verification Taxonomy

Four distinct validation mechanisms operate across the repository:

| Layer | File / Location | Pattern | Target Audience | When It Runs | Complexity | Target Failure Mode |
|---|---|---|---|---|---|---|
| **Spec Model** | `spec_models.py`<br>*(covered by [Spec Model Guide](spec_model_guide.md))* | Schema & Certificate Invariant Gate | Catalog Builder & CI | Deserialization / Ingress | $O(1) \dots O(\lvert V\rvert+\lvert E\rvert)$ | Malformed JSON, corrupted certificate fields, schema drift. |
| **Pattern 1** | `verifier.py` | Multi-Solver Consensus | Auditor / Batch CI | Offline Catalog Audit (`tools/verify_puzzle.py`, optional `--check-nontriviality` / `--allow-unpaired`) | NP / PSPACE (Re-solve) | False-UNSAT, solver timeouts, metric drift (`L_min`, `N_paths`), trivial Gate 4 [`nontriviality-cliff`] cliffs. |
| **Pattern 2** | `certifying_verifier.py` | Linear Certifying Verification | Grader / Benchmark Harness | External Candidate Submission | $O(\lvert V\rvert+\lvert E\rvert)$ (Pure Arithmetic) | Invalid candidate schedule/path/cover; grading latency. |
| **Pattern 3** | `replay_validator.py` | Solver Replay Validation | Generator Pipeline | Online Candidate Search (`verifiers/gates.py`) | $O(\text{steps})$ (Simulation) | Solver encoding bugs, missing frame axioms (False-SAT). |

---

## Decision Matrix: Which Patterns Does a Theory Need?

```
When authoring a new theory:
 ├-- Always implement Pattern 3 (`replay_validator.py`)
 │    └-- Required by `verifiers/gates.py` to prevent generator false-SAT.
 │
 ├-- Does the theory have compact polynomial/linear certificates for BOTH SAT and UNSAT?
 │    ├-- YES (DAG scheduling/covers, bipartite Min-Max/MFMC, 2-SAT SCC):
 │    │    ├-- Implement Pattern 1 with local certificate checks (`step_precedence`, etc.).
 │    │    └-- Implement Pattern 2 (`certifying_verifier.py`) when an external
 │    │         standalone grading contract is needed. In `step_precedence`,
 │    │         `replay_validator.py` already checks the topological `Order`
 │    │         artifact directly; the other 6 theories with compact UNSAT
 │    │         certificates implement `certifying_verifier.py`.
 │    │
 │    └-- NO (e.g. State-space reachability: general capacity > tau UNSAT has no compact local proof):
 │         └-- Implement Pattern 1 using 2-3 independent solver engines (`pair_exclusion`).
```

### Why the branches exist

The branch condition - compact polynomial/linear certificates for BOTH SAT and UNSAT - is determined by the complexity of the **UNSAT proof**, not the SAT proof. SAT proofs are nearly always compact: show a valid witness (an ordering, a schedule, a cover, a truth assignment, a move sequence) and a checker verifies it directly.

UNSAT proofs split across four structural classes:

- **DAG-structured theories** (`step_precedence` T2.1, `critical_path_scheduling` T2.2a, `parallel_workflow_cover` T2.2b): UNSAT has a compact local certificate. A single cycle proves a graph cannot be topologically ordered; a single path whose duration sum exceeds the deadline proves a schedule is infeasible; an antichain larger than `workers` proves a chain cover is infeasible. These are $O(|V|+|E|)$ (or $O(|V|+|E|)$ reachability) proofs - Pattern 2 is viable (and omitted only in `step_precedence` where `replay_validator.py` already grades the same `Order` artifact).
- **Bipartite Min-Max / Max-Flow Min-Cut theories** (`bipartite_vertex_cover` T1.1, `weighted_exclusion` T1.2b): UNSAT has a compact dual certificate. In T1.1, a Koenig matching of size $k+1$ proves $\tau(G) > k$ in $O(|E|)$. In T1.2b, a bipartition + cut partition $(S, T)$ + feasible flow dict $f^*$ with $|f^*| = \text{cap}(S, T) > W$ proves $\tau_w(G) > W$ by weak duality in $O(|V|+|E|)$. Pattern 2 (`verify_candidate`) is viable and implemented for both.
- **2-SAT SCC theories** (`binary_clause_logic` T3.1, `temporal_clause_logic` T3.2): UNSAT has a compact local certificate. A contradictory variable (or time-stamped variable $x(t)$) together with the maximal SCC containing both $x$ and $\neg x$ (closed under implication edges and contrapositive symmetry) proves UNSAT in linear graph size. Pattern 2 (`verify_candidate`) is viable and implemented for both.
- **State-space reachability theories** (`pair_exclusion` T1.2): Default UNSAT certification covers the Koenig $0 \le C < \tau$ regime with a compact `UnsatCertificate` matching of size $\tau$. Alcuin deadlocks at $C = \tau$ ($K_{1,k}$ stars at $\tau = 1$ or deadlocked $\tau \ge 2$ graphs) also admit polynomial-time Csorba–Hurkens–Woeginger §7.2 dual max-flow certificates (`alcuin_deadlock_certificate` / `verify_alcuin_deadlock_certificate` in `theories/pair_exclusion/prefilter.py`), available as an **opt-in** grading mode via `--alcuin-deadlock-cert` on `eval-pilot` and `alcuin_deadlock_cert=True` in `theories/unsat_grading.py` and `verifiers/rlvr_reward.py` (default grading leaves $C = \tau$ Alcuin UNSAT as `out_of_scope` for backward compatibility). Because full reachability certification (`L_min`, `N_paths`, and general `capacity > tau` instances) still has no standalone Pattern 2 grader, Pattern 1 carries full verification using 3 independent solver engines (Z3+BFS, NetworkX, Clingo/ASP).

**Two failure modes when copying a neighbor's files instead of consulting the matrix:**

1. **Copy `pair_exclusion` for a compact-UNSAT theory:** Runs heavy solvers without building a fast polynomial grading checker (`certifying_verifier.py`).
2. **Copy `step_precedence` for a reachability theory:** Attempts to invent a compact certificate for a problem that doesn't have one, producing pseudo-proofs (edge subset accepted as a cycle, partial path accepted as an UNSAT proof).

---

## Pattern 1: Multi-Solver Consensus (`verifier.py`)

### 1. Architectural Role
Pattern 1 re-solves a spec from scratch using multiple independent solver paradigms (e.g., SMT/Z3, NetworkX graph algorithms, Clingo/ASP, Python `graphlib`, or bounded brute-force). It serves as the offline ground-truth audit executed by `tools/verify_puzzle.py`.

### 2. Standard Interface & Signature
```python
def verify(spec: dict, name: str = "spec", require_cert: bool = False) -> bool:
```
* **Return Value:** Returns `True` only when all conclusive solvers agree on satisfiability (and optimization metrics like `L_min`, `N_paths`, `tau`, `cut_weight`, `critical_path_length`, `N_ord`, `longest_path_hops`, or `Antichain_size` where applicable), and any active/required certificates pass validation. Returns `False` on any disagreement or invalid certificate.
* **The `require_cert` Parameter:** All 8 theories support `require_cert: bool = False` in `verifier.py`, including `pair_exclusion` (which validates `sat_certificate`, `L_min`, `N_paths`, `tau`, replay-validated `witness` on SAT, and Koenig `unsat_certificate` with `0 <= cert_cap < consensus_tau` and `cert_cap == spec["capacity"]` on UNSAT when present or required).
* **Exception Boundary:**
  * Missing required keys -> raise `KeyError`.
  * Malformed types, invalid domains, or relational violations -> raise `ValueError`.
  * Solver disagreement or invalid certificate -> return `False` (never raise).

### 3. Registry Binding (`THEORY_REGISTRY`)
To allow lightweight callers (such as generator pre-filters or unit tests) to run without mock certificates while enforcing complete certificates during catalog verification, verifiers default `require_cert=False` and `theories/registry.py` binds `require_cert=True` via `partial` for the 7 single-pass/catalog-certified theories while registering `pair_exclusion` with default `require_cert=False`:

```python
THEORY_REGISTRY = {
    "pair_exclusion": _pair_exclusion_verify,
    "step_precedence": partial(_step_precedence_verify, require_cert=True),
    "critical_path_scheduling": partial(_critical_path_scheduling_verify, require_cert=True),
    "parallel_workflow_cover": partial(_parallel_workflow_cover_verify, require_cert=True),
    "binary_clause_logic": partial(_binary_clause_logic_verify, require_cert=True),
    "bipartite_vertex_cover": partial(_bipartite_vertex_cover_verify, require_cert=True),
    "weighted_exclusion": partial(_weighted_exclusion_verify, require_cert=True),
    "temporal_clause_logic": partial(_temporal_clause_logic_verify, require_cert=True),
}
```

### 4. Tri-State Certificate Contract & Modality Gating (P6 [solver-consensus])
When certificate checks are integrated into Pattern 1 consensus:
* **Certificate Present:** Must match the consensus solver verdict and pass mathematical validation.
* **Certificate Absent:**
  * When `require_cert=True`: marks `cert_ok = False` (`FAIL`).
  * When `require_cert=False`: marks `cert_ok = None` (`SKIPPED`). Consensus alone determines `ok`.
* **Catalog Coexistence vs. Single-Verdict Exclusion:** In `pair_exclusion` catalogs (`annotated_n*.json`), solvable `tau > 0` entries retain both the primary SAT witness (`witness`, `sat_certificate`) and a paired Koenig `0 <= capacity < tau` `unsat_certificate`; the verifier validates strictly against the active consensus verdict (`SAT` -> checks `witness` and `sat_certificate`, ignoring the paired-capacity `unsat_certificate`). By contrast, single-verdict theories (`step_precedence`, `critical_path_scheduling`, `weighted_exclusion`, `temporal_clause_logic`, etc.) forbid cross-modality fields on the same entry.

**Modality Gating:** Dispatch certificate checks only on the modality that matches the solver verdict. Do not run all certificate functions unconditionally - routing an UNSAT certificate check against a SAT spec (or vice versa) is a correctness defect, not a graceful skip.

For theories with multiple UNSAT sub-modalities (e.g., deadline-exceeded vs. cyclic infeasibility), gate each certificate type on the precise discriminant:

```python
if nx_sat:
    # SAT branch: validate critical_path, Order, sat_certificate
    if stored_cp is not None:
        cert_results["critical_path"] = _check_cp_path(...)
        cert_results["ordering"] = _check_ordering(...)  # checks spec["Order"]
        cert_results["sat_cert"] = _check_sat_cert(...)
    elif require_cert:
        cert_results["certificates"] = (False, "spec missing stored critical_path_length; no certificates present")
elif nx_cp is not None:  # deadline-exceeded UNSAT (standalone UNSAT falls back from unsat_twin["deadline"] to spec["deadline"])
    if stored_cp is not None:
        cert_results["unsat_cert"] = _check_unsat_cert(...)
    elif require_cert:
        cert_results["certificates"] = (False, "spec missing stored critical_path_length; no certificates present")
else:  # cyclic UNSAT - unsat_certificate inapplicable
    if require_cert:
        cert_results["unsat_cert"] = (False, "UNSAT due to cycle: unsat_certificate inapplicable")
```

The discriminant `nx_cp is not None` distinguishes deadline-exceeded UNSAT (CP computed, deadline exceeded) from cyclic UNSAT (topological sort fails, no CP). A cyclic spec must return an explicit "inapplicable" failure rather than routing to `_check_unsat_cert` with a `None` stored CP.

* **Nesting-Compliant Missing Certificate Idiom (R1 [control-flow]):** To keep nesting <= 2 in per-certificate check functions without duplicate dictionary lookups, use early guard clauses that return immediately on the missing-certificate path:
  ```python
  if "Order" not in spec:
      if require_cert:
          return False, "missing required 'Order'"
      return None, "no Order provided (skipped)"

  ordering = spec["Order"]
  # ... validate ordering at nesting level 1
  ```
  The `if require_cert:` / `return None` pair is the full missing-cert handler; the happy path continues flat at level 1 with no additional nesting.

### 5. Multi-State Solver Degradation & Metric Consensus (P6 [solver-consensus])
Engines subject to resource exhaustion or size caps must degrade gracefully - never raise to the caller.

**ASP (horizon-bounded):**
```python
try:
    asp_res = solve_asp(spec)
except HorizonExhaustedError:
    asp_conclusive = False
    asp_res = {"sat": None, "L_min": None, "N_paths": None}
```

**Z3/SMT (resource limits or internal fault):** Z3 raises `z3.Z3Exception` on internal errors and returns `z3.unknown` (surfaced as `RuntimeError` from the solver wrapper) on resource limits. Catch both; do not use bare `except Exception`:
```python
try:
    res = solve_z3(spec)
except (z3.Z3Exception, RuntimeError) as exc:
    logger.warning("Z3 solver inconclusive due to resource limits or solver fault: %s", exc)
    return (None, None, False)
```

**Brute-force size cap (`BF_CAP` graceful degradation):** Brute-force cross-check engines (`solver_bf.py`) enforce a tractable enumeration cap (`BF_CAP = 15` entities in `weighted_exclusion` T1.2b and `critical_path_scheduling` T2.2a; `BF_CAP = 16` time-stamped variables `n * (horizon + 1)` in `temporal_clause_logic` T3.2; and similar caps in T1.1/T2.2b/T3.1). When an instance exceeds `BF_CAP`, `solve_bf(spec)` returns `None`; the verifier logs a warning, marks the BF engine `INCONCLUSIVE`, and evaluates consensus over the remaining conclusive engines:
```python
res = solve_bf(spec)
if res is None:
    logger.warning("BF solver inconclusive: instance exceeds BF_CAP=%d", BF_CAP)
    return (None, False)
return (res.sat, True)
```

If any engine is inconclusive, log a warning, mark it `INCONCLUSIVE`, and evaluate consensus across the remaining conclusive engines.

**Total Engine Exhaustion (R10 [multistate-propagation]):** If *no* engine is conclusive (all engines time out or hit horizon limits), the verifier must raise `RuntimeError` rather than returning `False`. Returning `False` treats total resource exhaustion as a puzzle validation failure - the batch CI harness would log a FAIL for a run that never produced a verdict:
```python
if not conclusive_sats:
    raise RuntimeError("All verification engines inconclusive; cannot determine sat verdict")
```

**Metric Sentinel Preservation:** Never filter `None` values before computing consensus on scalar metrics. A cyclic spec legitimately returns `critical_path_length = None`; a deadline-exceeded spec returns a concrete integer. Filtering `None` before comparing produces false consensus when one engine detects a cycle and another does not:

```python
# Wrong: {None, 10} filtered to {10} - false consensus, cycle disagreement masked
non_none_cps = {c for c in all_cps if c is not None}
critical_path_lengths_agree = len(non_none_cps) <= 1

# Correct: raw set comparison
all_cps = {nx_cp, bf_cp}
if z3_conclusive:
    all_cps.add(z3_cp)
critical_path_lengths_agree = len(all_cps) == 1  # {None, 10} has len 2 - disagreement correctly detected
```

### 6. Presentation Isolation & Crash Immunity (R3 [abstraction-level] / R6 [error-handling])
Never interweave `print()` statements with solver dispatch or boolean consensus evaluation. Keep `verify()` flat and delegate all table formatting, column alignment, and string serialization to a private `_print_report(...)` helper.

The `_print_report` function must not raise. Two common crash surfaces:

**Delimited joins on mixed-type collections:** `", ".join(collection)` raises `TypeError` when any element is not a string. Cast explicitly:
```python
# Raises if any element is not a str
", ".join(collection)

# Safe
", ".join(str(v) for v in collection)
```

**Sorting heterogeneous sets:** `sorted(my_set)` raises `TypeError` when elements cannot be compared (e.g., mixed `str` and `int` keys). Use `key=str` to normalize:
```python
# Raises on mixed-type sets
sorted(missing)

# Safe - stable, deterministic, readable
sorted(missing, key=str)
```

Apply `key=str` consistently to any `sorted()` call over a set derived from spec data, including error message construction in `_validate_spec` and `_check_*` functions.

### 7. CLI Audit Extensions (`tools/verify_puzzle.py`)

`tools/verify_puzzle.py` preserves strict default verification for the benchmark twins while exposing two opt-in CLI flags and witness-normalized MacroDAG record comparisons:

* **`--check-nontriviality` (Gate 4 [`nontriviality-cliff`] Cliff Checks):** Evaluates `_check_unit_nontriviality` on scalar-bounded standalone specs and `_check_macro_dag_nontriviality` across all units of a MacroDAG spec. Any structural unit where `theory.has_scalar_bound()` is `False` is skipped automatically; scalar-bounded SAT units must satisfy `scalar_bound < trivial_sat_bound` (Gate 4a [`sat-upper-cliff`]) and UNSAT units must satisfy `scalar_bound >= trivial_unsat_bound` (Gate 4b [`unsat-lower-cliff`]).
* **`--allow-unpaired` (Standalone Training Specs):** Relaxes the mandatory companion `twin_path` file check in `_check_twin_file`, allowing standalone training files without a paired twin while still validating `twin_path` opposite polarity whenever a referenced twin exists on disk.
* **Witness-Tie Normalization (`_check_parallel_workflow_cover_record`, `_check_bipartite_vertex_cover_record`):** When replaying MacroDAG units, exact scalar metrics (`Antichain_size`, `tau`, `unsat_reason`) and certificate validity are enforced even when solver tie-breaking produces a different valid optimal witness/chain decomposition than stored in `formal_records`.

---

## Pattern 2: Linear Certifying Verification (`certifying_verifier.py`)

### 1. Architectural Role
Pattern 2 verifies a candidate witness in $O(\lvert V\rvert + \lvert E\rvert)$ time without importing solvers, search graphs, or heavy libraries. It is designed for fast, zero-dependency grading of untrusted external submissions (agents, students, benchmark competitors).

### 2. Two Pattern 2 Contracts (P5 [candidate-contract])
Pattern 2 modules use one of two interface shapes depending on whether they validate a full certified spec or grade an external candidate separately from a trusted spec:

#### Variant A: Standalone full-spec verifier (`verify_candidate(spec: dict) -> tuple[bool, str]`)
Used across all 6 `certifying_verifier.py` theories (`bipartite_vertex_cover`, `parallel_workflow_cover`, `weighted_exclusion`, `critical_path_scheduling`, `binary_clause_logic`, and `temporal_clause_logic`) to verify a pre-certified spec dict in a single polynomial pass:
* **Return contract:** `(True, "")` on pass; `(False, reason)` on any structural, semantic, or certificate failure.
* **P5 [candidate-contract] never-raises:** The entire `spec` dict is untrusted input. Missing keys, wrong types, `bool` passed as `int`, unhashable elements, or cross-modality contamination must return `(False, reason)` without raising.
* **Zero `pydantic` / `spec_models` / solver imports:** Must implement inline checks in pure Python (or lightweight graph structures such as NetworkX SCCs where required by the theory, never calling `solver.py`, Z3, Clingo, or Pydantic models). Enforced via `tests/meta/test_code_invariants.py`.
* **Complexity ceiling (R2 [bounded-loops]):** Decompose validation into single-responsibility helpers so `verify_candidate` and every helper remain within Ruff `C901 <= 18`.

#### Variant B: Split candidate vs. spec grader (`(candidate, spec) -> dict`)
Used alongside Variant A (`verify_candidate`) in `theories/critical_path_scheduling/certifying_verifier.py` when grading an external submission against a trusted benchmark rulebook:
* **The Spec (`spec`):** The benchmark rulebook. A structural defect means the benchmark harness itself is corrupt.
  * **Policy:** Shared `_validate_spec(spec)` raises `KeyError` on missing keys and `ValueError` on relational errors.
* **The Candidate (`schedule`, `path`, etc.):** Untrusted external input.
  * **Policy:** **Never raise.** Return a machine-readable failure dictionary.

```python
# Split Pattern 2 Return Contracts (critical_path_scheduling)
# verify_schedule(schedule, spec) -> dict:
{"valid": True}
# or
{"valid": False, "violation": "<descriptive reason>", "constraint": 1|2|3|None}

# verify_unsat_path(path, spec) -> dict:
{"valid": True}
# or
{"valid": False, "violation": "<descriptive reason>"}
```

### 3. Defensive Check Ordering for Candidates
To ensure candidate verification never raises (even when fed adversarial inputs such as unhashable nested lists):
1. **Type & Non-emptiness:** Check `isinstance(...)` and `not candidate`.
2. **Structural Pre-validation Loop:** Before entering any continuity or lookahead check, iterate all elements once to validate structure (e.g., confirm each is a 2-tuple). Lookahead indexing (`edges[(i+1) % n]`) over a structurally invalid sequence dereferences into a non-tuple and raises at a cryptic location:
   ```python
   for i, edge in enumerate(cycle_edges):
       if not (isinstance(edge, (tuple, list)) and len(edge) == 2):
           return False, f"cycle edge at index {i} is not a 2-tuple: {edge!r}"
   ```
3. **Entity Membership:** Validate elements against `entity_set` (using `try...except TypeError` for safe membership checking before any hashing).
4. **Bijection Guard (Uniqueness + Coverage):** Validate `len(ordering) == len(entity_set) and ordering_set == entity_set` - the ordering must be free of duplicates *and* cover every declared entity. Perform this only after Step 3 establishes element hashability. Building the position map (`pos = {v: i for i, v in enumerate(ordering)}`) before this check exposes the Step 5 relational check (`pos[u] >= pos[v]`) to an unhandled `KeyError` on any candidate that omits or substitutes an entity.
5. **Relational Constraints:** Check edge continuity, precedence arithmetic, and bounds.

---

## Pattern 3: Solver Replay Validation (`replay_validator.py`)

### 1. Architectural Role
Pattern 3 operates online inside the puzzle generation pipeline. It validates solver-generated trajectories before candidate puzzles pass generation gates in `verifiers/gates.py`.

### 2. Threat Model: Solver False-SAT
Solvers (especially SMT/SAT encodings) can suffer from encoding bugs:
* Missing frame axioms (an object teleports or changes state without an explicit action).
* Capacity or exclusion bugs (overpacking an escort boat or violating co-location rules).
* Off-by-one unrolling in bounded model checking (BMC).

In these scenarios, the engine satisfies the logical AST it was given, but the resulting assignment violates first-principle domain rules.

### 3. Module Function Interface
Theory authors implement the standalone simulation function inside `theories/{theory}/replay_validator.py`:

```python
def replay_validator(spec: dict, model: dict) -> bool:
```
* **Parameters:**
  * `spec`: The raw puzzle specification dict.
  * `model`: The concrete solver assignment model (e.g., `result.model` containing raw time-indexed state variables).
* **Return Value:** Returns `True` if the model executes a continuous, valid transition trajectory from the initial state to the goal state; `False` if any frame axiom, capacity bound, or domain transition is violated.
* **Zero Solver Dependencies:** Must not import Z3, NetworkX, or solver encodings. It simulates ground-truth domain mechanics directly.

### 4. Framework Wiring (`solver.py` -> `gates.py`)
`verifiers/gates.py` dispatches to this check via the theory class method:
```python
# Inside verifiers/gates.py:
valid = theory.validate_witness(spec, result.model)
```
Every theory author wires this in `theories/{theory}/solver.py` (with spec pre-validation and lazy import in `pair_exclusion`):
```python
class PairExclusionTheory(TheoryBase):
    ...
    def validate_witness(self, spec: dict, model: dict) -> bool:
        _require_spec(spec, 'validate_witness')
        from theories.pair_exclusion.replay_validator import replay_validator
        return replay_validator(spec, model)
```

### 5. BMC Encoding Traps

These apply to any theory using Bounded Model Checking (e.g. `pair_exclusion`). Both produce silent mathematical unsoundness - no error message, wrong SAT/UNSAT result.

**Frame axiom omission.** BMC must explicitly state what does not change at each step. For every object not moved by the carrier at step $t$:

$$\text{bank}(X, t+1) = \text{bank}(X, t)$$

Omitting these frame conditions allows the solver to freely reassign unmoved objects between steps, making structurally UNSAT puzzles appear SAT or vice versa. The pair_exclusion correctness protocol uses the Wolf-Goat-Cabbage reference (exact L_min=7, N_paths=2) as the regression pin: a missing frame condition produces the wrong path length or wrong N_paths.

**BMC boundary off-by-one.** Unrolling $k$ steps requires care about whether state indices run $0 \dots k$ or $0 \dots k-1$ for moves vs. state assertions:

* Move constraints apply at steps $0 \dots k-1$ (the carrier acts between states).
* Predation/exclusion constraints apply at steps $0 \dots k$ (checked after the carrier docks, not before).
* Goal assertion applies strictly at step $k$.

Applying exclusion constraints before the carrier docks at step $t$ over-constrains the solver; asserting the goal at step $k-1$ makes every puzzle appear one step shorter than it is. Both errors are silent. The WGC reference (L_min=7) is the regression pin: if the solver returns L_min=6 or L_min=8, a boundary is misplaced.

---

## Systemic Verifier Rules (Audit Checklist)

When creating or auditing any verifier, ensure compliance with these rules from [Audit Criteria](code_audit_criteria.md).

**Error Boundary Policy:** Different verifier layers use strict, non-interchangeable failure mechanisms:

| Context | Target Data | On Failure | Prohibited |
|---|---|---|---|
| `_validate_spec` | Corrupted puzzle spec | `raise KeyError` (missing keys)<br>`raise ValueError` (domain/relational error) | `assert`, returning `False` (masks corrupt benchmarks) |
| Candidate grading (`_check_*`, `certifying_verifier.py`) | Untrusted submission | `return (False, reason)` or `{"valid": False, ...}` | `assert`, `raise` (crashes evaluation harness) |
| Internal post-validation invariants | Impossible states downstream of validated bijections | `assert invariant` | Using `assert` on untrusted spec or candidate input |

1. **Relational Boundary Integrity (R7 [boundary-validation]):**
   Validating top-level key presence is insufficient. You must validate relational integrity:
   * Every relation element must be a 2-tuple.
   * Every edge endpoint must exist in the declared entity set ($E \subseteq V \times V$).
   * Every entity must have a valid entry in associated mappings (e.g., $\text{dom}(\text{durations}) = V$, $\text{dom}(\text{start}) = V$).

2. **Topological Certificate Soundness (R4 [internal-invariants]):**
   * **Cycle Certificates:** Must verify non-emptiness ($k \ge 1$), continuity and closure ($v_i == u_{(i+1) \bmod k}$), and edge membership ($(u, v) \in E$). Never accept an arbitrary edge subset.
   * **Path Certificates:** Must verify non-emptiness ($k \ge 1$), step continuity ($(v_i, v_{i+1}) \in E$), vertex membership ($v \in V$), and simplicity ($\text{len}(P) == \text{len}(\text{set}(P))$).
     * *Failure Mode to Avoid:* Omitting the simplicity check allows a walk with repeated vertices to pass as a valid critical path, artificially inflating the path weight without violating step continuity.

3. **Validate Certificate Enums Before Boolean Coercion (P7 [cert-coercion]):**
   Never compute boolean equivalences like `stored_sat = (cert == "SAT")` without first validating that `cert` belongs to the allowed domain enum (e.g., `{"SAT", "UNSAT"}`). Without prior boundary validation, unexpected strings (e.g., `"UNKNOWN"`, `"INVALID"`, or typos) are silently coerced to `False` (`UNSAT`).

4. **Bool/Int Subclass Trap (R7 [boundary-validation]):**
   `isinstance(True, int)` returns `True` in Python. A bare `isinstance(x, int)` check silently accepts booleans as valid integers. Always pair integer validation with an explicit bool exclusion:
   ```python
   if isinstance(x, bool) or not isinstance(x, int) or x < 0:
       raise ValueError(...)
   ```
   Apply to every integer field validated in `_validate_spec` and every certificate integer field in `_check_*` functions.

5. **Optional Nested Sub-Spec Containers (R7 [boundary-validation]):**
   Validate optional nested container fields (e.g., `unsat_twin`) in `_validate_spec`, not inline in certificate check functions. The P5 [candidate-contract] contract requires spec defects to raise - inlining validation in a cert function misattributes a spec defect as a cert verification failure and changes the error signal from `ValueError` to `(False, reason)`. Guard the container type, then validate its individual fields using `.get()` to tolerate absent sub-fields:
   ```python
   unsat_twin = spec.get("unsat_twin")
   if unsat_twin is not None:
       if not isinstance(unsat_twin, dict):
           raise ValueError(f"'unsat_twin' must be a dict, got {type(unsat_twin).__name__}")
       td = unsat_twin.get("deadline")
       if td is not None and (isinstance(td, bool) or not isinstance(td, int) or td < 0):
           raise ValueError(f"'unsat_twin.deadline' must be a non-negative integer, got {td!r}")
   ```

6. **Relational Ingress & Query Hashability (R7 [boundary-validation]):**
   Unchecked hashability can crash both `set()` construction and set membership lookups - `elem in my_set` raises `TypeError` if `elem` is unhashable. Apply guards at two surfaces:
   * **Sequence Ingress (`set()` construction):** When converting spec or candidate lists to sets:
     ```python
     try:
         entity_set = set(entities)
     except TypeError as e:
         raise ValueError(f"all items in 'entities' must be hashable: {e}") from e
     ```
   * **Relational Query Lookups:** When validating untrusted relation endpoints against the entity set, guard individual membership lookups - not just the `set()` call:
     ```python
     u, v = dep[0], dep[1]
     try:
         u_in = u in entity_set
         v_in = v in entity_set
     except TypeError as e:
         raise ValueError(f"dependency endpoints must be hashable: {dep!r}") from e
     ```
   Apply the same guard pattern in `_check_ordering` (and analogous cert functions) for candidate sequences, returning `(False, reason)` rather than raising.

7. **Distinct Type Guards vs. Value Matching for Certificate Metrics (P5 [candidate-contract] / R7 [boundary-validation]):**
   When verifying candidate scalar metrics (`makespan`, `critical_path_duration`, `path_cost`), always validate type (with bool exclusion) before evaluating value equality. Conflating the two produces confusing error messages - `True != 1` instead of `metric must be an integer, got True`:
   ```python
   # 1. Type guard - schema violation
   if isinstance(val, bool) or not isinstance(val, int):
       return False, f"certificate metric must be an integer, got {val!r}"
   # 2. Value guard - mathematical inequality
   if val != expected_val:
       return False, f"certificate metric {val} != expected {expected_val}"
   ```
