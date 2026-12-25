# `critical_path_scheduling` — Theory Reference (T2.2a)

Mathematical object, theorems, solver contracts, and pipeline integration for the `critical_path_scheduling` theory.

For the base dependency model (DAG definition, acyclicity, transitive closure) see [`step_precedence` §1–§2](step_precedence.md#2-dependency-graph). For implementation steps see [Theory Guide](../guides/theory_implementation_guide.md), [Spec Model Guide](../guides/spec_model_guide.md), [Verifier Patterns Guide](../guides/verifier_patterns_guide.md), and [MacroDAG Guide](../guides/macro_dag_guide.md). For canonical terminology see [Glossary](../glossary.md). For exported JSON schemas see `schemas/critical_path_scheduling/`. For pipeline architecture see [Architecture](../architecture.md).

---

## 1. Model

`critical_path_scheduling` (`T2.2a`) is a [Level 2](../glossary.md) composite built on [`step_precedence` (`T2.1`)](step_precedence.md#1-model): each instance is paired as a [SAT/UNSAT twin](../glossary.md) (one acyclic DAG meeting deadline $D$ vs. one acyclic DAG exceeding $D$), with a prefilter confirming schema validity and DAG acyclicity before deadline analysis runs.

A set of **steps** $V$ must be scheduled with start times respecting a set of directed precedence constraints - independent steps may execute concurrently; every step has a fixed positive-integer **duration** $w(v)$ - the number of time units it occupies. The puzzle also carries a global **deadline** $D$: the total wall-clock time available. A schedule is valid if a topological ordering of the dependency graph $G = (V, E)$ exists (the structural condition inherited from T2.1) **and** the duration of the critical path - the longest weighted path through the DAG - does not exceed $D$. The **UNSAT twin** is a valid DAG whose critical path duration strictly exceeds $D$: a feasible ordering exists, but no schedule can complete on time.

For the base precedence model (DAG definition, topological sort, structural UNSAT via back-edge) see [`step_precedence` §1](step_precedence.md#1-model)–[§2](step_precedence.md#2-dependency-graph).

---

## 2. Critical path

The **critical path** of $G$ under duration function $w$ is the directed path that maximises total duration:

$$CP(G, w) = \max_{P \in \mathcal{P}(G)} \sum_{v \in P} w(v)$$

where $\mathcal{P}(G)$ is the set of all directed paths in $G$ (sequences of vertices connected by edges in $E$).

**Relation to the unweighted case.** When $w(v) = 1$ for all $v$, $CP(G, w) = \ell(G) + 1$ - the number of **vertices** on the longest path, whereas $\ell(G)$ (defined in [`step_precedence` §3](step_precedence.md#3-notation)) counts **edges** (hops; e.g. a path on $n$ vertices has $\ell(G) = n - 1$ edges but $CP(G, \mathbf{1}) = n$ vertex-steps). The weighted critical path is a direct generalisation of $\ell(G)$; they measure the same structural object in different units.

**Algorithm.** Dynamic programming over `nx.topological_sort(G)`, $O(|V| + |E|)$, computing the classical Critical Path Method (CPM) forward pass (Kelley & Walker 1959; see [References](#references)). The earliest start time $S_v$ of each step $v \in V$ satisfies:

$$S_v = \begin{cases} 0 & \text{if } \deg^-(v) = 0 \text{ (source vertex, no incoming predecessors)}, \\ \max_{u \in \text{preds}(v)} (S_u + w(u)) & \text{otherwise}, \end{cases}$$

with earliest finish time $F_v = S_v + w(v)$ and $CP(G, w) = \max_{v \in V} F_v$ for non-empty $G$. The longest path in a DAG is computed by relaxing node weights in topological order; acyclicity is the prerequisite (guaranteed by the prefilter). **Note:** `nx.dag_longest_path(G, weight=...)` accepts only **edge** weights via `G[u][v][weight]`; it does not read node attributes. Node durations require either a custom topological DP over `nx.topological_sort(G)`, or a node-splitting transform (each node $v$ becomes $v_\text{in} \to v_\text{out}$ with edge weight $w(v)$). Both approaches run in $O(|V| + |E|)$. **Node-splitting implementation requirements:** (1) every original edge $(u, v) \in E$ must be added as $(u_\text{out}, v_\text{in})$ with explicit `weight=0`; omitting this causes NetworkX to apply `default_weight=1`, adding the edge count to the path length and corrupting the result; (2) `nx.dag_longest_path` on the split graph returns a sequence of split-node names $[v_{1,\text{in}}, v_{1,\text{out}}, \ldots]$; a projection step is required to recover the original step names for the `critical_path` certified output.

**SAT / UNSAT decision.**

| Condition | Verdict | Meaning |
|---|---|---|
| $G$ has a cycle | UNSAT (structural) | No valid ordering exists - inherited from T2.1 |
| $G$ is a DAG and $CP(G, w) \le D$ | SAT | A valid schedule exists within the deadline |
| $G$ is a DAG and $CP(G, w) > D$ | UNSAT (deadline) | A valid ordering exists but cannot complete on time |

**Parallel vs. sequential execution.** $CP(G, w)$ is the **parallel lower bound** - the minimum time when independent steps may proceed simultaneously. In sequential execution (one step at a time), all $n$ steps require $\sum_v w(v)$ total time regardless of the critical path. The UNSAT condition $CP(G, w) > D$ applies in both models: a critical path that exceeds $D$ is infeasible whether or not parallelism is available, because the steps on it form a mandatory chain - each must follow the previous. In the sequential case the argument is direct: makespan $= \sum_v w(v) \ge CP(G, w) > D$, so the deadline is exceeded regardless of step ordering.

---

## 3. Notation

DAG notation ($G$, $n$, $(A,B) \in E$, $\text{topo}(G)$, $N_\text{ord}$, $\ell(G)$, `is_dag`) is defined in [`step_precedence` §3](step_precedence.md#3-notation). Additional symbols:

| Symbol | Definition |
|---|---|
| $w : V \to \mathbb{Z}^+$ | Duration function - $w(v)$ is the time units step $v$ occupies |
| $w(v)$ | Duration of step $v$; $w(v) \ge 1$ for all $v \in V$ |
| $\mathbf{1}$ | All-ones weight vector: $w(v) = 1$ for all $v \in V$; used in $CP(G, \mathbf{1})$ |
| $\text{preds}(v)$ | Set of immediate predecessors $\{u \in V : (u, v) \in E\}$ of step $v$ |
| $\deg^-(v)$ | In-degree $\lvert \text{preds}(v) \rvert$ of step $v$ (0 for source vertices) |
| $S_v$ | 0-indexed earliest start time of step $v$ in the CPM forward pass ($S_v = 0$ when $\deg^-(v) = 0$) |
| $D$ | Deadline - maximum permitted critical path duration; $D \ge 1$ |
| $\mathcal{P}(G)$ | Set of all directed paths in $G$; used in the $CP(G, w)$ definition |
| $CP(G, w)$ | Critical path duration - maximum weighted directed path length in $G$ |
| $P^*$ | A critical path - a directed path in $G$ realising $CP(G, w)$ |
| makespan | Total project duration; in sequential execution $= \sum_v w(v)$; in parallel $\ge CP(G, w)$ |
| `critical_path_length` | Certified integer output: $CP(G, w)$ |
| `critical_path` | Certified list output: the ordered sequence of step names on $P^*$ |
| SAT twin | A DAG with $CP(G, w) \le D$; topological ordering exists and deadline is met |
| UNSAT twin | A DAG with $CP(G, w) > D$; ordering exists but deadline is exceeded |

---

## 4. Spec fields (theory-specific)

Authoring fields (`CriticalPathSchedulingSpec` in `theories/critical_path_scheduling/spec_models.py`, schema `schemas/critical_path_scheduling/critical_path_scheduling_spec.json`):

- **Base field:** `theory` (`"critical_path_scheduling"`).
- **Theory-specific & semantic fields:**

| Field | Type | Meaning |
|---|---|---|
| `entities` | `list[str]` (`min_length=1`) | Inherited from T2.1 - ordered list of unique step names; vertices $V$ of $G$ |
| `dependencies` | `list[list[str]]` | Inherited from T2.1 - directed edge list of $G$; each `[A, B]` means $A$ finishes before $B$ starts |
| `durations` | `dict[str, StrictInt]` | Maps each step name to its duration $w(v) \ge 1$ |
| `deadline` | `StrictInt` (`>= 1`) | Global deadline $D \ge 1$; SAT iff $CP(G, w) \le D$ |
| `semantics` | `CriticalPathSchedulingSemantics` (optional) | Operational semantics disambiguation: `dependency_direction: "finish_to_start"` ($S_v \ge S_u + w(u)$), `deadline_inclusive: True` ($\text{makespan} \le D$), `unlimited_parallelism: True`, 0-indexed CPM forward-pass earliest start times (defaulted when omitted; validated fail-fast by `valid_state.validate_semantics`) |

Certified fields (`CertifiedCriticalPathSchedulingSpec` in `theories/critical_path_scheduling/spec_models.py`, schema `schemas/critical_path_scheduling/certified_puzzle_spec.json`; also used to validate merged unit specs and formal records for T2.2a [MacroDAG](../glossary.md) units, code: `theories/macro_dag_certified.py:_MERGED_MODELS`) enforce single-verdict mutual exclusivity via `sat: StrictBool`:
- **SAT (`sat=True`):** requires `critical_path_length`, `critical_path`, `Order` (topological sort), and `sat_certificate` (`{"type": "schedule", "schedule": {v: S_v}, "makespan": critical_path_length}` with CPM forward-pass tightness: $S_v = 0$ if $\deg^-(v) = 0$, else $S_v = \max_{u \in \text{preds}(v)} (S_u + w(u))$; see [§2](#2-critical-path)); `unsat_certificate` is `None`.
- **UNSAT (`sat=False`, deadline-exceeded only):** requires non-nullable `critical_path_length` (`>= 1`) and `critical_path` (`min_length=1`), `Order: None`, `sat_certificate: None`, and `unsat_certificate` (`{"type": "deadline_exceeded", "critical_path": [...], "critical_path_duration": ..., "proof": ...}`). Cyclic structural UNSAT (emitted by `CriticalPathTheory.solve()` with `critical_path_length: None`, `critical_path: None`, and `type: "cycle"`; see [§6](#6-solver-contract)) is excluded from `CertifiedCriticalPathSchedulingSpec` (which inherits the DAG check and restricts `UnsatCertificate.type` to `"deadline_exceeded"`). Optional fields include `twin_path`, `name`, `n`, `unsat_twin` (`UnsatTwinSpec`, permitting `deadline >= 0`), and `solver_agreement`.

The SAT twin sets `deadline = CP(G, w) + slack` (default `slack = 0`, generalized `slack >= 0`). The UNSAT twin sets `deadline = CP(G, w) - deficit` via `make_twin(spec, *, deficit=1)` (canonical tightest infeasible deadline at `deficit = 1`; integer `deficit >= 1` requiring `CP(G, w) - deficit >= 1`). **Precondition: $CP(G, w) \ge 2$ for canonical UNSAT ($CP(G, w) > \delta$ in general).** When $CP(G, w) = 1$, setting $D = 0$ violates the $D \ge 1$ domain constraint, and no deadline-UNSAT twin can exist: any valid deadline $D \ge 1$ satisfies $CP(G, w) \le D$, making the puzzle always SAT. The generator must enforce $CP(G, w) > \delta$ when constructing an UNSAT twin. This is the direct analogue of `capacity = tau(G) - deficit` in `pair_exclusion` (where $\tau(G)$ is the minimum vertex cover size - see [`pair_exclusion` §2](pair_exclusion.md#2-predation-graph)): one targeted scalar change makes the puzzle impossible, and the certificate is local and verifiable without re-running the solver.

**Transitive closure note.** Prose may make implied ordering constraints explicit (if the original spec has $\{A \to B,\, B \to C\}$, an extractor may add $A \to C$). The equivalence check normalises both sides via transitive reduction before comparing edge sets; `durations` keys are matched by step name after reduction (see [§7](#7-equivalence-check)).

---

## 5. UNSAT certificate

**Condition.** $G$ is a DAG (acyclicity confirmed by the prefilter - structural UNSAT via `nx.find_cycle` supersedes this certificate if $G$ contains a cycle) and $CP(G, w) > D$.

**Certificate.** The critical path $P^* = (v_1, v_2, \ldots, v_k)$ where each $(v_i, v_{i+1}) \in E$ and

$$\sum_{i=1}^{k} w(v_i) > D$$

Any directed path with vertex-weight sum $> D$ is a valid UNSAT certificate; the critical path is the canonical choice because it is the strongest witness (maximum sum). An extractor that returns a non-maximum path with sum $> D$ holds an equally valid certificate.

**Verification.** $O(|P^*|)$: check each consecutive edge $(v_i, v_{i+1})$ exists in $E$; sum the durations; verify sum $> D$. This verification is self-contained *given* that acyclicity has already been established by the prefilter ($O(|V| + |E|)$, run before the solver). A verifier that receives only $(G, w, D, P^*)$ without a prior acyclicity check cannot confirm the `"deadline_exceeded"` verdict without independently verifying $G$ is a DAG — structural UNSAT supersedes deadline UNSAT and uses a different certificate.

**Relationship to T2.1 structural UNSAT.** The directed cycle certificate (a back-edge closing a cycle) is the T2.1 UNSAT and is detected by the prefilter before the T2.2a solver runs. The T2.2a puzzle specifically targets the deadline case: the DAG is structurally valid and a topological ordering exists, but no schedule fits within $D$. A model that finds a valid ordering without checking the deadline constraint has not solved the puzzle.

**Boundary cases.**

| Condition | Certificate |
|---|---|
| Single step $n = 1$, $w(v_1) > D$ (i.e. $w(v_1) \ge 2$ since $D \ge 1$) | The step itself is the certificate; no edges to check |
| $CP(G, w) = D + 1$ | Tightest infeasible case - canonical UNSAT twin configuration (`deficit = 1`) |
| $CP(G, w) = D + \delta$ ($\delta \ge 1$) | Multi-deficit UNSAT twin (`make_twin(spec, deficit=delta)`, requiring $D \ge \max_{v \in V} w(v)$ for [Gate 4b](../glossary.md) non-triviality); `verifier.py` reads `unsat_twin["deadline"]` when present, else standalone `spec["deadline"]` |

**Worked example.** Three steps in a chain: $A \xrightarrow{} B \xrightarrow{} C$ with $w(A) = 3$, $w(B) = 4$, $w(C) = 2$. $CP(G, w) = 9$. SAT twin: $D = 9$. Canonical UNSAT twin: $D = 8$. Certificate: path $(A, B, C)$, sum $= 9 > 8$. Verification: edges $(A,B)$ and $(B,C)$ both present; $3 + 4 + 2 = 9 > 8$. $\checkmark$

---

## 6. Solver contract

| Case | Algorithm | Certified outputs |
|---|---|---|
| SAT | Topological DP over `nx.topological_sort(G)` + `nx.topological_sort` | `sat: True`, `critical_path_length`, `critical_path`, `Order`, `sat_certificate: {"type": "schedule", "schedule": ..., "makespan": ...}`, `unsat_certificate: None` |
| UNSAT - deadline | Topological DP over `nx.topological_sort(G)` | `sat: False`, `critical_path_length`, `critical_path`, `Order: None`, `sat_certificate: None`, `unsat_certificate: {"type": "deadline_exceeded", "critical_path": ..., "critical_path_duration": ..., "proof": ...}` |
| UNSAT - structural | `nx.find_cycle(G)` (prefilter catches before solver) | `sat: False`, `critical_path_length: None`, `critical_path: None`, `Order: None`, `sat_certificate: None`, `unsat_certificate: {"type": "cycle", "cycle": ..., "proof": ...}` |

`critical_path_length` and `critical_path` are emitted in both SAT and UNSAT-deadline cases - the critical path is the key certified output regardless of outcome. `Order` is emitted only on SAT (a valid topological ordering confirming the schedule is feasible). **Tie-breaking note.** A DAG may have multiple directed paths achieving the maximum weight $CP(G, w)$; the solver returns one such path, with no deterministic tie-breaking rule specified. Any path achieving the maximum is a valid `critical_path` value; downstream consumers must not assume uniqueness.

**Verification layers & cross-check engines:**
- **[Invariant 2](../glossary.md) (primary solver; see [admission invariants](../design_rationale.md#admission-criteria-and-distinctness-guard)):** `CriticalPathTheory.solve()` in `solver.py` is pure NetworkX (`nx.topological_sort`, `nx.find_cycle`, and custom vertex-weight topological DP — no Z3 or BFS in the primary solver).
- **[Pattern 1](../glossary.md) (`verifier.py`; see [Verifier Patterns Guide](../guides/verifier_patterns_guide.md#pattern-1-multi-solver-consensus-verifierpy)):** `verify(spec, name="spec", require_cert=False)` cross-checks primary NetworkX DP against `solver_z3.solve_z3` (Z3 difference-constraint `Optimize`, degrading gracefully on `z3.unknown`/`RuntimeError`/`z3.Z3Exception`) and `solver_bf.solve_bf` (exhaustive DFS, `BF_CAP = 15`, degrading gracefully on size cap), plus modality-gated checks on `critical_path`, `Order`, `sat_certificate`, and `unsat_certificate`.
- **[Pattern 2](../glossary.md) (`certifying_verifier.py`; see [Verifier Patterns Guide](../guides/verifier_patterns_guide.md#pattern-2-linear-certifying-verification-certifying_verifierpy)):** Exposes both [Variant B](../glossary.md) split graders (`verify_schedule(schedule, spec) -> dict` and `verify_unsat_path(path, spec) -> dict`) and [Variant A](../glossary.md) standalone `verify_candidate(spec) -> tuple[bool, str]` (zero `pydantic`/`spec_models`/solver imports, [P5](../glossary.md) never-raises).
- **[Pattern 3](../glossary.md) (`replay_validator.py`; see [Verifier Patterns Guide](../guides/verifier_patterns_guide.md#pattern-3-solver-replay-validation-replay_validatorpy)):** `replay_validator(spec, model)` validates `model["Order"]`, `model["critical_path"]`, and `model["critical_path_length"]` against `spec` in `validate_witness()`.
- **[Cliff interface](../glossary.md) & opt-in [Gate 4](../glossary.md) (see [Theory Guide](../guides/theory_implementation_guide.md#2l-thresholdprotocol-and-cliff-bounds-target_threshold-scalar_bound-trivial_sat_bound-trivial_unsat_bound)):** `CriticalPathTheory.has_scalar_bound()` returns `True`, `scalar_bound(spec) = spec["deadline"]`, `trivial_sat_bound(spec) = sum(durations.values())` (serial execution ignoring DAG), and `trivial_unsat_bound(spec) = max(durations.values())` (single-task exceedance). Opt-in Gate 4 (`run_gates(..., check_nontriviality=True, twin_spec=twin)`) enforces $CP(G, w) \le D_{\text{SAT}} < \sum_{v \in V} w(v)$ and $\max_{v \in V} w(v) \le D_{\text{UNSAT}} < CP(G, w)$. `generators/critical_path_scheduling/backward_synthesizer.py` accepts `slack: int = 0`, `deficit: int = 1`, and `check_nontriviality: bool = False` in `synthesize` and `synthesize_pair` and filters candidates to the non-trivial window (shared core: `_synthesize_core`; window filter: `_passes_nontrivial_window`).

**Port naming (MacroDAG interface).** Following the port schema in `theories/interlock_registry.py`:
- Out-ports (UpperSnakeCase): `Critical_path_length` (int), `Critical_path` (list), `Order` (list - topological ordering; `formal_record` uses key `Order`)
- In-ports (snake_case): `deadline` (int), `durations` (dict), `entities` (list), `dependencies` (list)

Active inject contracts involving `T2.2a` across `configs/macro_dag/` (written using [MacroDAG slug syntax](../guides/macro_dag_guide.md#slug-format)) include `T1.2.Min_solution_steps -> T2.2a.deadline` (e.g. `budget_t12_t22a.json`, `linear_min_t12_t22a.json`, where the certified minimum crossing count from a `pair_exclusion` unit becomes the scheduling deadline), `T2.1.Longest_path_hops -> T2.2a.deadline` (e.g. `linear_t21_t22a.json`), `T1.1.Vertex_cover -> T2.2a.entities`, `T2.2b.Antichain_members -> T2.2a.entities`, and outgoing `T2.2a.Critical_path -> T2.2b.entities` (`n_shape_t22b_t11_t22a_t12b.json`). Scalar deadline injections are integer-typed and type-safe.

---

## 7. Equivalence check

The [equivalence check](../glossary.md) verifies whether an LLM-extracted spec (`spec_extr`) represents the same scheduling puzzle as the original spec (`spec_orig`) after prose rendering and extraction.

**Internal guards.** `equivalence_check` validates both specs (valid keys, operational semantics, hashable unique `entities`, positive int non-bool `durations` and `deadline`, catching `(KeyError, TypeError, ValueError)`; code: `theories/critical_path_scheduling/solver.py:_validate_spec_schema`) and invokes `check_dag_equivalence` directly rather than assuming pre-validated input. Cyclic `DiGraph` inputs cause `nx.transitive_reduction` to raise `nx.NetworkXError`; the acyclicity guard in `check_dag_equivalence` returns `False` before that point, and malformed inputs return `False` without raising ([P5](../glossary.md)).

Extends the T2.1 equivalence check (entity-set equality + edge-set equality after transitive reduction - see [`step_precedence` §7](step_precedence.md#7-equivalence-check)) with two additional scalar checks:

1. **Entity-set equality** - same step names. (T2.1)
2. **Edge-set equality after transitive reduction** - same partial order. (T2.1)
3. **Duration equality** - for every step $v$ in the entity set, $w_\text{orig}(v) = w_\text{extr}(v)$ (with `bool` explicitly rejected). Prose may paraphrase durations in words ("a three-hour task"); exact integer value must match.
4. **Deadline equality** - $D_\text{orig} = D_\text{extr}$ (with `None` and `bool` explicitly rejected).

No solver in the gate - all four checks are structural or scalar comparisons. A spec passing checks 1-2 but failing 3 or 4 defines a different scheduling problem: same topology, different metric constraints.

```python
def equivalence_check(self, spec_orig: dict, spec_extr: dict) -> bool:
    try:
        _validate_spec_schema(spec_orig)
        _validate_spec_schema(spec_extr)
    except (KeyError, TypeError, ValueError):
        return False

    # Check 1 (entity-set) and 2 (reduced edge-set) via shared helper
    if not check_dag_equivalence(spec_orig, spec_extr):
        return False

    dur_orig = spec_orig.get("durations")
    dur_extr = spec_extr.get("durations")
    if not isinstance(dur_orig, dict) or not isinstance(dur_extr, dict):
        return False
    if dur_orig.keys() != dur_extr.keys():
        return False

    # Check 3: duration type and value equality per step (prevent bool coercion)
    for v in dur_orig:
        d_o = dur_orig[v]
        d_e = dur_extr[v]
        if isinstance(d_o, bool) or isinstance(d_e, bool):
            return False
        if d_o != d_e:
            return False

    # Check 4: deadline presence, type, and equality (prevent None==None and bool coercion)
    dl_orig = spec_orig.get("deadline")
    dl_extr = spec_extr.get("deadline")
    if dl_orig is None or dl_extr is None:
        return False
    if isinstance(dl_orig, bool) or isinstance(dl_extr, bool):
        return False
    return dl_orig == dl_extr
```

**Why checks 3-4 are not absorbed by the graph gate.** Two specs with identical DAG structure but different durations or deadlines produce different `critical_path_length` values and different SAT/UNSAT outcomes. They are distinct puzzles. The equivalence check must reject them even though they share the same topology.

**Duration key-set guard.** Check 1 verifies entity name equality but does not itself constrain the keys of `durations`. Alongside the schema validator's `set(durations.keys()) != entity_set` check (code: `theories/critical_path_scheduling/solver.py:_validate_spec_schema`), the separate `dur_orig.keys() != dur_extr.keys()` guard provides defense-in-depth against extraneous keys in `durations` that the `for v in dur_orig:` loop would otherwise silently skip. Both checks are kept.

---

## References

- Kelley, J. E., Jr., & Walker, M. R. (1959). *Critical-path planning and scheduling*. In *Proceedings of the Eastern Joint IRE-AIEE-ACM Computer Conference*, 160–173. (Foundational formulation of the Critical Path Method (CPM) forward pass; see [§2](#2-critical-path).)
- Base DAG precedence model and order-theoretic references: [`step_precedence` §1–§2](step_precedence.md#2-dependency-graph) and [`step_precedence` References](step_precedence.md#references).
