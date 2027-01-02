# Design Rationale

Enduring architectural reasoning behind `cspgen` -- why the suite, interlock contracts, backward calibration, synthesis pipeline, and data generation rules are structured the way they are.

For operational details and CLI contracts, prefer live code, `python3 -m cspgen --schema`, [Pipeline Architecture](architecture.md), [CLI Architecture](cli_architecture.md), and the guides under [`docs/guides/`](guides/macro_dag_guide.md).

---

## 1. Design Philosophy & Positioning

### Jo-block composability

`cspgen` follows a gauge-block ("Jo-block") composability model: every theory unit is individually certified in polynomial time (or bounded cross-checked verification), and units compose through an acyclic [MacroDAG](guides/macro_dag_guide.md) whose certification survives composition. A composed puzzle carries both end-to-end parameter replay and single-unit-flip UNSAT isolation (TC4 [`single-unsat-core`]): flipping one targeted unit provably flips the composite verdict without hidden second defects.

### The accepted P-time trade-off

Most reasoning benchmarks exploit NP asymmetry (hard to solve, easy to verify). `cspgen` deliberately targets **polynomial-time decision and polynomial-time certification** on both sides across its structural core. Cheap certification implies cheap formal solving: raw specs alone will saturate strong models (especially models with tool access). Difficulty is instead controlled along two orthogonal axes:

1. **Prose extraction & distribution** (Template-First Cascade levels `L0`-`L2` and `adapt()` `L3`; higher implicit/multi-document tiers remain future scope).
2. **Multi-unit MacroDAG composition** (chaining heterogeneous theories across typed scalar and `ENTITY_SET` interlocks).

### Two use cases and certification-filter duality

The same round-trip certification loop (`wrap -> extract -> equivalence_check`) serves opposite roles depending on how `cspgen` is used:

- **Benchmark / evaluation use (`eval-pilot`, `analyze-eval`):** Measures prose extraction fidelity, twin-pair discrimination, hallucinated feasibility on UNSAT instances, and capability curves across parameterized **instance coordinates** `(theory_name, seed, target_params)`.
  - *Per-instance vs. per-template novelty:* Fresh seeds prevent memorizing exact instances, but classic templates (such as river crossing) still appear in pretraining corpora. Structural composition and parameterized sweeps matter more than raw puzzle novelty.
  - *Bare verdict scoring is weak:* Binary SAT/UNSAT accuracy has a 50% guess baseline and penalizes solvers that legitimately prove infeasibility. Certificate-based scoring (`verifiers/rlvr_reward.py`) addresses this directly.
  - *Extractor ceiling:* Round-trip certification discards or rewrites prose that the extractor fails to recover. For receivers stronger than the extractor, measured difficulty caps at the extractor's parsing ability. Decoupling prose generation via deterministic `L0`-`L2` templates (or an independent, stronger extractor) avoids conflating receiver and extractor ceilings.
- **Teacher / training-data use (`build-training-batch`, `audit-dataset`, `calibrate-batch`):** An AI agent invokes `cspgen` as a deterministic tool (`--schema`, `--json`, seeded reproducibility, strict failure on missing inputs rather than silent fallback). Here the certification filter is an **asset**: it guarantees label correctness before emitting SFT or RLVR records. When `ADAPT_MODEL` and `EXTRACT_MODEL` share the same model family, note that the teacher grades its own prose and cannot push curricula beyond what it can parse.

### Oversight boundary

The target operating boundary is: **the AI composes, the verifier certifies, and humans own the trust base and target distribution.**

- Automated callers may compose MacroDAGs, run generators, and invoke certification loops because verification is cheap and deterministic.
- Changes to the trust base (`theories/`, `verifiers/`, golden fixtures, catalog integrity) require human review -- a certificate proves consistency with the checker, not that the checker is sound.
- Target distributions, coverage goals, and non-triviality bounds stay human-specified to prevent yield-driven mode collapse toward trivially easy instances.

### Prior art context

Procedural generators with auto-verifiers (e.g., Reasoning Gym, Enigmata, SATBench, ZebraLogic) already cover seeded search-difficulty scaling. `cspgen` occupies a narrower niche combining: (1) minimal-defect SAT/UNSAT twin pairs, (2) polynomial structural UNSAT certificates and multi-solver consensus, (3) typed MacroDAG composition with composite twin verification, (4) a prose extraction level axis separate from search size, and (5) an agent-first CLI with `--schema` and unified `--json` envelopes.

---

## 2. Why the 8 Core Suite Theories (`T1`-`T3`)

### Three dyadic edge topologies

The Core Suite spans three fundamental dyadic (arity-2) edge topologies -- the three orthogonal ways pairs of entities can constrain each other:

| Axis | Topology | Mathematical core | Level 1 (atomic basis) | Level 2 (operational composites) |
|---|---|---|---|---|
| `T1` | Unoriented (symmetric) | Bipartite exclusion / vertex cover | `T1.1` [`bipartite_vertex_cover`](theories/bipartite_vertex_cover.md) | `T1.2` [`pair_exclusion`](theories/pair_exclusion.md), `T1.2b` [`weighted_exclusion`](theories/weighted_exclusion.md) |
| `T2` | Oriented (asymmetric) | DAG precedence / partial order | `T2.1` [`step_precedence`](theories/step_precedence.md) | `T2.2a` [`critical_path_scheduling`](theories/critical_path_scheduling.md), `T2.2b` [`parallel_workflow_cover`](theories/parallel_workflow_cover.md) |
| `T3` | Signed-involutive | Skew-symmetric implication graph | `T3.1` [`binary_clause_logic`](theories/binary_clause_logic.md) | `T3.2` [`temporal_clause_logic`](theories/temporal_clause_logic.md) |

Orthogonal axes compose multiplicatively rather than additively (yielding six directed pairwise axis compositions before even reaching multi-hop motifs).

### The arity-2 vs. arity-3 P/NP cliff and algebraic buffering

Across all three axes, stepping from dyadic (arity-2) to ternary (arity-3) constraints crosses the tractability cliff: 2-SAT -> 3-SAT, bipartite matching / 2-coloring -> 3D matching / 3-coloring, DAG precedence -> disjunctive scheduling. Each axis preserves polynomial tractability at Level 2 through a distinct algebraic buffer:

- **`T1`:** Total unimodularity and bipartite structure (Koenig's theorem equating minimum vertex cover and maximum matching).
- **`T2`:** Acyclicity (topological sorting, longest-path DP, and Dilworth's theorem via comparability bipartite matching).
- **`T3`:** Contrapositive involution (if `A -> B` then `not B -> not A`), keeping 2-SAT linear-time via Tarjan SCC.

### Admission criteria and distinctness guard

Every Core Suite theory satisfies four admission criteria (see individual theory references and `tests/meta/test_code_invariants.py`):

1. **Tractability:** Polynomial decision in the structural core (for `pair_exclusion`, structural `tau(G)` and Csorba deadlock checks are polynomial; the operational river-crossing layer is bounded state-space search).
2. **Minimal solver dependencies:** Pure NetworkX / stdlib in the structural core (external solvers such as Z3 or Clingo are reserved for operational search and independent cross-checking).
3. **Compact UNSAT certificate:** Grounded in Min-Max duality (matching, directed cycle, antichain, min-cut, SCC polarity collapse), verifiable in polynomial time without re-running search.
4. **Polynomial, solver-free equivalence check:** Normalizes surface naming/order drift (graph isomorphism, transitive reduction, or propositional renaming) to verify prose extraction round-trips without invoking a solver.

A **distinctness guard** rejects syntactic reformulations of an existing theory (for example, `bipartite_assignment` reduces directly to bipartite matching already covered by `T1`).

### Naming and framing rationale

- **`binary_clause_logic` (`T3.1`):** Avoids "implication logic" (risks collapsing to Horn clauses without bare disjunctions) and avoids "knights and knaves" (reduces to XOR-SAT / parity and drops general disjunctive clauses).
- **`pair_exclusion` (`T1.2`):** Retained as a stable module/CLI identifier; conceptually it models *constrained reachability / reconfiguration exclusion* where a bipartite conflict graph bounds legal state transitions.

### Suite boundary and negative exemplars

- **Excluded reductions:** `interval_concurrency` reduces directly to `T2.2b` (Dilworth chain cover); `eulerian_traversal` reduces to local vertex-degree parity rather than global constraint propagation.
- **Visual Suite boundary:** Diagram-native spatial/topological theories belong outside the 3 prose-native Core Suite axes (`T1`-`T3`); they are not part of current `THEORY_REGISTRY` or `INTERLOCK_REGISTRY`.
- **Canonical negative exemplar -- Jealous Husbands:** Adding couple-escort constraints dynamically couples all three axes into an arity-3 clause (`not W_i or not H_j or H_i`). That breaks static `T3`, leaks solution phases if forced into `T2`, breaks single-pass interlocks, and leaves the polynomial core. The Core Suite perimeter is defined by theorem, not preference.

---

## 3. Why MacroDAG Interlock Contracts Are Designed This Way

### Inline typed slug IR

MacroDAG edges use compact inline slugs of the form `u{id}:T{axis}.{level}{variant?}.{port?}` (see [MacroDAG Guide](guides/macro_dag_guide.md)). Slugs live in a finite static type space, stay readable on a single line for diffs and ablations, allow unambiguous `split(".")` parsing, and encode port direction directly via casing: **`UpperSnakeCase`** for out-ports (`Min_solution_steps`, `Antichain_size`) and **`snake_case`** for in-ports (`deadline`, `capacity`, `workers`). Mnemonic-axis validation ensures the slot matches the registered theory.

### Compile-time dimensional typing

Python types (`int`, `float`) cannot distinguish a crossing count from a worker count or a multiplicity. `theories/dimensions.py` defines a closed 8-primitive `Dimension` enum and `DIMENSION_COMPATIBILITY` matrix enforced by `validate_inline_edge_list()` (`theories/interlock.py`):

- Identity bindings (same dimension) require no causal bridge token.
- Permitted cross-dimensional bindings (`STEP_COUNT -> TEMPORAL_BUDGET`, `CARDINALITY -> SPATIAL_CAPACITY`, `ORDERED_SEQUENCE -> ENTITY_SET`) may omit `causal_primitive` at Stage 1 and require a non-empty `causal_primitive` at Stage 2 prose rendering.
- `DIMENSION_COMPATIBILITY` acts as a **safety blocker** against incoherent bindings, not a universal semantic guarantee.
- `MULTIPLICITY` (e.g., `N_paths`) never appears as a source dimension: there is no grounded downstream driving role for solution multiplicity.

### Separating Stage 1 math from Stage 2 narrative

`InjectContract` separates the Stage 1 integer affine transform (`y = scale * x + offset`) from the Stage 2 `causal_primitive` key. Live rendering in `prose/macro_dag_render.py` (`_BRIDGE_INTROS`) implements seven primitives: `TIME_CONSUMPTION`, `BUDGET_CONSUMPTION`, `CAPACITY_ALLOCATION`, `POPULATION_CAPACITY`, `SEQUENTIAL_HANDOFF`, `SUBSET_ACTIVATION`, and `CRITICAL_SUBSET`. Stage 1 stays purely numerical; Stage 2 translates those tokens into domain-appropriate causal prose bridges.

### Sign semantics and `ENTITY_SET` projection

- **`scale == 0` is rejected:** A zero slope severs the causal dependency between upstream and downstream units.
- **`scale < 0` is supported:** Negative slopes model resource drawdown (such as consuming a shared budget) and invert the feasibility direction -- turning a downstream lower-bound requirement into an upstream upper-bound requirement during backward calibration.
- **`ENTITY_SET` projection (`scale=1, offset=0`):** Implemented in `theories/interlock.py::_inject_entity_set()` as **induced-subgraph projection** over a pre-specified supergraph. This guarantees referential closure on subset-selection edges without requiring complex two-phase forward entity synthesis.

### Composition invariants and failure isolation

`validate_inline_edge_list()` checks slug syntax, type consistency, port casing, mnemonic-axis alignment, registry membership, port existence, dimension compatibility, the unit `ENTITY_SET` transform, and in-port disjointness. At the graph level:

- **In-port disjointness:** Incoming fan-in edges at a node must target distinct in-ports, preventing implicit arity-3 collisions on a single parameter.
- **Acyclic MacroDAG:** Verified via `nx.is_directed_acyclic_graph`, keeping execution linear in the unit graph.
- **Single-pass interlock:** An inject adapter must run in one pass without search or backtracking; otherwise it hides an NP-time unit and belongs in `theories/`.
- **TC4 [`single-unsat-core`] isolation:** Each UNSAT twin isolates one defect. Motifs prone to ambiguous multi-core failures (such as Crown/W-shape patterns) are excluded from the benchmark suite policy, and `fixed_spec` twins share identical upstream specs outside the target path.
- **Graph-intrinsic vs. `None`-sentinel UNSAT out-ports:** Some ports remain well-defined even when a unit fails its scalar bound (e.g., `T1.1.Vertex_cover_size`), while UNSAT-gated ports (e.g., `T1.2.Min_solution_steps`, `T1.2b.Cut_weight`) emit `None` and raise `UpstreamUnsatError` to halt forward evaluation cleanly.

### Passive relay saturation risk

In TC4 [`single-unsat-core`] sink-local pairs, an upstream unit that passes a value passively can sometimes be bypassed by solving the sink alone. Three structural mitigations address this: (1) `upstream_induced` UNSAT pairs where the fault originates upstream, (2) intermediate-value emission / diagnostic checks, and (3) twin segregation across contexts during training/evaluation.

---

## 4. Backward Calibration, Monotonicity, and Controlled Slack/Deficit

### Upward monotonicity and `ThresholdProtocol`

Metric theories follow a uniform upward-monotonicity convention: `bound >= threshold` is SAT, and `bound < threshold` is UNSAT. `ThresholdProtocol` (`target_threshold(in_port)` in `theories/base.py`) queries the unit's Min-Max dual directly instead of searching over candidate bounds.

### Reverse topological sweep and interval inversion

`MacroDAG.backward_bounds()` and `MacroDAG.backward_targets()` (`theories/macro_dag.py`) propagate required constraints backward from terminal sinks in reverse topological order:

- Positive-scale edges induce lower bounds via ceiling division; negative-scale edges induce upper bounds via floor division.
- Fan-out nodes intersect all incoming constraints (`max` of lower bounds, `min` of upper bounds), failing fast if `lo > hi`.
- Under training calibration (`--mode training`), sink-side `sink_slack` (`k_eff = k_star + sink_slack`) and `deficit` (`k_unsat = k_star - deficit`) are applied **before** edge inversion, accounting for `|scale| > 1` stepping, `T1.2` odd-parity alignment, `x_sat` anti-shortcut pinning, and fan-out sibling safety.
- **Why non-passive `T1.2` intermediates reject positive downstream slack:** `T1.2`'s `Min_solution_steps` (`L_min`) depends functionally on its `capacity` input rather than passing through passively, and there is no general closed-form inverse `required_input_for_target()` on `TheoryBase`. Rejecting positive downstream slack behind scalar-emitting `T1.2` intermediates prevents silent miscalibration.

### Gate 4 [`nontriviality-cliff`] non-triviality cliffs

Benchmark mode defaults to sharp transitions (`slack=0, deficit=1`). Training and curriculum modes optionally introduce positive slack and larger deficits, which risks emitting trivially solvable or trivially impossible bounds. Opt-in **Gate 4 [`nontriviality-cliff`]** (`verifiers/gates.py`) enforces the sandwich invariant:

```text
L_triv <= B_unsat < theta <= B_sat < U_triv
```

This rejects both trivially SAT instances (e.g., per-component 2-coloring capacity bounds or serial duration sums) and trivially UNSAT instances (e.g., single-edge or single-task budget violations).

### Connected split-cover insight (`T1.1` / `T1.2`)

Planting edges on only one side leaves zero slack headroom (`tau = min(|L|, |R|)`). Even a split cover ($L_1, R_1, L_2, R_2$) fails Gate 4 [`nontriviality-cliff`] if left disconnected, because per-component 2-coloring trivially matches `tau`. Adding bridge edge(s) across $L_1 \times R_1$ keeps the graph connected and preserves exact `tau` while opening a valid non-trivial slack window.

---

## 5. Backward Synthesis, Exact Certificates, and Dual-Solver Cross-Checking

### Why backward synthesis and exact certificates

Forward random sampling wastes budget in trivial or unsolvable regions. Backward synthesizers target the desired threshold directly and emit self-contained witnesses:

- **Pure-Python replay validators** (`theories/<theory>/replay_validator.py`) verify SAT witnesses independently of whichever solver produced them.
- **Min-Max dual UNSAT certificates** (matching, cycle, antichain, min-cut, SCC collapse, Csorba bipartite min-cut prefilter) certify UNSAT without trusting a single solver's exhaustion claim.
- **Multi-solver consensus** (`Z3+BFS`, `NetworkX`, `Clingo/ASP` for `pair_exclusion`; `NetworkX` + stdlib `graphlib` for `step_precedence`; independent `certifying_verifier.py` modules for 6 of 8 theories) catches silent encoding bugs across distinct solver paradigms.

### Why `graph6` is catalog-only

`graph6` appears in `pair_exclusion` exhaustive catalogs (`catalogs/pair_exclusion/annotated_n*.json`) for compact storage, never in certified puzzle specs. It is a redundant secondary encoding that supports only undirected graphs and cannot represent directed (`T2`) or signed Boolean (`T3`) specs uniformly.

### Six enduring backward-synthesizer lessons

1. **Bracket inside the phase-transition zone:** Uniform edge density wastes most proposals on trivially sparse or dense graphs; sample inside the critical density window around the target threshold.
2. **Return directional rejection signals:** Distinguish `too_dense` from `too_sparse` so rejected candidates steer the next proposal instead of triggering blind restarts.
3. **Guard expensive checks with $O(V + E)$ necessary conditions:** Filter obvious structural failures before calling #P, matching, or BMC subroutines.
4. **Validate entity membership explicitly:** Graph libraries such as NetworkX silently create ghost nodes on unknown edge endpoints; check declared entities and duplicates before graph construction.
5. **Couple sliding bounds:** When tightening or pruning moves upper and lower bounds together, couple updates to prevent silent `[lo, hi]` inversion.
6. **Keep prefilters metadata-aware:** Honor optional target metadata when supplied by synthesizers, while degrading cleanly on external specs that omit generator metadata.

---

## 6. Data-Property Principles for Training & Evaluation

Operational details and export formats live in the [Training Dataset Guide](guides/training_dataset_guide.md). Five principles guide dataset generation:

- **Tight, verifiable structure:** Pair every task with deterministic SAT/UNSAT certificates rather than bare binary labels.
- **Orthogonal multi-theory diversity:** Cover all 8 Core Suite theories and 9 topology motifs (10 training motifs including `negative_scale`) so models cannot overfit a single puzzle family.
- **Decomposable curriculum:** Scale from single-unit `L0` templates to multi-unit `MacroDAG` compositions with controlled `slack` and `deficit` calibrated via Gate 4 [`nontriviality-cliff`] cliffs.
- **Separate SFT formatting from RLVR generalization:** Use SFT shards to stabilize structured reasoning/output format; rely on RLVR certificate scoring (`verifiers/rlvr_reward.py`) and non-adjacent twin splits (`shuffled`, `separate_shards`) to eliminate shortcutting.
- **Evaluate transfer outside synthetic templates:** Track capability curves across instance coordinates and treat template-level memorization separately from instance-level contamination.

### Five operational pitfalls

1. **Template overfitting:** Repeatedly training on a small deterministic template grammar causes models to memorize surface phrasing rather than general constraint solving. Keep synthetic `cspgen` shards to a bounded slice (typically 5%-20%) of a broader reasoning mixture.
2. **GRPO zero-gradient collapse:** When a prompt group produces all-fail (`< 10%` pass rate) or all-pass (`> 90%`) completions, group-relative advantage vanishes and training stalls. Run `eval-pilot` first and calibrate puzzle difficulty into the 30%-70% band with `calibrate-batch`, leaving prose levels alone (see [Training Dataset Guide](guides/training_dataset_guide.md#8-calibration--research-recipes)).
3. **Bare-verdict gaming:** Verdict-only SAT/UNSAT labels reward 50% guessing. Enable `--require-unsat-cert` for RLVR; under `score_completion(..., shaped=True)`, bare-verdict guesses lacking a valid witness or UNSAT certificate cap at `<= 0.30`.
4. **Single-theory or UNSAT polarity imbalance:** Over-representing one theory family or polarity skews learned heuristics. Inspect `audit-dataset` slice histograms and treat `sat_unsat_imbalance` warnings as calibration gates.
5. **In-distribution vs. external OOD evaluation:** `DedupIndex` prevents instance-level leakage against held-out specs, not surface-template memorization. Always verify downstream gains on external OOD reasoning suites alongside `cspgen eval-pilot`.
