# Pipeline Architecture

Two independent stages. The certified spec is a valid terminal output of Stage 1 and the required input to Stage 2.

---

## Stage 1 -- Symbolic Scaffolding

The two build phases share one pipeline. The **1-unit baseline** certifies a single theory unit on its own -- it exercises every layer except the interlock. The **N-unit `MacroDAG` expansion** reuses the same `TheoryBase` units and chains arbitrary acyclic DAGs of theories (`22` skeletons / `44` benchmark twins across `9` topology motifs, or `10` training motifs including `negative_scale`, in `configs/macro_dag/` and `generated/macro_dag/`) via typed `InjectContract` edges. See [MacroDAG Guide](guides/macro_dag_guide.md) and [Design Rationale](design_rationale.md).

### Baseline -- 1-unit (pair-exclusion)

One theory, one predation graph `G`. The contrastive dyad is a single puzzle at two capacities: the **SAT twin** at `cap = tau(G)` and the **UNSAT twin** at `cap = tau(G) - 1`. The twins differ by exactly one constraint -- the capacity -- and there is no interlock.

Input: desired properties. Output: certified spec + formal record.

```mermaid
flowchart TB
    PROPS["Desired properties<br>(L_min · N_paths · SAT/UNSAT · tau(G))"]

    subgraph GEN_LOOP["Generator -- reverse-calibration proposal"]
        direction LR
        TOPO["Propose predation graph G<br>(topology + N objects)"]
        THR["tau(G) sets threshold k<br>twins: cap=k SAT, cap=k-1 UNSAT"]
        TOPO --> THR
    end

    TAU["tau(G) pre-filter<br>Koenig / bipartite matching<br>polynomial -- no solver needed"]

    subgraph VLAYER["Verifier layer"]
        direction TB
        Z3["Z3 BMC  (primary)<br>-> SAT certificate<br>-> L_min, N_paths"]
    end

    FILT["3-part filter<br>SAT twin SAT · UNSAT twin UNSAT<br>single minimal defect"]
    CERT_SPEC[/"Certified spec<br>+ formal record"/]

    PROPS --> GEN_LOOP
    GEN_LOOP -->|"candidate graph G"| TAU
    TAU -->|"tau(G) != requested threshold -- reject"| GEN_LOOP
    TAU -->|"tau(G) = requested threshold"| VLAYER
    TAU -.->|"cap=k-1 < tau(G): structural UNSAT proof -- cross-checks Z3"| Z3
    VLAYER --> FILT
    FILT -->|"filter fails -- reject"| GEN_LOOP
    FILT -->|"all three pass"| CERT_SPEC
```

`tau(G)` is the minimum vertex cover of the predation graph `G`, computable in polynomial time on bipartite `G` via Koenig's theorem. Bipartiteness is checked first (O(V+E)); a non-bipartite `G` is rejected before the matching is computed. It is the capacity threshold: any boat capacity below `tau(G)` is structurally UNSAT, provable without running the solver -- which is what lets it serve both as the generator's pre-filter and as the independent cross-check on Z3's UNSAT certificate. The two roles act on different operands and never collide: as a **pre-filter** tau(G) is compared to the *requested threshold* to accept or reject the proposed graph `G`; as a **cross-check** the accepted graph's *lower twin capacity* (`tau(G) - 1`) is compared to tau(G) to prove that twin UNSAT. One computed value, two comparisons at different stages.

**Theory boundary -- non-bipartite predation.** The bipartite assumption is load-bearing throughout pair_exclusion: every polynomial shortcut depends on it. A non-bipartite predation graph would constitute a distinct theory, not an extension of pair_exclusion, for the following reasons:

| Component | pair_exclusion (bipartite) | non-bipartite theory |
|---|---|---|
| tau(G) pre-filter | Polynomial -- Koenig / bipartite matching | Unavailable -- vertex cover is NP-hard on general graphs |
| `is_alcuin_deadlocked` | Exact polynomial-time Csorba §7.2 bipartite $s$-$t$ min-cut check in `theories/pair_exclusion/prefilter.py` (`0 FP`, `0 FN` for all `tau >= 1` and all `n`), plus dual max-flow UNSAT certificate helpers (`alcuin_deadlock_certificate`, `verify_alcuin_deadlock_certificate`), verified across all `7,037` `tau >= 1` `annotated_n4..n10.json` entries, `63` previously missed Tier-1 deadlock cases, and seeded `solve_nx` sweeps (`tests/theories/pair_exclusion/test_csorba_deadlock.py`). Companion Lean 4 proofs formalize Theorem 3.1 + bipartite algebraic reductions for all `tau >= 1` and unconditional soundness of the prior 3-tier heuristic. | No equivalent; solver must decide UNSAT |
| Slack Ladder Principle | Confirmed exact classifier for $\neg\text{deadlocked}$ entries ($n \le 10$); reduced in Lean 4 to `FwdNonempty` (modulo §7.2 step 3 `Safe G left` spec fix) | Depends on tau(G) pre-filter; loses all confirmed tiers |
| Classification table | Complete for n<=9; certified for most entries at n<=10 | Must be rebuilt from scratch |
| Three-solver pipeline, gates, BFS, Z3 | -- | Retained unchanged -- all theory-agnostic |

The polynomial pre-filter gap means the generator falls back entirely to the solver for candidate rejection (see **② generators/** below). This is architecturally valid -- the pipeline supports it -- but throughput drops significantly and the structural pre-filter value (O(1)-O(polynomial) rewrite rules that eliminate solver calls) is lost entirely.

**Note on K3 (triangle).** Triangle K3 has `tau(G) = 2`, but it is an odd cycle and therefore **non-bipartite**. `tau(G) = 2` cannot be computed via Koenig's theorem -- it requires general vertex-cover solving or exhaustive subset search. K3 belongs outside bipartite `pair_exclusion`.

The generator runs under a fixed proposal budget. If no candidate clears all three gates within the budget, the requested properties are reported infeasible -- the loop does not run unbounded.

The certified spec can be used directly: ablation tables, benchmark records, SAT/UNSAT probes, formal record values. Stage 2 is optional.

#### Gates (1-unit)

Run in order; each gate is a rejection condition returning a signal to the generator:

| Gate | Condition | Failure signal |
|---|---|---|
| Pre | `start` and `goal` are both valid states under the theory's structural constraints (P-time check, no solver) | Start or goal violates theory constraints -- spec is malformed; re-propose |
| 1 | SAT twin (`cap = tau(G)`) is SAT | SAT twin returned UNSAT -- candidate inconsistent; re-propose |
| 2 | UNSAT twin (`cap = tau(G) - 1`) is UNSAT | UNSAT twin returned SAT -- twin construction may be incorrect for this spec; re-propose |
| 3 | UNSAT twin is UNSAT solely due to the capacity constraint -- verified by running the solver on the UNSAT twin at `capacity = len(objects)` (trivial upper bound) and asserting SAT | UNSAT twin is UNSAT even at unconstrained capacity -- goal is structurally unreachable regardless of capacity (e.g. disconnected target, escort unable to cross); re-propose G |

Gate 2 is cross-checked structurally: `cap = tau(G) - 1 < tau(G)` is an UNSAT proof independent of Z3.

Gate 3 is the minimal-defect check: the capacity must be the *only* constraint separating the twins. It verifies this by running the solver on the UNSAT twin at `capacity = len(objects)` (a trivial upper bound -- no crossing can require more objects than exist) and asserting the result is SAT. If the UNSAT twin remains UNSAT even with unconstrained capacity, the goal state is structurally unreachable for a reason independent of capacity -- e.g. the escort cannot reach the goal bank under the predation rules, or the goal state is disconnected from start in the transition graph. Gate 1 does not catch this: it confirms the SAT twin is SAT at `cap = tau(G)`, but does not prove the UNSAT twin would become SAT if capacity were raised. Implementing Gate 3 as "set cap back to tau(G) and assert SAT" is a tautology -- it always passes because Gate 1 already established that result.

### Expansion -- N-unit `MacroDAG` composition

The `MacroDAG` pipeline (`theories/macro_dag.py`, `theories/interlock.py`, `theories/dimensions.py`) reuses the same `TheoryBase` units and adds typed `InjectContract` edges so arbitrary acyclic DAGs of theories compose without changing individual theory solvers. Each edge either transforms a scalar out-port via an integer affine map (`y = scale * x + offset`, `scale != 0`) or projects an `ENTITY_SET` induced subgraph (`scale=1, offset=0`).

`INTERLOCK_REGISTRY` (`theories/interlock_registry.py`) covers all **8 Core Suite theories** (`T1.1`, `T1.2`, `T1.2b`, `T2.1`, `T2.2a`, `T2.2b`, `T3.1`, `T3.2`). Arbitrary N-unit chains, fan-in/fan-out, diamond, and hourglass motifs are built and verified across `22` skeletons (`configs/macro_dag/`) and `44` benchmark twins (`generated/macro_dag/`). See [MacroDAG Guide](guides/macro_dag_guide.md) for the full contract table and backward calibration math.

### Module abstraction

The 2-unit expansion expressed at module-boundary level. The concrete tools (Z3, tau(G)) become implementation details inside named modules; the interlock becomes a first-class architectural layer. This view is theory-agnostic -- tau(G) and capacity are pair-exclusion specifics that live inside `② generators/` and `③ theories/`, not at the pipeline level. The 1-unit baseline is this same pipeline with the ④ interlocks layer removed and the two `theories/` nodes collapsed to one.

```mermaid
flowchart LR
    PROPS(["① Desired properties"])

    subgraph GENS["② generators/"]
        BSY["backward_synthesizer"]
    end

    T1["③ theories/  U1"]

    subgraph ILBOX["④ interlocks/"]
        ILC["interlock"]
    end

    T2["⑤ theories/  U2"]

    subgraph VER["⑥ verifiers/"]
        direction TB
        GATE["gates.py"]
        RV["theory.validate_witness"]
        TC4["TC4 isolation / Gate 4 cliffs"]
        GATE --> RV
        GATE --> TC4
    end

    CERT(["⑦ Certified math wireframe"])

    PROPS --> GENS
    GENS -->|"candidate spec"| T1
    T1 -->|"model_U1"| ILC
    ILC -->|"spec_U2"| T2
    T1 -->|"U1 record"| GATE
    T2 -->|"U2 record"| GATE
    GATE -->|"↺ failing gate #"| GENS
    GATE -->|"pass"| CERT
```

#### ① Desired properties
Target values the generator is optimised toward. `SAT/UNSAT` is universal; `L_min` and `N_paths` are pair-exclusion (path-planning) metrics -- a theory whose models are static assignments rather than paths supplies its own structural targets in their place. `tau(G)` is the pair-exclusion pre-filter target.

#### ② generators/ -- `backward_synthesizer`
Targets the critical threshold of U2 and back-propagates to engineer a U1 spec that forces that deficit. (At 1 unit there is no U2: the same module reverse-calibrates topology -> tau(G) with no cross-unit back-propagation.) Polynomial pre-filtering before any solver runs is a general principle, not a pair-exclusion detail -- a theory-specific structural invariant discards impossible candidates cheaply. For pair-exclusion that invariant is tau(G) (Koenig / bipartite matching); a theory with no polynomial equivalent falls back to the solver, trading throughput for coverage.

#### ③⑤ theories/ (one instance per unit)
Each instance implements `theories/base.py`. Runs the domain-specific solver for its unit; produces two outputs: a `model` object (consumed by `④`) and a formal record (consumed by `⑥`). The theory is substitutable -- adding a new logic type requires one new file in `theories/`, no changes elsewhere.

#### ④ interlocks/ -- interlock
Translates the U1 solved model into U2's input spec via one of three adapter types:
- `scalar_binding` -- integer/boolean value injection (e.g. `capacity = k`)
- `state_mapping` -- domain translation (e.g. `Knight -> Bank 'L'`)
- `state_mutation` -- consumptive resource subtraction; linear logic semantics; apply exactly once

**Single-pass criterion:** a clean interlock is computable single-pass -- no loops, no backtracking, no search. If it needs any of those it is a hidden unit (NP-time) and must be promoted to a `theories/` unit. The single-pass test is what enforces `state_mutation`'s exactly-once discipline; without it the interlock can silently drop or repeat a mutation, and the corruption surfaces only at a downstream gate -- if at all.

#### ⑥ verifiers/
- `gates.py` -- runs Pre-gate (boundary validation via `valid_state`), Gate 1 (SAT twin SAT), Gate 2 (UNSAT twin UNSAT), Gate 3 (`make_unconstrained` minimal-defect check confirming the distinguishing constraint alone caused UNSAT), and optional Gate 4 (`_run_gate4_nontriviality` scalar cliff checks: `L_triv <= B_unsat < theta <= B_sat < U_triv`, enabled via `--check-nontriviality`).
- `theory.validate_witness` -- P-time pure-Python witness replay (`theories/<theory>/replay_validator.py`), independent of the solver, run on SAT witnesses before certification.
- **MacroDAG TC4 single-core isolation** -- enforced in `scripts/macro_dag/synthesize_dag.py` and `tools/verify_puzzle.py` by verifying that every UNSAT twin carries a single isolated unit failure matching its target defect path while upstream specs remain identical across twins.

The coupling is asymmetric: `verifiers/` can stand alone; `generators/` cannot -- the verifier is its only validation path. Gate rejections carry structured failure signals so callers know whether to re-propose a candidate, adjust threshold calibration, or tighten/loosen constraints.

#### ⑦ Certified math wireframe
A contrastive dyad. At 1 unit: a matched SAT/UNSAT twin pair differing by one minimal constraint (e.g., `cap = tau(G)` vs. `cap = tau(G) - 1`). At N units (`MacroDAG`): a full DAG where flipping one target unit flips the composite verdict cleanly with end-to-end parameter replay. Valid terminal output on its own, and input to Stage 2.

---

What this view adds over the concrete diagram:

| Element | Concrete diagram | Module abstraction |
|---|---|---|
| Proposal strategy | Reverse-calibration (topology -> tau(G) threshold at 1 unit; U2 -> U1 at 2) | `generators/backward_synthesizer` -- substitutable with any sampler |
| Solvers | Z3 BMC named explicitly | `theories/` instances -- any solver implementing the base class |
| Unit bridge | Implicit (single-unit only) | `interlocks/` as a named layer -- scalar, state-mapping, or state-mutation |
| Pre-filter | tau(G) as a standalone node | Edge label inside `generators/` -- implementation detail of the sampler |
| Verification | Named Z3 node | `verifiers/gates · replay · TC4 / Gate 4` -- same gates, module-level address |

The two `theories/` nodes are separate instances of the same base class (`theories/base.py`), not different modules. A new logic theory (e.g. LTL) requires one new file in `theories/` and zero changes elsewhere.

---

## Solver verification

All **8 Core Suite theories** have consensus verifiers registered in `theories/registry.py` (`THEORY_REGISTRY`), dispatched automatically by `python3 -m cspgen verify` and `tools/verify_puzzle.py`. Six of the eight theories also ship standalone `certifying_verifier.py` modules (`verify_candidate`) implementing independent pure-Python verification layers. See [Verifier Patterns Guide](guides/verifier_patterns_guide.md).

Independent multi-solver cross-checks are implemented for:
- **`pair_exclusion` (`T1.2`):** Z3+BFS (primary, every `solve()` call), Koenig `tau(G)` structural UNSAT proof, NetworkX state-graph solver (`theories/pair_exclusion/solver_nx.py`, `--cross-check`), and Clingo/ASP solver (`theories/pair_exclusion/solver_asp.py`, `--cross-check-asp`). Disagreement is a hard rejection, never a silent pass.
- **`step_precedence` (`T2.1`):** NetworkX topological sort (primary) and stdlib `graphlib` + bitmask DP (`theories/step_precedence/solver_graphlib.py`, `--cross-check`).

```mermaid
flowchart TB
    SPEC["Candidate spec"]
    SPEC --> SA["Solver A -- primary<br>Z3 BMC + BFS -> SAT, L_min, N_paths"]
    SPEC --> SB["Solver B -- structural<br>tau(G) proof -> UNSAT certificate"]
    SPEC --> SC["Solver C -- NetworkX<br>state-graph -> SAT, L_min, N_paths"]
    SPEC --> SD["Solver D -- Clingo/ASP<br>declarative rules -> SAT, L_min, N_paths"]
    SA --> CMP{"All agree?"}
    SB --> CMP
    SC --> CMP
    SD --> CMP
    CMP -->|"yes"| CERT["Certified result"]
    CMP -->|"no"| FLAG["Disagreement -- reject, do not certify"]
```

The `solver_agreement` field in catalog entries records which engines ran and agreed.

---

## Stage 2 -- Prose Cascade (Template-First)

Stage 2 converts certified specs into natural-language prose and verifies round-trip fidelity via theory-supplied `equivalence_check(spec_orig, spec_extr) -> bool`. Full operational details live in [Two-Path Prose Guide](guides/two_path_prose_guide.md).

```mermaid
flowchart TB
    CERT_SPEC[/"Certified spec<br>(from Stage 1)"/]
    TMPL["Deterministic template renderer<br>L0-L2 ($0 wrap cost, offline)"]
    ADAPT["Optional LLM adapt()<br>L3 + bounded repair (requires .[llm])"]
    LLM_E["LLM extractor (temperature=0.0)<br>NL prose -> extracted spec"]
    ISO["Equivalence check<br>theory-supplied, polynomial, solver-free"]
    RET{{"Pass?"}}
    CERT_P[/"Certified prose"/]

    CERT_SPEC --> TMPL
    TMPL -->|"target L0-L2"| CERT_P
    TMPL -->|"target L3"| ADAPT
    ADAPT --> LLM_E
    LLM_E --> ISO
    ISO --> RET
    RET -->|"No -- repair / degrade to L0 floor"| ADAPT
    RET -->|"Yes"| CERT_P
```

#### Template-First Cascade (`prose/certify_prose.py`, `prose/renderers/`, `prose/macro_dag_render.py`)
- **`L0`-`L2` (deterministic, offline, `$0` wrap cost):** Template renderers generate domain-themed prose (`--theme`) and optional identifier substitution (`--vocab` on `step_precedence`) across all 8 Core Suite theories and N-unit `MacroDAG`s (`explicit` and `latent` causal bridges).
- **`L3` (optional LLM `adapt()`):** `run_adapt_phase()` adapts the deterministic base prose via `prose/adapt_prompts.py` and `prose/prompts/<theory>/adapt_exemplar.txt`, with bounded semantic repair (`--max-adapt-attempts`, default `2`). In default `--wrap-mode cascade`, exhausting retries degrades cleanly to the deterministic `L0` floor (exit code `2`, or `0` with `--accept-degraded`).
- **Entry points:** `run_cascade()`, `run_template_phase()`, `run_adapt_phase()`, and CLI stages `certify-prose`, `certify-prose-dag`, and `batch-prose`.
- **Single-spec certification & future tiers:** Stage 2 certifies individual specs; UNSAT twins are derived analytically in Stage 1. Implicit dyad wrapping and higher distribution levels (`L4`-`L8` with exception propagation, implicit entailment, conditional constraints, and multi-document overrides) remain future design scope; see [Prose Difficulty](prose_difficulty.md).

#### Equivalence check
The equivalence check is a theory-supplied contract: `equivalence_check(spec_orig, spec_extr) -> bool`. For `pair_exclusion` it is **conflict-graph isomorphism plus capacity equality plus role verification under the isomorphism** -- `nx.is_isomorphic` on the two predation graphs, `k_extr == k_orig`, and -- under the bijection witnessing the isomorphism -- `escort`, `start`, and `goal` roles match. Isomorphism absorbs naming drift while role checks catch permutations that preserve topology but change the puzzle. Other theories apply their corresponding solver-free normalizations (transitive reduction for `T2`, propositional renaming for `T3`). No solver runs in Stage 2.

---

## Key boundaries

| Boundary | What it enforces |
|---|---|
| `tau(G)` pre-filter | Prunes candidates before Z3 runs -- no solver overhead for structurally impossible specs |
| Z3 primary / `tau(G)` cross-check | Z3 produces the SAT certificate and path metrics (`L_min`, `N_paths`); `tau(G)` proves the UNSAT twin structurally (`capacity < tau(G)`) |
| Minimal-defect & Gate 4 filter | Confirms SAT twin SAT, UNSAT twin UNSAT, Gate 3 unconstrained SAT (single distinguishing defect), and optional Gate 4 non-triviality cliffs |
| TC4 MacroDAG isolation | Ensures composed UNSAT twins isolate a single target unit failure with identical upstream specs |
| Equivalence check | Theory-supplied, polynomial, solver-free `equivalence_check(spec_orig, spec_extr)` |
| Bounded repair / cascade floor | Limits LLM `adapt()` repair attempts and falls back cleanly to deterministic `L0` in `cascade` mode |

## Known limitations

- **Equivalence is only as complete as the compared object.** A semantically wrong extraction that preserves a theory's equivalence relation would still pass.
- **Correlated LLM drift.** If `adapt()` and `extract()` share the same model family and invert the same corrupted phrasing back to the original spec, round-trip certification passes despite flawed prose.
- **Z3 is the sole trust anchor for `pair_exclusion` SAT without cross-check.** Running `--cross-check` (`solver_nx.py`) or `--cross-check-asp` (`solver_asp.py`) adds independent solver consensus; no DRAT/Alethe proof checker is wired in.
- **Certification-filter ceiling.** On `L3`, round-trip certification keeps only prose the extractor can recover (see [Design Rationale](design_rationale.md#two-use-cases-and-certification-filter-duality)).

## Current Scope & Related Docs

- **Core Suite (`8 / 8` theories):** `bipartite_vertex_cover`, `pair_exclusion`, `weighted_exclusion`, `step_precedence`, `critical_path_scheduling`, `parallel_workflow_cover`, `binary_clause_logic`, `temporal_clause_logic`.
- **MacroDAG (`22` skeletons / `44` twins):** Full contract table and calibration workflow in [MacroDAG Guide](guides/macro_dag_guide.md).
- **CLI & manifest (`12` subcommands):** [CLI Architecture](cli_architecture.md) and `python3 -m cspgen --schema`.
- **Prose cascade (`L0`-`L3`):** [Two-Path Prose Guide](guides/two_path_prose_guide.md) and [Prose Difficulty](prose_difficulty.md) (`L4`-`L8` conceptual roadmap).
- **Receiver evaluation & forensics:** [Receiver Evaluation Guide](guides/receiver_eval_guide.md).
- **Training datasets & RLVR auditing:** [Training Dataset Guide](guides/training_dataset_guide.md).
- **Enduring architectural reasoning:** [Design Rationale](design_rationale.md).
- **`_prose_evaluation: false` marker:** Marks canonical memorized puzzles in `specs/` so evaluation suites separate recall from extraction fidelity.

