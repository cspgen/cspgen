# Pipeline Architecture

`docs/architecture.md` is a thin structural map of how the live 5-layer `cspgen` codebase connects. Per-theory math lives in `docs/theories/*.md`, authoritative CLI flags live in `python3 -m cspgen --schema` and [CLI Architecture](cli_architecture.md), enduring rationale lives in [Design Rationale](design_rationale.md), and operational workflows live under `docs/guides/`.

---

## 5-Layer System Overview

```mermaid
flowchart TB
    subgraph L1["1. CLI & Health Layer"]
        CLI["cspgen/__main__.py<br/>_manifest.py, _cli_envelope.py, _paths.py"]
        DOC["scripts/doctor.py<br/>offline health & inventory"]
    end

    subgraph L2["2. Theories, Composition & Synthesis"]
        TH["theories/<br/>8 Core Suite TheoryBase units<br/>interlock.py, interlock_registry.py, dimensions.py<br/>macro_dag.py, dedup.py"]
        SYN["generators/ + scripts/macro_dag/synthesize_dag.py<br/>single-unit & N-unit MacroDAG synthesis"]
    end

    subgraph L3["3. Verification & Grading"]
        VER["verifiers/gates.py (Pre + Gates 1-4 + replay)<br/>theories/registry.py + 6/8 certifying_verifier.py<br/>tools/verify_puzzle.py"]
        GRD["theories/unsat_grading.py<br/>verifiers/rlvr_reward.py (_SOLVE_LOCK)"]
    end

    subgraph L4["4. Stage 2 Prose Cascade"]
        PR["prose/certify_prose.py, renderers/, macro_dag_render.py<br/>equivalence_gate.py, adapt_invariants.py<br/>scripts/macro_dag/certify_prose_dag.py, batch_prose.py"]
    end

    subgraph L5["5. Training, Eval & Data"]
        TR["scripts/training/<br/>build_curriculum_dataset.py, audit_dataset.py, calibrate_batch.py"]
        EV["scripts/eval/<br/>run_receiver_pilot.py, analyze_eval.py"]
        DATA["catalogs/, specs/, schemas/<br/>configs/macro_dag/, generated/macro_dag/<br/>tools/fetch_catalogs.py"]
    end

    CLI --> TH
    CLI --> SYN
    CLI --> VER
    CLI --> PR
    CLI --> TR
    CLI --> EV
    CLI --> DOC
    DATA --> SYN
    DATA --> TH
    DATA --> EV
    TH --> SYN
    SYN --> VER
    VER --> PR
    VER --> TR
    PR --> TR
    PR --> EV
    GRD --> TR
    GRD --> EV
    VER --> GRD
```

**Primary data flows:**
- **Stage 1 (Symbolic Scaffolding):** Synthesizers in `generators/` and `scripts/macro_dag/synthesize_dag.py` propose matched SAT/UNSAT twin specs using `theories/` contracts and `configs/macro_dag/` skeletons, then pass them through `verifiers/gates.py`, witness replay, and `tools/verify_puzzle.py`.
- **Stage 2 (Prose Cascade):** Certified specs enter `prose/` (or `scripts/macro_dag/certify_prose_dag.py`) to render deterministic `L0`-`L2` prose or optionally adapt `L3` prose. Certified runs always gate on `prose_checks`, extraction, forward entity remapping, and tri-state equivalence checking; `--no-gate` skips gating for offline preview.
- **Downstream Training & Eval:** `scripts/training/` builds and audits `$0` offline batches guarded by `DedupIndex`, while `scripts/eval/` runs blind receiver evaluations and paired/statistical forensics backed by `verifiers/rlvr_reward.py` and `theories/unsat_grading.py`.

---

## Package & Module Map

| Layer | Package / Path | Responsibility | Deep Reference |
|---|---|---|---|
| CLI & Dispatch | `cspgen/` (`cspgen/__init__.py`, `cspgen/__main__.py`, `cspgen/_manifest.py`, `cspgen/_cli_envelope.py`, `cspgen/_paths.py`), `scripts/doctor.py` | 14 CLI stages, `--version` / `-V`, `--schema` / `--format function-calling`, closed 5-code JSON error envelopes (`AUDIT_FAILED`, `BUDGET_EXHAUSTED`, `GATE_REJECTED`, `INVALID_ARGS`, `MISSING_MODEL_CONFIG`), checkout vs. wheel `_bundled_data` path resolution, and offline health checks. | [CLI Architecture](cli_architecture.md), [Agent Operator Cookbook](guides/agent_operator_cookbook.md) |
| Theories & Interlocks | `theories/` (`theories/base.py`, `theories/registry.py`, `theories/interlock.py`, `theories/interlock_registry.py`, `theories/dimensions.py`, `theories/macro_dag.py`, `theories/macro_dag_certified.py`, `theories/macro_dag_witness.py`, `theories/dedup.py`, `theories/unsat_grading.py`) | 8 Core Suite theories sharing `TheoryBase` (`ThresholdProtocol`, cliff bounds, `validate_witness`, tri-state `equivalence_check`), typed N-unit `MacroDAG` composition, WL + canonical-JSON deduplication, and 4-tier UNSAT proof grading. | [MacroDAG Guide](guides/macro_dag_guide.md), [Spec Model Guide](guides/spec_model_guide.md), [Glossary](glossary.md) |
| Synthesis | `generators/` (`generators/<theory>/backward_synthesizer.py`, `generators/<theory>/build_annotated_catalog.py`), `scripts/macro_dag/synthesize_dag.py`, `tools/pair_exclusion/explore_lmin.py` | Single-theory reverse calibration (5 scalar-bounded + 3 structural) and N-unit `MacroDAG` forward/backward interval calibration (`benchmark` and `training` modes, TC4 [`single-unsat-core`] / TC5 [`minimal-unsat-edit`]). | [MacroDAG Guide](guides/macro_dag_guide.md), [Synthesizer Workflow](synthesizer_workflow.md) |
| Verification & RLVR | `verifiers/gates.py`, `verifiers/rlvr_reward.py`, `tools/verify_puzzle.py` | Generation gates (Pre + Gates 1-4 + replay validator), Pattern 1 multi-solver consensus across all 8 theories plus standalone Pattern 2 `certifying_verifier.py` modules on 6/8 theories (all except `pair_exclusion` and `step_precedence`), `MacroDAG` replay and TC4 [`single-unsat-core`] checks, and zero-LLM RLVR reward scoring (`_SOLVE_LOCK`). | [Verifier Patterns Guide](guides/verifier_patterns_guide.md), [Training Dataset Guide](guides/training_dataset_guide.md) |
| Prose Cascade (Stage 2) | `prose/` (`prose/certify_prose.py`, `prose/renderers/`, `prose/prompts/`, `prose/macro_dag_render.py`, `prose/equivalence_gate.py`, `prose/prose_checks.py`, `prose/prose_to_spec.py`, `prose/adapt_prompts.py`, `prose/adapt_invariants.py`, `prose/_spec_remap.py`, `prose/_optional_llm.py`), `scripts/macro_dag/certify_prose_dag.py`, `scripts/prose/batch_prose.py` | Deterministic offline `L0`-`L2` template renderers, optional `L3` `adapt()` with bounded semantic repair, forward entity remapping, and solver-free tri-state equivalence gating. | [Two-Path Prose Guide](guides/two_path_prose_guide.md), [Prose Difficulty](prose_difficulty.md) |
| Training & Eval | `scripts/training/` (`scripts/training/build_curriculum_dataset.py`, `scripts/training/_macro_dag_training_adapters.py`, `scripts/training/audit_dataset.py`, `scripts/training/calibrate_batch.py`), `scripts/eval/` (`scripts/eval/run_receiver_pilot.py`, `scripts/eval/analyze_eval.py`) | Stratified `$0` offline training batch generation (`raw`, `rlvr`, `sft_chat`; `twin_split`; 10 training motifs), dataset auditing, next-batch calibration, blind receiver evaluation (`--oracle`, live `litellm`, `--dump-prompts`/`--responses-file`), and paired/McNemar/bootstrap/Pareto forensics. | [Training Dataset Guide](guides/training_dataset_guide.md), [Receiver Evaluation Guide](guides/receiver_eval_guide.md) |
| Data, Schemas & Catalogs | `catalogs/`, `specs/`, `schemas/`, `configs/macro_dag/`, `generated/macro_dag/`, `tools/fetch_catalogs.py` | Held-out `canonical.json` catalogs (`>= 10` pairs per theory), `specs/` fixtures (`_prose_evaluation: false` marks reference puzzles), 17 exported JSON schemas, 22 `MacroDAG` skeletons / 44 benchmark twins across 9 topology motifs, tracked `annotated_n4.json`..`annotated_n8.json` in `catalogs/pair_exclusion/`, and SHA-256-verified fetching of externalized `annotated_n9.json` and `annotated_n10.json` from [cspgen/cspgen-datasets](https://github.com/cspgen/cspgen-datasets). | [Design Rationale](design_rationale.md) |

### Core Suite Theories (8)

- **Scalar-bounded (5, implement `ThresholdProtocol` and Gate 4 [`nontriviality-cliff`] cliff bounds):**
  `T1.1` `bipartite_vertex_cover`, `T1.2` `pair_exclusion`, `T1.2b` `weighted_exclusion`, `T2.2a` `critical_path_scheduling`, `T2.2b` `parallel_workflow_cover`.
- **Structural (3, non-scalar defect twins):**
  `T2.1` `step_precedence`, `T3.1` `binary_clause_logic`, `T3.2` `temporal_clause_logic`.

Per-theory solver stacks, Koenig / flow / Tarjan / Dilworth details, and spec contracts live in `docs/theories/*.md` and `schemas/`.

---

## Offline Core vs. Optional `.[llm]` Boundary

- **Offline core (`networkx`, `z3-solver`, `clingo`, `pydantic`):**
  - Stage 1 synthesis, multi-solver verification, `MacroDAG` composition, and `DedupIndex` checks.
  - Deterministic `L0`-`L2` rendering via `certify-prose --no-gate`, `build-training-batch`, and `audit-dataset`.
  - Next-batch difficulty recommendations from saved `eval-pilot` reports via `calibrate-batch`.
  - Receiver grading via `eval-pilot --oracle` or `--dump-prompts` / `--responses-file`, plus `analyze-eval` and default offline `doctor`.
  - `prose/_optional_llm.py` (`LazyLiteLLM`) ensures `litellm` is never imported until an LLM completion is actually called.
- **Optional `.[llm]` (`litellm`, `tenacity`, `python-dotenv`):**
  - Live LLM extraction (`prose/prose_to_spec.py`) during certified `certify-prose` and `certify-prose-dag` runs.
  - Note: `run_template_phase()` at `L0`-`L2` still runs `prose_checks` -> `extract()` -> `equivalence_gate.check()` unless `--no-gate` is passed.
  - Optional `L3` `adapt()` (`run_adapt_phase()`), live receiver calls in `eval-pilot`, and `doctor --check-endpoint`.

---

## Verification, Composition & Trust Boundaries

| Boundary | Where Enforced | Contract |
|---|---|---|
| Generation gates & witness replay | `verifiers/gates.py` (`run_gates`), `theories/<theory>/replay_validator.py` | Runs Pre-gate (`validate_boundary_conditions`), Gate 1 [`sat-twin`] (SAT twin SAT), Gate 2 [`unsat-twin`] (UNSAT twin UNSAT), mandatory pure-Python `validate_witness` replay (hard `RuntimeError` on solver defect), Gate 3 [`bound-sole-cause`] (`make_unconstrained` minimal defect for scalar-bounded theories), and opt-in Gate 4 [`nontriviality-cliff`] (`--check-nontriviality` cliff bounds: `L_triv <= B_unsat < theta <= B_sat < U_triv`). |
| Multi-solver consensus & certificates | `theories/registry.py`, `tools/verify_puzzle.py` | Dispatches Pattern 1 multi-solver consensus across all 8 theories (primary + secondary NX/Z3/ASP/graphlib/BF checks) plus standalone Pattern 2 `certifying_verifier.py` modules on 6/8 theories (all except `pair_exclusion` and `step_precedence`). Any disagreement is a hard rejection. |
| Typed `MacroDAG` interlocks & isolation | `theories/interlock.py`, `theories/interlock_registry.py`, `theories/dimensions.py`, `theories/macro_dag.py`, `theories/macro_dag_certified.py`, `theories/macro_dag_witness.py` | Interlocks live in `theories/` with exactly two transfer mechanisms: integer affine scalar injection (`y = scale * x + offset`, `scale != 0`) and `ENTITY_SET` induced-subgraph projection (`scale=1, offset=0`), checked against `Dimension` compatibility. TC4 [`single-unsat-core`] enforces single-UNSAT-core isolation and fan-out sibling safety; TC5 [`minimal-unsat-edit`] minimizes `pair_exclusion` source edits; `CertifiedMacroDAGSpec` runs 3-pass validation and full parameter replay. |
| Stage 2 prose certification | `prose/certify_prose.py`, `prose/equivalence_gate.py`, `prose/adapt_invariants.py`, `prose/_spec_remap.py` | `run_template_phase()` (`L0`-`L2`) runs `prose_checks` -> `extract()` (`temperature=0.0`) -> forward entity remap -> solver-free tri-state `equivalence_check(spec_orig, spec_extr)` returning `bool` or `None` (`None` maps to `"equivalence_undecidable"`, never retried). `run_adapt_phase()` (`L3`) adds pre-extract invariants and bounded semantic repair (`--max-adapt-attempts`, default `2`), degrading to the `L0` floor in `cascade` mode (exit `2`, or `0` with `--accept-degraded`). |
| Dedup, UNSAT grading & RLVR scoring | `theories/dedup.py`, `theories/unsat_grading.py`, `verifiers/rlvr_reward.py` | `DedupIndex.from_repo_held_out()` blocks held-out leakage and intra-batch collisions via component/distance/cycle-enriched 4-iteration Weisfeiler-Lehman graph hashing (`dedup_hash`, `structure_hash`) with exact `nx.is_isomorphic` verification on bucket hit plus canonical-JSON `exact_hash`. `verifiers/rlvr_reward.py` scores completions with zero LLM judge under `_SOLVE_LOCK` (binary or shaped rewards) using 4-tier UNSAT proof grading (including opt-in Csorba dual max-flow Alcuin deadlock certificates via `--alcuin-deadlock-cert`). |

---

## Adding a New Core Suite Theory

Adding a theory is a cross-layer change, not a single file. It spans:

1. **Theory package & contracts:** `theories/<theory>/` plus shared registrations in `theories/registry.py`, `theories/interlock_registry.py`, `theories/macro_dag_certified.py`, `theories/dedup.py`, and `theories/unsat_grading.py`.
2. **RLVR grading:** `verifiers/rlvr_reward.py` (witness schema hints, translation/grading, and oracle builder).
3. **Generators:** `generators/<theory>/` (`backward_synthesizer.py`, `build_annotated_catalog.py`).
4. **Prose layer:** `prose/renderers/`, `prose/prompts/`, `prose/certify_prose.py`, `prose/adapt_prompts.py`, `prose/adapt_invariants.py`, and `prose/_spec_remap.py` when new entity or relation keys are introduced.
5. **CLI & scripts:** `cspgen/_manifest.py`, `scripts/doctor.py`, `scripts/macro_dag/`, `scripts/training/`, and `scripts/eval/`.
6. **Artifacts & tests:** `schemas/`, `catalogs/`, `docs/theories/`, and `tests/`.

See [Theory Implementation Guide](guides/theory_implementation_guide.md) for solver/verifier scaffolding and `python3 -m cspgen --schema` for live manifest contracts.

---

## Known Trust Limits

- **Equivalence-relation completeness:** `equivalence_check` certifies only up to each theory's normal form; tri-state `None` conservatively rejects undecidable renamings rather than silently passing.
- **Correlated LLM drift:** Sharing one model family across `adapt()` and `extract()` can co-invert phrasing errors back into the original spec.
- **Primary solver trust without cross-checks:** `cspgen verify` adds multi-solver consensus and Pattern 2 certifying verifiers, but no external DRAT/Alethe proof checker is wired in.
- **`L3` certification-filter ceiling:** Round-trip certification retains only prose that the extractor can recover (see [Design Rationale](design_rationale.md#two-use-cases-and-certification-filter-duality)).
