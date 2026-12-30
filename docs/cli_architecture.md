# cspgen CLI - Architecture and Extension Guide

The manifest is the primary contract. For stage flags, schemas, and examples:

```bash
python3 -m cspgen --version                                   # package version (-V)
python3 -m cspgen --schema                                    # full manifest as JSON (includes version)
python3 -m cspgen <stage> --schema                            # one stage contract
python3 -m cspgen --schema --format function-calling          # OpenAI-compatible function tools
```

This document covers what `--schema` cannot tell you: design invariants, how to add a new theory, model precedence, and composable shell patterns. For enduring architectural principles, see [Design Rationale](design_rationale.md).

---

## Prerequisites for Live LLM Prose / Evaluation Runs

Offline commands (`doctor` without `--check-endpoint`, `synthesize`, `synthesize-dag`, `build-training-batch`, `audit-dataset`, `calibrate-batch`, `analyze-eval`, `verify`, `explore`, `certify-prose* --no-gate`, `batch-prose --dry-run`, `eval-pilot --oracle`, and `eval-pilot --dump-prompts` / `--responses-file`) require **no** API key.

Live LLM runs (`certify-prose`, `certify-prose-dag`, `batch-prose`, live `eval-pilot`) load `.env` from the repo root automatically (`python-dotenv`). Export a provider key and configure model selection via environment variables or flags:

- **`PROSE_MODEL`** -- shared default fallback for `extract()` and `L3 adapt()` (plus fallback receiver in `eval-pilot`)
- **`ADAPT_MODEL`** -- overrides `PROSE_MODEL` for L3 `adapt()` only (`--adapt-model` flag takes highest precedence)
- **`EXTRACT_MODEL`** -- overrides `PROSE_MODEL` for `extract()` only (`--extract-model` flag takes highest precedence)
- **`RECEIVER_MODEL`** -- default blind solver model for `eval-pilot` (`--model` flag takes highest precedence)

Flag precedence for prose certification is `--adapt-model` (or `--extract-model`) > `--model` > role env var (`ADAPT_MODEL` / `EXTRACT_MODEL`) > `PROSE_MODEL`.

**Fast local iteration spec:**

```bash
python3 -m cspgen certify-prose specs/pair_exclusion/n6_tau2_lmin7.json --level 2 --no-gate
```

---

## Design Invariants

**Manifest is hand-written, validated against argparse.** argparse cannot express `reads`, `writes`, `notes`, or pipeline ordering. `cspgen/_manifest.py` is the source of truth; [`tests/cli/test_manifest_drift.py`](../tests/cli/test_manifest_drift.py), [`tests/meta/test_canonical_doc_sync.py`](../tests/meta/test_canonical_doc_sync.py), and [`tests/cli/test_manifest.py`](../tests/cli/test_manifest.py) enforce 1-to-1 `build_parser()` parity, theory registry parity, and complete non-null `output_schema` contracts across all `14` subcommands.

**Opt-in `--json` unified result & error envelopes.** Stages supporting `--json` (`doctor`, `explore`, `synthesize`, `synthesize-dag`, `verify`, `eval-pilot`, `analyze-eval`, `batch-prose`, `audit-dataset`, `calibrate-batch`, `fetch-catalogs`) emit pure-ASCII, NaN-safe JSON (`cspgen/_cli_envelope.py`) to stdout (zero split stderr path scraping). Failures under `--json` return a unified error envelope (`{"ok": false, "error_code": ..., "retryable": ..., "message": ..., "hint": ...}`) over the closed `ERROR_CODES` set (`BUDGET_EXHAUSTED`, `GATE_REJECTED`, `INVALID_ARGS`, `MISSING_MODEL_CONFIG`, `AUDIT_FAILED`) and exit `1`. See [Agent Operator Cookbook](guides/agent_operator_cookbook.md).

**Theory-scoped output directories.** `generated/<theory>/`, `catalogs/<theory>/`, `configs/<theory>/`. Prevents cross-theory file collisions; each theory corpus is queryable directly via `ls generated/<theory>/`.

**`verify` dispatches through the theory registry.** `theories/registry.py` maps theory name -> verifier callable across all `8` Core Suite theories. Adding a theory requires a `THEORY_REGISTRY` entry; `verify` dispatch is automatic.

**`--theory` is always required when touching a single-theory generator.** No defaults — silent corpus selection fails loudly at 8+ theories.

---

## N Semantics by Theory

| Theory | `--n` / Spec Primary Size | Total Entities / Horizon Note |
|---|---|---|
| `pair_exclusion` (`T1.2`) | prey count (non-escort) | `n + 1` total objects (escort added internally) |
| `bipartite_vertex_cover` (`T1.1`) | left/right partition sizes (`n`, `m`) | exact `edges` bipartite graph |
| `weighted_exclusion` (`T1.2b`) | weighted item count | numeric weight `budget` |
| `step_precedence` (`T2.1`) | entity count (total) | target `N_ord` topological orderings |
| `critical_path_scheduling` (`T2.2a`) | task count | `duration_range` + `[critical_path_min, critical_path_max]` |
| `parallel_workflow_cover` (`T2.2b`) | task count | poset chains + worker cap |
| `binary_clause_logic` (`T3.1`) | proposition count | unweighted 2-CNF clauses (`assertion`, `implication`, `disjunction`) |
| `temporal_clause_logic` (`T3.2`) | proposition count (`>= 2`) | `--horizon T` spans `0..T` (`n * (T + 1) <= 60`) |

**Stage coverage:** `explore` is `pair_exclusion`-only. New theories enter the CLI pipeline at `synthesize` + `verify` + `certify-prose`.

---

## Workflow Tracks and Theory Availability (`8 / 8` + MacroDAG)

All **8 Core Suite theories** (`bipartite_vertex_cover`, `pair_exclusion`, `weighted_exclusion`, `step_precedence`, `critical_path_scheduling`, `parallel_workflow_cover`, `binary_clause_logic`, `temporal_clause_logic`) support:

| Stage | Core Suite (`8 / 8`) | Composed MacroDAG (`22` Skeletons / `44` Twins) |
|---|---|---|
| `doctor` | Yes (`< 2s` offline preflight: packages, `8/8` registries, `10`-pair catalogs, env booleans, optional `--check-endpoint`) | Yes (verifies `22` skeletons in `configs/macro_dag/` and `44` twins in `generated/macro_dag/`) |
| `explore` | `pair_exclusion` only | `n/a` |
| `synthesize` | Yes (`generators/<theory>/backward_synthesizer.py`) | `n/a` (use `synthesize-dag`) |
| `synthesize-dag` | `n/a` | Yes (`configs/macro_dag/*.json` -> `generated/macro_dag/` or `generated/macro_dag_training/`; `--mode {benchmark,training}`, `--slack` / `--deficit` / `--slack-range` / `--deficit-range`, `--check-nontriviality`) |
| `certify-prose` | Yes (`L0`–`L2` deterministic template, `L3` `adapt()` + repair) | `n/a` (use `certify-prose-dag`) |
| `certify-prose-dag` | `n/a` | Yes (`explicit` & `latent` causal bridges, `L0`–`L3`) |
| `verify` | Yes (`THEORY_REGISTRY`) | Yes (`--check-nontriviality`, plus `--allow-unpaired` for standalone MacroDAG specs) |
| `eval-pilot` | Yes (`--canonical-suite`, `--per-theory-pairs 10` -> `160` single-theory / `184` canonical / `204` all, `--require-unsat-cert`, `--alcuin-deadlock-cert`, `--prompt-style`, `--concurrency`, `--oracle`, blind prompts; [Receiver Evaluation Guide](guides/receiver_eval_guide.md)) | Yes (included in `--canonical-suite`; `--eval-suite {canonical,advanced_motifs,all}`, `--diagnostic-trace`) |
| `analyze-eval` | Yes (single-report forensics: twin-pair metrics, failure taxonomy, percentiles; multi-report McNemar + bootstrap CIs + Pareto table; [Receiver Evaluation Guide](guides/receiver_eval_guide.md)) | Yes (MacroDAG `by_motif`, `first_failing_hop`, $p^k$ yield shifts, `explicit_vs_latent` comparison) |
| `batch-prose` | Yes (wraps `certify-prose` over directory) | `n/a` |
| `build-training-batch` | Yes (stratified `L0`–`L2` shards + dedup; `--export-format {raw,rlvr,sft_chat}`, `--include-rlvr-fields`, `--twin-split {paired,shuffled,separate_shards}`, `--require-unsat-cert`; [Training Dataset Guide](guides/training_dataset_guide.md)) | Yes (all `9` topology motifs + `negative_scale` across `22` skeletons + legacy `linear`, `converging`) |
| `audit-dataset` | Yes (manifest/shard SHA-256 & schema integrity, held-out & intra-batch dedup, Gate 4 [`nontriviality-cliff`] cliffs, `--verify-oracles`, `--strict`, `--json`; [Training Dataset Guide](guides/training_dataset_guide.md)) | Yes (validates MacroDAG specs, unit Gate 4 [`nontriviality-cliff`] cliffs, and oracle completions) |
| `calibrate-batch` | Yes (per-theory pass rates -> `size_profile`, plus `slack_range` / `deficit_range` where tightening does not shrink the instance; [Training Dataset Guide](guides/training_dataset_guide.md#calibrating-the-next-batch-calibrate-batch)) | Yes (per-motif pass rates -> `bridge_modes`, plus `deficit_range` where skeletons honour it) |
| `fetch-catalogs` | `pair_exclusion` only (fetch and SHA-256-verify external `annotated_n9.json` / `annotated_n10.json` from `cspgen/cspgen-datasets` or `--source-dir`, `--verify-only`, `--json`) | `n/a` |

Only `pair_exclusion` also includes an optional extractor script (`python3 -m generators.pair_exclusion.extract_graded_puzzles`) to generate a local graded-puzzle array (`puzzles/pair_exclusion/graded_puzzles.json`, not checked into the repo). Exhaustive catalogs are rebuilt via `make catalog`.

---

## Template-First Cascade Prose Flags (`certify-prose` & `certify-prose-dag`)

Deterministic levels `L0`–`L2` render via `prose/renderers/<theory>.py` (and `prose/macro_dag_render.py` for DAGs) with `$0` wrap cost. Level `3` invokes `adapt()` via `prose/adapt_prompts.py` + `prose/prompts/<theory>/adapt_exemplar.txt`, with bounded semantic repair ([Code Audit Criteria](guides/code_audit_criteria.md)):

- `--level {0,1,2,3}` / `--target-level {0,1,2,3}` -- difficulty level (`0`–`2` template, `3` LLM `adapt`)
- `--wrap-mode {cascade,template,adapt}` -- `cascade` (default, degrades to `template-L0` floor on repair exhaustion), `template` (deterministic only), `adapt` (strict L3)
- `--bridge-mode {explicit,latent}` -- (`certify-prose-dag` only) `explicit` (default, states injected bridge bounds) or `latent` (withholds injected bridge bounds and uses `supergraph_unit_specs` on `ENTITY_SET` targets)
- `--model`, `--adapt-model`, `--extract-model` -- litellm model selection
- `--adapt-temperature FLOAT` -- sampling temperature for `L3` `adapt()` (default `0.4`)
- `--max-adapt-attempts INT` -- bounded `L3` semantic repair budget (`1..3`, default `2`)
- `--theme THEME` -- domain theme (`prose/prompts/<theory>/themes/<theme>.json`); original spec entities are remapped forward into themed names via `prose/_spec_remap.py` before `equivalence_gate.check()`
- `--vocab DOMAIN` -- (`certify-prose` + `step_precedence` only) substitute `step_N` identifiers before rendering (`fantasy_brewing`, `nonsense`, `xeno_cultivation`, `xenoforge`)
- `--format {cert,training,eval}` -- certificate JSON, minimal training pair, or eval metrics record
- `--no-gate`, `--no-extracted-spec`, `--accept-degraded` -- preview raw draft, omit extracted spec from cert, or exit `0` on degraded fallback

---

## Adding a New Theory -- CLI Wiring Checklist

For solver, verifier, and `spec_models` scaffolding, see [Theory Implementation Guide](guides/theory_implementation_guide.md); for the full 5-layer map, see [Pipeline Architecture](architecture.md#adding-a-new-core-suite-theory):

1. **Generator** -- `generators/<theory>/backward_synthesizer.py` (accepting `--output/-o PATH`) and `generators/<theory>/build_annotated_catalog.py`.
2. **Theory & shared registries** -- `theories/<theory>/verifier.py` exporting `verify(spec, name)` and registered in `theories/registry.py`, plus `theories/interlock_registry.py`, `theories/macro_dag_certified.py`, `theories/dedup.py`, `theories/unsat_grading.py`, and `verifiers/rlvr_reward.py`.
3. **Prose renderer & prompts** -- `prose/renderers/<theory>.py` (registered in `prose/renderers/__init__.py`), `prose/prompts/<theory>/` (`extractor.txt`, `adapt_exemplar.txt`, `themes/*.json`), `prose/adapt_prompts.py`, `prose/adapt_invariants.py`, `prose/certify_prose.py` (`SUPPORTED_CONFIGS`), and `prose/_spec_remap.py` (if new entity or relation keys are introduced).
4. **Manifest & scripts** -- add `<theory>` to `cspgen/_manifest.py` (`synthesize` `theory` enum and notes), `scripts/doctor.py`, `scripts/macro_dag/` (`synthesize_dag.py`, `certify_prose_dag.py`), `scripts/training/build_curriculum_dataset.py`, and `scripts/eval/run_receiver_pilot.py`.
5. **Artifacts & tests** -- `schemas/<theory>/`, `catalogs/<theory>/canonical.json`, `docs/theories/<theory>.md`, `tests/theories/<theory>/`, commit-gate pools, and `make check && pytest`.

---

## Exit Codes (`certify-prose` & `certify-prose-dag`)

| Code | Meaning |
|---|---|
| `0` | Certified at target level (or degraded certification with `--accept-degraded`, or `--format eval`) |
| `1` | Certification failed (`--format cert` / `training`), invalid arguments, missing spec, or `verify` disagreement |
| `2` | Degraded certification (succeeded only at fallback floor below `--target-level`, without `--accept-degraded`) |

---

## Stage Surface

All `14` core stages are exposed directly via `python3 -m cspgen <subcommand>` (`cspgen/_manifest.py`):
`doctor`, `explore`, `synthesize`, `certify-prose`, `synthesize-dag`, `certify-prose-dag`, `verify`, `eval-pilot`, `analyze-eval`, `batch-prose`, `build-training-batch`, `audit-dataset`, `calibrate-batch`, and `fetch-catalogs` (see [Agent Operator Cookbook](guides/agent_operator_cookbook.md), [Receiver Evaluation Guide](guides/receiver_eval_guide.md), and [Training Dataset Guide](guides/training_dataset_guide.md)).

For `pair_exclusion` corpus maintenance (not CLI pipeline stages), use `make catalog` and `python3 -m generators.pair_exclusion.extract_graded_puzzles`.

---

## Composable Patterns

**Batch-certify specs at L2 (`batch-prose`):**
```bash
python3 -m cspgen batch-prose generated/pair_exclusion --level 2 --dry-run
PROSE_MODEL=openrouter/google/gemini-2.5-flash \
  python3 -m cspgen batch-prose generated/pair_exclusion --level 2 --min-grade A --json
```

**Inspect deterministic L2 MacroDAG prose with latent bridges (`--bridge-mode latent --no-gate`):**
```bash
python3 -m cspgen certify-prose-dag generated/macro_dag/budget_t21_t22a_sat.json --level 2 --theme lab_protocol --bridge-mode latent --no-gate
```

**Offline `--oracle` verification across the full 204-trial suite (`--eval-suite all`, `--per-theory-pairs 10`, `--require-unsat-cert`, `204 / 204`):**
```bash
python3 -m cspgen eval-pilot --canonical-suite --eval-suite all --per-theory-pairs 10 --level 2 --bridge-mode latent --oracle --require-unsat-cert
```
(For live API runs, pass `--concurrency N` on `eval-pilot` to parallelize `litellm` requests across `N` worker threads while preserving deterministic trial ordering.)

**Analyze and compare archived or live eval-pilot reports (`analyze-eval`):**
```bash
python3 -m cspgen analyze-eval eval_out/report_l2_explicit.json eval_out/report_l2_latent.json --output /tmp/eval_summary.json --markdown-output /tmp/eval_summary.md
```

**Blind sandbox evaluation via `--dump-prompts` + `--responses-file`:**
```bash
python3 -m cspgen eval-pilot --canonical-suite --per-theory-pairs 5 --level 2 --bridge-mode latent --dump-prompts /tmp/prompts.json
python3 -m cspgen eval-pilot --canonical-suite --per-theory-pairs 5 --level 2 --bridge-mode latent --responses-file /tmp/responses.json -o /tmp/report.json
```

**Build a stratified L0–L2 training batch (`build-training-batch`):**
```bash
python3 -m cspgen build-training-batch --pairs-per-theory 2 --pairs-per-motif 2 --seed 42 --output-dir /tmp/training_batch
python3 -m cspgen build-training-batch --pairs-per-theory 2 --pairs-per-motif 2 --export-format rlvr --twin-split separate_shards --output-dir /tmp/training_rlvr
```

**Synthesize and verify a standalone training MacroDAG spec (`--check-nontriviality --allow-unpaired`):**
```bash
python3 -m cspgen synthesize-dag configs/macro_dag/budget_t21_t22a.json --mode training --slack 1 --deficit 2 --seed 42 --output-dir /tmp/macro_train --check-nontriviality
python3 -m cspgen verify --check-nontriviality --allow-unpaired /tmp/macro_train/budget_t21_t22a_sat.json
```

**Pair-exclusion corpus build (data maintenance):**
```bash
python3 -m cspgen fetch-catalogs --json          # fetch pinned annotated_n9/n10 from cspgen/cspgen-datasets (or: make fetch-catalogs)
make catalog ARGS="8 --cross-check"
python3 -m generators.pair_exclusion.extract_graded_puzzles --min-tier S --split
```
