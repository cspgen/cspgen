# Curriculum Training Dataset & Train/Eval Deduplication Guide

**Status:** Active | **Builder:** `scripts/training/build_curriculum_dataset.py` | **Auditor:** `scripts/training/audit_dataset.py` | **Adapters:** `scripts/training/_macro_dag_training_adapters.py` | **Dedup:** `theories/dedup.py` | **Calibrator:** `scripts/training/calibrate_batch.py` | **CLI:** `python3 -m cspgen build-training-batch`, `python3 -m cspgen audit-dataset`, `python3 -m cspgen calibrate-batch`

This guide documents how to generate deterministic, non-trivial, deduplicated `L0`-`L2` raw, RLVR, and SFT-chat training batches across all 8 Core Suite single theories and all 10 MacroDAG training motifs (the 9 topology motifs plus `negative_scale`, across `22` skeletons, plus legacy aliases `linear` and `converging`) at `$0` LLM cost.

---

## Architecture & Pipeline Flow

```
  Single-Theory Synthesizers (5 scalar + 3 structural)
  MacroDAG Synthesizer (prepare_training_skeleton -> synthesize_dag mode="training")
           |
           v   [Gate 4 check_nontriviality=True + balanced SAT/UNSAT]
  DedupIndex.from_repo_held_out()
  (catalogs/*/canonical.json + specs/pair_exclusion/ + generated/macro_dag/)
           |
           v   [Atomic register_pair(): held-out & intra-batch WL/exact checks]
  Deterministic L0-L2 Prose Rendering & Theme Capture
  (render_deterministic() + name_map / render_macro_dag() + unit_name_maps)
           |
           v   [Optional RLVR/SFT export (verifiers/rlvr_reward.py) + twin_split]
  generated/training/shard_*.jsonl ...  (or --output-dir PATH)
           |
           v   [Post-generation check]
  tools/verify_puzzle.py --check-nontriviality --allow-unpaired
```

**Scope & contract boundaries:**
- Training outputs default to `generated/training/` and never write into `generated/macro_dag/` (which holds the `44` benchmark MacroDAG twins) or mutate `configs/macro_dag/*.json`.
- `MacroDAG` synthesis operates on a deep copy via `prepare_training_skeleton()` inside a `tempfile.TemporaryDirectory()`, leaving no intermediate files behind.
- `CascadeResult.to_training_pair()` (`prose/certify_prose.py`) and `MacroDAGCascadeResult.to_training_pair()` (`scripts/macro_dag/certify_prose_dag.py`) remain minimal post-certification `(level, spec, prose)` formatters; slack/deficit sampling, RLVR/SFT export, and `curriculum_metadata` live in the training synthesizers and dataset builder.

---

## 1. Quickstart (CLI & Python API)

### CLI (`cspgen build-training-batch`)

```bash
# Default stratified batch: 2 pairs x 8 single theories + 2 pairs x 10 MacroDAG motifs (72 records)
.venv/bin/python -m cspgen build-training-batch \
  --seed 42 \
  --pairs-per-theory 2 \
  --pairs-per-motif 2 \
  --output-dir /tmp/training_smoke

# RLVR trainer export with separate SAT/UNSAT shards
.venv/bin/python -m cspgen build-training-batch \
  --seed 42 \
  --pairs-per-theory 2 \
  --pairs-per-motif 2 \
  --export-format rlvr \
  --twin-split separate_shards \
  --output-dir /tmp/training_rlvr

# Raw records enriched with RLVR prompt/oracle_response/name_maps and shuffled non-adjacent twins
.venv/bin/python -m cspgen build-training-batch \
  --theories pair_exclusion,weighted_exclusion \
  --pairs-per-theory 4 \
  --pairs-per-motif 0 \
  --include-rlvr-fields \
  --twin-split shuffled \
  --format json \
  --shard-size 5 \
  --output-dir /tmp/training_json
```

> [!NOTE]
> Same-process calls to `build_curriculum_dataset()` with identical arguments produce byte-identical shards and `manifest.json`. Across separate CLI subprocesses, set `PYTHONHASHSEED=0` if you need byte-identical solver witness ordering in theories that iterate sets internally (`bipartite_vertex_cover`, `parallel_workflow_cover`, `step_precedence`), and the UNSAT certificates of `binary_clause_logic` and `temporal_clause_logic`.

### Python API

```python
from scripts.training.build_curriculum_dataset import build_curriculum_dataset

manifest = build_curriculum_dataset(
    seed=42,
    pairs_per_theory=2,
    pairs_per_motif=2,
    slack_range=(0, 2),
    deficit_range=(1, 2),
    levels=(0, 1, 2),
    themes=("lab_protocol", "logistics", "server_ops"),
    bridge_modes=("explicit", "latent"),
    output_dir="/tmp/training_smoke",
    shard_size=500,
    output_format="jsonl",
    check_nontriviality=True,
    include_rlvr_fields=False,
    export_format="raw",
    twin_split="paired",
    require_unsat_cert=True,
)
```

---

## 2. CLI Flags Reference

All flags match `cspgen/_manifest.py` (`python3 -m cspgen build-training-batch --schema`):

| Flag | Default | Description |
|---|---|---|
| `--seed` | `42` | Master RNG seed deriving deterministic sub-seeds per synthesis attempt |
| `--pairs-per-theory` | `2` | Balanced SAT+UNSAT twin pairs per single theory (`0` skips single theories) |
| `--pairs-per-motif` | `2` | Balanced SAT+UNSAT twin pairs per MacroDAG motif (`0` skips MacroDAGs) |
| `--theories` | all `8` | Comma-separated subset of single theories (`""` selects none) |
| `--motifs` | all `10` | Comma-separated subset of MacroDAG motifs (`""` selects none; legacy aliases `linear`, `converging` also accepted) |
| `--slack-range` | `0,2` | Inclusive SAT slack range `MIN,MAX` (`0 <= MIN <= MAX`) |
| `--deficit-range` | `1,2` | Inclusive UNSAT deficit range `MIN,MAX` (`1 <= MIN <= MAX`) |
| `--levels` | `0,1,2` | Comma-separated prose difficulty levels in `{0, 1, 2}` |
| `--themes` | `lab_protocol,logistics,server_ops` | Comma-separated narrative theme slugs |
| `--bridge-modes` | `explicit,latent` | Comma-separated MacroDAG bridge modes in `{explicit, latent}` |
| `--output-dir` | `generated/training` | Output directory for shard files and `manifest.json` |
| `--shard-size` | `500` | Maximum records per shard (`>= 1`) |
| `--format` | `jsonl` | Output shard format (`jsonl` or `json`) |
| `--max-attempts-per-pair` | `80` | Maximum synthesis + dedup retries per pair slot before raising `RuntimeError` |
| `--check-nontriviality` / `--no-check-nontriviality` | `--check-nontriviality` | Enforce Gate 4 [`nontriviality-cliff`] scalar non-triviality cliffs across scalar-bounded units. `--size-profile frontier` always enforces them for `bipartite_vertex_cover`, `weighted_exclusion`, and `pair_exclusion` |
| `--include-rlvr-fields` / `--no-include-rlvr-fields` | `--no-include-rlvr-fields` | Attach `name_map` / `unit_name_maps`, `require_unsat_cert`, `prompt`, and `oracle_response` to raw records |
| `--export-format` | `raw` | Record export schema (`raw`, `rlvr`, or `sft_chat`) |
| `--twin-split` | `paired` | SAT/UNSAT twin arrangement (`paired`, `shuffled`, or `separate_shards`) |
| `--require-unsat-cert` / `--no-require-unsat-cert` | `--require-unsat-cert` | Require `unsat_certificate` in RLVR/SFT prompts and oracle responses |
| `--prompt-style` | `json_only` | System/user prompt framing for RLVR/SFT exports (`json_only` or `reasoning_json`) |
| `--size-profile` | `eval_matched` | Single-theory instance size profile (`default`, `eval_matched`, or `frontier`); MacroDAG unit sizes ignore it |
| `--max-prompt-chars` | `None` | Optional hard upper bound on rendered user prompt character count per single-theory twin; requires no MacroDAG slices |

---

## 3. Stratification & Gate 4 [`nontriviality-cliff`] Feasibility Rules

Every pair slot generates one SAT twin (`sat: true`) and one UNSAT twin (`sat: false`).

### Scalar-Bounded Single Theories (`5`)

`slack` is sampled uniformly from `--slack-range` and `deficit` from `--deficit-range` per pair attempt, with `check_nontriviality=True` enforced by default. The CLI defaults to `--size-profile eval_matched` (the smallest sizes); `--size-profile default` selects slightly larger ones, and `--size-profile frontier` selects larger instances for models that saturate the other two (see [Frontier profile](#frontier-profile)). Sizes are drawn without looking at the verdict, `slack` or `deficit` wherever possible, so that they do not reveal it (see [Verdict leakage](#verdict-leakage)). The table shows the sizes at the default ranges:

| Theory | `--size-profile eval_matched` (default) | `--size-profile default` | `--size-profile frontier` |
|---|---|---|---|
| `critical_path_scheduling` | `target_n in [5, 7]`, `duration_range=(1, 4)`, critical path from `_staggered_optima()` with deadlines in `[4, 14]` | `target_n in [6, 9]`, `duration_range=(1, 4)`, deadlines in `[4, 18]` | `target_n in [12, 16]`, `duration_range=(1, 8)`, `target_critical_path_min = max(20, 12 + deficit)`, `max = min + 16` |
| `weighted_exclusion` | `7`-`9` entities, total weight `5`-`6` per entity, `target_cut_weight` from `max(4, 2 * deficit + 2)` to just under half the total weight | `8`-`10` entities, otherwise the same | `16`-`18` entities, `39`-`41` conflicts, `target_cut_weight` from `max(14, 2 * deficit + 8)`, `frontier=True` (mixed-side cover, minimum degree `3`) |
| `parallel_workflow_cover` | `14`-`25` tasks, worker budgets `2`-`8` | `16`-`28` tasks, worker budgets `2`-`10` | `22`-`31` tasks, worker budgets `2`-`12`. All profiles use planted traps with `randomize_trap_shape=True`, and widths from `_staggered_optima()` drawn independently of the task count |
| `bipartite_vertex_cover` | `20`-`22` vertices, `26`-`32` edges, `target_tau` from `max(5, 2 * deficit + 1)` to `vertices // 2 - 1 - slack` | `21`-`23` vertices, `27`-`33` edges, same `target_tau` rule | `24`-`26` vertices, `56`-`58` edges, `target_tau` from `max(7, 2 * deficit + 1)`, `frontier=True` (mixed-side cover, minimum degree `3`) |
| `pair_exclusion` | `14` objects; `target_tau` is `(n_objects - 2) // 2 - slack` with slack. At slack `0` it is `3`, `4` or `(n_objects - 2) // 2` for deficit `1` (40/30/30%), and `2 * deficit` or `2 * deficit + 1` otherwise (70/30%); `varied_degrees=True`; at most `1,250,000` shortest plans | Same as `eval_matched` | `14`-`15` objects, otherwise the same |

Larger slack or deficit values raise these sizes to what Gate 4 [`nontriviality-cliff`] needs.

### Structural Single Theories (`3`)

These theories have `has_scalar_bound() == False` (`slack` and `deficit` in `curriculum_metadata` are `null`):

| Theory | Parameter Sizing |
|---|---|
| `step_precedence` | `target_n=14`, or `[15, 16]` under `frontier`; `target_N_ord=(2, 1000)`; `balanced_twin=True`, `degree_matched_twin=True`: twins share all step degrees, 4-edge walk counts, 4- and 5-step loops, and the distances from steps without prerequisites to steps nothing depends on. The shortest cycle has at least `6` steps |
| `binary_clause_logic` | `n in [7, 8]`, or `[12, 16]` under `frontier`; `balanced_twin=True`, `mirrored_twins=True` (Note: `binary_clause_logic` specs omit top-level `spec["sat"]`; the emitted dataset record sets `sat` explicitly from pair polarity) |
| `temporal_clause_logic` | `n=4`, `horizon in [2, 3]`, or `n in [7, 8]`, `horizon=4` under `frontier` (about `38`-`45` effective clauses, below the synthesizer's cap of `60`); `balanced_twin=True`, `mirrored_twins=True` |

With `mirrored_twins=True`, both twins contain two implication chains that meet at one slot, and the assertion starts only one of them: the harmless chain in the SAT twin, the contradictory one in the UNSAT twin. Both twins therefore contain the same clause patterns, including pairs of implications with opposite conclusions, and only following the chain from the assertion tells them apart. The two chains must have equal length, so `mirrored_twins` rejects fewer than `7` propositions (`binary_clause_logic`) or `4` (`temporal_clause_logic`).

These sizes are larger than those of the held-out pairs in `catalogs/`, because smaller puzzles have too few look-alike twins.

### Frontier profile

`--size-profile frontier` enlarges single-theory instances only:

- **MacroDAG units keep their sizes.** Stacking frontier-sized units, plus `latent` distractor supergraphs, would multiply prompt length far beyond typical `max_prompt_length` settings. Use `--pairs-per-motif 0` for a purely single-theory frontier batch.
- **Prompt length.** At the default `--slack-range` and `--deficit-range`, `L2` user prompts stay near or below `5,600` characters, except `bipartite_vertex_cover` (about `6,200`-`6,800`). Larger slack or deficit values can exceed that; add `--max-prompt-chars` for a hard limit. In the other two profiles `L2` prompts take about `3,200`-`4,200` characters for `bipartite_vertex_cover`, `2,200`-`3,800` for `parallel_workflow_cover` and `2,300`-`3,600` for `temporal_clause_logic`, so a limit of `2000` leaves no usable draws for them. When a limit rejects every attempt, the error names it and the shortest length seen.
- **Gate 4 [`nontriviality-cliff`].** `bipartite_vertex_cover`, `weighted_exclusion`, and `pair_exclusion` always satisfy the cliffs, even under `--no-check-nontriviality`.
- **What gets harder.** Larger is not always harder to decide:
  - `bipartite_vertex_cover` and `weighted_exclusion` can no longer be solved by peeling degree-1 vertices, but a max-degree greedy cover and a greedy lower bound still settle about `83%` and `57%` of the instances.
  - `binary_clause_logic` and `temporal_clause_logic` need longer unit-propagation chains, not search.
  - `parallel_workflow_cover`: counting the widest dependency level proves about a third of the UNSAT twins, versus about half under `eval_matched`.
- **`parallel_workflow_cover` cost.** A pair takes about half a second on average and up to about `3` seconds.
- **`pair_exclusion` cost.** Exact search grows exponentially with `n_objects`, so every profile stays at `14` or `15` objects at the default ranges. A pair takes about `5` CPU seconds at `14` objects and `7`-`9` at `15`, with a worst case of about `20`. Values with `max(3, 2 * deficit) + slack > 6` need more objects and can take minutes per pair.
- **Fewer independent cross-checks.** Most frontier instances, and `bipartite_vertex_cover` in every profile, exceed the brute-force solvers' size caps (`BF_CAP`), so verification relies on the primary solvers and certificates.

### Verdict leakage

A model should not be able to guess `sat` from numbers it can count in the prompt, such as the bound divided by the number of vertices. `tests/training/test_verdict_leakage.py` draws a fixed-seed sample per theory and size profile. It scores each count or ratio with a single cut-off and with a range (one verdict between two values, the other outside), always on pairs the rule was not fitted on, and fails above these limits:

| Theory | `eval_matched` | `default` | `frontier` | Lowest reachable |
|---|---|---|---|---|
| `step_precedence` | `0.62` | `0.62` | `0.58` | `0.50`: both twins can share every count, except that a directed 6-cycle is itself a 6-step loop (own limits: `0.70`-`0.73`) |
| `binary_clause_logic` | `0.58` | `0.58` | `0.56` | as above |
| `temporal_clause_logic` | `0.55` | `0.55` | `0.55` | as above |
| `weighted_exclusion` | `0.64` | `0.63` | `0.59` | Above `0.50`. Scalar twins share one graph and differ only in the bound, so a high bound always hints at SAT. The wider the range of bounds, the weaker the hint |
| `critical_path_scheduling` | `0.72` | `0.66` | `0.64` | as above |
| `bipartite_vertex_cover` | `0.80` | `0.79` | `0.81` | as above. A rough estimate of the smallest cover has its own limits, `0.87`-`0.96` |
| `parallel_workflow_cover` | `0.83` | `0.78` | `0.78` | as above. A separate test computes the accuracy of the worker budget alone exactly, with limits `0.64`-`0.70` |
| `pair_exclusion` | `0.91` | `0.91` | `0.91` | about `0.83` for the capacity alone at `14`-`15` objects, the most that exact search can afford. Estimates of the smallest cover score higher and have their own limits, `0.93`-`0.95`, or `0.95`-`0.97` with a separate cut-off per capacity; see below. All other rules with a separate cut-off stay under `0.93` |

Each limit is the average best score over many samples plus about 2.5 standard deviations. The test tries one count at a time, so it cannot find a leak that needs two counts together. The exception is `pair_exclusion`, where it also scores each count with a separate cut-off for every capacity.

Print the measured accuracies with:

```bash
python3 -m tests.training.verdict_leakage --theory bipartite_vertex_cover --pairs 400 --seed 1
```

- **Keep the slack and deficit ranges wide.** The bounds of different pairs overlap only if `slack` and `deficit` vary. With a single value for each, `k / len(vertices)` decides `bipartite_vertex_cover` twins with an accuracy of about `0.82` at slack `1`, deficit `2`, `0.90`-`1.00` at slack `2`, deficit `1`, and `1.00` at slack `2`, deficit `2`. The same applies to slack or deficit values large enough to set the size of `pair_exclusion` puzzles. In `pair_exclusion`, the capacity alone scores about `0.86` at the default ranges, but `0.88` when every deficit is `1` and `1.00` when every deficit is `2`.
- **Keep `pair_exclusion` shards small.** With tau `4` and deficit `2`, only a few hundred different graphs with `14` or `15` objects pass Gate 4 [`nontriviality-cliff`], and deduplication accepts each once. In `default`, a shard of 200 pairs needs about 1.1 draws per pair, one of 400 about 1.2 and one of 1,200 about 1.6.
- **`pair_exclusion` still leaks.** Count the objects with three or more conflicts and add the conflicts that touch none of them. A capacity of at least that sum proves `sat`, because those objects plus one per remaining conflict form a cover. The rule "`sat` if the capacity reaches the sum" scores about `0.93`, and `0.95` with a separate cut-off per capacity, in every profile. For comparison, the capacity alone scores `0.86`. The leak cannot be removed at this size: with tau `4` and deficit `2`, nearly every graph that passes Gate 4 [`nontriviality-cliff`] has a sum of exactly `4`. In a search over the graphs that pass Gate 4 [`nontriviality-cliff`], no mix brought all such counts below about `0.90`. Do not read a high accuracy on `pair_exclusion` alone as evidence of planning.
- **Easing with `calibrate-batch` brings back part of the hint.** It raises the lower end of the slack and deficit ranges of `critical_path_scheduling`. At slack `2`, deficit `2` in `eval_matched`, the deadline alone scores about `0.77` and the best ratio found about `0.86`.
- **What the test does not cover.**
  - `weighted_exclusion`: the budget minus the total weight of entities with three or more conflicts scores about `0.72` in `eval_matched` and `0.69` in `default`.
  - `pair_exclusion`: a strong model that combines all conflict counts, such as boosted trees, still finds almost every verdict. So does a short procedure: remove the object with the most conflicts until none are left, and compare the number of removed objects with the capacity (about `0.99`).
  - `step_precedence`: counts that follow five or more dependencies, such as pairs of steps exactly five hops apart, score up to about `0.77`. They trace most of the cycle.
  - MacroDAG units have not been checked for these patterns.
- **Fixed-seed output changed with these fixes.** For single theories, the same seed and arguments no longer reproduce batches built before them, in any profile. MacroDAG units and direct `synthesize` and `synthesize-dag` calls are unaffected. Keep the old shards, or the old commit, if you need to reproduce an earlier batch.
- **When adding a generator option or theory,** add its counts to `tests/training/verdict_leakage.py`.

#### Held-out catalogs

The canonical held-out pairs in `catalogs/` have some of the same patterns. They have not been changed, because published results depend on them. Each theory has `10` pairs (`20` puzzles), so these counts are rough: with this few puzzles, the best of many useless rules typically gets `13`-`14` right.

| Theory | Simple rule for SAT | Correct |
|---|---|---|
| `bipartite_vertex_cover` | `k` at least the fewest vertex degrees that add up to all edges | `20/20` |
| `bipartite_vertex_cover` | `k / len(vertices)` above `0.255` | `18/20` |
| `binary_clause_logic` | the asserted propositions are mentioned at most `3` times in all | `20/20` |
| `step_precedence` | no two steps that depend on each other | `19/20` |
| `temporal_clause_logic` | no clause concludes the opposite of an assertion | `17/20` |
| `parallel_workflow_cover` | workers at least the number of tasks without a predecessor, and at least the number without a successor | `17/20` |
| `weighted_exclusion` | budget above `0.3` of the total conflict weight | `16/20` |
| `pair_exclusion` | `capacity >= (len(objects) - 2) // 2` | `13/20` |
| `critical_path_scheduling` | none better than chance found | - |

In the three structural theories, the UNSAT twin also always has one more clause or dependency than its SAT twin.

Verdict accuracy on these pairs can therefore overstate reasoning, most of all for models trained on batches built before the training-side fixes. Prefer scores that also check the witness or certificate.

### MacroDAG Motifs (`10` Active + `2` Legacy Aliases across `22` Skeletons)

Each MacroDAG pair passes the raw skeleton through `prepare_training_skeleton()` (`scripts/training/_macro_dag_training_adapters.py`) before calling `synthesize_dag(..., mode="training", check_nontriviality=...)`. The adapters never mutate `configs/macro_dag/*.json`; they randomize fixed units/supergraphs where verbatim configs are deterministic or lack Gate 4 [`nontriviality-cliff`] headroom, and clamp `(slack_range, deficit_range)` to structurally feasible intervals:

| Motif | Skeleton(s) (`22` total) | Training Adaptation & Range Clamping |
|---|---|---|
| `linear_2` | `linear_t11_t12b`, `linear_t21_t22a`, `linear_min_t12_t22a`, `antichain_t22b_t12`, `linear_t31_t11`, `linear_t31_t12`, `linear_t32_t11`, `proposition_count_t31_t22b` | `antichain_t22b_t12` sets `n_objects=10` (`(0,0)` / `(1,1)`); `proposition_count_t31_t22b` randomizes `6-8` prop unique-model `T3.1` (`n=8, alpha=3`, `slack <= 1`, `deficit=1`); fixed `T3.1`/`T3.2` linear configs clamp `(0,0)` / `(1,1)`; `linear_min_t12_t22a` clamps `slack=(0,0)` |
| `chain_deep` | `chain3_t11_t22b_t12b`, `chain4_t31_t22b_t11_t12b`, `antichain_cover_t22b_t11_t12_synth` | `antichain_cover_t22b_t11_t12_synth` sets `unsat_pattern="upstream_induced"`, `unsat_target_unit="u2:T1.1"`, `n_objects=10, budget=1000` (`slack <= 1`, `deficit=1`); `chain4` clamps `(0,0)` / `(1,1)` |
| `fan_out` | `fan_out_t22b_t11_t12b`, `fan_out_t31_t11_t22b` | `fan_out_t22b_t11_t12b` clamps `(0,0)` / `(1,1)` (`alpha=2` UNSAT source supports `self_slack <= 1`); `fan_out_t31_t11_t22b` randomizes `5-7` prop `T3.1` and builds `U_triv=4` `u3:T2.2b` sink (`(0,0)` / `(1,1)`) |
| `parallel_chains` | `parallel_t11_t12b__t21_t22a` | Clamps `slack <= 1`, `deficit=1` |
| `fan_in` | `fan_in_t11_t21_t22a` | Clamps `slack <= 1`, keeps `deficit_range` |
| `diamond` | `diamond_t22b_t11_t21_t22a` | Randomizes Gate-4-clean unique-witness `u1:T2.2b`, unique-cover `u2:T1.1`, `u3:T2.1` supergraph, and `u4:T2.2a` supergraph (`(0,0)` / `(1,1)`) |
| `skip` | `skip_t11_t21_t22a` | Randomizes connected `|L|=8, |R|=7, tau=5 < U_triv=7` `u1:T1.1` (`fixed_spec_unsat` drops a cover vertex to `tau=4`), `u2:T2.1` supergraph, and `u3:T2.2a` supergraph (`(0,0)` / `(1,1)`) |
| `n_shape` | `n_shape_t22b_t11_t22a_t12b` | Randomizes unique-critical-path `u1:T2.2a` and Gate-4-clean `u3:T2.2b` supergraph (`U_triv >= 4, L_triv=2`), keeping `u2:T1.1` & `u4:T1.2b` (`slack <= 1`, `deficit=1`) |
| `hourglass` | `hourglass_t31_t11_t22b_t22a_t12b` | Randomizes `5-7` prop `u1:T3.1`, unique-cover `u2:T1.1` (`tau=8 < U_triv=12`), `u3:T2.2b` (`unique alpha=3, U_triv=4, L_triv=2`), and `u4:T2.2a` (`(0,0)` / `(1,1)`) |
| `negative_scale` | `budget_t21_t22a`, `budget_t12_t22a`, `budget_t31_t22b` | `budget_t12_t22a` sets `offset=14`, `u1:T1.2` (`target_tau=3, n_objects=10, budget=600`, `(0,0)` / `(1,2)`); `budget_t31_t22b` sets `offset=7`, randomized `6-8` prop `T3.1` (`n=8, alpha=3`, `slack <= 1`, `deficit=1`) |
| `linear`, `converging` | Legacy aliases | Retained for backward compatibility (`linear` -> `linear_t11_t12b`, `linear_t21_t22a`, `chain3_t11_t22b_t12b`; `converging` -> `fan_in_t11_t21_t22a`) |

---

## 4. Prose Levels, Themes & Bridge Modes

Prose is rendered deterministically at `$0` LLM cost and cycled evenly across slices and pair indices:

| Level | Preset | Thematic Naming | Description |
|---|---|---|---|
| `0` | `L0_PRESET` | Off (`theme: null`) | Canonical explicit structural template |
| `1` | `L1_PRESET` | On (`--themes`) | Behavioral verb rendering with domain theme |
| `2` | `L2_PRESET` | On (`--themes`) | Masked double-negation rendering with domain theme |

For MacroDAG records:
- `explicit` (`hide_bridge_values=False`): renders injected numeric bounds and active `ENTITY_SET` entity lists directly in causal bridge sentences.
- `latent` (`hide_bridge_values=True`): withholds injected bounds and renders pre-projection `supergraph_unit_specs` for `ENTITY_SET` targets, requiring multi-phase solving.
- Single-theory records set `bridge_mode: null`.

---

## 5. Train/Eval Deduplication (`theories/dedup.py`)

`theories/dedup.py` prevents train/eval leakage and intra-batch collisions across exact copies, relabeled/isomorphic graphs, and held-out structures with shifted scalar bounds.

### Fingerprint Fields (`SpecFingerprint`)

| Field | Scope | Sensitivity |
|---|---|---|
| `dedup_hash` | Isomorphism-invariant WL graph/factor-graph hash | **Includes** scalar bound (`k`, `budget`, `capacity`, `deadline`, `workers`) and MacroDAG edge `scale`/`offset`/`causal_primitive`/`from_record_key` |
| `structure_hash` | Isomorphism-invariant WL graph/factor-graph hash | **Excludes** scalar bound (matches `dedup_hash` on structural theories) |
| `exact_hash` | Canonicalized JSON SHA-256 | Normalized problem-defining fields (strips solver outputs, certificates, `sat`, `twin_path`, `name`, `semantics`) |
| `unit_hashes` | Per-unit `dedup_hash` map | `{}` for single theories; `{unit_id: unit_fp.dedup_hash}` for MacroDAGs |

**Theory-specific canonicalization details:**
- All 8 single-theory canonicalizers deduplicate and sort vertex/entity/object/proposition lists via `_sorted_unique_strings()` so duplicate entries cannot evade canonical matching (and `MacroDAG` units inherit this via `canonicalize_spec()`).
- Component-decomposed Weisfeiler-Lehman hashing (`_enriched_component_wl_signature`) enriches every node with graph invariants: connected-component size/edge count/bipartiteness, self-loop flag, exact shortest simple cycle length through the node, shortest-path distance-multiplicity profile, and (for non-edge-attributed graphs) open-neighborhood ego-graph signatures.
- Directed theories (`step_precedence`, `critical_path_scheduling`, `parallel_workflow_cover`) and MacroDAGs are hashed via an undirected incidence encoding (`_directed_incidence_wl`) with explicit `src`/`dst`/`self` edge roles plus directed SCC size, shortest directed cycle, out/in edge-label multisets, and forward/backward BFS distance-multiplicity profiles so reversing any edge changes the hash while relabeling nodes preserves it.
- Clause theories (`binary_clause_logic`, `temporal_clause_logic`) normalize `assertion`, `disjunction`, and `implication` clauses into canonical 2-CNF literal sets over a variable-literal-clause factor graph (expanding stepless temporal literals across `range(horizon + 1)`).
- On hash-bucket hits, `specs_are_isomorphic()` and `DedupIndex` (`find_held_out_matches()`, `is_held_out()`, `is_duplicate()`, `register()`, `register_pair()`) verify exact `nx.is_isomorphic` equivalence (including `MultiDiGraph` unit/supergraph checks for MacroDAGs) so non-isomorphic hash collisions are never falsely rejected.
- `canonicalize_spec()` is idempotent across all 8 single theories and MacroDAGs.

### Held-Out Pools Indexed by `DedupIndex.from_repo_held_out()`

1. `catalogs/*/canonical.json` (including nested `unsat_twin` specs where present).
2. `specs/pair_exclusion/*.json` (plus synthesized UNSAT twins via `make_twin()`).
3. `generated/macro_dag/*.json` (all `44` benchmark MacroDAG twins).

> [!IMPORTANT]
> `catalogs/pair_exclusion/annotated_n*.json` is **intentionally excluded** from `from_repo_held_out()`. Those files are exhaustive graph enumerations for small `n <= 10`, not held-out evaluation benchmarks; indexing them would block valid small-graph training draws.

`DedupIndex.register_pair(sat_spec, unsat_spec)` checks both twins atomically before mutating batch state:
- Any exact-isomorphism-verified match on `dedup_hash`, `exact_hash`, or held-out `structure_hash` rejects the pair without adding either twin to `seen_*`.
- Shifting only the scalar bound (`k + 1`, `budget + 1`, etc.) on a held-out graph is still rejected via `held_out_structure_hashes` (verified with `check_bound=False`).
- Pairs where `sat_fp` and `unsat_fp` collide and are isomorphic (`check_bound=True`) are rejected.

---

## 6. Output Formats, Twin Splitting & RLVR Integration

### Twin Splitting (`--twin-split`)

| Mode | Shard Filenames | Behavior |
|---|---|---|
| `paired` | `shard_0000.{jsonl,json}`, ... | Preserves emission order (`SAT` then `UNSAT` for each `pair_id`) |
| `shuffled` | `shard_0000.{jsonl,json}`, ... | Shuffles with `random.Random(seed * 1_000_003 + 17)` plus a deterministic de-adjacency pass so no two adjacent records share `pair_id` when `total_pairs >= 2` |
| `separate_shards` | `shard_sat_0000.*`, `shard_unsat_0000.*` | Partitions SAT and UNSAT records into separate shard groups and tags `"split": "sat" | "unsat"` on each entry of `manifest["shards"]` |

`manifest.json` records `"export_format"`, `"include_rlvr_fields"`, `"twin_split"`, `"require_unsat_cert"`, accurate `sat_records` / `unsat_records` across all formats, and per-shard SHA-256 digests.

### Export Schemas (`--export-format` & `--include-rlvr-fields`)

1. **`raw` (default, `include_rlvr_fields=False`)**: Emits the minimal `schema_version: "1"` record:

```json
{
  "schema_version": "1",
  "record_id": "single_bipartite_vertex_cover_0000_sat",
  "pair_id": "single_bipartite_vertex_cover_0000",
  "kind": "single_theory",
  "theory": "bipartite_vertex_cover",
  "motif": null,
  "sat": true,
  "level": 1,
  "theme": "logistics",
  "bridge_mode": null,
  "prose": "...",
  "spec": { "...": "certified spec JSON accepted by verify_puzzle.py" },
  "dedup_hash": "<64-hex>",
  "structure_hash": "<64-hex>",
  "exact_hash": "<64-hex>",
  "unit_hashes": {},
  "curriculum_metadata": {
    "mode": "training",
    "seed": 42,
    "sub_seed": 123456,
    "has_scalar_bound": true,
    "slack": 1,
    "deficit": 2,
    "check_nontriviality": true,
    "level": 1,
    "theme": "logistics",
    "bridge_mode": null,
    "motif": null,
    "skeleton": null,
    "sink_slack": null,
    "sink_deficit": null
  }
}
```

For MacroDAG records, `kind` is `"macro_dag"`, `theory` is `"macro_dag"`, `motif` is one of the 10 active motifs (or legacy alias if explicitly requested), `bridge_mode` is `"explicit"` or `"latent"`, `unit_hashes` maps each unit ID to its `dedup_hash`, `curriculum_metadata.skeleton` names the skeleton filename, and `sink_slack` / `sink_deficit` record the per-sink calibration maps (while `slack` / `deficit` are `null`).

2. **`raw` with `--include-rlvr-fields`**: Attaches `"name_map"` (`None` for MacroDAGs), `"unit_name_maps"` (`None` for single theories), `"require_unsat_cert"`, `"prompt"`, and `"oracle_response"` computed via `verifiers/rlvr_reward.py`.
3. **`rlvr`**: Converts each enriched record with `verifiers.rlvr_reward.to_rlvr_example(...)`, emitting `item_id`, chat `prompt`, `ground_truth`, `oracle_response`, and `metadata` (including `pair_id`, `bridge_mode`, `dedup_hash`, `structure_hash`, `exact_hash`, `skeleton`).
4. **`sft_chat`**: Converts each enriched record with `verifiers.rlvr_reward.to_sft_chat_example(...)`, emitting `item_id`, `messages` (`system` / `user` / `assistant`), and `metadata` (including the same provenance keys).

### Grading & Prompt Integration (`verifiers/rlvr_reward.py`)

```python
from verifiers.rlvr_reward import (
    format_training_prompt,
    score_completion,
    to_rlvr_example,
    to_sft_chat_example,
)

# Works directly on raw records (with or without --include-rlvr-fields)
prompt = format_training_prompt(record, require_unsat_cert=True)
reward_res = score_completion(record, completion_text, require_unsat_cert=True)
assert reward_res.reward == 1.0 and reward_res.passed

# Or score exported rlvr records via ground_truth
rlvr_res = score_completion(rlvr_row["ground_truth"], completion_text, require_unsat_cert=True)
```

### RLVR Trainer Integration Contract

- **Prompt styles (`--prompt-style {json_only, reasoning_json}`):** `json_only` uses `DEFAULT_SYSTEM_PROMPT` (direct JSON output). `reasoning_json` uses `REASONING_JSON_SYSTEM_PROMPT` (step-by-step reasoning followed by a fenced `json` code block with no trailing text).
- **3-stage strict JSON extraction (`_parse_json_object()`):** Rejects duplicate JSON object keys (at any nesting depth, including unicode escapes), non-standard constants (`NaN`, `Infinity`, `-Infinity`), and catches `RecursionError` as a parse error. Parses completions via (1) direct full-string JSON object, (2) a linear `O(N)` Markdown fenced code block scanner (inspecting only the final closed fenced block with no fallback to earlier blocks or stage 3, and rejecting trailing non-whitespace text or unclosed fences), and (3) unfenced reasoning prefix followed by a single trailing balanced JSON object ending the response with no trailing non-whitespace text, verified by a linear `O(N)` prefix container/boundary check (`in_dq`, `brace_depth`, `bracket_depth`, and boundary delimiter rules) to block container, unclosed-string, and adjacent-JSON smuggling.
- **Shaped reward breakdown (`score_completion(..., shaped=True)`):** By default (`shaped=False`), `score_completion()` returns binary `1.0` / `0.0`. With `shaped=True`, `components` allocates `format` (`0.10`), `sat` (`0.20`), and `proof` (`0.70 * proof_credit`), capped at `0.999999` on any non-passing completion. Bare-verdict guesses without a valid witness or UNSAT certificate therefore cap at `<= 0.30`.
- **Concurrency & `_SOLVE_LOCK`:** `verifiers/rlvr_reward.py` guards `theory.solve()` with a process-local `threading.Lock` (`_SOLVE_LOCK`) because Z3's C++ global context is not thread-safe. For parallel reward evaluation across a batch, use `ProcessPoolExecutor` rather than `ThreadPoolExecutor`.
- **MacroDAG prompt-length tail sizing:** Multi-unit `MacroDAG` prompts (especially `hourglass`, `chain4`, and `latent` supergraphs) have a heavier token tail than single-theory prompts. Size trainer `max_prompt_length` and `max_completion_length` for the MacroDAG tail, and pass `--max-prompt-chars` with `--pairs-per-motif 0` when you need a strict cap on single-theory prompts. Combining the cap with generated MacroDAG slices is rejected instead of silently ignoring it.
- **Shared 3-theme caveat:** All 8 Core Suite theories share 3 universal narrative themes (`lab_protocol`, `logistics`, `server_ops`; `3 x 8 = 24` files, plus `2` `pair_exclusion`-only themes `river` and `space_station` = `26` total under `prose/prompts/*/themes/`). Large deterministic training draws therefore cycle a compact surface grammar; pair synthetic shards with broader mixtures or `L3` adaptation to limit template overfitting.

---

## 7. Verification & Dataset Auditing

To verify generated specs directly with the Core Suite verifiers and Gate 4 [`nontriviality-cliff`] cliffs, extract `record["spec"]` to JSON files and run:

```bash
.venv/bin/python -m tools.verify_puzzle \
  --check-nontriviality --allow-unpaired /tmp/sampled_specs/*.json
```

### Dataset & Catalog Auditor (`cspgen audit-dataset`)

`scripts/training/audit_dataset.py` (`python3 -m cspgen audit-dataset`) validates generated training batches (`raw`, `rlvr`, `sft_chat`, including `separate_shards`), loose `.json`/`.jsonl` spec or catalog files, and spec directories:

```bash
# Audit a training batch directory with oracle re-verification and strict warning checks
.venv/bin/python -m cspgen audit-dataset /tmp/training_batch \
  --verify-oracles --strict --json \
  --output /tmp/audit_report.json \
  --markdown-output /tmp/audit_report.md

# Audit loose spec or catalog files
.venv/bin/python -m cspgen audit-dataset specs/pair_exclusion/ --json
```

**Checks performed:**
- **Integrity:** Pure-ASCII UTF-8 bytes, `manifest.json` required keys and aggregate counts, per-shard SHA-256 and record counts, `shard["split"]` polarity matching, unlisted `shard_*.json(l)` detection (`unlisted_shard_file` warning), per-format record schema validation, and pure-ASCII prose/prompt/message text.
- **Leakage & Deduplication:** Fresh `canonicalize_spec()` + `fingerprint_spec()` verification against stored hashes (`hash_mismatch`), held-out leakage checks via `DedupIndex.from_repo_held_out()` and `find_held_out_matches()` (`held_out_leak` with exact-isomorphism bucket-hit verification and source provenance), and intra-dataset duplicate checks verified via `specs_are_isomorphic()` (`intra_dataset_duplicate`). For `sft_chat` records without `spec`, audits stored `metadata` hashes.
- **Telemetry & Gate 4 [`nontriviality-cliff`] Cliffs:** SAT/UNSAT balance (`sat_unsat_imbalance` warning when imbalanced), slice distributions (`kind`, `theory`, `motif`, `level`, `theme`, `bridge_mode`), `slack`/`deficit` histograms, prose char/word percentiles, and Gate 4 [`nontriviality-cliff`] cliff margins across all scalar-bounded single-theory and MacroDAG units (`gate4_cliff_violation`).
- **Oracle & Prompt-Integrity Verification (`--verify-oracles`):** Re-verifies every `spec` via `THEORY_REGISTRY` or `_check_macro_dag_spec(..., allow_unpaired=True)`, deterministically re-renders `L0`-`L2` prompts from `spec`/metadata (without trusting stored `prose`, `name_map`, `unit_name_maps`, `unit_order`, or `unit_theories`), validates exact turn counts/keys/roles/system prompts/instruction prefixes for `rlvr`, `raw` (requiring `prompt`/`prompt_style`/`require_unsat_cert` when `manifest["include_rlvr_fields"]` is `true` or `oracle_response` is present), `sft_chat` (including strict line-by-line validation of MacroDAG witness, `unsat_certificate`, and `bridge_values` schema sections plus `level`, `bridge_mode`, and single-theory checks), and `L3` records (plus `unit_order`/`unit_theories` against `spec` and manifest-level `mode`/`export_format`/`levels`/`prompt_style`/`require_unsat_cert`/`include_rlvr_fields` validation), and grades every present `oracle_response` via `verifiers.rlvr_reward.score_completion(..., require_unsat_cert=..., alcuin_deadlock_cert=...)`. Prompt mismatches emit `prompt_integrity_mismatch` as a `"warning"` when non-strict and as an `"error"` (failing `oracle_verification["passed"]` and overall `ok`) under `--verify-oracles --strict`; clean `sft_chat` and `L3` records count in `prompts_skipped` with zero findings. Missing `oracle_response` records increment `oracles_skipped`. Raw/RLVR records with missing scoring metadata still emit an `oracle_response_missing` warning, while SFT chat records intentionally omit it and do not warn.

**Exit semantics:** Exits `0` iff `ok` is `True` (zero `"error"` findings, and zero `"warning"` findings under `--strict`), else exits `1` (printing pure-ASCII JSON to stdout when `--json` is passed).

---

## 8. Calibration & Research Recipes

Pair training runs with [Receiver Evaluation Guide](receiver_eval_guide.md) (`eval-pilot` and `analyze-eval`), then feed the report to `calibrate-batch`.

### Baseline difficulty gate (30%-70% band)

Run `eval-pilot` on the target checkpoint **before** training:
- **`< 10%` pass rate:** high risk of GRPO zero-gradient collapse (all-fail groups). Ease the puzzle: a smaller `--size-profile`, `--bridge-mode explicit`, or single theories instead of MacroDAGs.
- **`30%`-`70%` pass rate:** target RLVR training band with strong reward variance.
- **`> 90%` pass rate:** saturation. Escalate to a larger `--size-profile`, `--bridge-mode latent`, `--eval-suite all`, or tighter bounds for `critical_path_scheduling`.

**Prose is a separate axis.** Prose exists to convey the puzzle, so prose level is not a difficulty setting. If a slice collapses, rerun `eval-pilot` at `--level 0` as a diagnostic: a recovery at `L0` means the model was failing to read the puzzle, not to solve it. `--prompt-style reasoning_json` is a similar check on answer format.

### Calibrating the next batch (`calibrate-batch`)

`scripts/training/calibrate_batch.py` turns an `eval-pilot` report into `build-training-batch` configurations:

```bash
python3 -m cspgen calibrate-batch /tmp/eval_l2_latent.json \
  --build-manifest generated/training/manifest.json --seed 43 \
  --output /tmp/next_batch.json
```

Current settings default to those of `build-training-batch`; `--build-manifest` or explicit flags replace them. Calibration often emits several batches with different settings, so repeat `--build-manifest` once per batch when you calibrate from them: each slice starts from the manifest that built it. Builder settings are global per run, so the output has one record per slice (`slices`) and groups slices with equal settings into `batches`, each with a `config` and an equivalent `argv`.

| Pass rate | Band | Move |
|---|---|---|
| `< 10%` | `collapsed` | 2 rungs easier |
| `10%` to `< 30%` | `below_band` | 1 rung easier |
| `30%`-`70%` | `in_band` | hold |
| `> 70%` to `90%` | `above_band` | 1 rung harder |
| `> 90%` | `saturated` | 2 rungs harder |
| fewer than `--min-trials` (`10`) valid trials | `insufficient_data` | hold |

A move takes one rung on each knob in the order below before returning to the first knob. Rungs that would not change a slice are skipped, and `ladder_exhausted` reports when too few remain. `levels` and `prompt_style` are never changed.

| Knob | Easier to harder | Applies to |
|---|---|---|
| `size_profile` | `eval_matched`, `default`, `frontier` | Single theories. The first two profiles build the same sizes, and count as one rung, for `pair_exclusion`, `step_precedence`, `binary_clause_logic` and `temporal_clause_logic`. A large slack or deficit can also force two profiles to the same size (`default` and `eval_matched` for `weighted_exclusion`, `frontier` and `default` for `pair_exclusion`, where `max(3, 2 * deficit) + slack` above `6` is enough); such a rung is skipped when it changes no size anywhere in the two ranges |
| `slack_range`, then `deficit_range` | larger to smaller | `critical_path_scheduling` only |
| `bridge_modes` | `explicit`, both, `latent` | MacroDAG motifs. `latent` makes the solver compute upstream values, which is reasoning dependency rather than wording |

Bounds are left alone elsewhere because narrow ranges let simple counts reveal the verdict (see [Verdict leakage](#verdict-leakage)), and because a tighter bound can also build a smaller puzzle. Moving slack from `2` to `0` cuts `parallel_workflow_cover` from about `24` to `16` tasks.

- **API errors:** trials failing with `receiver_error`, `missing_response` or `invalid_response_entry` are excluded from pass rates. Reports without `trials`, and `--oracle` reports, are refused.
- **Output problems:** a slice is held, not eased, when at least half of its failures were truncated or did not parse. Raise `eval-pilot --max-tokens` or fix the answer format, then re-measure.
- **Confidence:** `confidence` is `low` when the 95% Wilson interval reaches into a band that would call for a different direction.
- **Motif labels:** `eval-pilot` classifies motifs by topology, so `budget_*` skeletons count toward `linear_2` and `negative_scale` never appears in a report. It is carried over when a `--build-manifest` includes it; without one it is left out, with a warning. Trials labelled `other` or `unknown` are skipped with a warning.
- **Slices on one side only:** with `--build-manifest`, a slice that was built but is not in the report is carried over unchanged. A slice that is in the report but in no manifest is held and left out of the batches (`batch_id` is null), because its current settings are unknown. Both cases are listed in `warnings`. A slice may be in only one manifest.
- **Repeated data:** a held slice built with the previous seed can regenerate the previous batch; pass a new `--seed`.

#### One recommendation per checkpoint

`eval-pilot --canonical-suite` scores a fixed held-out set. Its pass rates track the model, not the settings of the last batch, so harder training data does not lower them and applying the same report again walks to the end of the ladder. Apply each recommendation once, train, and re-evaluate the new checkpoint before calibrating again.

The canonical suite is also too small to calibrate most motifs. It has `22` `linear_2` trials but only `2` to `6` for each other motif (with `--eval-suite all`), below the default `--min-trials` of `10`, and `--per-theory-pairs` adds single-theory trials only.

To measure the current settings directly, and give each motif enough trials, evaluate a small probe batch. `eval-pilot` reads spec files rather than shards, so extract `record["spec"]` first. Five pairs per slice give `10` trials:

```bash
# Add the current --size-profile, --slack-range and --deficit-range flags, and a seed not used for training
python3 -m cspgen build-training-batch --seed 1042 \
  --pairs-per-theory 5 --pairs-per-motif 5 --output-dir /tmp/probe

python3 - <<'PY'
import json
from pathlib import Path

out = Path("/tmp/probe_specs")
out.mkdir()
for shard in sorted(Path("/tmp/probe").glob("shard_*.jsonl")):
    for line in shard.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        path = out / f"{record['record_id']}.json"
        path.write_text(json.dumps(record["spec"]), encoding="utf-8")
PY

python3 -m cspgen eval-pilot /tmp/probe_specs --level 0 --bridge-mode latent \
  --require-unsat-cert --model "$RECEIVER_MODEL" -o /tmp/probe_report.json

python3 -m cspgen calibrate-batch /tmp/probe_report.json \
  --build-manifest /tmp/probe/manifest.json --seed 43
```

`eval-pilot` renders every spec at one `--level` and `--bridge-mode`, whatever the batch used. To probe several emitted batches, build each one with its own settings, put all the extracted specs in one `eval-pilot` run, and pass every probe's manifest to `calibrate-batch`. Extra MacroDAG twins from `synthesize-dag --mode training` can be passed the same way, alone or together with `--canonical-suite`.

### Four core research targets

1. **Hallucination Rescue:** Reduce `false_sat_rate` and `cert_gaming_delta` on UNSAT twins under `--require-unsat-cert`.
2. **Token Efficiency:** Shift the accuracy-vs-token/cost frontier tracked in `analyze-eval`'s `pareto_table`.
3. **Compositional $p^k$ Resilience:** Close the gap between observed composed accuracy and independent $p^k$ baseline (`yield_ratio_vs_pk`, `explicit_vs_latent`).
4. **Tool-Armed Formalization:** Compare extraction + symbolic solver delegation against direct in-weights solving.

### Five pre-run scoping questions

1. Which slice puts the baseline model in the 30%-70% band?
2. What single-theory vs. `MacroDAG` ratio matches the target capability without stalling throughput?
3. Does the model require `reasoning_json` (and what `max_prompt_length` / `max_completion_length` covers the MacroDAG tail)?
4. Are anti-shortcut controls active (`--require-unsat-cert`, `--twin-split separate_shards` or `shuffled`, and `audit-dataset --verify-oracles --strict`)?
5. Which external OOD reasoning benchmarks will measure transfer beyond `cspgen` templates?

### 3-arm Hallucination Rescue ablation recipe

- **Arm A (Baseline):** Evaluate the base checkpoint directly (no RLVR).
- **Arm B (Verdict-only RLVR):** Build shards with `python3 -m cspgen build-training-batch --export-format rlvr --no-require-unsat-cert` and score with binary verdict grading.
- **Arm C (Certificate-gated RLVR):** Build shards with:
  ```bash
  python3 -m cspgen build-training-batch \
    --seed 42 \
    --pairs-per-theory 20 \
    --pairs-per-motif 10 \
    --export-format rlvr \
    --require-unsat-cert \
    --twin-split separate_shards \
    --prompt-style reasoning_json \
    --output-dir /tmp/training_arm_c
  ```
- **Evaluate & compare all three arms** with identical held-out settings:
  ```bash
  python3 -m cspgen eval-pilot \
    --canonical-suite --eval-suite all --per-theory-pairs 10 \
    --level 2 --bridge-mode latent --require-unsat-cert \
    --model "$ARM_MODEL" -o /tmp/eval_arm.json

  python3 -m cspgen analyze-eval \
    /tmp/eval_arm_a.json /tmp/eval_arm_b.json /tmp/eval_arm_c.json \
    --bootstrap-samples 2000 --seed 0 \
    --markdown-output /tmp/ablation_summary.md
  ```
  Primary decision metrics: `pair_accuracy`, `false_sat_rate`, `cert_gaming_delta`, and exact two-sided binomial McNemar `exact_p_value`.
