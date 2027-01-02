# Receiver Evaluation & Experiment Guide

**Status:** Active | **CLI:** `python3 -m cspgen eval-pilot`, `python3 -m cspgen analyze-eval` | **Modules:** `scripts/eval/run_receiver_pilot.py`, `scripts/eval/analyze_eval.py`, `theories/unsat_grading.py`

This guide documents how to run empirical receiver experiments over single-theory and MacroDAG puzzles using `python3 -m cspgen eval-pilot`, grade receiver witnesses deterministically via Core Suite replay validators (`validate_witness()` / `replay_validator()`), and analyze composed $p^k$ yield and multi-report statistics with `python3 -m cspgen analyze-eval` without any LLM judge.

---

## Architecture & Blind Evaluation Boundary

```text
  Proof-Carrying Specs / Catalogs / Certified Prose
  (specs/, catalogs/, generated/macro_dag/, generated/prose_*/)
           |
           v   [render_deterministic() / render_macro_dag() / certified prose]
  Blind Receiver Prompt  (prose + empty witness JSON schema ONLY)
           |
           +--> Method 1: --oracle              -> Core Suite solvers (sanity / 100% gate)
           +--> Method 2: --model <litellm>     -> Live LLM API + token/USD telemetry
           +--> Method 3: --dump-prompts        -> External runner / sandboxed agent
                          + --responses-file       -> Deterministic grading
```

Proof-carrying spec files (`specs/`, `catalogs/`, `generated/macro_dag/`) store formal ground-truth certificates (`sat`, `model`, `edges`, `formal_records`). **`eval-pilot` never forwards those fields to the receiver.** Every prompt contains only the natural-language problem statement plus the expected JSON output schema.

---

## 1. Experimental Axes & CLI Options

| Axis / Flag | Options | Notes |
|---|---|---|
| **Difficulty level** | `--level {0, 1, 2, 3}` | `L0` explicit, `L1` behavioral verbs, `L2` masked double negation (`$0` deterministic templates via `render_deterministic()` / `render_macro_dag()`). `L3` requires pre-certified narrative files (`certified: true`). See [Prose Difficulty](../prose_difficulty.md). |
| **Suite selection** | `--canonical-suite` vs positional `[inputs ...]` | `--canonical-suite` loads `1` balanced SAT/UNSAT pair per theory across all `8` Core Suite theories (`16` trials, skipping `_prose_evaluation: false` specs) plus the MacroDAG slice selected by `--eval-suite`. Pass `--per-theory-pairs N` to scale single-theory pairs (all `8` Core Suite theories provide `10` balanced held-out pairs - `10` non-skipped pairs in `specs/pair_exclusion/` and `10` pairs in each of the `7` `catalogs/<theory>/canonical.json` files - so `--per-theory-pairs 10` runs with zero shortfall for `160` single-theory trials). Add `--allow-shortfall` to warn instead of erroring when a theory has fewer pairs, `--no-macro-dag` for single-theory only, or explicit file/directory paths for custom slices. |
| **MacroDAG slice** | `--eval-suite {canonical, advanced_motifs, all}` | Applies when `--canonical-suite` is enabled: `canonical` (default) loads `12` linear skeletons (`24` MacroDAG trials -> `40` total at 1-pair, `104` at 5-pair, `184` at 10-pair); `advanced_motifs` loads `10` multi-branch and converging skeletons (`20` MacroDAG trials -> `36` total at 1-pair, `180` at 10-pair); `all` loads all `22` skeletons (`44` MacroDAG trials -> `60` total at 1-pair, `204` at 10-pair). |
| **MacroDAG bridge mode** | `--bridge-mode {explicit, latent}` | `explicit` (default) includes injected downstream bounds or active `ENTITY_SET` entity lists (in destination themed names) in bridge sentences, rendering already-projected `unit_specs` directly. `latent` withholds scalar bounds and active subset lists (rendering `supergraph_unit_specs` with distractor relations for byte-identical downstream `ENTITY_SET` phases between SAT/UNSAT twins), forcing sequential solving and active-subset projection. |
| **Prompt framing** | `--prompt-style {json_only, reasoning_json}` | `json_only` (default) requests a direct JSON object. `reasoning_json` instructs step-by-step reasoning followed by a fenced `json` code block with no trailing text. |
| **Domain theme** | `--theme THEME` | Optional domain theme slug applied when rendering raw specs or MacroDAGs (e.g., `lab_protocol`, `logistics`, `server_ops`). |
| **UNSAT proof grading** | `--require-unsat-cert` | Opt-in flag (off by default) requiring verifiable UNSAT proof certificates on `"sat": false` responses (plus upstream SAT witnesses along `scale > 0` / `ENTITY_SET` paths in MacroDAGs) to prevent bare-verdict gaming. |
| **Alcuin deadlock cert** | `--alcuin-deadlock-cert` | Opt-in flag (requires `--require-unsat-cert`) enabling Csorba dual max-flow UNSAT certificates for `pair_exclusion` Alcuin deadlocks (`capacity == tau`) instead of marking them `out_of_scope`. |
| **Diagnostic trace** | `--diagnostic-trace` | Opt-in MacroDAG triage flag requesting `bridge_values` and `unit_sat` (excluded from pass/fail grading). |
| **Live API controls** | `--model`, `--temperature`, `--max-tokens`, `--concurrency N` | Overrides `RECEIVER_MODEL` / `PROSE_MODEL`, sampling temperature (default `0.0`), completion cap (default `2048`), and concurrent `litellm` worker threads (default `1`; trials are reassembled in exact input order). |
| **CI gates & JSON output** | `--min-pass-rate R`, `--fail-on-incomplete-oracle`, `--json` | Opt-in CI gates (all off by default): `--min-pass-rate` requires overall `pass_rate >= R` (`R in [0.0, 1.0]`, fails closed on `0` trials); `--fail-on-incomplete-oracle` requires `--oracle` and fails closed unless `total_trials > 0` and `passed_trials == total_trials`. `--json` emits pure-ASCII JSON reports or error envelopes (`INVALID_ARGS`, `MISSING_MODEL_CONFIG`, `GATE_REJECTED`) to stdout. Exits `0` on pass, `1` on invalid args/IO/config errors, `2` on gate failure (while still writing `--output` and `--markdown-output`). |

---

## 2. Execution Methods

### Method 1: Offline Oracle Verification (`--oracle`, `$0`)

Run this first after any renderer, bridge template, schema, or suite change to confirm `100%` end-to-end grading health (`40 / 40` on `canonical`, `36 / 36` on `advanced_motifs`, `60 / 60` on `all` at `--per-theory-pairs 1`, or `160 / 160` single-theory / `184 / 184` `canonical` / `204 / 204` `all` at `--per-theory-pairs 10`):

```bash
# Canonical suite at L2 explicit and L2 latent (40 / 40 expected)
python3 -m cspgen eval-pilot \
  --canonical-suite --level 2 --bridge-mode explicit --oracle \
  -o /tmp/oracle_l2_explicit.json

python3 -m cspgen eval-pilot \
  --canonical-suite --level 2 --bridge-mode latent --oracle \
  -o /tmp/oracle_l2_latent.json \
  --markdown-output /tmp/oracle_l2_latent.md

# Advanced motifs slice (36 / 36 expected) & full 22-skeleton suite (60 / 60 expected)
python3 -m cspgen eval-pilot \
  --canonical-suite --eval-suite advanced_motifs --level 2 --bridge-mode latent --oracle

python3 -m cspgen eval-pilot \
  --canonical-suite --eval-suite all --level 2 --bridge-mode latent \
  --theme logistics --oracle --diagnostic-trace \
  -o /tmp/oracle_all_l2_latent_logistics.json \
  --markdown-output /tmp/oracle_all_l2_latent_logistics.md

# Full 10-pair held-out oracle gate with zero shortfall (204 / 204 expected)
python3 -m cspgen eval-pilot \
  --canonical-suite --per-theory-pairs 10 --eval-suite all \
  --level 2 --bridge-mode latent --oracle --require-unsat-cert \
  -o /tmp/oracle_all_p10_l2_latent_unsat_cert.json

# Include opt-in Csorba dual max-flow UNSAT certificates for Alcuin deadlocks
python3 -m cspgen eval-pilot \
  --canonical-suite --eval-suite all --level 2 --bridge-mode latent \
  --oracle --require-unsat-cert --alcuin-deadlock-cert \
  -o /tmp/oracle_all_l2_latent_alcuin_cert.json
```

### Method 2: Live LLM API Evaluation (`litellm`)

Install the optional LLM extra (`pip install ".[llm]"`), configure API credentials in `.env` or environment variables (`RECEIVER_MODEL`, `PROSE_MODEL`, and provider API keys), and run a staged sweep:

```bash
export RECEIVER_MODEL=openrouter/google/gemini-2.5-flash-lite

# Step 1: L0 single-theory formatting & schema sanity check (16 trials)
python3 -m cspgen eval-pilot \
  --canonical-suite --level 0 --no-macro-dag \
  --temperature 0.0 --max-tokens 2048 \
  -o /tmp/eval_l0_single.json \
  --markdown-output /tmp/eval_l0_single.md

# Step 2: L2 single-theory baseline sweep (16 trials, $0 wrap cost)
python3 -m cspgen eval-pilot \
  --canonical-suite --level 2 --no-macro-dag \
  -o /tmp/eval_l2_single.json \
  --markdown-output /tmp/eval_l2_single.md

# Step 3: Full L2 explicit vs L2 latent MacroDAG + baseline sweep (40 trials each)
python3 -m cspgen eval-pilot \
  --canonical-suite --level 2 --bridge-mode explicit \
  --concurrency 8 \
  -o /tmp/eval_l2_explicit.json \
  --markdown-output /tmp/eval_l2_explicit.md

python3 -m cspgen eval-pilot \
  --canonical-suite --level 2 --bridge-mode latent \
  --concurrency 8 \
  -o /tmp/eval_l2_latent.json \
  --markdown-output /tmp/eval_l2_latent.md
```

Pass `--model <provider/model>` to override `RECEIVER_MODEL` / `PROSE_MODEL`. Live `litellm` runs automatically populate `prompt_tokens`, `completion_tokens`, `total_tokens`, `cost_usd`, and `cost_per_passed_trial_usd`.

### Method 3: Decoupled Dump-and-Grade (`--dump-prompts` + `--responses-file`)

Use this two-step workflow for batch inference queues, external evaluation harnesses, or isolated sandboxed runners:

1. **Export blind prompts** (strips all ground-truth `spec` and `sat` metadata):

   ```bash
   python3 -m cspgen eval-pilot \
     --canonical-suite --level 2 --bridge-mode latent \
     --dump-prompts /tmp/prompts_l2_latent.json
   ```

   Each entry in `/tmp/prompts_l2_latent.json` has shape:

   ```json
   {
     "item_id": "budget_t21_t22a_sat",
     "kind": "macro_dag",
     "theory": "macro_dag",
     "level": 2,
     "prompt": "Solve the coupled multi-phase problem described below..."
   }
   ```

2. **Collect receiver completions** into a JSON object keyed by `item_id`. Each value may be either a raw completion string or an object `{"text": "<completion>", "latency_s": <float>}` (with optional `"error": "<msg>"` to isolate transport failures):

   ```json
   {
     "budget_t21_t22a_sat": {
       "text": "{\"sat\": true, \"unit_witnesses\": {...}}",
       "latency_s": 1.62
     }
   }
   ```

   > [!IMPORTANT]
   > **Sandboxed runner isolation:** When executing completions in an agentic or tool-capable harness, disable file, shell, MCP, and subagent tools so the receiver solves solely from `item["prompt"]`. Note that external runners without API usage telemetry record `total_tokens=0` and `cost_usd=0.0`.

3. **Grade deterministically via `--responses-file`:**

   ```bash
   python3 -m cspgen eval-pilot \
     --canonical-suite --level 2 --bridge-mode latent \
     --model external/my-receiver \
     --responses-file /tmp/responses_l2_latent.json \
     -o /tmp/eval_l2_latent.json \
     --markdown-output /tmp/eval_l2_latent.md
   ```

### Method 4: Evaluating Targeted Subsets

Instead of `--canonical-suite`, pass explicit spec files or directories as positional arguments to isolate specific difficulty regimes (for example, 2-unit MacroDAG specs excluding `pair_exclusion` state-space search):

```bash
FILES=(
  generated/macro_dag/budget_t21_t22a_sat.json
  generated/macro_dag/budget_t21_t22a_unsat.json
  generated/macro_dag/budget_t31_t22b_sat.json
  generated/macro_dag/budget_t31_t22b_unsat.json
  generated/macro_dag/linear_t11_t12b_sat.json
  generated/macro_dag/linear_t11_t12b_unsat.json
  generated/macro_dag/linear_t21_t22a_sat.json
  generated/macro_dag/linear_t21_t22a_unsat.json
  generated/macro_dag/linear_t31_t11_sat.json
  generated/macro_dag/linear_t31_t11_unsat.json
  generated/macro_dag/linear_t32_t11_sat.json
  generated/macro_dag/linear_t32_t11_unsat.json
  generated/macro_dag/proposition_count_t31_t22b_sat.json
  generated/macro_dag/proposition_count_t31_t22b_unsat.json
)

python3 -m cspgen eval-pilot "${FILES[@]}" --level 0 --bridge-mode latent --oracle

python3 -m cspgen eval-pilot "${FILES[@]}" --level 0 --bridge-mode latent \
  --model "$RECEIVER_MODEL" -o /tmp/eval_l0_2unit_noss_latent.json
```

### Method 5: Pre-Certified `L3` Narrative Evaluation

Because `L3` narratives are generated by `adapt()` and round-trip certified, certify the specs first and then pass the certified JSON outputs (`"certified": true`) into `eval-pilot`:

```bash
# 1. Certify single-theory L3 prose
PROSE_MODEL=openrouter/google/gemini-2.5-flash \
  python3 -m cspgen certify-prose specs/pair_exclusion/n6_tau2_lmin7.json \
  --level 3 --adapt-model anthropic/claude-sonnet-4-6 \
  -o /tmp/prose_l3/n6_tau2_lmin7_cert.json

# Or certify a MacroDAG at L3
PROSE_MODEL=openrouter/google/gemini-2.5-flash \
  python3 -m cspgen certify-prose-dag \
  generated/macro_dag/budget_t21_t22a_sat.json \
  --level 3 --adapt-model anthropic/claude-sonnet-4-6 \
  -o /tmp/prose_dag/budget_t21_t22a_sat_l3_cert.json

# 2. Evaluate the certified JSON file(s)
python3 -m cspgen eval-pilot \
  /tmp/prose_l3/n6_tau2_lmin7_cert.json \
  /tmp/prose_dag/budget_t21_t22a_sat_l3_cert.json \
  --model "$RECEIVER_MODEL" \
  -o /tmp/eval_l3_certified.json
```

`eval-pilot` rejects any pre-wrapped prose file whose `"certified"` flag is not `true`.

---

## 3. Prompt Contract, Witness Schemas & Grading Codes

### Expected JSON Output Contracts

- **Single-theory prompt (default):**
  ```json
  {
    "sat": true,
    "witness": { ... }
  }
  ```
  (`"witness": null` when `"sat": false`)

- **Single-theory prompt (`--require-unsat-cert`):**
  ```json
  {
    "sat": false,
    "witness": null,
    "unsat_certificate": { ... }
  }
  ```
  (`"witness": { ... }` and `"unsat_certificate": null` when `"sat": true`; `"unsat_certificate": null` on UNSAT only for `pair_exclusion` Alcuin deadlocks with `capacity >= tau` when `--alcuin-deadlock-cert` is not set)

- **MacroDAG prompt (default):**
  ```json
  {
    "sat": true,
    "unit_witnesses": {
      "u1:...": { ... },
      "u2:...": { ... }
    }
  }
  ```
  (`"unit_witnesses": null` when `"sat": false`)

- **MacroDAG prompt (`--require-unsat-cert`):**
  ```json
  {
    "sat": false,
    "unit_witnesses": {
      "<upstream_uid>": { ... }
    },
    "unsat_unit": "<unsat_uid>",
    "unsat_certificate": { ... }
  }
  ```
  (When `"sat": true`, supply all `"unit_witnesses"` with `"unsat_unit": null` and `"unsat_certificate": null`. When `"sat": false`, `"unsat_unit"` identifies the isolated UNSAT core unit, `"unsat_certificate"` proves that unit's UNSAT verdict per the 4-tier schemas below unless `out_of_scope`, and `"unit_witnesses"` provides valid SAT witnesses for every required upstream unit along `scale > 0` or `ENTITY_SET` dependency paths into `"unsat_unit"`.)

### Witness Schema Hints by Theory

When `"sat"` is `true`, `"witness"` (and each unit entry under `"unit_witnesses"`) must be a JSON object matching the schema below, never a bare JSON list. Legacy `"Order"` / `"Model"` aliases remain accepted during grading for backward compatibility (supplying both `"order"` and `"Order"`, or both `"model"` and `"Model"`, is rejected).

| Theory | Expected Witness Schema |
|---|---|
| `pair_exclusion` (`T1.2`) | JSON object step-indexed bank map `{"0": {"<obj>": "L" \| "R", ...}, ..., "<T>": {...}}` |
| `step_precedence` (`T2.1`) | JSON object `{"order": ["<task_1>", "<task_2>", ...]}` (not a bare list) |
| `critical_path_scheduling` (`T2.2a`) | JSON object `{"order": ["<task>", ...], "critical_path": ["<task>", ...], "critical_path_length": <int>}` |
| `bipartite_vertex_cover` (`T1.1`) | JSON object `{"cover": ["<vertex>", ...]}` (not a bare list) |
| `weighted_exclusion` (`T1.2b`) | JSON object `{"cover": ["<entity>", ...]}` (not a bare list) |
| `parallel_workflow_cover` (`T2.2b`) | JSON object `{"chain_cover": [["<task>", ...], ...]}` (not a bare list) |
| `binary_clause_logic` (`T3.1`) | JSON object `{"model": {"<prop>": true \| false, ...}}` |
| `temporal_clause_logic` (`T3.2`) | JSON object `{"model": {"<prop>": [true \| false, ...], ...}}` |

### 4-Tier UNSAT Certificate Schemas (`--require-unsat-cert`)

All UNSAT certificates are translated from themed surface names via `translate_unsat_certificate()` and verified deterministically without raising via `verify_unsat_certificate()` (`theories/unsat_grading.py`):

- **Tier 1 - Direct Compact Proofs (`4` theories):**
  - `bipartite_vertex_cover` (`T1.1`): `{"matching": [["<vertex_u>", "<vertex_v>"], ...]}` (vertex-disjoint edges in `edges` with `|matching| > k`).
  - `step_precedence` (`T2.1`): `{"cycle": [["<task_1>", "<task_2>"], ["<task_2>", "<task_3>"], ..., ["<task_k>", "<task_1>"]]}` (closed directed cycle of `>=2` dependency edges in `dependencies`).
  - `critical_path_scheduling` (`T2.2a`): `{"critical_path": ["<task_1>", "<task_2>", ...]}` (simple dependency path whose total duration exceeds `deadline`, with optional `"critical_path_duration": <int>`), or `{"cycle": [["<task_1>", "<task_2>"], ..., ["<task_k>", "<task_1>"]]}` if cyclic.
  - `parallel_workflow_cover` (`T2.2b`): `{"antichain": ["<task_1>", "<task_2>", ...]}` (incomparable task antichain of size `> workers`; `"members"` also accepted), or `{"cycle": [["<task_1>", "<task_2>"], ..., ["<task_k>", "<task_1>"]]}` if cyclic.
- **Tier 2 - Receiver-Friendly Simplified UNSAT Schemas (`3` theories):**
  - `weighted_exclusion` (`T1.2b`): prompt schema requests `{"edge_flows": [["<entity_u>", "<entity_v>", <positive_number>], ...]}` (3-element `[u, v, flow]` triples on conflict edges; sum of incident flows at each vertex `<=` its weight and total flow `> budget`). For backward compatibility, the verifier also accepts `{"matching": [["<entity_u>", "<entity_v>"], ...]}` (vertex-disjoint conflict matching whose `min(weight[u], weight[v])` sum exceeds `budget`) and strict `{"flow_dict": ...}` (alone or full duality `{"cut_partition": ..., "flow_dict": ..., "cut_weight": <number>}` with optional `"bipartition"`).
  - `binary_clause_logic` (`T3.1`): `{"contradiction_var": "<prop>", "path_to_neg": ["<prop>", ..., "~<prop>"], "path_to_pos": ["~<prop>", ..., "<prop>"]}` (explicit implication paths in `clauses` proving `x ->* ~x` and `~x ->* x`; literals accept `"~<prop>"` / `"!<prop>"` strings or `{"var": "<prop>", "negated": bool}` dicts).
  - `temporal_clause_logic` (`T3.2`): `{"contradiction_var": "<prop>", "step": <int>, "path_to_neg": [{"var": "<prop>", "step": <int>, "negated": false}, ..., {"var": "<prop>", "step": <int>, "negated": true}], "path_to_pos": [{"var": "<prop>", "step": <int>, "negated": true}, ..., {"var": "<prop>", "step": <int>, "negated": false}]}` (time-unrolled implication cycle at `(contradiction_var, step)` with steps in `[0, horizon]`; `"<lit>@<step>"` strings also accepted).
- **Tier 3 - Scoped Koenig & Opt-In Alcuin Deadlock Certificates (`pair_exclusion` `T1.2`):**
  - When `capacity < tau`: `{"matching": [["<obj_u>", "<obj_v>"], ...]}` (vertex-disjoint predation matching among non-escort objects with `|matching| > capacity`).
  - When `capacity >= tau` (Alcuin deadlocks) with **default** grading (no `--alcuin-deadlock-cert`): explicitly out of scope for compact matching certificates; `"unsat_certificate": null` is accepted (`unsat_cert_status: "out_of_scope"`).
  - When `capacity == tau` (Alcuin deadlocks) with **opt-in `--alcuin-deadlock-cert`**: requires the Csorba dual max-flow certificate matching `ALCUIN_DEADLOCK_CERT_SCHEMA_HINT`:
    ```json
    {
      "algorithm": "csorba_bipartite_mincut",
      "tau": <int>,
      "threshold": <2*tau+1>,
      "unique_mvc": ["<obj>", ...],
      "pair_certificates": [
        {
          "y1": "<obj>",
          "y2": "<obj>",
          "flow_value": <int>,
          "flow_edges": [[["<role>", "<obj_or_null>"], ["<role>", "<obj_or_null>"], <int>], ...]
        }
      ]
    }
    ```
    where `<role>` is in `{__S__, __T__, A, B, C, D}` and terminal nodes `__S__` / `__T__` carry `null` payloads.
- **Tier 4 - MacroDAG Isolated UNSAT Core & Upstream SAT Witnesses:**
  - Enforces single-UNSAT-core isolation (`len(unsat_units) == 1`).
  - Requires `"unsat_unit"` naming the failing unit, `"unsat_certificate"` verified under that unit's theory schema (unless `out_of_scope`), and valid SAT `"unit_witnesses"` for every upstream unit along `scale > 0` or `ENTITY_SET` dependency paths into `unsat_unit` (`required_upstream_sat_units()`).

### Deterministic Failure Reason Reference & `unsat_cert_status`

| `reason` | Cause |
|---|---|
| `parse_error` | Response could not be parsed as a JSON object via `prose_to_spec._parse()`. |
| `invalid_sat_flag` | Missing or non-boolean `"sat"` field (strict `type(pred_sat) is bool`). |
| `sat_mismatch` | Boolean `"sat"` did not match ground-truth satisfiability (false-SAT or false-UNSAT). |
| `invalid_witness_type` | Expected `dict` witness for a SAT instance was missing or wrong type (e.g., a bare JSON list). |
| `invalid_step_key` | `pair_exclusion` witness contained a step key that is not an integer or an ASCII-digit string. |
| `missing_key:order` | `step_precedence` witness lacked `"order"` (and legacy `"Order"`). |
| `conflicting_key:<key>` | Witness contained both receiver-facing `snake_case` and legacy capitalized keys (e.g., both `"order"` and `"Order"`, or both `"model"` and `"Model"`). |
| `missing_unit_witnesses` | MacroDAG SAT response lacked `"unit_witnesses"` dict. |
| `witness_rejected` | `theory.validate_witness(spec, witness)` returned `False` or raised `TypeError`/`KeyError`/`ValueError`. |
| `unit_failed:<uid>:<err>` | First failing topological unit in a MacroDAG SAT trial (e.g., `unit_failed:u2:T2.2a:witness_rejected`). |
| `missing_unsat_certificate` | `--require-unsat-cert` UNSAT response omitted `"unsat_certificate"` (or supplied `null` on a certifying instance). |
| `invalid_unsat_certificate_type` | `"unsat_certificate"` (or a nested certificate field) had an invalid JSON type. |
| `unsat_cert_rejected` | Single-theory UNSAT certificate failed `verify_unsat_certificate()` (or inner theory validation error). |
| `missing_unsat_unit` | MacroDAG `--require-unsat-cert` UNSAT response lacked a valid `"unsat_unit"` string. |
| `wrong_unsat_unit` | MacroDAG `"unsat_unit"` did not match the actual isolated UNSAT core unit ID. |
| `unit_unsat_cert_failed:<uid>:<err>` | MacroDAG UNSAT certificate for `unsat_unit` `<uid>` failed verification with `<err>`. |
| `missing_upstream_unit_witnesses` | MacroDAG UNSAT response omitted `"unit_witnesses"` (or a required upstream unit entry) when `required_upstream_sat_units()` is non-empty. |
| `invalid_unit_witnesses_type` | MacroDAG `"unit_witnesses"` was not a JSON object mapping unit IDs to witness dicts. |
| `upstream_unit_failed:<uid>:<err>` | Required positive-scale / `ENTITY_SET` upstream unit `<uid>` failed SAT witness grading in a MacroDAG UNSAT trial. |
| `unexpected_unsat_unit_witness:<uid>` | MacroDAG UNSAT response supplied a SAT witness in `"unit_witnesses"` for the UNSAT core unit `<uid>` itself. |
| `macro_dag_non_isolated_unsat_core` | MacroDAG spec violated single-UNSAT-core isolation (`len(unsat_units) != 1`) under `--require-unsat-cert`. |
| `missing_response` / `invalid_response_entry` | `--responses-file` omitted `item_id` or stored neither a string nor dict. |
| `receiver_error: <err>` | Live API call raised an exception or `--responses-file` recorded an `"error"` string. |

Each trial record also emits `unsat_cert_status`:
- `verified`: UNSAT certificate (and any required MacroDAG upstream SAT witnesses) verified under `--require-unsat-cert`.
- `out_of_scope`: UNSAT `pair_exclusion` Alcuin deadlock with `capacity >= tau` when `--alcuin-deadlock-cert` is off (verdict-only pass).
- `failed`: `--require-unsat-cert` rejected the UNSAT certificate, `unsat_unit`, or required upstream SAT witness.
- `null`: SAT trials, default grading without `--require-unsat-cert`, or pre-certificate failures (`parse_error`, `invalid_sat_flag`, `sat_mismatch`).

---

## 4. Metrics & Interpreting Reports

Each JSON report contains `summary` (`overall`, `single_theory_overall`, `by_level`, `by_theory`, `macro_dag_yield`, `paired`) and per-item `trials`:

1. **Single-theory accuracy & formatting health:** Check `parse_error` / `invalid_sat_flag` counts first. Near-zero format failures mean errors reflect reasoning difficulty rather than prompt confusion.
2. **Coupled twin-pair metrics (`summary.paired`):** Pairs SAT and UNSAT twins (by explicit `pair_id`, or by stripping `_sat`/`_unsat` from `item_id` and grouping on `(kind, theory, level, stem)`) to report `both_pass`, `sat_only`, `unsat_only`, `both_fail`, `pair_accuracy` (with Wilson 95% CI `pair_accuracy_ci95`), `false_sat_rate` (UNSAT trials predicted SAT), `false_unsat_rate` (SAT trials predicted UNSAT), and `cert_gaming_delta` (UNSAT trials where `predicted_sat` is `false` but the trial failed due to rejected/missing UNSAT certificates or required upstream witnesses). Rendered in Markdown under `## Twin-Pair Metrics` whenever `pair_count > 0`.
3. **Composed $p^k$ Yield (`macro_dag_yield`) & Motif Stratification (`by_motif`):**
   - `mean_expected_pk_baseline`: For each MacroDAG trial over units $(t_1, \dots, t_k)$, computes $\prod_{j=1}^k p(t_j, L)$ using the same-run single-theory pass rates (or `--per-theory-pairs` baselines), then averages across composed trials.
   - `yield_ratio_vs_pk = observed_composed_pass_rate / mean_expected_pk_baseline` and `yield_delta_vs_pk = observed - expected`.
   - Values `< 1.0` quantify **compositional degradation** beyond independent unit difficulty (multi-unit context interference under `explicit`, plus sequential causal arithmetic or subset projection compounding under `latent`).
   - `by_motif` (and the Markdown `### By Topology Motif` table) stratifies MacroDAG pass rates and mean $p^k$ yields across all `9` deterministic topology motifs (`linear_2`, `chain_deep`, `fan_out`, `parallel_chains`, `fan_in`, `diamond`, `skip`, `n_shape`, `hourglass`), matching each trial's `"motif"` field (`by_unit_count` stratifies by unit count alongside `by_motif`).
4. **Benchmarking `ENTITY_SET` motifs & avoiding saturation:**
   - Always pass `--bridge-mode latent` when evaluating converging `ENTITY_SET` motifs (`fan_in`, `diamond`, `skip`, `n_shape`, `hourglass`): `supergraph_unit_specs` and their inactive distractor traps are **only** rendered in `latent` mode (`explicit` mode bypasses supergraphs and prints projected active entities). Whenever `--bridge-mode explicit` is used with `--eval-suite advanced_motifs`, `--eval-suite all`, or any loaded MacroDAG spec containing `supergraph_unit_specs`, `eval-pilot` emits a warning to `stderr` and records a structured `"ENTITY_SET_EXPLICIT_MODE"` entry in the report's `"warnings"` list (without polluting `--json` stdout).
   - Small canonical single-theory `T1.1` / `T2.1` / `T2.2a` items can saturate fast models; non-`T1.2` frontier discrimination relies on latent anti-shortcut supergraph distractors, branching active DAGs, and non-unit weights/durations (see [MacroDAG Guide](macro_dag_guide.md#authoring-anti-shortcut-entity_set-supergraphs--difficulty-calibration)).
   - Every SAT unit witness is graded against the **projected** `unit_specs[uid]` (exact entity-set equality on `Order`, `critical_path`, `chain_cover`, etc.), so retaining any inactive supergraph entity fails `validate_witness()` immediately.
5. **Slicing saved report JSONs:**

```python
import json
from pathlib import Path

rep = json.loads(Path("/tmp/eval_l2_latent.json").read_text())
no_t12_2unit = [
    t for t in rep["trials"]
    if t["kind"] == "macro_dag"
    and len(t["unit_theories"]) == 2
    and "pair_exclusion" not in t["unit_theories"].values()
]
sat = [t for t in no_t12_2unit if t["expected_sat"]]
unsat = [t for t in no_t12_2unit if not t["expected_sat"]]
print(f"2-unit non-T1.2: {sum(t['passed'] for t in no_t12_2unit)}/{len(no_t12_2unit)} "
      f"(SAT {sum(t['passed'] for t in sat)}/{len(sat)}, "
      f"UNSAT {sum(t['passed'] for t in unsat)}/{len(unsat)})")
```

---

## 5. Evaluation Forensics & Multi-Report Comparison (`cspgen analyze-eval`)

Use `python3 -m cspgen analyze-eval` (`scripts/eval/analyze_eval.py`) to run post-hoc single-report forensics and multi-report statistical comparisons across any saved `eval-pilot` JSON reports, including older runs lacking `motif`, `reasoning_tokens`, `unsat_cert_status`, `diagnostic_trace`, or `summary.paired`:

```bash
# Single-report forensics (JSON to stdout)
python3 -m cspgen analyze-eval \
  generated/eval/run_a/report_l2_explicit.json \
  --json

# Multi-report comparison (first path acts as baseline; remaining paths are candidates)
python3 -m cspgen analyze-eval \
  generated/eval/run_a/report_l2_explicit.json \
  generated/eval/run_a/report_l2_latent.json \
  generated/eval/run_a/oracle_l2_explicit.json \
  --bootstrap-samples 2000 --seed 0 \
  --output /tmp/eval_analysis.json \
  --markdown-output /tmp/eval_analysis.md
```

- **Single-report forensics (`reports[]` / `primary`):** Recomputes `paired` twin metrics directly from `trials`, stratifies `by_level` / `by_theory` / `by_motif` and `macro_dag_yield`, maps failing trials into canonical `reason_taxonomy` buckets (`parse_error`, `sat_mismatch`, `witness_rejected`, `unsat_cert_rejected`, `unit_failed`, `missing_response`, `receiver_error`, `other`) plus `by_unit_failed_reason` and `raw_reason_counts`, identifies MacroDAG `first_failing_hop` (`u1`, `u2`, `u3+`, `unknown`, `by_unit_id`), and summarizes `latency_s` / `total_tokens` percentiles (`count`, `mean`, `min`, `p50`, `p90`, `p95`, `max`).
- **Multi-report comparisons (`comparisons[]`):** Aligns trials by `item_id` against `reports[0]` and computes exact two-sided binomial McNemar `exact_p_value`, continuity-corrected `asymptotic_p_value`, deterministic seeded paired bootstrap `delta_ci95`, `pair_accuracy_delta`, `cert_gaming_delta_shift`, MacroDAG $p^k$ yield shifts, `explicit_vs_latent` summary (when both bridge modes are present), and a cost/token/accuracy `pareto_table` with `pareto_optimal` flags.

### Reasoning-Regression CI Gates & Exit Codes

Both `eval-pilot` and `analyze-eval` provide opt-in CI gate flags (omitting all gate flags preserves exit `0` behavior). Exit codes follow a uniform contract:

- `0`: All enabled gates passed (or no gates enabled).
- `1`: Invalid CLI arguments / out-of-range thresholds / incompatible flag combinations (e.g., comparison-only gates with 1 report, or `--fail-on-incomplete-oracle` without `--oracle`), IO errors, or report parse errors (`INVALID_ARGS`, `MISSING_MODEL_CONFIG`, or `AUDIT_FAILED` under `--json`).
- `2`: One or more enabled CI gates failed. Both commands still write `--output` and `--markdown-output` artifacts before exiting `2`, populate structured `gate_failures` entries in JSON (with `"ok": false` and `"error_code": "GATE_REJECTED"`), and render a `## Gate Failures` Markdown section.

| Command | Flag | Domain | Fail-Closed Rule |
|---|---|---|---|
| `eval-pilot` | `--min-pass-rate R` | `[0.0, 1.0]` | Fails (exit `2`) if `total_trials == 0` or `pass_rate < R`. |
| `eval-pilot` | `--fail-on-incomplete-oracle` | flag (`--oracle` required) | Exits `1` without `--oracle`; fails (exit `2`) if `total_trials == 0` or `passed_trials < total_trials`. |
| `analyze-eval` | `--max-accuracy-drop D` | `[0.0, 1.0]` (2+ reports) | Fails (exit `2`) if `aligned_item_count == 0` / `aligned_accuracy_delta` is unavailable or `baseline - candidate > D` (improvements never fail). |
| `analyze-eval` | `--max-pair-accuracy-drop D` | `[0.0, 1.0]` (2+ reports) | Fails (exit `2`) if `pair_accuracy_delta` is unavailable or `baseline - candidate > D` (improvements never fail). |
| `analyze-eval` | `--mcnemar-alpha A` | `(0.0, 1.0]` (2+ reports) | Fails (exit `2`) if `aligned_item_count == 0` or candidate regresses (`baseline_only > candidate_only`) with `exact_p_value <= A` (ties and improvements never fail). |
| `analyze-eval` | `--max-false-sat-rate R` | `[0.0, 1.0]` (1+ reports) | Checks primary report (single-report mode) or each candidate `reports[1:]` (multi-report mode); fails (exit `2`) if `paired.false_sat_rate` is unavailable or `> R`. |
| `analyze-eval` | `--max-cert-gaming-delta R` | `[0.0, 1.0]` (1+ reports) | Checks primary report (single-report mode) or each candidate `reports[1:]` (multi-report mode); fails (exit `2`) if `paired.cert_gaming_delta` is unavailable or `> R`. |

```bash
# Oracle CI gate (exits 2 if any trial fails)
python3 -m cspgen eval-pilot \
  --canonical-suite --eval-suite all --level 2 --bridge-mode latent \
  --oracle --require-unsat-cert --fail-on-incomplete-oracle \
  -o /tmp/oracle_ci.json

# Candidate vs baseline regression CI gate (exits 2 on regression or cert gaming)
python3 -m cspgen analyze-eval \
  /tmp/baseline_report.json /tmp/candidate_report.json \
  --max-accuracy-drop 0.05 --max-pair-accuracy-drop 0.05 \
  --max-false-sat-rate 0.10 --max-cert-gaming-delta 0.05 \
  --mcnemar-alpha 0.05 --json -o /tmp/gate_report.json
```

---

## 6. Related Documentation

- Prose difficulty levels & wrapper design constraints: [Prose Difficulty](../prose_difficulty.md)
- Prose cascade architecture & presets: [Two-Path Prose Guide](two_path_prose_guide.md)
- MacroDAG mathematical spec & causal primitives: [MacroDAG Guide](macro_dag_guide.md)
- Curriculum training batches, RLVR scoring & pass-rate calibration (`calibrate-batch`): [Training Dataset Guide](training_dataset_guide.md)
