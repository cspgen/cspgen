# Agent Operator Cookbook (`cspgen`)

Compact, deterministic CLI recipes for small tool-calling models and automated pipelines.
Always invoke `python3 -m cspgen` from the repository root and pass `--json` on stages that support it.

---

## 1. Five Copy-Paste Recipes

### Recipe 1: Preflight Environment & Inventory Check (`$0` offline)

```bash
python3 -m cspgen doctor --json
```

Proceed only when `"ok": true` (`8/8` registries, `22` MacroDAG skeletons, `44` benchmark twins, `10`-pair held-out catalogs across all `8` theories).

### Recipe 2: Synthesize & Cross-Verify a Spec (`$0` offline)

```bash
python3 -m cspgen synthesize --theory pair_exclusion --tau 2 --n 4 --budget 50 --seed 0 --output /tmp/spec.json --json
python3 -m cspgen verify /tmp/spec.json --json
```

Pass `--output <path>` so downstream commands receive deterministic file paths (never glob a whole corpus directory). Always chain off `--json` `output_path` / `unsat_output_path`: `binary_clause_logic` and `step_precedence` expand `--output` as a twin stem (`<stem>_sat.json` and `<stem>_unsat.json`), while the other 6 theories write SAT to `<path>` and UNSAT to `<stem>_unsat.json`.

### Recipe 3: Build & Audit a Stratified Training Batch (`$0` offline)

```bash
python3 -m cspgen build-training-batch --pairs-per-theory 2 --pairs-per-motif 2 --seed 42 --export-format rlvr --output-dir /tmp/training_batch
python3 -m cspgen audit-dataset /tmp/training_batch --verify-oracles --strict --json
```

### Recipe 4: Offline Oracle & Blind Sandboxed Evaluation (`$0` offline)

```bash
# Deterministic oracle sanity check across all 8 theories + MacroDAGs
python3 -m cspgen eval-pilot --canonical-suite --per-theory-pairs 10 --eval-suite all --level 2 --bridge-mode latent --oracle --require-unsat-cert -o /tmp/oracle_report.json

# Blind prompt export + external responses grading
python3 -m cspgen eval-pilot --canonical-suite --level 2 --bridge-mode latent --dump-prompts /tmp/prompts.json
python3 -m cspgen eval-pilot --canonical-suite --level 2 --bridge-mode latent --responses-file /tmp/responses.json -o /tmp/blind_report.json
```

### Recipe 5: Evaluation Forensics & Checkpoint Comparison (`$0` offline)

```bash
python3 -m cspgen analyze-eval /tmp/oracle_report.json --json
python3 -m cspgen analyze-eval /tmp/baseline_report.json /tmp/candidate_report.json --output /tmp/compare.json --markdown-output /tmp/compare.md
```

### Recipe 6: Calibrate the Next Training Batch (`$0` offline)

```bash
python3 -m cspgen calibrate-batch /tmp/blind_report.json --build-manifest /tmp/training_batch/manifest.json --seed 43 --json
```

Run each `batches[].argv` once, then re-evaluate before calibrating again: feeding the same report back only climbs the ladder further. Reports from `--oracle` runs are refused; see [Training Dataset Guide](training_dataset_guide.md#calibrating-the-next-batch-calibrate-batch).

---

## 2. Self-Hosted GCE SSH-Tunnel Recipe

Point `LLM_API_BASE` at an SSH-forwarded OpenAI-compatible server (`vLLM`, `SGLang`, or `llama-server`), verify `/models` reachability first, then run concurrent evaluation:

```bash
export LLM_API_BASE=http://127.0.0.1:8000/v1
python3 -m cspgen doctor --check-endpoint --json
python3 -m cspgen eval-pilot --canonical-suite --model openai/<served-model> --concurrency 8 --require-unsat-cert -o /tmp/gce_eval.json
```

---

## 3. Exit Codes & Error-Recovery Table

| Exit / `error_code` | Meaning | `retryable` | Deterministic Agent Action |
|---|---|---|---|
| Exit `0` (`ok: true`) | Stage succeeded | `n/a` | Continue to next pipeline stage |
| Exit `2` (`certify-prose*`) | Degraded below `--target-level` | `false` | Accept fallback with `--accept-degraded` or widen model config |
| `BUDGET_EXHAUSTED` | Synthesis hit `--budget` or `--max-retries` | `true` | Increment `--seed`, increase `--budget` / `--max-retries`, or widen bounds |
| `GATE_REJECTED` | Spec failed Gate 4 [`nontriviality-cliff`] cliff, single-UNSAT-core isolation (TC4 [`single-unsat-core`]), or `verify` check | `true` / `false` | Widen `--slack-range` / `--deficit-range` or re-synthesize with a new `--seed` |
| `INVALID_ARGS` | Bad CLI flags, missing path, or invalid JSON config | `false` | Inspect `python3 -m cspgen <stage> --schema` and fix arguments |
| `MISSING_MODEL_CONFIG` | Missing model var/API key or `--check-endpoint` failed | `false` / `true` | Set `LLM_API_BASE` or model env vars (`PROSE_MODEL`, `RECEIVER_MODEL`) |
| `AUDIT_FAILED` | Dataset integrity, held-out leak, oracle, `doctor` offline failure, or `fetch-catalogs` checksum/network failure | `false` / `true` | Inspect `findings` / `issues`, retry transient fetches, or pass `--source-dir` |

---

## 4. Oversight Guardrails (Hard Rules)

- **Never** edit `theories/`, `verifiers/`, `generated/macro_dag/`, `configs/macro_dag/`, or `catalogs/` (including `specs/pair_exclusion/`) to pass checks or raise accuracy.
- **Never** print or commit API keys; inspect environment status only via `python3 -m cspgen doctor --json`.
- **Never** fabricate or mutate `sat`, `unsat_certificate`, or witness fields outside official `synthesize`, `build-training-batch`, and `eval-pilot` outputs.
