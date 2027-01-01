# Template-First Cascade Prose Guide

**Status:** Active (8/8 Core Suite parity at L0-L3) · **Code:** `prose/certify_prose.py`, `prose/template_render.py`, `prose/renderers/`, `prose/macro_dag_render.py`, `prose/adapt_invariants.py`

**Template-First Cascade** renders deterministic prose at `L0`-`L2` and supports LLM-adapted narrative prose at `L3`:
- **`template` mode (`run_template_phase()`, L0-L2, `$0` wrap cost):** Deterministic per-theory rendering via `prose/renderers/<theory>.py`, deterministic `prose_checks.check()`, greedy LLM extraction (`prose_to_spec.extract(..., temperature=0.0)`), and `equivalence_gate.check()`.
- **`adapt` mode (`run_adapt_phase()`, L3+, LLM):** Deterministic `L0_THEMED_PRESET` draft -> LLM `adapt()` into a three-paragraph narrative -> `prose_checks.check()` -> `_run_pre_extract_invariants()` -> `extract()` -> `equivalence_gate.check()`.
- **`cascade` mode (CLI default):** Tries the highest supported tier for `--target-level` and degrades cleanly down to `template-L0` floor without propagating operational errors across phases.

---

## 1. `ProseParameters` & Canonical Presets (`prose/prose_params.py`)

`render_deterministic()` accepts the five canonical `ProseParameters` base presets paired with any layout in `VALID_LAYOUTS` (`"flat"`, `"grouped"`, or `"manifest"`, default `"flat"`), and raises `NotImplementedError` for `L3_PRESET` (which is reserved for `adapt()`):

| Preset | `distribution_level` | `lexical_mask` | `thematic_naming` | `embedding` | Default `layout` | Role |
|---|---|---|---|---|---|---|
| `L0_PRESET` | 0 | `"explicit"` | `False` | `"isolated"` | `"flat"` | Floor template & L0 baseline |
| `L0_THEMED_PRESET` | 0 | `"explicit"` | `True` | `"isolated"` | `"flat"` | Input draft for `adapt()` at L3 |
| `L1_PRESET` | 1 | `"explicit"` | `True` | `"naturalised"` | `"flat"` | Behavioral-verb template |
| `L2_PRESET` | 2 | `"masked"` | `True` | `"naturalised"` | `"flat"` | Local double-negation template |
| `L3_PRESET` | 3 | `"masked"` | `True` | `"naturalised"` | `"flat"` | `adapt()` target only |

Orthogonal `layout` modes (selected via `preset.with_layout(layout)` or `dataclasses.replace(preset, layout=layout)`):
- `"flat"` (default): one sentence per constraint/attribute; preserves historical rendering byte-for-byte.
- `"grouped"`: pure continuous prose using contiguous neutral range compression (plus explicit isolated-entity sentences) and partition-blind anchor grouping.
- `"manifest"`: short natural-language rule header followed by a compact Markdown table (single-newline delimited so `render_macro_dag()` preserves `"\n\n"` phase boundaries).

> [!IMPORTANT]
> **`distribution_level` is only a reliable difficulty label within `"flat"`.** The structured layouts do not consistently keep `L2`'s per-constraint double negation, so do not compare levels across layouts, and record `layout` next to the level in training or eval data.
> - `"grouped"`: many `L2` constraint sentences are plain positives (e.g. `step_precedence`: *"t4 waits until t2 finishes."*). Double negation survives mainly in some `binary_clause_logic` rules and some `temporal_clause_logic` disjunctions.
> - `"manifest"`: tables do not vary in difficulty by level; clause-logic tables only swap value words (`true`/`active`/`holds`). Any other difference is in the header sentence, and `step_precedence` output is identical at `L0`, `L1`, and `L2` for the same names.

---

## 2. Per-Theory Renderers & Supported Configs

Every supported theory lives in `prose/renderers/<theory>.py` (dispatched by `prose/template_render.py`), invokes `validate_semantics(spec)` at ingress (R7 [`boundary-validation`]), and uses deterministic CRC32 pool selection (`zlib.crc32(f"{u}:{v}".encode()) % len(pool)`).

Currently registered in `SUPPORTED_CONFIGS` (8/8 Core Suite parity at L0-L3):
- `pair_exclusion`: L0-L2 (`template`, `adapt`, `cascade`), L3 (`adapt`, `cascade`)
- `step_precedence`: L0-L2 (`template`, `cascade`), L3 (`adapt`, `cascade`)
- `critical_path_scheduling`: L0-L2 (`template`, `cascade`), L3 (`adapt`, `cascade`)
- `bipartite_vertex_cover`: L0-L2 (`template`, `cascade`), L3 (`adapt`, `cascade`)
- `weighted_exclusion`: L0-L2 (`template`, `cascade`), L3 (`adapt`, `cascade`)
- `parallel_workflow_cover`: L0-L2 (`template`, `cascade`), L3 (`adapt`, `cascade`)
- `binary_clause_logic`: L0-L2 (`template`, `cascade`), L3 (`adapt`, `cascade`)
- `temporal_clause_logic`: L0-L2 (`template`, `cascade`), L3 (`adapt`, `cascade`)

Thematic name injection is loaded deterministically by `load_theme_data(theory_name, theme, spec)` from `prose/prompts/<theory>/themes/<theme>.json`.

---

## 3. Equivalence Gate & Tri-State Contract

`prose/equivalence_gate.py:check()` delegates to `theory.equivalence_check(spec_orig, spec_extr)` and propagates all three states (R10 [`multistate-propagation`]):
- `True` -> `(True, None)`
- `None` -> `(False, "equivalence_undecidable")` (without calling `theory.diagnose()`)
- `False` -> `(False, theory.diagnose(spec_orig, spec_extr))`

---

## 4. CLI Usage & Invariants (`P8 [prose-cert-loop]`)

```bash
# Default cascade mode at L2 (deterministic template render + greedy extract)
PROSE_MODEL=openrouter/google/gemini-2.5-flash \
  python3 -m cspgen certify-prose specs/pair_exclusion/n6_tau2_lmin7.json --level 2

# L3 narrative elevation with cascade fallback to L2 -> L1 -> L0
PROSE_MODEL=openrouter/google/gemini-2.5-flash \
  python3 -m cspgen certify-prose specs/pair_exclusion/n6_tau2_lmin7.json \
  --level 3 --adapt-model anthropic/claude-sonnet-4-6

# Preview rendered L2 prose without LLM calls (--no-gate; P8 [prose-cert-loop])
python3 -m cspgen certify-prose specs/pair_exclusion/n6_tau2_lmin7.json --level 2 --no-gate --theme river
```

All `P8 [prose-cert-loop]` invariants apply to `CascadeResult` and `certify_prose.py`:
1. Cascade escalation never feeds failure hints into `extract()`.
2. Operational faults (`_OPERATIONAL_ERRORS`, `TokenBudgetExhaustedError`) never leak into subsequent `adapt()` prompts.
3. `CascadeResult.to_training_pair()` raises `ValueError` unless `certified is True` and `prose` is non-empty.
4. `--no-gate` uses the identical `render_deterministic()` / `adapt()` path, presets, and `theme_data` as certified runs.
5. `prose_to_spec.extract()` pins `temperature=0.0`.

---

## 5. MacroDAG Composition & Per-Theory Adapt Invariants

- **Deterministic N-unit MacroDAG composition (`prose/macro_dag_render.py`, `scripts/macro_dag/certify_prose_dag.py`):** Validates input specs via `CertifiedMacroDAGSpec.model_validate()`, orders units via `nx.lexicographical_topological_sort`, renders each unit with `render_deterministic()`, inserts deterministic causal bridge sentences incorporating `scale` and `offset`, checks aggregated `constraint_leak_patterns()`, and certifies each unit via `equivalence_gate.check()`.
- **Per-theory L3 pre-extract invariant hooks (`prose/adapt_invariants.py`):** `PRE_EXTRACT_INVARIANTS` registers entity and scalar-bound checks for all 8 Core Suite theories, invoked by `run_adapt_phase()` and `run_macro_dag_adapt_phase()`.
- **Empirical receiver evaluation:** Run `python3 -m cspgen eval-pilot` across `--oracle`, live `litellm`, `--dump-prompts` / `--responses-file`, and `L3` certified prose suites, and inspect outputs with `python3 -m cspgen analyze-eval`. See [Receiver Evaluation Guide](receiver_eval_guide.md) and [Prose Difficulty](../prose_difficulty.md).
