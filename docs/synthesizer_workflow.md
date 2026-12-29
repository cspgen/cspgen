# Pair-Exclusion Synthesizer Workflow: explore -> calibrate -> config

How to create a graded-puzzle config for a new (`tau`, `n`) target in `pair_exclusion` (`T1.2`).

> **Scope:** This workflow covers `pair_exclusion` (`T1.2`) graded-puzzle synthesis. For the other 7 Core Suite theories, use `python3 -m cspgen synthesize --theory <theory>` (see `python3 -m cspgen --schema` and [CLI Architecture](cli_architecture.md)). For N-unit composed DAGs, see [MacroDAG Guide](guides/macro_dag_guide.md); for stratified offline training batches, see [Training Dataset Guide](guides/training_dataset_guide.md).

---

## Step 1 -- Explore to find the L_min distribution

Use `python3 -m cspgen explore` (`tools/pair_exclusion/explore_lmin.py`) to sweep seeds without tighten/prune constraints, inspect the `L_min` distribution, and optionally write a suggested graded config into `configs/pair_exclusion/`:

```bash
python3 -m cspgen explore --tau 3 --n 15 --seeds 20 --write
```

An exploration config uses the standard nested envelope (`theory`, `meta`, `parameters`, `runtime`):

```json
{
  "theory": "pair_exclusion",
  "meta": {
    "target_tier": null,
    "note": "Unconstrained exploration config; wide lmin/npaths window, no tighten or prune"
  },
  "parameters": {
    "tau": 3,
    "n": 15,
    "lmin": [9, 15],
    "npaths": [1, 3000000]
  },
  "runtime": {
    "budget": 500
  }
}
```

Four configs are pre-bundled in `configs/pair_exclusion/`:
- `configs/pair_exclusion/explore_tau3_n15.json`
- `configs/pair_exclusion/sa_tier_tau2_n9.json`
- `configs/pair_exclusion/sa_tier_tau3_n9.json`
- `configs/pair_exclusion/sa_tier_tau3_n15.json`

To inspect individual seeds manually, pass `--config` or explicit flags to `python3 -m cspgen synthesize --theory pair_exclusion`:

```bash
python3 -m cspgen synthesize --theory pair_exclusion \
  --config configs/pair_exclusion/explore_tau3_n15.json --seed 10 --json
```

**What to look for:**
- The modal L_min value -- this is the natural complexity floor for this (tau, n).
- Seeds where N_paths is already in the S/A-tier range (<= 6 / <= 64) without tightening -- those seeds are strong candidates for the graded config.
- Seeds with very high N_paths at the same L_min -- tightening will reduce these.

**Worked example -- tau=3, n=15:**

```
seed=1   L_min=11  N_paths=2226000
seed=5   L_min=11  N_paths=162960
seed=10  L_min=11  N_paths=4         <- already S-tier
seed=15  L_min=11  N_paths=4         <- already S-tier
seed=20  L_min=15  N_paths=2688
seed=25  L_min=15  N_paths=17144
seed=30  L_min=9   N_paths=13440
seed=50  L_min=9   N_paths=13440
```

Observation: L_min=11 is the sweet spot. Seeds 10 and 15 hit N_paths=4 without tightening -- use one of these as the verification seed for the graded config.

---

## Step 2 -- Create the graded config

Set `lmin` to a range centred on the modal value. Set `npaths` to the tier target. Add `tighten` and `prune` to push N_paths down for seeds that start high.

```json
{
  "theory": "pair_exclusion",
  "meta": {
    "target_tier": "SA"
  },
  "parameters": {
    "tau": 3,
    "n": 15,
    "lmin": [11, 15],
    "npaths": [1, 6],
    "tighten": true,
    "prune": true
  },
  "runtime": {
    "budget": 1000
  }
}
```

**Parameter guidelines:**

| Parameter | Guideline |
|---|---|
| `lmin` | Modal L_min as lower bound; upper bound ~modal + 4 (int or `[lo, hi]`) |
| `npaths` | `[1, 6]` for S-tier; `[1, 64]` for S/A-tier; omit for any graded |
| `budget` | 500 for quick tests; 1000 for reliable production runs (`runtime.budget`) |
| `tighten` | Always true for graded configs -- reduces N_paths toward tier boundary |
| `prune` | True when you want the sparsest equivalent puzzle (use with tighten) |

---

## Step 3 -- Verify with a known-good seed

Run the graded config with a seed identified in Step 1:

```bash
python3 -m cspgen synthesize --theory pair_exclusion --config configs/pair_exclusion/sa_tier_tau3_n15.json --seed 10
```

Check the `puzzle_grade` block in the output. A valid graded config should return `"tier": "S"` or `"tier": "A"` with `"rejection_reasons": []`.

If the result is REJECT, the lmin range or npaths constraint is too tight for this (tau, n) -- widen lmin or relax npaths and re-sample.

---

## Config naming convention

```
configs/<theory>/<tier>_tau<tau>_n<n>.json
```

Examples: `sa_tier_tau3_n15.json`, `sa_tier_tau2_n9.json`, `explore_tau3_n15.json`

Explore configs live alongside graded configs in the same directory. The `explore_` prefix distinguishes them.

---

## `--n` vs `ARGS` in catalog builds

`--n` on `cspgen synthesize --theory pair_exclusion` is the prey count (predation graph nodes). The escort is added internally.
`ARGS` on `make catalog` passes positional `n` values directly to `generators/pair_exclusion/build_annotated_catalog.py`.

```bash
python3 -m cspgen synthesize --theory pair_exclusion --tau 3 --n 15   # synthesize one puzzle
make catalog ARGS="4 5 6"                                             # build catalogs for n=4,5,6
```

---

## Additional synthesizer options & externalized catalogs

- **Structural 8-vector synthesis (`tau=3`):** Pass `--from-vector k3,s12,s23,s13,p1,p2,p3,iso` to build and solve one exact canonical graph, or `--vector-sample` to enumerate non-deadlocked, non-split 8-vectors (mutually exclusive; no effect from `--workers`).
- **Externalized large catalogs (`n=9`, `n=10`):** `annotated_n4.json`..`annotated_n8.json` are tracked under `catalogs/pair_exclusion/`. Larger `annotated_n9.json` and `annotated_n10.json` live in [cspgen/cspgen-datasets](https://github.com/cspgen/cspgen-datasets); fetch and SHA-256-verify them with `python3 -m cspgen fetch-catalogs` (or `python3 -m tools.fetch_catalogs`; pass `--source-dir` and `--dest` for offline copies, and `--json` for structured output). In non-editable wheel installs, fetching and lookup default to the current working directory's `catalogs/pair_exclusion/` without shadowing bundled data, and `CSPGEN_EXTERNAL_CATALOGS_DIR` overrides only `annotated_n9.json` and `annotated_n10.json` (via `cspgen/_paths.py:resolve_pair_exclusion_catalog`). When an expected catalog for `n=4..10` is missing on disk, synthesis raises `FileNotFoundError` unless `--allow-catalog-fallback` is explicitly passed.
- **Slack, deficit, and Gate 4 [`nontriviality-cliff`] cliffs:** Positive `slack`, multi-unit `deficit`, and `check_nontriviality=True` are Python API parameters on `generators.pair_exclusion.backward_synthesizer.synthesize_pair()` (used by `build-training-batch` and `synthesize-dag`). To verify Gate 4 [`nontriviality-cliff`] cliffs on saved specs from the CLI, pass `--check-nontriviality` to `python3 -m cspgen verify` (or `synthesize-dag`).

---

## Step 4 -- Cross-verify with all three solvers

After synthesizing, run `python3 -m cspgen verify` (or `python3 -m tools.verify_puzzle`) to confirm all three solvers agree on sat/L_min/N_paths and inspect the proof:

```bash
python3 -m cspgen verify generated/pair_exclusion/tau3_n15_lmin11_5.json
python3 -m tools.verify_puzzle generated/pair_exclusion/*.json   # batch with solver table
```

Output includes:
- **Solver table** -- Z3+BFS, NetworkX, and ASP results side by side
- **SAT proof** -- the full witness (cargo moved at each step)
- **UNSAT certificate** -- the Koenig matching that proves the twin is structurally unsolvable

Exit code 0 = all solvers agree. Exit code 1 = disagreement detected.

---

## Scale limits for large n

The synthesizer has two independent timing ceilings:

### 1. Per-candidate solver time

Scales with the state space (2^(n+1)). Roughly doubles with each +1 to n.

| n | State space | Solve time (tau=3) |
|---|---|---|
| 15 | 65,536 | ~10s |
| 16 | 131,072 | 8-15s |
| 17 | 262,144 | ~6s (observed; graph-dependent) |
| 18 | 524,288 | budget=1 often infeasible |

n=16 and n=17 are tractable for individual candidates. n=18 and above require high budgets and produce many missed samples.

### 2. Tighten time

Tighten tries all C(n,2) candidate edges per outer iteration and calls `theory.solve()` for each admissible one. At n=16 with 120 candidate pairs and 12s per solve, one tighten convergence can take **90s or more**. This is the dominant cost for graded puzzle generation at n>=16, not the initial solve.

Observed wall times with `--tighten`:

| (tau, n) | Tighten time | Result |
|---|---|---|
| (3, 15) | ~75s | A-tier, N_paths=16 |
| (3, 16) | ~89s | A-tier, N_paths=16 |
| (4, 15) | >120s | did not converge in time |

**Implication:** at n>=16 with tighten, expect 1-3 minutes per graded puzzle. Use seeds identified in Step 1 that already have low N_paths to minimize tighten rounds.

### tau=4 at large n

tau=4 has shorter L_min and lower raw N_paths than tau=3 at the same n, but does not improve synthesis time:
- Per-solver-call cost is the same (same state space).
- Tighten is still slow at n>=15 for the same reason.
- At small n (<=12), tau=4 puzzles often hit `all_returns_empty` (return trips carry nothing -- structurally trivial). This is a grader REJECT condition and a real quality problem, not a grader bug. It resolves at larger n where the prey/capacity ratio forces non-trivial return choices.
- N_paths floor at tau=4 n=12 is ~70 (just above A-tier ceiling of 64), leaving no room to grade A without more tightening.

### Multi-core support

`--workers N` accelerates synthesis in two modes, selected automatically:

**Level 1 -- seed racing** (without `--tighten`/`--prune`):  
N seed workers run in parallel, each covering `budget // N` seeds.  Returns the first success.  Uses `multiprocessing.Pool` + `imap_unordered` with spawn context (Z3 is not fork-safe).  Useful for n>=11 explore runs where finding *any* valid candidate is the bottleneck.

**Level 2 -- parallel tighten** (with `--tighten` and/or `--prune`):  
The admissible edge-candidate set for each tighten/prune outer iteration is evaluated in parallel batches of N.  The best improvement in each batch (lowest N_paths) is applied.  Level 2 does not race seeds -- it parallelises the expensive inner loop.

Level 1 and Level 2 are mutually exclusive per call (nested pools are forbidden).  Pass `--workers N` and the mode is selected based on whether `--tighten`/`--prune` is active.

**Measured speedup at n=15, tau=3, seed=10, --tighten:**

| Workers | Wall time | Speedup |
|---|---|---|
| 1 (sequential) | ~75s | 1x |
| 4 | ~23s | ~3.3x |
| 16 (estimated) | ~7-10s | ~7-10x |

S-tier result (N_paths=2) confirmed in all cases.

**n=15 is the practical ceiling.** n=16 doubles the state space (131k vs 65k states) and quadruples tighten time, but produces puzzles that are cognitively and structurally indistinguishable from n=15 for anyone playing or evaluating them. The extra generation cost has no puzzle-quality return.

**Usage:**

```bash
# Level 2: parallel tighten (recommended for n>=15 with --tighten)
python3 -m cspgen synthesize --theory pair_exclusion --tau 3 --n 15 --workers 4 --lmin 11 --tighten --seed 10

# Level 1: seed racing (explore runs at large n, no tighten)
python3 -m cspgen synthesize --theory pair_exclusion --tau 3 --n 15 --workers 4 --lmin 9,15
```

Tighten convergence for a given candidate cannot be parallelised with the current design (each edge addition depends on the previous result).
