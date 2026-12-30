<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/header-dark.svg">
    <img src="docs/assets/header-light.svg" alt="cspgen" width="480">
  </picture>
</p>

<p align="center">Jo-blocks for AI constraint reasoning: composable SAT/UNSAT puzzles with P-time certificates</p>

<p align="center">
  <a href="#quick-start">Quick Start</a> &nbsp;·&nbsp;
  <a href="#documentation">Documentation</a> &nbsp;·&nbsp;
  <a href="#theory-references">Theories</a> &nbsp;·&nbsp;
  <a href="AGENTS.md">Contributing</a> &nbsp;·&nbsp;
  <a href="#license">License</a>
</p>

Certified constraint-satisfaction puzzle generator with multi-solver verification, typed MacroDAG composition, deterministic-first prose rendering, and RLVR/SFT dataset auditing.

> [!NOTE]
> **Public alpha (`v0.2.x`).** For authoritative live CLI contracts and JSON stage schemas, run `python3 -m cspgen --help` and `python3 -m cspgen --schema`.

## What's Inside

- **8 Core Suite CSP theories** across 3 orthogonal dyadic axes:
  - `T1` (exclusion / vertex cover): `bipartite_vertex_cover` (`T1.1`), `pair_exclusion` (`T1.2`), `weighted_exclusion` (`T1.2b`)
  - `T2` (precedence / scheduling): `step_precedence` (`T2.1`), `critical_path_scheduling` (`T2.2a`), `parallel_workflow_cover` (`T2.2b`)
  - `T3` (signed implication / 2-SAT): `binary_clause_logic` (`T3.1`), `temporal_clause_logic` (`T3.2`)
- **N-unit `MacroDAG` composition** across 22 skeletons / 44 certified twin files and 9 topology motifs (10 training motifs including `negative_scale`), with compile-time dimensional port typing (`theories/dimensions.py`), `InjectContract` affine transfers, `ENTITY_SET` projection, and single-UNSAT-core isolation (TC4).
- **Multi-solver verification & certificates:** Pure-Python replay validators, polynomial Min-Max dual UNSAT certificates, Gate 1-3 minimal-defect checks, opt-in Gate 4 non-triviality cliffs, and cross-solver agreement (`Z3+BFS`, `NetworkX`, `Clingo/ASP`, `graphlib`).
- **Template-First prose cascade (`L0`-`L3`):** Deterministic `$0` rendering for `L0`-`L2` and optional LLM `adapt()` + round-trip equivalence gating at `L3` (requires `.[llm]`).
- **Training & evaluation pipelines:** Stratified `raw` / `rlvr` / `sft_chat` batch generation, SHA-256 & leakage auditing, oracle completion scoring, and paired evaluation reports across 14 CLI subcommands.

## Quick Start

Install as a standard package (offline symbolic generation, solving, verification, and dataset auditing require **zero** LLM dependencies):

```bash
python3 -m venv .venv
.venv/bin/pip install .

# Optional: add LLM-backed prose adaptation, extraction, and live receiver evaluation
.venv/bin/pip install ".[llm]"

# Contributors: editable install with test, lint, and typecheck tools
.venv/bin/pip install -e ".[dev]"
```

Run core workflows:

```bash
# Inspect CLI version, manifest, and run offline health check
.venv/bin/cspgen --version
.venv/bin/cspgen --help
.venv/bin/cspgen --schema
.venv/bin/cspgen doctor

# Synthesize and verify a single-theory twin pair
.venv/bin/cspgen synthesize --theory step_precedence --n 4 --n-ord 1 --vocab xenoforge --seed 0 --output /tmp/sp.json
.venv/bin/cspgen verify /tmp/sp_sat.json /tmp/sp_unsat.json

# Synthesize a composed MacroDAG twin pair
.venv/bin/cspgen synthesize-dag configs/macro_dag/linear_t11_t12b.json --seed 0 --output-dir /tmp/dag

# Build and audit a stratified RLVR training batch
.venv/bin/cspgen build-training-batch --pairs-per-theory 2 --pairs-per-motif 2 --export-format rlvr --twin-split separate_shards --output-dir /tmp/batch
.venv/bin/cspgen audit-dataset /tmp/batch --verify-oracles --strict

# Static checks and offline test suite (from a repo checkout)
make check
.venv/bin/python -m pytest

# Optional: fetch externalized large pair_exclusion catalogs (annotated_n9.json, annotated_n10.json)
# from https://github.com/cspgen/cspgen-datasets with SHA-256 verification
.venv/bin/cspgen fetch-catalogs
CSPGEN_REQUIRE_EXTERNAL_CATALOGS=1 .venv/bin/python -m pytest -m catalog
```

## Documentation

### Architecture & Design
- [Pipeline Architecture](docs/architecture.md) -- Stage 1 symbolic scaffolding, gates, solver verification, and Stage 2 prose cascade
- [Design Rationale](docs/design_rationale.md) -- enduring principles: P-time trade-off, theory admission, interlocks, slack/deficit, and synthesizer lessons
- [CLI Architecture](docs/cli_architecture.md) -- manifest invariants, stage matrix, `N` semantics, and composable patterns
- [Prose Difficulty](docs/prose_difficulty.md) -- distribution levels (`L0`-`L3` implemented; `L4`-`L8` conceptual) and wrapper design constraints
- [Glossary](docs/glossary.md) -- canonical terminology

### Guides
- [MacroDAG Guide](docs/guides/macro_dag_guide.md) -- wiring, backward calibration, motifs, and training mode
- [Training Dataset Guide](docs/guides/training_dataset_guide.md) -- `build-training-batch`, export formats, RLVR scoring, `audit-dataset`, and pass-rate calibration with `calibrate-batch`
- [Receiver Evaluation Guide](docs/guides/receiver_eval_guide.md) -- `eval-pilot`, blind prompts, witness/UNSAT cert contracts, and `analyze-eval`
- [Agent Operator Cookbook](docs/guides/agent_operator_cookbook.md) -- `--json` envelopes, error codes, and automation recipes
- [Two-Path Prose Guide](docs/guides/two_path_prose_guide.md) -- Template-First Cascade (`L0`-`L2` template, `L3` `adapt()`)
- [Synthesizer Workflow](docs/synthesizer_workflow.md) -- explore -> calibrate -> config workflow and multi-core scale limits
- [Theory Implementation Guide](docs/guides/theory_implementation_guide.md) -- adding a new Core Suite theory
- [Spec Model Guide](docs/guides/spec_model_guide.md) | [Verifier Patterns Guide](docs/guides/verifier_patterns_guide.md) | [Static Analysis Guide](docs/guides/static_analysis_guide.md) | [Test Suite Guide](docs/guides/test_suite_guide.md) | [Code Audit Criteria](docs/guides/code_audit_criteria.md)
- [Contributor & Agent Guide](AGENTS.md) -- setup, authoritative CLI/health commands, verification, and repository invariants

### Theory References
- `T1`: [bipartite_vertex_cover](docs/theories/bipartite_vertex_cover.md) (`T1.1`) | [pair_exclusion](docs/theories/pair_exclusion.md) (`T1.2`) | [weighted_exclusion](docs/theories/weighted_exclusion.md) (`T1.2b`)
- `T2`: [step_precedence](docs/theories/step_precedence.md) (`T2.1`) | [critical_path_scheduling](docs/theories/critical_path_scheduling.md) (`T2.2a`) | [parallel_workflow_cover](docs/theories/parallel_workflow_cover.md) (`T2.2b`)
- `T3`: [binary_clause_logic](docs/theories/binary_clause_logic.md) (`T3.1`) | [temporal_clause_logic](docs/theories/temporal_clause_logic.md) (`T3.2`)

## License

Licensed under the [MIT License](LICENSE).
