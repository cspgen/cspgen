# AGENTS.md

Concise guide for contributors and coding agents working in `cspgen`.

## Setup
- Recommended for contributors:
  `pip install -e ".[dev]"` (or `pip install .` for non-editable use; add `[llm]` for live LLM calls).

## Authoritative CLI & Health Commands
- `python3 -m cspgen --help` -- list live CLI subcommands.
- `python3 -m cspgen --schema` (or `<subcommand> --schema`) -- authoritative JSON stage contracts.
- `python3 -m cspgen doctor` -- fast offline health and inventory check (packages, registries, MacroDAG skeletons, catalogs).

## Verification
- `make check` -- runs `ruff check` and `mypy` across `cspgen/`, `theories/`, `verifiers/`, `generators/`, `prose/`, `tests/`, `scripts/`, and `tools/`.
- `pytest` -- full offline test suite (live LLM tests excluded by default; opt in via `pytest -m llm` with `PROSE_MODEL` set).

## Repository Invariants
- **Pure ASCII in Python:** Keep all `.py` files pure ASCII (`tests/meta/test_unicode_hygiene.py`).
- **Deterministic offline tests:** Do not introduce silent random-sampling fallback when expected `pair_exclusion` catalogs are missing.
- **Soundness:** Changes in `theories/` or `verifiers/` must preserve solver/verifier soundness and include regression tests.
- **Source of truth:** Live code, `python3 -m cspgen --schema`, and `tests/` take precedence over older prose docs under `docs/`.

## Directory Layout
- `cspgen/` -- CLI dispatcher (`__main__.py`), manifest (`_manifest.py`), and JSON envelope helpers.
- `theories/` -- 8 Core Suite CSP theories, interlock contracts, `MacroDAG`, and UNSAT grading.
- `verifiers/` -- verification gates and RLVR reward evaluators.
- `generators/` -- backward synthesizers and catalog builders.
- `prose/` -- template-first prose rendering, extraction, and certification prompts.
- `scripts/` -- CLI target scripts (`doctor`, `eval/`, `macro_dag/`, `prose/`, `training/`).
- `tools/` -- utility scripts (`verify_puzzle.py`, `pair_exclusion/explore_lmin.py`).
- `catalogs/` -- canonical held-out eval pairs and precomputed `pair_exclusion` catalogs.
- `schemas/` -- exported JSON schemas for theory specs.
- `docs/` -- architecture notes, theory specs, and operator guides.
- `tests/` -- unit, adversarial, integration, prose, orchestration, and meta-invariant tests.
