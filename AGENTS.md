# AGENTS.md

Concise guide for contributors and coding agents working in `cspgen`.

## Setup
- Recommended for contributors:
  `pip install -e ".[dev]"` (or `pip install .` for non-editable use; add `[llm]` for live LLM calls).

## Authoritative CLI & Health Commands
- `python3 -m cspgen --help` -- list live CLI subcommands.
- `python3 -m cspgen --version` (`-V`) -- print package version.
- `python3 -m cspgen --schema` (or `<subcommand> --schema`) -- authoritative JSON stage contracts.
- `python3 -m cspgen doctor` -- fast offline health and inventory check (packages, registries, MacroDAG skeletons, catalogs).

## Verification
- `make check` -- runs `ruff check` and `mypy` across `cspgen/`, `theories/`, `verifiers/`, `generators/`, `prose/`, `tests/`, `scripts/`, and `tools/`.
- `pytest` -- full offline test suite (live LLM tests excluded by default; opt in via `pytest -m llm` with `PROSE_MODEL` set).
- `pytest tests/meta/test_canonical_doc_sync.py` -- checks doc links, `#anchor` headings, backticked repo paths, and `file.py:symbol` refs; when changing code, tests, or configs, search `docs/` with `git grep` and update affected docs.

## Repository Invariants
- **Pure ASCII in Python:** Keep all `.py` files pure ASCII (`tests/meta/test_unicode_hygiene.py`).
- **Deterministic offline tests:** Do not introduce silent random-sampling fallback when expected `pair_exclusion` catalogs are missing.
- **Soundness:** Changes in `theories/` or `verifiers/` must preserve solver/verifier soundness and include regression tests.
- **Source of truth:** Live code, `python3 -m cspgen --schema`, and `tests/` take precedence over older prose docs under `docs/`.

## Directory Layout
- `cspgen/` -- package version (`__init__.py`), CLI dispatcher (`__main__.py`), manifest (`_manifest.py`), and JSON envelope helpers.
- `theories/` -- 8 Core Suite CSP theories, interlock contracts, `MacroDAG`, and UNSAT grading.
- `verifiers/` -- verification gates and RLVR reward evaluators.
- `generators/` -- backward synthesizers and catalog builders.
- `prose/` -- template-first prose rendering, extraction, and certification prompts.
- `scripts/` -- CLI target scripts (`scripts/doctor.py`, `scripts/eval/`, `scripts/macro_dag/`, `scripts/prose/`, `scripts/training/`).
- `tools/` -- utility scripts (`tools/verify_puzzle.py`, `tools/fetch_catalogs.py`, `tools/pair_exclusion/explore_lmin.py`).
- `catalogs/` -- canonical held-out eval pairs and precomputed `pair_exclusion` catalogs.
- `schemas/` -- exported JSON schemas for theory specs.
- `docs/` -- architecture notes, theory specs, and operator guides.
- `tests/` -- unit, adversarial, integration, prose, orchestration, and meta-invariant tests.
