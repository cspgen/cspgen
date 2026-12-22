# cspgen

> [!NOTE]
> **Public alpha (`v0.1.0`).** This repository was extracted to enable public issue tracking, CI, and clean VM testing. Documentation, packaging, and catalog hosting are actively being refined via GitHub Issues. For the authoritative live CLI contracts, use `python3 -m cspgen --help` and `python3 -m cspgen --schema`.

## Quick Start

Install as a standard package (offline symbolic generation, solving, verification, and dataset auditing):

```bash
python3 -m venv .venv
.venv/bin/pip install .

# Optional: add LLM-backed prose adaptation, extraction, and live receiver evaluation
.venv/bin/pip install ".[llm]"

# Contributors: editable install with test, lint, and typecheck tools
.venv/bin/pip install -e ".[dev]"

# Inspect CLI manifest and run offline health check
.venv/bin/cspgen --help
.venv/bin/cspgen --schema
.venv/bin/cspgen doctor

# Static checks and offline test suite (from a repo checkout)
make check
.venv/bin/python -m pytest
```

## Docs & License

- Documentation lives under `docs/` (being refreshed incrementally after `v0.1.0`).
- Licensed under the [MIT License](LICENSE).
