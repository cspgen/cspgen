PYTHON     ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
PYTHONPATH := .
PY         := PYTHONPATH=$(PYTHONPATH) $(PYTHON)

THEORY     ?= pair_exclusion

.PHONY: test test-llm schemas golden-check catalog fetch-catalogs lint typecheck check help

test:
	$(PYTHON) -m pytest

test-llm:
	$(PYTHON) -m pytest -m llm

lint:
	$(PYTHON) -m ruff check theories/ tests/ generators/ cspgen/ verifiers/ prose/ scripts/ tools/

typecheck:
	$(PYTHON) -m mypy

check: lint typecheck

schemas:
	mkdir -p schemas/pair_exclusion
	$(PY) theories/pair_exclusion/spec_models.py input > schemas/pair_exclusion/pair_exclusion_spec.json
	$(PY) theories/pair_exclusion/spec_models.py certified > schemas/pair_exclusion/certified_puzzle_spec.json

golden-check:
	$(PYTHON) -m pytest tests/theories/$(THEORY)/test_golden_synthesizer.py -v

# -- Data maintenance (pair_exclusion only) ------------------------------------
# One-time corpus-build operation, not a pipeline stage.
# ARGS passes through to the underlying script, e.g.:
#   make catalog ARGS="8 --cross-check"

catalog:
	$(PY) generators/pair_exclusion/build_annotated_catalog.py $(ARGS)

fetch-catalogs:
	$(PY) -m tools.fetch_catalogs $(ARGS)

help:
	@echo "Usage: make <target>"
	@echo ""
	@echo "  test           Run pytest suite (live LLM tests excluded by default)"
	@echo "  test-llm       Run live LLM round-trip tests (requires PROSE_MODEL env var)"
	@echo "  lint           Run Ruff across source paths"
	@echo "  typecheck      Run Mypy across configured paths"
	@echo "  check          lint + typecheck"
	@echo "  schemas        Write JSON schemas to schemas/pair_exclusion/"
	@echo "  golden-check   Run golden synthesizer tests for THEORY"
	@echo ""
	@echo "Data maintenance (pair_exclusion only):"
	@echo "  catalog        Build annotated catalog (pass ARGS=\"N [--cross-check] ...\")"
	@echo "  fetch-catalogs Fetch external n9/n10 catalogs (same as: python3 -m cspgen fetch-catalogs)"
	@echo ""
	@echo "All 14 pipeline stages (explore, synthesize, certify-prose, synthesize-dag,"
	@echo "certify-prose-dag, verify, eval-pilot, analyze-eval, batch-prose,"
	@echo "build-training-batch, audit-dataset, calibrate-batch, doctor, fetch-catalogs):"
	@echo "  python3 -m cspgen --version"
	@echo "  python3 -m cspgen --help"
	@echo "  python3 -m cspgen --schema   # full manifest as JSON"
