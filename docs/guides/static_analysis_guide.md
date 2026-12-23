# Static Analysis Guide

Config lives in `pyproject.toml`. Run both tools from the project root.

---

## Ruff

```
python3 -m ruff check theories/ tests/ generators/ cspgen/ verifiers/ prose/ scripts/ tools/
python3 -m ruff check theories/ tests/ generators/ cspgen/ verifiers/ prose/ scripts/ tools/ --fix   # auto-fix safe findings
```

**Rule sets enabled:** `F` (Pyflakes), `E`/`W` (pycodestyle), `I` (isort), `B` (flake8-bugbear), `C90` (McCabe complexity), `N` (PEP 8 naming), `UP` (pyupgrade), `S` (Bandit security), `PLC2401`, `RUF001`-`RUF003` (R12 [audit-searchability] Unicode/identifier).

**Suppressed - domain convention:** `N803`, `N806`, `N816` - single-letter math variables (`G`, `Z`, `X`) and `N_ord`/`target_N_ord` are established domain names; renaming would break consistency with function signatures and field names throughout the codebase.

**Suppressed - legitimate use:** `S311` (non-crypto random), `S603`/`S607` (subprocess with controlled inputs: `sys.executable` and `geng`), `E501` (line too long, handled by `ruff format`). Per-file ignores in `pyproject.toml`: `"tests/**"` (`S101`, `E402`, `E741`), `"verifiers/**"` (`S101`), `"theories/**"` (`S101`), and `"generators/**"` (`E701`).

**Active ceiling - C901 (McCabe complexity):** `max-complexity = 18` enforced in `[tool.ruff.lint.mccabe]`. Pre-existing legacy functions scoring 11-18 are grandfathered beneath the ceiling; production functions scoring > 18 are either refactored or explicitly suppressed with inline `# noqa: C901` comments (see policy below).

### C901 Complexity Policy (max-complexity = 18)

Ceiling applies to all linted Python directories (`theories/`, `verifiers/`, `generators/`, `cspgen/`, `prose/`, `tests/`, `scripts/`, `tools/`).

When a production function exceeds score 18, apply the following triage:

**SUPPRESS (`# noqa: C901`) - complexity is inherent and structural:**
1. **Flat sequential boundary checklists (R7 [boundary-validation]):** Independent field validations (e.g. `_validate_spec`) where each branch checks one field and raises immediately. Extracting micro-helpers scatters linear reading without reducing cognitive load.
2. **Budget search loops:** Tight loops (e.g. `_synthesize_core` in `generators/binary_clause_logic/backward_synthesizer.py` and `generators/step_precedence/backward_synthesizer.py`) where branch structure drives adaptive parameter steering and cannot be extracted without passing mutable heuristic loop state.
3. **Mathematical decision cascades:** Tree structures (e.g. `diagnose` graph isomorphism error narrowing) where each branch returns an early diagnostic token - decomposing requires artificial return-value routing protocols.

Every `# noqa: C901` suppression must name its structural class inline:
```python
def _validate_spec(spec: dict) -> None:  # noqa: C901  # Structural: R7 [boundary-validation] flat boundary checklist
```

**REFACTOR - function has distinct architectural phases:**
1. Two or more structurally distinct phases (e.g. pre-flight argument validation vs. execution loop in `run`; spec schema validation vs. witness replay in `replay_validator`).
2. The extracted helper raises on failure (`return None` implicitly) - no return-value routing needed in the caller.
3. Extracted helpers individually score <= 18, genuinely reducing the worst score rather than shuffling it.

Key test: would extracting drop the worst score below 18 without the caller needing to inspect return values for routing? If yes, refactor. If the extracted helper itself would score > 18, the extraction is incomplete.

### C901 Extraction Patterns & Pitfalls

#### 1. Tiered dispatcher sentinel (R10 [multistate-propagation])
When extracting candidate search tiers or catalog lookup paths from a tiered dispatcher:

**The trap:** If the extracted function returns `None` for both *"candidate rejected / gate failed"* and *"tier unapplicable / strategy miss"*, the dispatcher treats rejection as a cache miss and falls through to expensive search.

**The fix:** Reserve `None` exclusively for strategy miss (fall-through). Use an explicit terminal sentinel (`False`, or a structured rejection object) for terminal rejection. The caller must then check `if result is False: return None` before the fall-through path.

#### 2. Pydantic `mode="after"` validator decomposition
When extracting helpers from a `@model_validator(mode="after")` dispatcher:
- **No decorators on helpers:** Extracted helpers are plain instance methods (`def _check_*(self) -> None:`). Adding `@model_validator` would register them as independent validators, causing double execution.
- **No return sentinels:** Helpers communicate failure by raising `ValueError` only. Use bare `return` (returns `None` implicitly). Never return `self` from a helper.
- **Invert optional-field guards:** Open each helper with `if self.field is None: return` rather than branching in the dispatcher - keeps the dispatcher a flat, branch-free sequence (McCabe score 1 per call site).
- **Local set re-derivation (R5 [variable-scope]):** Each helper derives only the sets it needs locally (e.g. `entity_set = set(self.entities)`). Do not copy unused variables across helpers - Ruff F841 will flag them.
- **Placement:** Position all extracted helpers immediately above the dispatcher in the class body so the model reads top-to-bottom: fields -> field validators -> private helpers -> dispatcher.
- **Naming and docstrings:** Name each helper after the invariant it enforces (e.g. `_check_ordering_coverage`, `_check_critical_path_length`). Give each a one-line docstring describing the invariant class.

### Refactoring Workflow for C901 Findings

Before modifying any high-complexity function:

1. **Verify branch coverage before editing.** `pytest-cov` is included in dev dependencies (`pip install -e ".[dev]"`). Run:
   ```bash
   python3 -m pytest tests/ --cov=theories/<theory>/<module> --cov-report=term-missing -m "not llm"
   ```
   If any defensive branch lacks a test, write one before refactoring.

2. **Audit asserted error strings.** Check whether tests assert specific exception substrings (`match="..."`). If so, preserve those error tokens verbatim in the extracted helper.

3. **Verify post-refactor gate.** Run in sequence:
   ```bash
   # Complexity scores: dispatcher <= 3, helpers <= 18
   python3 -m ruff check --select C901 <path/to/file.py>

   # No dead local variables copied into helpers (R5 [variable-scope] / F841)
   python3 -m ruff check --select F841 <path/to/file.py>

   # AST structural invariants
   python3 -m pytest tests/meta/test_code_invariants.py
   ```
   Ensures the dispatcher score dropped, no F841 dead variables were introduced, and no extracted helper carries decorators, bare `assert`s, dead `else:` blocks after `raise`/`return`, or `return self`.

### Triage pattern

| Marker | Category | Action |
|---|---|---|
| `[*]` in output | Auto-fixable | Run `--fix`; review the diff before committing |
| No marker, `assignment` or `arg-type` | Real type/logic issue | Fix |
| No marker, `B0xx` | Logic bug (mutable default, bare except, etc.) | Fix |
| No marker, `S1xx` | Security | Inspect; suppress with inline comment only if controlled |

---

## Mypy

```
python3 -m mypy
```

Config in `pyproject.toml` `[tool.mypy]`. Scope is `cspgen/`, `theories/`, `verifiers/`, `generators/`, `prose/`, `tests/`, `scripts/`, and `tools/` (with `explicit_package_bases = true`).

**Mypy overrides (`pyproject.toml`):** `z3`/`z3.*`, `clingo`/`clingo.*`, `litellm`/`litellm.*`, and `dotenv`/`dotenv.*` are listed under `ignore_missing_imports = true` (lacking published stubs). Additionally, `generators.pair_exclusion.build_annotated_catalog` carries `disable_error_code = ["assignment", "operator"]`. Adding `types-clingo`/`types-litellm` stubs when available would surface annotation gaps inside generator modules.

### Triage pattern

| Error code | Category | Action |
|---|---|---|
| `assignment`, `arg-type` | Real type mismatch - variable reused as different type, or None passed where bool expected | Fix |
| `var-annotated` | Annotation gap - `G: nx.DiGraph` omitted; domain convention | Suppressed in config |
| `dict-item` | Annotation gap - `formal_record` is `dict[str, Any]`; Mypy infers too narrow from first dict literal branch | Suppressed in config |

### Key finding pattern - variable reused as different types

Mypy catches a class of bug Ruff misses: a variable assigned a `set` early in a function, then reassigned a `list` later. Both assignments look correct in isolation; the conflict is only visible across the function body. Pattern to watch for:

```python
# Earlier in function:
missing = entity_set - other_set      # set[Any]
# ...
# Later in same function:
missing = [x for x in (...) if ...]  # list[Any] - Mypy flags this
```

Fix: use a distinct name for the second assignment (`unknown`, `unresolved`, etc.) to make the two concepts explicit.

### Recurring patterns in `tests/`

| Error / pattern | Cause | Fix |
|---|---|---|
| `"object" has no attribute "..."` on `result.model[key]` | `SolveResult.model: dict \| None`; mypy cannot infer that `sat=True` implies non-None (separate fields, no discriminated union) | Add `assert result.model is not None` immediately after `assert result.sat is True` in every test function that accesses `result.model` |
| `No overload of "sorted" / "list" matches argument type "object"` | Dict literal with mixed value types (e.g. `list[str]`, `list[list[str]]`, `dict[str,int]`, `int`) widens the inferred value type to `object`; subscript returns `object` | Annotate the dict literal: `spec: dict[str, Any] = {`; add `from typing import Any` to imports |
| `"PydanticDescriptorProxy" not callable` | `@model_validator` method (e.g. `_check_certified_invariants`) called directly on a model instance to exercise a backstop branch | `# type: ignore[operator]` - false positive; the call works at runtime |
| `list-item` in adversarial test inputs | Intentionally wrong type passed to test unhashable or malformed input handling | `# type: ignore[list-item]` |
| `Argument 1 to "model_validate" has incompatible type ...` / `arg-type` | Adversarial test intentionally passes `True`/`False` to an `int` field to verify R7 [boundary-validation] bool rejection | `# type: ignore[arg-type]` on the specific fixture dict that passes the bool |

---

## Running both in sequence

```
make check
# equivalent to:
python3 -m ruff check theories/ tests/ generators/ cspgen/ verifiers/ prose/ scripts/ tools/ && python3 -m mypy
```

Ruff first - it's faster and catches formatting/import/naming issues. Mypy second - it operates on the already-clean code. A passing Ruff + Mypy run is the baseline before filing any R3 [abstraction-level]-R12 [audit-searchability] findings in `code_audit_criteria.md`.
