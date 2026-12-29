"""
Meta-test: every rule, invariant, or quality-gate ID (R*, P*, TC*, Gate *)
that appears in scanned docs, tests, or verifier modules must be immediately
accompanied by its canonical bracketed slug.

Canonical registries:
  - docs/guides/code_audit_criteria.md  (R1-R12, P1-P8)
  - docs/glossary.md                    (TC1, TC4, TC5, Gate 1-4, Gate 4a, Gate 4b)

Both registry files use the machine-parseable format:
  **R4 [`internal-invariants`]**  or  **Gate 4a [`sat-upper-cliff`]**

Scanned scope:
  - docs/*.md            (excluding docs/glossary.md)
  - docs/guides/*.md     (excluding docs/guides/code_audit_criteria.md)
  - tests/adversarial/*.py  (comments and docstrings only)
  - tests/macro_dag/*.py    (comments and docstrings only)
  - verifiers/*.py          (comments and docstrings only)

Notes on exclusions and exemptions:
  - Registry source files themselves are excluded from self-scanning.
  - docs/theories/*.md are excluded because academic bibliography entries use
    [R1]-[R5] citation markers.
  - In Python files, only comments and module/class/function docstrings
    (matched via AST docstring spans intersected with tokenize.STRING tokens)
    are scanned so runtime error strings and pytest.raises(..., match=...)
    contracts remain untouched.
  - In Markdown files, CommonMark fenced code blocks (backtick or tilde fences)
    are skipped, and unclosed fences at EOF are flagged as violations.
  - Compact back-reference lines containing "see \\u00a7" are intentionally
    exempted.
  - Dotted sub-clauses (e.g. P8.1, P8.3, Gate 4.1) are intentionally exempted.
"""
from __future__ import annotations

import ast
import io
import re
import tokenize
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType

import pytest

# Anchor to repo root regardless of pytest execution directory
_REPO_ROOT = Path(__file__).resolve().parents[2]
_CRITERIA = _REPO_ROOT / "docs" / "guides" / "code_audit_criteria.md"
_GLOSSARY = _REPO_ROOT / "docs" / "glossary.md"
_REGISTRY_FILES: tuple[Path, ...] = (_CRITERIA, _GLOSSARY)
_EXCLUDED_FILES: frozenset[Path] = frozenset(p.resolve() for p in _REGISTRY_FILES)

_TARGET_SPECS: tuple[tuple[Path, str], ...] = (
    (_REPO_ROOT / "docs", "*.md"),
    (_REPO_ROOT / "docs" / "guides", "*.md"),
    (_REPO_ROOT / "tests" / "adversarial", "*.py"),
    (_REPO_ROOT / "tests" / "macro_dag", "*.py"),
    (_REPO_ROOT / "verifiers", "*.py"),
)

# Minimum expected rule count per family (R4 [internal-invariants] non-emptiness)
_FAMILY_MINIMUMS: tuple[tuple[str, re.Pattern[str], int], ...] = (
    ("R*", re.compile(r"^R\d+$"), 12),
    ("P*", re.compile(r"^P\d+$"), 8),
    ("TC*", re.compile(r"^TC\d+$"), 3),
    ("Gate *", re.compile(r"^Gate \d+[a-z]?$"), 6),
)

# Matches: **R4 [`internal-invariants`]** or **Gate 4a [sat-upper-cliff]**
_RULE_DEF = re.compile(
    r"\*\*(R\d+|P\d+|TC\d+|Gate[ \t]+\d+[a-z]?)[ \t]+\[`?([a-z0-9-]+)`?\]"
)

# Matches bare R4, P6, TC4, Gate 4, Gate 4a, etc.; ignores dotted sub-clauses (P8.1)
_BARE_RULE = re.compile(
    r"\b(R\d+|P\d+|TC\d+|Gate[ \t]+\d+[a-z]?)(?!\.\d)\b"
)

_WHITESPACE_RUN = re.compile(r"[ \t]+")
_FENCE_OPEN = re.compile(r"^([ \t]*)(`{3,}|~{3,})(.*)$")
_EXEMPT_MARKERS: tuple[str, ...] = ("see \u00a7",)

_DocSpan = tuple[tuple[int, int], tuple[int, int]]


def _normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _normalize_rule_id(raw_id: str) -> str:
    return _WHITESPACE_RUN.sub(" ", raw_id)


def parse_rule_registry(sources: Sequence[tuple[str, str]]) -> dict[str, str]:
    """Parse canonical rule/invariant ID -> slug mappings from (label, text) pairs.

    Raises ValueError on duplicate or conflicting ID definitions within or across
    registry sources.
    """
    rules: dict[str, str] = {}
    origins: dict[str, str] = {}

    for label, raw_text in sources:
        normalized = _normalize_newlines(raw_text)
        for match in _RULE_DEF.finditer(normalized):
            rule_id = _normalize_rule_id(match.group(1))
            slug = match.group(2)
            if rule_id in rules:
                prev_origin = origins[rule_id]
                prev_slug = rules[rule_id]
                raise ValueError(
                    f"Duplicate rule ID {rule_id!r}: already defined as "
                    f"[{prev_slug}] in {prev_origin}, redefined as [{slug}] in {label}"
                )
            rules[rule_id] = slug
            origins[rule_id] = label

    return rules


def _validate_registry_coverage(rules: Mapping[str, str]) -> None:
    """Enforce non-empty coverage of every canonical rule family."""
    for family_name, family_re, minimum in _FAMILY_MINIMUMS:
        count = sum(1 for key in rules if family_re.match(key))
        if count < minimum:
            raise ValueError(
                f"Registry parser found only {count} {family_name} entries; "
                f"expected at least {minimum}"
            )


def load_rule_registry(
    registry_files: Sequence[Path] | None = None,
) -> dict[str, str]:
    """Load and validate the canonical rule registry from repository docs."""
    paths = tuple(registry_files) if registry_files is not None else _REGISTRY_FILES
    sources: list[tuple[str, str]] = []
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Canonical registry file not found: {path}")
        sources.append((str(path), path.read_text(encoding="utf-8")))

    rules = parse_rule_registry(sources)
    _validate_registry_coverage(rules)
    return rules


_REGISTRY: Mapping[str, str] = MappingProxyType(load_rule_registry())


def _indent_width(leading_ws: str) -> int:
    return len(leading_ws.expandtabs(4))


def _is_closing_fence(
    line: str,
    fence_char: str,
    fence_len: int,
    open_indent: int,
) -> bool:
    stripped = line.lstrip(" \t")
    leading_ws = line[: len(line) - len(stripped)]
    if _indent_width(leading_ws) > open_indent + 3:
        return False
    if not stripped.startswith(fence_char * fence_len):
        return False
    trailing = stripped.lstrip(fence_char)
    return trailing.strip(" \t") == ""


def _extract_markdown_segments(
    text: str,
) -> tuple[list[tuple[int, str]], list[str]]:
    """Return (segments, fence_errors) outside CommonMark fenced code blocks."""
    segments: list[tuple[int, str]] = []
    fence_errors: list[str] = []
    in_fence = False
    fence_char = ""
    fence_len = 0
    open_indent = 0
    open_lineno = 0

    for lineno, line in enumerate(_normalize_newlines(text).split("\n"), 1):
        if in_fence:
            if _is_closing_fence(line, fence_char, fence_len, open_indent):
                in_fence = False
            continue

        match = _FENCE_OPEN.match(line)
        if match is not None:
            leading_ws, marker, info = match.group(1), match.group(2), match.group(3)
            if marker[0] not in info:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
                open_indent = _indent_width(leading_ws)
                open_lineno = lineno
                continue

        segments.append((lineno, line))

    if in_fence:
        fence_errors.append(
            f"  line {open_lineno}: unclosed fenced code block ({fence_char * fence_len})"
        )

    return segments, fence_errors


def _byte_col_to_char_col(line: str, byte_col: int) -> int:
    return len(line.encode("utf-8")[:byte_col].decode("utf-8"))


def _collect_docstring_spans(
    tree: ast.AST,
    lines: Sequence[str],
) -> list[_DocSpan]:
    """Collect ((start_line, start_char_col), (end_line, end_char_col)) docstring spans."""
    spans: list[_DocSpan] = []

    for node in ast.walk(tree):
        if not isinstance(
            node,
            (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef),
        ):
            continue
        if not node.body:
            continue
        first_stmt = node.body[0]
        if not (
            isinstance(first_stmt, ast.Expr)
            and isinstance(first_stmt.value, ast.Constant)
            and isinstance(first_stmt.value.value, str)
        ):
            continue

        const = first_stmt.value
        start_ln = const.lineno
        end_ln = const.end_lineno if const.end_lineno is not None else start_ln
        start_col = _byte_col_to_char_col(lines[start_ln - 1], const.col_offset)
        end_col = (
            _byte_col_to_char_col(lines[end_ln - 1], const.end_col_offset)
            if const.end_col_offset is not None
            else len(lines[end_ln - 1])
        )
        spans.append(((start_ln, start_col), (end_ln, end_col)))

    return spans


def _is_inside_any_span(
    tok_start: tuple[int, int],
    tok_end: tuple[int, int],
    spans: Sequence[_DocSpan],
) -> bool:
    return any(
        span_start <= tok_start and tok_end <= span_end
        for span_start, span_end in spans
    )


def _extract_python_segments(text: str) -> list[tuple[int, str]]:
    """Extract (1-based lineno, text) slices for Python comments and docstrings only."""
    normalized = _normalize_newlines(text)
    lines = normalized.split("\n")
    tree = ast.parse(normalized)
    doc_spans = _collect_docstring_spans(tree, lines)

    ordered: list[tuple[int, int, str]] = []
    for tok in tokenize.generate_tokens(io.StringIO(normalized).readline):
        if tok.type == tokenize.COMMENT:
            ordered.append((tok.start[0], tok.start[1], tok.string))
            continue
        if tok.type != tokenize.STRING or not _is_inside_any_span(
            tok.start, tok.end, doc_spans
        ):
            continue
        for offset, part in enumerate(tok.string.split("\n")):
            col = tok.start[1] if offset == 0 else 0
            ordered.append((tok.start[0] + offset, col, part))

    ordered.sort(key=lambda item: (item[0], item[1]))
    return [(lineno, segment) for lineno, _col, segment in ordered]


def _has_adjacent_slug(segment: str, end_pos: int, slug: str) -> bool:
    """Return True iff segment[end_pos:] begins immediately with the canonical slug."""
    tail = segment[end_pos:]
    if tail.startswith("**"):
        tail = tail[2:]
    elif tail.startswith("`"):
        tail = tail[1:]

    stripped = tail.lstrip(" \t")
    if len(stripped) == len(tail):
        return False

    for token in (f"[{slug}]", f"[`{slug}`]", f"`[{slug}]`"):
        if not stripped.startswith(token):
            continue
        after = stripped[len(token) :]
        if not after or not (after[0].isalnum() or after[0] == "_"):
            return True

    return False


def _check_segment(
    lineno: int,
    segment: str,
    registry: Mapping[str, str],
) -> list[str]:
    if any(marker in segment for marker in _EXEMPT_MARKERS):
        return []

    failures: list[str] = []
    for match in _BARE_RULE.finditer(segment):
        rule_id = _normalize_rule_id(match.group(1))
        if rule_id not in registry:
            continue
        slug = registry[rule_id]
        if _has_adjacent_slug(segment, match.end(), slug):
            continue
        failures.append(
            f"  line {lineno}: {rule_id!r} missing [{slug}]\n"
            f"    {segment.strip()}"
        )
    return failures


def find_bare_rule_id_violations(
    text: str,
    registry: Mapping[str, str],
    *,
    is_python: bool = False,
) -> list[str]:
    """Return formatted violation strings for bare or drifted rule/gate IDs."""
    if is_python:
        segments = _extract_python_segments(text)
        extra_errors: list[str] = []
    else:
        segments, extra_errors = _extract_markdown_segments(text)

    failures: list[str] = []
    for lineno, segment in segments:
        failures.extend(_check_segment(lineno, segment, registry))
    failures.extend(extra_errors)
    return failures


def _discover_group(directory: Path, pattern: str) -> list[Path]:
    return sorted(
        path
        for path in directory.glob(pattern)
        if path.resolve() not in _EXCLUDED_FILES
    )


def _target_files() -> list[Path]:
    files: list[Path] = []
    for directory, pattern in _TARGET_SPECS:
        files.extend(_discover_group(directory, pattern))
    return files


def test_discovery_is_non_empty() -> None:
    """R4 [internal-invariants]: guard against empty registry families or target dirs."""
    _validate_registry_coverage(_REGISTRY)
    for directory, pattern in _TARGET_SPECS:
        discovered = _discover_group(directory, pattern)
        assert len(discovered) > 0, (
            f"No target files discovered for {directory.relative_to(_REPO_ROOT)}/{pattern}"
        )
    assert len(_target_files()) >= len(_TARGET_SPECS)


@pytest.mark.parametrize(
    "fpath",
    _target_files(),
    ids=lambda p: str(p.relative_to(_REPO_ROOT)),
)
def test_no_bare_rule_ids(fpath: Path) -> None:
    text = fpath.read_text(encoding="utf-8")
    failures = find_bare_rule_id_violations(
        text,
        _REGISTRY,
        is_python=(fpath.suffix == ".py"),
    )
    if failures:
        pytest.fail(
            f"{fpath.relative_to(_REPO_ROOT)}: {len(failures)} bare/drifted rule ID(s):\n"
            + "\n".join(failures)
        )


def test_parse_rule_registry_rejects_duplicate_and_conflicting_ids() -> None:
    """Duplicate or conflicting ID definitions within or across files raise ValueError."""
    with pytest.raises(ValueError, match="Duplicate rule ID 'TC4'"):
        parse_rule_registry([
            (
                "single.md",
                "**TC4 [`single-unsat-core`]**\n**TC4 [`single-unsat-core`]**\n",
            ),
        ])

    with pytest.raises(ValueError, match="Duplicate rule ID 'Gate 4a'"):
        parse_rule_registry([
            ("a.md", "**Gate 4a [`sat-upper-cliff`]**\n"),
            ("b.md", "**Gate 4a [different-slug]**\n"),
        ])


def test_parse_rule_registry_tolerates_crlf() -> None:
    """CRLF line endings parse identically to LF."""
    parsed = parse_rule_registry([
        (
            "crlf.md",
            "**R4 [`internal-invariants`]**\r\n"
            "**TC1 [unit-propagation-prefilter]**\r\n"
            "**Gate 4b [`unsat-lower-cliff`]**\r\n",
        ),
    ])
    assert parsed == {
        "R4": "internal-invariants",
        "TC1": "unit-propagation-prefilter",
        "Gate 4b": "unsat-lower-cliff",
    }


def test_find_violations_rejects_bare_and_drifted_ids() -> None:
    """Every canonical rule/invariant/gate family rejects bare and drifted slugs."""
    text = "\n".join([
        "Check R4 without slug",
        "Check P5 without slug",
        "Check TC1 without slug",
        "Check TC4 [wrong-slug]",
        "Check TC5 without slug",
        "Check Gate 1 without slug",
        "Check Gate 2 without slug",
        "Check Gate 3 without slug",
        "Check Gate 4 [sat-upper-cliff]",
        "Check Gate 4a [nontriviality-cliff]",
        "Check Gate 4b [sat-upper-cliff]",
    ])
    violations = find_bare_rule_id_violations(text, _REGISTRY, is_python=False)
    assert len(violations) == 11
    expected_tokens = (
        "'R4' missing [internal-invariants]",
        "'P5' missing [candidate-contract]",
        "'TC1' missing [unit-propagation-prefilter]",
        "'TC4' missing [single-unsat-core]",
        "'TC5' missing [minimal-unsat-edit]",
        "'Gate 1' missing [sat-twin]",
        "'Gate 2' missing [unsat-twin]",
        "'Gate 3' missing [bound-sole-cause]",
        "'Gate 4' missing [nontriviality-cliff]",
        "'Gate 4a' missing [sat-upper-cliff]",
        "'Gate 4b' missing [unsat-lower-cliff]",
    )
    for violation, expected in zip(violations, expected_tokens, strict=True):
        assert expected in violation


def test_find_violations_accepts_canonical_slug_forms() -> None:
    """Accepts [slug], [`slug`], `[slug]`, and inline bold/code ID wrappers."""
    text = "\n".join([
        "R4 [internal-invariants] and P5 [`candidate-contract`] and R7 `[boundary-validation]`",
        "TC1 [unit-propagation-prefilter], TC4 [`single-unsat-core`], TC5 [minimal-unsat-edit]",
        "Gate 1 [sat-twin], Gate 2 [`unsat-twin`], Gate 3 [bound-sole-cause]",
        "Gate 4 [nontriviality-cliff], Gate 4a [`sat-upper-cliff`], Gate 4b [unsat-lower-cliff]",
        "**TC4** [`single-unsat-core`] and `Gate 4` [nontriviality-cliff] and `TC4 [single-unsat-core]`",
    ])
    assert find_bare_rule_id_violations(text, _REGISTRY, is_python=False) == []


def test_find_violations_enforces_strict_per_occurrence_adjacent_binding() -> None:
    """Rejects swapped slugs, drifted repeats, bare repeats, and detached/embedded slugs."""
    text = "\n".join([
        "Gate 4 [sat-upper-cliff] and Gate 4a [nontriviality-cliff]",
        "TC4 [minimal-unsat-edit] and TC5 [single-unsat-core]",
        "TC4 [wrong-slug] and TC4 [single-unsat-core]",
        "TC4 [single-unsat-core] followed by bare TC4",
        "TC4 foo[single-unsat-core]bar",
        "[single-unsat-core] TC4",
        "TC4 [single-unsat-core]trailing_ident",
    ])
    violations = find_bare_rule_id_violations(text, _REGISTRY, is_python=False)
    expected = (
        "line 1: 'Gate 4' missing [nontriviality-cliff]",
        "line 1: 'Gate 4a' missing [sat-upper-cliff]",
        "line 2: 'TC4' missing [single-unsat-core]",
        "line 2: 'TC5' missing [minimal-unsat-edit]",
        "line 3: 'TC4' missing [single-unsat-core]",
        "line 4: 'TC4' missing [single-unsat-core]",
        "line 5: 'TC4' missing [single-unsat-core]",
        "line 6: 'TC4' missing [single-unsat-core]",
        "line 7: 'TC4' missing [single-unsat-core]",
    )
    assert len(violations) == len(expected)
    for violation, token in zip(violations, expected, strict=True):
        assert token in violation


def test_find_violations_disambiguates_gate_4_variants() -> None:
    """Gate 4a and Gate 4b never match as bare Gate 4, and combined lines check each."""
    ok_lines = "\n".join([
        "Gate 4a [sat-upper-cliff] only",
        "Gate 4b [unsat-lower-cliff] only",
        "Gate 4 [nontriviality-cliff] splits into Gate 4a [sat-upper-cliff] and Gate 4b [unsat-lower-cliff]",
    ])
    assert find_bare_rule_id_violations(ok_lines, _REGISTRY, is_python=False) == []

    missing_4 = "Gate 4 splits into Gate 4a [sat-upper-cliff] and Gate 4b [unsat-lower-cliff]"
    v_missing_4 = find_bare_rule_id_violations(missing_4, _REGISTRY, is_python=False)
    assert len(v_missing_4) == 1
    assert "'Gate 4' missing [nontriviality-cliff]" in v_missing_4[0]

    missing_4b = "Gate 4 [nontriviality-cliff] with Gate 4a [sat-upper-cliff] and Gate 4b"
    v_missing_4b = find_bare_rule_id_violations(missing_4b, _REGISTRY, is_python=False)
    assert len(v_missing_4b) == 1
    assert "'Gate 4b' missing [unsat-lower-cliff]" in v_missing_4b[0]


def test_find_violations_catches_adjacent_punctuation_and_backticks() -> None:
    """Adjacent punctuation, slashes, and backticks do not hide bare IDs."""
    text = "\n".join([
        "See (TC4) here",
        "TC4: isolation",
        "TC4/TC5 pipeline",
        "Use `TC4` check",
        "Gate 4a / Gate 4b checks",
        "Gate 4, optionally",
    ])
    violations = find_bare_rule_id_violations(text, _REGISTRY, is_python=False)
    assert len(violations) == 8
    joined = "\n".join(violations)
    assert "line 1: 'TC4' missing [single-unsat-core]" in joined
    assert "line 2: 'TC4' missing [single-unsat-core]" in joined
    assert "line 3: 'TC4' missing [single-unsat-core]" in joined
    assert "line 3: 'TC5' missing [minimal-unsat-edit]" in joined
    assert "line 4: 'TC4' missing [single-unsat-core]" in joined
    assert "line 5: 'Gate 4a' missing [sat-upper-cliff]" in joined
    assert "line 5: 'Gate 4b' missing [unsat-lower-cliff]" in joined
    assert "line 6: 'Gate 4' missing [nontriviality-cliff]" in joined


def test_find_violations_markdown_exemptions_and_fences() -> None:
    """Dotted sub-clauses, see-section marker, and CommonMark fences behave strictly."""
    text = "\n".join([
        "Sub-clauses P8.1, P8.3, R4.1, TC4.1, Gate 4.1 are exempt.",
        "Compact index (see \u00a73): R4, TC4, Gate 4",
        "In transient review shorthand, bare TC4 is NOT exempt.",
        "```python",
        'raise RuntimeError("Gate 4a failed and TC4 violation")',
        "    ```",
        "Still inside fence: bare Gate 4b ignored",
        "```",
        "After backtick fence: bare TC4",
        "~~~text",
        "Gate 4b raw CLI output",
        "~~~",
        "After tilde fence: bare Gate 4b",
        "Inline ```code``` span with bare TC5",
        "~~~TC4~~~ inline tilde span at col 0 is prose, not a fence",
    ])
    violations = find_bare_rule_id_violations(text, _REGISTRY, is_python=False)
    expected = (
        "line 3: 'TC4' missing [single-unsat-core]",
        "line 9: 'TC4' missing [single-unsat-core]",
        "line 13: 'Gate 4b' missing [unsat-lower-cliff]",
        "line 14: 'TC5' missing [minimal-unsat-edit]",
        "line 15: 'TC4' missing [single-unsat-core]",
    )
    assert len(violations) == len(expected)
    for violation, token in zip(violations, expected, strict=True):
        assert token in violation


def test_find_violations_reports_unclosed_markdown_fence() -> None:
    """An unclosed Markdown fence at EOF is reported instead of silently swallowing text."""
    text = "Clean line\n```python\n# TC4 inside unclosed fence\n"
    violations = find_bare_rule_id_violations(text, _REGISTRY, is_python=False)
    assert len(violations) == 1
    assert "line 2: unclosed fenced code block (```)" in violations[0]


def test_find_violations_python_scans_comments_and_docstrings_only() -> None:
    """Python mode ignores runtime strings while checking comments and docstrings."""
    src = (
        '"""Module docstring mentioning bare TC4.\r\n'
        "\r\n"
        "Second paragraph mentioning bare Gate 4a.\r\n"
        '"""\r\n'
        "import pytest\r\n"
        "\r\n"
        "class Sample:\r\n"
        '    """Class docstring with TC4 [single-unsat-core] and bare TC5."""\r\n'
        "\r\n"
        "    def run(self) -> None:\r\n"
        '        """Method docstring mentioning bare Gate 4b."""\r\n'
        '        with pytest.raises(ValueError, match="TC4 violation"):\r\n'
        '            raise ValueError("Gate 4a failed on TC4")\r\n'
        '        msg = "Gate 4b runtime string"  # Gate 4 [nontriviality-cliff]\r\n'
        '        other = "TC4 runtime string"  # bare Gate 3\r\n'
        "        # bare TC1 comment\r\n"
        "        assert msg and other\r\n"
        "\r\n"
        "async def async_helper() -> None:\r\n"
        '    """Async docstring with bare Gate 2."""\r\n'
        "    return None\r\n"
    )
    violations = find_bare_rule_id_violations(src, _REGISTRY, is_python=True)
    expected = (
        "line 1: 'TC4' missing [single-unsat-core]",
        "line 3: 'Gate 4a' missing [sat-upper-cliff]",
        "line 8: 'TC5' missing [minimal-unsat-edit]",
        "line 11: 'Gate 4b' missing [unsat-lower-cliff]",
        "line 15: 'Gate 3' missing [bound-sole-cause]",
        "line 16: 'TC1' missing [unit-propagation-prefilter]",
        "line 20: 'Gate 2' missing [unsat-twin]",
    )
    assert len(violations) == len(expected)
    for violation, token in zip(violations, expected, strict=True):
        assert token in violation


def test_find_violations_python_implicit_concat_docstrings_and_inline_comments() -> None:
    """Implicitly concatenated docstring tokens stay isolated from inline comments."""
    src_with_bare_comment = (
        "def f() -> None:\n"
        "    (\n"
        '        "Doc bare TC4\\n"  # bare Gate 4\n'
        '        "line 2"\n'
        "    )\n"
    )
    v1 = find_bare_rule_id_violations(src_with_bare_comment, _REGISTRY, is_python=True)
    assert len(v1) == 2
    assert "line 3: 'TC4' missing [single-unsat-core]" in v1[0]
    assert "line 3: 'Gate 4' missing [nontriviality-cliff]" in v1[1]

    src_with_comment_slug = (
        "def f() -> None:\n"
        "    (\n"
        '        "Doc bare TC4\\n"  # [single-unsat-core]\n'
        '        "line 2"\n'
        "    )\n"
    )
    v2 = find_bare_rule_id_violations(src_with_comment_slug, _REGISTRY, is_python=True)
    assert len(v2) == 1
    assert "line 3: 'TC4' missing [single-unsat-core]" in v2[0]

    # Multi-byte UTF-8 identifier before docstring on the same line
    src_utf8_prefix = 'def caf\u00e9() -> None: """bare TC4"""\n'
    v3 = find_bare_rule_id_violations(src_utf8_prefix, _REGISTRY, is_python=True)
    assert len(v3) == 1
    assert "line 1: 'TC4' missing [single-unsat-core]" in v3[0]


def test_find_violations_python_preserves_line_numbers_with_form_feed_and_vtab() -> None:
    """ASCII \\x0c and \\x0b do not desynchronize AST/tokenize line numbers."""
    src_top_level_ff = (
        "x = 1\n"
        "\x0c\n"
        "def f() -> None:\n"
        '    """Docstring with bare TC4."""\n'
        "    return None\n"
    )
    v1 = find_bare_rule_id_violations(src_top_level_ff, _REGISTRY, is_python=True)
    assert len(v1) == 1
    assert "line 4: 'TC4' missing [single-unsat-core]" in v1[0]

    src_string_ff_vtab = (
        'S = "page1\x0cpage2\x0bpage3"\n'
        "def g() -> None:\n"
        '    """Docstring with bare Gate 4a."""\n'
        "    return None\n"
    )
    v2 = find_bare_rule_id_violations(src_string_ff_vtab, _REGISTRY, is_python=True)
    assert len(v2) == 1
    assert "line 3: 'Gate 4a' missing [sat-upper-cliff]" in v2[0]
