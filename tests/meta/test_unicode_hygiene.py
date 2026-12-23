"""
Meta-test: no banned non-ASCII characters in Python source files or JSON data files.

Enforces R12 [audit-searchability] - see docs/guides/code_audit_criteria.md.
Two banned categories:
  _BANNED_COMMENTS -- typography, symbols, and smart-quotes; scanned on all lines
  _BANNED_ALWAYS   -- invisible whitespace and bidi control chars (CVE-2021-42574)

All keys use chr() so this file remains pure ASCII and immune to bulk-replacement scripts.
"""
from __future__ import annotations

from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]

_JSON_ROOTS = [_REPO_ROOT / "specs", _REPO_ROOT / "catalogs", _REPO_ROOT / "generated", _REPO_ROOT / "schemas"]

# Directories excluded from repository scan
_EXCLUDED_DIRS = frozenset({
    ".git",
    ".lake",
    ".venv",
    "venv",
    "build",
    "dist",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
})

_BANNED_COMMENTS = {
    chr(0x2192): "->",  # RIGHTWARDS ARROW
    chr(0x2190): "<-",  # LEFTWARDS ARROW
    chr(0x27F9): "=>",  # LONG RIGHTWARDS DOUBLE ARROW
    chr(0x2014): "-",   # EM DASH
    chr(0x2013): "-",   # EN DASH
    chr(0x2500): "-",   # BOX DRAWINGS LIGHT HORIZONTAL
    chr(0x2264): "<=",  # LESS-THAN OR EQUAL TO
    chr(0x2265): ">=",  # GREATER-THAN OR EQUAL TO
    chr(0x2260): "!=",  # NOT EQUAL TO
    chr(0x201C): '"',   # LEFT DOUBLE QUOTATION MARK
    chr(0x201D): '"',   # RIGHT DOUBLE QUOTATION MARK
    chr(0x2018): "'",   # LEFT SINGLE QUOTATION MARK
    chr(0x2019): "'",   # RIGHT SINGLE QUOTATION MARK
    chr(0x00F6): "oe",  # LATIN SMALL LETTER O WITH DIAERESIS (Koenig)
    chr(0x03C4): "tau", # GREEK SMALL LETTER TAU
}

_BANNED_ALWAYS = {
    chr(0x00A0): " ",   # NBSP NON-BREAKING SPACE
    chr(0x200B): "",    # ZERO WIDTH SPACE
    chr(0xFEFF): "",    # BOM
    chr(0x200E): "",    # LRM (bidi)
    chr(0x200F): "",    # RLM (bidi)
    chr(0x202A): "",    # LRE (bidi)
    chr(0x202B): "",    # RLE (bidi)
    chr(0x202C): "",    # PDF (bidi)
    chr(0x202D): "",    # LRO (bidi)
    chr(0x202E): "",    # RLO (bidi)
    chr(0x2066): "",    # LRI (bidi)
    chr(0x2067): "",    # RLI (bidi)
    chr(0x2068): "",    # FSI (bidi)
    chr(0x2069): "",    # PDI (bidi)
}

_ALL_BANNED = {**_BANNED_ALWAYS, **_BANNED_COMMENTS}
_BANNED_SET = frozenset(_ALL_BANNED.keys())

# JSON uses the full combined set -- no comments-only distinction in data files.
_JSON_BANNED = _ALL_BANNED


def _discover_python_files() -> list[Path]:
    """Find all repository Python files, pruning excluded directories."""
    files: list[Path] = []
    for py_file in _REPO_ROOT.rglob("*.py"):
        if any(part in _EXCLUDED_DIRS for part in py_file.parts):
            continue
        files.append(py_file)
    return sorted(files)


def test_python_discovery_is_non_empty():
    """Guard against path misconfiguration or silent discovery bypass."""
    assert len(_discover_python_files()) > 0, f"No Python files discovered under {_REPO_ROOT}"


def test_no_banned_unicode():
    violations: list[str] = []
    files = _discover_python_files()

    for py_file in files:
        rel = py_file.relative_to(_REPO_ROOT)
        try:
            content = py_file.read_text(encoding="utf-8")
        except UnicodeDecodeError as err:
            violations.append(f"{rel}: UTF-8 decode failure ({err})")
            continue
        except OSError:
            continue

        for lineno, line in enumerate(content.splitlines(), start=1):
            intersecting = set(line) & _BANNED_SET
            if not intersecting:
                continue

            for char in intersecting:
                replacement = _ALL_BANNED[char]
                repl = repr(replacement) if replacement else "(delete)"
                violations.append(f"{rel}:{lineno}: U+{ord(char):04X} -> {repl}")

    assert violations == [], (
        f"{len(violations)} banned Unicode violation(s):\n"
        + "\n".join(f"  {v}" for v in violations)
    )


def _discover_json_files() -> list[Path]:
    return sorted(f for root in _JSON_ROOTS for f in root.rglob("*.json"))


def test_json_discovery_is_non_empty():
    """Guard against path misconfiguration."""
    assert len(_discover_json_files()) > 0, f"No JSON files discovered under {_JSON_ROOTS}"


def test_no_banned_unicode_in_json():
    violations: list[str] = []
    banned_set = frozenset(_JSON_BANNED)

    for json_file in _discover_json_files():
        rel = json_file.relative_to(_REPO_ROOT)
        try:
            content = json_file.read_text(encoding="utf-8")
        except UnicodeDecodeError as err:
            violations.append(f"{rel}: UTF-8 decode failure ({err})")
            continue
        except OSError:
            continue

        for lineno, line in enumerate(content.splitlines(), start=1):
            intersecting = set(line) & banned_set
            if not intersecting:
                continue
            for char in intersecting:
                replacement = _JSON_BANNED[char]
                repl = repr(replacement) if replacement else "(delete)"
                violations.append(f"{rel}:{lineno}: U+{ord(char):04X} -> {repl}")

    assert violations == [], (
        f"{len(violations)} banned Unicode violation(s) in JSON files:\n"
        + "\n".join(f"  {v}" for v in violations)
    )
