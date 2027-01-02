"""Meta-tests enforcing canonical doc, manifest, CLI, and script sync."""
from __future__ import annotations

import ast
import functools
import re
import subprocess
import sys
from pathlib import Path

import pytest

from cspgen._manifest import STAGES
from theories.registry import THEORY_REGISTRY

_REPO_ROOT = Path(__file__).resolve().parents[2]

_RETIRED_TOKENS = (
    "spec_to_prose.py",
    "wrapper_l0.txt",
    "wrapper_l1.txt",
    "wrapper_l2.txt",
    "WRAP_MODEL",
    "--wrap-model",
    "--wrap-temperature",
    "make prose",
    "make synthesize",
    "make explore",
    "make verify-puzzle",
    "make catalog-verify",
    "make extract-graded",
    "make golden-record",
    "tools/record_golden.py",
    "scripts/pair_exclusion/retry_until_tier.py",
    "scripts/pair_exclusion/sweep_n.py",
    "scripts/clean_unicode_json.py",
    "prose/dspy_bootstrap.py",
    "puzzle_tools/",
    "structural_experiments.md",
    "../implementation.md",
    "../archived/implementation.md",
    "csp-gen/",
)

_DOC_MARKDOWN_FILES = tuple(
    sorted(
        [
            _REPO_ROOT / "README.md",
            _REPO_ROOT / "AGENTS.md",
            *(_REPO_ROOT / "docs").rglob("*.md"),
        ]
    )
)

_CANONICAL_SYNC_FILES = (*_DOC_MARKDOWN_FILES, _REPO_ROOT / "cspgen" / "_manifest.py")

_RETIRED_SUITE_LABEL_RE = re.compile(r"\btrack[ _-]?[ab]\b", re.IGNORECASE)

_ACTIVE_SUITE_LABEL_FILES = (
    *_DOC_MARKDOWN_FILES,
    _REPO_ROOT / "cspgen" / "_manifest.py",
    *_REPO_ROOT.glob("prose/**/*.py"),
    _REPO_ROOT / "scripts" / "doctor.py",
    _REPO_ROOT / "scripts" / "eval" / "run_receiver_pilot.py",
    _REPO_ROOT / "scripts" / "eval" / "analyze_eval.py",
    _REPO_ROOT / "scripts" / "training" / "build_curriculum_dataset.py",
    _REPO_ROOT / "scripts" / "training" / "audit_dataset.py",
    _REPO_ROOT / "scripts" / "training" / "calibrate_batch.py",
    _REPO_ROOT / "theories" / "unsat_grading.py",
)

_ARGPARSE_PARITY_STAGES = (
    "doctor",
    "fetch-catalogs",
    "synthesize-dag",
    "verify",
    "certify-prose",
    "certify-prose-dag",
    "eval-pilot",
    "analyze-eval",
    "batch-prose",
    "build-training-batch",
    "audit-dataset",
    "calibrate-batch",
)


@pytest.mark.parametrize(
    "doc_path",
    _CANONICAL_SYNC_FILES,
    ids=lambda p: str(p.relative_to(_REPO_ROOT)),
)
def test_canonical_files_exclude_retired_references(doc_path: Path) -> None:
    """Canonical docs and manifest must not reference retired targets or wrappers."""
    text = doc_path.read_text(encoding="utf-8")
    hits = [tok for tok in _RETIRED_TOKENS if tok in text]
    assert not hits, f"{doc_path.relative_to(_REPO_ROOT)} contains retired tokens: {hits}"


def test_macro_dag_guide_t21_prose_status_updated() -> None:
    """macro_dag_guide.md must not keep the stale T1.2-only prose caveat."""
    guide_text = (_REPO_ROOT / "docs" / "guides" / "macro_dag_guide.md").read_text(encoding="utf-8")
    stale_phrases = (
        "authored around the T1.2 river-crossing domain",
        "writing T2.1-specific template variants",
    )
    found = [p for p in stale_phrases if p in guide_text]
    assert not found, f"Stale T2.1 prose caveat remains in macro_dag_guide.md: {found}"


def test_registry_and_manifest_theory_enum_parity() -> None:
    """THEORY_REGISTRY keys must match synthesize input_schema theory enum."""
    synth_stage = next(s for s in STAGES if s["name"] == "synthesize")
    manifest_theories = set(synth_stage["input_schema"]["properties"]["theory"]["enum"])
    assert set(THEORY_REGISTRY.keys()) == manifest_theories


@pytest.mark.parametrize("stage_name", _ARGPARSE_PARITY_STAGES)
def test_manifest_properties_match_cli_help_flags(stage_name: str) -> None:
    """Non-positional manifest properties must appear as --flags in CLI --help."""
    stage = next(s for s in STAGES if s["name"] == stage_name)
    result = subprocess.run(
        [sys.executable, "-m", "cspgen", stage_name, "--help"],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"`cspgen {stage_name} --help` failed: {result.stderr}"
    help_text = result.stdout
    positionals = set(stage.get("positional_args", []))
    # cspgen/__main__.py:_run_prose intercepts --config before certify_prose.py
    dispatcher_only = {"config"} if stage_name == "certify-prose" else set()

    missing = []
    for key in stage["input_schema"]["properties"]:
        if key in positionals or key in dispatcher_only:
            continue
        flag = "--" + key.replace("_", "-")
        if flag not in help_text:
            missing.append(flag)
    assert not missing, f"{stage_name} --help missing manifest flags: {missing}"


@pytest.mark.parametrize(
    "active_path",
    _ACTIVE_SUITE_LABEL_FILES,
    ids=lambda p: str(p.relative_to(_REPO_ROOT)),
)
def test_active_files_exclude_retired_track_labels(active_path: Path) -> None:
    """Active code, manifest, and canonical docs must use Core/Visual Suite labels."""
    text = active_path.read_text(encoding="utf-8")
    hits = _RETIRED_SUITE_LABEL_RE.findall(text)
    assert not hits, (
        f"{active_path.relative_to(_REPO_ROOT)} contains retired suite label(s): {hits}"
    )


_FENCED_CODE_RE = re.compile(r"```.*?```", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
_MARKDOWN_LINK_RE = re.compile(r"(?<!!)\[[^\]]+\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
_ATX_HEADING_RE = re.compile(r"^#{1,6}\s+(.+?)(?:\s+#+\s*)?$")
_INLINE_LINK_TEXT_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")


def _gfm_heading_slug(heading: str) -> str:
    """Compute a GitHub-Flavored Markdown heading anchor slug."""
    cleaned = _INLINE_LINK_TEXT_RE.sub(r"\1", heading).replace("`", "").strip().lower()
    kept = "".join(ch for ch in cleaned if ch.isalnum() or ch in (" ", "-", "_"))
    return kept.replace(" ", "-")


def _extract_markdown_anchors(markdown_text: str) -> frozenset[str]:
    """Extract GFM heading anchor slugs (with duplicate -1, -2 suffixes)."""
    stripped = _FENCED_CODE_RE.sub("", markdown_text)
    counts: dict[str, int] = {}
    anchors: set[str] = set()
    for line in stripped.splitlines():
        match = _ATX_HEADING_RE.match(line)
        if not match:
            continue
        base = _gfm_heading_slug(match.group(1))
        if base in counts:
            counts[base] += 1
            anchors.add(f"{base}-{counts[base]}")
        else:
            counts[base] = 0
            anchors.add(base)
    return frozenset(anchors)


@functools.lru_cache(maxsize=64)
def _get_file_anchors(md_path: Path) -> frozenset[str]:
    """Cached heading anchor extraction for a markdown file on disk."""
    return _extract_markdown_anchors(md_path.read_text(encoding="utf-8"))


def test_doc_discovery_non_empty() -> None:
    """Guard against vacuous link checking."""
    assert len(_DOC_MARKDOWN_FILES) >= 15


def test_anchor_slug_guard_catches_broken_anchor() -> None:
    """Anchor slug helper must match GFM rules, handle duplicates, and miss bad slugs."""
    sample = (
        "# Title\n"
        "## Decision Matrix: Which Patterns Does a Theory Need?\n"
        "## Repeat\n"
        "## Repeat\n"
        "### See [Guide](guide.md) & `code_fn`\n"
    )
    anchors = _extract_markdown_anchors(sample)
    assert "decision-matrix-which-patterns-does-a-theory-need" in anchors
    assert "repeat" in anchors
    assert "repeat-1" in anchors
    assert "see-guide--code_fn" in anchors
    assert "decision-matrix" not in anchors


@pytest.mark.parametrize(
    "doc_path",
    _DOC_MARKDOWN_FILES,
    ids=lambda p: str(p.relative_to(_REPO_ROOT)),
)
def test_relative_markdown_links_resolve(doc_path: Path) -> None:
    """Relative markdown links and #anchor fragments must resolve in all tracked docs."""
    raw = doc_path.read_text(encoding="utf-8")
    stripped = _INLINE_CODE_RE.sub("", _FENCED_CODE_RE.sub("", raw))
    broken: list[str] = []
    for match in _MARKDOWN_LINK_RE.finditer(stripped):
        target = match.group(1)
        if target.startswith(("http://", "https://", "mailto:")):
            continue
        if target.startswith("#"):
            frag = target[1:]
            if frag not in _get_file_anchors(doc_path.resolve()):
                broken.append(target)
            continue
        rel_path, _, frag = target.partition("#")
        if not rel_path:
            continue
        resolved = (doc_path.parent / rel_path).resolve()
        if not resolved.exists():
            broken.append(target)
        elif frag and resolved.suffix == ".md":
            if frag not in _get_file_anchors(resolved):
                broken.append(target)
    assert not broken, (
        f"{doc_path.relative_to(_REPO_ROOT)} has broken link(s) or anchor(s): {broken}"
    )


_KNOWN_TOP_LEVEL_DIRS = frozenset({
    "cspgen",
    "theories",
    "generators",
    "verifiers",
    "prose",
    "scripts",
    "tools",
    "catalogs",
    "specs",
    "schemas",
    "configs",
    "generated",
    "docs",
    "tests",
})
_REPO_DIR_RE = re.compile(r"^[a-z][a-z0-9_.-]*(?:/[a-zA-Z0-9_.-]+)*/$")
_REPO_FILE_RE = re.compile(
    r"^[a-zA-Z0-9_.-]+(?:/[a-zA-Z0-9_.-]+)+\.(?:py|json|md|toml|txt|yml|yaml)$"
)
_REPO_GLOB_OR_PLACEHOLDER_RE = re.compile(
    r"^[a-z][a-z0-9_.-]*(?:/[a-zA-Z0-9_.*?<>{}-]+)+/?$"
)
_ALLOWED_VIRTUAL_PATHS = frozenset({
    "cspgen/cspgen-datasets",                        # GitHub owner/repo slug
    "catalogs/pair_exclusion/annotated_n4..10.json", # range shorthand for n4..n10
    "generated/macro_dag_training/",                 # runtime training output dir
    "generated/prose_dag/{name}_cert.json",          # runtime prose cert output
    "generated/training/",                           # runtime training batch dir
    "generated/training",                            # CLI default output dir
    "puzzles/pair_exclusion/graded_puzzles.json",    # optional untracked local output
    "themes/*.json",                                 # relative to prose/prompts/<theory>/
})


def _extract_backticked_repo_paths(markdown_text: str) -> list[str]:
    """Extract unique inline-backticked repo-relative path tokens."""
    stripped = _FENCED_CODE_RE.sub("", markdown_text)
    seen: set[str] = set()
    candidates: list[str] = []
    for match in _INLINE_CODE_RE.finditer(stripped):
        token = match.group(0)[1:-1].strip()
        if not token or token in seen:
            continue
        if any(ch.isspace() for ch in token):
            continue
        if any(bad in token for bad in ("://", "=", "|", "(", ")", ",", ":")):
            continue
        if token.startswith(("-", ".")):
            continue
        is_dir = _REPO_DIR_RE.fullmatch(token) is not None
        is_file = _REPO_FILE_RE.fullmatch(token) is not None
        is_glob_or_placeholder = (
            ("<" in token or "{" in token or "*" in token)
            and _REPO_GLOB_OR_PLACEHOLDER_RE.fullmatch(token) is not None
        )
        is_extless_nested = (
            "/" in token
            and "<" not in token
            and "{" not in token
            and "*" not in token
            and token.split("/", 1)[0] in _KNOWN_TOP_LEVEL_DIRS
        )
        if is_dir or is_file or is_glob_or_placeholder or is_extless_nested:
            seen.add(token)
            candidates.append(token)
    return candidates


def _is_placeholder_segment(part: str) -> bool:
    """Return True if a path segment represents a template placeholder."""
    return "<" in part or "{" in part or "your_theory" in part


def _repo_path_token_exists(token: str, repo_root: Path) -> bool:
    """Check whether a single extracted repo-relative path token exists."""
    if any(_is_placeholder_segment(part) for part in token.rstrip("/").split("/")):
        prefix_parts: list[str] = []
        for part in token.rstrip("/").split("/"):
            if _is_placeholder_segment(part):
                break
            prefix_parts.append(part)
        return bool(prefix_parts) and (repo_root / Path(*prefix_parts)).is_dir()
    if "*" in token:
        return any(repo_root.glob(token))
    if token.endswith("/"):
        return (repo_root / token.rstrip("/")).is_dir()
    if _REPO_FILE_RE.fullmatch(token) is not None:
        return (repo_root / token).is_file()
    return (repo_root / token).exists()


def _find_missing_repo_paths(
    markdown_text: str,
    repo_root: Path,
    allowlist: frozenset[str] = _ALLOWED_VIRTUAL_PATHS,
) -> tuple[list[str], list[str]]:
    """Return (checked_paths, missing_paths) for backticked paths in markdown."""
    checked = [
        tok for tok in _extract_backticked_repo_paths(markdown_text) if tok not in allowlist
    ]
    missing = [tok for tok in checked if not _repo_path_token_exists(tok, repo_root)]
    return checked, missing


def test_architecture_doc_backticked_paths_exist() -> None:
    """Backticked repo paths in docs/architecture.md must exist on disk."""
    arch_path = _REPO_ROOT / "docs" / "architecture.md"
    checked, missing = _find_missing_repo_paths(
        arch_path.read_text(encoding="utf-8"), _REPO_ROOT
    )
    assert len(checked) >= 15, f"Expected >= 15 checked paths, got {len(checked)}"
    assert not missing, f"docs/architecture.md references missing repo path(s): {missing}"


@pytest.mark.parametrize(
    "doc_path",
    _DOC_MARKDOWN_FILES,
    ids=lambda p: str(p.relative_to(_REPO_ROOT)),
)
def test_all_docs_backticked_paths_exist(doc_path: Path) -> None:
    """Backticked repo paths in all tracked docs must exist on disk."""
    _, missing = _find_missing_repo_paths(
        doc_path.read_text(encoding="utf-8"), _REPO_ROOT
    )
    assert not missing, (
        f"{doc_path.relative_to(_REPO_ROOT)} references missing repo path(s): {missing}"
    )


def test_architecture_path_guard_catches_phantom_paths() -> None:
    """Path drift guard must catch phantom dirs, files, placeholders, and globs."""
    sample = (
        "Phantom `interlocks/`, `theories/phantom.py`, "
        "`interlocks/<adapter>/`, `interlocks/{adapter}/`, "
        "`interlocks/your_theory/`, and `interlocks/*.py`."
    )
    _, missing = _find_missing_repo_paths(sample, _REPO_ROOT)
    assert missing == [
        "interlocks/",
        "theories/phantom.py",
        "interlocks/<adapter>/",
        "interlocks/{adapter}/",
        "interlocks/your_theory/",
        "interlocks/*.py",
    ]


_PY_SYMBOL_REF_RE = re.compile(
    r"^([a-zA-Z0-9_./-]+/[a-zA-Z0-9_.-]+\.py)(?:::|:)([a-zA-Z_][a-zA-Z0-9_.]*)$"
)


@functools.lru_cache(maxsize=64)
def _extract_ast_symbols(py_path: Path) -> frozenset[str]:
    """Extract top-level symbols and Class.method / Class::method names via AST."""
    tree = ast.parse(py_path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
            if isinstance(node, ast.ClassDef):
                for sub in node.body:
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        names.add(f"{node.name}.{sub.name}")
                        names.add(f"{node.name}::{sub.name}")
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return frozenset(names)


def _find_missing_symbol_refs(
    markdown_text: str, repo_root: Path
) -> tuple[list[str], list[str]]:
    """Return (checked_refs, missing_refs) for inline path/file.py:symbol tokens."""
    stripped = _FENCED_CODE_RE.sub("", markdown_text)
    seen: set[str] = set()
    checked: list[str] = []
    missing: list[str] = []
    for match in _INLINE_CODE_RE.finditer(stripped):
        token = match.group(0)[1:-1].strip()
        if not token or token in seen:
            continue
        sym_match = _PY_SYMBOL_REF_RE.fullmatch(token)
        if not sym_match:
            continue
        seen.add(token)
        checked.append(token)
        py_path = repo_root / sym_match.group(1)
        symbol = sym_match.group(2)
        if not py_path.is_file():
            missing.append(token)
        elif symbol not in _extract_ast_symbols(py_path.resolve()):
            missing.append(token)
    return checked, missing


def test_symbol_ref_discovery_non_empty() -> None:
    """Guard against vacuous AST symbol-reference checking."""
    total_checked = sum(
        len(_find_missing_symbol_refs(p.read_text(encoding="utf-8"), _REPO_ROOT)[0])
        for p in _DOC_MARKDOWN_FILES
    )
    assert total_checked >= 3, f"Expected >= 3 checked symbol refs, got {total_checked}"


def test_symbol_ref_guard_catches_missing_file_and_symbol() -> None:
    """Symbol ref guard must accept real refs and flag missing files or symbols."""
    sample = (
        "Valid `theories/base.py:load_theory`, "
        "missing file `theories/phantom.py:foo`, "
        "missing sym `theories/base.py:nonexistent_symbol`."
    )
    checked, missing = _find_missing_symbol_refs(sample, _REPO_ROOT)
    assert checked == [
        "theories/base.py:load_theory",
        "theories/phantom.py:foo",
        "theories/base.py:nonexistent_symbol",
    ]
    assert missing == [
        "theories/phantom.py:foo",
        "theories/base.py:nonexistent_symbol",
    ]


@pytest.mark.parametrize(
    "doc_path",
    _DOC_MARKDOWN_FILES,
    ids=lambda p: str(p.relative_to(_REPO_ROOT)),
)
def test_all_docs_symbol_refs_exist(doc_path: Path) -> None:
    """Backticked path/file.py:symbol and pytest nodeids must resolve via AST."""
    _, missing = _find_missing_symbol_refs(
        doc_path.read_text(encoding="utf-8"), _REPO_ROOT
    )
    assert not missing, (
        f"{doc_path.relative_to(_REPO_ROOT)} has broken symbol ref(s): {missing}"
    )
