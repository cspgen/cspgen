"""Meta-tests enforcing canonical doc, manifest, CLI, and script sync."""
from __future__ import annotations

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

_CANONICAL_SYNC_FILES = (
    _REPO_ROOT / "README.md",
    _REPO_ROOT / "docs" / "architecture.md",
    _REPO_ROOT / "docs" / "design_rationale.md",
    _REPO_ROOT / "docs" / "cli_architecture.md",
    _REPO_ROOT / "docs" / "synthesizer_workflow.md",
    _REPO_ROOT / "docs" / "glossary.md",
    _REPO_ROOT / "docs" / "guides" / "agent_operator_cookbook.md",
    _REPO_ROOT / "docs" / "guides" / "macro_dag_guide.md",
    _REPO_ROOT / "cspgen" / "_manifest.py",
)

_RETIRED_SUITE_LABEL_RE = re.compile(r"\btrack[ _-]?[ab]\b", re.IGNORECASE)

_ACTIVE_SUITE_LABEL_FILES = (
    _REPO_ROOT / "README.md",
    _REPO_ROOT / "docs" / "architecture.md",
    _REPO_ROOT / "docs" / "design_rationale.md",
    _REPO_ROOT / "docs" / "cli_architecture.md",
    *_REPO_ROOT.glob("docs/guides/*.md"),
    _REPO_ROOT / "cspgen" / "_manifest.py",
    *_REPO_ROOT.glob("prose/**/*.py"),
    _REPO_ROOT / "scripts" / "doctor.py",
    _REPO_ROOT / "scripts" / "eval" / "run_receiver_pilot.py",
    _REPO_ROOT / "scripts" / "eval" / "analyze_eval.py",
    _REPO_ROOT / "scripts" / "training" / "build_curriculum_dataset.py",
    _REPO_ROOT / "scripts" / "training" / "audit_dataset.py",
    _REPO_ROOT / "theories" / "unsat_grading.py",
)

_ARGPARSE_PARITY_STAGES = (
    "doctor",
    "synthesize-dag",
    "verify",
    "certify-prose",
    "certify-prose-dag",
    "eval-pilot",
    "analyze-eval",
    "batch-prose",
    "build-training-batch",
    "audit-dataset",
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
_DOC_MARKDOWN_FILES = tuple(
    sorted([_REPO_ROOT / "README.md", *(_REPO_ROOT / "docs").rglob("*.md")])
)


def test_doc_discovery_non_empty() -> None:
    """Guard against vacuous link checking."""
    assert len(_DOC_MARKDOWN_FILES) >= 15


@pytest.mark.parametrize(
    "doc_path",
    _DOC_MARKDOWN_FILES,
    ids=lambda p: str(p.relative_to(_REPO_ROOT)),
)
def test_relative_markdown_links_resolve(doc_path: Path) -> None:
    """Relative markdown links in README.md and docs/**/*.md must resolve on disk."""
    raw = doc_path.read_text(encoding="utf-8")
    stripped = _INLINE_CODE_RE.sub("", _FENCED_CODE_RE.sub("", raw))
    broken: list[str] = []
    for match in _MARKDOWN_LINK_RE.finditer(stripped):
        target = match.group(1)
        if target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        rel_path = target.split("#", 1)[0]
        if not rel_path:
            continue
        resolved = (doc_path.parent / rel_path).resolve()
        if not resolved.exists():
            broken.append(target)
    assert not broken, (
        f"{doc_path.relative_to(_REPO_ROOT)} has broken relative link(s): {broken}"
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
    r"^[a-z][a-z0-9_.-]*(?:/[a-zA-Z0-9_.*?<>-]+)+/?$"
)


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
        if any(bad in token for bad in ("://", "=", "|", "(", ")", ",")):
            continue
        if token.startswith(("-", ".")):
            continue
        is_dir = _REPO_DIR_RE.fullmatch(token) is not None
        is_file = _REPO_FILE_RE.fullmatch(token) is not None
        is_glob_or_placeholder = (
            ("<" in token or "*" in token)
            and _REPO_GLOB_OR_PLACEHOLDER_RE.fullmatch(token) is not None
        )
        is_extless_nested = (
            "/" in token
            and "<" not in token
            and "*" not in token
            and token.split("/", 1)[0] in _KNOWN_TOP_LEVEL_DIRS
        )
        if is_dir or is_file or is_glob_or_placeholder or is_extless_nested:
            seen.add(token)
            candidates.append(token)
    return candidates


def _find_missing_repo_paths(
    markdown_text: str, repo_root: Path
) -> tuple[list[str], list[str]]:
    """Return (checked_paths, missing_paths) for backticked paths in markdown."""
    checked = _extract_backticked_repo_paths(markdown_text)
    missing: list[str] = []
    for token in checked:
        if "<" in token:
            parts = token.rstrip("/").split("/")
            prefix_parts: list[str] = []
            for part in parts:
                if "<" in part:
                    break
                prefix_parts.append(part)
            if not prefix_parts or not (repo_root / Path(*prefix_parts)).is_dir():
                missing.append(token)
        elif "*" in token:
            if not any(repo_root.glob(token)):
                missing.append(token)
        elif token.endswith("/"):
            if not (repo_root / token.rstrip("/")).is_dir():
                missing.append(token)
        elif _REPO_FILE_RE.fullmatch(token) is not None:
            if not (repo_root / token).is_file():
                missing.append(token)
        else:
            if not (repo_root / token).exists():
                missing.append(token)
    return checked, missing


def test_architecture_doc_backticked_paths_exist() -> None:
    """Backticked repo paths in docs/architecture.md must exist on disk."""
    arch_path = _REPO_ROOT / "docs" / "architecture.md"
    checked, missing = _find_missing_repo_paths(
        arch_path.read_text(encoding="utf-8"), _REPO_ROOT
    )
    assert len(checked) >= 15, f"Expected >= 15 checked paths, got {len(checked)}"
    assert not missing, f"docs/architecture.md references missing repo path(s): {missing}"


def test_architecture_path_guard_catches_phantom_paths() -> None:
    """Path drift guard must catch phantom dirs, files, placeholders, and globs."""
    sample = (
        "Phantom `interlocks/`, `theories/phantom.py`, "
        "`interlocks/<adapter>/`, and `interlocks/*.py`."
    )
    _, missing = _find_missing_repo_paths(sample, _REPO_ROOT)
    assert missing == [
        "interlocks/",
        "theories/phantom.py",
        "interlocks/<adapter>/",
        "interlocks/*.py",
    ]
