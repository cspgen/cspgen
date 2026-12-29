"""CLI dispatch layer. Entry point: python3 -m cspgen [--schema] [--version]."""

from __future__ import annotations

import importlib.metadata
import re
from pathlib import Path

_FALLBACK_VERSION = "0.2.0"
_PROJECT_HEADER_RE = re.compile(r"^\s*\[([^\[\]]+)\]\s*(?:#.*)?$")
_VERSION_LINE_RE = re.compile(
    r'^\s*version\s*=\s*(?:"([^"\r\n]+)"|\'([^\'\r\n]+)\')\s*(?:#.*)?$'
)


def _read_pyproject_version(pyproject_path: Path) -> str | None:
    """Read [project].version from pyproject.toml without Python 3.11+ tomllib."""
    try:
        text = pyproject_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None

    in_project_table = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("["):
            header_match = _PROJECT_HEADER_RE.match(line)
            in_project_table = (
                header_match is not None
                and header_match.group(1).strip() == "project"
            )
            continue
        if not in_project_table:
            continue
        ver_match = _VERSION_LINE_RE.match(line)
        if ver_match is not None:
            version_str = (ver_match.group(1) or ver_match.group(2) or "").strip()
            if version_str:
                return version_str
    return None


def _resolve_version(pyproject_path: Path | None = None) -> str:
    """Resolve package version from distribution metadata, pyproject.toml, or fallback."""
    try:
        return importlib.metadata.version("cspgen")
    except importlib.metadata.PackageNotFoundError:
        path = (
            Path(__file__).resolve().parent.parent / "pyproject.toml"
            if pyproject_path is None
            else pyproject_path
        )
        return _read_pyproject_version(path) or _FALLBACK_VERSION


__version__: str = _resolve_version()

__all__ = ["__version__"]
