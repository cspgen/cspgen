"""Path resolution helpers supporting both repo checkouts and wheel installs."""

from __future__ import annotations

import os
from pathlib import Path

_CHECKOUT_ROOT = Path(__file__).resolve().parent.parent
_BUNDLED_DATA_ROOT = Path(__file__).resolve().parent / "_bundled_data"


def is_repo_checkout(root: Path | None = None) -> bool:
    """Return True when root looks like a source checkout with catalogs/ and configs/."""
    target = _CHECKOUT_ROOT if root is None else root
    return (target / "catalogs").is_dir() and (target / "configs").is_dir()


def data_root() -> Path:
    """Return the root directory containing catalogs/, configs/, specs/, and generated/macro_dag/.

    Resolution order:
      1. CSPGEN_DATA_DIR environment variable (when set and non-empty).
      2. Repository checkout root (editable install / source tree).
      3. Bundled wheel data directory (cspgen/_bundled_data).
      4. Fallback to checkout root.
    """
    override = os.environ.get("CSPGEN_DATA_DIR")
    if override and override.strip():
        return Path(override).expanduser().resolve()
    if is_repo_checkout(_CHECKOUT_ROOT):
        return _CHECKOUT_ROOT
    if _BUNDLED_DATA_ROOT.is_dir():
        return _BUNDLED_DATA_ROOT
    return _CHECKOUT_ROOT


def output_root() -> Path:
    """Return the default base directory for generated output files.

    Uses the repository checkout root in editable/source installs, or the
    current working directory in wheel installs (never site-packages/).
    """
    if is_repo_checkout(_CHECKOUT_ROOT):
        return _CHECKOUT_ROOT
    return Path.cwd()


def prompts_dir() -> Path:
    """Return the installed prose/prompts directory."""
    import prose

    prose_file = prose.__file__
    if prose_file is None:
        raise RuntimeError("Could not locate installed 'prose' package directory")
    return Path(prose_file).resolve().parent / "prompts"


def resolve_data_file(path: str | Path) -> Path:
    """Resolve a data file path, falling back to data_root() for missing relative paths."""
    p = Path(path)
    if p.exists() or p.is_absolute():
        return p
    candidate = data_root() / p
    if candidate.exists():
        return candidate
    return p
