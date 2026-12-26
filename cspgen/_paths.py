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


EXTERNAL_PAIR_EXCLUSION_CATALOGS: frozenset[str] = frozenset(
    {"annotated_n9.json", "annotated_n10.json"}
)


def _env_dir(var_name: str) -> Path | None:
    """Return a resolved Path from an env var after stripping whitespace, or None."""
    raw = os.environ.get(var_name)
    if raw is None:
        return None
    stripped = raw.strip()
    if not stripped:
        return None
    return Path(stripped).expanduser().resolve()


def data_root() -> Path:
    """Return the root directory containing catalogs/, configs/, specs/, and generated/macro_dag/.

    Resolution order:
      1. CSPGEN_DATA_DIR environment variable (when set and non-empty).
      2. Repository checkout root (editable install / source tree).
      3. Bundled wheel data directory (cspgen/_bundled_data).
      4. Fallback to checkout root.
    """
    override = _env_dir("CSPGEN_DATA_DIR")
    if override is not None:
        return override
    if is_repo_checkout(_CHECKOUT_ROOT):
        return _CHECKOUT_ROOT
    if _BUNDLED_DATA_ROOT.is_dir():
        return _BUNDLED_DATA_ROOT
    return _CHECKOUT_ROOT


def _is_existing_file(path: Path) -> bool:
    # Call exists() before is_file() so Path.exists monkeypatches in tests stay effective.
    return path.exists() and path.is_file()


def external_catalogs_dir() -> Path:
    """Return the directory for optional externalized pair_exclusion catalogs (n9/n10).

    Resolution order:
      1. CSPGEN_EXTERNAL_CATALOGS_DIR environment variable (when set and non-empty).
         If no external catalog file exists directly in that directory and a nested
         ``catalogs/pair_exclusion/`` subdirectory exists (e.g. a cspgen-datasets
         checkout), that nested subdirectory is returned automatically.
      2. <data_root>/catalogs/pair_exclusion in a repo checkout or when CSPGEN_DATA_DIR is set.
      3. The current working directory's catalogs/pair_exclusion/ in wheel installs.
    """
    ext_override = _env_dir("CSPGEN_EXTERNAL_CATALOGS_DIR")
    if ext_override is not None:
        has_flat_catalog = any(
            _is_existing_file(ext_override / name)
            for name in EXTERNAL_PAIR_EXCLUSION_CATALOGS
        )
        nested_dir = ext_override / "catalogs" / "pair_exclusion"
        if not has_flat_catalog and nested_dir.is_dir():
            return nested_dir
        return ext_override
    data_override = _env_dir("CSPGEN_DATA_DIR")
    if data_override is not None:
        return data_override / "catalogs" / "pair_exclusion"
    if is_repo_checkout(_CHECKOUT_ROOT):
        return _CHECKOUT_ROOT / "catalogs" / "pair_exclusion"
    return Path.cwd() / "catalogs" / "pair_exclusion"


def resolve_pair_exclusion_catalog(filename: str) -> Path:
    """Resolve an annotated pair_exclusion catalog without shadowing bundled data."""
    if filename not in EXTERNAL_PAIR_EXCLUSION_CATALOGS:
        return data_root() / "catalogs" / "pair_exclusion" / filename

    ext_override = _env_dir("CSPGEN_EXTERNAL_CATALOGS_DIR")
    if ext_override is not None:
        flat = ext_override / filename
        if _is_existing_file(flat):
            return flat
        nested = ext_override / "catalogs" / "pair_exclusion" / filename
        if _is_existing_file(nested):
            return nested
        return external_catalogs_dir() / filename

    primary = data_root() / "catalogs" / "pair_exclusion" / filename
    if _is_existing_file(primary):
        return primary
    if _env_dir("CSPGEN_DATA_DIR") is None and not is_repo_checkout(_CHECKOUT_ROOT):
        return Path.cwd() / "catalogs" / "pair_exclusion" / filename
    return primary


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
