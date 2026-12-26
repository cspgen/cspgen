"""Fetch and SHA-256-verify externalized pair_exclusion catalogs.

Downloads optional large exhaustive catalogs (annotated_n9.json,
annotated_n10.json) from the pinned commit of cspgen/cspgen-datasets.

Usage:
  python3 -m tools.fetch_catalogs
  python3 -m tools.fetch_catalogs --verify-only
  python3 -m tools.fetch_catalogs annotated_n9.json
  python3 -m tools.fetch_catalogs --source-dir /path/to/cspgen-datasets
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path

from cspgen._paths import external_catalogs_dir

DATASETS_REPO = "https://github.com/cspgen/cspgen-datasets"
DATASETS_COMMIT = "8ae67d45591be1ea5e2e1011fa7a522318e47705"

CATALOG_MANIFEST: dict[str, dict[str, str]] = {
    "annotated_n9.json": {
        "rel_path": "catalogs/pair_exclusion/annotated_n9.json",
        "sha256": "b588e702d2ceea8f8ddc7a6db682d8a8ef1af8042357123cc84d756233eaa36f",
        "url": (
            f"https://raw.githubusercontent.com/cspgen/cspgen-datasets/"
            f"{DATASETS_COMMIT}/catalogs/pair_exclusion/annotated_n9.json"
        ),
    },
    "annotated_n10.json": {
        "rel_path": "catalogs/pair_exclusion/annotated_n10.json",
        "sha256": "d1d3a0065459281eacef7e0ada835994644e20a0bd2fce25d0810932157bb46a",
        "url": (
            f"https://raw.githubusercontent.com/cspgen/cspgen-datasets/"
            f"{DATASETS_COMMIT}/catalogs/pair_exclusion/annotated_n10.json"
        ),
    },
}

_CHUNK_SIZE = 1024 * 1024


def sha256_file(path: Path) -> str:
    """Return the lowercase hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(_CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def default_dest_dir() -> Path:
    """Resolve the default destination directory for external catalogs."""
    return external_catalogs_dir()


def _download_to_tmp(url: str, tmp_path: Path, timeout: float) -> None:
    if not url.startswith("https://"):
        raise ValueError(f"Refusing non-HTTPS catalog URL: {url!r}")
    req = urllib.request.Request(url, headers={"User-Agent": "cspgen-fetch-catalogs"})  # noqa: S310
    with urllib.request.urlopen(req, timeout=timeout) as resp, tmp_path.open("wb") as out:  # noqa: S310
        shutil.copyfileobj(resp, out, length=_CHUNK_SIZE)


def _copy_from_source(source_dir: Path, name: str, rel_path: str, tmp_path: Path) -> None:
    candidate_rel = source_dir / rel_path
    candidate_flat = source_dir / name
    if candidate_rel.is_file():
        shutil.copy2(candidate_rel, tmp_path)
    elif candidate_flat.is_file():
        shutil.copy2(candidate_flat, tmp_path)
    else:
        raise FileNotFoundError(
            f"Catalog {name!r} not found in source_dir {source_dir} "
            f"(checked {candidate_rel} and {candidate_flat})"
        )


def fetch_catalogs(
    *,
    dest: Path | None = None,
    names: list[str] | None = None,
    source_dir: Path | None = None,
    verify_only: bool = False,
    force: bool = False,
    timeout: float = 60.0,
) -> dict[str, str]:
    """Fetch and verify external catalogs, returning per-file status strings."""
    selected = list(CATALOG_MANIFEST.keys()) if not names else list(names)
    unknown = [name for name in selected if name not in CATALOG_MANIFEST]
    if unknown:
        valid = ", ".join(sorted(CATALOG_MANIFEST))
        raise ValueError(f"Unknown catalog name(s): {unknown}. Valid names: {valid}")

    dest_dir = default_dest_dir() if dest is None else dest
    results: dict[str, str] = {}

    if verify_only:
        for name in selected:
            entry = CATALOG_MANIFEST[name]
            target = dest_dir / name
            if not target.is_file():
                raise FileNotFoundError(
                    f"Missing external catalog {target}; run `python3 -m tools.fetch_catalogs`"
                )
            actual = sha256_file(target)
            expected = entry["sha256"]
            if actual != expected:
                raise ValueError(
                    f"SHA-256 mismatch for {target}: expected {expected}, got {actual}"
                )
            results[name] = "verified"
        return results

    dest_dir.mkdir(parents=True, exist_ok=True)
    for name in selected:
        entry = CATALOG_MANIFEST[name]
        expected = entry["sha256"]
        target = dest_dir / name

        if target.is_file() and not force:
            if sha256_file(target) == expected:
                results[name] = "cached"
                continue

        tmp_path = dest_dir / f"{name}.tmp"
        try:
            if source_dir is not None:
                _copy_from_source(source_dir, name, entry["rel_path"], tmp_path)
            else:
                _download_to_tmp(entry["url"], tmp_path, timeout=timeout)
            actual = sha256_file(tmp_path)
            if actual != expected:
                raise ValueError(
                    f"SHA-256 mismatch for {name}: expected {expected}, got {actual}"
                )
            tmp_path.replace(target)
        finally:
            if tmp_path.exists():
                tmp_path.unlink()
        results[name] = "fetched"

    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Fetch and SHA-256-verify externalized pair_exclusion catalogs "
            f"from {DATASETS_REPO} ({DATASETS_COMMIT[:12]})."
        )
    )
    parser.add_argument(
        "names",
        nargs="*",
        help="Optional catalog filenames to fetch (default: all external catalogs).",
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=None,
        help=(
            "Destination directory (default: $CSPGEN_EXTERNAL_CATALOGS_DIR if set, "
            "auto-detecting a nested catalogs/pair_exclusion/ subdirectory when no "
            "flat external catalog exists; <data_root>/catalogs/pair_exclusion in a "
            "repo checkout or with $CSPGEN_DATA_DIR; else ./catalogs/pair_exclusion "
            "in wheel installs)."
        ),
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=None,
        help="Copy catalogs from a local directory instead of downloading over HTTPS.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify existing local catalogs match pinned SHA-256 checksums without downloading.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download/overwrite even if matching local files already exist.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="HTTP request timeout in seconds (default: 60).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        results = fetch_catalogs(
            dest=args.dest,
            names=args.names or None,
            source_dir=args.source_dir,
            verify_only=args.verify_only,
            force=args.force,
            timeout=args.timeout,
        )
    except (
        urllib.error.URLError,
        TimeoutError,
        http.client.HTTPException,
        ConnectionError,
    ) as exc:
        print(
            f"error: failed to fetch catalog(s): {exc}. "
            "For offline installs, copy the pinned files from a local cspgen-datasets "
            "checkout using --source-dir <path> [--dest <dir>], or set "
            "CSPGEN_EXTERNAL_CATALOGS_DIR to the directory containing them.",
            file=sys.stderr,
        )
        return 1
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    dest_dir = default_dest_dir() if args.dest is None else args.dest
    for name, status in results.items():
        print(f"{status}: {dest_dir / name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
