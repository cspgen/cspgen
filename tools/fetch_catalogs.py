"""Fetch and SHA-256-verify externalized pair_exclusion catalogs.

Downloads optional large exhaustive catalogs (annotated_n9.json,
annotated_n10.json) from the pinned commit of cspgen/cspgen-datasets.

Usage:
  python3 -m cspgen fetch-catalogs [--json]
  python3 -m cspgen fetch-catalogs --verify-only [--json]
  python3 -m cspgen fetch-catalogs annotated_n9.json
  python3 -m cspgen fetch-catalogs --source-dir /path/to/cspgen-datasets
  python3 -m tools.fetch_catalogs
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import math
import shutil
import ssl
import sys
import urllib.error
import urllib.request
from collections.abc import Sequence
from pathlib import Path

from cspgen._cli_envelope import emit_json, make_error_envelope, parse_args_json_aware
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
_NETWORK_ERRORS = (
    urllib.error.URLError,
    TimeoutError,
    http.client.HTTPException,
    ConnectionError,
    ssl.SSLError,
)
_OFFLINE_HINT = (
    "For offline installs, copy the pinned files from a local cspgen-datasets "
    "checkout using --source-dir <path> [--dest <dir>], or set "
    "CSPGEN_EXTERNAL_CATALOGS_DIR to the directory containing them."
)
_CHECKSUM_HINT = (
    "Re-fetch with --force or verify the pinned catalog files match the manifest SHA-256."
)
_MISSING_CATALOG_HINT = (
    "Run `python3 -m cspgen fetch-catalogs` (or `python3 -m tools.fetch_catalogs`), "
    "or set CSPGEN_EXTERNAL_CATALOGS_DIR to the directory containing the pinned catalogs."
)


class CatalogChecksumError(ValueError):
    """Raised when a local or fetched external catalog fails SHA-256 verification."""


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


def _validate_names(names: Sequence[str] | None) -> list[str]:
    """Validate optional catalog name sequence and return deduplicated names."""
    if names is None:
        return list(CATALOG_MANIFEST.keys())
    if isinstance(names, (str, bytes, bytearray, memoryview)) or not isinstance(
        names, Sequence
    ):
        raise ValueError(
            "names must be a sequence of catalog name strings or None, "
            f"got {type(names).__name__}"
        )
    if not names:
        return list(CATALOG_MANIFEST.keys())

    for item in names:
        if not isinstance(item, str):
            raise ValueError(
                f"Catalog name must be a str, got {type(item).__name__}"
            )

    selected = list(dict.fromkeys(names))
    unknown = [name for name in selected if name not in CATALOG_MANIFEST]
    if unknown:
        valid = ", ".join(sorted(CATALOG_MANIFEST))
        raise ValueError(f"Unknown catalog name(s): {unknown}. Valid names: {valid}")
    return selected


def _validate_fetch_args(
    *,
    dest: Path | None,
    names: Sequence[str] | None,
    source_dir: Path | None,
    verify_only: bool,
    force: bool,
    timeout: float,
) -> list[str]:
    """Validate fetch_catalogs() boundary arguments and return deduplicated catalog names."""
    if dest is not None and not isinstance(dest, Path):
        raise ValueError(f"dest must be a Path or None, got {type(dest).__name__}")
    if source_dir is not None and not isinstance(source_dir, Path):
        raise ValueError(
            f"source_dir must be a Path or None, got {type(source_dir).__name__}"
        )
    if not isinstance(verify_only, bool):
        raise ValueError(
            f"verify_only must be a bool, got {type(verify_only).__name__}"
        )
    if not isinstance(force, bool):
        raise ValueError(f"force must be a bool, got {type(force).__name__}")
    if verify_only and force:
        raise ValueError(
            "--verify-only cannot be combined with --force; "
            "--verify-only performs read-only verification of --dest."
        )
    if verify_only and source_dir is not None:
        raise ValueError(
            "--verify-only cannot be combined with --source-dir; "
            "--verify-only verifies existing files in --dest (pass --dest instead)."
        )
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        raise ValueError(
            f"timeout must be a finite positive number, got {type(timeout).__name__}"
        )
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError(
            f"timeout must be a finite positive number, got {timeout!r}"
        )

    return _validate_names(names)


def fetch_catalogs(
    *,
    dest: Path | None = None,
    names: Sequence[str] | None = None,
    source_dir: Path | None = None,
    verify_only: bool = False,
    force: bool = False,
    timeout: float = 60.0,
) -> dict[str, str]:
    """Fetch and verify external catalogs, returning per-file status strings."""
    selected = _validate_fetch_args(
        dest=dest,
        names=names,
        source_dir=source_dir,
        verify_only=verify_only,
        force=force,
        timeout=timeout,
    )

    dest_dir = default_dest_dir() if dest is None else dest
    results: dict[str, str] = {}

    if verify_only:
        for name in selected:
            entry = CATALOG_MANIFEST[name]
            target = dest_dir / name
            if not target.is_file():
                raise FileNotFoundError(
                    f"Missing external catalog {target}; run `python3 -m cspgen fetch-catalogs` "
                    "(or `python3 -m tools.fetch_catalogs`)"
                )
            actual = sha256_file(target)
            expected = entry["sha256"]
            if actual != expected:
                raise CatalogChecksumError(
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
                raise CatalogChecksumError(
                    f"SHA-256 mismatch for {name}: expected {expected}, got {actual}"
                )
            tmp_path.replace(target)
        finally:
            if tmp_path.is_file() or tmp_path.is_symlink():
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
        default=False,
        help="Verify existing local catalogs match pinned SHA-256 checksums without downloading.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="Re-download/overwrite even if matching local files already exist.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="HTTP request timeout in seconds (must be finite and > 0; default: 60).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Emit structured JSON result or error envelope to stdout.",
    )
    return parser


def _handle_fetch_error(
    exc: Exception,
    *,
    json_mode: bool,
    verify_only: bool,
) -> int:
    """Emit structured JSON or plain stderr error for fetch_catalogs() failures."""
    if isinstance(exc, _NETWORK_ERRORS):
        if json_mode:
            emit_json(
                make_error_envelope(
                    "AUDIT_FAILED",
                    f"Failed to fetch catalog(s): {exc}",
                    retryable=True,
                    hint=_OFFLINE_HINT,
                )
            )
            return 1
        print(
            f"error: failed to fetch catalog(s): {exc}. {_OFFLINE_HINT}",
            file=sys.stderr,
        )
        return 1

    if isinstance(exc, CatalogChecksumError):
        if json_mode:
            emit_json(
                make_error_envelope(
                    "AUDIT_FAILED",
                    str(exc),
                    retryable=False,
                    hint=_CHECKSUM_HINT,
                )
            )
            return 1
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if isinstance(exc, FileNotFoundError):
        if json_mode:
            error_code = "AUDIT_FAILED" if verify_only else "INVALID_ARGS"
            hint = (
                _MISSING_CATALOG_HINT
                if verify_only
                else "Check --source-dir and --dest paths."
            )
            emit_json(
                make_error_envelope(
                    error_code,
                    str(exc),
                    retryable=False,
                    hint=hint,
                )
            )
            return 1
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if json_mode:
        emit_json(
            make_error_envelope(
                "INVALID_ARGS",
                str(exc),
                retryable=False,
                hint="Check catalog names, --timeout, --dest, and --source-dir arguments.",
            )
        )
        return 1
    print(f"error: {exc}", file=sys.stderr)
    return 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args, _, code = parse_args_json_aware(
        parser,
        list(argv) if argv is not None else None,
    )
    if args is None:
        return code
    json_mode = bool(args.json)

    try:
        results = fetch_catalogs(
            dest=args.dest,
            names=args.names or None,
            source_dir=args.source_dir,
            verify_only=args.verify_only,
            force=args.force,
            timeout=args.timeout,
        )
    except (*_NETWORK_ERRORS, CatalogChecksumError, FileNotFoundError, OSError, ValueError) as exc:
        return _handle_fetch_error(
            exc,
            json_mode=json_mode,
            verify_only=bool(args.verify_only),
        )

    dest_dir = default_dest_dir() if args.dest is None else args.dest
    if json_mode:
        emit_json(
            {
                "ok": True,
                "dest": str(dest_dir),
                "verify_only": bool(args.verify_only),
                "force": bool(args.force),
                "source_dir": str(args.source_dir) if args.source_dir is not None else None,
                "datasets_repo": DATASETS_REPO,
                "datasets_commit": DATASETS_COMMIT,
                "catalogs": {
                    name: {
                        "status": status,
                        "path": str(dest_dir / name),
                        "sha256": CATALOG_MANIFEST[name]["sha256"],
                    }
                    for name, status in results.items()
                },
            }
        )
        return 0

    for name, status in results.items():
        print(f"{status}: {dest_dir / name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

