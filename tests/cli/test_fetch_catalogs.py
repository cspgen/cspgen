"""Tests for tools/fetch_catalogs.py and external catalog error messaging."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from generators.pair_exclusion import backward_synthesizer
from tools import fetch_catalogs


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _install_fake_manifest(
    monkeypatch: pytest.MonkeyPatch,
    source_root: Path,
) -> dict[str, bytes]:
    payloads = {
        "annotated_n9.json": b'[{"n": 9}]',
        "annotated_n10.json": b'[{"n": 10}]',
    }
    manifest: dict[str, dict[str, str]] = {}
    for name, body in payloads.items():
        rel_path = f"catalogs/pair_exclusion/{name}"
        src_file = source_root / rel_path
        src_file.parent.mkdir(parents=True, exist_ok=True)
        src_file.write_bytes(body)
        manifest[name] = {
            "rel_path": rel_path,
            "sha256": _sha256_bytes(body),
            "url": f"https://example.invalid/{rel_path}",
        }
    monkeypatch.setattr(fetch_catalogs, "CATALOG_MANIFEST", manifest)
    return payloads


def test_fetch_catalogs_copy_cache_force_and_verify(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    src = tmp_path / "src"
    dest = tmp_path / "dest"
    payloads = _install_fake_manifest(monkeypatch, src)

    first = fetch_catalogs.fetch_catalogs(dest=dest, source_dir=src)
    assert first == {
        "annotated_n9.json": "fetched",
        "annotated_n10.json": "fetched",
    }
    for name, body in payloads.items():
        assert (dest / name).read_bytes() == body

    second = fetch_catalogs.fetch_catalogs(dest=dest, source_dir=src)
    assert second == {
        "annotated_n9.json": "cached",
        "annotated_n10.json": "cached",
    }

    forced = fetch_catalogs.fetch_catalogs(dest=dest, source_dir=src, force=True)
    assert forced == {
        "annotated_n9.json": "fetched",
        "annotated_n10.json": "fetched",
    }

    verified = fetch_catalogs.fetch_catalogs(dest=dest, verify_only=True)
    assert verified == {
        "annotated_n9.json": "verified",
        "annotated_n10.json": "verified",
    }


def test_fetch_catalogs_checksum_mismatch_cleans_tmp(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    src = tmp_path / "src"
    dest = tmp_path / "dest"
    _install_fake_manifest(monkeypatch, src)
    corrupt_src = src / "catalogs" / "pair_exclusion" / "annotated_n9.json"
    corrupt_src.write_bytes(b'[{"n": 999}]')

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        fetch_catalogs.fetch_catalogs(
            dest=dest,
            names=["annotated_n9.json"],
            source_dir=src,
        )

    assert not (dest / "annotated_n9.json").exists()
    assert not (dest / "annotated_n9.json.tmp").exists()


def test_fetch_catalogs_verify_only_missing_and_corrupt(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    src = tmp_path / "src"
    dest = tmp_path / "dest"
    _install_fake_manifest(monkeypatch, src)

    with pytest.raises(FileNotFoundError, match="fetch_catalogs"):
        fetch_catalogs.fetch_catalogs(
            dest=dest,
            names=["annotated_n9.json"],
            verify_only=True,
        )

    dest.mkdir(parents=True)
    (dest / "annotated_n9.json").write_bytes(b"bad")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        fetch_catalogs.fetch_catalogs(
            dest=dest,
            names=["annotated_n9.json"],
            verify_only=True,
        )


def test_fetch_catalogs_unknown_name_raises() -> None:
    with pytest.raises(ValueError, match="Unknown catalog name"):
        fetch_catalogs.fetch_catalogs(names=["annotated_n99.json"])


def test_backward_synthesizer_missing_external_catalog_mentions_fetch_tool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    orig_exists = Path.exists

    def _fake_exists(path_obj: Path) -> bool:
        if path_obj.name == "annotated_n9.json":
            return False
        return orig_exists(path_obj)

    monkeypatch.setattr(Path, "exists", _fake_exists)
    with pytest.raises(FileNotFoundError, match=r"annotated_n9\.json.*tools\.fetch_catalogs"):
        backward_synthesizer._from_catalog(10, 2, None, None, 0)
