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
    with pytest.raises(
        FileNotFoundError, match=r"annotated_n9\.json.*tools\.fetch_catalogs"
    ) as exc_info:
        backward_synthesizer._from_catalog(10, 2, None, None, 0)
    message = str(exc_info.value)
    assert "(checked " in message
    assert "CSPGEN_EXTERNAL_CATALOGS_DIR" in message


def test_wheel_mode_fetch_and_lookup_agree_without_shadowing_bundled_data(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from cspgen import _paths

    fake_checkout = tmp_path / "site_packages_root"
    fake_checkout.mkdir()
    fake_bundled = fake_checkout / "cspgen" / "_bundled_data"
    bundled_n4 = fake_bundled / "catalogs" / "pair_exclusion" / "annotated_n4.json"
    bundled_n4.parent.mkdir(parents=True)
    bundled_n4.write_text('[{"tau": 1}]', encoding="utf-8")
    bundled_cfg = fake_bundled / "configs" / "macro_dag" / "skel.json"
    bundled_cfg.parent.mkdir(parents=True)
    bundled_cfg.write_text("{}", encoding="utf-8")

    cwd_dir = tmp_path / "work"
    cwd_dir.mkdir()
    src = tmp_path / "src"
    n9_body = (
        b'[{"tau": 2, "solvable_at_tau": true, "regime": "shuttle", '
        b'"L_min": 5, "N_paths": 1, "predation": [["a", "b"], ["c", "d"]]}]'
    )
    n9_src = src / "catalogs" / "pair_exclusion" / "annotated_n9.json"
    n9_src.parent.mkdir(parents=True)
    n9_src.write_bytes(n9_body)
    monkeypatch.setattr(
        fetch_catalogs,
        "CATALOG_MANIFEST",
        {
            "annotated_n9.json": {
                "rel_path": "catalogs/pair_exclusion/annotated_n9.json",
                "sha256": _sha256_bytes(n9_body),
                "url": "https://example.invalid/annotated_n9.json",
            }
        },
    )
    monkeypatch.delenv("CSPGEN_DATA_DIR", raising=False)
    monkeypatch.delenv("CSPGEN_EXTERNAL_CATALOGS_DIR", raising=False)
    monkeypatch.setattr(_paths, "_CHECKOUT_ROOT", fake_checkout)
    monkeypatch.setattr(_paths, "_BUNDLED_DATA_ROOT", fake_bundled)
    monkeypatch.chdir(cwd_dir)

    expected_dest = cwd_dir / "catalogs" / "pair_exclusion"
    assert fetch_catalogs.default_dest_dir() == expected_dest
    assert fetch_catalogs.fetch_catalogs(names=["annotated_n9.json"], source_dir=src) == {
        "annotated_n9.json": "fetched"
    }
    assert (expected_dest / "annotated_n9.json").is_file()
    assert not (bundled_n4.parent / "annotated_n9.json").exists()
    assert _paths.data_root() == fake_bundled
    assert _paths.resolve_data_file("configs/macro_dag/skel.json") == bundled_cfg
    assert _paths.resolve_pair_exclusion_catalog("annotated_n4.json") == bundled_n4
    entry = backward_synthesizer._from_catalog(10, 2, None, None, 0)
    assert entry is not None
    assert entry["L_min"] == 5


def test_external_catalogs_env_override_flat_and_nested_without_shadowing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from cspgen import _paths

    fake_checkout = tmp_path / "site_packages_root"
    fake_checkout.mkdir()
    fake_bundled = fake_checkout / "cspgen" / "_bundled_data"
    bundled_n4 = fake_bundled / "catalogs" / "pair_exclusion" / "annotated_n4.json"
    bundled_n4.parent.mkdir(parents=True)
    bundled_n4.write_text('[{"tau": 1}]', encoding="utf-8")

    cwd_dir = tmp_path / "work"
    cwd_dir.mkdir()
    ext_dir = tmp_path / "ext_cats"
    ext_dir.mkdir()
    # Decoy annotated_n4.json must never shadow bundled data.
    (ext_dir / "annotated_n4.json").write_text('[{"tau": 999}]', encoding="utf-8")
    n9_body = (
        b'[{"tau": 2, "solvable_at_tau": true, "regime": "shuttle", '
        b'"L_min": 7, "N_paths": 1, "predation": [["a", "b"], ["c", "d"]]}]'
    )
    src = tmp_path / "src"
    n9_src = src / "catalogs" / "pair_exclusion" / "annotated_n9.json"
    n9_src.parent.mkdir(parents=True)
    n9_src.write_bytes(n9_body)
    monkeypatch.setattr(
        fetch_catalogs,
        "CATALOG_MANIFEST",
        {
            "annotated_n9.json": {
                "rel_path": "catalogs/pair_exclusion/annotated_n9.json",
                "sha256": _sha256_bytes(n9_body),
                "url": "https://example.invalid/annotated_n9.json",
            }
        },
    )
    monkeypatch.delenv("CSPGEN_DATA_DIR", raising=False)
    monkeypatch.setenv("CSPGEN_EXTERNAL_CATALOGS_DIR", f"  {ext_dir}  ")
    monkeypatch.setattr(_paths, "_CHECKOUT_ROOT", fake_checkout)
    monkeypatch.setattr(_paths, "_BUNDLED_DATA_ROOT", fake_bundled)
    monkeypatch.chdir(cwd_dir)

    assert fetch_catalogs.default_dest_dir() == ext_dir.resolve()
    fetch_catalogs.fetch_catalogs(names=["annotated_n9.json"], source_dir=src)
    assert _paths.data_root() == fake_bundled
    assert _paths.resolve_pair_exclusion_catalog("annotated_n4.json") == bundled_n4
    entry = backward_synthesizer._from_catalog(10, 2, None, None, 0)
    assert entry is not None and entry["L_min"] == 7

    # Even if a nested subdir also exists, a flat external catalog keeps ext_dir active.
    (ext_dir / "catalogs" / "pair_exclusion").mkdir(parents=True)
    assert fetch_catalogs.default_dest_dir() == ext_dir.resolve()

    # Nested cspgen-datasets clone layout is auto-detected consistently by lookup and fetch.
    nested_dir = (src / "catalogs" / "pair_exclusion").resolve()
    monkeypatch.setenv("CSPGEN_EXTERNAL_CATALOGS_DIR", f"  {src}  ")
    assert fetch_catalogs.default_dest_dir() == nested_dir
    assert _paths.resolve_pair_exclusion_catalog("annotated_n9.json") == n9_src.resolve()
    assert (
        _paths.resolve_pair_exclusion_catalog("annotated_n10.json")
        == nested_dir / "annotated_n10.json"
    )
    assert fetch_catalogs.fetch_catalogs(
        names=["annotated_n9.json"], verify_only=True
    ) == {"annotated_n9.json": "verified"}
    assert fetch_catalogs.fetch_catalogs(names=["annotated_n9.json"]) == {
        "annotated_n9.json": "cached"
    }


def test_whitespace_env_vars_treated_consistently_in_wheel_mode(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from cspgen import _paths

    fake_checkout = tmp_path / "site_packages_root"
    fake_checkout.mkdir()
    fake_bundled = fake_checkout / "cspgen" / "_bundled_data"
    fake_bundled.mkdir(parents=True)
    cwd_dir = tmp_path / "work"
    cwd_dir.mkdir()

    monkeypatch.setattr(_paths, "_CHECKOUT_ROOT", fake_checkout)
    monkeypatch.setattr(_paths, "_BUNDLED_DATA_ROOT", fake_bundled)
    monkeypatch.chdir(cwd_dir)
    monkeypatch.setenv("CSPGEN_DATA_DIR", "   ")
    monkeypatch.setenv("CSPGEN_EXTERNAL_CATALOGS_DIR", "   ")

    assert _paths.data_root() == fake_bundled
    assert fetch_catalogs.default_dest_dir() == cwd_dir / "catalogs" / "pair_exclusion"

    custom = tmp_path / "custom_data"
    custom.mkdir()
    monkeypatch.setenv("CSPGEN_DATA_DIR", f"  {custom}  ")
    assert _paths.data_root() == custom.resolve()
    assert fetch_catalogs.default_dest_dir() == custom.resolve() / "catalogs" / "pair_exclusion"


@pytest.mark.parametrize(
    "exc",
    [
        "url_error",
        "http_error",
        "timeout_error",
        "incomplete_read",
        "connection_reset",
    ],
)
def test_fetch_catalogs_offline_errors_emit_actionable_hint(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    exc: str,
) -> None:
    import http.client
    import urllib.error

    dest = tmp_path / "dest"

    def _fail_download(url: str, tmp_file: Path, timeout: float) -> None:
        del timeout
        tmp_file.write_bytes(b"partial-download")
        assert tmp_file.is_file()
        if exc == "url_error":
            raise urllib.error.URLError("offline")
        if exc == "http_error":
            raise urllib.error.HTTPError(
                url,
                503,
                "Service Unavailable",
                hdrs=http.client.HTTPMessage(),
                fp=None,
            )
        if exc == "timeout_error":
            raise TimeoutError("timed out")
        if exc == "incomplete_read":
            raise http.client.IncompleteRead(b"partial-download", expected=128)
        raise ConnectionResetError("connection reset by peer")

    monkeypatch.setattr(fetch_catalogs, "_download_to_tmp", _fail_download)
    rc = fetch_catalogs.main(["--dest", str(dest), "annotated_n9.json"])
    assert rc == 1
    captured = capsys.readouterr()
    assert "--source-dir <path> [--dest <dir>]" in captured.err
    assert "CSPGEN_EXTERNAL_CATALOGS_DIR" in captured.err
    assert not (dest / "annotated_n9.json.tmp").exists()


def test_fetch_catalogs_non_network_value_error_omits_offline_hint(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = fetch_catalogs.main(["annotated_n99.json"])
    assert rc == 1
    captured = capsys.readouterr()
    assert "Unknown catalog name" in captured.err
    assert "--source-dir" not in captured.err
