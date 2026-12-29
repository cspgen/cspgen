"""Tests for tools/fetch_catalogs.py and external catalog error messaging."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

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
        "ssl_error",
    ],
)
def test_fetch_catalogs_offline_errors_emit_actionable_hint(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    exc: str,
) -> None:
    import http.client
    import ssl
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
        if exc == "ssl_error":
            raise ssl.SSLError("TLS unexpected EOF while reading")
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


def test_fetch_catalogs_json_success_fetched_cached_force_and_verified(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    src = tmp_path / "src"
    dest = tmp_path / "dest"
    payloads = _install_fake_manifest(monkeypatch, src)

    # 1. Fetch
    rc = fetch_catalogs.main(
        ["--source-dir", str(src), "--dest", str(dest), "--json"]
    )
    assert rc == 0
    cap = capsys.readouterr()
    assert cap.err == ""
    assert cap.out.isascii()
    data = json.loads(cap.out)
    assert data["ok"] is True
    assert data["dest"] == str(dest)
    assert data["source_dir"] == str(src)
    assert data["verify_only"] is False
    assert data["force"] is False
    assert data["datasets_repo"] == fetch_catalogs.DATASETS_REPO
    assert data["datasets_commit"] == fetch_catalogs.DATASETS_COMMIT
    for name, body in payloads.items():
        assert data["catalogs"][name] == {
            "status": "fetched",
            "path": str(dest / name),
            "sha256": _sha256_bytes(body),
        }

    # 2. Cached
    rc = fetch_catalogs.main(
        ["--source-dir", str(src), "--dest", str(dest), "--json"]
    )
    assert rc == 0
    cap = capsys.readouterr()
    assert cap.err == ""
    cached = json.loads(cap.out)
    assert cached["ok"] is True
    assert cached["catalogs"]["annotated_n9.json"]["status"] == "cached"
    assert cached["catalogs"]["annotated_n10.json"]["status"] == "cached"

    # 3. Force overwrite
    rc = fetch_catalogs.main(
        ["--source-dir", str(src), "--dest", str(dest), "--force", "--json"]
    )
    assert rc == 0
    cap = capsys.readouterr()
    assert cap.err == ""
    forced = json.loads(cap.out)
    assert forced["ok"] is True
    assert forced["force"] is True
    assert forced["catalogs"]["annotated_n9.json"]["status"] == "fetched"

    # 4. Verify-only
    rc = fetch_catalogs.main(
        ["--dest", str(dest), "--verify-only", "--json"]
    )
    assert rc == 0
    cap = capsys.readouterr()
    assert cap.err == ""
    verified = json.loads(cap.out)
    assert verified["ok"] is True
    assert verified["verify_only"] is True
    assert verified["source_dir"] is None
    assert verified["catalogs"]["annotated_n9.json"]["status"] == "verified"
    assert verified["catalogs"]["annotated_n10.json"]["status"] == "verified"


def test_fetch_catalogs_json_checksum_and_missing_errors(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    src = tmp_path / "src"
    dest = tmp_path / "dest"
    _install_fake_manifest(monkeypatch, src)

    # Missing file under --verify-only -> AUDIT_FAILED, retryable=False
    rc = fetch_catalogs.main(
        ["--dest", str(dest), "--verify-only", "annotated_n9.json", "--json"]
    )
    assert rc == 1
    cap = capsys.readouterr()
    assert cap.err == ""
    missing_env = json.loads(cap.out)
    assert missing_env["ok"] is False
    assert missing_env["error_code"] == "AUDIT_FAILED"
    assert missing_env["retryable"] is False
    assert "fetch-catalogs" in missing_env["message"]

    # Corrupt file under --source-dir -> AUDIT_FAILED, retryable=False, .tmp cleaned up
    corrupt_src = src / "catalogs" / "pair_exclusion" / "annotated_n9.json"
    corrupt_src.write_bytes(b"corrupt")
    rc = fetch_catalogs.main(
        ["--source-dir", str(src), "--dest", str(dest), "annotated_n9.json", "--json"]
    )
    assert rc == 1
    cap = capsys.readouterr()
    assert cap.err == ""
    mismatch_env = json.loads(cap.out)
    assert mismatch_env["ok"] is False
    assert mismatch_env["error_code"] == "AUDIT_FAILED"
    assert mismatch_env["retryable"] is False
    assert "SHA-256 mismatch" in mismatch_env["message"]
    assert not (dest / "annotated_n9.json.tmp").exists()

    # Missing file in --source-dir -> INVALID_ARGS, retryable=False
    rc = fetch_catalogs.main(
        ["--source-dir", str(tmp_path / "empty_src"), "--dest", str(dest), "annotated_n9.json", "--json"]
    )
    assert rc == 1
    cap = capsys.readouterr()
    assert cap.err == ""
    missing_src_env = json.loads(cap.out)
    assert missing_src_env["ok"] is False
    assert missing_src_env["error_code"] == "INVALID_ARGS"
    assert missing_src_env["retryable"] is False


@pytest.mark.parametrize(
    "exc",
    [
        "url_error",
        "http_error",
        "timeout_error",
        "incomplete_read",
        "connection_reset",
        "ssl_error",
    ],
)
def test_fetch_catalogs_json_network_errors_are_retryable_with_offline_hint(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    exc: str,
) -> None:
    import http.client
    import ssl
    import urllib.error

    dest = tmp_path / "dest"

    def _fail_download(url: str, tmp_file: Path, timeout: float) -> None:
        del timeout
        tmp_file.write_bytes(b"partial-download")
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
        if exc == "ssl_error":
            raise ssl.SSLError("TLS unexpected EOF while reading")
        raise ConnectionResetError("connection reset by peer")

    monkeypatch.setattr(fetch_catalogs, "_download_to_tmp", _fail_download)
    rc = fetch_catalogs.main(["--dest", str(dest), "annotated_n9.json", "--json"])
    assert rc == 1
    cap = capsys.readouterr()
    assert cap.err == ""
    assert cap.out.isascii()
    env = json.loads(cap.out)
    assert env["ok"] is False
    assert env["error_code"] == "AUDIT_FAILED"
    assert env["retryable"] is True
    assert "--source-dir <path> [--dest <dir>]" in env["hint"]
    assert "CSPGEN_EXTERNAL_CATALOGS_DIR" in env["hint"]
    assert not (dest / "annotated_n9.json.tmp").exists()


@pytest.mark.parametrize(
    "bad_timeout",
    [True, False, "10", float("nan"), float("inf"), float("-inf"), 0, 0.0, -1, -0.5],
)
def test_fetch_catalogs_rejects_invalid_timeout(bad_timeout: Any) -> None:
    with pytest.raises(ValueError, match="timeout"):
        fetch_catalogs.fetch_catalogs(timeout=bad_timeout)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"verify_only": 1}, "verify_only"),
        ({"verify_only": "true"}, "verify_only"),
        ({"force": 0}, "force"),
        ({"force": "false"}, "force"),
        ({"dest": "not-a-path"}, "dest"),
        ({"source_dir": "not-a-path"}, "source_dir"),
        ({"names": "annotated_n9.json"}, "names"),
        ({"names": b"annotated_n9.json"}, "names"),
        ({"names": bytearray(b"annotated_n9.json")}, "names"),
        ({"names": memoryview(b"annotated_n9.json")}, "names"),
        ({"names": bytearray()}, "names"),
        ({"names": memoryview(b"")}, "names"),
        ({"names": 123}, "names"),
        ({"names": [True]}, "Catalog name must be a str"),
        ({"names": [123]}, "Catalog name must be a str"),
        ({"names": [[]]}, "Catalog name must be a str"),
        ({"verify_only": True, "force": True}, "--verify-only cannot be combined with --force"),
        (
            {"verify_only": True, "source_dir": Path("some_source")},
            "--verify-only cannot be combined with --source-dir",
        ),
    ],
)
def test_fetch_catalogs_r7_boundary_validation(
    kwargs: dict[str, Any],
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        fetch_catalogs.fetch_catalogs(**kwargs)


def test_fetch_catalogs_deduplicates_duplicate_names(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    src = tmp_path / "src"
    dest = tmp_path / "dest"
    _install_fake_manifest(monkeypatch, src)
    res = fetch_catalogs.fetch_catalogs(
        dest=dest,
        names=["annotated_n9.json", "annotated_n9.json"],
        source_dir=src,
    )
    assert res == {"annotated_n9.json": "fetched"}


@pytest.mark.parametrize("bad_timeout", ["nan", "inf", "-inf", "0", "-5"])
def test_fetch_catalogs_cli_rejects_invalid_timeout_json_and_plain(
    bad_timeout: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc_json = fetch_catalogs.main([f"--timeout={bad_timeout}", "--json"])
    assert rc_json == 1
    cap_json = capsys.readouterr()
    assert cap_json.err == ""
    env = json.loads(cap_json.out)
    assert env["ok"] is False
    assert env["error_code"] == "INVALID_ARGS"
    assert env["retryable"] is False

    rc_plain = fetch_catalogs.main([f"--timeout={bad_timeout}"])
    assert rc_plain == 1
    cap_plain = capsys.readouterr()
    assert cap_plain.out == ""
    assert "timeout" in cap_plain.err


def test_fetch_catalogs_cli_spaced_negative_inf_json(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Spaced `--timeout -inf` fails in argparse (starts with '-'); --json must still emit pure JSON.
    rc = fetch_catalogs.main(["--timeout", "-inf", "--json"])
    assert rc == 1
    cap = capsys.readouterr()
    assert cap.err == ""
    env = json.loads(cap.out)
    assert env["ok"] is False
    assert env["error_code"] == "INVALID_ARGS"
    assert env["retryable"] is False


def test_fetch_catalogs_cli_unknown_flag_json(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = fetch_catalogs.main(["--not-a-real-flag", "--json"])
    assert rc == 1
    cap = capsys.readouterr()
    assert cap.err == ""
    env = json.loads(cap.out)
    assert env["ok"] is False
    assert env["error_code"] == "INVALID_ARGS"
    assert env["retryable"] is False


@pytest.mark.parametrize(
    ("extra_flags", "expected_msg"),
    [
        (["--verify-only", "--force"], "--force"),
        (["--verify-only", "--source-dir", "some_source"], "--source-dir"),
    ],
)
def test_fetch_catalogs_cli_rejects_incompatible_verify_only_flags(
    extra_flags: list[str],
    expected_msg: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc_json = fetch_catalogs.main([*extra_flags, "--json"])
    assert rc_json == 1
    cap_json = capsys.readouterr()
    assert cap_json.err == ""
    env = json.loads(cap_json.out)
    assert env["ok"] is False
    assert env["error_code"] == "INVALID_ARGS"
    assert env["retryable"] is False
    assert expected_msg in env["message"]

    rc_plain = fetch_catalogs.main(extra_flags)
    assert rc_plain == 1
    cap_plain = capsys.readouterr()
    assert cap_plain.out == ""
    assert expected_msg in cap_plain.err


def test_fetch_catalogs_double_dash_positional_json_stays_plain_mode(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = fetch_catalogs.main(["--", "--json"])
    assert rc == 1
    cap = capsys.readouterr()
    assert cap.out == ""
    assert "Unknown catalog name" in cap.err


def test_tools_fetch_catalogs_direct_module_backward_compat(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    help_proc = subprocess.run(
        [sys.executable, "-m", "tools.fetch_catalogs", "--help"],
        cwd=repo_root,
        capture_output=True,
        text=True,
    )
    assert help_proc.returncode == 0, help_proc.stderr
    assert "--json" in help_proc.stdout
    assert "--source-dir" in help_proc.stdout

    err_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.fetch_catalogs",
            "--verify-only",
            "--dest",
            str(tmp_path / "missing"),
            "--json",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
    )
    assert err_proc.returncode == 1
    assert err_proc.stderr == ""
    payload = json.loads(err_proc.stdout)
    assert payload["ok"] is False
    assert payload["error_code"] == "AUDIT_FAILED"

