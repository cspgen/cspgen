"""Tests for cspgen._paths resolution and module-based CLI dispatch."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from cspgen import _paths
from cspgen.__main__ import _DISPATCH


def test_dispatch_entries_are_importable_modules() -> None:
    for name, module_name in _DISPATCH.items():
        if module_name is None:
            assert name == "synthesize"
            continue
        assert isinstance(module_name, str)
        spec = importlib.util.find_spec(module_name)
        assert spec is not None, f"Dispatch target for {name!r} not importable: {module_name!r}"


def test_paths_checkout_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CSPGEN_DATA_DIR", raising=False)
    assert _paths.is_repo_checkout() is True
    assert _paths.data_root() == _paths._CHECKOUT_ROOT
    assert _paths.output_root() == _paths._CHECKOUT_ROOT
    assert (_paths.prompts_dir() / "step_precedence" / "vocab" / "xenoforge.json").is_file()


def test_paths_data_dir_env_override(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    custom = tmp_path / "data"
    custom.mkdir()
    monkeypatch.setenv("CSPGEN_DATA_DIR", str(custom))
    assert _paths.data_root() == custom.resolve()

    sample = custom / "configs" / "demo.json"
    sample.parent.mkdir(parents=True)
    sample.write_text("{}", encoding="utf-8")
    assert _paths.resolve_data_file("configs/demo.json") == sample.resolve()


def test_paths_bundled_wheel_mode(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    fake_checkout = tmp_path / "site_packages_root"
    fake_checkout.mkdir()
    fake_bundled = fake_checkout / "cspgen" / "_bundled_data"
    fake_skel = fake_bundled / "configs" / "macro_dag" / "skel.json"
    fake_skel.parent.mkdir(parents=True)
    fake_skel.write_text("{}", encoding="utf-8")

    cwd_dir = tmp_path / "work"
    cwd_dir.mkdir()
    monkeypatch.delenv("CSPGEN_DATA_DIR", raising=False)
    monkeypatch.setattr(_paths, "_CHECKOUT_ROOT", fake_checkout)
    monkeypatch.setattr(_paths, "_BUNDLED_DATA_ROOT", fake_bundled)
    monkeypatch.chdir(cwd_dir)

    assert _paths.is_repo_checkout() is False
    assert _paths.data_root() == fake_bundled
    assert _paths.output_root() == cwd_dir
    assert _paths.resolve_data_file("configs/macro_dag/skel.json") == fake_skel


def test_manifest_in_covers_bundled_data_dirs_and_excludes_external_catalogs() -> None:
    import ast

    repo_root = Path(__file__).resolve().parents[2]
    setup_ast = ast.parse((repo_root / "setup.py").read_text(encoding="utf-8"))
    data_dirs: tuple[str, ...] = ()
    external_relpaths: set[str] = set()
    for node in setup_ast.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            name = node.targets[0].id
            if name == "_DATA_DIRS":
                data_dirs = ast.literal_eval(node.value)
            elif (
                name == "_EXTERNAL_CATALOG_RELPATHS"
                and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name)
                and node.value.func.id == "frozenset"
            ):
                external_relpaths = ast.literal_eval(node.value.args[0])

    assert data_dirs
    assert external_relpaths
    lines = [
        line.strip()
        for line in (repo_root / "MANIFEST.in").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    for rel_dir in data_dirs:
        assert f"recursive-include {rel_dir} *.json" in lines
    catalogs_idx = lines.index("recursive-include catalogs *.json")
    for rel_path in external_relpaths:
        excl_line = f"exclude {rel_path}"
        assert excl_line in lines
        assert lines.index(excl_line) > catalogs_idx
    assert "prune cspgen/_bundled_data" in lines
