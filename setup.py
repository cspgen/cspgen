"""Minimal setuptools hook to bundle runtime JSON data into non-editable wheels."""

from __future__ import annotations

import shutil
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py

_REPO_ROOT = Path(__file__).resolve().parent
_DATA_DIRS = (
    "configs",
    "generated/macro_dag",
    "specs",
    "catalogs",
)
_EXTERNAL_CATALOG_RELPATHS = frozenset(
    {
        "catalogs/pair_exclusion/annotated_n9.json",
        "catalogs/pair_exclusion/annotated_n10.json",
    }
)


class _BuildPyWithBundledData(build_py):
    def run(self) -> None:
        super().run()
        if getattr(self, "editable_mode", False) or not self.build_lib:
            return
        build_lib_path = Path(self.build_lib).resolve()
        if build_lib_path == _REPO_ROOT:
            return
        dest_root = build_lib_path / "cspgen" / "_bundled_data"
        for rel_str in _EXTERNAL_CATALOG_RELPATHS:
            stale_file = dest_root / rel_str
            if stale_file.is_file():
                stale_file.unlink()
        for rel_dir in _DATA_DIRS:
            src_dir = _REPO_ROOT / rel_dir
            if not src_dir.is_dir():
                raise RuntimeError(
                    f"Missing required runtime data directory for packaging: {rel_dir}"
                )
            copied = 0
            for src_file in sorted(src_dir.rglob("*.json")):
                rel_file = src_file.relative_to(_REPO_ROOT)
                if rel_file.as_posix() in _EXTERNAL_CATALOG_RELPATHS:
                    continue
                dest_file = dest_root / rel_file
                dest_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_file, dest_file)
                copied += 1
            if copied == 0:
                raise RuntimeError(
                    f"No JSON data files found in required packaging directory: {rel_dir}"
                )


setup(cmdclass={"build_py": _BuildPyWithBundledData})
