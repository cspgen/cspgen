"""Tests for optional [llm] lazy imports and cspgen[llm] install hints."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]


def test_optional_llm_modules_import_and_hint_when_missing() -> None:
    script = r"""
import sys
from unittest.mock import MagicMock

class _BlockLLM:
    def find_spec(self, fullname, path, target=None):
        top = fullname.split(".", 1)[0]
        if top in ("litellm", "dotenv"):
            raise ModuleNotFoundError(f"blocked {fullname}")
        return None

for key in list(sys.modules):
    if key.split(".", 1)[0] in ("litellm", "dotenv"):
        del sys.modules[key]
sys.meta_path.insert(0, _BlockLLM())

from prose._optional_llm import load_dotenv_if_available
import prose.prose_to_spec as pts
import prose.certify_prose as cp
import scripts.macro_dag.certify_prose_dag as cpd
import scripts.eval.run_receiver_pilot as rrp
import scripts.doctor as doc

assert doc is not None
assert load_dotenv_if_available() is False
assert "litellm" not in sys.modules
assert "dotenv" not in sys.modules

def _assert_llm_hint(fn):
    try:
        fn()
    except ImportError as exc:
        msg = str(exc)
        assert "cspgen[llm]" in msg, f"missing cspgen[llm] hint: {msg}"
    else:
        raise AssertionError(f"expected ImportError from {fn}")

_assert_llm_hint(lambda: pts.extract("sample prose", "mock-model", theory_name="step_precedence"))
_assert_llm_hint(lambda: cp.adapt("sample prose", "mock-model", theory_name="step_precedence"))
_assert_llm_hint(lambda: cpd._extract_dag_units("sample prose", MagicMock(), [], "mock-model"))
_assert_llm_hint(lambda: cpd.adapt_macro_dag("sample prose", MagicMock(), [], "mock-model"))
_assert_llm_hint(lambda: rrp.call_receiver_model("sample prompt", "mock-model"))
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


def test_prose_to_spec_does_not_import_litellm_at_module_load() -> None:
    script = (
        "import sys\n"
        "import prose.prose_to_spec\n"
        "assert 'litellm' not in sys.modules\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
