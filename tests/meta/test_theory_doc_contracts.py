"""
Contract test: theory doc port declarations must match solver method contracts.

For every docs/theories/*.md that contains a "Port naming (MacroDAG interface)"
block, asserts that:

  1. theory.required_fields() == in-ports declared in the block
  2. theory.out_port_keys()   == out-ports declared in the block

Theories without a solver are marked xfail. Theories without the port naming
block are not tested here -- they are pre-registry era docs that predate the
port contract convention.

Parsing rule: extract backtick-quoted names anchored on a following type-paren
(`name` (type)) and filter by casing invariant (uppercase-initial = out,
lowercase = in). Anchoring prevents false positives from inline alias notes
(e.g. `ordering` in "uses the key `ordering` internally"). Port bullets are
captured as blocks (DOTALL up to the next bullet or blank line) so wrapping
across lines does not drop trailing ports.
"""

import importlib.util
import re
from pathlib import Path

import pytest

from theories.base import load_theory

_THEORIES_DOC_DIR = Path(__file__).resolve().parents[2] / "docs" / "theories"

_PORT_NAMING_HEADER = re.compile(r'\*\*Port naming \(Macro-?DAG interface\)\.\*\*')
# Capture a port bullet as a block until the next bullet or blank line (handles wrapping).
_OUT_PORT_BLOCK  = re.compile(r'^- Out-ports \(UpperSnakeCase\):\s*(.*?)(?=\n- |\n\n|\Z)', re.DOTALL | re.MULTILINE)
_IN_PORT_BLOCK   = re.compile(r'^- In-ports \(snake_case\):\s*(.*?)(?=\n- |\n\n|\Z)',      re.DOTALL | re.MULTILINE)
# Anchor on type-paren to avoid matching inline alias notes like `ordering` in prose.
_PORT_DECLARATION = re.compile(r'`([A-Za-z][A-Za-z0-9_]*)`\s*\([A-Za-z]+')
_OUT_PORT_CASING  = re.compile(r'^[A-Z][A-Za-z0-9_]*$')
_IN_PORT_CASING   = re.compile(r'^[a-z][a-z0-9_]*$')


def _parse_port_names(block: str, casing_re: re.Pattern) -> frozenset:
    return frozenset(
        name for name in _PORT_DECLARATION.findall(block)
        if casing_re.match(name)
    )


def _parse_doc_ports(doc_path: Path) -> tuple[frozenset, frozenset]:
    text = doc_path.read_text(encoding="utf-8").replace('\r\n', '\n')
    out_match = _OUT_PORT_BLOCK.search(text)
    in_match  = _IN_PORT_BLOCK.search(text)
    if out_match is None:
        raise ValueError(f"{doc_path.name}: Out-ports block not found under Port naming header.")
    if in_match is None:
        raise ValueError(f"{doc_path.name}: In-ports block not found under Port naming header.")
    out_ports = _parse_port_names(out_match.group(1), _OUT_PORT_CASING)
    in_ports  = _parse_port_names(in_match.group(1),  _IN_PORT_CASING)
    return in_ports, out_ports


def _theories_with_port_naming() -> list[tuple[str, Path]]:
    results = []
    for doc_path in sorted(_THEORIES_DOC_DIR.glob("*.md")):
        if _PORT_NAMING_HEADER.search(doc_path.read_text(encoding="utf-8")):
            results.append((doc_path.stem, doc_path))
    return results


_PORT_NAMING_CASES = _theories_with_port_naming()
_CASE_IDS = [name for name, _ in _PORT_NAMING_CASES]


def test_discovery_non_empty() -> None:
    """Guard against silent test evasion: discovery must find at least one theory doc."""
    assert _PORT_NAMING_CASES, (
        f"No theory docs with port naming block found under {_THEORIES_DOC_DIR}. "
        "Check path resolution or documentation header formatting."
    )


@pytest.mark.parametrize("theory_name,doc_path", _PORT_NAMING_CASES, ids=_CASE_IDS)
def test_port_contracts(theory_name: str, doc_path: Path) -> None:
    """required_fields() and out_port_keys() must match the Port naming block in the theory doc."""
    try:
        spec_found = importlib.util.find_spec(f"theories.{theory_name}.solver")
    except ModuleNotFoundError:
        spec_found = None
    if spec_found is None:
        pytest.xfail(f"No solver implementation for {theory_name}")
    theory = load_theory(theory_name)

    doc_in_ports, doc_out_ports = _parse_doc_ports(doc_path)

    assert theory.required_fields() == doc_in_ports, (
        f"In-port mismatch for {theory_name}:\n"
        f"  required_fields(): {sorted(theory.required_fields(), key=str)}\n"
        f"  doc in-ports:      {sorted(doc_in_ports, key=str)}"
    )
    assert theory.out_port_keys() == doc_out_ports, (
        f"Out-port mismatch for {theory_name}:\n"
        f"  out_port_keys(): {sorted(theory.out_port_keys(), key=str)}\n"
        f"  doc out-ports:   {sorted(doc_out_ports, key=str)}"
    )


# --- Parser unit tests ---

def test_parse_doc_ports_crlf_immunity(tmp_path: Path) -> None:
    """R7 [boundary-validation]: CRLF line endings must not bleed trailing paragraphs into ports."""
    doc_content = (
        "**Port naming (MacroDAG interface).**\r\n"
        "- Out-ports (UpperSnakeCase): `Out_port` (int)\r\n"
        "- In-ports (snake_case): `in_port` (int)\r\n"
        "\r\n"
        "Subsequent section with `leaked_ident` (int) that must not appear in ports.\r\n"
    )
    test_file = tmp_path / "crlf_theory.md"
    test_file.write_bytes(doc_content.encode("utf-8"))

    in_ports, out_ports = _parse_doc_ports(test_file)
    assert out_ports == frozenset({"Out_port"}), f"CRLF bleed: unexpected out-ports {out_ports}"
    assert in_ports == frozenset({"in_port"}), f"CRLF bleed: unexpected in-ports {in_ports}"


def test_parse_doc_ports_raises_on_missing_out_ports_block(tmp_path: Path) -> None:
    """R10 [multistate-propagation]: Missing Out-ports bullet must raise ValueError, not return empty frozenset."""
    doc_content = (
        "**Port naming (MacroDAG interface).**\n"
        # Out-ports line deliberately omitted
        "- In-ports (snake_case): `in_port` (int)\n"
    )
    test_file = tmp_path / "missing_out_bullet.md"
    test_file.write_text(doc_content, encoding="utf-8")

    with pytest.raises(ValueError, match="Out-ports block not found"):
        _parse_doc_ports(test_file)


def test_parse_doc_ports_raises_on_missing_in_ports_block(tmp_path: Path) -> None:
    """R10 [multistate-propagation]: Missing In-ports bullet must raise ValueError, not return empty frozenset."""
    doc_content = (
        "**Port naming (MacroDAG interface).**\n"
        "- Out-ports (UpperSnakeCase): `Out_port` (int)\n"
        # In-ports line deliberately omitted
    )
    test_file = tmp_path / "missing_in_bullet.md"
    test_file.write_text(doc_content, encoding="utf-8")

    with pytest.raises(ValueError, match="In-ports block not found"):
        _parse_doc_ports(test_file)
