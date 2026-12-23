"""Unit tests for theories/binary_clause_logic/certifying_verifier.py (Pattern 2)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from theories.binary_clause_logic.certifying_verifier import verify_candidate
from theories.binary_clause_logic.solver import BinaryClauseLogicTheory

_THEORY = BinaryClauseLogicTheory()
_ROOT = Path(__file__).resolve().parents[3]
_CATALOG_PATH = _ROOT / "catalogs" / "binary_clause_logic" / "canonical.json"


def _make_certified_sat() -> dict:
    spec = {
        "theory": "binary_clause_logic",
        "propositions": ["north_gate_breached", "alarm_silent", "south_gate_breached"],
        "clauses": [
            {
                "type": "disjunction",
                "literals": [
                    {"var": "north_gate_breached", "negated": False},
                    {"var": "south_gate_breached", "negated": False},
                ],
            },
            {
                "type": "implication",
                "ante": {"var": "north_gate_breached", "negated": False},
                "cons": {"var": "alarm_silent", "negated": True},
            },
            {"type": "assertion", "lit": {"var": "alarm_silent", "negated": False}},
        ],
    }
    res = _THEORY.solve(spec)
    assert res.sat is True
    return {**copy.deepcopy(spec), **copy.deepcopy(res.formal_record)}


def _make_certified_unsat() -> dict:
    spec = {
        "theory": "binary_clause_logic",
        "propositions": ["A", "B"],
        "clauses": [
            {
                "type": "implication",
                "ante": {"var": "A", "negated": False},
                "cons": {"var": "B", "negated": False},
            },
            {
                "type": "implication",
                "ante": {"var": "B", "negated": False},
                "cons": {"var": "A", "negated": True},
            },
            {"type": "assertion", "lit": {"var": "A", "negated": False}},
        ],
    }
    res = _THEORY.solve(spec)
    assert res.sat is False
    return {**copy.deepcopy(spec), **copy.deepcopy(res.formal_record)}


def test_accepts_valid_sat_and_unsat() -> None:
    sat_spec = _make_certified_sat()
    ok_sat, reason_sat = verify_candidate(sat_spec)
    assert ok_sat is True, reason_sat

    unsat_spec = _make_certified_unsat()
    ok_unsat, reason_unsat = verify_candidate(unsat_spec)
    assert ok_unsat is True, reason_unsat

    # Optional matching sat flag also accepted
    assert verify_candidate({**sat_spec, "sat": True}) == (True, "")
    assert verify_candidate({**unsat_spec, "sat": False}) == (True, "")


def test_accepts_catalog_entries() -> None:
    entries = json.loads(_CATALOG_PATH.read_text(encoding="utf-8"))
    assert len(entries) > 0
    for entry in entries:
        ok, reason = verify_candidate(entry)
        assert ok is True, f"{entry.get('name')}: {reason}"


def test_rejects_tampered_model() -> None:
    sat_spec = _make_certified_sat()

    # Unsatisfied clause
    bad_clause = copy.deepcopy(sat_spec)
    bad_clause["Model"]["alarm_silent"] = False
    bad_clause["true_count"] = 1
    bad_clause["sat_certificate"]["assignment"]["alarm_silent"] = False
    ok, _ = verify_candidate(bad_clause)
    assert ok is False

    # Wrong keys
    bad_keys = copy.deepcopy(sat_spec)
    bad_keys["Model"]["extra_prop"] = True
    ok, _ = verify_candidate(bad_keys)
    assert ok is False

    # Non-bool value in Model (int 1/0)
    bad_val = copy.deepcopy(sat_spec)
    bad_val["Model"]["alarm_silent"] = 1
    ok, _ = verify_candidate(bad_val)
    assert ok is False


@pytest.mark.parametrize("bad_tc", [0, 1, 99, True, False, None, "2"])
def test_rejects_tampered_true_count(bad_tc: object) -> None:
    sat_spec = _make_certified_sat()
    sat_spec["true_count"] = bad_tc
    ok, _ = verify_candidate(sat_spec)
    assert ok is False


def test_rejects_tampered_sat_certificate() -> None:
    sat_spec = _make_certified_sat()

    bad_type = copy.deepcopy(sat_spec)
    bad_type["sat_certificate"]["type"] = "wrong"
    assert verify_candidate(bad_type)[0] is False

    bad_assign = copy.deepcopy(sat_spec)
    bad_assign["sat_certificate"]["assignment"]["alarm_silent"] = False
    assert verify_candidate(bad_assign)[0] is False

    bad_int_assign = copy.deepcopy(sat_spec)
    bad_int_assign["sat_certificate"]["assignment"]["alarm_silent"] = 1
    assert verify_candidate(bad_int_assign)[0] is False

    missing_cert = copy.deepcopy(sat_spec)
    missing_cert["sat_certificate"] = None
    assert verify_candidate(missing_cert)[0] is False


def test_rejects_tampered_unsat_and_accepts_minimal_tc1_scc() -> None:
    unsat_spec = _make_certified_unsat()

    # Minimal 2-literal TC1 witness is accepted as subset of actual SCC
    minimal = copy.deepcopy(unsat_spec)
    minimal_scc = ["A", "\u00acA"]
    minimal["contradiction_scc"] = minimal_scc
    minimal["unsat_certificate"]["scc"] = minimal_scc
    ok, reason = verify_candidate(minimal)
    assert ok is True, reason

    # Forged literal outside true SCC (even if another proposition in spec)
    forged_spec = {
        "propositions": ["A", "B"],
        "clauses": [
            {"type": "assertion", "lit": {"var": "A", "negated": False}},
            {"type": "assertion", "lit": {"var": "A", "negated": True}},
            {"type": "assertion", "lit": {"var": "B", "negated": False}},
        ],
    }
    res = _THEORY.solve(forged_spec)
    cert_forged = {**forged_spec, **res.formal_record}
    cert_forged["contradiction_scc"] = ["A", "\u00acA", "B"]
    cert_forged["unsat_certificate"]["scc"] = ["A", "\u00acA", "B"]
    assert verify_candidate(cert_forged)[0] is False

    # contradiction_var not in contradiction SCC (e.g. "B" is forced, not contradictory)
    wrong_var = copy.deepcopy(cert_forged)
    wrong_var["contradiction_var"] = "B"
    wrong_var["contradiction_scc"] = ["B", "\u00acB"]
    wrong_var["unsat_certificate"]["var"] = "B"
    wrong_var["unsat_certificate"]["scc"] = ["B", "\u00acB"]
    assert verify_candidate(wrong_var)[0] is False

    # Missing negated literal in contradiction_scc
    missing_neg = copy.deepcopy(unsat_spec)
    missing_neg["contradiction_scc"] = ["A"]
    missing_neg["unsat_certificate"]["scc"] = ["A"]
    assert verify_candidate(missing_neg)[0] is False


def test_rejects_cross_modality_contamination_and_sat_flag_mismatch() -> None:
    sat_spec = _make_certified_sat()
    sat_contam_cases: list[tuple[str, Any]] = [
        ("contradiction_var", "alarm_silent"),
        ("contradiction_scc", ["alarm_silent", "\u00acalarm_silent"]),
        ("unsat_reason", "contradiction"),
        ("unsat_certificate", {"type": "contradiction", "var": "alarm_silent", "scc": []}),
    ]
    for field, val in sat_contam_cases:
        contam = copy.deepcopy(sat_spec)
        contam[field] = val
        assert verify_candidate(contam)[0] is False

    assert verify_candidate({**sat_spec, "sat": False})[0] is False

    unsat_spec = _make_certified_unsat()
    unsat_contam_cases: list[tuple[str, Any]] = [
        ("true_count", 0),
        ("uniqueness_by", "generator_admission"),
        ("sat_certificate", {"type": "truth_assignment", "assignment": {"A": True, "B": False}}),
    ]
    for field, val in unsat_contam_cases:
        contam = copy.deepcopy(unsat_spec)
        contam[field] = val
        assert verify_candidate(contam)[0] is False

    assert verify_candidate({**unsat_spec, "sat": True})[0] is False


@pytest.mark.parametrize(
    "bad_input",
    [
        None,
        "not_a_dict",
        42,
        [],
        {},
        {"propositions": ["A"]},
        {"clauses": [{"type": "assertion", "lit": {"var": "A", "negated": False}}]},
        {"propositions": [], "clauses": [{"type": "assertion", "lit": {"var": "A", "negated": False}}]},
        {"propositions": ["A"], "clauses": []},
        {"propositions": ["A", "A"], "clauses": [{"type": "assertion", "lit": {"var": "A", "negated": False}}]},
        {"propositions": ["\u00acA"], "clauses": [{"type": "assertion", "lit": {"var": "\u00acA", "negated": False}}]},
        {"propositions": ["A"], "clauses": [{"type": "assertion", "lit": {"var": "B", "negated": False}}]},
        {"propositions": ["A"], "clauses": [{"type": "assertion", "lit": {"var": "A", "negated": "no"}}]},
        {"propositions": [["A"]], "clauses": [{"type": "assertion", "lit": {"var": "A", "negated": False}}]},
        {"propositions": ["A"], "clauses": [{"type": "assertion", "lit": {"var": ["A"], "negated": False}}]},
        {"propositions": ["A"], "clauses": [{"type": "assertion", "lit": {"var": "A", "negated": False}}], "sat": "yes"},
    ],
)
def test_malformed_and_unhashable_inputs_never_raise(bad_input: object) -> None:
    ok, reason = verify_candidate(bad_input)  # type: ignore[arg-type]
    assert ok is False
    assert isinstance(reason, str) and len(reason) > 0
