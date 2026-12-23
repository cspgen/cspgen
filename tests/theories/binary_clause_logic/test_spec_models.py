import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from theories.binary_clause_logic.certifying_verifier import verify_candidate
from theories.binary_clause_logic.spec_models import (
    BinaryClauseLogicSpec,
    CertifiedBinaryClauseLogicSpec,
)

ROOT = Path(__file__).parent.parent.parent.parent

_BASE_AUTHORING = {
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

_CERTIFIED_BASE = {
    **_BASE_AUTHORING,
    "Model": {
        "north_gate_breached": False,
        "alarm_silent": True,
        "south_gate_breached": True,
    },
    "uniqueness_by": "generator_admission",
    "true_count": 2,
    "contradiction_var": None,
    "contradiction_scc": None,
    "unsat_reason": None,
    "sat_certificate": {
        "type": "truth_assignment",
        "assignment": {
            "north_gate_breached": False,
            "alarm_silent": True,
            "south_gate_breached": True,
        },
    },
    "unsat_certificate": None,
}

_CERTIFIED_UNSAT_BASE = {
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
        {"type": "assertion", "lit": {"var": "alarm_silent", "negated": True}},
    ],
    "Model": None,
    "uniqueness_by": None,
    "true_count": None,
    "contradiction_var": "alarm_silent",
    "contradiction_scc": ["alarm_silent", "¬alarm_silent"],
    "unsat_reason": "contradiction",
    "sat_certificate": None,
    "unsat_certificate": {
        "type": "contradiction",
        "var": "alarm_silent",
        "scc": ["alarm_silent", "¬alarm_silent"],
        "proof": "variable 'alarm_silent' and its negation are in the same SCC",
    },
}


# ---------------------------------------------------------------------------
# Authoring spec - accepts
# ---------------------------------------------------------------------------


def test_authoring_valid():
    BinaryClauseLogicSpec.model_validate(_BASE_AUTHORING)


def test_authoring_extra_fields_allowed():
    BinaryClauseLogicSpec.model_validate({**_BASE_AUTHORING, "extra_key": "some_value"})


# ---------------------------------------------------------------------------
# Authoring spec - rejects
# ---------------------------------------------------------------------------


def test_authoring_rejects_duplicate_propositions():
    with pytest.raises(ValidationError, match="duplicates"):
        BinaryClauseLogicSpec.model_validate(
            {
                **_BASE_AUTHORING,
                "propositions": ["alarm_silent", "alarm_silent", "south_gate_breached"],
            }
        )


def test_authoring_rejects_clause_unknown_variable():
    with pytest.raises(ValidationError, match="not in propositions"):
        BinaryClauseLogicSpec.model_validate(
            {
                **_BASE_AUTHORING,
                "clauses": [
                    {"type": "assertion", "lit": {"var": "unknown_var", "negated": False}}
                ],
            }
        )


def test_authoring_rejects_disjunction_one_literal():
    with pytest.raises(ValidationError, match="exactly 2"):
        BinaryClauseLogicSpec.model_validate(
            {
                **_BASE_AUTHORING,
                "clauses": [
                    {
                        "type": "disjunction",
                        "literals": [{"var": "north_gate_breached", "negated": False}],
                    }
                ],
            }
        )


def test_authoring_rejects_invalid_clause_type():
    with pytest.raises(ValidationError, match="invalid type"):
        BinaryClauseLogicSpec.model_validate(
            {
                **_BASE_AUTHORING,
                "clauses": [{"type": "conjunction", "literals": []}],
            }
        )


# ---------------------------------------------------------------------------
# Certified spec - smoke test and valid instances
# ---------------------------------------------------------------------------


def test_certified_base_validates():
    CertifiedBinaryClauseLogicSpec.model_validate(_CERTIFIED_BASE)


def test_certified_sat_valid():
    CertifiedBinaryClauseLogicSpec.model_validate(_CERTIFIED_BASE)


def test_certified_unsat_valid():
    CertifiedBinaryClauseLogicSpec.model_validate(_CERTIFIED_UNSAT_BASE)


# ---------------------------------------------------------------------------
# Certified spec - extra fields rejected
# ---------------------------------------------------------------------------


def test_certified_rejects_extra_fields():
    with pytest.raises(ValidationError, match="extra_forbidden"):
        CertifiedBinaryClauseLogicSpec.model_validate(
            {**_CERTIFIED_BASE, "spurious_field": "unexpected"}
        )


# ---------------------------------------------------------------------------
# Certified spec - SAT branch forgeries
# ---------------------------------------------------------------------------


def test_certified_sat_rejects_model_key_mismatch():
    bad_model = {**_CERTIFIED_BASE["Model"], "extra_prop": True}
    with pytest.raises(ValidationError, match="Model keys must match propositions"):
        CertifiedBinaryClauseLogicSpec.model_validate({**_CERTIFIED_BASE, "Model": bad_model})


def test_certified_sat_rejects_missing_sat_certificate():
    with pytest.raises(ValidationError, match="sat_certificate must not be None"):
        CertifiedBinaryClauseLogicSpec.model_validate(
            {**_CERTIFIED_BASE, "sat_certificate": None}
        )


def test_certified_sat_rejects_contradiction_var_present():
    with pytest.raises(ValidationError, match="contradiction_var must be None"):
        CertifiedBinaryClauseLogicSpec.model_validate(
            {**_CERTIFIED_BASE, "contradiction_var": "alarm_silent"}
        )


def test_true_count_validation_sat():
    # Valid: true_count matches sum of Model values (2 True entries)
    CertifiedBinaryClauseLogicSpec.model_validate(_CERTIFIED_BASE)

    # Wrong true_count (off by 1) must fail
    with pytest.raises(ValidationError, match="true_count"):
        CertifiedBinaryClauseLogicSpec.model_validate({**_CERTIFIED_BASE, "true_count": 1})

    # Bool true_count must be rejected at schema boundary (bool is a subclass of int)
    with pytest.raises(ValidationError):
        CertifiedBinaryClauseLogicSpec.model_validate({**_CERTIFIED_BASE, "true_count": True})


# ---------------------------------------------------------------------------
# Certified spec - UNSAT branch forgeries
# ---------------------------------------------------------------------------


def test_certified_unsat_rejects_missing_contradiction_var():
    with pytest.raises(ValidationError, match="contradiction_var must not be None"):
        CertifiedBinaryClauseLogicSpec.model_validate(
            {**_CERTIFIED_UNSAT_BASE, "contradiction_var": None}
        )


def test_certified_unsat_rejects_contradiction_var_not_in_propositions():
    with pytest.raises(ValidationError, match="not in propositions"):
        CertifiedBinaryClauseLogicSpec.model_validate(
            {**_CERTIFIED_UNSAT_BASE, "contradiction_var": "ghost_var"}
        )


def test_certified_unsat_rejects_scc_missing_negated_literal():
    with pytest.raises(ValidationError, match="contradiction_scc must contain"):
        CertifiedBinaryClauseLogicSpec.model_validate(
            {
                **_CERTIFIED_UNSAT_BASE,
                "contradiction_scc": ["alarm_silent"],
            }
        )


# ---------------------------------------------------------------------------
# Catalog parametrization
# ---------------------------------------------------------------------------

_SPECS_DIR = ROOT / "specs" / "binary_clause_logic"
_spec_files = sorted(_SPECS_DIR.glob("*.json")) if _SPECS_DIR.exists() else []


def test_catalog_specs_discovery():
    if not _SPECS_DIR.exists() or not _spec_files:
        pytest.skip("specs/binary_clause_logic/ not yet built")
    assert len(_spec_files) > 0, "specs/binary_clause_logic/ exists but contains no JSON files"


@pytest.mark.parametrize("path", _spec_files, ids=lambda p: p.name)
def test_catalog_spec_validates(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    CertifiedBinaryClauseLogicSpec.model_validate(data)


_CANONICAL_CATALOG_PATH = ROOT / "catalogs" / "binary_clause_logic" / "canonical.json"
_CANONICAL_STRIP_KEYS = ("name", "n", "unsat_twin", "solver_agreement")


def test_canonical_catalog_entries_validate_and_verify():
    entries = json.loads(_CANONICAL_CATALOG_PATH.read_text(encoding="utf-8"))
    assert len(entries) > 0
    for entry in entries:
        stripped = {k: v for k, v in entry.items() if k not in _CANONICAL_STRIP_KEYS}
        CertifiedBinaryClauseLogicSpec.model_validate(stripped)
        ok, reason = verify_candidate(stripped)
        assert ok is True, f"{entry.get('name')}: verify_candidate failed: {reason}"
