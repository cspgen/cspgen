"""
Validates that synthesizer output and catalog entries conform to
CriticalPathSchedulingSpec / CertifiedCriticalPathSchedulingSpec, and that
authoring and certified invariants are enforced on malformed inputs.
"""
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from theories.critical_path_scheduling.spec_models import (
    CertifiedCriticalPathSchedulingSpec,
    CriticalPathSchedulingSemantics,
    CriticalPathSchedulingSpec,
    SatCertificate,
    UnsatCertificate,
)

ROOT = Path(__file__).parent.parent.parent.parent
_GENERATED = ROOT / "generated" / "critical_path_scheduling"
_CATALOG = ROOT / "catalogs" / "critical_path_scheduling" / "canonical.json"

_AUTHORING = {
    "theory": "critical_path_scheduling",
    "entities": ["A", "B", "C"],
    "dependencies": [["A", "B"], ["B", "C"]],
    "durations": {"A": 3, "B": 4, "C": 2},
    "deadline": 9,
}

_CERTIFIED_BASE = {
    "theory": "critical_path_scheduling",
    "entities": ["A", "B", "C"],
    "dependencies": [["A", "B"], ["B", "C"]],
    "durations": {"A": 3, "B": 4, "C": 2},
    "deadline": 9,
    "critical_path_length": 9,
    "critical_path": ["A", "B", "C"],
    "Order": ["A", "B", "C"],
    "sat_certificate": {
        "type": "schedule",
        "schedule": {"A": 0, "B": 3, "C": 7},
        "makespan": 9,
    },
    "unsat_certificate": None,
    "sat": True,
    "twin_path": None,
}

_CERTIFIED_UNSAT_BASE = {
    "theory": "critical_path_scheduling",
    "entities": ["A", "B", "C"],
    "dependencies": [["A", "B"], ["B", "C"]],
    "durations": {"A": 3, "B": 4, "C": 2},
    "deadline": 8,
    "critical_path_length": 9,
    "critical_path": ["A", "B", "C"],
    "Order": None,
    "sat_certificate": None,
    "unsat_certificate": {
        "type": "deadline_exceeded",
        "critical_path": ["A", "B", "C"],
        "critical_path_duration": 9,
        "proof": "critical path duration 9 exceeds deadline 8 -- no valid schedule exists",
    },
    "sat": False,
    "twin_path": None,
}


# ---------------------------------------------------------------------------
# Authoring spec - accepts
# ---------------------------------------------------------------------------

def test_authoring_spec_chain():
    CriticalPathSchedulingSpec.model_validate(_AUTHORING)


def test_authoring_spec_no_deps():
    CriticalPathSchedulingSpec.model_validate(
        {**_AUTHORING, "dependencies": [], "durations": {"A": 1, "B": 2, "C": 3}}
    )


def test_authoring_spec_single_entity():
    CriticalPathSchedulingSpec.model_validate(
        {"theory": "critical_path_scheduling", "entities": ["V"],
         "dependencies": [], "durations": {"V": 5}, "deadline": 5}
    )


def test_authoring_spec_extra_fields_allowed():
    CriticalPathSchedulingSpec.model_validate(
        {**_AUTHORING, "target_n": 3, "target_critical_path_min": 5}
    )


# ---------------------------------------------------------------------------
# Authoring spec - rejects
# ---------------------------------------------------------------------------

def test_authoring_rejects_duplicate_entity():
    with pytest.raises(ValidationError, match="duplicates"):
        CriticalPathSchedulingSpec.model_validate(
            {**_AUTHORING, "entities": ["A", "A", "C"],
             "durations": {"A": 1, "C": 2}}
        )


def test_authoring_rejects_ghost_dep():
    with pytest.raises(ValidationError, match="not in entities"):
        CriticalPathSchedulingSpec.model_validate(
            {**_AUTHORING, "dependencies": [["A", "X"]]}
        )


def test_authoring_rejects_self_loop():
    with pytest.raises(ValidationError, match="cannot link a step to itself"):
        CriticalPathSchedulingSpec.model_validate(
            {**_AUTHORING, "dependencies": [["A", "A"]]}
        )


def test_authoring_rejects_malformed_dep():
    with pytest.raises(ValidationError, match="2-element"):
        CriticalPathSchedulingSpec.model_validate(
            {**_AUTHORING, "dependencies": [["A"]]}
        )


def test_authoring_rejects_missing_duration():
    with pytest.raises(ValidationError, match="missing"):
        CriticalPathSchedulingSpec.model_validate(
            {**_AUTHORING, "durations": {"A": 3, "B": 4}}
        )


def test_authoring_rejects_extra_duration_key():
    with pytest.raises(ValidationError, match="extra"):
        CriticalPathSchedulingSpec.model_validate(
            {**_AUTHORING, "durations": {"A": 3, "B": 4, "C": 2, "X": 1}}
        )


def test_authoring_rejects_zero_duration():
    with pytest.raises(ValidationError, match=">= 1"):
        CriticalPathSchedulingSpec.model_validate(
            {**_AUTHORING, "durations": {"A": 3, "B": 0, "C": 2}}
        )


def test_authoring_rejects_deadline_zero():
    with pytest.raises(ValidationError, match="greater than or equal to 1"):
        CriticalPathSchedulingSpec.model_validate(
            {**_AUTHORING, "deadline": 0}
        )


# ---------------------------------------------------------------------------
# Synthesizer output files
# ---------------------------------------------------------------------------

_generated_files = sorted(_GENERATED.glob("*.json")) if _GENERATED.exists() else []


def test_synthesizer_output_is_non_empty():
    if not _GENERATED.exists():
        pytest.skip("generated/ directory not yet built")
    assert len(_generated_files) > 0, "generated/ directory exists but contains no JSON files"


@pytest.mark.parametrize("path", _generated_files, ids=lambda p: p.name)
def test_synthesizer_output(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    CertifiedCriticalPathSchedulingSpec.model_validate(data)


# ---------------------------------------------------------------------------
# Catalog entries
# ---------------------------------------------------------------------------

_catalog_entries = json.loads(_CATALOG.read_text(encoding="utf-8")) if _CATALOG.exists() else []


def test_catalog_entries_is_non_empty():
    if not _CATALOG.exists():
        pytest.skip("canonical.json not yet built")
    assert len(_catalog_entries) > 0, "canonical.json catalog must not be empty"


@pytest.mark.parametrize(
    "entry", _catalog_entries, ids=[e["name"] for e in _catalog_entries]
)
def test_catalog_entry(entry):
    CertifiedCriticalPathSchedulingSpec.model_validate(entry)


# ---------------------------------------------------------------------------
# Certified spec - rejects
# ---------------------------------------------------------------------------

def test_certified_rejects_ordering_violates_dependency():
    with pytest.raises(ValidationError, match="violates dependency"):
        CertifiedCriticalPathSchedulingSpec.model_validate(
            {
                "theory": "critical_path_scheduling",
                "entities": ["A", "B"],
                "dependencies": [["A", "B"]],
                "durations": {"A": 3, "B": 4},
                "deadline": 7,
                "critical_path_length": 7,
                "critical_path": ["A", "B"],
                "Order": ["B", "A"],
                "sat_certificate": {
                    "type": "schedule",
                    "schedule": {"A": 0, "B": 3},
                    "makespan": 7,
                },
                "unsat_certificate": None,
                "sat": True,
            }
        )


def test_certified_rejects_critical_path_length_mismatch():
    # critical_path durations sum to 9 but critical_path_length says 10
    with pytest.raises(ValidationError, match="critical_path_length"):
        CertifiedCriticalPathSchedulingSpec.model_validate(
            {**_CERTIFIED_BASE, "critical_path_length": 10}
        )


def test_certified_rejects_deadline_below_critical_path_length():
    # deadline=8 < critical_path_length=9 - not a SAT spec
    with pytest.raises(ValidationError, match="deadline"):
        CertifiedCriticalPathSchedulingSpec.model_validate(
            {**_CERTIFIED_BASE, "deadline": 8}
        )


def test_certified_rejects_critical_path_ghost_vertex():
    with pytest.raises(ValidationError, match="not in entities"):
        CertifiedCriticalPathSchedulingSpec.model_validate(
            {**_CERTIFIED_BASE, "critical_path": ["A", "B", "X"]}
        )


def test_certified_rejects_n_mismatch():
    with pytest.raises(ValidationError, match="'n'"):
        CertifiedCriticalPathSchedulingSpec.model_validate(
            {**_CERTIFIED_BASE, "n": 99}
        )


def test_certified_rejects_extra_field():
    with pytest.raises(ValidationError, match="extra_forbidden"):
        CertifiedCriticalPathSchedulingSpec.model_validate(
            {**_CERTIFIED_BASE, "unknown_field": "x"}
        )


def test_certified_rejects_duplicate_vertex_in_critical_path():
    with pytest.raises(ValidationError, match="duplicate vertices"):
        CertifiedCriticalPathSchedulingSpec.model_validate(
            {**_CERTIFIED_BASE, "critical_path": ["A", "B", "A"]}
        )


def test_certified_rejects_ghost_edge_in_critical_path():
    # A->C is not a declared dependency edge (only A->B and B->C exist)
    with pytest.raises(ValidationError, match="is not a declared dependency edge"):
        CertifiedCriticalPathSchedulingSpec.model_validate(
            {**_CERTIFIED_BASE, "critical_path": ["A", "C"]}
        )


def test_certified_rejects_schedule_with_slack():
    # B has no predecessors; CPM earliest start = 0, but schedule delays it to 2
    spec = {
        "theory": "critical_path_scheduling",
        "entities": ["A", "B"],
        "durations": {"A": 5, "B": 1},
        "dependencies": [],
        "deadline": 5,
        "critical_path_length": 5,
        "critical_path": ["A"],
        "Order": ["A", "B"],
        "sat_certificate": {
            "type": "schedule",
            "schedule": {"A": 0, "B": 2},
            "makespan": 5,
        },
        "unsat_certificate": None,
        "sat": True,
    }
    with pytest.raises(ValidationError, match="CPM forward-pass"):
        CertifiedCriticalPathSchedulingSpec.model_validate(spec)


def test_certified_rejects_makespan_mismatch():
    tampered = {**_CERTIFIED_BASE["sat_certificate"], "makespan": 99}
    with pytest.raises(ValidationError, match="sat_certificate.makespan"):
        CertifiedCriticalPathSchedulingSpec.model_validate(
            {**_CERTIFIED_BASE, "sat_certificate": tampered}
        )


def test_certified_rejects_solvable_twin():
    # unsat_twin.deadline must be < critical_path_length=9; deadline=9 is invalid.
    # Check 6b fires first: critical_path_duration (9) <= twin_deadline (9) -> cannot prove infeasibility.
    twin = {
        "theory": "critical_path_scheduling",
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "B"], ["B", "C"]],
        "durations": {"A": 3, "B": 4, "C": 2},
        "deadline": 9,
    }
    with pytest.raises(ValidationError, match="must be < critical_path_length"):
        CertifiedCriticalPathSchedulingSpec.model_validate(
            {**_CERTIFIED_BASE, "unsat_twin": twin}
        )


def test_twin_validation_is_order_invariant():
    # Twin comparison is set-based; reversed entity and dependency order must validate
    twin = {
        "theory": "critical_path_scheduling",
        "entities": ["C", "A", "B"],
        "dependencies": [["B", "C"], ["A", "B"]],
        "durations": {"A": 3, "B": 4, "C": 2},
        "deadline": 8,
    }
    CertifiedCriticalPathSchedulingSpec.model_validate(
        {**_CERTIFIED_BASE, "unsat_twin": twin}
    )


# ---------------------------------------------------------------------------
# UnsatCertificate - rejects
# ---------------------------------------------------------------------------

def test_unsat_certificate_rejects_empty_critical_path():
    with pytest.raises(ValidationError, match="at least 1"):
        UnsatCertificate.model_validate(
            {"type": "deadline_exceeded", "critical_path": [],
             "critical_path_duration": 5, "proof": "proof"}
        )


def test_unsat_certificate_rejects_zero_critical_path_duration():
    with pytest.raises(ValidationError, match="greater than or equal to 1"):
        UnsatCertificate.model_validate(
            {"type": "deadline_exceeded", "critical_path": ["A"],
             "critical_path_duration": 0, "proof": "proof"}
        )


# ---------------------------------------------------------------------------
# Certified spec modality - single-trace contract
# ---------------------------------------------------------------------------

def test_certified_unsat_valid():
    CertifiedCriticalPathSchedulingSpec.model_validate(_CERTIFIED_UNSAT_BASE)


def test_certified_rejects_both_certificates_none():
    with pytest.raises(ValidationError):
        CertifiedCriticalPathSchedulingSpec.model_validate(
            {**_CERTIFIED_BASE, "sat_certificate": None}
        )


def test_certified_rejects_both_certificates_set():
    unsat_cert = {
        "type": "deadline_exceeded",
        "critical_path": ["A", "B", "C"],
        "critical_path_duration": 9,
        "proof": "critical path duration 9 exceeds deadline 8",
    }
    with pytest.raises(ValidationError):
        CertifiedCriticalPathSchedulingSpec.model_validate(
            {**_CERTIFIED_BASE, "unsat_certificate": unsat_cert}
        )


def test_certified_rejects_sat_flag_mismatch():
    with pytest.raises(ValidationError):
        CertifiedCriticalPathSchedulingSpec.model_validate(
            {**_CERTIFIED_BASE, "sat": False}
        )
    with pytest.raises(ValidationError):
        CertifiedCriticalPathSchedulingSpec.model_validate(
            {**_CERTIFIED_UNSAT_BASE, "sat": True}
        )


def test_certified_rejects_bool_coercion_on_sat_flag():
    with pytest.raises(ValidationError):
        CertifiedCriticalPathSchedulingSpec.model_validate(
            {**_CERTIFIED_BASE, "sat": 1}
        )
    with pytest.raises(ValidationError):
        CertifiedCriticalPathSchedulingSpec.model_validate(
            {**_CERTIFIED_UNSAT_BASE, "sat": 0}
        )


def test_certified_unsat_rejects_feasible_deadline():
    with pytest.raises(ValidationError, match="deadline"):
        CertifiedCriticalPathSchedulingSpec.model_validate(
            {**_CERTIFIED_UNSAT_BASE, "deadline": 9}
        )


def test_submodels_reject_extra_fields():
    with pytest.raises(ValidationError, match="extra_forbidden"):
        SatCertificate.model_validate({**_CERTIFIED_BASE["sat_certificate"], "rogue": 1})
    with pytest.raises(ValidationError, match="extra_forbidden"):
        UnsatCertificate.model_validate({**_CERTIFIED_UNSAT_BASE["unsat_certificate"], "rogue": 1})


# ---------------------------------------------------------------------------
# Explicit semantics (CriticalPathSchedulingSemantics)
# ---------------------------------------------------------------------------

def test_semantics_defaults_when_absent_and_matches_explicit():
    legacy = CriticalPathSchedulingSpec.model_validate(_AUTHORING)
    assert legacy.semantics.dependency_direction == "finish_to_start"
    assert legacy.semantics.deadline_inclusive is True
    assert legacy.semantics.unlimited_parallelism is True

    explicit = CriticalPathSchedulingSpec.model_validate({
        **_AUTHORING,
        "semantics": {
            "dependency_direction": "finish_to_start",
            "deadline_inclusive": True,
            "unlimited_parallelism": True,
        },
    })
    assert explicit.semantics == legacy.semantics

    cert_legacy = CertifiedCriticalPathSchedulingSpec.model_validate(_CERTIFIED_BASE)
    assert cert_legacy.semantics == explicit.semantics


@pytest.mark.parametrize(
    "bad_sem",
    [
        {"dependency_direction": "start_to_start"},
        {"dependency_direction": 1},
        {"deadline_inclusive": False},
        {"deadline_inclusive": 1},
        {"unlimited_parallelism": False},
        {"unlimited_parallelism": "yes"},
        {"unknown_rule": True},
    ],
)
def test_semantics_rejects_contradictory_or_non_canonical_values(bad_sem):
    with pytest.raises(ValidationError):
        CriticalPathSchedulingSpec.model_validate({**_AUTHORING, "semantics": bad_sem})
    with pytest.raises(ValidationError):
        CertifiedCriticalPathSchedulingSpec.model_validate({**_CERTIFIED_BASE, "semantics": bad_sem})
    with pytest.raises(ValidationError):
        CriticalPathSchedulingSemantics.model_validate(bad_sem)
