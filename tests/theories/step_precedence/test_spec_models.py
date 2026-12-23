"""
Validates that synthesizer output and catalog entries conform to
StepPrecedenceSpec / CertifiedStepPrecedenceSpec, and that authoring
invariants are enforced on malformed inputs.
"""
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from theories.step_precedence.spec_models import (
    CertifiedStepPrecedenceSpec,
    StepPrecedenceSemantics,
    StepPrecedenceSpec,
    StepPrecedenceUnitResult,
    UnsatCertificate,
)

ROOT = Path(__file__).parent.parent.parent.parent
_GENERATED = ROOT / "generated" / "step_precedence"
_CATALOG = ROOT / "catalogs" / "step_precedence" / "canonical.json"

_LINEAR_CHAIN = {
    "theory": "step_precedence",
    "entities": ["plant_seed", "harvest_grain", "grind_flour"],
    "dependencies": [["plant_seed", "harvest_grain"], ["harvest_grain", "grind_flour"]],
}

_CERTIFIED_BASE = {
    "theory": "step_precedence",
    "entities": ["A", "B", "C"],
    "dependencies": [["A", "B"], ["B", "C"]],
    "N_ord": 1,
    "Order": ["A", "B", "C"],
    "longest_path_hops": 2,
    "sat_certificate": "SAT",
    "unsat_certificate": None,
    "sat": True,
    "twin_path": None,
}

_CERTIFIED_UNSAT_BASE = {
    "theory": "step_precedence",
    "entities": ["A", "B"],
    "dependencies": [["A", "B"], ["B", "A"]],
    "N_ord": None,
    "Order": None,
    "longest_path_hops": None,
    "sat_certificate": None,
    "unsat_certificate": {
        "type": "cycle",
        "cycle": [["A", "B"], ["B", "A"]],
        "proof": "directed cycle A->B->A",
    },
    "sat": False,
    "twin_path": None,
}


# ---------------------------------------------------------------------------
# Authoring spec - accepts
# ---------------------------------------------------------------------------

def test_authoring_spec_chain():
    StepPrecedenceSpec.model_validate(_LINEAR_CHAIN)


def test_authoring_spec_no_deps():
    StepPrecedenceSpec.model_validate(
        {"theory": "step_precedence", "entities": ["A", "B", "C"], "dependencies": []}
    )


def test_authoring_spec_extra_fields_allowed():
    StepPrecedenceSpec.model_validate(
        {**_LINEAR_CHAIN, "target_n": 3, "target_N_ord": 1}
    )


# ---------------------------------------------------------------------------
# Authoring spec - rejects
# ---------------------------------------------------------------------------

def test_authoring_spec_rejects_duplicate_entity():
    with pytest.raises(ValidationError, match="duplicates"):
        StepPrecedenceSpec.model_validate(
            {"theory": "step_precedence", "entities": ["A", "A"], "dependencies": []}
        )


def test_authoring_spec_rejects_ghost_dep():
    with pytest.raises(ValidationError, match="not in entities"):
        StepPrecedenceSpec.model_validate(
            {"theory": "step_precedence", "entities": ["A", "B"], "dependencies": [["A", "X"]]}
        )


def test_authoring_spec_rejects_self_loop():
    with pytest.raises(ValidationError, match="cannot link a step to itself"):
        StepPrecedenceSpec.model_validate(
            {"theory": "step_precedence", "entities": ["A", "B"], "dependencies": [["A", "A"]]}
        )


def test_authoring_spec_rejects_malformed_dep():
    with pytest.raises(ValidationError, match="2-element list"):
        StepPrecedenceSpec.model_validate(
            {"theory": "step_precedence", "entities": ["A", "B", "C"], "dependencies": [["A"]]}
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
    CertifiedStepPrecedenceSpec.model_validate(data)


# ---------------------------------------------------------------------------
# Catalog entries - all entries are certified SAT+UNSAT pairs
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
    CertifiedStepPrecedenceSpec.model_validate(entry)


# ---------------------------------------------------------------------------
# Certified spec - rejects
# ---------------------------------------------------------------------------

def test_certified_rejects_ordering_violates_dependency():
    with pytest.raises(ValidationError, match="violates dependency"):
        CertifiedStepPrecedenceSpec.model_validate(
            {
                "theory": "step_precedence",
                "entities": ["A", "B"],
                "dependencies": [["A", "B"]],
                "N_ord": 1,
                "Order": ["B", "A"],
                "longest_path_hops": 1,
                "sat_certificate": "SAT",
                "unsat_certificate": None,
                "sat": True,
                "twin_path": None,
            }
        )


def test_certified_rejects_disjoint_cycle_edges():
    with pytest.raises(ValidationError, match="not continuous"):
        UnsatCertificate.model_validate(
            {"type": "cycle", "cycle": [["A", "B"], ["C", "D"]], "proof": "disjoint"}
        )


def test_certified_rejects_non_simple_cycle():
    # A->B->A->C->A is a closed walk but not simple (A appears twice)
    with pytest.raises(ValidationError, match="simple"):
        UnsatCertificate.model_validate(
            {"type": "cycle", "cycle": [["A", "B"], ["B", "A"], ["A", "C"], ["C", "A"]], "proof": "figure-8"}
        )


def test_certified_rejects_malformed_cycle_edge():
    with pytest.raises(ValidationError, match="2-element list"):
        UnsatCertificate.model_validate(
            {"type": "cycle", "cycle": [["A"], ["B", "C", "D"]], "proof": "malformed"}
        )


def test_certified_rejects_extra_field():
    with pytest.raises(ValidationError, match="extra_forbidden"):
        CertifiedStepPrecedenceSpec.model_validate({**_CERTIFIED_BASE, "unknown_field": "x"})


# ---------------------------------------------------------------------------
# R7 [boundary-validation] - bool/int subclass trap on N_ord and n
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad_val", [True, False])
def test_certified_rejects_bool_n_ord(bad_val):
    with pytest.raises(ValidationError, match=r"N_ord must be an integer, not bool"):
        CertifiedStepPrecedenceSpec.model_validate({**_CERTIFIED_BASE, "N_ord": bad_val})


def test_certified_rejects_bool_n_metadata():
    two_entity_base = {
        **_CERTIFIED_BASE,
        "entities": ["A", "B"],
        "dependencies": [["A", "B"]],
        "Order": ["A", "B"],
        "longest_path_hops": 1,
    }
    with pytest.raises(ValidationError, match=r"metadata 'n' must be an integer, not bool"):
        CertifiedStepPrecedenceSpec.model_validate({**two_entity_base, "n": True})


def test_certified_n_ord_type_dispatch_fallback():
    # Directly verifies the else: raise backstop in _check_certified_invariants.
    # 3.14 is rejected by Pydantic's union parser at field ingress, so the only
    # way to reach the else branch is to bypass field validation via object.__setattr__.
    spec = CertifiedStepPrecedenceSpec.model_validate(_CERTIFIED_BASE)
    object.__setattr__(spec, "N_ord", 3.14)
    with pytest.raises(ValueError, match=r"N_ord must be an int or '>10000'"):
        spec._check_certified_invariants()  # type: ignore[operator]


# ---------------------------------------------------------------------------
# Certified spec modality - single-trace contract
# ---------------------------------------------------------------------------

def test_certified_unsat_valid():
    CertifiedStepPrecedenceSpec.model_validate(_CERTIFIED_UNSAT_BASE)


def test_certified_rejects_both_certificates_none():
    with pytest.raises(ValidationError):
        CertifiedStepPrecedenceSpec.model_validate(
            {**_CERTIFIED_BASE, "sat_certificate": None}
        )


def test_certified_rejects_both_certificates_set():
    unsat_cert = {
        "type": "cycle",
        "cycle": [["A", "B"], ["B", "A"]],
        "proof": "directed cycle",
    }
    with pytest.raises(ValidationError):
        CertifiedStepPrecedenceSpec.model_validate(
            {
                **_CERTIFIED_BASE,
                "dependencies": [["A", "B"], ["B", "A"]],
                "unsat_certificate": unsat_cert,
            }
        )


def test_certified_rejects_sat_flag_mismatch():
    with pytest.raises(ValidationError):
        CertifiedStepPrecedenceSpec.model_validate(
            {**_CERTIFIED_BASE, "sat": False}
        )
    with pytest.raises(ValidationError):
        CertifiedStepPrecedenceSpec.model_validate(
            {**_CERTIFIED_UNSAT_BASE, "sat": True}
        )


# ---------------------------------------------------------------------------
# StrictBool / StrictInt & extra="forbid" hardening
# ---------------------------------------------------------------------------


def test_unsat_certificate_rejects_extra_field():
    with pytest.raises(ValidationError, match="extra_forbidden"):
        UnsatCertificate.model_validate({
            "type": "cycle",
            "cycle": [["A", "B"], ["B", "A"]],
            "proof": "cycle",
            "extra": 1,
        })


def test_certified_rejects_non_bool_sat_and_bool_longest_path_hops():
    with pytest.raises(ValidationError):
        CertifiedStepPrecedenceSpec.model_validate({**_CERTIFIED_BASE, "sat": 1})
    with pytest.raises(ValidationError):
        CertifiedStepPrecedenceSpec.model_validate(
            {**_CERTIFIED_BASE, "longest_path_hops": True}
        )


def test_unit_result_valid_sat_and_unsat():
    sat_res = StepPrecedenceUnitResult.model_validate({
        "is_dag": True,
        "N_ord": 1,
        "Order": ["A", "B", "C"],
        "longest_path_hops": 2,
        "sat_certificate": "SAT",
        "unsat_certificate": None,
    })
    assert sat_res.is_dag is True

    capped_res = StepPrecedenceUnitResult.model_validate({
        "is_dag": True,
        "N_ord": ">10000",
        "Order": ["A", "B", "C"],
        "longest_path_hops": 0,
        "sat_certificate": "SAT",
        "unsat_certificate": None,
    })
    assert capped_res.N_ord == ">10000"

    unsat_res = StepPrecedenceUnitResult.model_validate({
        "is_dag": False,
        "N_ord": None,
        "Order": None,
        "longest_path_hops": None,
        "sat_certificate": None,
        "unsat_certificate": {
            "type": "cycle",
            "cycle": [["A", "B"], ["B", "A"]],
            "proof": "cycle",
        },
    })
    assert unsat_res.is_dag is False


def test_unit_result_rejects_bool_traps_and_extra():
    base = {
        "is_dag": True,
        "N_ord": 1,
        "Order": ["A", "B"],
        "longest_path_hops": 1,
        "sat_certificate": "SAT",
        "unsat_certificate": None,
    }
    with pytest.raises(ValidationError, match="extra_forbidden"):
        StepPrecedenceUnitResult.model_validate({**base, "extra": 1})
    with pytest.raises(ValidationError):
        StepPrecedenceUnitResult.model_validate({**base, "is_dag": 1})
    with pytest.raises(ValidationError, match="not bool"):
        StepPrecedenceUnitResult.model_validate({**base, "N_ord": True})
    with pytest.raises(ValidationError):
        StepPrecedenceUnitResult.model_validate({**base, "longest_path_hops": True})


# ---------------------------------------------------------------------------
# Explicit semantic disambiguation (StepPrecedenceSemantics)
# ---------------------------------------------------------------------------


def test_semantics_defaults_and_backwards_compatibility():
    legacy = StepPrecedenceSpec.model_validate(_LINEAR_CHAIN)
    assert legacy.semantics.dependency_direction == "prerequisite_before_dependent"
    assert legacy.semantics.strict_total_order is True

    explicit = StepPrecedenceSpec.model_validate({
        **_LINEAR_CHAIN,
        "semantics": {
            "dependency_direction": "prerequisite_before_dependent",
            "strict_total_order": True,
        },
    })
    assert explicit.semantics == legacy.semantics

    cert_legacy = CertifiedStepPrecedenceSpec.model_validate(_CERTIFIED_BASE)
    assert cert_legacy.semantics == legacy.semantics


@pytest.mark.parametrize(
    "bad_sem",
    [
        {"dependency_direction": "dependent_before_prerequisite"},
        {"dependency_direction": 123},
        {"strict_total_order": False},
        {"strict_total_order": 1},
        {"strict_total_order": "true"},
        {"unknown_flag": True},
        "canonical",
    ],
)
def test_semantics_rejects_contradictory_and_unknown_values(bad_sem):
    with pytest.raises(ValidationError):
        StepPrecedenceSemantics.model_validate(bad_sem)
    with pytest.raises(ValidationError):
        StepPrecedenceSpec.model_validate({**_LINEAR_CHAIN, "semantics": bad_sem})
    with pytest.raises(ValidationError):
        CertifiedStepPrecedenceSpec.model_validate({**_CERTIFIED_BASE, "semantics": bad_sem})
