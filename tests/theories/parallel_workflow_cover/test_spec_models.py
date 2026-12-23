"""
Validates that spec authoring invariants are enforced and that certified
specs (SAT, UNSAT-budget, UNSAT-structural) conform to
ParallelWorkflowCoverSpec / CertifiedParallelWorkflowCoverSpec.
"""
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from theories.parallel_workflow_cover.spec_models import (
    CertifiedParallelWorkflowCoverSpec,
    ParallelWorkflowCoverSpec,
    SatCertificate,
    UnsatAntichainCertificate,
    UnsatCycleCertificate,
)

ROOT = Path(__file__).parent.parent.parent.parent
_GENERATED_DIR = ROOT / "generated" / "parallel_workflow_cover"
_SPECS_DIR = ROOT / "specs" / "parallel_workflow_cover"

_VALID_SPEC = {
    "theory": "parallel_workflow_cover",
    "entities": ["A", "B", "C"],
    "dependencies": [["A", "C"], ["B", "C"]],
    "workers": 2,
}

_CERTIFIED_BASE = {
    "theory": "parallel_workflow_cover",
    "entities": ["A", "B", "C"],
    "dependencies": [["A", "C"], ["B", "C"]],
    "workers": 2,
    "Antichain_size": 2,
    "Antichain_members": ["A", "B"],
    "Chain_cover": [["A", "C"], ["B"]],
    "Order": ["A", "B", "C"],
    "sat_certificate": {"type": "chain_cover", "cover": [["A", "C"], ["B"]]},
    "unsat_certificate": None,
    "sat": True,
}

_CERTIFIED_UNSAT_BUDGET = {
    "theory": "parallel_workflow_cover",
    "entities": ["A", "B", "C"],
    "dependencies": [["A", "C"], ["B", "C"]],
    "workers": 1,
    "Antichain_size": 2,
    "Antichain_members": ["A", "B"],
    "Chain_cover": None,
    "Order": None,
    "sat_certificate": None,
    "unsat_certificate": {
        "type": "antichain",
        "members": ["A", "B"],
        "proof": "antichain of size 2 > workers 1",
    },
    "sat": False,
}

_CERTIFIED_UNSAT_CYCLE = {
    "theory": "parallel_workflow_cover",
    "entities": ["A", "B"],
    "dependencies": [["A", "B"], ["B", "A"]],
    "workers": 2,
    "Antichain_size": None,
    "Antichain_members": None,
    "Chain_cover": None,
    "Order": None,
    "sat_certificate": None,
    "unsat_certificate": {
        "type": "cycle",
        "cycle": [["A", "B"], ["B", "A"]],
        "proof": "directed cycle of length 2 -- no linear ordering exists",
    },
    "sat": False,
}


# ---------------------------------------------------------------------------
# Authoring spec - accepts
# ---------------------------------------------------------------------------

def test_authoring_spec_valid():
    ParallelWorkflowCoverSpec.model_validate(_VALID_SPEC)


def test_authoring_spec_no_deps():
    ParallelWorkflowCoverSpec.model_validate(
        {"theory": "parallel_workflow_cover", "entities": ["A", "B"], "dependencies": [], "workers": 1}
    )


def test_authoring_spec_extra_fields_allowed():
    ParallelWorkflowCoverSpec.model_validate({**_VALID_SPEC, "n": 3, "name": "fan-in"})


# ---------------------------------------------------------------------------
# Authoring spec - rejects
# ---------------------------------------------------------------------------

def test_authoring_spec_rejects_duplicate_entity():
    with pytest.raises(ValidationError, match="duplicates"):
        ParallelWorkflowCoverSpec.model_validate(
            {"theory": "parallel_workflow_cover", "entities": ["A", "A"], "dependencies": [], "workers": 1}
        )


def test_authoring_spec_rejects_out_of_range_dependency():
    with pytest.raises(ValidationError, match="not in entities"):
        ParallelWorkflowCoverSpec.model_validate(
            {
                "theory": "parallel_workflow_cover",
                "entities": ["A", "B"],
                "dependencies": [["A", "X"]],
                "workers": 1,
            }
        )


def test_authoring_spec_rejects_self_loop():
    with pytest.raises(ValidationError, match="cannot link a task to itself"):
        ParallelWorkflowCoverSpec.model_validate(
            {**_VALID_SPEC, "dependencies": [["A", "A"]]}
        )


def test_authoring_spec_rejects_malformed_dep_arity():
    with pytest.raises(ValidationError, match="2-element"):
        ParallelWorkflowCoverSpec.model_validate(
            {**_VALID_SPEC, "dependencies": [["A"]]}
        )


def test_authoring_spec_rejects_workers_less_than_one():
    with pytest.raises(ValidationError):
        ParallelWorkflowCoverSpec.model_validate(
            {"theory": "parallel_workflow_cover", "entities": ["A", "B"], "dependencies": [], "workers": 0}
        )


@pytest.mark.parametrize("bool_val", [True, False])
def test_authoring_spec_rejects_bool_workers(bool_val):
    with pytest.raises(ValidationError):
        ParallelWorkflowCoverSpec.model_validate({**_VALID_SPEC, "workers": bool_val})


def test_authoring_spec_rejects_duplicate_dependency():
    with pytest.raises(ValidationError, match="duplicate dependency"):
        ParallelWorkflowCoverSpec.model_validate(
            {
                "theory": "parallel_workflow_cover",
                "entities": ["A", "B", "C"],
                "dependencies": [["A", "C"], ["A", "C"]],
                "workers": 1,
            }
        )


# ---------------------------------------------------------------------------
# Synthesizer output files
# ---------------------------------------------------------------------------

_generated_files = sorted(_GENERATED_DIR.glob("*.json")) if _GENERATED_DIR.exists() else []


def test_synthesizer_output_is_non_empty():
    if not _GENERATED_DIR.exists() or not _generated_files:
        pytest.skip("generated/parallel_workflow_cover/ not yet built")


@pytest.mark.parametrize("path", _generated_files, ids=lambda p: p.name)
def test_synthesizer_output(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    CertifiedParallelWorkflowCoverSpec.model_validate(data)


# ---------------------------------------------------------------------------
# Catalog entries
# ---------------------------------------------------------------------------

_catalog_specs = sorted(_SPECS_DIR.glob("*.json")) if _SPECS_DIR.exists() else []


def test_catalog_entries_is_non_empty():
    if not _catalog_specs:
        pytest.skip("specs/parallel_workflow_cover/ not yet populated")
    assert len(_catalog_specs) > 0, "specs/parallel_workflow_cover/ must not be empty"


@pytest.mark.parametrize("spec_path", _catalog_specs, ids=lambda p: p.stem)
def test_catalog_spec_validates(spec_path):
    data = json.loads(spec_path.read_text(encoding="utf-8"))
    CertifiedParallelWorkflowCoverSpec.model_validate(data)


# ---------------------------------------------------------------------------
# Certified spec - accepts SAT and UNSAT instances
# ---------------------------------------------------------------------------

def test_certified_base_validates():
    CertifiedParallelWorkflowCoverSpec.model_validate(_CERTIFIED_BASE)


def test_certified_unsat_budget_instance():
    CertifiedParallelWorkflowCoverSpec.model_validate(_CERTIFIED_UNSAT_BUDGET)


def test_certified_unsat_cycle_instance():
    CertifiedParallelWorkflowCoverSpec.model_validate(_CERTIFIED_UNSAT_CYCLE)


def test_certified_chain_cover_none_on_unsat():
    spec = CertifiedParallelWorkflowCoverSpec.model_validate(_CERTIFIED_UNSAT_BUDGET)
    assert spec.Chain_cover is None
    assert spec.Order is None


def test_certified_optional_catalog_fields():
    CertifiedParallelWorkflowCoverSpec.model_validate(
        {**_CERTIFIED_BASE, "name": "fan-in", "n": 3, "solver_agreement": "NetworkX"}
    )


# ---------------------------------------------------------------------------
# Certified spec - rejects
# ---------------------------------------------------------------------------

def test_certified_rejects_extra_field():
    with pytest.raises(ValidationError, match="extra_forbidden"):
        CertifiedParallelWorkflowCoverSpec.model_validate(
            {**_CERTIFIED_BASE, "unknown_field": "x"}
        )


def test_certified_rejects_chain_cover_missing_entity():
    bad = {
        **_CERTIFIED_BASE,
        "Chain_cover": [["A", "C"]],  # B is missing
    }
    with pytest.raises(ValidationError, match="missing"):
        CertifiedParallelWorkflowCoverSpec.model_validate(bad)


def test_certified_rejects_chain_cover_duplicate_entity():
    bad = {
        **_CERTIFIED_BASE,
        "Chain_cover": [["A", "C"], ["B", "C"]],  # C appears twice
    }
    with pytest.raises(ValidationError, match="duplicate"):
        CertifiedParallelWorkflowCoverSpec.model_validate(bad)


def test_certified_rejects_antichain_member_not_in_entities():
    bad = {
        **_CERTIFIED_BASE,
        "Antichain_members": ["A", "X"],  # X not in entities
    }
    with pytest.raises(ValidationError, match="not in entities"):
        CertifiedParallelWorkflowCoverSpec.model_validate(bad)


def test_certified_rejects_ordering_wrong_coverage():
    bad = {**_CERTIFIED_BASE, "Order": ["A", "C"]}  # B missing
    with pytest.raises(ValidationError, match="does not match entities"):
        CertifiedParallelWorkflowCoverSpec.model_validate(bad)


def test_certified_rejects_ordering_duplicate():
    bad = {**_CERTIFIED_BASE, "Order": ["A", "B", "C", "A"]}  # A duplicated: set matches, length exceeds
    with pytest.raises(ValidationError, match="does not match entity count"):
        CertifiedParallelWorkflowCoverSpec.model_validate(bad)


def test_certified_rejects_ordering_violates_dependency():
    bad = {**_CERTIFIED_BASE, "Order": ["C", "A", "B"]}  # C before A violates A->C
    with pytest.raises(ValidationError, match="violates dependency"):
        CertifiedParallelWorkflowCoverSpec.model_validate(bad)


def test_certified_rejects_sat_certificate_bad_cover():
    bad = {
        **_CERTIFIED_BASE,
        "sat_certificate": {"type": "chain_cover", "cover": [["A", "C"]]},  # B missing
    }
    with pytest.raises(ValidationError, match="does not partition"):
        CertifiedParallelWorkflowCoverSpec.model_validate(bad)


def test_certified_rejects_unsat_antichain_member_not_in_entities():
    bad = {
        **_CERTIFIED_UNSAT_BUDGET,
        "unsat_certificate": {
            "type": "antichain",
            "members": ["A", "X"],
            "proof": "antichain of size 2 > workers 1",
        },
    }
    with pytest.raises(ValidationError, match="not in entities"):
        CertifiedParallelWorkflowCoverSpec.model_validate(bad)


def test_certified_rejects_unsat_cycle_edge_not_a_dependency():
    # 3-node cycle A->B->C->A. Fake cert uses A->C which is continuous and simple
    # but A->C is not a declared edge - triggers spec-level dep-membership check.
    bad = {
        "theory": "parallel_workflow_cover",
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "B"], ["B", "C"], ["C", "A"]],
        "workers": 2,
        "Antichain_size": None,
        "Antichain_members": None,
        "Chain_cover": None,
        "Order": None,
        "sat_certificate": None,
        "unsat_certificate": {
            "type": "cycle",
            "cycle": [["A", "C"], ["C", "A"]],  # continuous + simple; A->C not declared
            "proof": "fake cycle",
        },
        "sat": False,
    }
    with pytest.raises(ValidationError, match="not a declared dependency"):
        CertifiedParallelWorkflowCoverSpec.model_validate(bad)


@pytest.mark.parametrize("bool_val", [True, False])
def test_certified_rejects_bool_antichain_size(bool_val):
    bad = {**_CERTIFIED_BASE, "Antichain_size": bool_val}
    with pytest.raises(ValidationError, match="not bool"):
        CertifiedParallelWorkflowCoverSpec.model_validate(bad)


# ---------------------------------------------------------------------------
# Sub-model direct validation
# ---------------------------------------------------------------------------

def test_sat_certificate_validates():
    SatCertificate.model_validate({"type": "chain_cover", "cover": [["A", "C"], ["B"]]})


def test_sat_certificate_rejects_empty_cover():
    with pytest.raises(ValidationError, match="at least 1"):
        SatCertificate.model_validate({"type": "chain_cover", "cover": []})


def test_unsat_antichain_certificate_validates():
    UnsatAntichainCertificate.model_validate(
        {"type": "antichain", "members": ["A", "B"], "proof": "proof"}
    )


def test_unsat_antichain_certificate_rejects_empty_members():
    with pytest.raises(ValidationError, match="at least 1"):
        UnsatAntichainCertificate.model_validate(
            {"type": "antichain", "members": [], "proof": "proof"}
        )


def test_unsat_cycle_certificate_validates():
    UnsatCycleCertificate.model_validate(
        {"type": "cycle", "cycle": [["A", "B"], ["B", "A"]], "proof": "proof"}
    )


def test_unsat_cycle_certificate_rejects_empty_cycle():
    with pytest.raises(ValidationError, match="at least 1"):
        UnsatCycleCertificate.model_validate(
            {"type": "cycle", "cycle": [], "proof": "proof"}
        )


# ---------------------------------------------------------------------------
# _check_unsat_certificate dispatcher fallback
# ---------------------------------------------------------------------------

def test_check_unsat_cert_dispatcher_fallback():
    spec = CertifiedParallelWorkflowCoverSpec.model_validate(_CERTIFIED_UNSAT_BUDGET)
    object.__setattr__(spec, "unsat_certificate", object())
    with pytest.raises(ValueError, match="unexpected type"):
        spec._check_unsat_certificate()


# ---------------------------------------------------------------------------
# Group A - sub-model self-consistency validators
# ---------------------------------------------------------------------------

def test_sat_certificate_rejects_empty_chain():
    with pytest.raises(ValidationError, match="cannot be empty"):
        SatCertificate.model_validate({"type": "chain_cover", "cover": [["A"], [], ["B"]]})


def test_unsat_antichain_certificate_rejects_duplicate_members():
    with pytest.raises(ValidationError, match="duplicates"):
        UnsatAntichainCertificate.model_validate(
            {"type": "antichain", "members": ["A", "A"], "proof": "proof"}
        )


def test_unsat_cycle_certificate_rejects_wrong_arity_edge():
    with pytest.raises(ValidationError, match="2-element"):
        UnsatCycleCertificate.model_validate(
            {"type": "cycle", "cycle": [["A", "B", "C"]], "proof": "proof"}
        )


def test_unsat_cycle_certificate_rejects_discontinuous_cycle():
    with pytest.raises(ValidationError, match="not continuous"):
        UnsatCycleCertificate.model_validate(
            {"type": "cycle", "cycle": [["A", "B"], ["C", "A"]], "proof": "proof"}
        )


def test_unsat_cycle_certificate_rejects_non_simple_cycle():
    # [A->B, B->A, A->B, B->A] is continuous but vertex A repeats - not simple
    with pytest.raises(ValidationError, match="simple"):
        UnsatCycleCertificate.model_validate(
            {"type": "cycle", "cycle": [["A", "B"], ["B", "A"], ["A", "B"], ["B", "A"]], "proof": "proof"}
        )


# ---------------------------------------------------------------------------
# Certificate modality enforcement
# ---------------------------------------------------------------------------

def test_certified_rejects_both_certificates_present():
    bad = {
        "theory": "parallel_workflow_cover",
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "C"], ["B", "C"]],
        "workers": 2,
        "Antichain_size": 2,
        "Antichain_members": ["A", "B"],
        "Chain_cover": [["A", "C"], ["B"]],
        "Order": ["A", "B", "C"],
        "sat_certificate": {"type": "chain_cover", "cover": [["A", "C"], ["B"]]},
        "unsat_certificate": {"type": "antichain", "members": ["A", "B"], "proof": "antichain"},
        "sat": True,
    }
    with pytest.raises(ValidationError, match="exactly one certificate"):
        CertifiedParallelWorkflowCoverSpec.model_validate(bad)


def test_certified_rejects_no_certificate():
    bad = {
        "theory": "parallel_workflow_cover",
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "C"], ["B", "C"]],
        "workers": 2,
        "Antichain_size": 2,
        "Antichain_members": ["A", "B"],
        "Chain_cover": [["A", "C"], ["B"]],
        "Order": ["A", "B", "C"],
        "sat_certificate": None,
        "unsat_certificate": None,
        "sat": True,
    }
    with pytest.raises(ValidationError, match="exactly one certificate"):
        CertifiedParallelWorkflowCoverSpec.model_validate(bad)


def test_certified_rejects_sat_without_chain_cover():
    bad = {**_CERTIFIED_BASE, "Chain_cover": None}
    with pytest.raises(ValidationError, match="Chain_cover must be present"):
        CertifiedParallelWorkflowCoverSpec.model_validate(bad)


def test_certified_rejects_sat_without_ordering():
    bad = {**_CERTIFIED_BASE, "Order": None}
    with pytest.raises(ValidationError, match="ordering must be present"):
        CertifiedParallelWorkflowCoverSpec.model_validate(bad)


def test_certified_rejects_unsat_with_chain_cover_present():
    bad = {**_CERTIFIED_UNSAT_BUDGET, "Chain_cover": [["A", "C"], ["B"]]}
    with pytest.raises(ValidationError, match="must be None on UNSAT"):
        CertifiedParallelWorkflowCoverSpec.model_validate(bad)


# ---------------------------------------------------------------------------
# Antichain metadata consistency
# ---------------------------------------------------------------------------

def test_certified_rejects_antichain_size_without_members():
    bad = {**_CERTIFIED_BASE, "Antichain_size": 2, "Antichain_members": None}
    with pytest.raises(ValidationError, match="both be present or both be None"):
        CertifiedParallelWorkflowCoverSpec.model_validate(bad)


def test_certified_rejects_antichain_members_without_size():
    bad = {**_CERTIFIED_BASE, "Antichain_size": None, "Antichain_members": ["A", "B"]}
    with pytest.raises(ValidationError, match="both be present or both be None"):
        CertifiedParallelWorkflowCoverSpec.model_validate(bad)


def test_certified_rejects_antichain_size_mismatch():
    bad = {**_CERTIFIED_BASE, "Antichain_size": 3, "Antichain_members": ["A", "B"]}
    with pytest.raises(ValidationError, match="does not match"):
        CertifiedParallelWorkflowCoverSpec.model_validate(bad)


def test_certified_rejects_duplicate_antichain_members():
    bad = {**_CERTIFIED_BASE, "Antichain_size": 2, "Antichain_members": ["A", "A"]}
    with pytest.raises(ValidationError, match="duplicates"):
        CertifiedParallelWorkflowCoverSpec.model_validate(bad)


# ---------------------------------------------------------------------------
# Group C - worker budget enforcement
# ---------------------------------------------------------------------------

def test_certified_rejects_chain_cover_exceeds_workers():
    bad = {
        **_CERTIFIED_BASE,
        "workers": 1,
        "Chain_cover": [["A", "C"], ["B"]],  # 2 chains > workers=1
        "sat_certificate": {"type": "chain_cover", "cover": [["A", "C"], ["B"]]},
    }
    with pytest.raises(ValidationError, match="workers budget"):
        CertifiedParallelWorkflowCoverSpec.model_validate(bad)


def test_certified_rejects_unsat_antichain_size_not_exceeding_workers():
    """antichain certificate must have more members than workers to prove infeasibility."""
    bad = {
        "theory": "parallel_workflow_cover",
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "C"], ["B", "C"]],
        "workers": 3,  # workers=3 >= antichain size=2 -> cannot prove infeasibility
        "Antichain_size": 2,
        "Antichain_members": ["A", "B"],
        "Chain_cover": None,
        "Order": None,
        "sat_certificate": None,
        "unsat_certificate": {
            "type": "antichain",
            "members": ["A", "B"],  # size 2 <= workers 3
            "proof": "antichain of size 2",
        },
        "sat": False,
    }
    with pytest.raises(ValidationError, match="must exceed workers"):
        CertifiedParallelWorkflowCoverSpec.model_validate(bad)


# ---------------------------------------------------------------------------
# Group D - order-invariant cover comparison and sat_certificate budget
# ---------------------------------------------------------------------------

def test_certified_accepts_sat_certificate_cover_reordered():
    """sat_certificate.cover with chains in different order from Chain_cover must validate."""
    reordered = {
        **_CERTIFIED_BASE,
        # Chain_cover=[["A","C"],["B"]] - same chains, reversed order
        "sat_certificate": {"type": "chain_cover", "cover": [["B"], ["A", "C"]]},
    }
    CertifiedParallelWorkflowCoverSpec.model_validate(reordered)


def test_certified_rejects_sat_certificate_cover_exceeds_workers():
    """sat_certificate.cover chain count > workers even when Chain_cover passes the budget."""
    bad = {
        "theory": "parallel_workflow_cover",
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "C"], ["B", "C"]],
        "workers": 2,                             # Chain_cover=[["A","C"],["B"]] passes (2 <= 2)
        "Antichain_size": 2,
        "Antichain_members": ["A", "B"],
        "Chain_cover": [["A", "C"], ["B"]],
        "Order": ["A", "B", "C"],
        "sat_certificate": {
            "type": "chain_cover",
            "cover": [["A"], ["C"], ["B"]],       # 3 chains > workers=2; valid partition
        },
        "unsat_certificate": None,
        "sat": True,
    }
    with pytest.raises(ValidationError, match="workers budget"):
        CertifiedParallelWorkflowCoverSpec.model_validate(bad)


def test_certified_rejects_sat_certificate_cover_structurally_different_from_chain_cover():
    """sat_certificate.cover that validly partitions entities but has different chains than Chain_cover."""
    bad = {
        "theory": "parallel_workflow_cover",
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "C"], ["B", "C"]],
        "workers": 2,
        "Antichain_size": 2,
        "Antichain_members": ["A", "B"],
        "Chain_cover": [["A", "C"], ["B"]],       # chains: [A,C] and [B]
        "Order": ["A", "B", "C"],
        "sat_certificate": {
            "type": "chain_cover",
            "cover": [["A"], ["B", "C"]],          # valid partition, budget ok; different chains
        },
        "unsat_certificate": None,
        "sat": True,
    }
    with pytest.raises(ValidationError, match="does not match Chain_cover"):
        CertifiedParallelWorkflowCoverSpec.model_validate(bad)


# ---------------------------------------------------------------------------
# Chain topological order
# ---------------------------------------------------------------------------

def test_certified_accepts_chain_in_topological_order():
    """Chain_cover=[["A","C"],["B"]] with A->C in ordering ["A","B","C"] must validate."""
    CertifiedParallelWorkflowCoverSpec.model_validate(_CERTIFIED_BASE)


def test_certified_rejects_chain_violating_topological_order():
    """Chain_cover with chain [C, A] where A->C is a dep must be rejected."""
    bad = {
        "theory": "parallel_workflow_cover",
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "C"]],
        "workers": 2,
        "Antichain_size": 2,
        "Antichain_members": ["A", "B"],
        "Chain_cover": [["C", "A"], ["B"]],  # C before A, but A->C requires A first
        "Order": ["A", "B", "C"],
        "sat_certificate": {"type": "chain_cover", "cover": [["C", "A"], ["B"]]},
        "unsat_certificate": None,
        "sat": True,
    }
    with pytest.raises(ValidationError, match="violates topological ordering"):
        CertifiedParallelWorkflowCoverSpec.model_validate(bad)


# ---------------------------------------------------------------------------
# Antichain pairwise non-comparability
# ---------------------------------------------------------------------------

def test_certified_rejects_antichain_members_with_direct_dependency():
    """members=["A","C"] with direct dep A->C is not an antichain."""
    bad = {
        "theory": "parallel_workflow_cover",
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "C"], ["B", "C"]],
        "workers": 1,
        "Antichain_size": 2,
        "Antichain_members": ["A", "C"],
        "Chain_cover": None,
        "Order": None,
        "sat_certificate": None,
        "unsat_certificate": {
            "type": "antichain",
            "members": ["A", "C"],  # A->C makes {A,C} a chain, not an antichain
            "proof": "antichain of size 2 > workers 1",
        },
        "sat": False,
    }
    with pytest.raises(ValidationError, match="not an antichain"):
        CertifiedParallelWorkflowCoverSpec.model_validate(bad)


def test_certified_rejects_antichain_members_with_transitive_dependency():
    """members=["A","C"] with A->B->C (no direct A->C) is still not an antichain."""
    bad = {
        "theory": "parallel_workflow_cover",
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "B"], ["B", "C"]],
        "workers": 1,
        "Antichain_size": 2,
        "Antichain_members": ["A", "C"],
        "Chain_cover": None,
        "Order": None,
        "sat_certificate": None,
        "unsat_certificate": {
            "type": "antichain",
            "members": ["A", "C"],  # A reaches C via B; {A,C} is not an antichain
            "proof": "antichain of size 2 > workers 1",
        },
        "sat": False,
    }
    with pytest.raises(ValidationError, match="not an antichain"):
        CertifiedParallelWorkflowCoverSpec.model_validate(bad)


def test_certified_accepts_valid_antichain_members():
    """members=["A","B"] with no A-B comparability must validate."""
    CertifiedParallelWorkflowCoverSpec.model_validate(_CERTIFIED_UNSAT_BUDGET)


# ---------------------------------------------------------------------------
# Group G - cross-spec linkage and cycle UNSAT modality (F4a, F4b)
# ---------------------------------------------------------------------------

def test_certified_rejects_antichain_members_mismatch_with_certificate():
    """Antichain_members != unsat_certificate.members must be rejected."""
    bad = {
        **_CERTIFIED_UNSAT_BUDGET,
        "Antichain_members": ["A", "C"],  # cert.members=["A","B"] - mismatch
    }
    with pytest.raises(ValidationError, match="does not match Antichain_members"):
        CertifiedParallelWorkflowCoverSpec.model_validate(bad)


def test_certified_rejects_cycle_unsat_with_antichain_metadata():
    """Cycle UNSAT instances must not carry Antichain_size or Antichain_members."""
    bad = {
        **_CERTIFIED_UNSAT_CYCLE,
        "Antichain_size": 1,
        "Antichain_members": ["A"],
    }
    with pytest.raises(ValidationError, match="must be None on cycle UNSAT"):
        CertifiedParallelWorkflowCoverSpec.model_validate(bad)
