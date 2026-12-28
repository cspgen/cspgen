"""
Validates that JSON examples in the docs and synthesizer outputs conform to
spec_models.PairExclusionSpec / CertifiedPuzzleSpec.

Three groups:
  - Canonical example specs (WGC, n=6)
  - All JSON files under generated/pair_exclusion/ (synthesizer output)
  - All annotated_n*.json catalog files: solvable entries (solvable_at_tau=True)
    validate as CertifiedPuzzleSpec; unsolvable-regime entries are skipped
    (they lack sat_certificate and are intentionally not CertifiedPuzzleSpec instances)
"""
import json
import os
import pathlib

import pytest
from pydantic import BaseModel, ValidationError

ROOT = pathlib.Path(__file__).parent.parent.parent.parent
GENERATED = ROOT / "generated" / "pair_exclusion"
CATALOG = ROOT / "catalogs" / "pair_exclusion"

from cspgen._paths import resolve_pair_exclusion_catalog
from theories.pair_exclusion.spec_models import (
    BFSFrontierOptimalityCertificate,
    CertifiedPuzzleSpec,
    ComputationalOptimalityCertificate,
    PairExclusionSemantics,
    PairExclusionSpec,
    PairExclusionUnitResult,
    PuzzleGrade,
    StructuralOptimalityCertificate,
    UnsatCertificate,
    WitnessStep,
)

# ---------------------------------------------------------------------------
# Canonical example specs
# ---------------------------------------------------------------------------

WGC = {
    "theory": "pair_exclusion",
    "objects": ["Farmer", "Wolf", "Goat", "Cabbage"],
    "escort": "Farmer",
    "start": {"Farmer": "L", "Wolf": "L", "Goat": "L", "Cabbage": "L"},
    "goal":  {"Farmer": "R", "Wolf": "R", "Goat": "R", "Cabbage": "R"},
    "predation": [["Wolf", "Goat"], ["Goat", "Cabbage"]],
    "capacity": 1,
}

N6 = {
    "theory": "pair_exclusion",
    "objects": ["E", "A", "B", "C", "D", "F", "G"],
    "escort": "E",
    "start": {"E": "L", "A": "L", "B": "L", "C": "L", "D": "L", "F": "L", "G": "L"},
    "goal":  {"E": "R", "A": "R", "B": "R", "C": "R", "D": "R", "F": "R", "G": "R"},
    "predation": [["A", "F"], ["B", "F"], ["C", "G"], ["D", "G"], ["F", "G"]],
    "capacity": 2,
}


def test_wgc_input_spec():
    PairExclusionSpec.model_validate(WGC)


def test_n6_input_spec():
    PairExclusionSpec.model_validate(N6)


# ---------------------------------------------------------------------------
# Authoring invariants: rejects
# ---------------------------------------------------------------------------

def test_authoring_rejects_duplicate_object():
    with pytest.raises(ValidationError, match="duplicates"):
        PairExclusionSpec.model_validate(
            {**WGC, "objects": ["Farmer", "Wolf", "Wolf", "Goat", "Cabbage"],
             "start": {"Farmer": "L", "Wolf": "L", "Goat": "L", "Cabbage": "L"},
             "goal":  {"Farmer": "R", "Wolf": "R", "Goat": "R", "Cabbage": "R"}}
        )


def test_authoring_rejects_escort_not_in_objects():
    with pytest.raises(ValidationError, match="must be in objects"):
        PairExclusionSpec.model_validate({**WGC, "escort": "Phantom"})


def test_authoring_rejects_start_key_mismatch():
    with pytest.raises(ValidationError, match="start keys"):
        PairExclusionSpec.model_validate({**WGC, "start": {"Farmer": "L"}})


def test_authoring_rejects_goal_key_mismatch():
    with pytest.raises(ValidationError, match="goal keys"):
        PairExclusionSpec.model_validate({**WGC, "goal": {"Farmer": "R"}})


def test_authoring_rejects_predation_ghost_object():
    with pytest.raises(ValidationError, match="non-existent"):
        PairExclusionSpec.model_validate(
            {**WGC, "predation": [["Wolf", "Ghost"]]}
        )


def test_authoring_rejects_escort_in_predation():
    with pytest.raises(ValidationError, match="must not include the escort"):
        PairExclusionSpec.model_validate(
            {**WGC, "predation": [["Farmer", "Wolf"]]}
        )


def test_authoring_spec_extra_fields_allowed():
    PairExclusionSpec.model_validate({**WGC, "target_tau": 2, "target_L_min": 7})


# ---------------------------------------------------------------------------
# Synthesizer output files
# ---------------------------------------------------------------------------

_generated_files = sorted(GENERATED.glob("*.json")) if GENERATED.exists() else []


def test_synthesizer_output_is_non_empty():
    if not GENERATED.exists():
        pytest.skip("generated/ directory not yet built")
    assert len(_generated_files) > 0, "generated/ directory exists but contains no JSON files"


@pytest.mark.parametrize("path", _generated_files, ids=lambda p: p.name)
def test_synthesizer_output(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    CertifiedPuzzleSpec.model_validate(data)


# ---------------------------------------------------------------------------
# Catalog entries -- solvable only
# ---------------------------------------------------------------------------
# Unsolvable-regime entries lack sat_certificate and are not CertifiedPuzzleSpec
# instances by design.  Only entries where solvable_at_tau=True are tested.

_BUNDLED_CATALOG_NAMES = tuple(f"annotated_n{n}.json" for n in range(4, 9))
_EXTERNAL_CATALOG_NAMES = ("annotated_n9.json", "annotated_n10.json")
_catalog_files = [CATALOG / name for name in _BUNDLED_CATALOG_NAMES]


def test_catalog_files_is_non_empty():
    if not CATALOG.exists():
        pytest.skip("catalogs/pair_exclusion/ directory not yet built")
    missing = [p.name for p in _catalog_files if not p.is_file()]
    assert not missing, f"catalogs/pair_exclusion/ missing bundled catalog(s): {missing}"


def _validate_catalog_solvable_entries(path: pathlib.Path) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    entries = data if isinstance(data, list) else [data]
    solvable = [e for e in entries if e.get("solvable_at_tau")]
    assert solvable, f"{path.name}: no solvable entries found -- nothing was validated"
    valid_keys = set(CertifiedPuzzleSpec.model_fields.keys())
    for entry in solvable:
        CertifiedPuzzleSpec.model_validate({k: v for k, v in entry.items() if k in valid_keys})


@pytest.mark.parametrize("path", _catalog_files, ids=lambda p: p.name)
def test_catalog_entry(path):
    _validate_catalog_solvable_entries(path)


@pytest.mark.catalog
@pytest.mark.parametrize("filename", _EXTERNAL_CATALOG_NAMES)
def test_external_catalog_entry(filename):
    path = resolve_pair_exclusion_catalog(filename)
    if not path.is_file():
        msg = (
            f"External catalog {filename} not fetched; "
            "run `python3 -m tools.fetch_catalogs`."
        )
        if os.environ.get("CSPGEN_REQUIRE_EXTERNAL_CATALOGS") == "1":
            raise AssertionError(msg)
        pytest.skip(msg)
    _validate_catalog_solvable_entries(path)


# ---------------------------------------------------------------------------
# Certified forgery
# ---------------------------------------------------------------------------
# Minimal valid 3-object certified spec used as a base for forgery attacks.
# 3 objects: E (escort), A, B.  Single predation pair [A,B].  capacity=1, tau=1.
# Witness: E takes A across (L->R), returns alone (R->L), takes B across (L->R).

_CERTIFIED_BASE = {
    "theory": "pair_exclusion",
    "objects": ["E", "A", "B"],
    "escort": "E",
    "start": {"E": "L", "A": "L", "B": "L"},
    "goal":  {"E": "R", "A": "R", "B": "R"},
    "predation": [["A", "B"]],
    "capacity": 1,
    "tau": 1,
    "L_min": 3,
    "N_paths": 2,
    "sat_certificate": "SAT",
    "witness": [
        {"step": 1, "cargo": ["A"], "dir": "L->R"},
        {"step": 2, "cargo": [],    "dir": "R->L"},
        {"step": 3, "cargo": ["B"], "dir": "L->R"},
    ],
    "puzzle_grade": {
        "tier": "A", "score": 50, "n_backtracking_steps": 0,
        "unique_solution": False, "rejection_reasons": [],
    },
    "optimality_certificate": {
        "type": "computational", "solver": "Z3_BMC",
        "depth_checked": 2, "proven_lower_bound": 3, "claim": "depth 2 exhausted",
    },
    "solvable_at_tau": True,
    "sat": True,
    "unsat_certificate": {
        "type": "structural", "theorem": "Koenig",
        "capacity": 0, "tau": 1, "matching": [["A", "B"]],
        "proof": "Maximum matching {A,B} has size 1; tau=1; capacity 0 < tau = unsolvable.",
        "argument": "3-object ferry with one predation pair is structurally UNSAT at capacity 0.",
    },
}


def test_certified_base_validates():
    CertifiedPuzzleSpec.model_validate(_CERTIFIED_BASE)


def test_certified_rejects_unique_solution_npaths_conflict():
    # N_paths=2 but unique_solution=True: conflicts with N_paths=2 (expected False)
    grade = {**_CERTIFIED_BASE["puzzle_grade"], "unique_solution": True}
    with pytest.raises(ValidationError, match="conflicts with N_paths"):
        CertifiedPuzzleSpec.model_validate({**_CERTIFIED_BASE, "puzzle_grade": grade})


def test_certified_rejects_witness_length_mismatch():
    # L_min=5 but witness has 3 steps
    with pytest.raises(ValidationError, match="witness length mismatch"):
        CertifiedPuzzleSpec.model_validate({**_CERTIFIED_BASE, "L_min": 5})


def test_certified_rejects_nondisjoint_matching():
    # matching [["A","A"]] has a shared vertex - disjoint check fires
    tampered_unsat = {**_CERTIFIED_BASE["unsat_certificate"], "matching": [["A", "A"]]}
    with pytest.raises(ValidationError, match="disjoint"):
        CertifiedPuzzleSpec.model_validate(
            {**_CERTIFIED_BASE, "unsat_certificate": tampered_unsat}
        )


def test_certified_rejects_extra_field():
    with pytest.raises(ValidationError, match="extra_forbidden"):
        CertifiedPuzzleSpec.model_validate({**_CERTIFIED_BASE, "unknown_field": "x"})


def test_certified_accepts_reversed_matching_edge():
    # predation declares ["A", "B"]; matching presents ["B", "A"] - same undirected pair.
    # _check_unsat_certificate_consistency uses frozenset lookup; order must be irrelevant.
    reversed_unsat = {
        **_CERTIFIED_BASE["unsat_certificate"],
        "matching": [["B", "A"]],  # reversed relative to predation [["A", "B"]]
    }
    CertifiedPuzzleSpec.model_validate(
        {**_CERTIFIED_BASE, "unsat_certificate": reversed_unsat}
    )
    # Absence of exception confirms order-invariant symmetric lookup


# ---------------------------------------------------------------------------
# R7 [boundary-validation] - bool/int subclass trap on numeric spec fields
# ---------------------------------------------------------------------------
# Each case uses a bool value that satisfies the field's ge constraint, so the
# isinstance guard in the model validator is the only rejection.

@pytest.mark.parametrize("field,value", [
    ("capacity", True),   # True=1 satisfies ge=1
    ("tau",      True),   # True=1 satisfies ge=0
    ("tau",      False),  # False=0 satisfies ge=0
])
def test_authoring_spec_rejects_bool_for_int_fields(field, value):
    with pytest.raises(ValidationError, match="bool"):
        PairExclusionSpec.model_validate({**WGC, field: value})


@pytest.mark.parametrize("field,value", [
    ("capacity", True),   # inherited guard; True=1 satisfies ge=1
    ("tau",      True),   # inherited guard; True=1 satisfies ge=0
    ("tau",      False),  # inherited guard; False=0 satisfies ge=0
    ("L_min",    True),   # True=1 satisfies ge=1; guard fires before witness-length check
    ("N_paths",  True),   # True=1 satisfies ge=1
    ("alcuin",   True),   # True=1 satisfies ge=1
    ("n",        True),   # True=1 satisfies ge=1
])
def test_certified_spec_rejects_bool_for_int_fields(field, value):
    with pytest.raises(ValidationError, match="bool"):
        CertifiedPuzzleSpec.model_validate({**_CERTIFIED_BASE, field: value})


# ---------------------------------------------------------------------------
# R4 [internal-invariants] - discriminated union else: raise backstop
# ---------------------------------------------------------------------------

def test_optimality_certificate_discriminated_union_fallback_exhaustion():
    # Validate first so witness steps are proper WitnessStep instances (not raw dicts).
    # model_construct bypasses sub-model coercion, causing AttributeError on witness
    # iteration before the dispatch is reached - must use model_validate instead.
    class FakeCertificate(BaseModel):
        type: str = "unknown_engine"
        proven_lower_bound: int = 3  # matches _CERTIFIED_BASE["L_min"] to bypass lb check

    spec = CertifiedPuzzleSpec.model_validate(_CERTIFIED_BASE)
    object.__setattr__(spec, "optimality_certificate", FakeCertificate())

    with pytest.raises(ValueError, match=r"unsupported optimality certificate type"):
        spec._check_certified_invariants()  # type: ignore[operator]


# ---------------------------------------------------------------------------
# Sub-model extra="forbid", StrictBool, UNSAT cross-modality & UnitResult
# ---------------------------------------------------------------------------


def _valid_unsat_certified():
    return {
        "theory": "pair_exclusion",
        "objects": ["E", "A", "B", "C", "D"],
        "escort": "E",
        "start": {"E": "L", "A": "L", "B": "L", "C": "L", "D": "L"},
        "goal": {"E": "R", "A": "R", "B": "R", "C": "R", "D": "R"},
        "predation": [["A", "B"], ["C", "D"]],
        "capacity": 1,
        "tau": 2,
        "sat": False,
        "L_min": None,
        "N_paths": None,
        "sat_certificate": None,
        "witness": None,
        "puzzle_grade": None,
        "optimality_certificate": None,
        "unsat_certificate": {
            "type": "structural",
            "theorem": "Koenig",
            "capacity": 1,
            "tau": 2,
            "matching": [["A", "B"], ["C", "D"]],
            "proof": "Maximum matching of size 2; cap 1 < tau=2.",
            "argument": "Two disjoint predation pairs require capacity >= 2.",
        },
    }


def test_certified_unsat_twin_validates():
    assert CertifiedPuzzleSpec.model_validate(_valid_unsat_certified()) is not None


def test_certified_unsat_rejects_optimality_certificate():
    bad = {
        **_valid_unsat_certified(),
        "optimality_certificate": {
            "type": "computational",
            "solver": "Z3_BMC",
            "depth_checked": 2,
            "proven_lower_bound": 3,
        },
    }
    with pytest.raises(ValidationError, match="optimality_certificate must be None"):
        CertifiedPuzzleSpec.model_validate(bad)


def test_certified_strict_bool_rejects_int_coercion():
    with pytest.raises(ValidationError):
        CertifiedPuzzleSpec.model_validate({**_CERTIFIED_BASE, "sat": 1})
    with pytest.raises(ValidationError):
        CertifiedPuzzleSpec.model_validate({**_CERTIFIED_BASE, "solvable_at_tau": 1})
    grade = {**_CERTIFIED_BASE["puzzle_grade"], "unique_solution": 0}
    with pytest.raises(ValidationError):
        CertifiedPuzzleSpec.model_validate({**_CERTIFIED_BASE, "puzzle_grade": grade})


def test_submodels_forbid_extra_and_reject_bool_ints():
    with pytest.raises(ValidationError, match="extra_forbidden"):
        WitnessStep.model_validate({"step": 1, "cargo": [], "dir": "L->R", "extra": 1})
    with pytest.raises(ValidationError, match="not bool"):
        WitnessStep.model_validate({"step": True, "cargo": [], "dir": "L->R"})
    with pytest.raises(ValidationError, match="extra_forbidden"):
        PuzzleGrade.model_validate({
            "tier": "A", "score": 80, "n_backtracking_steps": 1,
            "unique_solution": False, "extra": 1,
        })
    with pytest.raises(ValidationError, match="not bool"):
        PuzzleGrade.model_validate({
            "tier": "A", "score": True, "n_backtracking_steps": 1, "unique_solution": False,
        })
    with pytest.raises(ValidationError, match="extra_forbidden"):
        UnsatCertificate.model_validate({
            **_CERTIFIED_BASE["unsat_certificate"], "extra": 1,
        })
    with pytest.raises(ValidationError, match="not bool"):
        UnsatCertificate.model_validate({
            **_CERTIFIED_BASE["unsat_certificate"], "tau": True,
        })
    with pytest.raises(ValidationError, match="extra_forbidden"):
        StructuralOptimalityCertificate.model_validate({
            "type": "structural", "theorem": "Q1", "proven_lower_bound": 3,
            "claim": "c", "extra": 1,
        })
    with pytest.raises(ValidationError, match="not bool"):
        StructuralOptimalityCertificate.model_validate({
            "type": "structural", "theorem": "Q1", "proven_lower_bound": True, "claim": "c",
        })
    with pytest.raises(ValidationError, match="extra_forbidden"):
        ComputationalOptimalityCertificate.model_validate({
            "type": "computational", "solver": "Z3_BMC",
            "depth_checked": 2, "proven_lower_bound": 3, "extra": 1,
        })
    with pytest.raises(ValidationError, match="not bool"):
        ComputationalOptimalityCertificate.model_validate({
            "type": "computational", "solver": "Z3_BMC",
            "depth_checked": True, "proven_lower_bound": 3,
        })
    with pytest.raises(ValidationError, match="extra_forbidden"):
        BFSFrontierOptimalityCertificate.model_validate({
            "type": "bfs_frontier", "proven_lower_bound": 5, "extra": 1,
        })
    with pytest.raises(ValidationError, match="not bool"):
        BFSFrontierOptimalityCertificate.model_validate({
            "type": "bfs_frontier", "proven_lower_bound": 5, "frontier_sizes": [True],
        })


def test_unit_result_modality_and_strictness():
    sat_res = PairExclusionUnitResult.model_validate({
        "tau": 1, "L_min": 7, "N_paths": 2,
        "sat_certificate": "SAT", "unsat_certificate": None,
    })
    assert sat_res.L_min == 7
    unsat_res = PairExclusionUnitResult.model_validate({
        "tau": 1, "L_min": None, "N_paths": 0,
        "sat_certificate": None, "unsat_certificate": "UNSAT",
    })
    assert unsat_res.unsat_certificate == "UNSAT"

    with pytest.raises(ValidationError, match="exactly one"):
        PairExclusionUnitResult.model_validate({
            "tau": 1, "L_min": 7, "N_paths": 2,
            "sat_certificate": "SAT", "unsat_certificate": "UNSAT",
        })
    with pytest.raises(ValidationError, match="L_min to be non-null"):
        PairExclusionUnitResult.model_validate({
            "tau": 1, "L_min": None, "N_paths": 2,
            "sat_certificate": "SAT", "unsat_certificate": None,
        })
    with pytest.raises(ValidationError, match="N_paths == 0"):
        PairExclusionUnitResult.model_validate({
            "tau": 1, "L_min": None, "N_paths": 1,
            "sat_certificate": None, "unsat_certificate": "UNSAT",
        })
    with pytest.raises(ValidationError, match="not bool"):
        PairExclusionUnitResult.model_validate({
            "tau": True, "L_min": 7, "N_paths": 2,
            "sat_certificate": "SAT", "unsat_certificate": None,
        })
    with pytest.raises(ValidationError, match="extra_forbidden"):
        PairExclusionUnitResult.model_validate({
            "tau": 1, "L_min": 7, "N_paths": 2,
            "sat_certificate": "SAT", "unsat_certificate": None, "extra": 1,
        })


def test_semantics_block_defaults_and_rejects_contradictions():
    legacy = PairExclusionSpec.model_validate(WGC)
    assert legacy.semantics.capacity_excludes_escort is True
    assert legacy.semantics.escort_suppresses_predation_on_bank_and_boat is True
    assert legacy.semantics.predation_undirected is True

    explicit = PairExclusionSpec.model_validate({
        **WGC,
        "semantics": {
            "capacity_excludes_escort": True,
            "escort_suppresses_predation_on_bank_and_boat": True,
            "predation_undirected": True,
        },
    })
    assert explicit.semantics == legacy.semantics

    for bad_sem in [
        {"capacity_excludes_escort": False},
        {"capacity_excludes_escort": 1},
        {"escort_suppresses_predation_on_bank_and_boat": False},
        {"predation_undirected": "yes"},
        {"unknown_rule": True},
    ]:
        with pytest.raises(ValidationError):
            PairExclusionSpec.model_validate({**WGC, "semantics": bad_sem})
        with pytest.raises(ValidationError):
            CertifiedPuzzleSpec.model_validate({**_CERTIFIED_BASE, "semantics": bad_sem})
        with pytest.raises(ValidationError):
            PairExclusionSemantics.model_validate(bad_sem)


def test_start_equals_goal_rejected_by_models_and_macro_dag():
    from theories.macro_dag_certified import CertifiedMacroDAGSpec

    same_spec = {
        "theory": "pair_exclusion",
        "objects": ["F", "W"],
        "escort": "F",
        "start": {"F": "L", "W": "L"},
        "goal": {"F": "L", "W": "L"},
        "predation": [],
        "capacity": 1,
    }
    with pytest.raises(ValidationError, match="must differ"):
        PairExclusionSpec.model_validate(same_spec)
    with pytest.raises(ValidationError, match="must differ"):
        CertifiedPuzzleSpec.model_validate(
            {
                **_CERTIFIED_BASE,
                "objects": ["F", "W"],
                "escort": "F",
                "start": {"F": "L", "W": "L"},
                "goal": {"F": "L", "W": "L"},
                "predation": [],
                "tau": 0,
                "unsat_certificate": None,
            }
        )
    macro_doc = {
        "format": "macro_dag",
        "sat": True,
        "edges": [],
        "unit_specs": {"u1:T1.2": same_spec},
        "formal_records": {
            "u1:T1.2": {
                "tau": 0,
                "L_min": 1,
                "N_paths": 1,
                "sat_certificate": "SAT",
                "unsat_certificate": None,
            }
        },
    }
    with pytest.raises(ValidationError, match="must differ"):
        CertifiedMacroDAGSpec.model_validate(macro_doc)
    macro_doc_with_meta = {
        **macro_doc,
        "unit_specs": {"u1:T1.2": {**same_spec, "alcuin": 1}},
    }
    with pytest.raises(ValidationError, match="must differ"):
        CertifiedMacroDAGSpec.model_validate(macro_doc_with_meta)

