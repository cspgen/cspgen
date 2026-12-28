"""
Unit tests for theories/temporal_clause_logic/spec_models.py (T3.2).

Group 1: TemporalClauseLogicSpec authoring accepts and rejects.
Group 2: Sub-models, TemporalClauseLogicUnitResult, CertifiedTemporalClauseLogicSpec
         (SAT/UNSAT smoke, extra_forbidden, bool traps, single-field forgeries,
         exact SCC checks, huge-horizon lazy BFS, defense-in-depth backstops,
         and backward_synthesizer round-trips).
Group 3: Optional generated/catalog JSON sweeps (skip cleanly if absent).
"""

import json
import time
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from generators.temporal_clause_logic.backward_synthesizer import synthesize_pair
from theories.temporal_clause_logic import verifier
from theories.temporal_clause_logic.certifying_verifier import verify_candidate
from theories.temporal_clause_logic.solver import TemporalClauseLogicTheory
from theories.temporal_clause_logic.solver_bf import BF_CAP
from theories.temporal_clause_logic.spec_models import (
    AssertionClause,
    CertifiedTemporalClauseLogicSpec,
    ClauseLiteral,
    DisjunctionClause,
    ImplicationClause,
    TemporalClauseLogicSatCertificate,
    TemporalClauseLogicSemantics,
    TemporalClauseLogicSpec,
    TemporalClauseLogicUnitResult,
    TemporalClauseLogicUnsatCertificate,
    TimeStampedLiteral,
)

_ROOT = Path(__file__).resolve().parents[3]
_THEORY = TemporalClauseLogicTheory()

# ---------------------------------------------------------------------------
# Fixture builders
# ---------------------------------------------------------------------------


def _authoring(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "theory": "temporal_clause_logic",
        "propositions": ["a", "b", "c"],
        "horizon": 1,
        "clauses": [
            {"type": "assertion", "lit": {"var": "a", "negated": False, "step": 0}},
            {
                "type": "disjunction",
                "literals": [
                    {"var": "a", "negated": True, "step": 0},
                    {"var": "b", "negated": False, "step": 0},
                ],
            },
            {
                "type": "implication",
                "ante": {"var": "b", "negated": False, "step": 0},
                "cons": {"var": "c", "negated": True, "step": 0},
            },
            {
                "type": "implication",
                "ante": {"var": "b", "negated": False, "step": 0},
                "cons": {"var": "a", "negated": True, "step": 1},
            },
            {
                "type": "disjunction",
                "literals": [
                    {"var": "c", "negated": False, "step": 0},
                    {"var": "b", "negated": False, "step": 1},
                ],
            },
            {
                "type": "implication",
                "ante": {"var": "c", "negated": True, "step": 0},
                "cons": {"var": "c", "negated": False, "step": 1},
            },
        ],
    }
    data.update(overrides)
    return data


_SAT_MODEL: dict[str, list[bool]] = {
    "a": [True, False],
    "b": [True, True],
    "c": [False, True],
}

_UNSAT_SCC: list[dict[str, Any]] = [
    {"var": "a", "step": 0, "negated": False},
    {"var": "a", "step": 0, "negated": True},
    {"var": "a", "step": 1, "negated": False},
    {"var": "a", "step": 1, "negated": True},
    {"var": "b", "step": 0, "negated": False},
    {"var": "b", "step": 0, "negated": True},
]


def _sat_cert(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "type": "truth_assignment",
        "assignment": {k: list(v) for k, v in _SAT_MODEL.items()},
    }
    data.update(overrides)
    return data


def _unsat_cert(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "type": "contradiction",
        "var": "a",
        "step": 0,
        "scc": [dict(item) for item in _UNSAT_SCC],
        "proof": "variable 'a' at step 0 and its negation are in the same SCC",
    }
    data.update(overrides)
    return data


_CERTIFIED_BASE: dict[str, Any] = {
    **_authoring(),
    "Model": {k: list(v) for k, v in _SAT_MODEL.items()},
    "true_count": 4,
    "sat": True,
    "name": None,
    "twin_path": None,
    "uniqueness_by": "generator_admission",
    "contradiction_var": None,
    "contradiction_step": None,
    "contradiction_scc": None,
    "unsat_reason": None,
    "sat_certificate": _sat_cert(),
    "unsat_certificate": None,
    "n": 3,
    "solver_agreement": "NetworkX+BF",
}

_CERTIFIED_UNSAT_BASE: dict[str, Any] = {
    **_authoring(
        clauses=[
            *_authoring()["clauses"],
            {"type": "assertion", "lit": {"var": "a", "negated": False, "step": 1}},
        ]
    ),
    "Model": None,
    "true_count": None,
    "sat": False,
    "name": None,
    "twin_path": None,
    "uniqueness_by": None,
    "contradiction_var": "a",
    "contradiction_step": 0,
    "contradiction_scc": [dict(item) for item in _UNSAT_SCC],
    "unsat_reason": "contradiction",
    "sat_certificate": None,
    "unsat_certificate": _unsat_cert(),
    "n": 3,
    "solver_agreement": "NetworkX+BF",
}


# ---------------------------------------------------------------------------
# Group 1: Authoring spec accepts and rejects
# ---------------------------------------------------------------------------


def test_authoring_accepts_stepped_and_stepless() -> None:
    stepped = TemporalClauseLogicSpec.model_validate(_authoring())
    assert stepped.horizon == 1

    stepless_spec = _authoring(
        propositions=["a", "b"],
        horizon=2,
        clauses=[
            {"type": "assertion", "lit": {"var": "a", "negated": False}},
            {
                "type": "implication",
                "ante": {"var": "a", "negated": False},
                "cons": {"var": "b", "negated": False},
            },
            {
                "type": "disjunction",
                "literals": [
                    {"var": "a", "negated": True},
                    {"var": "b", "negated": False},
                ],
            },
        ],
    )
    stepless = TemporalClauseLogicSpec.model_validate(stepless_spec)
    assert stepless.horizon == 2


def test_authoring_model_dump_preserves_step_zero_and_omits_none_step() -> None:
    spec = TemporalClauseLogicSpec.model_validate(
        _authoring(
            propositions=["a", "b"],
            horizon=1,
            clauses=[
                {"type": "assertion", "lit": {"var": "a", "negated": False, "step": 0}},
                {
                    "type": "implication",
                    "ante": {"var": "a", "negated": False},
                    "cons": {"var": "b", "negated": False},
                },
            ],
        )
    )
    dumped = spec.model_dump()
    assert dumped["clauses"][0]["lit"]["step"] == 0
    assert "step" not in dumped["clauses"][1]["ante"]
    assert "step" not in dumped["clauses"][1]["cons"]


def test_authoring_extra_fields_allowed() -> None:
    spec = TemporalClauseLogicSpec.model_validate(
        _authoring(source="handcrafted", custom_tag=123)
    )
    assert spec.model_extra == {"source": "handcrafted", "custom_tag": 123}


@pytest.mark.parametrize(
    "bad_clause",
    [
        {"type": "assertion", "lit": {"var": "a", "negated": False, "step": None}},
        {
            "type": "implication",
            "ante": {"var": "a", "negated": False, "step": None},
            "cons": {"var": "b", "negated": False},
        },
        {
            "type": "implication",
            "ante": {"var": "a", "negated": False},
            "cons": {"var": "b", "negated": False, "step": None},
        },
        {
            "type": "disjunction",
            "literals": [
                {"var": "a", "negated": False, "step": None},
                {"var": "b", "negated": False},
            ],
        },
        {
            "type": "disjunction",
            "literals": [
                {"var": "a", "negated": False},
                {"var": "b", "negated": False, "step": None},
            ],
        },
    ],
)
def test_authoring_rejects_explicit_null_step_on_all_clause_types(
    bad_clause: dict[str, Any],
) -> None:
    with pytest.raises(ValidationError, match="not null"):
        TemporalClauseLogicSpec.model_validate(_authoring(clauses=[bad_clause]))


@pytest.mark.parametrize(
    "bad_clause",
    [
        {
            "type": "implication",
            "ante": {"var": "a", "negated": False, "step": 0},
            "cons": {"var": "b", "negated": False},
        },
        {
            "type": "implication",
            "ante": {"var": "a", "negated": False},
            "cons": {"var": "b", "negated": False, "step": 0},
        },
        {
            "type": "disjunction",
            "literals": [
                {"var": "a", "negated": False, "step": 0},
                {"var": "b", "negated": False},
            ],
        },
        {
            "type": "disjunction",
            "literals": [
                {"var": "a", "negated": False},
                {"var": "b", "negated": False, "step": 1},
            ],
        },
    ],
)
def test_authoring_rejects_asymmetric_binary_clauses(
    bad_clause: dict[str, Any],
) -> None:
    with pytest.raises(ValidationError, match="mix stepped and stepless"):
        TemporalClauseLogicSpec.model_validate(_authoring(clauses=[bad_clause]))


@pytest.mark.parametrize("bad_horizon", [0, -1, True, False, "1"])
def test_authoring_rejects_invalid_or_bool_horizon(bad_horizon: Any) -> None:
    with pytest.raises(ValidationError):
        TemporalClauseLogicSpec.model_validate(_authoring(horizon=bad_horizon))


@pytest.mark.parametrize("bad_step", [-1, 2, 99, True, False, "0"])
def test_authoring_rejects_out_of_range_or_bool_step(bad_step: Any) -> None:
    bad_clause = {"type": "assertion", "lit": {"var": "a", "negated": False, "step": bad_step}}
    with pytest.raises(ValidationError):
        TemporalClauseLogicSpec.model_validate(_authoring(clauses=[bad_clause]))


@pytest.mark.parametrize("bad_negated", [0, 1, "false", None])
def test_authoring_rejects_non_strict_bool_negated(bad_negated: Any) -> None:
    bad_clause = {"type": "assertion", "lit": {"var": "a", "negated": bad_negated, "step": 0}}
    with pytest.raises(ValidationError):
        TemporalClauseLogicSpec.model_validate(_authoring(clauses=[bad_clause]))


def test_authoring_rejects_duplicate_and_empty_propositions() -> None:
    with pytest.raises(ValidationError, match="duplicates"):
        TemporalClauseLogicSpec.model_validate(_authoring(propositions=["a", "a", "b"]))
    with pytest.raises(ValidationError, match="non-empty"):
        TemporalClauseLogicSpec.model_validate(_authoring(propositions=["a", ""]))
    with pytest.raises(ValidationError):
        TemporalClauseLogicSpec.model_validate(_authoring(propositions=[]))


def test_authoring_rejects_empty_clauses_and_wrong_theory() -> None:
    with pytest.raises(ValidationError):
        TemporalClauseLogicSpec.model_validate(_authoring(clauses=[]))
    with pytest.raises(ValidationError):
        TemporalClauseLogicSpec.model_validate(_authoring(theory="binary_clause_logic"))


@pytest.mark.parametrize(
    "bad_clause",
    [
        {"lit": {"var": "a", "negated": False, "step": 0}},
        {"type": "xor", "lit": {"var": "a", "negated": False, "step": 0}},
        {
            "type": "assertion",
            "lit": {"var": "a", "negated": False, "step": 0},
            "extra": 1,
        },
        {
            "type": "assertion",
            "lit": {"var": "a", "negated": False, "step": 0, "extra": 1},
        },
        {
            "type": "disjunction",
            "literals": [{"var": "a", "negated": False, "step": 0}],
        },
    ],
)
def test_authoring_rejects_malformed_clause_and_extra_keys(
    bad_clause: dict[str, Any],
) -> None:
    with pytest.raises(ValidationError):
        TemporalClauseLogicSpec.model_validate(_authoring(clauses=[bad_clause]))


def test_authoring_rejects_unknown_variable() -> None:
    bad_clause = {"type": "assertion", "lit": {"var": "ghost", "negated": False, "step": 0}}
    with pytest.raises(ValidationError, match="not in propositions"):
        TemporalClauseLogicSpec.model_validate(_authoring(clauses=[bad_clause]))


# ---------------------------------------------------------------------------
# Group 2a: Sub-models
# ---------------------------------------------------------------------------


def test_submodel_clause_literal_and_clauses() -> None:
    lit0 = ClauseLiteral.model_validate({"var": "a", "negated": False, "step": 0})
    assert lit0.model_dump() == {"var": "a", "negated": False, "step": 0}
    lit_stepless = ClauseLiteral.model_validate({"var": "a", "negated": True})
    assert lit_stepless.model_dump() == {"var": "a", "negated": True}

    AssertionClause.model_validate(
        {"type": "assertion", "lit": {"var": "a", "negated": False, "step": 0}}
    )
    ImplicationClause.model_validate(
        {
            "type": "implication",
            "ante": {"var": "a", "negated": False, "step": 0},
            "cons": {"var": "b", "negated": True, "step": 1},
        }
    )
    DisjunctionClause.model_validate(
        {
            "type": "disjunction",
            "literals": [
                {"var": "a", "negated": False},
                {"var": "b", "negated": True},
            ],
        }
    )
    with pytest.raises(ValidationError, match="not null"):
        ClauseLiteral.model_validate({"var": "a", "negated": False, "step": None})
    with pytest.raises(ValidationError, match="extra_forbidden"):
        ClauseLiteral.model_validate({"var": "a", "negated": False, "extra": 1})


def test_submodel_timestamped_literal() -> None:
    TimeStampedLiteral.model_validate({"var": "a", "step": 0, "negated": False})
    with pytest.raises(ValidationError):
        TimeStampedLiteral.model_validate({"var": "", "step": 0, "negated": False})
    with pytest.raises(ValidationError):
        TimeStampedLiteral.model_validate({"var": "a", "step": -1, "negated": False})
    with pytest.raises(ValidationError):
        TimeStampedLiteral.model_validate({"var": "a", "step": True, "negated": False})
    with pytest.raises(ValidationError):
        TimeStampedLiteral.model_validate({"var": "a", "step": 0, "negated": 1})
    with pytest.raises(ValidationError, match="extra_forbidden"):
        TimeStampedLiteral.model_validate({"var": "a", "step": 0, "negated": False, "x": 1})


def test_submodel_sat_certificate_validation() -> None:
    TemporalClauseLogicSatCertificate.model_validate(_sat_cert())
    with pytest.raises(ValidationError, match="must not be empty"):
        TemporalClauseLogicSatCertificate.model_validate(_sat_cert(assignment={}))
    with pytest.raises(ValidationError, match="non-empty strings"):
        TemporalClauseLogicSatCertificate.model_validate(
            _sat_cert(assignment={"": [True, False]})
        )
    with pytest.raises(ValidationError, match="length >= 2"):
        TemporalClauseLogicSatCertificate.model_validate(
            _sat_cert(assignment={"a": [True]})
        )
    with pytest.raises(ValidationError, match="uniform length"):
        TemporalClauseLogicSatCertificate.model_validate(
            _sat_cert(assignment={"a": [True, False], "b": [True, False, True]})
        )
    with pytest.raises(ValidationError):
        TemporalClauseLogicSatCertificate.model_validate(
            _sat_cert(assignment={"a": [1, 0]})
        )
    with pytest.raises(ValidationError, match="extra_forbidden"):
        TemporalClauseLogicSatCertificate.model_validate(_sat_cert(extra=1))


def test_submodel_unsat_certificate_validation() -> None:
    TemporalClauseLogicUnsatCertificate.model_validate(_unsat_cert())
    with pytest.raises(ValidationError, match="duplicate"):
        TemporalClauseLogicUnsatCertificate.model_validate(
            _unsat_cert(scc=[*_UNSAT_SCC, _UNSAT_SCC[0]])
        )
    with pytest.raises(ValidationError, match="must contain"):
        TemporalClauseLogicUnsatCertificate.model_validate(
            _unsat_cert(
                scc=[
                    {"var": "b", "step": 0, "negated": False},
                    {"var": "b", "step": 0, "negated": True},
                ]
            )
        )
    with pytest.raises(ValidationError, match="closed under complementation"):
        TemporalClauseLogicUnsatCertificate.model_validate(
            _unsat_cert(
                scc=[
                    {"var": "a", "step": 0, "negated": False},
                    {"var": "a", "step": 0, "negated": True},
                    {"var": "b", "step": 0, "negated": False},
                ]
            )
        )
    with pytest.raises(ValidationError):
        TemporalClauseLogicUnsatCertificate.model_validate(_unsat_cert(proof=""))


# ---------------------------------------------------------------------------
# Group 2b: TemporalClauseLogicUnitResult
# ---------------------------------------------------------------------------


def test_unit_result_accepts_real_solver_formal_records() -> None:
    sat_res = _THEORY.solve(_authoring())
    assert sat_res.sat is True
    TemporalClauseLogicUnitResult.model_validate(sat_res.formal_record)

    unsat_twin = _THEORY.make_twin(_authoring())
    unsat_res = _THEORY.solve(unsat_twin)
    assert unsat_res.sat is False
    TemporalClauseLogicUnitResult.model_validate(unsat_res.formal_record)


def test_unit_result_rejects_xor_cross_modality_and_mismatches() -> None:
    sat_rec = _THEORY.solve(_authoring()).formal_record
    unsat_rec = _THEORY.solve(_THEORY.make_twin(_authoring())).formal_record

    with pytest.raises(ValidationError, match="exactly one"):
        TemporalClauseLogicUnitResult.model_validate(
            {**sat_rec, "unsat_certificate": unsat_rec["unsat_certificate"]}
        )
    with pytest.raises(ValidationError, match="exactly one"):
        TemporalClauseLogicUnitResult.model_validate(
            {**sat_rec, "sat_certificate": None}
        )
    with pytest.raises(ValidationError, match="Model required"):
        TemporalClauseLogicUnitResult.model_validate({**sat_rec, "Model": None})
    with pytest.raises(ValidationError, match="true_count required"):
        TemporalClauseLogicUnitResult.model_validate({**sat_rec, "true_count": None})
    with pytest.raises(ValidationError, match="true_count \\(3\\) does not match"):
        TemporalClauseLogicUnitResult.model_validate({**sat_rec, "true_count": 3})
    with pytest.raises(ValidationError):
        TemporalClauseLogicUnitResult.model_validate({**sat_rec, "true_count": True})
    with pytest.raises(ValidationError, match="does not match sat_certificate"):
        TemporalClauseLogicUnitResult.model_validate(
            {**sat_rec, "Model": {**_SAT_MODEL, "a": [False, False]}}
        )
    with pytest.raises(ValidationError, match="contradiction_var must be None"):
        TemporalClauseLogicUnitResult.model_validate(
            {**sat_rec, "contradiction_var": "a"}
        )

    with pytest.raises(ValidationError, match="Model must be None"):
        TemporalClauseLogicUnitResult.model_validate({**unsat_rec, "Model": _SAT_MODEL})
    with pytest.raises(ValidationError, match="true_count must be None"):
        TemporalClauseLogicUnitResult.model_validate({**unsat_rec, "true_count": 0})
    with pytest.raises(ValidationError, match="uniqueness_by must be None"):
        TemporalClauseLogicUnitResult.model_validate(
            {**unsat_rec, "uniqueness_by": "generator_admission"}
        )
    with pytest.raises(ValidationError, match="contradiction_var required"):
        TemporalClauseLogicUnitResult.model_validate(
            {**unsat_rec, "contradiction_var": None}
        )
    with pytest.raises(ValidationError, match="contradiction_var does not match"):
        TemporalClauseLogicUnitResult.model_validate(
            {**unsat_rec, "contradiction_var": "b"}
        )
    with pytest.raises(ValidationError, match="contradiction_step does not match"):
        TemporalClauseLogicUnitResult.model_validate(
            {**unsat_rec, "contradiction_step": 1}
        )
    with pytest.raises(ValidationError, match="duplicate"):
        TemporalClauseLogicUnitResult.model_validate(
            {
                **unsat_rec,
                "contradiction_scc": [*unsat_rec["contradiction_scc"], _UNSAT_SCC[0]],
            }
        )
    with pytest.raises(ValidationError, match="contradiction_scc does not match"):
        TemporalClauseLogicUnitResult.model_validate(
            {
                **unsat_rec,
                "contradiction_scc": [
                    {"var": "a", "step": 0, "negated": False},
                    {"var": "a", "step": 0, "negated": True},
                ],
            }
        )


# ---------------------------------------------------------------------------
# Group 2c: CertifiedTemporalClauseLogicSpec smoke, extra_forbidden, bools
# ---------------------------------------------------------------------------


def test_certified_base_validates() -> None:
    CertifiedTemporalClauseLogicSpec.model_validate(_CERTIFIED_BASE)


def test_certified_unsat_base_validates() -> None:
    CertifiedTemporalClauseLogicSpec.model_validate(_CERTIFIED_UNSAT_BASE)


def test_certified_rejects_extra_fields() -> None:
    with pytest.raises(ValidationError, match="extra_forbidden"):
        CertifiedTemporalClauseLogicSpec.model_validate(
            {**_CERTIFIED_BASE, "extra_spurious_key": "unexpected"}
        )


def test_certified_rejects_bool_traps() -> None:
    with pytest.raises(ValidationError):
        CertifiedTemporalClauseLogicSpec.model_validate({**_CERTIFIED_BASE, "sat": 1})
    with pytest.raises(ValidationError):
        CertifiedTemporalClauseLogicSpec.model_validate({**_CERTIFIED_BASE, "n": True})
    with pytest.raises(ValidationError):
        CertifiedTemporalClauseLogicSpec.model_validate(
            {**_CERTIFIED_BASE, "horizon": True}
        )
    with pytest.raises(ValidationError):
        CertifiedTemporalClauseLogicSpec.model_validate(
            {**_CERTIFIED_UNSAT_BASE, "contradiction_step": False}
        )
    with pytest.raises(ValidationError):
        CertifiedTemporalClauseLogicSpec.model_validate(
            {**_CERTIFIED_BASE, "Model": {"a": [1, 0], "b": [1, 1], "c": [0, 1]}}
        )
    with pytest.raises(ValidationError):
        CertifiedTemporalClauseLogicSpec.model_validate(
            {**_CERTIFIED_BASE, "true_count": True}
        )


# ---------------------------------------------------------------------------
# Group 2d: Single-field SAT & UNSAT forgery tests
# ---------------------------------------------------------------------------


def test_certified_sat_single_field_forgeries() -> None:
    with pytest.raises(ValidationError, match="SAT spec missing required 'Model'"):
        CertifiedTemporalClauseLogicSpec.model_validate({**_CERTIFIED_BASE, "Model": None})

    with pytest.raises(ValidationError, match="SAT spec missing required 'true_count'"):
        CertifiedTemporalClauseLogicSpec.model_validate(
            {**_CERTIFIED_BASE, "true_count": None}
        )

    with pytest.raises(ValidationError, match="true_count \\(3\\) does not match"):
        CertifiedTemporalClauseLogicSpec.model_validate(
            {**_CERTIFIED_BASE, "true_count": 3}
        )

    with pytest.raises(ValidationError, match="SAT spec missing required 'sat_certificate'"):
        CertifiedTemporalClauseLogicSpec.model_validate(
            {**_CERTIFIED_BASE, "sat_certificate": None}
        )

    with pytest.raises(ValidationError, match="SAT spec has non-null UNSAT field"):
        CertifiedTemporalClauseLogicSpec.model_validate(
            {**_CERTIFIED_BASE, "contradiction_var": "a"}
        )

    with pytest.raises(ValidationError, match="SAT spec has non-null UNSAT field"):
        CertifiedTemporalClauseLogicSpec.model_validate(
            {**_CERTIFIED_BASE, "unsat_certificate": _unsat_cert()}
        )

    with pytest.raises(ValidationError, match="Model keys must match propositions"):
        CertifiedTemporalClauseLogicSpec.model_validate(
            {**_CERTIFIED_BASE, "Model": {"a": [True, False], "b": [True, True]}}
        )

    with pytest.raises(ValidationError, match="must have length 2"):
        CertifiedTemporalClauseLogicSpec.model_validate(
            {
                **_CERTIFIED_BASE,
                "Model": {"a": [True, False, True], "b": [True, True], "c": [False, True]},
            }
        )

    with pytest.raises(ValidationError, match="sat_certificate.assignment does not match Model"):
        CertifiedTemporalClauseLogicSpec.model_validate(
            {
                **_CERTIFIED_BASE,
                "sat_certificate": _sat_cert(
                    assignment={"a": [False, False], "b": [True, True], "c": [False, True]}
                ),
            }
        )

    bad_model = {"a": [False, False], "b": [True, True], "c": [False, True]}
    with pytest.raises(ValidationError, match="Model violates clause\\[0\\]"):
        CertifiedTemporalClauseLogicSpec.model_validate(
            {
                **_CERTIFIED_BASE,
                "Model": bad_model,
                "true_count": 3,
                "sat_certificate": _sat_cert(assignment=bad_model),
            }
        )

    with pytest.raises(ValidationError, match="metadata 'n'"):
        CertifiedTemporalClauseLogicSpec.model_validate({**_CERTIFIED_BASE, "n": 2})


def test_certified_sat_violated_stepless_clause_rejected() -> None:
    stepless_model = {"a": [True, False], "b": [True, True]}
    spec: dict[str, Any] = {
        "theory": "temporal_clause_logic",
        "propositions": ["a", "b"],
        "horizon": 1,
        "clauses": [
            {"type": "assertion", "lit": {"var": "a", "negated": False, "step": 0}},
            {
                "type": "implication",
                "ante": {"var": "b", "negated": False},
                "cons": {"var": "a", "negated": False},
            },
        ],
        "Model": stepless_model,
        "true_count": 3,
        "sat": True,
        "name": None,
        "twin_path": None,
        "uniqueness_by": "generator_admission",
        "contradiction_var": None,
        "contradiction_step": None,
        "contradiction_scc": None,
        "unsat_reason": None,
        "sat_certificate": _sat_cert(assignment=stepless_model),
        "unsat_certificate": None,
        "n": 2,
        "solver_agreement": "NetworkX",
    }
    with pytest.raises(ValidationError, match="Model violates clause\\[1\\]"):
        CertifiedTemporalClauseLogicSpec.model_validate(spec)


def test_certified_unsat_single_field_forgeries() -> None:
    with pytest.raises(ValidationError, match="UNSAT spec has non-null SAT field"):
        CertifiedTemporalClauseLogicSpec.model_validate(
            {**_CERTIFIED_UNSAT_BASE, "Model": _SAT_MODEL}
        )

    with pytest.raises(ValidationError, match="UNSAT spec has non-null SAT field"):
        CertifiedTemporalClauseLogicSpec.model_validate(
            {**_CERTIFIED_UNSAT_BASE, "true_count": 0}
        )

    with pytest.raises(ValidationError, match="UNSAT spec has non-null SAT field"):
        CertifiedTemporalClauseLogicSpec.model_validate(
            {**_CERTIFIED_UNSAT_BASE, "sat_certificate": _sat_cert()}
        )

    with pytest.raises(ValidationError, match="UNSAT spec missing required 'unsat_certificate'"):
        CertifiedTemporalClauseLogicSpec.model_validate(
            {**_CERTIFIED_UNSAT_BASE, "unsat_certificate": None}
        )

    with pytest.raises(ValidationError, match="not in propositions"):
        CertifiedTemporalClauseLogicSpec.model_validate(
            {**_CERTIFIED_UNSAT_BASE, "contradiction_var": "ghost"}
        )

    with pytest.raises(ValidationError, match="out of range"):
        CertifiedTemporalClauseLogicSpec.model_validate(
            {**_CERTIFIED_UNSAT_BASE, "contradiction_step": 2}
        )

    with pytest.raises(ValidationError, match="contradiction_scc\\[0\\].var"):
        CertifiedTemporalClauseLogicSpec.model_validate(
            {
                **_CERTIFIED_UNSAT_BASE,
                "contradiction_scc": [
                    {"var": "ghost", "step": 0, "negated": False},
                    *_UNSAT_SCC,
                ],
            }
        )

    with pytest.raises(ValidationError, match="contradiction_scc\\[0\\].step"):
        CertifiedTemporalClauseLogicSpec.model_validate(
            {
                **_CERTIFIED_UNSAT_BASE,
                "contradiction_scc": [
                    {"var": "a", "step": 99, "negated": False},
                    *_UNSAT_SCC,
                ],
            }
        )


def test_certified_unsat_rejects_subset_and_superset_scc_forgeries() -> None:
    # Subset SCC forgery: {a(0), ~a(0)} is complement-closed but smaller than the 6-node SCC.
    subset_scc = [
        {"var": "a", "step": 0, "negated": False},
        {"var": "a", "step": 0, "negated": True},
    ]
    with pytest.raises(ValidationError, match="does not match exact maximal SCC"):
        CertifiedTemporalClauseLogicSpec.model_validate(
            {
                **_CERTIFIED_UNSAT_BASE,
                "contradiction_scc": subset_scc,
                "unsat_certificate": _unsat_cert(scc=subset_scc),
            }
        )

    # Superset SCC forgery: adds {c(0), ~c(0)} which is outside the contradiction SCC.
    superset_scc = [
        *_UNSAT_SCC,
        {"var": "c", "step": 0, "negated": False},
        {"var": "c", "step": 0, "negated": True},
    ]
    with pytest.raises(ValidationError, match="does not match exact maximal SCC"):
        CertifiedTemporalClauseLogicSpec.model_validate(
            {
                **_CERTIFIED_UNSAT_BASE,
                "contradiction_scc": superset_scc,
                "unsat_certificate": _unsat_cert(scc=superset_scc),
            }
        )


def test_certified_unsat_rejects_sat_clauses_forged_as_unsat() -> None:
    # Take the SAT clauses from _CERTIFIED_BASE and claim they are UNSAT.
    with pytest.raises(ValidationError, match="do not share an SCC"):
        CertifiedTemporalClauseLogicSpec.model_validate(
            {**_CERTIFIED_UNSAT_BASE, "clauses": _CERTIFIED_BASE["clauses"]}
        )


def test_certified_unsat_accepts_order_invariant_scc() -> None:
    reversed_scc = list(reversed(_UNSAT_SCC))
    CertifiedTemporalClauseLogicSpec.model_validate(
        {
            **_CERTIFIED_UNSAT_BASE,
            "contradiction_scc": reversed_scc,
            "unsat_certificate": _unsat_cert(scc=reversed_scc),
        }
    )


def test_certified_unsat_rejects_certificate_linkage_mismatch() -> None:
    # Different valid contradiction target inside the same 6-node SCC: (b, 0) vs (a, 0).
    with pytest.raises(ValidationError, match="unsat_certificate.var does not match"):
        CertifiedTemporalClauseLogicSpec.model_validate(
            {
                **_CERTIFIED_UNSAT_BASE,
                "unsat_certificate": _unsat_cert(var="b", step=0),
            }
        )


def test_certified_unsat_huge_horizon_stepless_fast() -> None:
    from theories.temporal_clause_logic.spec_models import _compute_exact_scc
    from theories.temporal_clause_logic.valid_state import MAX_HORIZON

    stepless_clauses = [
        {"type": "assertion", "lit": {"var": "a", "negated": False}},
        {
            "type": "implication",
            "ante": {"var": "a", "negated": False},
            "cons": {"var": "b", "negated": False},
        },
        {
            "type": "disjunction",
            "literals": [
                {"var": "b", "negated": True},
                {"var": "a", "negated": True},
            ],
        },
    ]
    bounded_auth = TemporalClauseLogicSpec.model_validate(
        {
            "theory": "temporal_clause_logic",
            "propositions": ["a", "b"],
            "horizon": MAX_HORIZON,
            "clauses": stepless_clauses,
        }
    )

    t0 = time.monotonic()
    exact_scc = _compute_exact_scc(bounded_auth.clauses, "a", 500_000_000)
    elapsed_scc = time.monotonic() - t0
    assert elapsed_scc < 1.0, f"lazy SCC computation took {elapsed_scc:.3f}s"
    assert exact_scc == {
        ("a", 500_000_000, False),
        ("a", 500_000_000, True),
        ("b", 500_000_000, False),
        ("b", 500_000_000, True),
    }

    stepless_scc = [
        {"var": "a", "step": MAX_HORIZON, "negated": False},
        {"var": "a", "step": MAX_HORIZON, "negated": True},
        {"var": "b", "step": MAX_HORIZON, "negated": False},
        {"var": "b", "step": MAX_HORIZON, "negated": True},
    ]
    bounded_cert: dict[str, Any] = {
        "theory": "temporal_clause_logic",
        "propositions": ["a", "b"],
        "horizon": MAX_HORIZON,
        "clauses": stepless_clauses,
        "Model": None,
        "true_count": None,
        "sat": False,
        "name": None,
        "twin_path": None,
        "uniqueness_by": None,
        "contradiction_var": "a",
        "contradiction_step": MAX_HORIZON,
        "contradiction_scc": stepless_scc,
        "unsat_reason": "contradiction",
        "sat_certificate": None,
        "unsat_certificate": {
            "type": "contradiction",
            "var": "a",
            "step": MAX_HORIZON,
            "scc": stepless_scc,
            "proof": f"stepless contradiction at step {MAX_HORIZON}",
        },
        "n": 2,
        "solver_agreement": "NetworkX",
    }
    t1 = time.monotonic()
    CertifiedTemporalClauseLogicSpec.model_validate(bounded_cert)
    elapsed_cert = time.monotonic() - t1
    assert elapsed_cert < 1.0, f"bounded certified validation took {elapsed_cert:.3f}s"

    for bad_horizon in (MAX_HORIZON + 1, 10**9):
        with pytest.raises(ValidationError):
            TemporalClauseLogicSpec.model_validate(
                {
                    "theory": "temporal_clause_logic",
                    "propositions": ["a", "b"],
                    "horizon": bad_horizon,
                    "clauses": stepless_clauses,
                }
            )
        with pytest.raises(ValidationError):
            CertifiedTemporalClauseLogicSpec.model_validate(
                {**bounded_cert, "horizon": bad_horizon}
            )


# ---------------------------------------------------------------------------
# Group 2e: Defense-in-depth backstops via object.__setattr__
# ---------------------------------------------------------------------------


def test_defense_in_depth_backstops() -> None:
    class FakeClause(BaseModel):
        type: str = "custom"

    spec = CertifiedTemporalClauseLogicSpec.model_validate(_CERTIFIED_BASE)
    object.__setattr__(spec, "clauses", [FakeClause()])
    with pytest.raises(ValueError, match="unsupported clause type"):
        spec._check_authoring_invariants()  # type: ignore[operator]
    with pytest.raises(ValueError, match="unsupported clause type"):
        spec._check_certified_invariants()  # type: ignore[operator]

    unsat_spec = CertifiedTemporalClauseLogicSpec.model_validate(_CERTIFIED_UNSAT_BASE)
    object.__setattr__(unsat_spec, "clauses", [FakeClause()])
    with pytest.raises(ValueError, match="unsupported clause type"):
        unsat_spec._check_unsat_scc()

    imp_spec = TemporalClauseLogicSpec.model_validate(_authoring())
    imp_clause = imp_spec.clauses[2]
    assert isinstance(imp_clause, ImplicationClause)
    object.__setattr__(imp_clause, "cons", ClauseLiteral(var="c", negated=True))
    with pytest.raises(ValueError, match="mix stepped and stepless"):
        imp_spec._check_clauses_schema()


# ---------------------------------------------------------------------------
# Group 2f: Generator round-trip
# ---------------------------------------------------------------------------


def test_generator_synthesize_pair_validates_with_certified_model() -> None:
    sat_spec, unsat_spec = synthesize_pair(seed=42)
    CertifiedTemporalClauseLogicSpec.model_validate(sat_spec)
    CertifiedTemporalClauseLogicSpec.model_validate(unsat_spec)

    large_sat, large_unsat = synthesize_pair(n=4, horizon=4, seed=3)
    assert large_sat["n"] * (large_sat["horizon"] + 1) > BF_CAP
    CertifiedTemporalClauseLogicSpec.model_validate(large_sat)
    CertifiedTemporalClauseLogicSpec.model_validate(large_unsat)


# ---------------------------------------------------------------------------
# Group 3: Optional generated and catalog sweeps (skip cleanly if absent)
# ---------------------------------------------------------------------------

_GENERATED_DIR = _ROOT / "generated" / "temporal_clause_logic"
_GENERATED_FILES = (
    sorted(_GENERATED_DIR.glob("*.json")) if _GENERATED_DIR.exists() else []
)


@pytest.mark.parametrize(
    "path",
    _GENERATED_FILES if _GENERATED_FILES else [pytest.param(None, id="absent")],
)
def test_generated_files_validate_if_present(path: Path | None) -> None:
    if path is None:
        pytest.skip("generated/temporal_clause_logic/*.json not present")
    data = json.loads(path.read_text(encoding="utf-8"))
    CertifiedTemporalClauseLogicSpec.model_validate(data)


_CATALOG = _ROOT / "catalogs" / "temporal_clause_logic" / "canonical.json"
_catalog_entries: list[dict[str, Any]] = (
    json.loads(_CATALOG.read_text(encoding="utf-8")) if _CATALOG.exists() else []
)


def test_catalog_entries_discovery() -> None:
    if not _CATALOG.exists():
        pytest.skip("catalogs/temporal_clause_logic/canonical.json not yet built (Step 7)")
    assert len(_catalog_entries) > 0, (
        "catalogs/temporal_clause_logic/canonical.json exists but is empty"
    )


@pytest.mark.parametrize(
    "entry",
    _catalog_entries,
    ids=[e.get("name", f"entry_{i}") for i, e in enumerate(_catalog_entries)],
)
def test_catalog_entry_validates(entry: dict[str, Any]) -> None:
    CertifiedTemporalClauseLogicSpec.model_validate(entry)
    ok, reason = verify_candidate(entry)
    assert ok, reason
    assert verifier.verify(entry, require_cert=True) is True


# ---------------------------------------------------------------------------
# Group 4: Explicit semantic disambiguation (TemporalClauseLogicSemantics)
# ---------------------------------------------------------------------------


def test_semantics_defaults_when_absent_and_matches_explicit() -> None:
    legacy_auth = TemporalClauseLogicSpec.model_validate(_authoring())
    assert legacy_auth.semantics.horizon_steps_inclusive is True
    assert legacy_auth.semantics.stepless_quantification == "forall_steps_0_to_horizon"
    assert legacy_auth.semantics.implication_direction == "ante_implies_cons"

    explicit_sem = {
        "horizon_steps_inclusive": True,
        "stepless_quantification": "forall_steps_0_to_horizon",
        "implication_direction": "ante_implies_cons",
    }
    explicit_auth = TemporalClauseLogicSpec.model_validate(
        {**_authoring(), "semantics": explicit_sem}
    )
    assert explicit_auth.semantics == legacy_auth.semantics

    cert_legacy = CertifiedTemporalClauseLogicSpec.model_validate(_CERTIFIED_BASE)
    assert cert_legacy.semantics == explicit_auth.semantics

    cert_unsat_legacy = CertifiedTemporalClauseLogicSpec.model_validate(_CERTIFIED_UNSAT_BASE)
    assert cert_unsat_legacy.semantics == explicit_auth.semantics


@pytest.mark.parametrize(
    "bad_sem",
    [
        {"horizon_steps_inclusive": False},
        {"horizon_steps_inclusive": 1},
        {"horizon_steps_inclusive": "true"},
        {"stepless_quantification": "exists_step"},
        {"stepless_quantification": 1},
        {"stepless_quantification": True},
        {"implication_direction": "cons_implies_ante"},
        {"implication_direction": 1},
        {"implication_direction": False},
        {"unknown_rule": True},
    ],
)
def test_semantics_rejects_contradictory_or_non_canonical_values(bad_sem: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        TemporalClauseLogicSpec.model_validate({**_authoring(), "semantics": bad_sem})
    with pytest.raises(ValidationError):
        CertifiedTemporalClauseLogicSpec.model_validate({**_CERTIFIED_BASE, "semantics": bad_sem})
    with pytest.raises(ValidationError):
        TemporalClauseLogicSemantics.model_validate(bad_sem)


def test_macro_dag_legacy_t32_units_remain_valid() -> None:
    macro_dir = _ROOT / "generated" / "macro_dag"
    checked = 0
    for path in sorted(macro_dir.glob("*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        for unit_spec in doc.get("unit_specs", {}).values():
            if unit_spec.get("theory") == "temporal_clause_logic":
                TemporalClauseLogicSpec.model_validate(unit_spec)
                checked += 1
    assert checked >= 2


def test_horizon_bounds_across_models_dedup_unsat_grading_and_prose() -> None:
    from prose.prose_params import ProseParameters
    from prose.renderers.temporal_clause_logic import render
    from theories.dedup import (
        _canonicalize_temporal_clause,
        _wl_temporal_clause_logic,
        canonicalize_spec,
        fingerprint_spec,
    )
    from theories.macro_dag_certified import CertifiedMacroDAGSpec
    from theories.temporal_clause_logic.valid_state import MAX_HORIZON
    from theories.unsat_grading import (
        _build_temporal_implication_edges,
        _extract_temporal_clause_logic_cert,
        verify_unsat_certificate,
    )

    repro_base: dict[str, Any] = {
        "theory": "temporal_clause_logic",
        "propositions": ["p"],
        "clauses": [{"type": "assertion", "lit": {"var": "p", "negated": False}}],
    }

    with pytest.raises(ValidationError, match="MAX_HORIZON"):
        TemporalClauseLogicSatCertificate.model_validate(
            {
                "type": "truth_assignment",
                "assignment": {"p": [True] * (MAX_HORIZON + 2)},
            }
        )

    sat_record = {
        "Model": {"p": [True] * (MAX_HORIZON + 1)},
        "true_count": MAX_HORIZON + 1,
        "uniqueness_by": "generator_admission",
        "contradiction_var": None,
        "contradiction_step": None,
        "contradiction_scc": None,
        "unsat_reason": None,
        "sat_certificate": {
            "type": "truth_assignment",
            "assignment": {"p": [True] * (MAX_HORIZON + 1)},
        },
        "unsat_certificate": None,
    }
    for bad_horizon in (MAX_HORIZON + 1, 10**6, True):
        macro_doc = {
            "format": "macro_dag",
            "sat": True,
            "edges": [],
            "unit_specs": {"u1:T3.2": {**repro_base, "horizon": bad_horizon}},
            "formal_records": {"u1:T3.2": sat_record},
        }
        with pytest.raises(ValidationError, match="horizon"):
            CertifiedMacroDAGSpec.model_validate(macro_doc)

    params = ProseParameters(distribution_level=0)
    dummy_cert = {
        "contradiction_var": "p",
        "step": 0,
        "path_to_neg": [],
        "path_to_pos": [],
    }
    dummy_oracle = {"var": "p", "step": 0}
    for bad_horizon in (MAX_HORIZON + 1, 10**6, 10**12, True):
        bad_spec = {**repro_base, "horizon": bad_horizon}
        t0 = time.perf_counter()
        with pytest.raises(ValueError, match="horizon"):
            canonicalize_spec(bad_spec)
        with pytest.raises(ValueError, match="horizon"):
            fingerprint_spec(bad_spec)
        with pytest.raises(ValueError, match="horizon"):
            _canonicalize_temporal_clause(repro_base["clauses"][0], bad_horizon)
        with pytest.raises(ValueError, match="horizon"):
            _wl_temporal_clause_logic(
                {"propositions": ["p"], "horizon": bad_horizon, "clauses": []}
            )
        with pytest.raises(ValueError, match="horizon"):
            verify_unsat_certificate("temporal_clause_logic", bad_spec, dummy_cert)
        with pytest.raises(ValueError, match="horizon"):
            _extract_temporal_clause_logic_cert(bad_spec, dummy_oracle)
        with pytest.raises(ValueError, match="horizon"):
            _build_temporal_implication_edges(repro_base["clauses"], bad_horizon)
        with pytest.raises(ValueError, match="horizon"):
            render(bad_spec, params, {"p": "p"})
        assert time.perf_counter() - t0 < 0.5

    max_spec = {**repro_base, "horizon": MAX_HORIZON}
    TemporalClauseLogicSpec.model_validate(max_spec)
    canon = canonicalize_spec(max_spec)
    assert canon["horizon"] == MAX_HORIZON
    assert fingerprint_spec(max_spec).exact_hash
    rendered = render(max_spec, params, {"p": "p"})
    assert str(MAX_HORIZON) in rendered


def test_step_bounds_and_macro_dag_record_alignment_and_oracle_extract() -> None:
    from theories.macro_dag_certified import CertifiedMacroDAGSpec
    from theories.temporal_clause_logic.valid_state import MAX_HORIZON
    from theories.unsat_grading import extract_oracle_unsat_certificate

    # Accept MAX_HORIZON on step / contradiction_step
    assert ClauseLiteral.model_validate(
        {"var": "p", "negated": False, "step": MAX_HORIZON}
    ).step == MAX_HORIZON
    assert TimeStampedLiteral.model_validate(
        {"var": "p", "step": MAX_HORIZON, "negated": False}
    ).step == MAX_HORIZON
    max_scc = [
        {"var": "p", "step": MAX_HORIZON, "negated": False},
        {"var": "p", "step": MAX_HORIZON, "negated": True},
    ]
    max_unsat_cert = {
        "type": "contradiction",
        "var": "p",
        "step": MAX_HORIZON,
        "scc": max_scc,
        "proof": f"contradiction at step {MAX_HORIZON}",
    }
    assert TemporalClauseLogicUnsatCertificate.model_validate(max_unsat_cert).step == MAX_HORIZON
    assert TemporalClauseLogicUnitResult.model_validate(
        {
            "Model": None,
            "true_count": None,
            "uniqueness_by": None,
            "contradiction_var": "p",
            "contradiction_step": MAX_HORIZON,
            "contradiction_scc": max_scc,
            "unsat_reason": "contradiction",
            "sat_certificate": None,
            "unsat_certificate": max_unsat_cert,
        }
    ).contradiction_step == MAX_HORIZON

    # Reject MAX_HORIZON + 1 and 10**9 on all four models
    for bad_step in (MAX_HORIZON + 1, 10**9):
        with pytest.raises(ValidationError):
            ClauseLiteral.model_validate(
                {"var": "p", "negated": False, "step": bad_step}
            )
        with pytest.raises(ValidationError):
            TimeStampedLiteral.model_validate(
                {"var": "p", "step": bad_step, "negated": False}
            )
        bad_scc = [
            {"var": "p", "step": bad_step, "negated": False},
            {"var": "p", "step": bad_step, "negated": True},
        ]
        bad_cert = {
            "type": "contradiction",
            "var": "p",
            "step": bad_step,
            "scc": bad_scc,
            "proof": "bad step",
        }
        with pytest.raises(ValidationError):
            TemporalClauseLogicUnsatCertificate.model_validate(bad_cert)
        with pytest.raises(ValidationError):
            TemporalClauseLogicUnitResult.model_validate(
                {
                    "Model": None,
                    "true_count": None,
                    "uniqueness_by": None,
                    "contradiction_var": "p",
                    "contradiction_step": bad_step,
                    "contradiction_scc": bad_scc,
                    "unsat_reason": "contradiction",
                    "sat_certificate": None,
                    "unsat_certificate": bad_cert,
                }
            )

    # CertifiedMacroDAGSpec rejects formal_records misaligned with spec horizon
    unit_spec = {
        "theory": "temporal_clause_logic",
        "propositions": ["p"],
        "horizon": 2,
        "clauses": [{"type": "assertion", "lit": {"var": "p", "negated": False}}],
    }
    for bad_cstep, expected_match in (
        (3, "exceeds horizon"),
        (10**9, f"less than or equal to {MAX_HORIZON}"),
    ):
        bad_scc = [
            {"var": "p", "step": bad_cstep, "negated": False},
            {"var": "p", "step": bad_cstep, "negated": True},
        ]
        bad_rec = {
            "Model": None,
            "true_count": None,
            "uniqueness_by": None,
            "contradiction_var": "p",
            "contradiction_step": bad_cstep,
            "contradiction_scc": bad_scc,
            "unsat_reason": "contradiction",
            "sat_certificate": None,
            "unsat_certificate": {
                "type": "contradiction",
                "var": "p",
                "step": bad_cstep,
                "scc": bad_scc,
                "proof": "step exceeds horizon",
            },
        }
        with pytest.raises(ValidationError, match=expected_match):
            CertifiedMacroDAGSpec.model_validate(
                {
                    "format": "macro_dag",
                    "sat": False,
                    "edges": [],
                    "unit_specs": {"u1:T3.2": unit_spec},
                    "formal_records": {"u1:T3.2": bad_rec},
                }
            )

    # SCC literal step > horizon while contradiction_step <= horizon
    valid_scc = [
        {"var": "p", "step": 0, "negated": False},
        {"var": "p", "step": 0, "negated": True},
        {"var": "p", "step": 3, "negated": False},
        {"var": "p", "step": 3, "negated": True},
    ]
    scc_rec = {
        "Model": None,
        "true_count": None,
        "uniqueness_by": None,
        "contradiction_var": "p",
        "contradiction_step": 0,
        "contradiction_scc": valid_scc,
        "unsat_reason": "contradiction",
        "sat_certificate": None,
        "unsat_certificate": {
            "type": "contradiction",
            "var": "p",
            "step": 0,
            "scc": valid_scc,
            "proof": "scc step exceeds horizon",
        },
    }
    with pytest.raises(ValidationError, match="exceeds horizon"):
        CertifiedMacroDAGSpec.model_validate(
            {
                "format": "macro_dag",
                "sat": False,
                "edges": [],
                "unit_specs": {"u1:T3.2": unit_spec},
                "formal_records": {"u1:T3.2": scc_rec},
            }
        )

    # SAT Model trajectory length != horizon + 1
    bad_model_rec = {
        "Model": {"p": [True, True]},
        "true_count": 2,
        "uniqueness_by": "generator_admission",
        "contradiction_var": None,
        "contradiction_step": None,
        "contradiction_scc": None,
        "unsat_reason": None,
        "sat_certificate": {
            "type": "truth_assignment",
            "assignment": {"p": [True, True]},
        },
        "unsat_certificate": None,
    }
    with pytest.raises(ValidationError, match="does not match horizon \\+ 1"):
        CertifiedMacroDAGSpec.model_validate(
            {
                "format": "macro_dag",
                "sat": True,
                "edges": [],
                "unit_specs": {"u1:T3.2": unit_spec},
                "formal_records": {"u1:T3.2": bad_model_rec},
            }
        )

    # extract_oracle_unsat_certificate rejects horizon > MAX_HORIZON
    for bad_horizon in (MAX_HORIZON + 1, 10**6, 10**12):
        bad_spec = {**unit_spec, "horizon": bad_horizon}
        with pytest.raises(ValueError, match="horizon"):
            extract_oracle_unsat_certificate(
                "temporal_clause_logic",
                bad_spec,
                formal_record={"unsat_certificate": {"var": "p", "step": 0}},
            )


def test_macro_dag_post_coercion_bypasses_and_isolated_horizon_checks() -> None:
    from theories.macro_dag_certified import (
        CertifiedMacroDAGSpec,
        _validate_temporal_clause_logic_record_against_horizon,
    )
    from theories.temporal_clause_logic.valid_state import MAX_HORIZON

    unit_spec = {
        "theory": "temporal_clause_logic",
        "propositions": ["p"],
        "horizon": 2,
        "clauses": [{"type": "assertion", "lit": {"var": "p", "negated": False}}],
    }

    # 1. Tuple trajectories coerced to list must still fail horizon alignment
    tuple_sat_rec = {
        "Model": {"p": (True, True)},
        "true_count": 2,
        "uniqueness_by": "generator_admission",
        "contradiction_var": None,
        "contradiction_step": None,
        "contradiction_scc": None,
        "unsat_reason": None,
        "sat_certificate": {
            "type": "truth_assignment",
            "assignment": {"p": (True, True)},
        },
        "unsat_certificate": None,
    }
    with pytest.raises(ValidationError, match="does not match horizon \\+ 1"):
        CertifiedMacroDAGSpec.model_validate(
            {
                "format": "macro_dag",
                "sat": True,
                "edges": [],
                "unit_specs": {"u1:T3.2": unit_spec},
                "formal_records": {"u1:T3.2": tuple_sat_rec},
            }
        )

    # 2. Tuple SCC containers coerced to list must still fail horizon step check
    tuple_scc = (
        {"var": "p", "step": 0, "negated": False},
        {"var": "p", "step": 0, "negated": True},
        {"var": "p", "step": 3, "negated": False},
        {"var": "p", "step": 3, "negated": True},
    )
    tuple_unsat_rec = {
        "Model": None,
        "true_count": None,
        "uniqueness_by": None,
        "contradiction_var": "p",
        "contradiction_step": 0,
        "contradiction_scc": tuple_scc,
        "unsat_reason": "contradiction",
        "sat_certificate": None,
        "unsat_certificate": {
            "type": "contradiction",
            "var": "p",
            "step": 0,
            "scc": tuple_scc,
            "proof": "tuple scc exceeds horizon",
        },
    }
    with pytest.raises(ValidationError, match="exceeds horizon"):
        CertifiedMacroDAGSpec.model_validate(
            {
                "format": "macro_dag",
                "sat": False,
                "edges": [],
                "unit_specs": {"u1:T3.2": unit_spec},
                "formal_records": {"u1:T3.2": tuple_unsat_rec},
            }
        )

    # 3. Pre-constructed BaseModel instances misaligned with horizon=2
    pre_sat_cert = TemporalClauseLogicSatCertificate(
        type="truth_assignment",
        assignment={"p": [True, True]},
    )
    pre_sat_rec = {
        "Model": {"p": [True, True]},
        "true_count": 2,
        "uniqueness_by": "generator_admission",
        "contradiction_var": None,
        "contradiction_step": None,
        "contradiction_scc": None,
        "unsat_reason": None,
        "sat_certificate": pre_sat_cert,
        "unsat_certificate": None,
    }
    with pytest.raises(ValidationError, match="does not match horizon \\+ 1"):
        CertifiedMacroDAGSpec.model_validate(
            {
                "format": "macro_dag",
                "sat": True,
                "edges": [],
                "unit_specs": {"u1:T3.2": unit_spec},
                "formal_records": {"u1:T3.2": pre_sat_rec},
            }
        )

    pre_scc = [
        TimeStampedLiteral(var="p", step=0, negated=False),
        TimeStampedLiteral(var="p", step=0, negated=True),
        TimeStampedLiteral(var="p", step=3, negated=False),
        TimeStampedLiteral(var="p", step=3, negated=True),
    ]
    pre_unsat_cert = TemporalClauseLogicUnsatCertificate(
        type="contradiction",
        var="p",
        step=0,
        scc=pre_scc,
        proof="pre-constructed scc exceeds horizon",
    )
    pre_unsat_rec = {
        "Model": None,
        "true_count": None,
        "uniqueness_by": None,
        "contradiction_var": "p",
        "contradiction_step": 0,
        "contradiction_scc": pre_scc,
        "unsat_reason": "contradiction",
        "sat_certificate": None,
        "unsat_certificate": pre_unsat_cert,
    }
    with pytest.raises(ValidationError, match="exceeds horizon"):
        CertifiedMacroDAGSpec.model_validate(
            {
                "format": "macro_dag",
                "sat": False,
                "edges": [],
                "unit_specs": {"u1:T3.2": unit_spec},
                "formal_records": {"u1:T3.2": pre_unsat_rec},
            }
        )

    # 4. Direct CertifiedTemporalClauseLogicSpec contradiction_step > MAX_HORIZON
    with pytest.raises(ValidationError):
        CertifiedTemporalClauseLogicSpec.model_validate(
            {**_CERTIFIED_UNSAT_BASE, "contradiction_step": MAX_HORIZON + 1}
        )

    # 5. Isolated branch tests via model_construct
    isolated_sat_cert = TemporalClauseLogicUnitResult.model_construct(
        Model=None,
        sat_certificate=pre_sat_cert,
        contradiction_step=None,
        contradiction_scc=None,
        unsat_certificate=None,
    )
    with pytest.raises(ValueError, match=r"sat_certificate\.assignment\['p'\]"):
        _validate_temporal_clause_logic_record_against_horizon(
            "u1:T3.2", 2, isolated_sat_cert
        )

    bad_step_cert = TemporalClauseLogicUnsatCertificate.model_construct(
        type="contradiction",
        var="p",
        step=3,
        scc=[
            TimeStampedLiteral(var="p", step=3, negated=False),
            TimeStampedLiteral(var="p", step=3, negated=True),
        ],
        proof="bad step",
    )
    isolated_unsat_step = TemporalClauseLogicUnitResult.model_construct(
        Model=None,
        sat_certificate=None,
        contradiction_step=None,
        contradiction_scc=None,
        unsat_certificate=bad_step_cert,
    )
    with pytest.raises(ValueError, match=r"unsat_certificate\.step"):
        _validate_temporal_clause_logic_record_against_horizon(
            "u1:T3.2", 2, isolated_unsat_step
        )

    isolated_unsat_scc = TemporalClauseLogicUnitResult.model_construct(
        Model=None,
        sat_certificate=None,
        contradiction_step=None,
        contradiction_scc=None,
        unsat_certificate=pre_unsat_cert,
    )
    with pytest.raises(ValueError, match=r"unsat_certificate\.scc\[2\]\.step"):
        _validate_temporal_clause_logic_record_against_horizon(
            "u1:T3.2", 2, isolated_unsat_scc
        )
