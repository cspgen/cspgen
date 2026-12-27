"""Adversarial regression tests for stored metadata validation parity across all 8 theories."""

from __future__ import annotations

import copy
import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pytest
from pydantic import ValidationError

from generators.pair_exclusion.backward_synthesizer import (
    _certify_sat,
    _certify_unsat,
)
from scripts.training.audit_dataset import audit_dataset
from theories.binary_clause_logic import (
    certifying_verifier as binary_clause_certifying_verifier,
)
from theories.binary_clause_logic import (
    verifier as binary_clause_verifier,
)
from theories.bipartite_vertex_cover import (
    certifying_verifier as bipartite_cover_certifying_verifier,
)
from theories.bipartite_vertex_cover import (
    verifier as bipartite_cover_verifier,
)
from theories.critical_path_scheduling import (
    certifying_verifier as critical_path_certifying_verifier,
)
from theories.critical_path_scheduling import (
    verifier as critical_path_verifier,
)
from theories.macro_dag_certified import CertifiedMacroDAGSpec
from theories.pair_exclusion import verifier as pair_exclusion_verifier
from theories.pair_exclusion.solver import PairExclusionTheory
from theories.pair_exclusion.spec_models import CertifiedPuzzleSpec
from theories.parallel_workflow_cover import (
    certifying_verifier as parallel_workflow_certifying_verifier,
)
from theories.parallel_workflow_cover import (
    verifier as parallel_workflow_verifier,
)
from theories.registry import THEORY_REGISTRY
from theories.step_precedence import verifier as step_precedence_verifier
from theories.temporal_clause_logic import (
    certifying_verifier as temporal_clause_certifying_verifier,
)
from theories.temporal_clause_logic import (
    verifier as temporal_clause_verifier,
)
from theories.weighted_exclusion import (
    certifying_verifier as weighted_exclusion_certifying_verifier,
)
from theories.weighted_exclusion import (
    verifier as weighted_exclusion_verifier,
)
from tools import verify_puzzle

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CATALOGS_DIR = _REPO_ROOT / "catalogs"
_MACRO_DAG_DIR = _REPO_ROOT / "generated" / "macro_dag"

_ALL_THEORIES = (
    "binary_clause_logic",
    "bipartite_vertex_cover",
    "critical_path_scheduling",
    "pair_exclusion",
    "parallel_workflow_cover",
    "step_precedence",
    "temporal_clause_logic",
    "weighted_exclusion",
)

_VERIFIERS = {
    "binary_clause_logic": binary_clause_verifier.verify,
    "bipartite_vertex_cover": bipartite_cover_verifier.verify,
    "critical_path_scheduling": critical_path_verifier.verify,
    "pair_exclusion": pair_exclusion_verifier.verify,
    "parallel_workflow_cover": parallel_workflow_verifier.verify,
    "step_precedence": step_precedence_verifier.verify,
    "temporal_clause_logic": temporal_clause_verifier.verify,
    "weighted_exclusion": weighted_exclusion_verifier.verify,
}

_CERTIFYING_VERIFIERS = {
    "binary_clause_logic": binary_clause_certifying_verifier.verify_candidate,
    "bipartite_vertex_cover": bipartite_cover_certifying_verifier.verify_candidate,
    "critical_path_scheduling": critical_path_certifying_verifier.verify_candidate,
    "parallel_workflow_cover": parallel_workflow_certifying_verifier.verify_candidate,
    "temporal_clause_logic": temporal_clause_certifying_verifier.verify_candidate,
    "weighted_exclusion": weighted_exclusion_certifying_verifier.verify_candidate,
}

_INVALID_COUNT_VALUES: tuple[Any, ...] = (
    True,
    False,
    -1,
    0,
    1.5,
    float("nan"),
    float("inf"),
    float("-inf"),
    "2",
    [],
    {},
)


def _verify_registry(theory: str, spec: dict[str, Any]) -> bool:
    verifier = cast(Callable[..., bool], THEORY_REGISTRY[theory])
    return verifier(spec)


def _write_json_spec(tmp_path: Path, filename: str, payload: Any) -> Path:
    path = tmp_path / filename
    path.write_text(json.dumps(payload, allow_nan=True), encoding="utf-8")
    return path


def _wolf_goat_cabbage_base(capacity: int = 1) -> dict[str, Any]:
    objects = ["farmer", "wolf", "goat", "cabbage"]
    return {
        "theory": "pair_exclusion",
        "objects": objects,
        "escort": "farmer",
        "start": {item: "L" for item in objects},
        "goal": {item: "R" for item in objects},
        "predation": [["wolf", "goat"], ["goat", "cabbage"]],
        "capacity": capacity,
    }


def _star_three_base(capacity: int = 2) -> dict[str, Any]:
    objects = ["farmer", "hub", "leaf1", "leaf2", "leaf3"]
    return {
        "theory": "pair_exclusion",
        "objects": objects,
        "escort": "farmer",
        "start": {item: "L" for item in objects},
        "goal": {item: "R" for item in objects},
        "predation": [["hub", "leaf1"], ["hub", "leaf2"], ["hub", "leaf3"]],
        "capacity": capacity,
    }


def _empty_predation_base(n_prey: int = 1, capacity: int = 1) -> dict[str, Any]:
    objects = ["farmer"] + [f"item{i}" for i in range(n_prey)]
    return {
        "theory": "pair_exclusion",
        "objects": objects,
        "escort": "farmer",
        "start": {item: "L" for item in objects},
        "goal": {item: "R" for item in objects},
        "predation": [],
        "capacity": capacity,
    }


def _deadlocked_two_five_unsat_twin() -> dict[str, Any]:
    objects = ["escort", "h1", "h2", "s1", "s2", "s3", "s4", "s5"]
    predation = [
        [hub, sat]
        for hub in ("h1", "h2")
        for sat in ("s1", "s2", "s3", "s4", "s5")
    ]
    return {
        "theory": "pair_exclusion",
        "objects": objects,
        "escort": "escort",
        "start": {item: "L" for item in objects},
        "goal": {item: "R" for item in objects},
        "predation": predation,
        "capacity": 1,
    }


def _build_certified_specs() -> dict[str, tuple[dict[str, Any], dict[str, Any], int]]:
    """Return (sat_spec, unsat_spec, expected_n) for each of the 8 Core Suite theories."""
    binary_sat: dict[str, Any] = {
        "theory": "binary_clause_logic",
        "propositions": ["a", "b"],
        "clauses": [
            {"type": "assertion", "lit": {"var": "a", "negated": False}},
            {
                "type": "implication",
                "ante": {"var": "a", "negated": False},
                "cons": {"var": "b", "negated": False},
            },
        ],
        "n": 2,
        "sat": True,
        "Model": {"a": True, "b": True},
        "true_count": 2,
        "sat_certificate": {
            "type": "truth_assignment",
            "assignment": {"a": True, "b": True},
        },
        "uniqueness_by": "generator_admission",
    }
    binary_unsat: dict[str, Any] = {
        "theory": "binary_clause_logic",
        "propositions": ["a", "b"],
        "clauses": [
            {"type": "assertion", "lit": {"var": "a", "negated": False}},
            {"type": "assertion", "lit": {"var": "a", "negated": True}},
        ],
        "n": 2,
        "sat": False,
        "contradiction_var": "a",
        "contradiction_scc": ["a", "\u00aca"],
        "unsat_reason": "contradiction",
        "unsat_certificate": {
            "type": "contradiction",
            "var": "a",
            "scc": ["a", "\u00aca"],
        },
    }

    bipartite_sat: dict[str, Any] = {
        "theory": "bipartite_vertex_cover",
        "vertices": ["u1", "v1", "v2"],
        "edges": [["u1", "v1"], ["u1", "v2"]],
        "k": 1,
        "n": 3,
        "tau": 1,
        "sat": True,
        "Vertex_cover": ["u1"],
        "sat_certificate": {"type": "vertex_cover", "cover": ["u1"]},
        "unsat_certificate": None,
    }
    bipartite_unsat: dict[str, Any] = {
        "theory": "bipartite_vertex_cover",
        "vertices": ["u1", "u2", "v1", "v2"],
        "edges": [["u1", "v1"], ["u2", "v2"]],
        "k": 1,
        "n": 4,
        "tau": 2,
        "sat": False,
        "Vertex_cover": None,
        "sat_certificate": None,
        "unsat_certificate": {
            "type": "matching",
            "tau": 2,
            "matching": [["u1", "v1"], ["u2", "v2"]],
        },
    }

    critical_sat: dict[str, Any] = {
        "theory": "critical_path_scheduling",
        "entities": ["a", "b"],
        "durations": {"a": 2, "b": 3},
        "dependencies": [["a", "b"]],
        "deadline": 5,
        "n": 2,
        "sat": True,
        "critical_path_length": 5,
        "critical_path": ["a", "b"],
        "Order": ["a", "b"],
        "sat_certificate": {
            "type": "schedule",
            "schedule": {"a": 0, "b": 2},
            "makespan": 5,
        },
        "unsat_certificate": None,
    }
    critical_unsat: dict[str, Any] = {
        "theory": "critical_path_scheduling",
        "entities": ["a", "b"],
        "durations": {"a": 2, "b": 3},
        "dependencies": [["a", "b"]],
        "deadline": 4,
        "n": 2,
        "sat": False,
        "critical_path_length": 5,
        "critical_path": ["a", "b"],
        "Order": None,
        "sat_certificate": None,
        "unsat_certificate": {
            "type": "deadline_exceeded",
            "critical_path": ["a", "b"],
            "critical_path_duration": 5,
            "proof": "critical path exceeds deadline",
        },
    }

    pair_theory = PairExclusionTheory()
    wgc_sat_base = _wolf_goat_cabbage_base(capacity=1)
    pair_sat = _certify_sat(wgc_sat_base, pair_theory.solve(wgc_sat_base), theory=pair_theory)
    pair_unsat_base = _deadlocked_two_five_unsat_twin()
    pair_unsat = _certify_unsat(pair_unsat_base)

    workflow_sat: dict[str, Any] = {
        "theory": "parallel_workflow_cover",
        "entities": ["a", "b"],
        "dependencies": [["a", "b"]],
        "workers": 1,
        "n": 2,
        "sat": True,
        "Antichain_size": 1,
        "Antichain_members": ["a"],
        "Chain_cover": [["a", "b"]],
        "Order": ["a", "b"],
        "sat_certificate": {"type": "chain_cover", "cover": [["a", "b"]]},
        "unsat_certificate": None,
    }
    workflow_unsat: dict[str, Any] = {
        "theory": "parallel_workflow_cover",
        "entities": ["a", "b"],
        "dependencies": [],
        "workers": 1,
        "n": 2,
        "sat": False,
        "Antichain_size": 2,
        "Antichain_members": ["a", "b"],
        "Chain_cover": None,
        "Order": None,
        "sat_certificate": None,
        "unsat_certificate": {
            "type": "antichain",
            "members": ["a", "b"],
            "proof": "pairwise incomparable tasks exceed workers",
        },
    }

    precedence_sat: dict[str, Any] = {
        "theory": "step_precedence",
        "entities": ["a", "b"],
        "dependencies": [["a", "b"]],
        "n": 2,
        "sat": True,
        "is_dag": True,
        "sat_certificate": "SAT",
        "N_ord": 1,
        "longest_path_hops": 1,
        "Order": ["a", "b"],
        "unsat_certificate": None,
    }
    precedence_unsat: dict[str, Any] = {
        "theory": "step_precedence",
        "entities": ["a", "b"],
        "dependencies": [["a", "b"], ["b", "a"]],
        "n": 2,
        "sat": False,
        "is_dag": False,
        "sat_certificate": None,
        "N_ord": None,
        "longest_path_hops": None,
        "Order": None,
        "unsat_certificate": {"type": "cycle", "cycle": [["a", "b"], ["b", "a"]]},
    }

    temporal_sat: dict[str, Any] = {
        "theory": "temporal_clause_logic",
        "propositions": ["a", "b"],
        "horizon": 1,
        "clauses": [
            {"type": "assertion", "lit": {"var": "a", "negated": False}},
            {
                "type": "implication",
                "ante": {"var": "a", "negated": False},
                "cons": {"var": "b", "negated": False},
            },
        ],
        "n": 2,
        "sat": True,
        "Model": {"a": [True, True], "b": [True, True]},
        "true_count": 4,
        "sat_certificate": {
            "type": "truth_assignment",
            "assignment": {"a": [True, True], "b": [True, True]},
        },
        "uniqueness_by": "generator_admission",
    }
    temporal_unsat: dict[str, Any] = {
        "theory": "temporal_clause_logic",
        "propositions": ["a", "b"],
        "horizon": 1,
        "clauses": [
            {"type": "assertion", "lit": {"var": "a", "negated": False, "step": 0}},
            {"type": "assertion", "lit": {"var": "a", "negated": True, "step": 0}},
        ],
        "n": 2,
        "sat": False,
        "contradiction_var": "a",
        "contradiction_step": 0,
        "contradiction_scc": [
            {"var": "a", "step": 0, "negated": False},
            {"var": "a", "step": 0, "negated": True},
        ],
        "unsat_reason": "contradiction",
        "unsat_certificate": {
            "type": "contradiction",
            "var": "a",
            "step": 0,
            "scc": [
                {"var": "a", "step": 0, "negated": False},
                {"var": "a", "step": 0, "negated": True},
            ],
            "proof": "a@0 and not-a@0 share an SCC",
        },
    }

    weighted_sat: dict[str, Any] = {
        "theory": "weighted_exclusion",
        "entities": ["a", "b"],
        "conflicts": [["a", "b"]],
        "weights": {"a": 1, "b": 2},
        "budget": 1,
        "n": 2,
        "sat": True,
        "bipartition": [["a"], ["b"]],
        "cut_weight": 1,
        "cover": ["a"],
        "flow_dict": {"a": {"b": 1}, "b": {}},
        "sat_certificate": "SAT",
        "unsat_certificate": None,
    }
    weighted_unsat: dict[str, Any] = {
        "theory": "weighted_exclusion",
        "entities": ["a", "b"],
        "conflicts": [["a", "b"]],
        "weights": {"a": 2, "b": 3},
        "budget": 1,
        "n": 2,
        "sat": False,
        "bipartition": [["a"], ["b"]],
        "cut_weight": 2,
        "cover": None,
        "cut_partition": [[], ["a", "b"]],
        "flow_dict": {"a": {"b": 2}, "b": {}},
        "sat_certificate": None,
        "unsat_certificate": {
            "type": "min_cut",
            "cut_weight": 2,
            "bipartition": [["a"], ["b"]],
            "cut_partition": [[], ["a", "b"]],
            "flow_dict": {"a": {"b": 2}, "b": {}},
            "proof": "min cut 2 exceeds budget 1",
            "argument": "flow of value 2 saturates vertex a",
        },
    }

    return {
        "binary_clause_logic": (binary_sat, binary_unsat, 2),
        "bipartite_vertex_cover": (bipartite_sat, bipartite_unsat, 3),
        "critical_path_scheduling": (critical_sat, critical_unsat, 2),
        "pair_exclusion": (pair_sat, pair_unsat, 3),
        "parallel_workflow_cover": (workflow_sat, workflow_unsat, 2),
        "step_precedence": (precedence_sat, precedence_unsat, 2),
        "temporal_clause_logic": (temporal_sat, temporal_unsat, 2),
        "weighted_exclusion": (weighted_sat, weighted_unsat, 2),
    }


_CERTIFIED_SPECS = _build_certified_specs()


@pytest.mark.parametrize("theory", _ALL_THEORIES)
@pytest.mark.parametrize("branch", ("sat", "unsat"))
@pytest.mark.parametrize("n_mode", ("valid", "omitted", "none"))
def test_all_theories_accept_valid_omitted_and_none_n(
    theory: str,
    branch: str,
    n_mode: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    sat_spec, unsat_spec, _ = _CERTIFIED_SPECS[theory]
    spec = copy.deepcopy(sat_spec if branch == "sat" else unsat_spec)
    if n_mode == "omitted":
        spec.pop("n", None)
    elif n_mode == "none":
        spec["n"] = None

    assert _verify_registry(theory, spec) is True
    assert _VERIFIERS[theory](spec, require_cert=False) is True
    assert _VERIFIERS[theory](spec, require_cert=True) is True

    if theory in _CERTIFYING_VERIFIERS:
        ok, reason = _CERTIFYING_VERIFIERS[theory](spec)
        assert ok is True, reason
        assert reason == ""

    spec_path = _write_json_spec(tmp_path, f"{theory}_{branch}_{n_mode}.json", spec)
    assert verify_puzzle.main([str(spec_path)]) == 0
    capsys.readouterr()
    assert verify_puzzle.main(["--json", str(spec_path)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is True


@pytest.mark.parametrize("theory", _ALL_THEORIES)
def test_all_theories_reject_tampered_n(
    theory: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    sat_spec, unsat_spec, _ = _CERTIFIED_SPECS[theory]
    _count_keys = {
        "bipartite_vertex_cover": ("vertices", 0),
        "pair_exclusion": ("objects", -1),
        "binary_clause_logic": ("propositions", 0),
        "temporal_clause_logic": ("propositions", 0),
    }
    items_key, delta = _count_keys.get(theory, ("entities", 0))
    for branch_spec in (sat_spec, unsat_spec):
        branch_n = len(branch_spec[items_key]) + delta
        branch_tampered = (
            *_INVALID_COUNT_VALUES,
            float(branch_n),
            branch_n - 1,
            branch_n + 1,
        )
        for bad_val in branch_tampered:
            spec = copy.deepcopy(branch_spec)
            spec["n"] = bad_val
            with pytest.raises(ValueError):
                _verify_registry(theory, spec)
            with pytest.raises(ValueError):
                _VERIFIERS[theory](spec, require_cert=False)

            if theory in _CERTIFYING_VERIFIERS:
                ok, reason = _CERTIFYING_VERIFIERS[theory](spec)
                assert ok is False
                assert isinstance(reason, str) and reason

    base_n = len(sat_spec[items_key]) + delta
    tampered_values = (
        *_INVALID_COUNT_VALUES,
        float(base_n),
        base_n - 1,
        base_n + 1,
    )
    for idx, bad_val in enumerate(tampered_values):
        spec = copy.deepcopy(sat_spec)
        spec["n"] = bad_val
        if theory == "critical_path_scheduling":
            with pytest.raises(ValueError):
                critical_path_certifying_verifier.verify_schedule(
                    {"a": 0, "b": 2}, spec
                )
            unsat_copy = copy.deepcopy(unsat_spec)
            unsat_copy["n"] = bad_val
            with pytest.raises(ValueError):
                critical_path_certifying_verifier.verify_unsat_path(
                    ["a", "b"], unsat_copy
                )

        if not (isinstance(bad_val, float) and not math.isfinite(bad_val)):
            spec_path = _write_json_spec(tmp_path, f"{theory}_bad_n_{idx}.json", spec)
            assert verify_puzzle.main([str(spec_path)]) == 1
            capsys.readouterr()
            assert verify_puzzle.main(["--json", str(spec_path)]) == 1
            report = json.loads(capsys.readouterr().out)
            assert report["ok"] is False

    # Also test NaN and Infinity serialized in JSON text for verify_puzzle CLI.
    for token in ("NaN", "Infinity", "-Infinity"):
        raw_text = json.dumps(sat_spec).replace(f'"n": {base_n}', f'"n": {token}')
        spec_path = tmp_path / f"{theory}_bad_n_{token}.json"
        spec_path.write_text(raw_text, encoding="utf-8")
        assert verify_puzzle.main([str(spec_path)]) == 1


def test_true_equals_one_rejected_on_single_element_specs() -> None:
    single_element_specs: list[tuple[str, dict[str, Any]]] = [
        (
            "step_precedence",
            {"theory": "step_precedence", "entities": ["a"], "dependencies": [], "n": True},
        ),
        (
            "critical_path_scheduling",
            {
                "theory": "critical_path_scheduling",
                "entities": ["a"],
                "durations": {"a": 1},
                "dependencies": [],
                "deadline": 2,
                "n": True,
            },
        ),
        (
            "parallel_workflow_cover",
            {
                "theory": "parallel_workflow_cover",
                "entities": ["a"],
                "dependencies": [],
                "workers": 1,
                "n": True,
            },
        ),
        (
            "binary_clause_logic",
            {
                "theory": "binary_clause_logic",
                "propositions": ["a"],
                "clauses": [{"type": "assertion", "lit": {"var": "a", "negated": False}}],
                "n": True,
            },
        ),
        (
            "temporal_clause_logic",
            {
                "theory": "temporal_clause_logic",
                "propositions": ["a"],
                "horizon": 1,
                "clauses": [{"type": "assertion", "lit": {"var": "a", "negated": False}}],
                "n": True,
            },
        ),
        (
            "pair_exclusion",
            {**_empty_predation_base(n_prey=1, capacity=1), "n": True, "alcuin": True},
        ),
    ]
    for theory, spec in single_element_specs:
        with pytest.raises(ValueError):
            _verify_registry(theory, spec)
        with pytest.raises(ValueError):
            _VERIFIERS[theory](spec, require_cert=False)
        if theory in _CERTIFYING_VERIFIERS:
            ok, reason = _CERTIFYING_VERIFIERS[theory](spec)
            assert ok is False
            assert isinstance(reason, str) and reason

    pair_only_alcuin = {**_empty_predation_base(n_prey=1, capacity=1), "n": 1, "alcuin": True}
    with pytest.raises(ValueError):
        _verify_registry("pair_exclusion", pair_only_alcuin)

    pair_theory = PairExclusionTheory()
    empty_one_base = _empty_predation_base(n_prey=1, capacity=1)
    empty_one_cert = _certify_sat(
        empty_one_base, pair_theory.solve(empty_one_base), theory=pair_theory
    )
    with pytest.raises(ValidationError, match="not bool"):
        CertifiedPuzzleSpec.model_validate({**copy.deepcopy(empty_one_cert), "n": True})
    with pytest.raises(ValidationError, match="not bool"):
        CertifiedPuzzleSpec.model_validate({**copy.deepcopy(empty_one_cert), "alcuin": True})


def test_pair_exclusion_total_object_count_metadata(tmp_path: Path) -> None:
    pair_sat, _, _ = _CERTIFIED_SPECS["pair_exclusion"]
    expected_total = len(pair_sat["objects"])
    bad_totals = (
        *_INVALID_COUNT_VALUES,
        2.0,
        float(expected_total),
        expected_total - 1,
        expected_total + 1,
    )
    for idx, bad_val in enumerate(bad_totals):
        tampered = copy.deepcopy(pair_sat)
        tampered["N"] = bad_val
        with pytest.raises(ValueError):
            pair_exclusion_verifier.verify(tampered)
        with pytest.raises(ValueError):
            _verify_registry("pair_exclusion", tampered)
        with pytest.raises(ValidationError):
            CertifiedPuzzleSpec.model_validate(tampered)
        if not (isinstance(bad_val, float) and not math.isfinite(bad_val)):
            path = _write_json_spec(tmp_path, f"pair_bad_total_{idx}.json", tampered)
            assert verify_puzzle.main([str(path)]) == 1


def test_pair_exclusion_alcuin_solvable_and_regime_metadata(tmp_path: Path) -> None:
    pair_sat, pair_unsat, _ = _CERTIFIED_SPECS["pair_exclusion"]

    for bad_alcuin in (
        True,
        False,
        -1,
        0,
        1.0,
        1.5,
        float("nan"),
        float("inf"),
        "1",
    ):
        tampered = copy.deepcopy(pair_sat)
        tampered["alcuin"] = bad_alcuin
        with pytest.raises(ValueError):
            pair_exclusion_verifier.verify(tampered)
        with pytest.raises(ValidationError):
            CertifiedPuzzleSpec.model_validate(tampered)

    # Consistent values pass.
    assert pair_exclusion_verifier.verify(pair_sat) is True
    assert pair_exclusion_verifier.verify(pair_unsat) is True

    # Inconsistent integer alcuin values return False (never raise) in verifier.verify.
    wgc_bad_alcuin = {**copy.deepcopy(pair_sat), "alcuin": 2}
    assert pair_exclusion_verifier.verify(wgc_bad_alcuin) is False

    star_sat = _star_three_base(capacity=2)
    assert pair_exclusion_verifier.verify({**star_sat, "alcuin": 2, "solvable_at_tau": False}) is True
    assert pair_exclusion_verifier.verify({**star_sat, "alcuin": 1}) is False
    assert pair_exclusion_verifier.verify({**star_sat, "solvable_at_tau": True}) is False

    empty_sat = _empty_predation_base(n_prey=2, capacity=1)
    assert pair_exclusion_verifier.verify({**empty_sat, "alcuin": 1, "solvable_at_tau": True}) is True
    assert pair_exclusion_verifier.verify({**empty_sat, "alcuin": 2}) is False

    koenig_bad_alcuin = {**copy.deepcopy(pair_unsat), "alcuin": 99}
    assert pair_exclusion_verifier.verify(koenig_bad_alcuin) is False
    with pytest.raises(ValidationError):
        CertifiedPuzzleSpec.model_validate(koenig_bad_alcuin)

    # CertifiedPuzzleSpec rejects bool/float and cross-field alcuin/solvable/regime conflicts.
    wgc_bool_alcuin = {**copy.deepcopy(pair_sat), "alcuin": True}
    with pytest.raises(ValidationError, match="not bool"):
        CertifiedPuzzleSpec.model_validate(wgc_bool_alcuin)
    with pytest.raises(ValidationError):
        CertifiedPuzzleSpec.model_validate({**copy.deepcopy(pair_sat), "alcuin": 1.0})
    with pytest.raises(ValidationError):
        CertifiedPuzzleSpec.model_validate({**copy.deepcopy(pair_sat), "alcuin": 2})
    with pytest.raises(ValidationError):
        CertifiedPuzzleSpec.model_validate(
            {**copy.deepcopy(pair_sat), "alcuin": 2, "solvable_at_tau": True}
        )
    with pytest.raises(ValidationError):
        CertifiedPuzzleSpec.model_validate(
            {**copy.deepcopy(pair_sat), "alcuin": None, "solvable_at_tau": False}
        )
    with pytest.raises(ValidationError):
        CertifiedPuzzleSpec.model_validate(
            {**copy.deepcopy(pair_sat), "regime": "unsolvable"}
        )

    pair_theory = PairExclusionTheory()
    tau_zero_cap1_base = _empty_predation_base(n_prey=2, capacity=1)
    tau_zero_cap1 = _certify_sat(
        tau_zero_cap1_base, pair_theory.solve(tau_zero_cap1_base), theory=pair_theory
    )
    assert tau_zero_cap1["alcuin"] == 1
    assert tau_zero_cap1["solvable_at_tau"] is True
    with pytest.raises(ValidationError):
        CertifiedPuzzleSpec.model_validate(
            {**copy.deepcopy(tau_zero_cap1), "alcuin": None, "solvable_at_tau": False}
        )
    with pytest.raises(ValidationError, match="tau == 0"):
        CertifiedPuzzleSpec.model_validate(
            {**copy.deepcopy(tau_zero_cap1), "regime": "unsolvable"}
        )

    tau_zero_cap2_base = _empty_predation_base(n_prey=2, capacity=2)
    tau_zero_cap2 = _certify_sat(
        tau_zero_cap2_base, pair_theory.solve(tau_zero_cap2_base), theory=pair_theory
    )
    assert tau_zero_cap2["alcuin"] == 1
    assert tau_zero_cap2["solvable_at_tau"] is True
    assert tau_zero_cap2["regime"] == "split"
    assert pair_exclusion_verifier.verify(tau_zero_cap2) is True

    # Non-standard boundary checks on alcuin and solvable_at_tau.
    non_std_tau0 = {
        **_empty_predation_base(n_prey=2, capacity=1),
        "start": {"farmer": "L", "item0": "L", "item1": "R"},
        "goal": {"farmer": "R", "item0": "R", "item1": "R"},
        "alcuin": 1,
    }
    assert pair_exclusion_verifier.verify(non_std_tau0) is True
    assert pair_exclusion_verifier.verify({**non_std_tau0, "alcuin": 2}) is False
    assert pair_exclusion_verifier.verify({**non_std_tau0, "solvable_at_tau": False}) is False

    # Non-standard K_{1,3} where only the hub moves (SAT at capacity=1 and capacity=2).
    non_std_star_cap2 = {
        **_star_three_base(capacity=2),
        "goal": {"farmer": "R", "hub": "R", "leaf1": "L", "leaf2": "L", "leaf3": "L"},
    }
    non_std_star_cert = _certify_sat(
        non_std_star_cap2, pair_theory.solve(non_std_star_cap2), theory=pair_theory
    )
    assert (non_std_star_cert["alcuin"], non_std_star_cert["solvable_at_tau"]) == (1, True)
    assert pair_exclusion_verifier.verify(non_std_star_cert) is True
    assert (
        pair_exclusion_verifier.verify(
            {**copy.deepcopy(non_std_star_cert), "alcuin": 2, "solvable_at_tau": True}
        )
        is False
    )
    assert (
        pair_exclusion_verifier.verify(
            {**copy.deepcopy(non_std_star_cert), "alcuin": 2, "solvable_at_tau": False}
        )
        is False
    )
    with pytest.raises(ValidationError):
        CertifiedPuzzleSpec.model_validate(
            {**copy.deepcopy(non_std_star_cert), "alcuin": 2, "solvable_at_tau": True}
        )

    non_std_star_cap1 = {**copy.deepcopy(non_std_star_cap2), "capacity": 1}
    assert pair_exclusion_verifier.verify({**non_std_star_cap1, "solvable_at_tau": True}) is True
    assert pair_exclusion_verifier.verify({**non_std_star_cap1, "solvable_at_tau": False}) is False

    non_std_unsat = {
        "theory": "pair_exclusion",
        "objects": ["farmer", "a", "b", "c", "d"],
        "escort": "farmer",
        "start": {"farmer": "L", "a": "L", "b": "L", "c": "L", "d": "L"},
        "goal": {"farmer": "R", "a": "R", "b": "R", "c": "R", "d": "L"},
        "predation": [["a", "b"], ["c", "d"]],
        "capacity": 1,
    }
    assert pair_exclusion_verifier.verify({**non_std_unsat, "alcuin": 2}) is True
    assert pair_exclusion_verifier.verify({**non_std_unsat, "alcuin": 1}) is False

    non_std_tau1_unsat = {
        **_star_three_base(capacity=1),
        "start": {"farmer": "L", "hub": "L", "leaf1": "L", "leaf2": "L", "leaf3": "L"},
        "goal": {"farmer": "R", "hub": "R", "leaf1": "R", "leaf2": "R", "leaf3": "L"},
    }
    assert pair_theory.solve(non_std_tau1_unsat).sat is False
    assert pair_exclusion_verifier.verify({**non_std_tau1_unsat, "solvable_at_tau": False}) is True
    assert pair_exclusion_verifier.verify({**non_std_tau1_unsat, "solvable_at_tau": True}) is False

    # solvable_at_tau type and flip checks.
    for bad_solvable in (1, 0, "true"):
        with pytest.raises(ValueError):
            pair_exclusion_verifier.verify({**copy.deepcopy(pair_sat), "solvable_at_tau": bad_solvable})
    assert pair_exclusion_verifier.verify({**copy.deepcopy(pair_sat), "solvable_at_tau": None}) is True
    assert pair_exclusion_verifier.verify({**copy.deepcopy(pair_sat), "solvable_at_tau": False}) is False

    # regime type and semantic checks.
    for bad_regime in (True, 1, "bogus"):
        with pytest.raises(ValueError):
            pair_exclusion_verifier.verify({**copy.deepcopy(pair_sat), "regime": bad_regime})
    assert pair_exclusion_verifier.verify({**copy.deepcopy(pair_sat), "regime": "shuttle"}) is True
    assert pair_exclusion_verifier.verify({**copy.deepcopy(pair_sat), "regime": None}) is True
    for wrong_regime in ("split", "unsolvable"):
        wrong = {**copy.deepcopy(pair_sat), "regime": wrong_regime}
        assert pair_exclusion_verifier.verify(wrong) is False
        assert _verify_registry("pair_exclusion", wrong) is False
        wrong_path = _write_json_spec(tmp_path, f"pair_wrong_regime_{wrong_regime}.json", wrong)
        assert verify_puzzle.main([str(wrong_path)]) == 1

    split_base = _wolf_goat_cabbage_base(capacity=2)
    split_cert = _certify_sat(split_base, pair_theory.solve(split_base), theory=pair_theory)
    assert split_cert["regime"] == "split"
    assert pair_exclusion_verifier.verify(split_cert) is True
    assert pair_unsat["regime"] == "unsolvable"
    assert pair_exclusion_verifier.verify(pair_unsat) is True


def test_certify_unsat_sets_tau_plus_one_on_deadlocked_twin() -> None:
    twin = _deadlocked_two_five_unsat_twin()
    certified = _certify_unsat(twin)
    assert certified["tau"] == 2
    assert certified["regime"] == "unsolvable"
    assert certified["alcuin"] == 3
    CertifiedPuzzleSpec.model_validate(certified)
    assert pair_exclusion_verifier.verify(certified) is True


@pytest.mark.parametrize("theory", _ALL_THEORIES)
def test_sat_flag_validation_and_flip_parity(
    theory: str,
    tmp_path: Path,
) -> None:
    sat_spec, unsat_spec, _ = _CERTIFIED_SPECS[theory]
    bad_sat_values: tuple[Any, ...] = (1, 0, "true") if theory == "pair_exclusion" else (1, 0, "true", None)
    for bad_sat in bad_sat_values:
        tampered = copy.deepcopy(sat_spec)
        tampered["sat"] = bad_sat
        with pytest.raises(ValueError):
            _VERIFIERS[theory](tampered)
    if theory == "pair_exclusion":
        assert _VERIFIERS[theory]({**copy.deepcopy(sat_spec), "sat": None}) is True

    flipped_sat = copy.deepcopy(sat_spec)
    flipped_sat["sat"] = False
    assert _VERIFIERS[theory](flipped_sat) is False
    sat_path = _write_json_spec(tmp_path, f"{theory}_flipped_sat.json", flipped_sat)
    assert verify_puzzle.main([str(sat_path)]) == 1

    flipped_unsat = copy.deepcopy(unsat_spec)
    flipped_unsat["sat"] = True
    assert _VERIFIERS[theory](flipped_unsat) is False
    unsat_path = _write_json_spec(tmp_path, f"{theory}_flipped_unsat.json", flipped_unsat)
    assert verify_puzzle.main([str(unsat_path)]) == 1


def test_unsat_twin_and_variant_b_sat_metadata_checks() -> None:
    critical_sat, critical_unsat, _ = _CERTIFIED_SPECS["critical_path_scheduling"]
    for bad_sat in (1, "true", None):
        with pytest.raises(ValueError):
            critical_path_certifying_verifier.verify_schedule(
                {"a": 0, "b": 2}, {**copy.deepcopy(critical_sat), "sat": bad_sat}
            )
        with pytest.raises(ValueError):
            critical_path_certifying_verifier.verify_unsat_path(
                ["a", "b"], {**copy.deepcopy(critical_unsat), "sat": bad_sat}
            )

    valid_critical_twin = {
        "theory": "critical_path_scheduling",
        "entities": ["a", "b"],
        "durations": {"a": 2, "b": 3},
        "dependencies": [["a", "b"]],
        "deadline": 4,
        "n": 2,
        "sat": False,
    }
    assert critical_path_verifier.verify({**copy.deepcopy(critical_sat), "unsat_twin": valid_critical_twin}) is True
    for field, bad_val in (("n", True), ("n", 999), ("sat", True)):
        bad_twin = {**copy.deepcopy(valid_critical_twin), field: bad_val}
        with pytest.raises(ValueError):
            critical_path_verifier.verify({**copy.deepcopy(critical_sat), "unsat_twin": bad_twin})
        ok, reason = critical_path_certifying_verifier.verify_candidate(
            {**copy.deepcopy(critical_sat), "unsat_twin": bad_twin}
        )
        assert ok is False and reason

    precedence_sat, _, _ = _CERTIFIED_SPECS["step_precedence"]
    valid_precedence_twin = {
        "theory": "step_precedence",
        "entities": ["a", "b"],
        "dependencies": [["a", "b"], ["b", "a"]],
        "n": 2,
        "sat": False,
    }
    assert step_precedence_verifier.verify({**copy.deepcopy(precedence_sat), "unsat_twin": valid_precedence_twin}) is True
    for field, bad_val in (("n", True), ("n", 999), ("sat", True)):
        bad_twin = {**copy.deepcopy(valid_precedence_twin), field: bad_val}
        with pytest.raises(ValueError):
            step_precedence_verifier.verify({**copy.deepcopy(precedence_sat), "unsat_twin": bad_twin})


def test_catalog_and_bare_authoring_compatibility(tmp_path: Path) -> None:
    for catalog_path in sorted(_CATALOGS_DIR.glob("*/canonical.json")):
        theory = catalog_path.parent.name
        entries = json.loads(catalog_path.read_text(encoding="utf-8"))
        for idx, entry in enumerate(entries):
            assert _verify_registry(theory, entry) is True, f"{catalog_path}[{idx}] failed"
            spec_path = _write_json_spec(tmp_path, f"{theory}_cat_{idx}.json", entry)
            assert verify_puzzle.main([str(spec_path)]) == 0

    annotated_entries = json.loads(
        (_CATALOGS_DIR / "pair_exclusion" / "annotated_n4.json").read_text(encoding="utf-8")
    )
    saw_tau_zero = False
    saw_sat_none = False
    for entry in annotated_entries:
        candidate = copy.deepcopy(entry)
        if "escort" not in candidate or "start" not in candidate or "goal" not in candidate:
            objects = candidate["objects"]
            candidate.setdefault("escort", objects[0])
            candidate.setdefault("start", {item: "L" for item in objects})
            candidate.setdefault("goal", {item: "R" for item in objects})
            saw_sat_none = candidate.get("sat") is None
        if candidate["tau"] == 0:
            saw_tau_zero = True
            assert candidate["alcuin"] == 1
        assert _verify_registry("pair_exclusion", candidate) is True
    assert saw_tau_zero
    assert saw_sat_none

    bare_specs: dict[str, dict[str, Any]] = {
        "binary_clause_logic": {
            "theory": "binary_clause_logic",
            "propositions": ["a", "b"],
            "clauses": [{"type": "assertion", "lit": {"var": "a", "negated": False}}],
        },
        "bipartite_vertex_cover": {
            "theory": "bipartite_vertex_cover",
            "vertices": ["a", "b"],
            "edges": [["a", "b"]],
            "k": 1,
        },
        "critical_path_scheduling": {
            "theory": "critical_path_scheduling",
            "entities": ["a", "b"],
            "durations": {"a": 1, "b": 2},
            "dependencies": [["a", "b"]],
            "deadline": 3,
        },
        "pair_exclusion": _wolf_goat_cabbage_base(capacity=1),
        "parallel_workflow_cover": {
            "theory": "parallel_workflow_cover",
            "entities": ["a", "b"],
            "dependencies": [["a", "b"]],
            "workers": 1,
        },
        "step_precedence": {
            "theory": "step_precedence",
            "entities": ["a", "b"],
            "dependencies": [["a", "b"]],
        },
        "temporal_clause_logic": {
            "theory": "temporal_clause_logic",
            "propositions": ["a"],
            "horizon": 1,
            "clauses": [{"type": "assertion", "lit": {"var": "a", "negated": False}}],
        },
        "weighted_exclusion": {
            "theory": "weighted_exclusion",
            "entities": ["a", "b"],
            "conflicts": [["a", "b"]],
            "weights": {"a": 1, "b": 2},
            "budget": 1,
        },
    }
    for theory, spec in bare_specs.items():
        assert _VERIFIERS[theory](spec, require_cert=False) is True
    pair_path = _write_json_spec(tmp_path, "pair_bare.json", bare_specs["pair_exclusion"])
    assert verify_puzzle.main([str(pair_path)]) == 0


def test_audit_dataset_rejects_tampered_metadata_jsonl(tmp_path: Path) -> None:
    pair_sat, _, _ = _CERTIFIED_SPECS["pair_exclusion"]
    for field in ("n", "alcuin"):
        tampered = copy.deepcopy(pair_sat)
        tampered[field] = True
        jsonl_path = tmp_path / f"tampered_{field}.jsonl"
        jsonl_path.write_text(json.dumps(tampered) + "\n", encoding="utf-8")
        report = audit_dataset([jsonl_path], verify_oracles=True)
        assert report["ok"] is False


def test_verify_puzzle_rejects_non_dict_json_root(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for idx, payload in enumerate(([], "hello", 42, None)):
        bad_path = _write_json_spec(tmp_path, f"non_dict_{idx}.json", payload)
        assert verify_puzzle.main([str(bad_path)]) == 1
    capsys.readouterr()

    unhashable_theory = _write_json_spec(tmp_path, "unhashable_theory.json", {"theory": []})
    assert verify_puzzle.main(["--json", str(unhashable_theory)]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is False
    assert "unknown theory" in report["results"][0]["error"]


def test_macro_dag_unit_metadata_validation(tmp_path: Path) -> None:
    base_path = _MACRO_DAG_DIR / "linear_min_t12_t22a_sat.json"
    base_spec = json.loads(base_path.read_text(encoding="utf-8"))
    CertifiedMacroDAGSpec.model_validate(base_spec)
    valid_path = _write_json_spec(tmp_path, "macro_valid.json", base_spec)
    assert verify_puzzle.main(["--allow-unpaired", str(valid_path)]) == 0

    for uid in ("u1:T1.2", "u2:T2.2a"):
        for bad_val in (True, -1, 1.5, 999):
            tampered = copy.deepcopy(base_spec)
            tampered["unit_specs"][uid]["n"] = bad_val
            with pytest.raises(ValidationError):
                CertifiedMacroDAGSpec.model_validate(tampered)
            tampered_path = _write_json_spec(
                tmp_path, f"macro_{uid.replace(':', '_')}_{bad_val}.json", tampered
            )
            assert verify_puzzle.main(["--allow-unpaired", str(tampered_path)]) == 1

    tampered_pair_fields: list[tuple[str, Any]] = [
        ("N", True),
        ("N", 1),
        ("alcuin", True),
        ("alcuin", 99),
        ("solvable_at_tau", 1),
        ("solvable_at_tau", False),
        ("regime", "bogus"),
        ("regime", "unsolvable"),
    ]
    for field, bad_meta_val in tampered_pair_fields:
        tampered = copy.deepcopy(base_spec)
        tampered["unit_specs"]["u1:T1.2"][field] = bad_meta_val
        with pytest.raises(ValidationError):
            CertifiedMacroDAGSpec.model_validate(tampered)
        tampered_path = _write_json_spec(
            tmp_path, f"macro_pair_{field}_{bad_meta_val}.json", tampered
        )
        assert verify_puzzle.main(["--allow-unpaired", str(tampered_path)]) == 1

    # Unhashable start/goal values must raise ValidationError (not raw TypeError).
    bad_start = copy.deepcopy(base_spec)
    pair_unit = bad_start["unit_specs"]["u1:T1.2"]
    first_obj = pair_unit["objects"][0]
    pair_unit["start"][first_obj] = []
    pair_unit["alcuin"] = 1
    with pytest.raises(ValidationError):
        CertifiedMacroDAGSpec.model_validate(bad_start)

    # Non-bipartite predation with semantic metadata must raise ValidationError.
    non_bip = copy.deepcopy(base_spec)
    non_bip_unit = non_bip["unit_specs"]["u1:T1.2"]
    non_escort = [o for o in non_bip_unit["objects"] if o != non_bip_unit["escort"]]
    if len(non_escort) >= 3:
        a, b, c = non_escort[:3]
        non_bip_unit["predation"] = [[a, b], [b, c], [a, c]]
        non_bip_unit["alcuin"] = 1
        with pytest.raises(ValidationError):
            CertifiedMacroDAGSpec.model_validate(non_bip)

    # Tuple objects/entities with wrong n/N must raise ValidationError.
    tuple_pair = copy.deepcopy(base_spec)
    tuple_pair["unit_specs"]["u1:T1.2"]["objects"] = tuple(tuple_pair["unit_specs"]["u1:T1.2"]["objects"])
    tuple_pair["unit_specs"]["u1:T1.2"]["n"] = 999
    with pytest.raises(ValidationError):
        CertifiedMacroDAGSpec.model_validate(tuple_pair)
    tuple_pair_total = copy.deepcopy(base_spec)
    tuple_pair_total["unit_specs"]["u1:T1.2"]["objects"] = tuple(tuple_pair_total["unit_specs"]["u1:T1.2"]["objects"])
    tuple_pair_total["unit_specs"]["u1:T1.2"]["N"] = 999
    with pytest.raises(ValidationError):
        CertifiedMacroDAGSpec.model_validate(tuple_pair_total)
    tuple_entities = copy.deepcopy(base_spec)
    tuple_entities["unit_specs"]["u2:T2.2a"]["entities"] = tuple(tuple_entities["unit_specs"]["u2:T2.2a"]["entities"])
    tuple_entities["unit_specs"]["u2:T2.2a"]["n"] = 999
    with pytest.raises(ValidationError):
        CertifiedMacroDAGSpec.model_validate(tuple_entities)

    # Tampered sat on merged model (critical_path_scheduling) and record-only unit.
    for bad_sat in (False, "bogus", None):
        tampered_scheduling_sat = copy.deepcopy(base_spec)
        tampered_scheduling_sat["unit_specs"]["u2:T2.2a"]["sat"] = bad_sat
        with pytest.raises(ValidationError):
            CertifiedMacroDAGSpec.model_validate(tampered_scheduling_sat)

    tampered_pair_sat = copy.deepcopy(base_spec)
    tampered_pair_sat["unit_specs"]["u1:T1.2"]["sat"] = False
    with pytest.raises(ValidationError):
        CertifiedMacroDAGSpec.model_validate(tampered_pair_sat)

    # Non-list theory, escort in predation, entities=[] + n=0, unhashable goal/escort/objects.
    bad_theory_type = copy.deepcopy(base_spec)
    bad_theory_type["unit_specs"]["u1:T1.2"]["theory"] = []
    with pytest.raises(ValidationError):
        CertifiedMacroDAGSpec.model_validate(bad_theory_type)

    escort_in_pred = copy.deepcopy(base_spec)
    ep_unit = escort_in_pred["unit_specs"]["u1:T1.2"]
    ep_unit["predation"] = list(ep_unit["predation"]) + [[ep_unit["escort"], ep_unit["objects"][1]]]
    ep_unit["alcuin"] = 1
    with pytest.raises(ValidationError):
        CertifiedMacroDAGSpec.model_validate(escort_in_pred)

    empty_entities_zero_n = copy.deepcopy(base_spec)
    empty_entities_zero_n["unit_specs"]["u2:T2.2a"]["entities"] = []
    empty_entities_zero_n["unit_specs"]["u2:T2.2a"]["n"] = 0
    with pytest.raises(ValidationError):
        CertifiedMacroDAGSpec.model_validate(empty_entities_zero_n)

    bad_goal = copy.deepcopy(base_spec)
    bad_goal_unit = bad_goal["unit_specs"]["u1:T1.2"]
    bad_goal_unit["goal"][bad_goal_unit["objects"][0]] = []
    bad_goal_unit["alcuin"] = 1
    with pytest.raises(ValidationError):
        CertifiedMacroDAGSpec.model_validate(bad_goal)

    bad_escort = copy.deepcopy(base_spec)
    bad_escort["unit_specs"]["u1:T1.2"]["escort"] = []
    bad_escort["unit_specs"]["u1:T1.2"]["alcuin"] = 1
    with pytest.raises(ValidationError):
        CertifiedMacroDAGSpec.model_validate(bad_escort)

    bad_objects = copy.deepcopy(base_spec)
    bad_objects["unit_specs"]["u1:T1.2"]["objects"] = [[]] + bad_objects["unit_specs"]["u1:T1.2"]["objects"][1:]
    bad_objects["unit_specs"]["u1:T1.2"]["alcuin"] = 1
    with pytest.raises(ValidationError):
        CertifiedMacroDAGSpec.model_validate(bad_objects)

    # Non-standard boundary pair_exclusion unit with conflicting alcuin/solvable_at_tau.
    non_std_macro = copy.deepcopy(base_spec)
    ns_unit = non_std_macro["unit_specs"]["u1:T1.2"]
    ns_unit["start"][ns_unit["objects"][1]] = "R"
    ns_unit["alcuin"] = ns_unit["capacity"] + 1
    with pytest.raises(ValidationError):
        CertifiedMacroDAGSpec.model_validate(non_std_macro)

    non_std_macro_solv = copy.deepcopy(base_spec)
    ns_solv_unit = non_std_macro_solv["unit_specs"]["u1:T1.2"]
    ns_solv_unit["start"][ns_solv_unit["objects"][1]] = "R"
    ns_solv_unit["alcuin"] = 1
    ns_solv_unit["solvable_at_tau"] = False
    with pytest.raises(ValidationError):
        CertifiedMacroDAGSpec.model_validate(non_std_macro_solv)

    non_std_tau_zero_regime = copy.deepcopy(base_spec)
    ns_tau_zero_unit = non_std_tau_zero_regime["unit_specs"]["u1:T1.2"]
    ns_tau_zero_unit["predation"] = []
    ns_tau_zero_unit["start"][ns_tau_zero_unit["objects"][1]] = "R"
    ns_tau_zero_unit["regime"] = "unsolvable"
    with pytest.raises(ValidationError, match="tau == 0"):
        CertifiedMacroDAGSpec.model_validate(non_std_tau_zero_regime)

    # Supergraph-style raw_record=None validation for standard regime and tau==0 unsolvable.
    from theories.macro_dag_certified import _validate_unit_spec_metadata

    std_super_bad_regime = {**_wolf_goat_cabbage_base(capacity=1), "regime": "split"}
    with pytest.raises(ValueError, match="stored regime"):
        _validate_unit_spec_metadata("u9:T1.2", "pair_exclusion", std_super_bad_regime, raw_record=None)

    ns_tau0_super = {
        **_empty_predation_base(n_prey=2, capacity=1),
        "start": {"farmer": "L", "item0": "L", "item1": "R"},
        "goal": {"farmer": "R", "item0": "R", "item1": "R"},
        "regime": "unsolvable",
    }
    with pytest.raises(ValueError, match="tau == 0"):
        _validate_unit_spec_metadata("u9:T1.2", "pair_exclusion", ns_tau0_super, raw_record=None)

    supergraph_path = _MACRO_DAG_DIR / "fan_in_t11_t21_t22a_sat.json"
    supergraph_spec = json.loads(supergraph_path.read_text(encoding="utf-8"))
    target_uid = next(iter(supergraph_spec["supergraph_unit_specs"]))
    tampered_super = copy.deepcopy(supergraph_spec)
    tampered_super["supergraph_unit_specs"][target_uid]["n"] = True
    with pytest.raises(ValidationError):
        CertifiedMacroDAGSpec.model_validate(tampered_super)
    tampered_super_path = _write_json_spec(tmp_path, "macro_super_bad_n.json", tampered_super)
    assert verify_puzzle.main(["--allow-unpaired", str(tampered_super_path)]) == 1


def test_round_two_regression_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pair_theory = PairExclusionTheory()

    # Finding 1: _certify_sat on non-standard deadlocked star at capacity=1 must not emit 'unsolvable'.
    non_std_star_cap1 = {
        **_star_three_base(capacity=1),
        "goal": {"farmer": "R", "hub": "R", "leaf1": "L", "leaf2": "L", "leaf3": "L"},
    }
    ns_star_sat_cert = _certify_sat(
        non_std_star_cap1, pair_theory.solve(non_std_star_cap1), theory=pair_theory
    )
    assert ns_star_sat_cert["regime"] != "unsolvable"
    assert pair_exclusion_verifier.verify(ns_star_sat_cert) is True

    # Finding 2: _certify_unsat on non-standard UNSAT twins (deadlocked K_{2,5} and K_{2,2}+K_{1,1}).
    deadlocked_ns = _deadlocked_two_five_unsat_twin()
    deadlocked_ns["goal"] = {
        **deadlocked_ns["goal"],
        "s1": "L",
        "s2": "L",
        "s3": "L",
    }
    deadlocked_ns_cert = _certify_unsat(deadlocked_ns)
    assert deadlocked_ns_cert["alcuin"] == 2
    assert deadlocked_ns_cert["regime"] is None
    assert pair_exclusion_verifier.verify(deadlocked_ns_cert) is True

    k22_objects = ["escort", "a1", "a2", "b1", "b2", "x", "y"]
    k22_ns = {
        "theory": "pair_exclusion",
        "objects": k22_objects,
        "escort": "escort",
        "start": {"escort": "L", "a1": "L", "a2": "L", "b1": "L", "b2": "L", "x": "L", "y": "R"},
        "goal": {"escort": "R", "a1": "R", "a2": "R", "b1": "R", "b2": "R", "x": "L", "y": "R"},
        "predation": [["a1", "b1"], ["a1", "b2"], ["a2", "b1"], ["a2", "b2"], ["x", "y"]],
        "capacity": 1,
    }
    k22_ns_cert = _certify_unsat(k22_ns)
    assert k22_ns_cert["tau"] == 3
    assert k22_ns_cert["alcuin"] == 2
    assert k22_ns_cert["regime"] is None
    assert pair_exclusion_verifier.verify(k22_ns_cert) is True

    # Finding 3: non-standard probe falls back to solve_nx, and fails closed when both fail.
    non_std_star_cap2 = {
        **_star_three_base(capacity=2),
        "goal": {"farmer": "R", "hub": "R", "leaf1": "L", "leaf2": "L", "leaf3": "L"},
    }
    probe_target = {**non_std_star_cap2, "alcuin": 1, "solvable_at_tau": True}

    def _boom(_self: Any, _spec: dict[str, Any]) -> Any:
        raise RuntimeError("primary probe down")

    def _nx_boom(_spec: dict[str, Any]) -> Any:
        raise RuntimeError("nx probe down")

    results_fallback: dict[str, tuple[bool | None, str]] = {}
    monkeypatch.setattr(PairExclusionTheory, "solve", _boom)
    pair_exclusion_verifier._evaluate_alcuin_metadata(
        probe_target, consensus_sat=True, consensus_tau=1, results=results_fallback
    )
    assert results_fallback["alcuin"][0] is True
    assert results_fallback["solvable_at_tau"][0] is True

    results_closed: dict[str, tuple[bool | None, str]] = {}
    monkeypatch.setattr(pair_exclusion_verifier, "solve_nx", _nx_boom)
    pair_exclusion_verifier._evaluate_alcuin_metadata(
        probe_target, consensus_sat=True, consensus_tau=1, results=results_closed
    )
    assert results_closed["alcuin"][0] is False
    assert "inconclusive" in results_closed["alcuin"][1]
    assert results_closed["solvable_at_tau"][0] is False
    assert "inconclusive" in results_closed["solvable_at_tau"][1]
    monkeypatch.undo()

    # Regime tampering on UNSAT twin and tau=0 cap=2.
    _, pair_unsat, _ = _CERTIFIED_SPECS["pair_exclusion"]
    assert pair_exclusion_verifier.verify({**copy.deepcopy(pair_unsat), "regime": "shuttle"}) is False
    assert pair_exclusion_verifier.verify({**copy.deepcopy(pair_unsat), "regime": "split"}) is False
    tau0_cap2 = _empty_predation_base(n_prey=2, capacity=2)
    assert pair_exclusion_verifier.verify({**tau0_cap2, "regime": "shuttle"}) is False

    # Finding 4: critical_path_scheduling and step_precedence unsat_twin hardening.
    critical_sat, _, _ = _CERTIFIED_SPECS["critical_path_scheduling"]
    for bad_twin in (
        {"entities": ("a", "b")},
        {"entities": ["a", "b", "c"]},
        {"durations": {"a": 1, "b": 3}},
        {"dependencies": [["b", "a"]]},
        {"dependencies": [["a", "b"], ["a", "b"]]},
    ):
        with pytest.raises(ValueError):
            critical_path_verifier.verify({**copy.deepcopy(critical_sat), "unsat_twin": bad_twin})
    assert critical_path_verifier.verify(
        {**copy.deepcopy(critical_sat), "unsat_twin": {"deadline": 5}}
    ) is False

    precedence_sat, _, _ = _CERTIFIED_SPECS["step_precedence"]
    for bad_precedence_twin in (
        {"entities": ("a", "b")},
        {"entities": ["a", "b", "c"]},
        {"is_dag": True},
        {"is_dag": None},
        {"dependencies": "not_a_list"},
        {"dependencies": [["a", "unknown"]]},
        {"dependencies": [["a", "b"]]},
    ):
        with pytest.raises(ValueError):
            step_precedence_verifier.verify(
                {**copy.deepcopy(precedence_sat), "unsat_twin": bad_precedence_twin}
            )
    assert step_precedence_verifier.verify(
        {
            **copy.deepcopy(precedence_sat),
            "unsat_twin": {"is_dag": False, "dependencies": [["a", "b"], ["b", "a"]]},
        }
    ) is True

    # Finding 6: step_precedence explicit is_dag: None must fail (return False).
    assert step_precedence_verifier.verify({**copy.deepcopy(precedence_sat), "is_dag": None}) is False

    # Finding 7: CertifiedPuzzleSpec rejects UNSAT standard regime='unsolvable' when alcuin <= tau.
    bad_unsat_regime = {
        **copy.deepcopy(pair_unsat),
        "alcuin": 2,
        "solvable_at_tau": None,
        "regime": "unsolvable",
    }
    with pytest.raises(ValidationError, match="alcuin"):
        CertifiedPuzzleSpec.model_validate(bad_unsat_regime)

    # Round 3 Finding 1: macro_dag_certified raw_record=None, tau=0, n=4, capacity=2.
    from theories.macro_dag_certified import _validate_unit_spec_metadata

    tau0_n4_cap2 = _empty_predation_base(n_prey=4, capacity=2)
    _validate_unit_spec_metadata(
        "u9:T1.2",
        "pair_exclusion",
        {**tau0_n4_cap2, "regime": "split"},
        raw_record=None,
    )
    with pytest.raises(ValueError, match="stored regime"):
        _validate_unit_spec_metadata(
            "u9:T1.2",
            "pair_exclusion",
            {**tau0_n4_cap2, "regime": "shuttle"},
            raw_record=None,
        )

    # Round 3 Finding 5: record_sat=True with non-int capacity still rejects regime='unsolvable'.
    std_deadlocked_bad_cap = {
        **_star_three_base(capacity=1),
        "capacity": "unknown",
        "regime": "unsolvable",
    }
    with pytest.raises(ValueError, match="regime='unsolvable' on SAT unit"):
        _validate_unit_spec_metadata(
            "u9:T1.2",
            "pair_exclusion",
            std_deadlocked_bad_cap,
            raw_record={"sat_certificate": "SAT", "unsat_certificate": None},
        )
    ns_deadlocked_bad_cap = {
        **copy.deepcopy(non_std_star_cap2),
        "capacity": "unknown",
        "regime": "unsolvable",
    }
    with pytest.raises(ValueError, match="regime='unsolvable' on SAT unit"):
        _validate_unit_spec_metadata(
            "u9:T1.2",
            "pair_exclusion",
            ns_deadlocked_bad_cap,
            raw_record={"sat_certificate": "SAT", "unsat_certificate": None},
        )

    # Round 3 Finding 6: non-standard tau==0 rejects regime='unsolvable' even when consensus_sat=False.
    ns_tau0_regime_results: dict[str, tuple[bool | None, str]] = {}
    pair_exclusion_verifier._evaluate_alcuin_metadata(
        {
            **_empty_predation_base(n_prey=2, capacity=1),
            "start": {"farmer": "L", "item0": "L", "item1": "R"},
            "goal": {"farmer": "R", "item0": "R", "item1": "R"},
            "regime": "unsolvable",
        },
        consensus_sat=False,
        consensus_tau=0,
        results=ns_tau0_regime_results,
    )
    assert ns_tau0_regime_results["regime"][0] is False

    # Round 3 Finding 3: unconditional MacroDAG non-standard probe failure through verify_puzzle CLI.
    from theories.macro_dag import MacroDAG

    macro_base = json.loads((_MACRO_DAG_DIR / "linear_min_t12_t22a_sat.json").read_text(encoding="utf-8"))
    ns_unit_specs = {
        "u1:T1.2": {**copy.deepcopy(non_std_star_cap2), "alcuin": 2, "solvable_at_tau": False},
        "u2:T2.2a": {
            "theory": "critical_path_scheduling",
            "entities": ["step_0"],
            "durations": {"step_0": 1},
            "dependencies": [],
            "deadline": 1,
        },
    }
    ns_edges = [
        {
            "from": "u1:T1.2.Min_solution_steps",
            "to": "u2:T2.2a.deadline",
            "scale": 1,
            "offset": 0,
            "causal_primitive": "TIME_CONSUMPTION",
        }
    ]
    tampered_macro = {
        "format": "macro_dag",
        "sat": True,
        "edges": ns_edges,
        "unit_specs": ns_unit_specs,
        "formal_records": MacroDAG.from_edge_list(ns_edges, ns_unit_specs).run(),
    }
    CertifiedMacroDAGSpec.model_validate(tampered_macro)
    tm_path = _write_json_spec(tmp_path, "macro_bad_ns_probe.json", tampered_macro)
    capsys.readouterr()
    assert verify_puzzle.main(["--allow-unpaired", str(tm_path)]) == 1
    assert "pair_exclusion metadata invalid" in capsys.readouterr().err

    # Also test non-standard pair_exclusion probe directly via _verify_macro_dag_unit_metadata.
    bad_ns_unit = {**non_std_star_cap2, "alcuin": 2, "solvable_at_tau": False}
    with pytest.raises(RuntimeError, match="pair_exclusion metadata invalid"):
        verify_puzzle._verify_macro_dag_unit_metadata(
            {"unit_specs": {"u1:T1.2": bad_ns_unit}},
            {"u1:T1.2": {"sat_certificate": "SAT", "unsat_certificate": None}},
        )

    # Finding 9: non-dict twin JSON raises clean RuntimeError / rc == 1.
    bad_twin_path = _write_json_spec(tmp_path, "bad_twin_list.json", [])
    main_macro = copy.deepcopy(macro_base)
    main_macro["twin_path"] = bad_twin_path.name
    main_macro_path = _write_json_spec(tmp_path, "macro_bad_twin_type.json", main_macro)
    capsys.readouterr()
    assert verify_puzzle.main([str(main_macro_path)]) == 1
    assert "must contain a JSON object" in capsys.readouterr().err

    # bipartite_vertex_cover unsat_certificate.tau tampering.
    _, bipartite_unsat, _ = _CERTIFIED_SPECS["bipartite_vertex_cover"]
    for bad_tau in (True, 99):
        bad_cover_unsat = copy.deepcopy(bipartite_unsat)
        bad_cover_unsat["unsat_certificate"]["tau"] = bad_tau
        assert bipartite_cover_verifier.verify(bad_cover_unsat) is False
        ok, reason = bipartite_cover_certifying_verifier.verify_candidate(bad_cover_unsat)
        assert ok is False and reason

    # Pattern 2 certifying verifiers reject explicit sat=None across all 6 theories.
    for theory, fn in _CERTIFYING_VERIFIERS.items():
        sat_spec, _, _ = _CERTIFIED_SPECS[theory]
        ok, reason = fn({**copy.deepcopy(sat_spec), "sat": None})
        assert ok is False and reason

