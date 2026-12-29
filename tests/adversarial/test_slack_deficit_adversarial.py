"""
R4 [internal-invariants] / R7 [boundary-validation] / P6 [solver-consensus] -
Cross-theory triviality-cliff, split-cover, multi-deficit, and MacroDAG
sink-side calibration adversarial suite.

Covers:
1. Gate 4 [nontriviality-cliff] exact off-by-one boundary attacks across all 5
   scalar-bounded theories (including float/disconnected-component cliffs) plus
   structural theory Gate 4 [nontriviality-cliff] skipping and malformed twin_spec / non-finite scalar
   SpecContractError propagation.
2. T1.1 (bipartite_vertex_cover) connected split-cover uniqueness
   (count_min_vertex_covers == 1) simultaneous with positive slack, multi-deficit
   certification, and suboptimal-cover / forged-certificate rejection.
3. T1.2 (pair_exclusion) multi-deficit, capacity=0 boundary, backtracking
   (n_backtracking_steps >= 1), honest alcuin/solvable_at_tau on deadlock,
   MacroDAG odd-parity alignment, and non-passive T1.2 intermediate rejection.
4. MacroDAG sink-side calibration adversarial cases: negative-scale tightening,
   |scale| > 1 stepping and multi-hop signed chains, fan-out TC4 [single-unsat-core] sibling
   collision vs safe margins, and upstream_induced x_sat anti-shortcut pinning.
5. End-to-end training batch synthesis + tools/verify_puzzle.py
   --check-nontriviality across linear, fan-out, and converging motifs, with
   non-vacuous Gate 4a [sat-upper-cliff] / Gate 4b [unsat-lower-cliff] mutation failure checks.

See docs/guides/code_audit_criteria.md R4 [internal-invariants],
R7 [boundary-validation], R11 [mutable-input], P5 [candidate-contract],
P6 [solver-consensus].
"""

from __future__ import annotations

import copy
import json
import random
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import networkx as nx
import pytest
from pydantic import ValidationError

from generators.bipartite_vertex_cover.backward_synthesizer import (
    synthesize as synthesize_bipartite_vertex_cover,
)
from generators.bipartite_vertex_cover.backward_synthesizer import (
    synthesize_pair as synthesize_bipartite_vertex_cover_pair,
)
from generators.pair_exclusion.backward_synthesizer import (
    _certify_sat as certify_pair_exclusion_sat,
)
from generators.pair_exclusion.backward_synthesizer import (
    synthesize_pair as synthesize_pair_exclusion_pair,
)
from generators.parallel_workflow_cover.backward_synthesizer import (
    _build_multi_chain_trap_dag,
)
from generators.weighted_exclusion.backward_synthesizer import (
    synthesize_pair as synthesize_weighted_exclusion_pair,
)
from scripts.macro_dag.synthesize_dag import (
    _solve_unsat_x,
    _solve_upstream_x,
    _synthesize_unsat_cover_source,
    _synthesize_unsat_source_unit,
    _unit_sat_map,
    synthesize_dag,
)
from theories.base import SpecContractError, load_theory
from theories.binary_clause_logic.solver import BinaryClauseLogicTheory
from theories.bipartite_vertex_cover.certifying_verifier import (
    verify_candidate as bipartite_vertex_cover_verify_candidate,
)
from theories.bipartite_vertex_cover.solver import BipartiteVertexCoverTheory
from theories.bipartite_vertex_cover.spec_models import (
    CertifiedBipartiteVertexCoverSpec,
)
from theories.bipartite_vertex_cover.verifier import (
    verify as bipartite_vertex_cover_verify,
)
from theories.critical_path_scheduling.solver import CriticalPathTheory
from theories.macro_dag import MacroDAG
from theories.macro_dag_certified import CertifiedMacroDAGSpec
from theories.macro_dag_witness import (
    assert_unique_entity_set_witnesses,
    count_min_vertex_covers,
)
from theories.pair_exclusion.solver import PairExclusionTheory
from theories.pair_exclusion.spec_models import CertifiedPuzzleSpec
from theories.pair_exclusion.verifier import verify as pair_exclusion_verify
from theories.step_precedence.solver import StepPrecedenceTheory
from theories.temporal_clause_logic.solver import TemporalClauseLogicTheory
from theories.weighted_exclusion.certifying_verifier import (
    verify_candidate as weighted_exclusion_verify_candidate,
)
from theories.weighted_exclusion.solver import WeightedExclusionTheory
from theories.weighted_exclusion.spec_models import CertifiedWeightedExclusionSpec
from tools.verify_puzzle import _check_unit_formal_record
from verifiers.gates import run_gates

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONFIGS_DIR = _REPO_ROOT / "configs" / "macro_dag"
_VERIFY_SCRIPT = _REPO_ROOT / "tools" / "verify_puzzle.py"


# ---------------------------------------------------------------------------
# Deterministic spec fixtures for Pillar 1
# ---------------------------------------------------------------------------


def _make_critical_path_spec(deadline: int = 8) -> dict[str, Any]:
    # Diamond DAG: CP = 8, U_triv = sum(w) = 11, L_triv = max(w) = 4.
    return {
        "theory": "critical_path_scheduling",
        "entities": ["A", "B", "C", "D"],
        "dependencies": [["A", "B"], ["A", "C"], ["B", "D"], ["C", "D"]],
        "durations": {"A": 2, "B": 4, "C": 3, "D": 2},
        "deadline": deadline,
    }


def _make_weighted_exclusion_spec(
    budget: float = 4.0,
    scale_weights: float = 1.0,
) -> dict[str, Any]:
    # Connected 6-vertex split-cover: tau_w = 4.0, U_triv = 10.0, L_triv = 2.0
    # (scaled proportionally when scale_weights != 1.0).
    base_weights = {"a1": 4, "a2": 4, "b1": 2, "b2": 2, "c1": 4, "c2": 4}
    return {
        "theory": "weighted_exclusion",
        "entities": ["a1", "a2", "b1", "b2", "c1", "c2"],
        "conflicts": [
            ["a1", "b1"],
            ["b1", "c1"],
            ["a2", "b2"],
            ["b2", "c2"],
            ["b1", "b2"],
        ],
        "weights": {
            k: round(v * scale_weights, 10) for k, v in base_weights.items()
        },
        "budget": budget,
    }


def _make_parallel_workflow_spec(workers: int = 4) -> dict[str, Any]:
    # Bottlenecked 4-chain trap: alpha = 4, U_triv = 6, L_triv = 2.
    entities, deps = _build_multi_chain_trap_dag(
        target_alpha=4,
        min_gap=2,
        add_bottleneck=True,
        extra_pad=0,
        rng=random.Random(7),
    )
    return {
        "theory": "parallel_workflow_cover",
        "entities": entities,
        "dependencies": deps,
        "workers": workers,
    }


def _make_bipartite_cover_spec(k: int = 4) -> dict[str, Any]:
    # Connected split-cover: tau = 4, U_triv = 7, L_triv = 2.
    return {
        "theory": "bipartite_vertex_cover",
        "vertices": [
            "l1_0", "l1_1", "r1_0", "r1_1",
            "r2_0", "r2_1", "r2_2", "r2_3", "r2_4",
            "l2_0", "l2_1", "l2_2", "l2_3", "l2_4",
        ],
        "edges": [
            ["l1_0", "r2_0"], ["l1_0", "r2_1"], ["l1_1", "r2_1"],
            ["l1_1", "r2_2"], ["l1_0", "r2_3"], ["l1_1", "r2_4"],
            ["r1_0", "l2_0"], ["r1_0", "l2_1"], ["r1_1", "l2_1"],
            ["r1_1", "l2_2"], ["r1_0", "l2_3"], ["r1_1", "l2_4"],
            ["l1_0", "r1_0"], ["l1_1", "r1_1"],
        ],
        "k": k,
    }


def _make_pair_exclusion_spec(capacity: int = 4) -> dict[str, Any]:
    # Split-cover predation graph: tau = 4, U_triv = 7, L_triv = 2.
    objs = [
        "escort",
        "a0", "a1", "b0", "b1",
        "c0", "c1", "c2", "c3", "c4",
        "d0", "d1", "d2", "d3", "d4",
    ]
    edges = [
        ["a0", "c0"], ["a0", "c1"], ["a1", "c1"],
        ["a1", "c2"], ["a0", "c3"], ["a1", "c4"],
        ["b0", "d0"], ["b0", "d1"], ["b1", "d1"],
        ["b1", "d2"], ["b0", "d3"], ["b1", "d4"],
        ["a0", "b0"], ["a1", "b1"],
    ]
    return {
        "theory": "pair_exclusion",
        "objects": objs,
        "escort": "escort",
        "start": {o: "L" for o in objs},
        "goal": {o: "R" for o in objs},
        "predation": edges,
        "capacity": capacity,
    }


def _make_step_precedence_pair() -> tuple[dict[str, Any], dict[str, Any]]:
    sat_spec: dict[str, Any] = {
        "theory": "step_precedence",
        "entities": ["s0", "s1", "s2"],
        "dependencies": [["s0", "s1"], ["s1", "s2"]],
    }
    unsat_spec = StepPrecedenceTheory().make_twin(sat_spec)
    return sat_spec, unsat_spec


def _make_binary_clause_pair() -> tuple[dict[str, Any], dict[str, Any]]:
    sat_spec: dict[str, Any] = {
        "theory": "binary_clause_logic",
        "propositions": ["p0", "p1"],
        "clauses": [
            {"type": "assertion", "lit": {"var": "p0", "negated": False}},
            {
                "type": "implication",
                "ante": {"var": "p0", "negated": False},
                "cons": {"var": "p1", "negated": False},
            },
        ],
    }
    unsat_spec = BinaryClauseLogicTheory().make_twin(sat_spec)
    return sat_spec, unsat_spec


def _make_temporal_clause_pair() -> tuple[dict[str, Any], dict[str, Any]]:
    sat_spec: dict[str, Any] = {
        "theory": "temporal_clause_logic",
        "propositions": ["p0", "p1"],
        "horizon": 1,
        "clauses": [
            {
                "type": "assertion",
                "lit": {"var": "p0", "step": 0, "negated": False},
            },
            {
                "type": "implication",
                "ante": {"var": "p0", "step": 0, "negated": False},
                "cons": {"var": "p1", "step": 1, "negated": False},
            },
        ],
    }
    unsat_spec = TemporalClauseLogicTheory().make_twin(sat_spec)
    return sat_spec, unsat_spec


# ---------------------------------------------------------------------------
# Shared test helpers
# ---------------------------------------------------------------------------


def _run_verify_cli(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(_VERIFY_SCRIPT), *args],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )


def _solve_and_gate(
    theory_name: str,
    sat_spec: dict[str, Any],
    unsat_spec: dict[str, Any],
    *,
    check_nontriviality: bool,
) -> Any:
    theory = load_theory(theory_name)
    res_sat = theory.solve(sat_spec)
    res_unsat = theory.solve(unsat_spec)
    return run_gates(
        sat_spec,
        res_sat,
        res_unsat,
        check_nontriviality=check_nontriviality,
        twin_spec=unsat_spec,
    )


def _write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8"
    )
    return path


_SCALAR_BOUND_KEY: dict[str, str] = {
    "critical_path_scheduling": "deadline",
    "weighted_exclusion": "budget",
    "parallel_workflow_cover": "workers",
    "bipartite_vertex_cover": "k",
    "pair_exclusion": "capacity",
}


def _mutate_sink_bound_and_refresh(
    doc: dict[str, Any],
    target_sink: str,
    new_bound: int | float,
) -> dict[str, Any]:
    """Adjust target_sink scalar bound, incoming edge offset, supergraph copy, and formal_records."""
    mut = copy.deepcopy(doc)
    mut["twin_path"] = None
    sink_spec = mut["unit_specs"][target_sink]
    theory_name = sink_spec["theory"]
    field = _SCALAR_BOUND_KEY[theory_name]
    cur_bound = load_theory(theory_name).scalar_bound(sink_spec)
    delta = int(round(float(new_bound) - float(cur_bound)))
    sink_spec[field] = new_bound
    if mut.get("supergraph_unit_specs") and target_sink in mut["supergraph_unit_specs"]:
        mut["supergraph_unit_specs"][target_sink][field] = new_bound
    for edge in mut["edges"]:
        if edge["to"].startswith(f"{target_sink}.") and not edge["to"].endswith(".entities"):
            edge["offset"] = int(edge.get("offset", 0)) + delta
    dag = MacroDAG.from_edge_list(mut["edges"], copy.deepcopy(mut["unit_specs"]))
    mut["formal_records"] = dag.run()
    return mut


# ===========================================================================
# Pillar 1: Gate 4 [nontriviality-cliff] Boundary Suite (All 8 Theories)
# ===========================================================================

_SCALAR_CLIFF_CASES: list[
    tuple[
        str,
        Callable[..., dict[str, Any]],
        str,
        int | float,
        int | float,
        int | float,
        int | float,
    ]
] = [
    ("critical_path_scheduling", _make_critical_path_spec, "deadline", 8, 11, 4, 1),
    ("weighted_exclusion", _make_weighted_exclusion_spec, "budget", 4.0, 10.0, 2.0, 1.0),
    ("parallel_workflow_cover", _make_parallel_workflow_spec, "workers", 4, 6, 2, 1),
    ("bipartite_vertex_cover", _make_bipartite_cover_spec, "k", 4, 7, 2, 1),
    ("pair_exclusion", _make_pair_exclusion_spec, "capacity", 4, 7, 2, 1),
]


@pytest.mark.parametrize(
    ("theory_name", "builder", "field", "theta", "u_triv", "l_triv", "step"),
    _SCALAR_CLIFF_CASES,
    ids=[row[0] for row in _SCALAR_CLIFF_CASES],
)
def test_gate4_exact_off_by_one_cliffs_all_scalar_theories(
    theory_name: str,
    builder: Callable[..., dict[str, Any]],
    field: str,
    theta: int | float,
    u_triv: int | float,
    l_triv: int | float,
    step: int | float,
) -> None:
    """Gate 4a [sat-upper-cliff] (< U_triv) and Gate 4b [unsat-lower-cliff] (>= L_triv) enforce exact off-by-one cliffs."""
    theory = load_theory(theory_name)
    base_spec = builder()
    assert theory.has_scalar_bound() is True
    assert theory.scalar_bound(base_spec) == theta
    assert theory.trivial_sat_bound(base_spec) == u_triv
    assert theory.trivial_unsat_bound(base_spec) == l_triv

    valid_sat = {**base_spec, field: u_triv - step}
    valid_unsat = {**base_spec, field: l_triv}
    assert _solve_and_gate(
        theory_name, valid_sat, valid_unsat, check_nontriviality=True
    ).passed is True

    # Gate 4a [sat-upper-cliff] rejects == U_triv and > U_triv
    for bad_sat_val in (u_triv, u_triv + step):
        trivial_sat = {**base_spec, field: bad_sat_val}
        res_4a = _solve_and_gate(
            theory_name, trivial_sat, valid_unsat, check_nontriviality=True
        )
        assert res_4a.passed is False
        assert res_4a.gate == 4
        assert res_4a.signal is not None and "Gate 4a" in res_4a.signal

    # Gate 4b [unsat-lower-cliff] rejects < L_triv (L_triv - step)
    trivial_unsat = {**base_spec, field: l_triv - step}
    res_4b = _solve_and_gate(
        theory_name, valid_sat, trivial_unsat, check_nontriviality=True
    )
    assert res_4b.passed is False
    assert res_4b.gate == 4
    assert res_4b.signal is not None and "Gate 4b" in res_4b.signal

    # Default check_nontriviality=False preserves backwards compatibility
    assert _solve_and_gate(
        theory_name,
        {**base_spec, field: u_triv},
        trivial_unsat,
        check_nontriviality=False,
    ).passed is True


def test_weighted_exclusion_float_epsilon_and_disconnected_cliffs() -> None:
    """T1.2b float cliffs enforce strict U_triv / L_triv and per-component bounds."""
    theory = WeightedExclusionTheory()

    # Non-dyadic fractional weights (0.1x): tau_w=0.4, U_triv=1.0, L_triv=0.2
    frac_base = _make_weighted_exclusion_spec(budget=0.4, scale_weights=0.1)
    u_triv = theory.trivial_sat_bound(frac_base)
    l_triv = theory.trivial_unsat_bound(frac_base)
    assert u_triv == pytest.approx(1.0)
    assert l_triv == pytest.approx(0.2)

    eps = 1e-6
    pass_res = _solve_and_gate(
        "weighted_exclusion",
        {**frac_base, "budget": u_triv - eps},
        {**frac_base, "budget": l_triv},
        check_nontriviality=True,
    )
    assert pass_res.passed is True

    fail_4a = _solve_and_gate(
        "weighted_exclusion",
        {**frac_base, "budget": u_triv},
        {**frac_base, "budget": l_triv},
        check_nontriviality=True,
    )
    assert fail_4a.passed is False and fail_4a.gate == 4

    fail_4b = _solve_and_gate(
        "weighted_exclusion",
        {**frac_base, "budget": u_triv - eps},
        {**frac_base, "budget": l_triv - eps},
        check_nontriviality=True,
    )
    assert fail_4b.passed is False and fail_4b.gate == 4

    # Sub-ULP deficit rejected; tiny finite deficit accepted and verifiable
    tiny_twin = theory.make_twin(frac_base, deficit=1e-12)
    assert tiny_twin["budget"] < 0.4
    assert theory.solve(tiny_twin).sat is False
    with pytest.raises(ValueError):
        theory.make_twin(frac_base, deficit=1e-30)

    # Disconnected components with opposite lighter sides:
    # Comp 1: (3, 2, 1, 3) -> sides (4, 5), min=4; Comp 2: (6, 2, 2, 4) -> sides (8, 6), min=6.
    # Per-component U_triv = 10.0 < global aligned min(12, 11) = 11.0.
    disc_spec: dict[str, Any] = {
        "theory": "weighted_exclusion",
        "entities": ["a1", "b1", "c1", "d1", "a2", "b2", "c2", "d2"],
        "conflicts": [
            ["a1", "b1"], ["b1", "c1"], ["c1", "d1"],
            ["a2", "b2"], ["b2", "c2"], ["c2", "d2"],
        ],
        "weights": {
            "a1": 3, "b1": 2, "c1": 1, "d1": 3,
            "a2": 6, "b2": 2, "c2": 2, "d2": 4,
        },
        "budget": 10.25,
    }
    assert theory.trivial_sat_bound(disc_spec) == 10.0
    unsat_disc = theory.make_twin(disc_spec, deficit=5.0)
    fail_disc = _solve_and_gate(
        "weighted_exclusion", disc_spec, unsat_disc, check_nontriviality=True
    )
    assert fail_disc.passed is False
    assert fail_disc.gate == 4
    assert fail_disc.signal is not None and "Gate 4a" in fail_disc.signal
    assert _solve_and_gate(
        "weighted_exclusion",
        {**disc_spec, "budget": 9.75},
        unsat_disc,
        check_nontriviality=True,
    ).passed is True

    # Fractional slack=1.5 + multi-deficit=1.5 passes schema & certifying verifier
    sat_frac, unsat_frac = synthesize_weighted_exclusion_pair(
        target_cut_weight=5.0,
        seed=42,
        slack=1.5,
        deficit=1.5,
        check_nontriviality=True,
    )
    assert sat_frac["budget"] == pytest.approx(6.5)
    assert unsat_frac["budget"] == pytest.approx(3.5)
    CertifiedWeightedExclusionSpec.model_validate(sat_frac)
    CertifiedWeightedExclusionSpec.model_validate(unsat_frac)
    ok_sat_w, msg_sat_w = weighted_exclusion_verify_candidate(sat_frac)
    ok_unsat_w, msg_unsat_w = weighted_exclusion_verify_candidate(unsat_frac)
    assert ok_sat_w is True, msg_sat_w
    assert ok_unsat_w is True, msg_unsat_w


@pytest.mark.parametrize(
    ("theory_name", "pair_factory"),
    [
        ("step_precedence", _make_step_precedence_pair),
        ("binary_clause_logic", _make_binary_clause_pair),
        ("temporal_clause_logic", _make_temporal_clause_pair),
    ],
)
def test_structural_theories_skip_gate4_and_reject_invalid_deficits(
    theory_name: str,
    pair_factory: Callable[[], tuple[dict[str, Any], dict[str, Any]]],
) -> None:
    """Structural theories skip Gate 4 [nontriviality-cliff] cleanly and enforce unit-deficit guard."""
    theory = load_theory(theory_name)
    assert theory.has_scalar_bound() is False
    sat_spec, unsat_spec = pair_factory()

    for fn in (theory.scalar_bound, theory.trivial_sat_bound, theory.trivial_unsat_bound):
        with pytest.raises(NotImplementedError):
            fn(sat_spec)

    res_sat = theory.solve(sat_spec)
    res_unsat = theory.solve(unsat_spec)
    assert run_gates(
        sat_spec, res_sat, res_unsat, check_nontriviality=True, twin_spec=unsat_spec
    ).passed is True
    # Structural early-exit occurs before Gate 4 [nontriviality-cliff] twin_spec inspection
    assert run_gates(
        sat_spec, res_sat, res_unsat, check_nontriviality=True, twin_spec={"bad": 1}
    ).passed is True

    assert theory.make_twin(sat_spec, deficit=1.0) == unsat_spec
    for invalid_def in (True, False, 0, -1, 0.0, float("nan"), float("inf"), float("-inf"), "1"):
        with pytest.raises(ValueError):
            theory.make_twin(sat_spec, deficit=cast(Any, invalid_def))
    for non_unit_def in (2, 0.5, 1.5):
        with pytest.raises(NotImplementedError):
            theory.make_twin(sat_spec, deficit=non_unit_def)


def test_gate4_malformed_twin_spec_and_non_finite_cliff_raise_spec_contract_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Malformed twin_spec and bool/NaN/inf cliff scalars raise SpecContractError."""
    theory = CriticalPathTheory()
    sat_spec = _make_critical_path_spec(deadline=11)  # at U_triv
    unsat_spec = _make_critical_path_spec(deadline=4)
    res_sat = theory.solve(sat_spec)
    res_unsat = theory.solve(unsat_spec)

    # _validate_twin_spec runs before Gate 4a [sat-upper-cliff] check
    for bad_twin in (
        "not_a_dict",
        {**unsat_spec, "theory": "bipartite_vertex_cover"},
        {k: v for k, v in unsat_spec.items() if k != "durations"},
    ):
        with pytest.raises(SpecContractError):
            run_gates(
                sat_spec,
                res_sat,
                res_unsat,
                check_nontriviality=True,
                twin_spec=cast(Any, bad_twin),
            )

    # Non-finite or bool return values from any Gate 4 [nontriviality-cliff] method raise SpecContractError
    good_sat = _make_critical_path_spec(deadline=9)
    good_res_sat = theory.solve(good_sat)
    for method_name in ("scalar_bound", "trivial_sat_bound", "trivial_unsat_bound"):
        with monkeypatch.context() as mctx:
            for bad_scalar in (True, False, float("nan"), float("inf"), float("-inf")):
                mctx.setattr(
                    CriticalPathTheory,
                    method_name,
                    lambda _self, _s, val=bad_scalar: val,
                )
                with pytest.raises(SpecContractError):
                    run_gates(
                        good_sat,
                        good_res_sat,
                        res_unsat,
                        check_nontriviality=True,
                        twin_spec=unsat_spec,
                    )


def test_make_twin_mutation_purity_and_cliff_order_invariance() -> None:
    """R11 [mutable-input]: make_twin does not alias input; cliffs are order-invariant."""
    all_specs = [
        _make_critical_path_spec(),
        _make_weighted_exclusion_spec(),
        _make_parallel_workflow_spec(),
        _make_bipartite_cover_spec(),
        _make_pair_exclusion_spec(),
        _make_step_precedence_pair()[0],
        _make_binary_clause_pair()[0],
        _make_temporal_clause_pair()[0],
    ]
    for spec in all_specs:
        theory = load_theory(spec["theory"])
        snapshot = copy.deepcopy(spec)
        twin = theory.make_twin(spec)
        for val in twin.values():
            if isinstance(val, list):
                val.append("__mutated__")
            elif isinstance(val, dict):
                val["__mutated__"] = 999
        assert spec == snapshot

    # Reversing entity/edge lists must leave U_triv and L_triv invariant across scalar theories
    permute_targets = [
        ("critical_path_scheduling", _make_critical_path_spec(), "entities", "dependencies"),
        ("weighted_exclusion", _make_weighted_exclusion_spec(), "entities", "conflicts"),
        ("parallel_workflow_cover", _make_parallel_workflow_spec(), "entities", "dependencies"),
        ("bipartite_vertex_cover", _make_bipartite_cover_spec(), "vertices", "edges"),
        ("pair_exclusion", _make_pair_exclusion_spec(), "objects", "predation"),
    ]
    for tname, spec, node_key, edge_key in permute_targets:
        th = load_theory(tname)
        reordered = copy.deepcopy(spec)
        reordered[node_key] = list(reversed(spec[node_key]))
        reordered[edge_key] = [list(reversed(e)) for e in reversed(spec[edge_key])]
        assert th.trivial_sat_bound(reordered) == th.trivial_sat_bound(spec)
        assert th.trivial_unsat_bound(reordered) == th.trivial_unsat_bound(spec)


# ===========================================================================
# Pillar 2: T1.1 Connected Split-Cover Uniqueness + Positive Slack
# ===========================================================================


def test_bipartite_vertex_cover_connected_split_cover_unique_slack_and_deficit() -> None:
    """T1.1 connected split-cover simultaneously achieves unique MVC, slack > 0, Gate 4 [nontriviality-cliff]."""
    theory = BipartiteVertexCoverTheory()

    sat_spec, unsat_spec = synthesize_bipartite_vertex_cover_pair(
        target_tau=4,
        seed=42,
        unique_cover=True,
        slack=2,
        deficit=2,
        check_nontriviality=True,
    )
    assert count_min_vertex_covers(sat_spec) == 1
    assert sat_spec["tau"] == 4
    assert sat_spec["k"] == 6
    assert unsat_spec["k"] == 2

    graph = nx.Graph()
    graph.add_nodes_from(sat_spec["vertices"])
    graph.add_edges_from(sat_spec["edges"])
    assert nx.is_connected(graph)

    u_triv = theory.trivial_sat_bound(sat_spec)
    l_triv = theory.trivial_unsat_bound(unsat_spec)
    assert 4 <= sat_spec["k"] < u_triv
    assert l_triv <= unsat_spec["k"] < 4

    gate_res = run_gates(
        sat_spec,
        theory.solve(sat_spec),
        theory.solve(unsat_spec),
        check_nontriviality=True,
        twin_spec=unsat_spec,
    )
    assert gate_res.passed is True

    CertifiedBipartiteVertexCoverSpec.model_validate(sat_spec)
    CertifiedBipartiteVertexCoverSpec.model_validate(unsat_spec)
    assert bipartite_vertex_cover_verify(sat_spec, require_cert=True) is True
    assert bipartite_vertex_cover_verify(unsat_spec, require_cert=True) is True
    ok_sat, msg_sat = bipartite_vertex_cover_verify_candidate(sat_spec)
    ok_unsat, msg_unsat = bipartite_vertex_cover_verify_candidate(unsat_spec)
    assert ok_sat is True, msg_sat
    assert ok_unsat is True, msg_unsat

    # Also verify single-call synthesize() at tau=3, unique_cover=True, slack=1
    single_sat = synthesize_bipartite_vertex_cover(
        target_tau=3,
        seed=7,
        unique_cover=True,
        slack=1,
        deficit=1,
        check_nontriviality=True,
    )
    assert single_sat is not None
    assert count_min_vertex_covers(single_sat) == 1
    assert single_sat["k"] == 4 < theory.trivial_sat_bound(single_sat)


def test_bipartite_vertex_cover_rejects_suboptimal_cover_and_forged_certs() -> None:
    """P5 [candidate-contract]: suboptimal SAT cover and forged UNSAT matching fail."""
    sat_spec, unsat_spec = synthesize_bipartite_vertex_cover_pair(
        target_tau=4,
        seed=42,
        unique_cover=True,
        slack=2,
        deficit=2,
        check_nontriviality=True,
    )

    # Suboptimal SAT cover tamper: valid cover of size tau + 1 <= k_sat must fail
    extra_vertex = next(
        v for v in sat_spec["vertices"] if v not in sat_spec["Vertex_cover"]
    )
    suboptimal_sat = copy.deepcopy(sat_spec)
    suboptimal_sat["Vertex_cover"].append(extra_vertex)
    with pytest.raises(ValidationError):
        CertifiedBipartiteVertexCoverSpec.model_validate(suboptimal_sat)
    assert bipartite_vertex_cover_verify(suboptimal_sat, require_cert=True) is False
    ok_sub, _ = bipartite_vertex_cover_verify_candidate(suboptimal_sat)
    assert ok_sub is False

    # Forged UNSAT matching tamper: truncated matching of size == k_unsat
    forged_trunc = copy.deepcopy(unsat_spec)
    forged_trunc["unsat_certificate"]["matching"] = forged_trunc["unsat_certificate"][
        "matching"
    ][:2]
    assert bipartite_vertex_cover_verify(forged_trunc, require_cert=True) is False
    ok_trunc, _ = bipartite_vertex_cover_verify_candidate(forged_trunc)
    assert ok_trunc is False

    # Overshoot / lower-bound violations rejected
    with pytest.raises(ValueError):
        synthesize_bipartite_vertex_cover(
            target_tau=4, deficit=5, seed=42
        )
    with pytest.raises(ValueError):
        synthesize_bipartite_vertex_cover(
            target_tau=4, deficit=3, check_nontriviality=True, seed=42
        )


# ===========================================================================
# Pillar 3: T1.2 Multi-Deficit, Backtracking, Odd-Parity, & Intermediate Guard
# ===========================================================================


def test_pair_exclusion_multi_deficit_backtracking_and_zero_cap_boundary() -> None:
    """T1.2 multi-deficit UNSAT, capacity=0, overshoot, mismatch, & backtracking."""
    theory = PairExclusionTheory()
    sat_spec, unsat_spec = synthesize_pair_exclusion_pair(
        target_tau=4,
        n_objects=13,
        slack=1,
        deficit=2,
        check_nontriviality=True,
        seed=42,
        budget=300,
    )
    assert sat_spec["capacity"] == 5
    assert unsat_spec["capacity"] == 2
    assert sat_spec["capacity"] < theory.trivial_sat_bound(sat_spec)
    assert unsat_spec["capacity"] >= theory.trivial_unsat_bound(unsat_spec)
    assert sat_spec["puzzle_grade"]["n_backtracking_steps"] >= 1
    assert sat_spec["puzzle_grade"]["tier"] != "REJECT"
    assert sat_spec["solvable_at_tau"] is True
    assert sat_spec["alcuin"] == 4

    # Cross-check solvable_at_tau against direct solver call at capacity=tau
    assert theory.solve({**sat_spec, "capacity": 4}).sat is True

    CertifiedPuzzleSpec.model_validate(sat_spec)
    CertifiedPuzzleSpec.model_validate(unsat_spec)
    assert pair_exclusion_verify(sat_spec, require_cert=True) is True
    assert pair_exclusion_verify(unsat_spec, require_cert=True) is True
    assert run_gates(
        sat_spec,
        theory.solve(sat_spec),
        theory.solve(unsat_spec),
        check_nontriviality=True,
        twin_spec=unsat_spec,
    ).passed is True

    # Deficit overshoot raises ValueError
    with pytest.raises(ValueError):
        theory.make_twin(sat_spec, deficit=5)

    # Deficit == tau gives capacity=0: solver UNSAT, Gate 4b [unsat-lower-cliff] fails, schema/verifier reject
    zero_twin = theory.make_twin(sat_spec, deficit=4)
    assert zero_twin["capacity"] == 0
    zero_res = theory.solve(zero_twin)
    assert zero_res.sat is False
    gate_zero = run_gates(
        sat_spec,
        theory.solve(sat_spec),
        zero_res,
        check_nontriviality=True,
        twin_spec=zero_twin,
    )
    assert gate_zero.passed is False and gate_zero.gate == 4
    with pytest.raises(ValueError, match="capacity"):
        pair_exclusion_verify(zero_twin, require_cert=False)

    # Mismatched unsat_certificate.capacity rejected
    bad_cert = copy.deepcopy(unsat_spec)
    bad_cert["unsat_certificate"]["capacity"] = 1
    with pytest.raises(ValidationError):
        CertifiedPuzzleSpec.model_validate(bad_cert)
    assert pair_exclusion_verify(bad_cert, require_cert=True) is False


def test_pair_exclusion_honest_alcuin_and_solvable_at_tau_on_deadlock() -> None:
    """K_{1,3} (tau=1) solved at capacity=2 records alcuin=2, solvable_at_tau=False."""
    theory = PairExclusionTheory()
    objs = ["escort", "a", "b", "c", "d"]
    spec_k13: dict[str, Any] = {
        "theory": "pair_exclusion",
        "objects": objs,
        "escort": "escort",
        "start": {o: "L" for o in objs},
        "goal": {o: "R" for o in objs},
        "predation": [["a", "b"], ["a", "c"], ["a", "d"]],
        "capacity": 2,
    }
    assert theory.trivial_sat_bound(spec_k13) == 2
    assert theory.solve({**spec_k13, "capacity": 1}).sat is False
    assert theory.solve({**spec_k13, "capacity": 2}).sat is True
    res_sat = theory.solve(spec_k13)
    assert res_sat.sat is True
    cert = certify_pair_exclusion_sat(spec_k13, res_sat, theory=theory)
    assert cert["alcuin"] == 2
    assert cert["solvable_at_tau"] is False
    assert cert["puzzle_grade"]["tier"] == "REJECT"
    assert "unsolvable_at_tau" in cert["puzzle_grade"]["rejection_reasons"]
    CertifiedPuzzleSpec.model_validate(cert)
    assert pair_exclusion_verify(cert, require_cert=True) is True

    # Disconnected 2 K_{1,3}: tau = 2, B = 2, C_split = 4 -> U_triv = min(2 + 1, 4) = 3
    # Cross-component core swap solves 2 K_{1,3} at capacity=2 (UNSAT at 1, SAT at 2 and 3)
    objs_two_k13 = ["escort", "a1", "a2", "a3", "a4", "b1", "b2", "b3", "b4"]
    spec_two_k13: dict[str, Any] = {
        "theory": "pair_exclusion",
        "objects": objs_two_k13,
        "escort": "escort",
        "start": {o: "L" for o in objs_two_k13},
        "goal": {o: "R" for o in objs_two_k13},
        "predation": [
            ["a1", "a2"],
            ["a1", "a3"],
            ["a1", "a4"],
            ["b1", "b2"],
            ["b1", "b3"],
            ["b1", "b4"],
        ],
        "capacity": 3,
    }
    assert theory.trivial_sat_bound(spec_two_k13) == 3
    assert theory.solve({**spec_two_k13, "capacity": 1}).sat is False
    assert theory.solve({**spec_two_k13, "capacity": 2}).sat is True
    assert theory.solve({**spec_two_k13, "capacity": 3}).sat is True

    # K_{2,5}: tau = 2, B = 2, C_split = 5, alcuin = 3 -> U_triv = min(2 + 1, 5) = 3
    objs_k25 = ["escort", "a1", "a2", "b1", "b2", "b3", "b4", "b5"]
    spec_k25: dict[str, Any] = {
        "theory": "pair_exclusion",
        "objects": objs_k25,
        "escort": "escort",
        "start": {o: "L" for o in objs_k25},
        "goal": {o: "R" for o in objs_k25},
        "predation": [[u, v] for u in ("a1", "a2") for v in ("b1", "b2", "b3", "b4", "b5")],
        "capacity": 3,
    }
    assert theory.trivial_sat_bound(spec_k25) == 3
    assert theory.solve({**spec_k25, "capacity": 2}).sat is False
    assert theory.solve({**spec_k25, "capacity": 3}).sat is True


def test_pair_exclusion_macro_dag_odd_parity_and_non_passive_intermediate_rejection(
    tmp_path: Path,
) -> None:
    """MacroDAG enforces T1.2 odd-parity L_min and rejects non-passive T1.2 slack."""
    # Positive scale: cp=6 with slack=1 (req=7), deficit=1 (req=5) -> both odd
    t12_pos_skel = {
        "edges": [
            {
                "from": "u1:T1.2.Min_solution_steps",
                "to": "u2:T2.2a.deadline",
                "scale": 1,
                "offset": 0,
                "causal_primitive": "TIME_CONSUMPTION",
            }
        ],
        "units": {
            "u1:T1.2": {"synthesizer_params": {"target_tau": 2, "n_objects": 7, "budget": 500}},
            "u2:T2.2a": {
                "synthesizer_params": {
                    "target_n": 6,
                    "target_critical_path_min": 6,
                    "target_critical_path_max": 6,
                }
            },
        },
    }
    t12_pos_path = _write_json(tmp_path / "t12_pos_skel.json", t12_pos_skel)
    sat_pos, unsat_pos = synthesize_dag(
        str(t12_pos_path),
        name="t12_pos",
        seed=42,
        output_dir=tmp_path,
        mode="training",
        slack=1,
        deficit=1,
    )
    sat_pos_doc = json.loads(Path(sat_pos).read_text(encoding="utf-8"))
    unsat_pos_doc = json.loads(Path(unsat_pos).read_text(encoding="utf-8"))
    sat_lmin = sat_pos_doc["formal_records"]["u1:T1.2"]["L_min"]
    unsat_lmin = unsat_pos_doc["formal_records"]["u1:T1.2"]["L_min"]
    assert sat_lmin % 2 == 1 and sat_lmin >= 7
    assert unsat_lmin % 2 == 1 and 3 <= unsat_lmin <= 5

    # Positive scale on-disk config linear_min_t12_t22a (k_star = 7) with deficit=2
    sat_disk, unsat_disk = synthesize_dag(
        str(_CONFIGS_DIR / "linear_min_t12_t22a.json"),
        name="t12_disk_pos",
        seed=42,
        output_dir=tmp_path,
        mode="training",
        slack=0,
        deficit=2,
    )
    sat_disk_doc = json.loads(Path(sat_disk).read_text(encoding="utf-8"))
    unsat_disk_doc = json.loads(Path(unsat_disk).read_text(encoding="utf-8"))
    assert sat_disk_doc["formal_records"]["u1:T1.2"]["L_min"] == 7
    assert unsat_disk_doc["formal_records"]["u1:T1.2"]["L_min"] == 5

    # Negative scale on-disk: budget_t12_t22a (scale=-1, offset=12, k_star=7)
    # slack=0, deficit=2 -> x_sat=5, x_unsat=7 (both odd >= 3)
    sat_neg_disk, unsat_neg_disk = synthesize_dag(
        str(_CONFIGS_DIR / "budget_t12_t22a.json"),
        name="t12_neg_disk",
        seed=42,
        output_dir=tmp_path,
        mode="training",
        slack=0,
        deficit=2,
    )
    sat_neg_disk_doc = json.loads(Path(sat_neg_disk).read_text(encoding="utf-8"))
    unsat_neg_disk_doc = json.loads(Path(unsat_neg_disk).read_text(encoding="utf-8"))
    assert sat_neg_disk_doc["formal_records"]["u1:T1.2"]["L_min"] == 5
    assert unsat_neg_disk_doc["formal_records"]["u1:T1.2"]["L_min"] == 7

    # Negative scale with slack=1, deficit=1 (tau=3, n_objects=9, offset=12, cp=6):
    # k_star=6 -> x_sat=5 (snapped down from 6); k_unsat=5 -> x_unsat=7 (odd).
    t12_neg_skel = {
        "edges": [
            {
                "from": "u1:T1.2.Min_solution_steps",
                "to": "u2:T2.2a.deadline",
                "scale": -1,
                "offset": 12,
                "causal_primitive": "BUDGET_CONSUMPTION",
            }
        ],
        "units": {
            "u1:T1.2": {"synthesizer_params": {"target_tau": 3, "n_objects": 9, "budget": 500}},
            "u2:T2.2a": {
                "synthesizer_params": {
                    "target_n": 7,
                    "duration_range": [1, 3],
                    "target_critical_path_min": 6,
                    "target_critical_path_max": 6,
                }
            },
        },
    }
    t12_neg_path = _write_json(tmp_path / "t12_neg_off12_tau3.json", t12_neg_skel)
    sat_neg, unsat_neg = synthesize_dag(
        str(t12_neg_path),
        name="t12_neg",
        seed=42,
        output_dir=tmp_path,
        mode="training",
        slack=1,
        deficit=1,
    )
    sat_neg_doc = json.loads(Path(sat_neg).read_text(encoding="utf-8"))
    unsat_neg_doc = json.loads(Path(unsat_neg).read_text(encoding="utf-8"))
    assert sat_neg_doc["formal_records"]["u1:T1.2"]["L_min"] == 5
    assert unsat_neg_doc["formal_records"]["u1:T1.2"]["L_min"] == 7
    assert _run_verify_cli([sat_neg, unsat_neg]).returncode == 0

    # slack=3 on budget_t12_t22a aligns req=2 down to 1 < 3 -> ValueError
    with pytest.raises(ValueError, match="target L_min=1 < 3"):
        synthesize_dag(
            str(_CONFIGS_DIR / "budget_t12_t22a.json"),
            name="t12_neg_bad",
            seed=42,
            output_dir=tmp_path,
            mode="training",
            slack=3,
            deficit=1,
        )

    # Non-passive T1.2 intermediate (u1:T2.2b -> u2:T1.2.capacity -> u3:T2.2a.deadline)
    t12_mid_edges = [
        {
            "from": "u1:T2.2b.Antichain_size",
            "to": "u2:T1.2.capacity",
            "scale": 1,
            "offset": 0,
            "causal_primitive": "CAPACITY_ALLOCATION",
        },
        {
            "from": "u2:T1.2.Min_solution_steps",
            "to": "u3:T2.2a.deadline",
            "scale": 1,
            "offset": 0,
            "causal_primitive": "TIME_CONSUMPTION",
        },
    ]
    mid_t12_spec = _make_pair_exclusion_spec(capacity=4)
    del mid_t12_spec["capacity"]
    sink_critical_path = _make_critical_path_spec(deadline=8)
    del sink_critical_path["deadline"]
    dag = MacroDAG.from_edge_list(
        t12_mid_edges,
        {"u1:T2.2b": {}, "u2:T1.2": mid_t12_spec, "u3:T2.2a": sink_critical_path},
    )
    assert dag.backward_bounds(sink_slack={"u3:T2.2a": 0})
    with pytest.raises(ValueError, match="non-passive T1.2 intermediate"):
        dag.backward_bounds(sink_slack={"u3:T2.2a": 1})

    for is_fixed in (False, True):
        mid_unit = (
            {"fixed_spec": _make_pair_exclusion_spec(capacity=4), "fixed_spec_unsat": _make_pair_exclusion_spec(capacity=4)}
            if is_fixed
            else {"synthesizer_params": {"target_tau": 2, "n_objects": 7}}
        )
        skel = {
            "unsat_pattern": "upstream_induced",
            "unsat_target_unit": "u3:T2.2a",
            "edges": t12_mid_edges,
            "units": {
                "u1:T2.2b": {"synthesizer_params": {}},
                "u2:T1.2": mid_unit,
                "u3:T2.2a": {"synthesizer_params": {"target_n": 6, "target_critical_path_min": 5, "target_critical_path_max": 5}},
            },
        }
        skel_path = _write_json(tmp_path / f"t12_mid_{is_fixed}.json", skel)
        with pytest.raises(ValueError, match="non-passive T1.2 intermediate"):
            synthesize_dag(
                str(skel_path),
                name=f"t12_mid_out_{is_fixed}",
                seed=42,
                output_dir=tmp_path,
                mode="training",
                slack=1,
                deficit=1,
            )


# ===========================================================================
# Pillar 4: MacroDAG Sink-Side Calibration Adversarial Cases
# ===========================================================================


def test_macro_dag_negative_scale_budget_consumption(tmp_path: Path) -> None:
    """Negative scale (BUDGET_CONSUMPTION) lowers x_sat and raises x_unsat."""
    sat_p, unsat_p = synthesize_dag(
        str(_CONFIGS_DIR / "budget_t21_t22a.json"),
        name="neg_scale",
        seed=42,
        output_dir=tmp_path,
        mode="training",
        slack=2,
        deficit=2,
        check_nontriviality=True,
    )
    sat_doc = json.loads(Path(sat_p).read_text(encoding="utf-8"))
    unsat_doc = json.loads(Path(unsat_p).read_text(encoding="utf-8"))

    # edge: y = -x + 12, k_star = 7 => x_star = 5; slack=2 => x_sat<=3; deficit=2 => x_unsat>=7
    x_sat = sat_doc["formal_records"]["u1:T2.1"]["longest_path_hops"]
    x_unsat = unsat_doc["formal_records"]["u1:T2.1"]["longest_path_hops"]
    y_sat = sat_doc["unit_specs"]["u2:T2.2a"]["deadline"]
    y_unsat = unsat_doc["unit_specs"]["u2:T2.2a"]["deadline"]
    assert x_sat <= 3 and y_sat >= 9
    assert x_unsat >= 7 and y_unsat <= 5
    assert sat_doc["formal_records"]["u2:T2.2a"]["sat"] is True
    assert unsat_doc["formal_records"]["u2:T2.2a"]["sat"] is False
    assert _unit_sat_map(unsat_doc["formal_records"])["u1:T2.1"] is True

    proc = _run_verify_cli([sat_p, unsat_p, "--check-nontriviality"])
    assert proc.returncode == 0, proc.stderr


def test_macro_dag_non_unit_scale_stepping_and_signed_chains(tmp_path: Path) -> None:
    """|scale| > 1 stepping and multi-hop signed chain pinning keep TC4 [single-unsat-core] isolated."""
    # Direct _solve_unsat_x checks where unstepped _solve_for_x misses k_star - deficit
    # scale=3, offset=1, k_star=10, deficit=2 => k_unsat=8, ceil(7/3)=3 -> 10 (must step to 2 -> 7)
    x_pos = _solve_unsat_x(10, 2, 3, 1)
    assert x_pos == 2 and 3 * x_pos + 1 <= 8
    # scale=-3, offset=20, k_star=10, deficit=2 => k_unsat=8, floor(-12/-3)=4 -> 8,
    # and k_star=11, deficit=2 => k_unsat=9, offset=20 -> floor(-11/-3)=3 -> 11 (must step to 4 -> 8)
    x_neg = _solve_unsat_x(11, 2, -3, 20)
    assert x_neg == 4 and -3 * x_neg + 20 <= 9

    # Multi-hop signed _solve_upstream_x: (+2, +0) then (-3, +20)
    req, want_upper = _solve_upstream_x(8, -3, 20, want_upper=True)
    assert req == 4 and want_upper is False
    req2, want_upper2 = _solve_upstream_x(req, 2, 0, want_upper=want_upper)
    assert req2 == 2 and want_upper2 is False

    # E2E |scale| > 1 for both scale=+2 and scale=-2 exercising _solve_unsat_x stepping
    for label, scale, offset, target_cp in (
        ("pos2", 2, 1, 10),
        ("neg2", -2, 30, 11),
    ):
        skel = {
            "unsat_pattern": "upstream_induced",
            "unsat_target_unit": "u2:T2.2a",
            "edges": [
                {
                    "from": "u1:T2.1.Longest_path_hops",
                    "to": "u2:T2.2a.deadline",
                    "scale": scale,
                    "offset": offset,
                    "causal_primitive": "TIME_CONSUMPTION" if scale > 0 else "BUDGET_CONSUMPTION",
                }
            ],
            "units": {
                "u1:T2.1": {"synthesizer_params": {"budget": 500}},
                "u2:T2.2a": {
                    "synthesizer_params": {
                        "target_n": 7,
                        "duration_range": [1, 4],
                        "target_critical_path_min": target_cp,
                        "target_critical_path_max": target_cp,
                    }
                },
            },
        }
        skel_path = _write_json(tmp_path / f"scale_{label}.json", skel)
        sat_p, unsat_p = synthesize_dag(
            str(skel_path),
            name=f"scale_{label}",
            seed=42,
            output_dir=tmp_path,
            mode="training",
            slack=1,
            deficit=2,
            check_nontriviality=True,
        )
        sat_doc = json.loads(Path(sat_p).read_text(encoding="utf-8"))
        unsat_doc = json.loads(Path(unsat_p).read_text(encoding="utf-8"))
        k_star = sat_doc["formal_records"]["u2:T2.2a"]["critical_path_length"]
        assert sat_doc["unit_specs"]["u2:T2.2a"]["deadline"] >= k_star + 1
        assert unsat_doc["unit_specs"]["u2:T2.2a"]["deadline"] <= k_star - 2
        proc = _run_verify_cli([sat_p, unsat_p, "--check-nontriviality"])
        assert proc.returncode == 0, proc.stderr

    # Verify Step 1 fix: x_sat > x_unsat controls anti-shortcut pinning regardless of hop-1 sign
    # Case A: hop-1 scale > 0 followed by negative hop downstream -> x_sat=4 < x_unsat=6
    spec_flip_pos_neg, _ = _synthesize_unsat_source_unit(
        {
            "edges": [
                {"from": "u1:T1.1.Vertex_cover_size", "to": "u2:T2.2a.deadline", "scale": 1, "offset": 0}
            ]
        },
        "u1:T1.1",
        "bipartite_vertex_cover",
        x_sat=4,
        x_unsat=6,
        sat_source_spec={},
        params={"unique_cover": True},
        next_seed=lambda: 42,
        check_nontriviality=True,
    )
    assert spec_flip_pos_neg["k"] == 6
    assert BipartiteVertexCoverTheory().solve(spec_flip_pos_neg).sat is True

    # Case B: hop-1 scale < 0 followed by negative hop downstream -> x_sat=6 > x_unsat=4
    spec_flip_neg_neg, _ = _synthesize_unsat_cover_source(
        "u1:T1.1",
        "bipartite_vertex_cover",
        edge_scale=-1,
        x_star=6,
        params={"unique_cover": True},
        next_seed=lambda: 42,
        x_unsat=4,
        check_nontriviality=True,
    )
    assert spec_flip_neg_neg["k"] == 6
    assert spec_flip_neg_neg["tau"] == 4
    assert BipartiteVertexCoverTheory().solve(spec_flip_neg_neg).sat is True


def test_macro_dag_fanout_tc4_sibling_collision_vs_safe_margin(tmp_path: Path) -> None:
    """Fan-out rejects deficit that starves a non-target sibling (TC4 [single-unsat-core]) and accepts safe deficit."""
    skel = {
        "unsat_pattern": "upstream_induced",
        "unsat_target_unit": "u2:T1.2b",
        "edges": [
            {
                "from": "u1:T1.1.Vertex_cover_size",
                "to": "u2:T1.2b.budget",
                "scale": 1,
                "offset": 0,
                "causal_primitive": "CAPACITY_ALLOCATION",
            },
            {
                "from": "u1:T1.1.Vertex_cover_size",
                "to": "u3:T1.2b.budget",
                "scale": 1,
                "offset": 0,
                "causal_primitive": "CAPACITY_ALLOCATION",
            },
        ],
        "units": {
            "u1:T1.1": {"synthesizer_params": {"unique_cover": True}},
            "u2:T1.2b": {"synthesizer_params": {"target_cut_weight": 5}},
            "u3:T1.2b": {"synthesizer_params": {"target_cut_weight": 4}},
        },
    }
    skel_path = _write_json(tmp_path / "fanout_tc4.json", skel)

    # deficit=2 forces x_unsat=3 < 4 = k*(u3:T1.2b) -> TC4 [single-unsat-core] sibling collision
    with pytest.raises(ValueError, match="TC4 fan-out sibling safety"):
        synthesize_dag(
            str(skel_path),
            name="fanout_bad",
            seed=42,
            output_dir=tmp_path,
            mode="training",
            slack=1,
            deficit=2,
            check_nontriviality=True,
        )

    # deficit=1 forces x_unsat=4 >= 4 = k*(u3:T1.2b) -> only u2:T1.2b is UNSAT
    sat_p, unsat_p = synthesize_dag(
        str(skel_path),
        name="fanout_ok",
        seed=42,
        output_dir=tmp_path,
        mode="training",
        slack=1,
        deficit=1,
        check_nontriviality=True,
    )
    unsat_doc = json.loads(Path(unsat_p).read_text(encoding="utf-8"))
    unsat_map = _unit_sat_map(unsat_doc["formal_records"])
    unsat_units = [uid for uid, is_sat in unsat_map.items() if not is_sat]
    assert unsat_units == ["u2:T1.2b"]
    proc = _run_verify_cli([sat_p, unsat_p, "--check-nontriviality"])
    assert proc.returncode == 0, proc.stderr

    # On-disk fan_out_t22b_t11_t12b.json rejects deficit=2 (target_tau=3 -> infeasible x_unsat=1 < 2)
    with pytest.raises(ValueError, match="infeasible target"):
        synthesize_dag(
            str(_CONFIGS_DIR / "fan_out_t22b_t11_t12b.json"),
            name="disk_fanout_bad",
            seed=42,
            output_dir=tmp_path,
            mode="training",
            slack=0,
            deficit=2,
        )


def test_macro_dag_upstream_induced_anti_shortcut_t11_and_t12b_sources(
    tmp_path: Path,
) -> None:
    """UNSAT twins pin T1.1 and T1.2b upstream sources to x_sat (anti-shortcut)."""
    # T1.1 source (linear_t11_t12b)
    sat_p1, unsat_p1 = synthesize_dag(
        str(_CONFIGS_DIR / "linear_t11_t12b.json"),
        name="anti_t11",
        seed=42,
        output_dir=tmp_path,
        mode="training",
        slack=2,
        deficit=1,
        check_nontriviality=True,
    )
    sat_doc1 = json.loads(Path(sat_p1).read_text(encoding="utf-8"))
    unsat_doc1 = json.loads(Path(unsat_p1).read_text(encoding="utf-8"))
    x_sat_1 = sat_doc1["unit_specs"]["u1:T1.1"]["k"]
    assert unsat_doc1["unit_specs"]["u1:T1.1"]["k"] == x_sat_1
    assert unsat_doc1["formal_records"]["u1:T1.1"]["tau"] < x_sat_1
    assert _unit_sat_map(unsat_doc1["formal_records"])["u1:T1.1"] is True
    assert _unit_sat_map(unsat_doc1["formal_records"])["u2:T1.2b"] is False
    assert _run_verify_cli([sat_p1, unsat_p1, "--check-nontriviality"]).returncode == 0

    # T1.2b source -> T1.2b sink (float Cut_weight -> float budget)
    skel_t12b = {
        "unsat_pattern": "upstream_induced",
        "unsat_target_unit": "u2:T1.2b",
        "edges": [
            {
                "from": "u1:T1.2b.Cut_weight",
                "to": "u2:T1.2b.budget",
                "scale": 1,
                "offset": 0,
                "causal_primitive": "CAPACITY_ALLOCATION",
            }
        ],
        "units": {
            "u1:T1.2b": {"synthesizer_params": {}},
            "u2:T1.2b": {"synthesizer_params": {"target_cut_weight": 4.0}},
        },
    }
    skel_p2 = _write_json(tmp_path / "anti_t12b_skel.json", skel_t12b)
    sat_p2, unsat_p2 = synthesize_dag(
        str(skel_p2),
        name="anti_t12b",
        seed=42,
        output_dir=tmp_path,
        mode="training",
        slack=2,
        deficit=1,
        check_nontriviality=True,
    )
    sat_doc2 = json.loads(Path(sat_p2).read_text(encoding="utf-8"))
    unsat_doc2 = json.loads(Path(unsat_p2).read_text(encoding="utf-8"))
    x_sat_2 = sat_doc2["unit_specs"]["u1:T1.2b"]["budget"]
    assert unsat_doc2["unit_specs"]["u1:T1.2b"]["budget"] == x_sat_2
    assert unsat_doc2["formal_records"]["u1:T1.2b"]["Cut_weight"] < x_sat_2
    assert _unit_sat_map(unsat_doc2["formal_records"])["u1:T1.2b"] is True
    assert _unit_sat_map(unsat_doc2["formal_records"])["u2:T1.2b"] is False
    assert _run_verify_cli([sat_p2, unsat_p2, "--check-nontriviality"]).returncode == 0

    # Tampered weighted_exclusion flow_dict is rejected by _check_weighted_exclusion_record and CLI
    bad_flow_doc = copy.deepcopy(sat_doc2)
    bad_flow_doc["formal_records"]["u1:T1.2b"]["flow_dict"] = {
        ent: {} for ent in bad_flow_doc["unit_specs"]["u1:T1.2b"]["entities"]
    }
    with pytest.raises(RuntimeError, match="weighted_exclusion certificate invalid"):
        _check_unit_formal_record(
            "u1:T1.2b",
            sat_doc2["unit_specs"]["u1:T1.2b"],
            bad_flow_doc["formal_records"]["u1:T1.2b"],
            sat_doc2["formal_records"]["u1:T1.2b"],
        )
    bad_flow_path = _write_json(tmp_path / "anti_t12b_bad_flow.json", bad_flow_doc)
    bad_flow_proc = _run_verify_cli(
        [str(bad_flow_path), "--check-nontriviality", "--allow-unpaired"]
    )
    assert bad_flow_proc.returncode == 1

    # Tie-broken alternate valid flow_dict passes _check_weighted_exclusion_record,
    # while forged UNSAT cut_partition / non-None cover / cut_weight mismatch fail.
    k22_spec: dict[str, Any] = {
        "theory": "weighted_exclusion",
        "entities": ["l0", "l1", "r0", "r1"],
        "conflicts": [["l0", "r0"], ["l0", "r1"], ["l1", "r0"], ["l1", "r1"]],
        "weights": {"l0": 1.0, "l1": 1.0, "r0": 1.0, "r1": 1.0},
        "budget": 2.0,
    }
    fresh_sat = WeightedExclusionTheory().solve(k22_spec).formal_record
    v_left_side, v_right_side = fresh_sat["bipartition"]
    alt_sat = copy.deepcopy(fresh_sat)
    alt_sat["flow_dict"] = {
        v_left_side[0]: {v_right_side[0]: 0.0, v_right_side[1]: 1.0},
        v_left_side[1]: {v_right_side[0]: 1.0, v_right_side[1]: 0.0},
        v_right_side[0]: {},
        v_right_side[1]: {},
    }
    if alt_sat["flow_dict"] == fresh_sat["flow_dict"]:
        alt_sat["flow_dict"] = {
            v_left_side[0]: {v_right_side[0]: 1.0, v_right_side[1]: 0.0},
            v_left_side[1]: {v_right_side[0]: 0.0, v_right_side[1]: 1.0},
            v_right_side[0]: {},
            v_right_side[1]: {},
        }
    _check_unit_formal_record("u1:T1.2b", k22_spec, alt_sat, fresh_sat)

    k22_unsat_spec = {**k22_spec, "budget": 1.0}
    fresh_unsat = WeightedExclusionTheory().solve(k22_unsat_spec).formal_record
    bad_unsat_cover = copy.deepcopy(fresh_unsat)
    bad_unsat_cover["cover"] = ["l0"]
    with pytest.raises(RuntimeError, match="must be None on UNSAT"):
        _check_unit_formal_record("u1:T1.2b", k22_unsat_spec, bad_unsat_cover, fresh_unsat)

    bad_unsat_part = copy.deepcopy(fresh_unsat)
    bad_unsat_part["unsat_certificate"]["cut_partition"] = [
        list(v_left_side),
        list(v_right_side),
    ]
    with pytest.raises(RuntimeError, match="weighted_exclusion certificate invalid"):
        _check_unit_formal_record("u1:T1.2b", k22_unsat_spec, bad_unsat_part, fresh_unsat)

    bad_cw = copy.deepcopy(fresh_sat)
    bad_cw["cut_weight"] = 1.0
    with pytest.raises(RuntimeError, match="cut_weight mismatch"):
        _check_unit_formal_record("u1:T1.2b", k22_spec, bad_cw, fresh_sat)


# ===========================================================================
# Pillar 5: End-to-End Training Batch + verify_puzzle.py Across All 3 Motifs
# ===========================================================================


def _build_motif_skeleton(motif: str, tmp_path: Path) -> Path:
    if motif == "linear":
        return _CONFIGS_DIR / "linear_t21_t22a.json"
    if motif == "fan_out":
        # Derived from fan_out_t22b_t11_t12b.json with target_tau=6 and T2.2b sibling (alpha=4)
        skel = {
            "unsat_pattern": "upstream_induced",
            "unsat_target_unit": "u2:T1.1",
            "edges": [
                {
                    "from": "u1:T2.2b.Antichain_size",
                    "to": "u2:T1.1.k",
                    "scale": 1,
                    "offset": 0,
                    "causal_primitive": "CAPACITY_ALLOCATION",
                },
                {
                    "from": "u1:T2.2b.Antichain_size",
                    "to": "u3:T2.2b.workers",
                    "scale": 1,
                    "offset": 0,
                    "causal_primitive": "CAPACITY_ALLOCATION",
                },
            ],
            "units": {
                "u1:T2.2b": {"synthesizer_params": {}},
                "u2:T1.1": {"synthesizer_params": {"target_tau": 6, "unique_cover": True}},
                "u3:T2.2b": {"synthesizer_params": {"n": 10, "target_antichain_size": 4}},
            },
        }
        return _write_json(tmp_path / "motif_fan_out.json", skel)
    if motif == "converging":
        # Derived from fan_in_t11_t21_t22a.json with 2-layer 10-node sink for Gate 4 [nontriviality-cliff] headroom
        skel = {
            "unsat_pattern": "upstream_induced",
            "unsat_target_unit": "u3:T2.2a",
            "edges": [
                {
                    "from": "u1:T1.1.Vertex_cover",
                    "to": "u3:T2.2a.entities",
                    "scale": 1,
                    "offset": 0,
                    "causal_primitive": "SUBSET_ACTIVATION",
                },
                {
                    "from": "u2:T2.1.Longest_path_hops",
                    "to": "u3:T2.2a.deadline",
                    "scale": 1,
                    "offset": 0,
                    "causal_primitive": "TIME_CONSUMPTION",
                },
            ],
            "units": {
                "u1:T1.1": {"synthesizer_params": {"target_tau": 4, "unique_cover": True}},
                "u2:T2.1": {"synthesizer_params": {"budget": 500}},
                "u3:T2.2a": {
                    "fixed_spec": {
                        "theory": "critical_path_scheduling",
                        "entities": [f"v{i}" for i in range(10)],
                        "dependencies": [
                            [f"v{i}", f"v{j}"] for i in range(5) for j in range(5, 10)
                        ],
                        "durations": {f"v{i}": 3 for i in range(10)},
                        "deadline": 10,
                    },
                    "fixed_spec_unsat": {
                        "theory": "critical_path_scheduling",
                        "entities": [f"v{i}" for i in range(10)],
                        "dependencies": [
                            [f"v{i}", f"v{j}"] for i in range(5) for j in range(5, 10)
                        ],
                        "durations": {f"v{i}": 3 for i in range(10)},
                        "deadline": 10,
                    },
                },
            },
        }
        return _write_json(tmp_path / "motif_converging.json", skel)
    raise ValueError(f"unknown motif {motif!r}")


@pytest.mark.parametrize(
    ("motif", "expected_sinks", "target_sink"),
    [
        ("linear", {"u2:T2.2a": 1}, "u2:T2.2a"),
        ("fan_out", {"u2:T1.1": 1, "u3:T2.2b": 1}, "u2:T1.1"),
        ("converging", {"u3:T2.2a": 1}, "u3:T2.2a"),
    ],
)
def test_e2e_training_batch_verify_puzzle_and_nonvacuous_mutations(
    tmp_path: Path,
    motif: str,
    expected_sinks: dict[str, int],
    target_sink: str,
) -> None:
    """E2E training synthesis + verify_puzzle.py --check-nontriviality across all 3 motifs."""
    skel_path = _build_motif_skeleton(motif, tmp_path)
    out_dir = tmp_path / f"out_{motif}"
    sat_p, unsat_p = synthesize_dag(
        str(skel_path),
        name=f"batch_{motif}",
        seed=42,
        output_dir=out_dir,
        mode="training",
        slack=1,
        deficit=2,
        check_nontriviality=True,
    )
    sat_doc = json.loads(Path(sat_p).read_text(encoding="utf-8"))
    unsat_doc = json.loads(Path(unsat_p).read_text(encoding="utf-8"))

    expected_meta = {
        "mode": "training",
        "sink_slack": expected_sinks,
        "sink_deficit": {target_sink: 2},
    }
    assert sat_doc["curriculum_metadata"] == expected_meta
    assert unsat_doc["curriculum_metadata"] == expected_meta

    CertifiedMacroDAGSpec.model_validate(sat_doc)
    CertifiedMacroDAGSpec.model_validate(unsat_doc)
    assert_unique_entity_set_witnesses(
        sat_doc["edges"], sat_doc["unit_specs"], context=f"{motif}_sat"
    )
    assert_unique_entity_set_witnesses(
        unsat_doc["edges"], unsat_doc["unit_specs"], context=f"{motif}_unsat"
    )

    # Paired verification passes
    pair_proc = _run_verify_cli([sat_p, unsat_p, "--check-nontriviality"])
    assert pair_proc.returncode == 0, pair_proc.stderr
    assert "All PASS." in pair_proc.stdout

    # Standalone copy without twin fails default verify_puzzle, passes with --allow-unpaired
    standalone_dir = tmp_path / f"standalone_{motif}"
    standalone_dir.mkdir()
    standalone_sat = _write_json(standalone_dir / f"solo_{motif}.json", sat_doc)
    unpaired_fail = _run_verify_cli([str(standalone_sat), "--check-nontriviality"])
    assert unpaired_fail.returncode == 1
    unpaired_ok = _run_verify_cli(
        [str(standalone_sat), "--check-nontriviality", "--allow-unpaired"]
    )
    assert unpaired_ok.returncode == 0, unpaired_ok.stderr

    # Non-vacuous Gate 4a [sat-upper-cliff] mutation: push target scalar sink bound up to U_triv
    sink_spec = sat_doc["unit_specs"][target_sink]
    sink_theory = load_theory(sink_spec["theory"])
    u_triv = sink_theory.trivial_sat_bound(sink_spec)
    mut_sat = _mutate_sink_bound_and_refresh(sat_doc, target_sink, u_triv)
    mut_sat_path = _write_json(standalone_dir / f"mut_sat_{motif}.json", mut_sat)
    proc_4a = _run_verify_cli(
        [str(mut_sat_path), "--check-nontriviality", "--allow-unpaired"]
    )
    assert proc_4a.returncode == 1
    assert "Gate 4a failed" in proc_4a.stderr

    # Non-vacuous Gate 4b [unsat-lower-cliff] mutation: push target UNSAT core sink bound down to L_triv - 1
    unsat_sink_spec = unsat_doc["unit_specs"][target_sink]
    l_triv = sink_theory.trivial_unsat_bound(unsat_sink_spec)
    mut_unsat = _mutate_sink_bound_and_refresh(
        unsat_doc, target_sink, l_triv - 1
    )
    mut_unsat_path = _write_json(standalone_dir / f"mut_unsat_{motif}.json", mut_unsat)
    proc_4b = _run_verify_cli(
        [str(mut_unsat_path), "--check-nontriviality", "--allow-unpaired"]
    )
    assert proc_4b.returncode == 1
    assert "Gate 4b failed" in proc_4b.stderr


def test_e2e_on_disk_fan_in_and_fan_out_training_and_verify_puzzle(
    tmp_path: Path,
) -> None:
    """On-disk converging and fan-out skeletons work in training mode."""
    sat_p, unsat_p = synthesize_dag(
        str(_CONFIGS_DIR / "fan_in_t11_t21_t22a.json"),
        name="disk_fanin",
        seed=42,
        output_dir=tmp_path,
        mode="training",
        slack=1,
        deficit=1,
    )
    sat_doc = json.loads(Path(sat_p).read_text(encoding="utf-8"))
    assert sat_doc["curriculum_metadata"] == {
        "mode": "training",
        "sink_slack": {"u3:T2.2a": 1},
        "sink_deficit": {"u3:T2.2a": 1},
    }
    proc = _run_verify_cli([sat_p, unsat_p])
    assert proc.returncode == 0, proc.stderr

    # On-disk fan_out_t22b_t11_t12b passes training + --check-nontriviality
    sat_fo, unsat_fo = synthesize_dag(
        str(_CONFIGS_DIR / "fan_out_t22b_t11_t12b.json"),
        name="disk_fanout",
        seed=42,
        output_dir=tmp_path,
        mode="training",
        slack=0,
        deficit=1,
        check_nontriviality=True,
    )
    proc_fo = _run_verify_cli([sat_fo, unsat_fo, "--check-nontriviality"])
    assert proc_fo.returncode == 0, proc_fo.stderr
