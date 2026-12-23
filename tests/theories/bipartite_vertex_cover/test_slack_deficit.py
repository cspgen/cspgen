"""
Slack and deficit tests for bipartite_vertex_cover (T1.1):
- scalar_bound, per-component trivial_sat_bound, greedy-matching trivial_unsat_bound
- Connected vs disconnected split-cover cliffs, isolated vertices, empty/odd-cycle
- make_twin(spec, deficit=...) with positive integer deficits (including k=0)
- Gate 4 boundary rejections on real BipartiteVertexCoverTheory instances
- Adversarial sweep across tau in {2..5}, slack in {0..3}, feasible deficit in {1, 2},
  and unique_cover in {False, True}, plus 3-solver verify(), verify_candidate(),
  CertifiedBipartiteVertexCoverSpec, and seeded reproducibility
"""

from __future__ import annotations

import copy
import random
from typing import Any, cast

import pytest

from generators.bipartite_vertex_cover.backward_synthesizer import (
    _certify_unsat,
    _sample_split_cover_bipartite_graph,
    synthesize,
    synthesize_pair,
)
from theories.base import SpecContractError
from theories.bipartite_vertex_cover.certifying_verifier import verify_candidate
from theories.bipartite_vertex_cover.replay_validator import validate_witness
from theories.bipartite_vertex_cover.solver import BipartiteVertexCoverTheory
from theories.bipartite_vertex_cover.spec_models import (
    CertifiedBipartiteVertexCoverSpec,
)
from theories.bipartite_vertex_cover.verifier import verify
from theories.macro_dag_witness import count_min_vertex_covers
from verifiers.gates import run_gates

_THEORY = BipartiteVertexCoverTheory()

# Connected split-cover graph (tau=4, a=2, b=2, margin=3):
# L1={l1_0,l1_1} -> R2={r2_0..r2_4} (5 nodes), R1={r1_0,r1_1} -> L2={l2_0..l2_4} (5 nodes),
# bridges (l1_0, r1_0), (l1_1, r1_1).
# Connected: |L|=7, |R|=7 -> U_triv=7, tau=4, L_triv=2.
_SPLIT_COVER_4_SPEC: dict[str, Any] = {
    "theory": "bipartite_vertex_cover",
    "vertices": [
        "l1_0",
        "l1_1",
        "r1_0",
        "r1_1",
        "r2_0",
        "r2_1",
        "r2_2",
        "r2_3",
        "r2_4",
        "l2_0",
        "l2_1",
        "l2_2",
        "l2_3",
        "l2_4",
    ],
    "edges": [
        ["l1_0", "r2_0"],
        ["l1_0", "r2_1"],
        ["l1_1", "r2_1"],
        ["l1_1", "r2_2"],
        ["l1_0", "r2_3"],
        ["l1_1", "r2_4"],
        ["r1_0", "l2_0"],
        ["r1_0", "l2_1"],
        ["r1_1", "l2_1"],
        ["r1_1", "l2_2"],
        ["r1_0", "l2_3"],
        ["r1_1", "l2_4"],
        ["l1_0", "r1_0"],
        ["l1_1", "r1_1"],
    ],
    "k": 4,
}


# ---------------------------------------------------------------------------
# Cliff bounds and disconnected split-cover trap
# ---------------------------------------------------------------------------


def test_cliff_bounds_and_order_invariance() -> None:
    assert _THEORY.scalar_bound(_SPLIT_COVER_4_SPEC) == 4
    assert _THEORY.trivial_sat_bound(_SPLIT_COVER_4_SPEC) == 7
    assert _THEORY.trivial_unsat_bound(_SPLIT_COVER_4_SPEC) == 2

    reordered = {
        **_SPLIT_COVER_4_SPEC,
        "vertices": list(reversed(_SPLIT_COVER_4_SPEC["vertices"])),
        "edges": [list(reversed(e)) for e in reversed(_SPLIT_COVER_4_SPEC["edges"])],
    }
    assert _THEORY.trivial_sat_bound(reordered) == 7
    assert _THEORY.trivial_unsat_bound(reordered) == 2

    # Disconnected split-cover WITHOUT bridge edges collapses U_triv to tau=4!
    disconnected = {
        **_SPLIT_COVER_4_SPEC,
        "edges": [
            e
            for e in _SPLIT_COVER_4_SPEC["edges"]
            if e not in (["l1_0", "r1_0"], ["l1_1", "r1_1"])
        ],
    }
    assert _THEORY.trivial_sat_bound(disconnected) == 4

    # Isolated degree-0 vertex contributes 0 to U_triv.
    with_iso = {
        **_SPLIT_COVER_4_SPEC,
        "vertices": [*_SPLIT_COVER_4_SPEC["vertices"], "iso"],
    }
    assert _THEORY.trivial_sat_bound(with_iso) == 7
    assert _THEORY.trivial_unsat_bound(with_iso) == 2

    # Disjoint matching M_3 and complete bipartite K_{3,3} have L_triv == 3 == tau.
    m3_spec = {
        "theory": "bipartite_vertex_cover",
        "vertices": ["a0", "a1", "a2", "b0", "b1", "b2"],
        "edges": [["a0", "b0"], ["a1", "b1"], ["a2", "b2"]],
        "k": 3,
    }
    assert _THEORY.trivial_sat_bound(m3_spec) == 3
    assert _THEORY.trivial_unsat_bound(m3_spec) == 3

    k33_spec = {
        "theory": "bipartite_vertex_cover",
        "vertices": ["a0", "a1", "a2", "b0", "b1", "b2"],
        "edges": [
            [f"a{i}", f"b{j}"] for i in range(3) for j in range(3)
        ],
        "k": 3,
    }
    assert _THEORY.trivial_sat_bound(k33_spec) == 3
    assert _THEORY.trivial_unsat_bound(k33_spec) == 3

    # Unequal-size disconnected components with non-trivial U_triv > tau:
    # Comp 1: connected split-cover on c0..c5 (tau=2, |L1|=3, |R1|=3 -> min=3).
    # Comp 2: 3-vertex path q0-q1-q2 (tau=1, min(|L2|,|R2|)=1).
    # Total tau = 3, U_triv = 3 + 1 = 4 > tau.
    multi_comp = {
        "theory": "bipartite_vertex_cover",
        "vertices": ["c0", "c1", "c2", "c3", "c4", "c5", "q0", "q1", "q2"],
        "edges": [
            ["c0", "c3"],
            ["c0", "c4"],
            ["c1", "c5"],
            ["c1", "c2"],
            ["c0", "c1"],
            ["q0", "q1"],
            ["q1", "q2"],
        ],
        "k": 3,
    }
    assert _THEORY.solve(multi_comp).formal_record["tau"] == 3
    assert _THEORY.trivial_sat_bound(multi_comp) == 4

    # Intermediate greedy matching bound: ceil(tau / 2) < L_triv < tau.
    # Comp 1 (2 disjoint edges): tau=2, nu_greedy=2; Comp 2 (4-path p0-p1-p2-p3): tau=2, nu_greedy=1 (p1-p2 deg sum=4).
    # Total tau = 4, ceil(4/2) = 2 < L_triv = 3 < 4.
    mid_greedy = {
        "theory": "bipartite_vertex_cover",
        "vertices": ["a0", "b0", "a1", "b1", "p0", "p1", "p2", "p3"],
        "edges": [
            ["a0", "b0"],
            ["a1", "b1"],
            ["p0", "p1"],
            ["p1", "p2"],
            ["p2", "p3"],
        ],
        "k": 4,
    }
    assert _THEORY.solve(mid_greedy).formal_record["tau"] == 4
    assert _THEORY.trivial_unsat_bound(mid_greedy) == 3


def test_cliff_bounds_empty_and_non_bipartite() -> None:
    empty_spec: dict[str, Any] = {
        "theory": "bipartite_vertex_cover",
        "vertices": ["a", "b"],
        "edges": [],
        "k": 0,
    }
    assert _THEORY.trivial_sat_bound(empty_spec) == 0
    with pytest.raises(ValueError, match="empty edge set"):
        _THEORY.trivial_unsat_bound(empty_spec)

    odd_cycle: dict[str, Any] = {
        "theory": "bipartite_vertex_cover",
        "vertices": ["a", "b", "c"],
        "edges": [["a", "b"], ["b", "c"], ["c", "a"]],
        "k": 2,
    }
    with pytest.raises(SpecContractError, match="bipartite"):
        _THEORY.trivial_sat_bound(odd_cycle)
    with pytest.raises(SpecContractError, match="bipartite"):
        _THEORY.trivial_unsat_bound(odd_cycle)


# ---------------------------------------------------------------------------
# make_twin with multi-deficit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("deficit", [1, 2, 4, 2.0])
def test_make_twin_multi_deficit_from_slacked_spec(deficit: int | float) -> None:
    slacked = {**_SPLIT_COVER_4_SPEC, "k": 6}  # tau=4, slack=2
    original = copy.deepcopy(slacked)

    twin = _THEORY.make_twin(slacked, deficit=deficit)
    assert slacked == original
    assert twin["k"] == 4 - int(deficit)
    assert type(twin["k"]) is int
    assert _THEORY.solve(twin).sat is False


def test_zero_k_unsat_twin_certifies_and_verifies_end_to_end() -> None:
    twin_zero = _THEORY.make_twin(_SPLIT_COVER_4_SPEC, deficit=4)
    assert twin_zero["k"] == 0
    res_unsat = _THEORY.solve(twin_zero)
    assert res_unsat.sat is False

    certified_zero = _certify_unsat(twin_zero, res_unsat)
    CertifiedBipartiteVertexCoverSpec.model_validate(certified_zero)
    assert verify_candidate(certified_zero) == (True, "")
    assert verify(certified_zero, name="zero-k-unsat", require_cert=True) is True


@pytest.mark.parametrize(
    "bad_deficit",
    [
        True,
        False,
        0,
        -1,
        1.5,
        float("nan"),
        float("inf"),
        float("-inf"),
        "1",
        None,
    ],
)
def test_make_twin_rejects_invalid_deficit(bad_deficit: Any) -> None:
    with pytest.raises(ValueError, match="deficit"):
        _THEORY.make_twin(_SPLIT_COVER_4_SPEC, deficit=bad_deficit)


def test_make_twin_rejects_excessive_empty_and_non_bipartite() -> None:
    with pytest.raises(ValueError, match="exceeds tau"):
        _THEORY.make_twin(_SPLIT_COVER_4_SPEC, deficit=5)

    empty_spec: dict[str, Any] = {
        "theory": "bipartite_vertex_cover",
        "vertices": ["a", "b"],
        "edges": [],
        "k": 0,
    }
    with pytest.raises(ValueError, match="empty graph"):
        _THEORY.make_twin(empty_spec, deficit=2)

    odd_cycle: dict[str, Any] = {
        "theory": "bipartite_vertex_cover",
        "vertices": ["a", "b", "c"],
        "edges": [["a", "b"], ["b", "c"], ["c", "a"]],
        "k": 2,
    }
    with pytest.raises(SpecContractError, match="bipartite"):
        _THEORY.make_twin(odd_cycle, deficit=2)


# ---------------------------------------------------------------------------
# Gate 4 boundary checks on BipartiteVertexCoverTheory
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("sat_k", "unsat_k", "expected_pass", "signal_tag"),
    [
        (6, 2, True, None),         # U_triv - 1, L_triv
        (7, 2, False, "Gate 4a"),   # k == U_triv
        (6, 1, False, "Gate 4b"),   # k == L_triv - 1
        (4, 3, True, None),         # tau, tau - 1
    ],
)
def test_gate4_boundaries_on_split_cover(
    sat_k: int,
    unsat_k: int,
    expected_pass: bool,
    signal_tag: str | None,
) -> None:
    sat_spec = {**_SPLIT_COVER_4_SPEC, "k": sat_k}
    unsat_spec = {**_SPLIT_COVER_4_SPEC, "k": unsat_k}
    res_sat = _THEORY.solve(sat_spec)
    res_unsat = _THEORY.solve(unsat_spec)

    gate_res = run_gates(
        sat_spec,
        res_sat,
        res_unsat,
        check_nontriviality=True,
        twin_spec=unsat_spec,
    )
    assert gate_res.passed is expected_pass
    if expected_pass:
        assert gate_res.gate is None
        return
    assert gate_res.gate == 4
    assert gate_res.signal is not None
    assert signal_tag is not None and signal_tag in gate_res.signal


def test_gate4_rejects_legacy_planted_k_tau_tau() -> None:
    # Legacy sampler sets |L| = tau, forcing U_triv == tau.
    legacy = synthesize(target_tau=3, seed=0)
    twin = _THEORY.make_twin(legacy)
    gate_res = run_gates(
        legacy,
        _THEORY.solve(legacy),
        _THEORY.solve(twin),
        check_nontriviality=True,
        twin_spec=twin,
    )
    assert not gate_res.passed
    assert gate_res.gate == 4
    assert gate_res.signal is not None and "Gate 4a" in gate_res.signal


# ---------------------------------------------------------------------------
# Adversarial split-cover sweep & uniqueness checks
# ---------------------------------------------------------------------------


_SWEEP_CASES = [
    (tau, slack, deficit, unique_cover)
    for unique_cover in (False, True)
    for tau in (2, 3, 4, 5)
    for slack in (0, 1, 2, 3)
    for deficit in (1, 2)
    if tau - deficit >= (tau + 1) // 2
]


@pytest.mark.parametrize(("tau", "slack", "deficit", "unique_cover"), _SWEEP_CASES)
def test_adversarial_split_cover_sweep(
    tau: int,
    slack: int,
    deficit: int,
    unique_cover: bool,
) -> None:
    sat_spec, unsat_spec = synthesize_pair(
        target_tau=tau,
        seed=400 + tau * 20 + slack * 3 + deficit + (1000 if unique_cover else 0),
        max_retries=100,
        unique_cover=unique_cover,
        slack=slack,
        deficit=deficit,
        check_nontriviality=True,
    )

    assert sat_spec["tau"] == tau
    assert sat_spec["k"] == tau + slack
    assert unsat_spec["k"] == tau - deficit
    assert sat_spec["k"] < _THEORY.trivial_sat_bound(sat_spec)
    assert unsat_spec["k"] >= _THEORY.trivial_unsat_bound(unsat_spec)
    if unique_cover:
        assert count_min_vertex_covers(sat_spec) == 1

    CertifiedBipartiteVertexCoverSpec.model_validate(sat_spec)
    CertifiedBipartiteVertexCoverSpec.model_validate(unsat_spec)
    assert verify_candidate(sat_spec) == (True, "")
    assert verify_candidate(unsat_spec) == (True, "")

    gate_res = run_gates(
        sat_spec,
        _THEORY.solve(sat_spec),
        _THEORY.solve(unsat_spec),
        check_nontriviality=True,
        twin_spec=unsat_spec,
    )
    assert gate_res.passed is True
    assert gate_res.gate is None


@pytest.mark.parametrize(
    ("tau", "slack", "deficit", "unique_cover"),
    [
        (2, 1, 1, False),
        (3, 1, 1, True),
        (4, 1, 2, True),
        (5, 2, 2, True),
    ],
)
def test_three_solver_consensus_on_split_cover_pairs(
    tau: int,
    slack: int,
    deficit: int,
    unique_cover: bool,
) -> None:
    sat_spec, unsat_spec = synthesize_pair(
        target_tau=tau,
        seed=77,
        unique_cover=unique_cover,
        slack=slack,
        deficit=deficit,
        check_nontriviality=True,
    )
    assert verify(sat_spec, name=f"sat-t{tau}-s{slack}", require_cert=True) is True
    assert verify(unsat_spec, name=f"unsat-t{tau}-d{deficit}", require_cert=True) is True


def test_split_cover_sampler_direct_and_partial_cliff_mode() -> None:
    verts, edges = _sample_split_cover_bipartite_graph(
        target_tau=4, slack=2, unique_cover=True, rng=random.Random(1)
    )
    probe = {
        "theory": "bipartite_vertex_cover",
        "vertices": verts,
        "edges": edges,
        "k": 6,
    }
    assert _THEORY.solve(probe).formal_record["tau"] == 4
    assert _THEORY.trivial_sat_bound(probe) >= 7
    assert count_min_vertex_covers(probe) == 1
    assert validate_witness(probe, {"cover": ["v0"]}) is False
    res_probe = _THEORY.solve(probe)
    assert res_probe.model is not None and validate_witness(probe, res_probe.model) is True

    with pytest.raises(ValueError, match="target_tau >= 2"):
        _sample_split_cover_bipartite_graph(
            target_tau=1, slack=1, unique_cover=False, rng=random.Random(0)
        )

    # target_tau=1 with deficit=1 produces k_unsat=0 when check_nontriviality=False.
    tau1_sat, tau1_unsat = synthesize_pair(
        target_tau=1, seed=0, slack=0, deficit=1, check_nontriviality=False
    )
    assert tau1_sat["k"] == 1
    assert tau1_unsat["k"] == 0
    assert verify(tau1_unsat, name="tau1-k0-unsat", require_cert=True) is True

    # Partial-cliff mode (check_nontriviality=False) allows tau=3, deficit=2 while
    # enforcing k_sat = tau + slack < U_triv.
    partial_sat, partial_unsat = synthesize_pair(
        target_tau=3,
        seed=9,
        slack=1,
        deficit=2,
        check_nontriviality=False,
    )
    assert partial_sat["k"] == 4 < _THEORY.trivial_sat_bound(partial_sat)
    assert partial_unsat["k"] == 1
    assert verify(partial_sat, name="partial-sat", require_cert=True) is True
    assert verify(partial_unsat, name="partial-unsat", require_cert=True) is True


def test_synthesize_validation_and_seeded_reproducibility() -> None:
    with pytest.raises(TypeError, match="slack"):
        synthesize(target_tau=3, slack=cast(Any, True))
    with pytest.raises(ValueError, match="slack"):
        synthesize(target_tau=3, slack=-1)
    with pytest.raises(TypeError, match="deficit"):
        synthesize(target_tau=3, deficit=cast(Any, False))
    with pytest.raises(ValueError, match="deficit"):
        synthesize(target_tau=3, deficit=0)
    with pytest.raises(TypeError, match="check_nontriviality"):
        synthesize(target_tau=3, check_nontriviality=cast(Any, 1))
    with pytest.raises(ValueError, match="exceeds target_tau"):
        synthesize(target_tau=2, deficit=3)
    with pytest.raises(ValueError, match="target_tau must be >= 2"):
        synthesize(target_tau=1, slack=1)
    with pytest.raises(ValueError, match="target_tau must be >= 2"):
        synthesize(target_tau=1, check_nontriviality=True)
    with pytest.raises(ValueError, match="maximal-matching"):
        synthesize(target_tau=3, deficit=2, check_nontriviality=True)

    assert synthesize(target_tau=3, seed=42) == synthesize(
        target_tau=3, seed=42, slack=0, deficit=1, check_nontriviality=False
    )
    assert synthesize(target_tau=3, seed=42, unique_cover=True) == synthesize(
        target_tau=3,
        seed=42,
        unique_cover=True,
        slack=0,
        deficit=1,
        check_nontriviality=False,
    )
    assert synthesize_pair(target_tau=3, seed=42, unique_cover=True) == synthesize_pair(
        target_tau=3,
        seed=42,
        unique_cover=True,
        slack=0,
        deficit=1,
        check_nontriviality=False,
    )
