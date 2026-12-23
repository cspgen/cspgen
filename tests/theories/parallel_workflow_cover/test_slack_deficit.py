"""
Slack and deficit tests for parallel_workflow_cover (T2.2b):
- scalar_bound, deterministic greedy chain-peeling trivial_sat_bound, trivial_unsat_bound
- Mathematical invariant w_greedy <= |V| - H(G) + 1 and entity-order invariance
- make_twin(spec, deficit=...) with positive integer deficits and validation
- Gate 4 boundary rejections on real ParallelWorkflowCoverTheory instances
- Adversarial slack x deficit synthesis sweep + targeted non-trivial multi-chain
  synthesis with replay_validator, verify_candidate, CertifiedParallelWorkflowCoverSpec,
  verify(), and Gate 4 checks
"""

from __future__ import annotations

import copy
import random
from typing import Any, cast

import networkx as nx
import pytest

from generators.parallel_workflow_cover.backward_synthesizer import (
    _build_multi_chain_trap_dag,
    synthesize,
    synthesize_pair,
)
from theories.graph_utils import build_dependency_graph
from theories.parallel_workflow_cover.certifying_verifier import verify_candidate
from theories.parallel_workflow_cover.replay_validator import replay_validator
from theories.parallel_workflow_cover.solver import (
    ParallelWorkflowCoverTheory,
    _greedy_chain_peeling,
)
from theories.parallel_workflow_cover.solver_bf import BF_CAP, solve_bf
from theories.parallel_workflow_cover.spec_models import (
    CertifiedParallelWorkflowCoverSpec,
)
from theories.parallel_workflow_cover.verifier import verify
from verifiers.gates import run_gates

_THEORY = ParallelWorkflowCoverTheory()

# 6-vertex greedy trap: chains [u0->u1->a0], [b0->w0->w1], cross-edge u1->w0.
# alpha = 2, H = 4, |V| - H + 1 = 3, w_greedy = 3, U_triv = 3, L_triv = 1.
_TRAP_6_SPEC: dict[str, Any] = {
    "theory": "parallel_workflow_cover",
    "entities": ["u0", "u1", "a0", "b0", "w0", "w1"],
    "dependencies": [
        ["u0", "u1"],
        ["u1", "a0"],
        ["b0", "w0"],
        ["w0", "w1"],
        ["u1", "w0"],
    ],
    "workers": 2,
}

# Bottlenecked 4-chain trap: two depth-1 traps wrapped by src and snk (n = 14).
# alpha = 4, |sources| = 1, |sinks| = 1 -> L_triv = 2, w_greedy = 6, U_triv = 6.
def _make_bottlenecked_4chain_spec(workers: int = 4) -> dict[str, Any]:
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


_BOTTLENECK_4_SPEC = _make_bottlenecked_4chain_spec(workers=4)


# ---------------------------------------------------------------------------
# Cliff bounds and greedy peeling invariants
# ---------------------------------------------------------------------------


def test_cliff_bounds_and_greedy_peeling_invariants() -> None:
    assert _THEORY.scalar_bound(_TRAP_6_SPEC) == 2
    assert _THEORY.trivial_sat_bound(_TRAP_6_SPEC) == 3
    assert _THEORY.trivial_unsat_bound(_TRAP_6_SPEC) == 1

    # Depth-2 trap (n=14): alpha=2, H=8, |V|-H+1=7, w_greedy=4 -> U_triv=4, L_triv=1.
    ents_14, deps_14 = _build_multi_chain_trap_dag(
        target_alpha=2,
        min_gap=2,
        add_bottleneck=False,
        extra_pad=0,
        rng=random.Random(3),
    )
    spec_14 = {
        "theory": "parallel_workflow_cover",
        "entities": ents_14,
        "dependencies": deps_14,
        "workers": 2,
    }
    g_14 = build_dependency_graph(spec_14)
    w_greedy_14, height_14 = _greedy_chain_peeling(nx.transitive_closure(g_14))
    assert height_14 == 8
    assert w_greedy_14 == 4 <= len(ents_14) - height_14 + 1
    assert _THEORY.trivial_sat_bound(spec_14) == 4
    assert _THEORY.trivial_unsat_bound(spec_14) == 1

    # Bottlenecked 4-chain trap: alpha=4, U_triv=6, L_triv=2.
    assert _THEORY.trivial_sat_bound(_BOTTLENECK_4_SPEC) == 6
    assert _THEORY.trivial_unsat_bound(_BOTTLENECK_4_SPEC) == 2

    # Pure chain: alpha=1, U_triv=1, L_triv=1.
    chain_spec = {
        "theory": "parallel_workflow_cover",
        "entities": ["t0", "t1", "t2"],
        "dependencies": [["t0", "t1"], ["t1", "t2"]],
        "workers": 1,
    }
    assert _THEORY.trivial_sat_bound(chain_spec) == 1
    assert _THEORY.trivial_unsat_bound(chain_spec) == 1

    # Edgeless graph: alpha=3, |sources|=3, |sinks|=3 -> L_triv=3, U_triv=3.
    edgeless_spec = {
        "theory": "parallel_workflow_cover",
        "entities": ["t0", "t1", "t2"],
        "dependencies": [],
        "workers": 3,
    }
    assert _THEORY.trivial_sat_bound(edgeless_spec) == 3
    assert _THEORY.trivial_unsat_bound(edgeless_spec) == 3


def test_trivial_sat_bound_entity_order_invariant_and_cycle_rejected() -> None:
    reversed_spec = {
        **_BOTTLENECK_4_SPEC,
        "entities": list(reversed(_BOTTLENECK_4_SPEC["entities"])),
    }
    assert _THEORY.trivial_sat_bound(reversed_spec) == _THEORY.trivial_sat_bound(
        _BOTTLENECK_4_SPEC
    )
    assert _THEORY.trivial_unsat_bound(reversed_spec) == _THEORY.trivial_unsat_bound(
        _BOTTLENECK_4_SPEC
    )

    padded_ents, padded_deps = _build_multi_chain_trap_dag(
        target_alpha=4,
        min_gap=2,
        add_bottleneck=True,
        extra_pad=4,
        rng=random.Random(7),
    )
    padded_spec = {
        "theory": "parallel_workflow_cover",
        "entities": padded_ents,
        "dependencies": padded_deps,
        "workers": 4,
    }
    assert len(padded_ents) == len(_BOTTLENECK_4_SPEC["entities"]) + 4
    assert _THEORY.solve(padded_spec).formal_record["Antichain_size"] == 4
    assert _THEORY.trivial_sat_bound(padded_spec) == 6
    assert _THEORY.trivial_unsat_bound(padded_spec) == 2

    cyclic_spec = {
        "theory": "parallel_workflow_cover",
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "B"], ["B", "C"], ["C", "A"]],
        "workers": 2,
    }
    with pytest.raises(ValueError, match="acyclic"):
        _THEORY.trivial_sat_bound(cyclic_spec)
    with pytest.raises(ValueError, match="acyclic"):
        _THEORY.trivial_unsat_bound(cyclic_spec)

    self_loop_spec = {
        "theory": "parallel_workflow_cover",
        "entities": ["A", "B"],
        "dependencies": [["A", "A"]],
        "workers": 2,
    }
    with pytest.raises(ValueError, match="acyclic"):
        _THEORY.trivial_sat_bound(self_loop_spec)
    with pytest.raises(ValueError, match="acyclic"):
        _THEORY.trivial_unsat_bound(self_loop_spec)
    with pytest.raises(ValueError, match="acyclic"):
        _THEORY.make_twin(self_loop_spec, deficit=2)


# ---------------------------------------------------------------------------
# make_twin with multi-deficit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("deficit", [1, 2, 3, 2.0])
def test_make_twin_multi_deficit_from_slacked_spec(deficit: int | float) -> None:
    slacked = {**_BOTTLENECK_4_SPEC, "workers": 5}  # alpha = 4, slack = 1
    original = copy.deepcopy(slacked)

    twin = _THEORY.make_twin(slacked, deficit=deficit)
    assert slacked == original
    assert twin["workers"] == 4 - int(deficit)
    assert type(twin["workers"]) is int
    assert _THEORY.solve(twin).sat is False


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
        _THEORY.make_twin(_BOTTLENECK_4_SPEC, deficit=bad_deficit)


def test_make_twin_rejects_zero_workers_and_cyclic_with_deficit() -> None:
    with pytest.raises(ValueError, match="alpha"):
        _THEORY.make_twin(_BOTTLENECK_4_SPEC, deficit=4)

    cyclic_spec = {
        "theory": "parallel_workflow_cover",
        "entities": ["A", "B"],
        "dependencies": [["A", "B"], ["B", "A"]],
        "workers": 2,
    }
    with pytest.raises(ValueError, match="acyclic"):
        _THEORY.make_twin(cyclic_spec, deficit=2)


# ---------------------------------------------------------------------------
# Gate 4 boundary checks on ParallelWorkflowCoverTheory
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("sat_workers", "unsat_workers", "expected_pass", "signal_tag"),
    [
        (5, 2, True, None),          # U_triv - 1, L_triv
        (6, 2, False, "Gate 4a"),    # workers == U_triv (greedy peeling cliff)
        (5, 1, False, "Gate 4b"),    # workers == L_triv - 1
        (4, 3, True, None),          # alpha, alpha - 1
    ],
)
def test_gate4_boundaries_on_bottlenecked_trap(
    sat_workers: int,
    unsat_workers: int,
    expected_pass: bool,
    signal_tag: str | None,
) -> None:
    sat_spec = {**_BOTTLENECK_4_SPEC, "workers": sat_workers}
    unsat_spec = {**_BOTTLENECK_4_SPEC, "workers": unsat_workers}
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


def test_gate4_rejects_legacy_targeted_isolated_node_spec() -> None:
    # Legacy targeted spec has |V| - H + 1 = k = alpha -> fails Gate 4a.
    legacy = synthesize(n=3, seed=0, target_antichain_size=3)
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
# Adversarial sweep & targeted multi-chain synthesis
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("n_nodes", "slack", "deficit"),
    [
        (14, 0, 1),
        (14, 0, 2),
        (14, 1, 1),
        (14, 1, 2),
        (22, 2, 1),
        (22, 2, 2),
    ],
)
def test_adversarial_synthesize_pair_sweep(
    n_nodes: int,
    slack: int,
    deficit: int,
) -> None:
    sat_spec, unsat_spec = synthesize_pair(
        n=n_nodes,
        seed=300 + slack * 10 + deficit,
        max_retries=100,
        slack=slack,
        deficit=deficit,
        check_nontriviality=True,
    )

    alpha = sat_spec["Antichain_size"]
    assert len(sat_spec["entities"]) == n_nodes
    assert sat_spec["workers"] == alpha + slack
    assert unsat_spec["workers"] == alpha - deficit
    assert sat_spec["workers"] < _THEORY.trivial_sat_bound(sat_spec)
    assert unsat_spec["workers"] >= _THEORY.trivial_unsat_bound(unsat_spec)

    CertifiedParallelWorkflowCoverSpec.model_validate(sat_spec)
    CertifiedParallelWorkflowCoverSpec.model_validate(unsat_spec)
    assert verify_candidate(sat_spec) == (True, "")
    assert verify_candidate(unsat_spec) == (True, "")
    assert verify(sat_spec, name=f"sat-s{slack}-d{deficit}", require_cert=True) is True
    assert verify(unsat_spec, name=f"unsat-s{slack}-d{deficit}", require_cert=True) is True

    res_sat = _THEORY.solve(sat_spec)
    res_unsat = _THEORY.solve(unsat_spec)
    assert res_sat.model is not None
    assert replay_validator(sat_spec, res_sat.model) is True

    if n_nodes <= BF_CAP:
        bf_res = solve_bf(sat_spec)
        assert bf_res is not None
        assert bf_res[0] == alpha

    gate_res = run_gates(
        sat_spec,
        res_sat,
        res_unsat,
        check_nontriviality=True,
        twin_spec=unsat_spec,
    )
    assert gate_res.passed is True
    assert gate_res.gate is None


@pytest.mark.parametrize("slack", [0, 1, 2])
@pytest.mark.parametrize("deficit", [1, 2])
def test_targeted_nontrivial_multi_chain_synthesis(slack: int, deficit: int) -> None:
    sat_spec, unsat_spec = synthesize_pair(
        n=4,
        seed=50 + slack * 10 + deficit,
        target_antichain_size=4,
        slack=slack,
        deficit=deficit,
        check_nontriviality=True,
    )
    assert sat_spec["Antichain_size"] == 4
    assert sat_spec["workers"] == 4 + slack
    assert unsat_spec["workers"] == 4 - deficit
    assert verify_candidate(sat_spec) == (True, "")
    assert verify_candidate(unsat_spec) == (True, "")
    CertifiedParallelWorkflowCoverSpec.model_validate(sat_spec)
    CertifiedParallelWorkflowCoverSpec.model_validate(unsat_spec)

    gate_res = run_gates(
        sat_spec,
        _THEORY.solve(sat_spec),
        _THEORY.solve(unsat_spec),
        check_nontriviality=True,
        twin_spec=unsat_spec,
    )
    assert gate_res.passed is True


def test_targeted_alpha2_with_bf_consensus_and_impossible_cases() -> None:
    sat_spec, unsat_spec = synthesize_pair(
        n=2,
        seed=11,
        target_antichain_size=2,
        slack=1,
        deficit=1,
        check_nontriviality=True,
    )
    assert len(sat_spec["entities"]) == 14 <= BF_CAP
    assert sat_spec["Antichain_size"] == 2
    assert sat_spec["workers"] == 3
    assert unsat_spec["workers"] == 1
    assert verify(sat_spec, name="alpha2-s1", require_cert=True) is True
    assert verify(unsat_spec, name="alpha2-d1", require_cert=True) is True

    # Odd target_antichain_size=3 exercises single_0 + bottleneck + BF consensus.
    odd_sat, odd_unsat = synthesize_pair(
        n=3,
        seed=13,
        target_antichain_size=3,
        slack=1,
        deficit=1,
        check_nontriviality=True,
    )
    assert len(odd_sat["entities"]) == 17 <= BF_CAP
    assert odd_sat["Antichain_size"] == 3
    assert odd_sat["workers"] == 4
    assert odd_unsat["workers"] == 2
    assert verify(odd_sat, name="alpha3-s1", require_cert=True) is True
    assert verify(odd_unsat, name="alpha3-d1", require_cert=True) is True

    # Partial-cliff and min_gap=0 targeted modes with check_nontriviality=False.
    partial_sat = synthesize(
        n=14, seed=5, slack=1, deficit=1, check_nontriviality=False
    )
    assert partial_sat["workers"] == partial_sat["Antichain_size"] + 1
    assert partial_sat["workers"] < _THEORY.trivial_sat_bound(partial_sat)

    targeted_d2_sat, targeted_d2_unsat = synthesize_pair(
        n=4,
        seed=5,
        target_antichain_size=4,
        slack=0,
        deficit=2,
        check_nontriviality=False,
    )
    assert targeted_d2_sat["workers"] == 4
    assert targeted_d2_unsat["workers"] == 2
    assert verify_candidate(targeted_d2_unsat) == (True, "")

    # target_antichain_size=3 with deficit=2 hits L_triv=2 > 1.
    with pytest.raises(ValueError, match="L_triv"):
        synthesize_pair(
            n=3,
            target_antichain_size=3,
            slack=0,
            deficit=2,
            check_nontriviality=True,
        )

    # target_antichain_size=2 only supports slack up to 1 (greedy gap <= 2).
    with pytest.raises(ValueError, match="greedy gap"):
        synthesize_pair(
            n=2,
            target_antichain_size=2,
            slack=2,
            deficit=1,
            check_nontriviality=True,
        )

    # n=3 cannot fit any non-trivial slack>=1 DAG.
    with pytest.raises(RuntimeError, match="certifiable"):
        synthesize(n=3, max_retries=20, seed=0, slack=1, check_nontriviality=True)


def test_synthesize_validation_and_seeded_reproducibility() -> None:
    with pytest.raises(TypeError, match="slack"):
        synthesize(n=4, slack=cast(Any, True))
    with pytest.raises(ValueError, match="slack"):
        synthesize(n=4, slack=-1)
    with pytest.raises(TypeError, match="deficit"):
        synthesize(n=4, deficit=cast(Any, False))
    with pytest.raises(ValueError, match="deficit"):
        synthesize(n=4, deficit=0)
    with pytest.raises(TypeError, match="check_nontriviality"):
        synthesize(n=4, check_nontriviality=cast(Any, 1))

    assert synthesize(n=4, seed=42) == synthesize(
        n=4, seed=42, slack=0, deficit=1, check_nontriviality=False
    )
    assert synthesize_pair(n=4, seed=42) == synthesize_pair(
        n=4, seed=42, slack=0, deficit=1, check_nontriviality=False
    )
    assert synthesize(n=4, seed=42, target_antichain_size=3) == synthesize(
        n=4,
        seed=42,
        target_antichain_size=3,
        slack=0,
        deficit=1,
        check_nontriviality=False,
    )
