"""
Tests for intermediate-node synthesis in the MacroDAG pipeline.

Tests cover:
  1. backward_targets(include_intermediates=True): 3-unit chain returns required
     targets for both source and intermediate units; default call returns source only.
  2. synthesize_dag with 3-unit synth config produces valid SAT+UNSAT outputs:
     all three theories present; causal_primitive correct on all edges; sat/unsat flags.
  3. Upstream-induced UNSAT: synthesized sink spec is identical between
     SAT and UNSAT twins as a consequence of upstream-induced UNSAT (u2 fails before
     u3 is reached);
     intermediate graph structure preserved (vertices, edges); only injected k and
     source entity count differ.
"""
import json
from pathlib import Path

from scripts.macro_dag.synthesize_dag import synthesize_dag
from theories.macro_dag import MacroDAG

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# ---------------------------------------------------------------------------
# Fixtures for Test 1
# ---------------------------------------------------------------------------

_T22B_SOURCE = {
    "theory": "parallel_workflow_cover",
    "entities": ["A", "B", "C"],
    "dependencies": [["A", "C"], ["B", "C"]],
    "workers": 2,
}

_T11_INTERMEDIATE = {
    "theory": "bipartite_vertex_cover",
    "vertices": ["a", "b", "c", "d"],
    "edges": [["a", "c"], ["a", "d"], ["b", "c"], ["b", "d"]],
    "k": 2,
}

# u3:T1.2 without capacity; predation [["A","D"],["B","F"]] gives tau=2.
_T12_SINK_NO_CAPACITY = {
    "theory": "pair_exclusion",
    "objects": ["E", "A", "B", "C", "D", "F"],
    "escort": "E",
    "start": {"E": "L", "A": "L", "B": "L", "C": "L", "D": "L", "F": "L"},
    "goal":  {"E": "R", "A": "R", "B": "R", "C": "R", "D": "R", "F": "R"},
    "predation": [["A", "D"], ["B", "F"]],
}

_EDGES_3_UNIT = [
    {
        "from": "u1:T2.2b.Antichain_size",
        "to": "u2:T1.1.k",
        "scale": 1,
        "offset": 0,
        "causal_primitive": "CAPACITY_ALLOCATION",
    },
    {
        "from": "u2:T1.1.Vertex_cover_size",
        "to": "u3:T1.2.capacity",
        "scale": 1,
        "offset": 0,
        "causal_primitive": "CAPACITY_ALLOCATION",
    },
]

# ---------------------------------------------------------------------------
# Test 1: backward_targets(include_intermediates=True)
# ---------------------------------------------------------------------------


def test_backward_targets_include_intermediates():
    """backward_targets(include_intermediates=True) returns both source and intermediate.

    Chain: u1:T2.2b -> u2:T1.1 -> u3:T1.2 (all scale=1, offset=0).

    Backward sweep:
      u3 sink: target_threshold("capacity") = tau(predation) = 2.
      u2->u3 edge (scale=1, offset=0): x_star = ceil((2-0)/1) = 2 -> required_out[u2:T1.1] = 2.
      u1->u2 edge (scale=1, offset=0): x_star = ceil((2-0)/1) = 2 -> required_out[u1:T2.2b] = 2.

    include_intermediates=True: returns {u1:T2.2b: 2, u2:T1.1: 2} (out_degree>0 nodes).
    Default (False): returns {u1:T2.2b: 2} only (in_degree=0 nodes).
    """
    unit_specs = {
        "u1:T2.2b": _T22B_SOURCE,
        "u2:T1.1": _T11_INTERMEDIATE,
        "u3:T1.2": _T12_SINK_NO_CAPACITY,
    }
    dag = MacroDAG.from_edge_list(_EDGES_3_UNIT, unit_specs)

    targets_with_intermediates = dag.backward_targets(include_intermediates=True)
    assert targets_with_intermediates == {"u1:T2.2b": 2, "u2:T1.1": 2}

    targets_sources_only = dag.backward_targets()
    assert targets_sources_only == {"u1:T2.2b": 2}


# ---------------------------------------------------------------------------
# Tests 2 and 3: synthesize_dag end-to-end + TC4 [single-unsat-core] freeze
# ---------------------------------------------------------------------------


def test_synthesize_dag_3_unit_chain_outputs_and_upstream_induced_unsat(tmp_path: Path):
    """synthesize_dag with antichain_cover_t22b_t11_t12_synth.json produces valid
    SAT+UNSAT outputs via upstream-induced UNSAT.

    Chain: u1:T2.2b (source) -> u2:T1.1 (intermediate) -> u3:T1.2 (sink).
    target_tau=3 in sink synthesizer_params ensures x_star=3 >= 3 for the source.

    SAT:
      u1:T2.2b Antichain_size=3 (3 isolated tasks); u2:T1.1 k=3 (injected); u3:T1.2 capacity=3.
    UNSAT (upstream-induced):
      u1:T2.2b Antichain_size=2 (x_star-1=2); u2:T1.1 k=2 (injected); u3:T1.2 capacity=3.
      UNSAT at u2: k=2 < tau(G)=3. Sink spec is unreachable and unchanged.

    Upstream-induced UNSAT notes:
      T1.1 is a passive relay - tau(G) is graph-intrinsic, independent of k.
      TC4 [single-unsat-core] is structurally impossible for this topology: freezing u2's graph with tau=3
      always injects capacity=3 to u3, keeping u3 SAT. Upstream-induced UNSAT (reduce
      Antichain_size by 1, cascade to k) is the only viable UNSAT mechanism here.
      u3:T1.2 (sink) is identical between twins as a consequence of upstream-induced UNSAT,
      not TC4 [single-unsat-core].
    """
    config_path = str(
        _PROJECT_ROOT / "configs" / "macro_dag" / "antichain_cover_t22b_t11_t12_synth.json"
    )
    name = "antichain_cover_t22b_t11_t12_synth"

    sat_path, unsat_path = synthesize_dag(
        config_path, name, seed=42, output_dir=tmp_path
    )
    assert Path(sat_path).parent == tmp_path
    assert Path(unsat_path).parent == tmp_path

    sat_spec = json.loads(Path(sat_path).read_text())
    unsat_spec = json.loads(Path(unsat_path).read_text())

    # --- SAT structural assertions ---
    assert sat_spec["sat"] is True
    assert sat_spec["format"] == "macro_dag"

    unit_keys = {"u1:T2.2b", "u2:T1.1", "u3:T1.2"}
    assert set(sat_spec["unit_specs"]) == unit_keys

    assert sat_spec["unit_specs"]["u3:T1.2"]["theory"] == "pair_exclusion"
    assert sat_spec["unit_specs"]["u2:T1.1"]["theory"] == "bipartite_vertex_cover"
    assert sat_spec["unit_specs"]["u1:T2.2b"]["theory"] == "parallel_workflow_cover"

    for edge in sat_spec["edges"]:
        assert edge["causal_primitive"] == "CAPACITY_ALLOCATION"

    # --- UNSAT structural assertions ---
    assert unsat_spec["sat"] is False
    assert set(unsat_spec["unit_specs"]) == unit_keys

    # --- Upstream-induced UNSAT: synthesized sink identical between twins ---
    # u3:T1.2 (sink): same raw spec in both twins; tau(u2)=3 is graph-intrinsic
    # (independent of k), so capacity=3 is injected in both runs.
    assert sat_spec["unit_specs"]["u3:T1.2"] == unsat_spec["unit_specs"]["u3:T1.2"]

    # u2:T1.1 (intermediate): same synthesized graph, injected k differs.
    # SAT: Antichain_size(u1)=3 injected as k=3.
    # UNSAT: Antichain_size(u1)=2 injected as k=2.
    for field in ("theory", "vertices", "edges"):
        assert (
            sat_spec["unit_specs"]["u2:T1.1"][field]
            == unsat_spec["unit_specs"]["u2:T1.1"][field]
        ), f"u2:T1.1 field {field!r} should be identical between SAT and UNSAT twins"
    assert sat_spec["unit_specs"]["u2:T1.1"]["k"] != unsat_spec["unit_specs"]["u2:T1.1"]["k"], (
        "u2:T1.1 injected k should differ: SAT injects Antichain_size(u1)=3, UNSAT injects 2"
    )

    # u1:T2.2b (source): workers must match between twins (anti-shortcut).
    # Antichain_size differs (3 SAT / 2 UNSAT); workers is set to x_star=3 in both
    # so a solver cannot deduce UNSAT from workers alone without computing the antichain.
    assert sat_spec["unit_specs"]["u1:T2.2b"]["workers"] == unsat_spec["unit_specs"]["u1:T2.2b"]["workers"], (
        "u1:T2.2b workers must match between twins; Antichain_size (not workers) signals UNSAT"
    )
