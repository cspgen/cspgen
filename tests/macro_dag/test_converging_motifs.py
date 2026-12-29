"""
Converging MacroDAG motif tests:
  - Validates all 5 converging pairs (fan_in, diamond, skip, n_shape, hourglass)
  - Enforces TC4 [single-unsat-core] and upstream-induced UNSAT source SAT
  - Verifies induced-subgraph materialization and MacroDAG.run() idempotency
  - Verifies Crown / W-shape multi-core rejection under TC4 [single-unsat-core]
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.macro_dag.synthesize_dag import _unit_sat_map, synthesize_dag
from theories.macro_dag import MacroDAG
from theories.macro_dag_certified import CertifiedMacroDAGSpec
from theories.macro_dag_witness import (
    count_critical_paths,
    count_max_antichains,
    count_min_vertex_covers,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MACRO_DAG_DIR = _REPO_ROOT / "generated" / "macro_dag"

_CONVERGING_CASES: dict[str, dict[str, str]] = {
    "fan_in_t11_t21_t22a": {
        "target": "u3:T2.2a",
        "src": "u1:T1.1",
        "frk": "Vertex_cover",
        "dst": "u3:T2.2a",
    },
    "diamond_t22b_t11_t21_t22a": {
        "target": "u4:T2.2a",
        "src": "u2:T1.1",
        "frk": "Vertex_cover",
        "dst": "u4:T2.2a",
    },
    "skip_t11_t21_t22a": {
        "target": "u3:T2.2a",
        "src": "u1:T1.1",
        "frk": "Vertex_cover",
        "dst": "u3:T2.2a",
    },
    "n_shape_t22b_t11_t22a_t12b": {
        "target": "u3:T2.2b",
        "src": "u1:T2.2a",
        "frk": "critical_path",
        "dst": "u3:T2.2b",
    },
    "hourglass_t31_t11_t22b_t22a_t12b": {
        "target": "u3:T2.2b",
        "src": "u2:T1.1",
        "frk": "Vertex_cover",
        "dst": "u3:T2.2b",
    },
}


@pytest.mark.parametrize("stem", sorted(_CONVERGING_CASES))
def test_converging_twins_certified_single_core_and_induced_materialization(stem: str) -> None:
    meta = _CONVERGING_CASES[stem]
    sat_doc = json.loads((_MACRO_DAG_DIR / f"{stem}_sat.json").read_text(encoding="utf-8"))
    unsat_doc = json.loads((_MACRO_DAG_DIR / f"{stem}_unsat.json").read_text(encoding="utf-8"))

    CertifiedMacroDAGSpec.model_validate(sat_doc)
    CertifiedMacroDAGSpec.model_validate(unsat_doc)
    assert sat_doc["sat"] is True
    assert unsat_doc["sat"] is False

    sat_map = _unit_sat_map(sat_doc["formal_records"])
    assert all(sat_map.values())

    unsat_map = _unit_sat_map(unsat_doc["formal_records"])
    unsat_cores = {u for u, ok in unsat_map.items() if not ok}
    assert unsat_cores == {meta["target"]}
    assert len(unsat_cores) == 1

    # Upstream-induced UNSAT: source units stay SAT
    for doc in (sat_doc, unsat_doc):
        active_set = set(doc["formal_records"][meta["src"]][meta["frk"]])
        assert set(doc["unit_specs"][meta["dst"]]["entities"]) == active_set

        # Materialized DAG re-execution is idempotent
        rerun_records = MacroDAG.from_edge_list(doc["edges"], doc["unit_specs"]).run()
        assert _unit_sat_map(rerun_records) == _unit_sat_map(doc["formal_records"])

    if stem == "n_shape_t22b_t11_t22a_t12b":
        assert unsat_map["u4:T1.2b"] is True

    if stem == "hourglass_t31_t11_t22b_t22a_t12b":
        assert sat_doc["unit_specs"]["u4:T2.2a"] == unsat_doc["unit_specs"]["u4:T2.2a"]
        assert sat_doc["unit_specs"]["u5:T1.2b"] == unsat_doc["unit_specs"]["u5:T1.2b"]


def test_crown_w_shape_multi_core_rejected_by_tc4(tmp_path: Path) -> None:
    """Crown / W-shape (u1->v1; u2->{v1,v2}; u3->v2) creates dual UNSAT cores and fails TC4 [single-unsat-core]."""
    crown_skeleton = {
        "unsat_pattern": "upstream_induced",
        "unsat_target_unit": "u4:T2.2b",
        "edges": [
            {
                "from": "u1:T2.2a.Critical_path",
                "to": "u4:T2.2b.entities",
                "scale": 1,
                "offset": 0,
                "causal_primitive": "CRITICAL_SUBSET",
            },
            {
                "from": "u2:T1.1.Vertex_cover_size",
                "to": "u4:T2.2b.workers",
                "scale": 1,
                "offset": 0,
                "causal_primitive": "CAPACITY_ALLOCATION",
            },
            {
                "from": "u2:T1.1.Vertex_cover_size",
                "to": "u5:T1.2.capacity",
                "scale": 1,
                "offset": 0,
                "causal_primitive": "CAPACITY_ALLOCATION",
            },
            {
                "from": "u3:T2.1.Order",
                "to": "u5:T1.2.objects",
                "scale": 1,
                "offset": 0,
                "causal_primitive": "SUBSET_ACTIVATION",
            },
        ],
        "units": {
            "u1:T2.2a": {
                "fixed_spec": {
                    "theory": "critical_path_scheduling",
                    "entities": ["s0", "s1", "s2", "s3"],
                    "dependencies": [["s0", "s1"], ["s1", "s2"], ["s2", "s3"]],
                    "durations": {"s0": 2, "s1": 2, "s2": 2, "s3": 2},
                    "deadline": 8,
                },
                "fixed_spec_unsat": {
                    "theory": "critical_path_scheduling",
                    "entities": ["s0", "s1", "s2", "s3"],
                    "dependencies": [["s0", "s1"], ["s1", "s2"], ["s2", "s3"]],
                    "durations": {"s0": 2, "s1": 2, "s2": 2, "s3": 2},
                    "deadline": 8,
                },
            },
            "u2:T1.1": {"synthesizer_params": {}},
            "u3:T2.1": {
                "fixed_spec": {
                    "theory": "step_precedence",
                    "entities": ["A", "B", "C", "D", "F", "G"],
                    "dependencies": [
                        ["A", "B"],
                        ["B", "C"],
                        ["C", "D"],
                        ["D", "F"],
                        ["F", "G"],
                    ],
                },
                "fixed_spec_unsat": {
                    "theory": "step_precedence",
                    "entities": ["A", "B", "C", "D", "F", "G"],
                    "dependencies": [
                        ["A", "B"],
                        ["B", "C"],
                        ["C", "D"],
                        ["D", "F"],
                        ["F", "G"],
                    ],
                },
            },
            "u4:T2.2b": {
                "fixed_spec": {
                    "theory": "parallel_workflow_cover",
                    "entities": ["s0", "s1", "s2", "s3"],
                    "dependencies": [["s0", "s1"]],
                    "workers": 3,
                },
                "fixed_spec_unsat": {
                    "theory": "parallel_workflow_cover",
                    "entities": ["s0", "s1", "s2", "s3"],
                    "dependencies": [["s0", "s1"]],
                    "workers": 3,
                },
            },
            "u5:T1.2": {
                "fixed_spec": {
                    "theory": "pair_exclusion",
                    "objects": ["E", "A", "B", "C", "D", "F", "G"],
                    "escort": "E",
                    "start": {"E": "L", "A": "L", "B": "L", "C": "L", "D": "L", "F": "L", "G": "L"},
                    "goal": {"E": "R", "A": "R", "B": "R", "C": "R", "D": "R", "F": "R", "G": "R"},
                    "predation": [["A", "D"], ["B", "F"], ["C", "G"]],
                    "capacity": 3,
                },
                "fixed_spec_unsat": {
                    "theory": "pair_exclusion",
                    "objects": ["E", "A", "B", "C", "D", "F", "G"],
                    "escort": "E",
                    "start": {"E": "L", "A": "L", "B": "L", "C": "L", "D": "L", "F": "L", "G": "L"},
                    "goal": {"E": "R", "A": "R", "B": "R", "C": "R", "D": "R", "F": "R", "G": "R"},
                    "predation": [["A", "D"], ["B", "F"], ["C", "G"]],
                    "capacity": 3,
                },
            },
        },
    }

    skel_path = tmp_path / "crown.json"
    skel_path.write_text(json.dumps(crown_skeleton), encoding="utf-8")

    with pytest.raises(RuntimeError, match="TC4 violation.*u4:T2\\.2b.*u5:T1\\.2"):
        synthesize_dag(str(skel_path), "crown", seed=42, output_dir=tmp_path)


def test_witness_uniqueness_counters_behavior() -> None:
    """Verify exact optimal-subset counters on unique vs tied graphs/posets/DAGs."""
    # T1.1: disjoint matching of 2 edges has 2^2 = 4 minimum covers; star K_{1,2} has 1; empty has 1
    assert count_min_vertex_covers({"vertices": ["a", "b"], "edges": []}) == 1
    assert (
        count_min_vertex_covers(
            {"vertices": ["a", "b", "c", "d"], "edges": [["a", "b"], ["c", "d"]]}
        )
        == 4
    )
    assert (
        count_min_vertex_covers(
            {"vertices": ["c", "l1", "l2"], "edges": [["c", "l1"], ["c", "l2"]]}
        )
        == 1
    )

    # T2.2b: isolated pair + edge has 2 max antichains; node comparable to 2 antichain items has 1
    assert (
        count_max_antichains(
            {
                "entities": ["t0", "t1", "t2", "t3"],
                "dependencies": [["t3", "t0"]],
            }
        )
        == 2
    )
    assert (
        count_max_antichains(
            {
                "entities": ["t0", "t1", "t2", "t3"],
                "dependencies": [["t3", "t0"], ["t3", "t1"]],
            }
        )
        == 1
    )

    # T2.2a: two equal-duration paths -> 2 critical paths; distinct longest path -> 1
    assert (
        count_critical_paths(
            {
                "entities": ["a", "b", "c", "d"],
                "dependencies": [["a", "b"], ["a", "c"], ["b", "d"], ["c", "d"]],
                "durations": {"a": 1, "b": 2, "c": 2, "d": 1},
            }
        )
        == 2
    )
    assert (
        count_critical_paths(
            {
                "entities": ["a", "b", "c", "d"],
                "dependencies": [["a", "b"], ["a", "c"], ["b", "d"], ["c", "d"]],
                "durations": {"a": 1, "b": 3, "c": 2, "d": 1},
            }
        )
        == 1
    )


def test_synthesize_dag_rejects_non_unique_entity_set_supplier(tmp_path: Path) -> None:
    """synthesize_dag must reject an ENTITY_SET supplier with >1 optimal witness."""
    non_unique_skel = {
        "unsat_pattern": "sink_local",
        "unsat_target_unit": "u2:T2.2a",
        "edges": [
            {
                "from": "u1:T1.1.Vertex_cover",
                "to": "u2:T2.2a.entities",
                "scale": 1,
                "offset": 0,
                "causal_primitive": "SUBSET_ACTIVATION",
            }
        ],
        "units": {
            "u1:T1.1": {
                "fixed_spec": {
                    "theory": "bipartite_vertex_cover",
                    "vertices": ["v0", "v1", "v2", "v3"],
                    "edges": [["v0", "v1"], ["v2", "v3"]],
                    "k": 2,
                },
                "fixed_spec_unsat": {
                    "theory": "bipartite_vertex_cover",
                    "vertices": ["v0", "v1", "v2", "v3"],
                    "edges": [["v0", "v1"], ["v2", "v3"]],
                    "k": 2,
                },
            },
            "u2:T2.2a": {
                "fixed_spec": {
                    "theory": "critical_path_scheduling",
                    "entities": ["v0", "v1", "v2", "v3"],
                    "dependencies": [],
                    "durations": {"v0": 1, "v1": 1, "v2": 1, "v3": 1},
                    "deadline": 2,
                },
                "fixed_spec_unsat": {
                    "theory": "critical_path_scheduling",
                    "entities": ["v0", "v1", "v2", "v3"],
                    "dependencies": [],
                    "durations": {"v0": 1, "v1": 1, "v2": 1, "v3": 1},
                    "deadline": 0,
                },
            },
        },
    }
    skel_path = tmp_path / "non_unique.json"
    skel_path.write_text(json.dumps(non_unique_skel), encoding="utf-8")

    with pytest.raises(RuntimeError, match="non-unique ENTITY_SET optimal witnesses"):
        synthesize_dag(str(skel_path), "non_unique", seed=42, output_dir=tmp_path)
