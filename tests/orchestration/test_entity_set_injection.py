"""
Tests for pure induced-subgraph ENTITY_SET injection:
  - inject() projection over T2.2a, T2.2b, T2.1, and T1.2 (preserving escort)
  - Immutability of source_record and target_spec
  - Error handling: unknown entity IDs, empty/non-list/non-str, None, scale/offset != (1, 0)
  - validate_inline_edge_list() rejecting non-identity scale/offset on ENTITY_SET targets
  - MacroDAG.run() order-independence with ENTITY_SET + scalar dual-port convergence
  - MacroDAG.backward_targets() / backward_bounds() skipping ENTITY_SET edges
  - CertifiedMacroDAGSpec._pass2_port_linkage() validation for ENTITY_SET / ORDERED_SEQUENCE ports
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from theories.dimensions import Dimension
from theories.interlock import (
    InjectContract,
    ScaleConstraintError,
    UpstreamUnsatError,
    inject,
    validate_inline_edge_list,
)
from theories.macro_dag import MacroDAG
from theories.macro_dag_certified import CertifiedMacroDAGSpec

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MACRO_DAG_DIR = _REPO_ROOT / "generated" / "macro_dag"


def test_inject_entity_set_t22a_t22b_t21_pure_projection() -> None:
    t22a_super = {
        "theory": "critical_path_scheduling",
        "entities": ["a", "b", "c", "d"],
        "dependencies": [["a", "b"], ["b", "c"], ["c", "d"], ["a", "d"]],
        "durations": {"a": 2, "b": 3, "c": 1, "d": 4},
        "deadline": 10,
    }
    src_rec = {"Vertex_cover": ["c", "a", "b"]}
    snap_src = copy.deepcopy(src_rec)
    snap_tgt = copy.deepcopy(t22a_super)

    contract_t22a = InjectContract(
        from_port="u1:T1.1.Vertex_cover",
        to_port="u2:T2.2a.entities",
        from_record_key="Vertex_cover",
        to_dim=Dimension.ENTITY_SET,
    )
    proj_t22a = inject(src_rec, contract_t22a, t22a_super)
    assert src_rec == snap_src
    assert t22a_super == snap_tgt
    assert proj_t22a["entities"] == ["a", "b", "c"]
    assert proj_t22a["dependencies"] == [["a", "b"], ["b", "c"]]
    assert proj_t22a["durations"] == {"a": 2, "b": 3, "c": 1}
    assert proj_t22a["deadline"] == 10

    t22b_super = {
        "theory": "parallel_workflow_cover",
        "entities": ["a", "b", "c", "d"],
        "dependencies": [["a", "b"], ["c", "d"]],
        "workers": 2,
    }
    proj_t22b = inject(
        {"Critical_path": ["a", "b", "c"]},
        InjectContract(
            from_port="u1:T2.2a.Critical_path",
            to_port="u2:T2.2b.entities",
            from_record_key="Critical_path",
        ),
        t22b_super,
    )
    assert proj_t22b["entities"] == ["a", "b", "c"]
    assert proj_t22b["dependencies"] == [["a", "b"]]
    assert proj_t22b["workers"] == 2

    t21_super = {
        "theory": "step_precedence",
        "entities": ["a", "b", "c", "d"],
        "dependencies": [["a", "b"], ["b", "d"]],
    }
    proj_t21 = inject(
        {"Antichain_members": ["a", "b"]},
        InjectContract(
            from_port="u1:T2.2b.Antichain_members",
            to_port="u2:T2.1.entities",
            from_record_key="Antichain_members",
        ),
        t21_super,
    )
    assert proj_t21["entities"] == ["a", "b"]
    assert proj_t21["dependencies"] == [["a", "b"]]


def test_inject_entity_set_t12_preserves_escort_and_projects_maps() -> None:
    t12_super = {
        "theory": "pair_exclusion",
        "objects": ["E", "A", "B", "C", "D"],
        "escort": "E",
        "start": {"E": "L", "A": "L", "B": "L", "C": "L", "D": "L"},
        "goal": {"E": "R", "A": "R", "B": "R", "C": "R", "D": "R"},
        "predation": [["A", "B"], ["B", "C"], ["C", "D"]],
        "capacity": 1,
    }
    snap = copy.deepcopy(t12_super)
    proj = inject(
        {"Vertex_cover": ["A", "B"]},
        InjectContract(
            from_port="u1:T1.1.Vertex_cover",
            to_port="u2:T1.2.objects",
            from_record_key="Vertex_cover",
        ),
        t12_super,
    )
    assert t12_super == snap
    assert proj["objects"] == ["E", "A", "B"]
    assert proj["escort"] == "E"
    assert proj["predation"] == [["A", "B"]]
    assert proj["start"] == {"E": "L", "A": "L", "B": "L"}
    assert proj["goal"] == {"E": "R", "A": "R", "B": "R"}


def test_inject_entity_set_error_cases_and_scale_guards() -> None:
    super_spec = {
        "theory": "critical_path_scheduling",
        "entities": ["a", "b", "c"],
        "dependencies": [["a", "b"]],
        "durations": {"a": 1, "b": 1, "c": 1},
        "deadline": 5,
    }
    base = InjectContract(
        from_port="u1:T1.1.Vertex_cover",
        to_port="u2:T2.2a.entities",
        from_record_key="Vertex_cover",
    )

    with pytest.raises(ValueError, match="unknown entity ID"):
        inject({"Vertex_cover": ["a", "z"]}, base, super_spec)

    with pytest.raises(ValueError, match="non-empty list"):
        inject({"Vertex_cover": []}, base, super_spec)

    with pytest.raises(ValueError, match="non-empty list"):
        inject({"Vertex_cover": "a"}, base, super_spec)

    with pytest.raises(ValueError, match="non-empty list"):
        inject({"Vertex_cover": ["a", 123]}, base, super_spec)

    with pytest.raises(UpstreamUnsatError):
        inject({"Vertex_cover": None}, base, super_spec)

    bad_scale = InjectContract(
        from_port="u1:T1.1.Vertex_cover",
        to_port="u2:T2.2a.entities",
        scale=2,
        from_record_key="Vertex_cover",
    )
    with pytest.raises(ScaleConstraintError, match="scale=1 and offset=0"):
        inject({"Vertex_cover": ["a"]}, bad_scale, super_spec)

    bad_offset = InjectContract(
        from_port="u1:T1.1.Vertex_cover",
        to_port="u2:T2.2a.entities",
        offset=1,
        from_record_key="Vertex_cover",
    )
    with pytest.raises(ScaleConstraintError, match="scale=1 and offset=0"):
        inject({"Vertex_cover": ["a"]}, bad_offset, super_spec)

    with pytest.raises(ScaleConstraintError, match="scale=1 and offset=0"):
        validate_inline_edge_list([
            {"from": "u1:T1.1.Vertex_cover", "to": "u2:T2.2a.entities", "scale": 2}
        ])
    with pytest.raises(ScaleConstraintError, match="scale=1 and offset=0"):
        validate_inline_edge_list([
            {"from": "u1:T1.1.Vertex_cover", "to": "u2:T2.2a.entities", "offset": 1}
        ])


def test_macro_dag_run_and_backward_targets_with_entity_set_and_ordered_sequence() -> None:
    edge_set = {
        "from": "u1:T1.1.Vertex_cover",
        "to": "u3:T2.2a.entities",
        "scale": 1,
        "offset": 0,
        "causal_primitive": "SUBSET_ACTIVATION",
    }
    edge_scalar = {
        "from": "u2:T2.1.Longest_path_hops",
        "to": "u3:T2.2a.deadline",
        "scale": 1,
        "offset": 0,
        "causal_primitive": "TIME_CONSUMPTION",
    }
    unit_specs = {
        "u1:T1.1": {
            "theory": "bipartite_vertex_cover",
            "vertices": ["a", "b", "c", "d"],
            "edges": [["a", "c"], ["b", "d"]],
            "k": 2,
        },
        "u2:T2.1": {
            "theory": "step_precedence",
            "entities": ["s0", "s1", "s2", "s3"],
            "dependencies": [["s0", "s1"], ["s1", "s2"], ["s2", "s3"]],
        },
        "u3:T2.2a": {
            "theory": "critical_path_scheduling",
            "entities": ["a", "b", "c", "d"],
            "dependencies": [["a", "b"], ["c", "d"]],
            "durations": {"a": 1, "b": 2, "c": 2, "d": 1},
        },
    }

    dag_a = MacroDAG.from_edge_list([edge_set, edge_scalar], unit_specs)
    dag_b = MacroDAG.from_edge_list([edge_scalar, edge_set], unit_specs)

    rec_a = dag_a.run()
    rec_b = dag_b.run()
    assert rec_a["u3:T2.2a"] == rec_b["u3:T2.2a"]
    assert rec_a["u3:T2.2a"]["sat"] is True

    # backward_targets ignores ENTITY_SET edge and calibrates only scalar u2:T2.1
    assert dag_a.backward_targets() == {"u2:T2.1": 3}
    assert dag_a.backward_bounds() == {"u2:T2.1": (3, None)}

    # ORDERED_SEQUENCE -> ENTITY_SET edge executes cleanly
    ord_dag = MacroDAG.from_edge_list(
        [
            {
                "from": "u1:T2.1.Order",
                "to": "u2:T2.2b.entities",
                "scale": 1,
                "offset": 0,
                "causal_primitive": "SUBSET_ACTIVATION",
            }
        ],
        {
            "u1:T2.1": {
                "theory": "step_precedence",
                "entities": ["a", "b"],
                "dependencies": [["a", "b"]],
            },
            "u2:T2.2b": {
                "theory": "parallel_workflow_cover",
                "entities": ["a", "b", "c"],
                "dependencies": [["a", "b"]],
                "workers": 1,
            },
        },
    )
    ord_rec = ord_dag.run()
    assert ord_rec["u2:T2.2b"]["Antichain_size"] == 1
    assert ord_rec["u2:T2.2b"]["unsat_certificate"] is None


def test_certified_pass2_port_linkage_entity_set_validation() -> None:
    raw = json.loads((_MACRO_DAG_DIR / "fan_in_t11_t21_t22a_sat.json").read_text(encoding="utf-8"))
    spec = CertifiedMacroDAGSpec.model_validate(raw)

    for bad_val in (None, [], [123], [""]):
        mut = copy.deepcopy(raw)
        mut["formal_records"]["u1:T1.1"]["Vertex_cover"] = bad_val
        with pytest.raises(ValidationError):
            CertifiedMacroDAGSpec.model_validate(mut)

    spec_mut = copy.deepcopy(raw)
    spec_mut["edges"][0]["scale"] = 2
    with pytest.raises(ValidationError, match="scale=1 and offset=0"):
        CertifiedMacroDAGSpec.model_validate(spec_mut)
    assert spec.sat is True
