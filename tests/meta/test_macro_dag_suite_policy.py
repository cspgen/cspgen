"""Meta-tests enforcing MacroDAG corpus & topology suite policy."""
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path
from typing import Any

import networkx as nx
import pytest

from scripts.eval.run_receiver_pilot import classify_macro_dag_motif
from theories.base import load_theory
from theories.dimensions import Dimension
from theories.interlock_registry import INTERLOCK_REGISTRY
from theories.macro_dag import (
    _bare_type_from_unit_id,
    _port_from_slug,
    _unit_id_from_slug,
)
from theories.macro_dag_certified import CertifiedMacroDAGSpec
from theories.macro_dag_witness import audit_macro_dag_entity_set_uniqueness

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONFIGS_DIR = _REPO_ROOT / "configs" / "macro_dag"
_GENERATED_DIR = _REPO_ROOT / "generated" / "macro_dag"

_EXPECTED_MOTIFS = frozenset({
    "linear_2",
    "chain_deep",
    "fan_out",
    "parallel_chains",
    "fan_in",
    "diamond",
    "skip",
    "n_shape",
    "hourglass",
})


def _load_json(path: Path) -> dict[str, Any]:
    return dict(json.loads(path.read_text(encoding="utf-8")))


def _unit_is_sat(theory: str, rec: dict[str, Any]) -> bool:
    """Return True iff a single MacroDAG unit formal_record is SAT."""
    if theory == "critical_path_scheduling":
        return rec.get("sat") is True
    if theory == "step_precedence":
        return rec.get("is_dag") is True
    return rec.get("sat_certificate") is not None and rec.get("unsat_certificate") is None


def _has_crown_w_shape(edges: list[dict[str, Any]]) -> bool:
    """Detect Crown / W-shape dual-sink shared-pivot defect (forbidden under TC4)."""
    graph: nx.DiGraph = nx.DiGraph()
    for edge in edges:
        src = _unit_id_from_slug(edge["from"])
        dst = _unit_id_from_slug(edge["to"])
        graph.add_edge(src, dst)

    converging = [node for node in graph.nodes if graph.in_degree(node) >= 2]
    for v1, v2 in combinations(converging, 2):
        if nx.has_path(graph, v1, v2) or nx.has_path(graph, v2, v1):
            continue
        p1 = set(graph.predecessors(v1))
        p2 = set(graph.predecessors(v2))
        if (p1 & p2) and (p1 - p2) and (p2 - p1):
            return True
    return False


def _edge_to_dim(edge: dict[str, Any]) -> Dimension | None:
    """Resolve the destination port Dimension from INTERLOCK_REGISTRY."""
    to_slug = edge["to"]
    to_port = _port_from_slug(to_slug)
    if to_port is None:
        return None
    to_bare = _bare_type_from_unit_id(_unit_id_from_slug(to_slug))
    dim = (
        INTERLOCK_REGISTRY.get(to_bare, {})
        .get("ports_in", {})
        .get(to_port, {})
        .get("dim")
    )
    return dim if isinstance(dim, Dimension) else None


def _all_macro_dag_json_files() -> list[Path]:
    return sorted(_CONFIGS_DIR.glob("*.json")) + sorted(_GENERATED_DIR.glob("*.json"))


def test_macro_dag_config_and_generated_twin_inventory() -> None:
    """Every MacroDAG skeleton must have reciprocal _sat/_unsat twins in generated/macro_dag/."""
    config_files = sorted(_CONFIGS_DIR.glob("*.json"))
    generated_files = sorted(_GENERATED_DIR.glob("*.json"))
    assert len(config_files) >= 22
    assert len(generated_files) >= 44

    config_stems = {path.stem for path in config_files}
    for stem in sorted(config_stems):
        sat_path = _GENERATED_DIR / f"{stem}_sat.json"
        unsat_path = _GENERATED_DIR / f"{stem}_unsat.json"
        assert sat_path.exists(), f"Missing SAT twin: {sat_path.name}"
        assert unsat_path.exists(), f"Missing UNSAT twin: {unsat_path.name}"

        sat_raw = _load_json(sat_path)
        unsat_raw = _load_json(unsat_path)
        assert sat_raw["sat"] is True
        assert unsat_raw["sat"] is False
        assert sat_raw.get("twin_path") == unsat_path.name
        assert unsat_raw.get("twin_path") == sat_path.name

    for gen_path in generated_files:
        assert gen_path.stem.endswith(("_sat", "_unsat")), f"Unexpected filename: {gen_path.name}"
        base_stem = gen_path.stem.removesuffix("_sat").removesuffix("_unsat")
        assert base_stem in config_stems, f"Orphan generated MacroDAG twin: {gen_path.name}"


def test_zero_same_theory_adjacent_edges() -> None:
    """Suite policy excludes diagonal same-theory adjacent edges in configs and generated specs."""
    for path in _all_macro_dag_json_files():
        raw = _load_json(path)
        for edge in raw.get("edges", []):
            from_bare = _bare_type_from_unit_id(_unit_id_from_slug(edge["from"]))
            to_bare = _bare_type_from_unit_id(_unit_id_from_slug(edge["to"]))
            assert from_bare != to_bare, (
                f"{path.relative_to(_REPO_ROOT)}: same-theory edge {edge['from']} -> {edge['to']}"
            )


def test_crown_w_shape_detector_unit_behavior() -> None:
    """Verify Crown/W-shape detector catches dual-sink shared pivot and allows valid motifs."""
    crown_edges = [
        {"from": "u1:T1.1.Vertex_cover", "to": "v1:T2.2a.entities"},
        {"from": "u2:T2.1.Longest_path_hops", "to": "v1:T2.2a.deadline"},
        {"from": "u2:T2.1.Longest_path_hops", "to": "v2:T1.2b.budget"},
        {"from": "u3:T2.2b.Antichain_size", "to": "v2:T1.2b.budget"},
    ]
    assert _has_crown_w_shape(crown_edges) is True

    n_shape_edges = [
        {"from": "u1:T2.2a.Critical_path", "to": "u3:T2.2b.entities"},
        {"from": "u2:T1.1.Vertex_cover_size", "to": "u3:T2.2b.workers"},
        {"from": "u2:T1.1.Vertex_cover_size", "to": "u4:T1.2b.budget"},
    ]
    assert _has_crown_w_shape(n_shape_edges) is False

    hourglass_edges = [
        {"from": "u1:T3.1.True_count", "to": "u3:T2.2b.workers"},
        {"from": "u2:T1.1.Vertex_cover", "to": "u3:T2.2b.entities"},
        {"from": "u3:T2.2b.Antichain_members", "to": "u4:T2.2a.entities"},
        {"from": "u3:T2.2b.Antichain_size", "to": "u5:T1.2b.budget"},
    ]
    assert _has_crown_w_shape(hourglass_edges) is False


def test_zero_crown_w_shape_in_suite() -> None:
    """All config skeletons and generated twins must be free of Crown/W-shape defects."""
    for path in _all_macro_dag_json_files():
        raw = _load_json(path)
        assert not _has_crown_w_shape(raw.get("edges", [])), (
            f"{path.relative_to(_REPO_ROOT)} contains a Crown/W-shape dual-sink shared pivot"
        )


def test_dyadic_dual_port_fan_in_limit() -> None:
    """Each unit receives at most 1 scalar edge and at most 1 ENTITY_SET edge."""
    for path in _all_macro_dag_json_files():
        raw = _load_json(path)
        counts: dict[str, dict[str, int]] = {}
        for edge in raw.get("edges", []):
            dst = _unit_id_from_slug(edge["to"])
            bucket = counts.setdefault(dst, {"entity_set": 0, "scalar": 0})
            if _edge_to_dim(edge) == Dimension.ENTITY_SET:
                bucket["entity_set"] += 1
            else:
                bucket["scalar"] += 1

        for uid, bucket in counts.items():
            assert bucket["entity_set"] <= 1, (
                f"{path.relative_to(_REPO_ROOT)}: unit {uid} has >1 ENTITY_SET in-edges"
            )
            assert bucket["scalar"] <= 1, (
                f"{path.relative_to(_REPO_ROOT)}: unit {uid} has >1 scalar in-edges"
            )


@pytest.mark.parametrize(
    "gen_path",
    sorted(_GENERATED_DIR.glob("*.json")),
    ids=lambda p: p.name,
)
def test_generated_specs_certified_and_tc4_single_unsat_core(gen_path: Path) -> None:
    """Every generated twin must pass CertifiedMacroDAGSpec and isolate UNSAT to 1 unit."""
    raw = _load_json(gen_path)
    CertifiedMacroDAGSpec.model_validate(raw)

    unit_specs = raw["unit_specs"]
    unsat_units = [
        uid
        for uid, rec in raw["formal_records"].items()
        if not _unit_is_sat(unit_specs[uid]["theory"], rec)
    ]

    if raw["sat"] is True:
        assert unsat_units == [], f"{gen_path.name}: SAT twin has UNSAT units {unsat_units}"
    else:
        assert len(unsat_units) == 1, (
            f"{gen_path.name}: TC4 requires exactly 1 UNSAT unit, found {unsat_units}"
        )

    entity_set_targets = {
        _unit_id_from_slug(edge["to"])
        for edge in raw.get("edges", [])
        if _edge_to_dim(edge) == Dimension.ENTITY_SET
    }
    if entity_set_targets:
        supergraphs = raw.get("supergraph_unit_specs")
        assert isinstance(supergraphs, dict), (
            f"{gen_path.name}: ENTITY_SET twin missing supergraph_unit_specs"
        )
        missing = entity_set_targets - set(supergraphs.keys())
        assert not missing, (
            f"{gen_path.name}: supergraph_unit_specs missing ENTITY_SET target(s): {sorted(missing)}"
        )


def test_all_nine_topology_motifs_covered() -> None:
    """The generated MacroDAG suite must cover all 9 topology motifs."""
    found = {
        classify_macro_dag_motif(_load_json(path))
        for path in sorted(_GENERATED_DIR.glob("*_sat.json"))
    }
    assert _EXPECTED_MOTIFS.issubset(found), (
        f"Missing expected motifs: {sorted(_EXPECTED_MOTIFS - found)}"
    )


def test_converging_twins_unique_entity_set_witnesses() -> None:
    """Every ENTITY_SET supplier across generated twins must have exactly 1 optimal witness."""
    audited_twins = 0
    for gen_path in sorted(_GENERATED_DIR.glob("*.json")):
        raw = _load_json(gen_path)
        audit = audit_macro_dag_entity_set_uniqueness(
            raw.get("edges", []), raw["unit_specs"]
        )
        if not audit:
            continue
        audited_twins += 1
        for src_uid, src_port, theory, count in audit:
            assert count == 1, (
                f"{gen_path.name}: {src_uid}.{src_port} ({theory}) has "
                f"{count} optimal witnesses (expected 1)"
            )
    assert audited_twins >= 10, (
        f"Expected at least 10 converging twins audited, got {audited_twins}"
    )


_PRIMARY_SUPERGRAPH_METRIC: dict[str, str] = {
    "step_precedence": "longest_path_hops",
    "critical_path_scheduling": "critical_path_length",
    "parallel_workflow_cover": "Antichain_size",
    "pair_exclusion": "L_min",
}

_BOUNDED_ENTITY_SET_THEORIES: frozenset[str] = frozenset({
    "critical_path_scheduling",
    "parallel_workflow_cover",
    "pair_exclusion",
})


def _extract_unit_entities(spec: dict[str, Any]) -> set[str]:
    for key in ("entities", "objects", "vertices"):
        val = spec.get(key)
        if isinstance(val, list):
            return {str(x) for x in val}
    return set()


def _extract_unit_relations(spec: dict[str, Any]) -> list[list[Any]]:
    for key in ("dependencies", "edges", "conflicts", "predation"):
        val = spec.get(key)
        if isinstance(val, list):
            return val
    return []


def test_entity_set_supergraphs_prevent_unfiltered_shortcuts() -> None:
    """Every ENTITY_SET supergraph must perturb metrics and flip bounded SAT targets if unfiltered."""
    checked_targets = 0
    for gen_path in sorted(_GENERATED_DIR.glob("*.json")):
        raw = _load_json(gen_path)
        supergraphs = raw.get("supergraph_unit_specs")
        if not isinstance(supergraphs, dict) or not supergraphs:
            continue

        for uid, sup_spec in sorted(supergraphs.items()):
            unit_spec = raw["unit_specs"][uid]
            theory_name = str(unit_spec["theory"])
            theory = load_theory(theory_name)

            active_nodes = _extract_unit_entities(unit_spec)
            super_nodes = _extract_unit_entities(sup_spec)
            inactive_nodes = super_nodes - active_nodes
            assert inactive_nodes, (
                f"{gen_path.name}:{uid}: supergraph must strictly contain inactive nodes"
            )

            rels = _extract_unit_relations(sup_spec)
            inactive_rels = [
                rel
                for rel in rels
                if len(rel) == 2
                and (str(rel[0]) in inactive_nodes or str(rel[1]) in inactive_nodes)
            ]
            assert inactive_rels, (
                f"{gen_path.name}:{uid}: supergraph has zero relations touching inactive nodes"
            )

            unfiltered_spec = dict(sup_spec)
            for bound_key in ("deadline", "workers", "k", "budget", "capacity"):
                if bound_key in unit_spec:
                    unfiltered_spec[bound_key] = unit_spec[bound_key]

            res_active = theory.solve(unit_spec)
            res_unfiltered = theory.solve(unfiltered_spec)
            assert res_active.formal_record is not None
            assert res_unfiltered.formal_record is not None

            metric_key = _PRIMARY_SUPERGRAPH_METRIC.get(theory_name)
            if metric_key is not None:
                active_val = res_active.formal_record.get(metric_key)
                unfiltered_val = res_unfiltered.formal_record.get(metric_key)
                assert active_val != unfiltered_val or res_active.sat != res_unfiltered.sat, (
                    f"{gen_path.name}:{uid} ({theory_name}): unfiltered supergraph shortcut "
                    f"({metric_key}={active_val!r} unchanged, sat={res_active.sat!r})"
                )

            if raw["sat"] is True and theory_name in _BOUNDED_ENTITY_SET_THEORIES:
                assert res_active.sat is True
                assert res_unfiltered.sat is False, (
                    f"{gen_path.name}:{uid} ({theory_name}): unfiltered SAT supergraph must "
                    f"flip sat True -> False (got sat=True; strengthen distractors or tighten bound)"
                )

            checked_targets += 1

    assert checked_targets >= 14, (
        f"Expected at least 14 ENTITY_SET supergraph targets audited, got {checked_targets}"
    )
