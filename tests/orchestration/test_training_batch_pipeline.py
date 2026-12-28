"""End-to-end tests for theory/MacroDAG dedup and curriculum training batch generation."""

from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import theories.dedup as dedup_module
from prose.macro_dag_render import render_macro_dag
from prose.prose_params import L0_PRESET, L1_PRESET, L2_PRESET
from scripts.training.build_curriculum_dataset import (
    MACRO_DAG_MOTIFS,
    SCALAR_THEORIES,
    STRUCTURAL_THEORIES,
    build_curriculum_dataset,
)
from theories.dedup import (
    DedupIndex,
    canonicalize_spec,
    fingerprint_spec,
    specs_are_isomorphic,
)
from theories.macro_dag import _port_from_slug, _unit_id_from_slug

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CATALOGS_DIR = _REPO_ROOT / "catalogs"
_SPECS_PAIR_EXCLUSION_DIR = _REPO_ROOT / "specs" / "pair_exclusion"
_MACRO_DAG_DIR = _REPO_ROOT / "generated" / "macro_dag"
_LEVEL_PRESETS = {0: L0_PRESET, 1: L1_PRESET, 2: L2_PRESET}


# ---------------------------------------------------------------------------
# Relabeling helpers for isomorphism invariance checks
# ---------------------------------------------------------------------------


def _remap_name(name: str, suffix: str) -> str:
    return f"{name}{suffix}"


def _relabel_bipartite_vertex_cover(
    spec: dict[str, Any],
    suffix: str,
    *,
    flip_edges: bool = True,
    reverse_edges: bool = True,
) -> dict[str, Any]:
    out = copy.deepcopy(spec)
    out["vertices"] = [_remap_name(str(v), suffix) for v in spec["vertices"]]
    edges = [
        [_remap_name(str(v), suffix), _remap_name(str(u), suffix)]
        if flip_edges
        else [_remap_name(str(u), suffix), _remap_name(str(v), suffix)]
        for u, v in spec["edges"]
    ]
    if reverse_edges:
        edges.reverse()
    out["edges"] = edges
    return out


def _relabel_weighted_exclusion(
    spec: dict[str, Any],
    suffix: str,
    *,
    as_float: bool = True,
    flip_conflicts: bool = True,
    reverse_conflicts: bool = True,
) -> dict[str, Any]:
    out = copy.deepcopy(spec)
    out["entities"] = [_remap_name(str(e), suffix) for e in spec["entities"]]
    out["weights"] = {
        _remap_name(str(k), suffix): (float(v) if as_float else v)
        for k, v in spec["weights"].items()
    }
    conflicts = [
        [_remap_name(str(v), suffix), _remap_name(str(u), suffix)]
        if flip_conflicts
        else [_remap_name(str(u), suffix), _remap_name(str(v), suffix)]
        for u, v in spec["conflicts"]
    ]
    if reverse_conflicts:
        conflicts.reverse()
    out["conflicts"] = conflicts
    if as_float:
        out["budget"] = float(spec["budget"])
    return out


def _relabel_pair_exclusion(
    spec: dict[str, Any],
    suffix: str,
    *,
    flip_predation: bool = True,
    reverse_predation: bool = True,
) -> dict[str, Any]:
    out = copy.deepcopy(spec)
    out["objects"] = [_remap_name(str(o), suffix) for o in spec["objects"]]
    out["escort"] = _remap_name(str(spec["escort"]), suffix)
    out["start"] = {_remap_name(str(k), suffix): v for k, v in spec["start"].items()}
    out["goal"] = {_remap_name(str(k), suffix): v for k, v in spec["goal"].items()}
    predation = [
        [_remap_name(str(v), suffix), _remap_name(str(u), suffix)]
        if flip_predation
        else [_remap_name(str(u), suffix), _remap_name(str(v), suffix)]
        for u, v in spec["predation"]
    ]
    if reverse_predation:
        predation.reverse()
    out["predation"] = predation
    return out


def _relabel_critical_path_scheduling(
    spec: dict[str, Any],
    suffix: str,
    *,
    reverse_deps: bool = True,
) -> dict[str, Any]:
    out = copy.deepcopy(spec)
    out["entities"] = [_remap_name(str(e), suffix) for e in spec["entities"]]
    out["durations"] = {_remap_name(str(k), suffix): v for k, v in spec["durations"].items()}
    deps = [[_remap_name(str(u), suffix), _remap_name(str(v), suffix)] for u, v in spec["dependencies"]]
    if reverse_deps:
        deps.reverse()
    out["dependencies"] = deps
    return out


def _relabel_directed_dependencies(
    spec: dict[str, Any],
    suffix: str,
    *,
    reverse_deps: bool = True,
) -> dict[str, Any]:
    out = copy.deepcopy(spec)
    out["entities"] = [_remap_name(str(e), suffix) for e in spec["entities"]]
    deps = [[_remap_name(str(u), suffix), _remap_name(str(v), suffix)] for u, v in spec["dependencies"]]
    if reverse_deps:
        deps.reverse()
    out["dependencies"] = deps
    return out


def _relabel_clause_lit(lit: dict[str, Any], suffix: str) -> dict[str, Any]:
    return {**lit, "var": _remap_name(str(lit["var"]), suffix)}


def _relabel_clause(clause: dict[str, Any], suffix: str) -> dict[str, Any]:
    ctype = clause["type"]
    if ctype == "assertion":
        return {"type": "assertion", "lit": _relabel_clause_lit(clause["lit"], suffix)}
    if ctype == "disjunction":
        return {
            "type": "disjunction",
            "literals": [_relabel_clause_lit(item, suffix) for item in clause["literals"]],
        }
    return {
        "type": "implication",
        "ante": _relabel_clause_lit(clause["ante"], suffix),
        "cons": _relabel_clause_lit(clause["cons"], suffix),
    }


def _relabel_clause_logic(
    spec: dict[str, Any],
    suffix: str,
    *,
    reverse_clauses: bool = True,
) -> dict[str, Any]:
    out = copy.deepcopy(spec)
    out["propositions"] = [_remap_name(str(p), suffix) for p in spec["propositions"]]
    clauses = [_relabel_clause(c, suffix) for c in spec["clauses"]]
    if reverse_clauses:
        clauses.reverse()
    out["clauses"] = clauses
    return out


def _relabel_single_theory_spec(spec: dict[str, Any], suffix: str) -> dict[str, Any]:
    theory = spec["theory"]
    if theory == "bipartite_vertex_cover":
        return _relabel_bipartite_vertex_cover(spec, suffix)
    if theory == "weighted_exclusion":
        return _relabel_weighted_exclusion(spec, suffix)
    if theory == "pair_exclusion":
        return _relabel_pair_exclusion(spec, suffix)
    if theory == "critical_path_scheduling":
        return _relabel_critical_path_scheduling(spec, suffix)
    if theory in ("parallel_workflow_cover", "step_precedence"):
        return _relabel_directed_dependencies(spec, suffix)
    if theory in ("binary_clause_logic", "temporal_clause_logic"):
        return _relabel_clause_logic(spec, suffix)
    raise ValueError(f"Unsupported theory for relabeling: {theory!r}")


def _shift_scalar_bound(spec: dict[str, Any]) -> dict[str, Any] | None:
    theory = spec.get("theory")
    out = copy.deepcopy(spec)
    if theory == "bipartite_vertex_cover":
        out["k"] = int(out["k"]) + 1
        return out
    if theory == "weighted_exclusion":
        out["budget"] = float(out["budget"]) + 1.0
        return out
    if theory == "pair_exclusion":
        out["capacity"] = int(out["capacity"]) + 1
        return out
    if theory == "critical_path_scheduling":
        out["deadline"] = int(out["deadline"]) + 1
        return out
    if theory == "parallel_workflow_cover":
        out["workers"] = int(out["workers"]) + 1
        return out
    return None


def _relabel_macro_dag(
    spec: dict[str, Any],
    uid_map: dict[str, str],
    vertex_suffix: str,
    *,
    reverse_edges: bool = True,
) -> dict[str, Any]:
    out = copy.deepcopy(spec)
    new_edges: list[dict[str, Any]] = []
    for edge in out["edges"]:
        src_uid = _unit_id_from_slug(edge["from"])
        dst_uid = _unit_id_from_slug(edge["to"])
        src_port = _port_from_slug(edge["from"])
        dst_port = _port_from_slug(edge["to"])
        new_edge = copy.deepcopy(edge)
        new_edge["from"] = f"{uid_map[src_uid]}.{src_port}"
        new_edge["to"] = f"{uid_map[dst_uid]}.{dst_port}"
        new_edges.append(new_edge)
    if reverse_edges:
        new_edges.reverse()
    out["edges"] = new_edges
    out["unit_specs"] = {
        uid_map[uid]: _relabel_single_theory_spec(unit_spec, vertex_suffix)
        for uid, unit_spec in spec["unit_specs"].items()
    }
    if isinstance(spec.get("supergraph_unit_specs"), dict):
        out["supergraph_unit_specs"] = {
            uid_map[uid]: _relabel_single_theory_spec(unit_spec, vertex_suffix)
            for uid, unit_spec in spec["supergraph_unit_specs"].items()
        }
    return out


def _read_batch_records(batch_dir: Path, manifest: dict[str, Any]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for shard_info in manifest["shards"]:
        shard_path = batch_dir / shard_info["filename"]
        if manifest["format"] == "jsonl":
            for line in shard_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    records.append(json.loads(line))
        else:
            records.extend(json.loads(shard_path.read_text(encoding="utf-8")))
    return records


# ---------------------------------------------------------------------------
# Module-scoped fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def held_out_index() -> DedupIndex:
    return DedupIndex.from_repo_held_out(_REPO_ROOT)


@pytest.fixture(scope="module")
def seed42_batch_result(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, dict[str, Any], list[dict[str, Any]]]:
    batch_dir = tmp_path_factory.mktemp("batch_seed42")
    manifest = build_curriculum_dataset(
        seed=42,
        pairs_per_theory=2,
        pairs_per_motif=2,
        slack_range=(0, 2),
        deficit_range=(1, 2),
        levels=(0, 1, 2),
        themes=("lab_protocol", "logistics", "server_ops"),
        bridge_modes=("explicit", "latent"),
        check_nontriviality=True,
        output_dir=batch_dir,
    )
    records = _read_batch_records(batch_dir, manifest)
    return batch_dir, manifest, records


# ---------------------------------------------------------------------------
# 1. Exact & Isomorphic Dedup Negative Tests (theories/dedup.py)
# ---------------------------------------------------------------------------


def test_bipartite_vertex_cover_dedup_invariance_and_sensitivity() -> None:
    edges = [["a0", "b0"], ["a1", "b0"], ["a1", "b1"]]
    base: dict[str, Any] = {
        "theory": "bipartite_vertex_cover",
        "vertices": ["a0", "a1", "b0", "b1"],
        "edges": edges,
        "k": 2,
    }
    base_fp = fingerprint_spec(base)

    iso = _relabel_bipartite_vertex_cover(base, "_iso", flip_edges=True, reverse_edges=True)
    iso_fp = fingerprint_spec(iso)
    assert iso_fp.dedup_hash == base_fp.dedup_hash
    assert iso_fp.structure_hash == base_fp.structure_hash

    shifted = {**base, "k": 3}
    shifted_fp = fingerprint_spec(shifted)
    assert shifted_fp.structure_hash == base_fp.structure_hash
    assert shifted_fp.dedup_hash != base_fp.dedup_hash

    added_edge = {**base, "edges": [*edges, ["a0", "b1"]]}
    added_fp = fingerprint_spec(added_edge)
    assert added_fp.structure_hash != base_fp.structure_hash
    assert added_fp.dedup_hash != base_fp.dedup_hash

    removed_edge = {**base, "edges": edges[:-1]}
    removed_fp = fingerprint_spec(removed_edge)
    assert removed_fp.structure_hash != base_fp.structure_hash
    assert removed_fp.dedup_hash != base_fp.dedup_hash


def test_weighted_exclusion_dedup_invariance_and_sensitivity() -> None:
    base: dict[str, Any] = {
        "theory": "weighted_exclusion",
        "entities": ["u0", "u1", "u2"],
        "weights": {"u0": 2, "u1": 3, "u2": 4},
        "conflicts": [["u0", "u1"], ["u1", "u2"]],
        "budget": 3,
    }
    base_fp = fingerprint_spec(base)

    iso = _relabel_weighted_exclusion(
        base, "_iso", as_float=True, flip_conflicts=True, reverse_conflicts=True
    )
    iso_fp = fingerprint_spec(iso)
    assert iso_fp.dedup_hash == base_fp.dedup_hash
    assert iso_fp.structure_hash == base_fp.structure_hash

    shifted = {**base, "budget": 4}
    shifted_fp = fingerprint_spec(shifted)
    assert shifted_fp.structure_hash == base_fp.structure_hash
    assert shifted_fp.dedup_hash != base_fp.dedup_hash

    reweighted = copy.deepcopy(base)
    reweighted["weights"]["u0"] = 5
    reweighted_fp = fingerprint_spec(reweighted)
    assert reweighted_fp.structure_hash != base_fp.structure_hash
    assert reweighted_fp.dedup_hash != base_fp.dedup_hash


def test_pair_exclusion_dedup_invariance_and_sensitivity() -> None:
    base: dict[str, Any] = {
        "theory": "pair_exclusion",
        "objects": ["guide", "item_a", "item_b", "item_c", "item_d"],
        "escort": "guide",
        "start": {
            "guide": "L",
            "item_a": "L",
            "item_b": "L",
            "item_c": "L",
            "item_d": "L",
        },
        "goal": {
            "guide": "R",
            "item_a": "R",
            "item_b": "R",
            "item_c": "R",
            "item_d": "R",
        },
        "predation": [["item_a", "item_b"], ["item_b", "item_c"]],
        "capacity": 1,
    }
    base_fp = fingerprint_spec(base)

    iso = _relabel_pair_exclusion(
        base, "_renamed", flip_predation=True, reverse_predation=True
    )
    iso_fp = fingerprint_spec(iso)
    assert iso_fp.dedup_hash == base_fp.dedup_hash
    assert iso_fp.structure_hash == base_fp.structure_hash

    shifted = {**base, "capacity": 2}
    shifted_fp = fingerprint_spec(shifted)
    assert shifted_fp.structure_hash == base_fp.structure_hash
    assert shifted_fp.dedup_hash != base_fp.dedup_hash

    moved_edge = {**base, "predation": [["item_a", "item_b"], ["item_c", "item_d"]]}
    moved_fp = fingerprint_spec(moved_edge)
    assert moved_fp.structure_hash != base_fp.structure_hash
    assert moved_fp.dedup_hash != base_fp.dedup_hash


def test_critical_path_scheduling_dedup_invariance_and_sensitivity() -> None:
    base: dict[str, Any] = {
        "theory": "critical_path_scheduling",
        "entities": ["t0", "t1", "t2", "t3"],
        "durations": {"t0": 2, "t1": 3, "t2": 1, "t3": 4},
        "dependencies": [["t0", "t1"], ["t1", "t2"], ["t0", "t3"]],
        "deadline": 6,
    }
    base_fp = fingerprint_spec(base)

    iso = _relabel_critical_path_scheduling(base, "_iso", reverse_deps=True)
    iso_fp = fingerprint_spec(iso)
    assert iso_fp.dedup_hash == base_fp.dedup_hash
    assert iso_fp.structure_hash == base_fp.structure_hash

    shifted = {**base, "deadline": 7}
    shifted_fp = fingerprint_spec(shifted)
    assert shifted_fp.structure_hash == base_fp.structure_hash
    assert shifted_fp.dedup_hash != base_fp.dedup_hash

    reversed_dep = {**base, "dependencies": [["t1", "t0"], ["t1", "t2"], ["t0", "t3"]]}
    reversed_fp = fingerprint_spec(reversed_dep)
    assert reversed_fp.structure_hash != base_fp.structure_hash
    assert reversed_fp.dedup_hash != base_fp.dedup_hash

    changed_dur = copy.deepcopy(base)
    changed_dur["durations"]["t2"] = 5
    changed_dur_fp = fingerprint_spec(changed_dur)
    assert changed_dur_fp.structure_hash != base_fp.structure_hash
    assert changed_dur_fp.dedup_hash != base_fp.dedup_hash


def test_parallel_workflow_cover_dedup_invariance_and_sensitivity() -> None:
    base: dict[str, Any] = {
        "theory": "parallel_workflow_cover",
        "entities": ["w0", "w1", "w2", "w3"],
        "dependencies": [["w0", "w1"], ["w1", "w2"]],
        "workers": 2,
    }
    base_fp = fingerprint_spec(base)

    iso = _relabel_directed_dependencies(base, "_iso", reverse_deps=True)
    iso_fp = fingerprint_spec(iso)
    assert iso_fp.dedup_hash == base_fp.dedup_hash
    assert iso_fp.structure_hash == base_fp.structure_hash

    shifted = {**base, "workers": 3}
    shifted_fp = fingerprint_spec(shifted)
    assert shifted_fp.structure_hash == base_fp.structure_hash
    assert shifted_fp.dedup_hash != base_fp.dedup_hash

    reversed_dep = {**base, "dependencies": [["w0", "w1"], ["w2", "w1"]]}
    reversed_fp = fingerprint_spec(reversed_dep)
    assert reversed_fp.structure_hash != base_fp.structure_hash
    assert reversed_fp.dedup_hash != base_fp.dedup_hash


def test_step_precedence_dedup_invariance_and_sensitivity() -> None:
    base: dict[str, Any] = {
        "theory": "step_precedence",
        "entities": ["s0", "s1", "s2", "s3"],
        "dependencies": [["s0", "s1"], ["s1", "s2"]],
    }
    base_fp = fingerprint_spec(base)
    assert base_fp.dedup_hash == base_fp.structure_hash

    iso = _relabel_directed_dependencies(base, "_iso", reverse_deps=True)
    iso_fp = fingerprint_spec(iso)
    assert iso_fp.dedup_hash == base_fp.dedup_hash
    assert iso_fp.structure_hash == base_fp.structure_hash

    reversed_dep = {**base, "dependencies": [["s0", "s1"], ["s2", "s1"]]}
    reversed_fp = fingerprint_spec(reversed_dep)
    assert reversed_fp.dedup_hash != base_fp.dedup_hash
    assert reversed_fp.structure_hash != base_fp.structure_hash


def test_binary_clause_logic_dedup_invariance_and_sensitivity() -> None:
    base: dict[str, Any] = {
        "theory": "binary_clause_logic",
        "propositions": ["p0", "p1", "p2"],
        "clauses": [
            {"type": "assertion", "lit": {"var": "p0", "negated": False}},
            {
                "type": "implication",
                "ante": {"var": "p0", "negated": False},
                "cons": {"var": "p1", "negated": False},
            },
            {
                "type": "disjunction",
                "literals": [
                    {"var": "p1", "negated": True},
                    {"var": "p2", "negated": False},
                ],
            },
        ],
    }
    base_fp = fingerprint_spec(base)
    assert base_fp.dedup_hash == base_fp.structure_hash

    rewritten = {
        "theory": "binary_clause_logic",
        "propositions": ["p2_iso", "p0_iso", "p1_iso"],
        "clauses": [
            {
                "type": "disjunction",
                "literals": [
                    {"var": "p2_iso", "negated": False},
                    {"var": "p1_iso", "negated": True},
                ],
            },
            {
                "type": "disjunction",
                "literals": [
                    {"var": "p0_iso", "negated": True},
                    {"var": "p1_iso", "negated": False},
                ],
            },
            {"type": "assertion", "lit": {"var": "p0_iso", "negated": False}},
        ],
    }
    rewritten_fp = fingerprint_spec(rewritten)
    assert rewritten_fp.dedup_hash == base_fp.dedup_hash
    assert rewritten_fp.structure_hash == base_fp.structure_hash

    flipped = copy.deepcopy(base)
    flipped["clauses"][0] = {"type": "assertion", "lit": {"var": "p0", "negated": True}}
    flipped_fp = fingerprint_spec(flipped)
    assert flipped_fp.dedup_hash != base_fp.dedup_hash
    assert flipped_fp.structure_hash != base_fp.structure_hash


def test_temporal_clause_logic_dedup_invariance_and_sensitivity() -> None:
    horizon = 2
    base: dict[str, Any] = {
        "theory": "temporal_clause_logic",
        "propositions": ["q0", "q1"],
        "horizon": horizon,
        "clauses": [
            {"type": "assertion", "lit": {"var": "q0", "negated": False}},
            {
                "type": "implication",
                "ante": {"var": "q0", "negated": False},
                "cons": {"var": "q1", "negated": False},
            },
            {
                "type": "disjunction",
                "literals": [
                    {"var": "q0", "step": 0, "negated": False},
                    {"var": "q1", "step": 2, "negated": True},
                ],
            },
        ],
    }
    base_fp = fingerprint_spec(base)
    assert base_fp.dedup_hash == base_fp.structure_hash

    expanded_clauses: list[dict[str, Any]] = [
        {
            "type": "disjunction",
            "literals": [
                {"var": "q1_iso", "step": 2, "negated": True},
                {"var": "q0_iso", "step": 0, "negated": False},
            ],
        }
    ]
    for step in range(horizon + 1):
        expanded_clauses.append(
            {"type": "assertion", "lit": {"var": "q0_iso", "step": step, "negated": False}}
        )
        expanded_clauses.append(
            {
                "type": "implication",
                "ante": {"var": "q0_iso", "step": step, "negated": False},
                "cons": {"var": "q1_iso", "step": step, "negated": False},
            }
        )
    expanded = {
        "theory": "temporal_clause_logic",
        "propositions": ["q1_iso", "q0_iso"],
        "horizon": horizon,
        "clauses": expanded_clauses,
    }
    expanded_fp = fingerprint_spec(expanded)
    assert expanded_fp.dedup_hash == base_fp.dedup_hash
    assert expanded_fp.structure_hash == base_fp.structure_hash

    shifted_step = copy.deepcopy(base)
    shifted_step["clauses"][2]["literals"][1]["step"] = 1
    shifted_fp = fingerprint_spec(shifted_step)
    assert shifted_fp.dedup_hash != base_fp.dedup_hash
    assert shifted_fp.structure_hash != base_fp.structure_hash


def test_macro_dag_dedup_invariance_and_sensitivity() -> None:
    linear_spec = json.loads(
        (_MACRO_DAG_DIR / "linear_t11_t12b_sat.json").read_text(encoding="utf-8")
    )
    linear_fp = fingerprint_spec(linear_spec)

    relabelled_linear = _relabel_macro_dag(
        linear_spec,
        {"u1:T1.1": "u10:T1.1", "u2:T1.2b": "u20:T1.2b"},
        "_iso",
    )
    relabelled_linear_fp = fingerprint_spec(relabelled_linear)
    assert relabelled_linear_fp.dedup_hash == linear_fp.dedup_hash
    assert relabelled_linear_fp.structure_hash == linear_fp.structure_hash

    scale_changed = copy.deepcopy(linear_spec)
    scale_changed["edges"][0]["scale"] = 2
    scale_fp = fingerprint_spec(scale_changed)
    assert scale_fp.dedup_hash != linear_fp.dedup_hash
    assert scale_fp.structure_hash != linear_fp.structure_hash

    offset_changed = copy.deepcopy(linear_spec)
    offset_changed["edges"][0]["offset"] = 1
    offset_fp = fingerprint_spec(offset_changed)
    assert offset_fp.dedup_hash != linear_fp.dedup_hash
    assert offset_fp.structure_hash != linear_fp.structure_hash

    fan_in_spec = json.loads(
        (_MACRO_DAG_DIR / "fan_in_t11_t21_t22a_sat.json").read_text(encoding="utf-8")
    )
    fan_in_fp = fingerprint_spec(fan_in_spec)

    relabelled_fan_in = _relabel_macro_dag(
        fan_in_spec,
        {"u1:T1.1": "u10:T1.1", "u2:T2.1": "u20:T2.1", "u3:T2.2a": "u30:T2.2a"},
        "_iso",
        reverse_edges=True,
    )
    relabelled_fan_in_fp = fingerprint_spec(relabelled_fan_in)
    assert relabelled_fan_in_fp.dedup_hash == fan_in_fp.dedup_hash
    assert relabelled_fan_in_fp.structure_hash == fan_in_fp.structure_hash

    supergraph_changed = copy.deepcopy(fan_in_spec)
    supergraph_changed["supergraph_unit_specs"]["u3:T2.2a"]["durations"]["v0"] += 5
    supergraph_fp = fingerprint_spec(supergraph_changed)
    assert supergraph_fp.dedup_hash != fan_in_fp.dedup_hash
    assert supergraph_fp.structure_hash != fan_in_fp.structure_hash


def test_held_out_index_rejects_catalogs_macro_dags_and_bound_shifts(
    held_out_index: DedupIndex,
) -> None:
    assert held_out_index.held_out_count > 0
    assert not any(
        "annotated_n" in source for source in held_out_index.held_out_sources.values()
    )

    n4_entries = json.loads(
        (_CATALOGS_DIR / "pair_exclusion" / "annotated_n4.json").read_text(encoding="utf-8")
    )
    n4_first = n4_entries[0]
    n4_spec = {
        "theory": "pair_exclusion",
        "objects": n4_first["objects"],
        "escort": "E",
        "start": {obj: "L" for obj in n4_first["objects"]},
        "goal": {obj: "R" for obj in n4_first["objects"]},
        "predation": n4_first["predation"],
        "capacity": n4_first["capacity"],
    }
    assert held_out_index.is_held_out(n4_spec, check_structure=True) is False

    for catalog_path in sorted(_CATALOGS_DIR.glob("*/canonical.json")):
        theory_name = catalog_path.parent.name
        entries = json.loads(catalog_path.read_text(encoding="utf-8"))
        for entry in entries:
            spec = entry if "theory" in entry else {**entry, "theory": theory_name}
            assert held_out_index.is_held_out(spec, check_structure=True) is True
            iso_spec = _relabel_single_theory_spec(spec, "_iso")
            assert held_out_index.is_held_out(iso_spec, check_structure=True) is True
            shifted_spec = _shift_scalar_bound(spec)
            if shifted_spec is not None:
                assert held_out_index.is_held_out(shifted_spec, check_structure=True) is True

            twin = entry.get("unsat_twin")
            if isinstance(twin, dict):
                twin_spec = twin if "theory" in twin else {**twin, "theory": theory_name}
                assert held_out_index.is_held_out(twin_spec, check_structure=True) is True
                iso_twin = _relabel_single_theory_spec(twin_spec, "_iso")
                assert held_out_index.is_held_out(iso_twin, check_structure=True) is True

    for spec_path in sorted(_SPECS_PAIR_EXCLUSION_DIR.glob("*.json")):
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        assert held_out_index.is_held_out(spec, check_structure=True) is True
        iso_spec = _relabel_single_theory_spec(spec, "_iso")
        assert held_out_index.is_held_out(iso_spec, check_structure=True) is True
        shifted_spec = _shift_scalar_bound(spec)
        assert shifted_spec is not None
        assert held_out_index.is_held_out(shifted_spec, check_structure=True) is True

    macro_paths = sorted(_MACRO_DAG_DIR.glob("*.json"))
    assert len(macro_paths) > 0
    for macro_path in macro_paths:
        macro_spec = json.loads(macro_path.read_text(encoding="utf-8"))
        assert held_out_index.is_held_out(macro_spec, check_structure=True) is True

    sample_macro = json.loads(
        (_MACRO_DAG_DIR / "linear_t11_t12b_sat.json").read_text(encoding="utf-8")
    )
    iso_macro = _relabel_macro_dag(
        sample_macro,
        {"u1:T1.1": "u10:T1.1", "u2:T1.2b": "u20:T1.2b"},
        "_iso",
    )
    assert held_out_index.is_held_out(iso_macro, check_structure=True) is True


def test_dedup_index_intra_batch_and_register_pair_atomicity() -> None:
    index = DedupIndex.from_repo_held_out(_REPO_ROOT)
    assert index.seen_count == 0

    novel_sat = {
        "theory": "bipartite_vertex_cover",
        "vertices": ["nv0", "nv1", "nv2", "nv3", "nv4", "nv5", "nv6"],
        "edges": [["nv0", "nv1"], ["nv1", "nv2"], ["nv2", "nv3"], ["nv3", "nv4"], ["nv4", "nv5"], ["nv5", "nv6"]],
        "k": 3,
    }
    novel_unsat = {**novel_sat, "k": 2}
    assert index.is_held_out(novel_sat, check_structure=True) is False
    assert index.is_held_out(novel_unsat, check_structure=True) is False

    accepted, _ = index.register(novel_sat)
    assert accepted is True
    assert index.seen_count == 1

    dup_exact, _ = index.register(copy.deepcopy(novel_sat))
    assert dup_exact is False
    assert index.seen_count == 1

    dup_iso, _ = index.register(_relabel_bipartite_vertex_cover(novel_sat, "_dup"))
    assert dup_iso is False
    assert index.seen_count == 1

    catalog_entry = json.loads(
        (_CATALOGS_DIR / "bipartite_vertex_cover" / "canonical.json").read_text(encoding="utf-8")
    )[0]
    held_out_spec = {**catalog_entry, "theory": "bipartite_vertex_cover"}

    pair_index = DedupIndex.from_repo_held_out(_REPO_ROOT)
    assert pair_index.seen_count == 0

    ok_left, _, _ = pair_index.register_pair(held_out_spec, novel_unsat)
    assert ok_left is False
    assert pair_index.seen_count == 0

    ok_right, _, _ = pair_index.register_pair(novel_sat, held_out_spec)
    assert ok_right is False
    assert pair_index.seen_count == 0

    iso_sat = _relabel_bipartite_vertex_cover(novel_sat, "_same")
    ok_equal, _, _ = pair_index.register_pair(novel_sat, iso_sat)
    assert ok_equal is False
    assert pair_index.seen_count == 0

    ok_valid, _, _ = pair_index.register_pair(novel_sat, novel_unsat)
    assert ok_valid is True
    assert pair_index.seen_count == 2


# ---------------------------------------------------------------------------
# 2. Seeded Reproducibility
# ---------------------------------------------------------------------------


def test_seeded_reproducibility(tmp_path: Path) -> None:
    run_a = tmp_path / "run_a"
    run_b = tmp_path / "run_b"
    run_c = tmp_path / "run_c"

    manifest_a = build_curriculum_dataset(
        seed=77,
        pairs_per_theory=1,
        pairs_per_motif=1,
        output_dir=run_a,
    )
    manifest_b = build_curriculum_dataset(
        seed=77,
        pairs_per_theory=1,
        pairs_per_motif=1,
        output_dir=run_b,
    )
    manifest_c = build_curriculum_dataset(
        seed=88,
        pairs_per_theory=1,
        pairs_per_motif=1,
        output_dir=run_c,
    )

    files_a = sorted(p.name for p in run_a.iterdir())
    files_b = sorted(p.name for p in run_b.iterdir())
    assert files_a == files_b
    for name in files_a:
        assert (run_a / name).read_bytes() == (run_b / name).read_bytes()

    hashes_a = [r["dedup_hash"] for r in _read_batch_records(run_a, manifest_a)]
    hashes_b = [r["dedup_hash"] for r in _read_batch_records(run_b, manifest_b)]
    hashes_c = [r["dedup_hash"] for r in _read_batch_records(run_c, manifest_c)]
    assert hashes_a == hashes_b
    assert hashes_c != hashes_a


# ---------------------------------------------------------------------------
# 3. Full Stratification, Zero Train/Eval Leakage, Metadata, & L0-L2 Prose
# ---------------------------------------------------------------------------


def _assert_single_theory_metadata(record: dict[str, Any]) -> None:
    meta = record["curriculum_metadata"]
    is_scalar = record["theory"] in SCALAR_THEORIES
    assert meta["has_scalar_bound"] is is_scalar
    assert meta["motif"] is None
    assert meta["skeleton"] is None
    assert meta["sink_slack"] is None
    assert meta["sink_deficit"] is None
    if is_scalar:
        assert meta["slack"] in (0, 1, 2)
        assert meta["deficit"] in (1, 2)
    else:
        assert meta["slack"] is None
        assert meta["deficit"] is None


def _assert_macro_dag_metadata_and_prose(record: dict[str, Any]) -> None:
    meta = record["curriculum_metadata"]
    assert meta["has_scalar_bound"] is True
    assert meta["slack"] is None
    assert meta["deficit"] is None
    assert isinstance(meta["skeleton"], str) and meta["skeleton"].endswith(".json")
    assert isinstance(meta["sink_slack"], dict) and len(meta["sink_slack"]) >= 1
    assert isinstance(meta["sink_deficit"], dict) and len(meta["sink_deficit"]) >= 1
    assert record["bridge_mode"] in ("explicit", "latent")

    alt_prose = render_macro_dag(
        record["spec"],
        _LEVEL_PRESETS[record["level"]],
        theme=record["theme"],
        hide_bridge_values=(record["bridge_mode"] != "latent"),
    )
    assert record["prose"] != alt_prose


def test_full_stratification_zero_leakage_metadata_and_prose(
    seed42_batch_result: tuple[Path, dict[str, Any], list[dict[str, Any]]],
    held_out_index: DedupIndex,
) -> None:
    _, manifest, records = seed42_batch_result
    assert len(records) == 72
    assert manifest["total_records"] == 72
    assert manifest["total_pairs"] == 36
    assert manifest["sat_records"] == 36
    assert manifest["unsat_records"] == 36

    single_counts: dict[str, dict[bool, int]] = {
        theory: {True: 0, False: 0} for theory in (*SCALAR_THEORIES, *STRUCTURAL_THEORIES)
    }
    motif_counts: dict[str, dict[bool, int]] = {
        motif: {True: 0, False: 0} for motif in MACRO_DAG_MOTIFS
    }

    assert len({r["dedup_hash"] for r in records}) == len(records)

    levels_seen: set[int] = set()
    themes_seen: set[str] = set()
    bridge_modes_seen: set[str] = set()

    for record in records:
        assert record["dedup_hash"] not in held_out_index.held_out_dedup_hashes
        assert record["structure_hash"] not in held_out_index.held_out_structure_hashes
        assert record["exact_hash"] not in held_out_index.held_out_exact_hashes
        assert not held_out_index.is_held_out(record["spec"], check_structure=True)

        assert isinstance(record["prose"], str) and record["prose"].strip()
        assert record["prose"].isascii()

        meta = record["curriculum_metadata"]
        assert meta["mode"] == "training"
        assert meta["seed"] == 42
        assert isinstance(meta["sub_seed"], int)
        assert meta["check_nontriviality"] is True
        assert meta["level"] == record["level"]
        assert meta["theme"] == record["theme"]
        assert meta["bridge_mode"] == record["bridge_mode"]
        assert meta["motif"] == record["motif"]

        levels_seen.add(record["level"])
        if record["theme"] is not None:
            themes_seen.add(record["theme"])

        if record["kind"] == "single_theory":
            single_counts[record["theory"]][record["sat"]] += 1
            _assert_single_theory_metadata(record)
        else:
            assert record["kind"] == "macro_dag"
            assert record["theory"] == "macro_dag"
            motif_counts[record["motif"]][record["sat"]] += 1
            bridge_modes_seen.add(record["bridge_mode"])
            _assert_macro_dag_metadata_and_prose(record)

    for theory, counts in single_counts.items():
        assert counts == {True: 2, False: 2}, f"Unexpected counts for {theory}: {counts}"
    for motif, counts in motif_counts.items():
        assert counts == {True: 2, False: 2}, f"Unexpected counts for {motif}: {counts}"

    assert levels_seen == {0, 1, 2}
    assert themes_seen == {"lab_protocol", "logistics", "server_ops"}
    assert bridge_modes_seen == {"explicit", "latent"}


def test_json_output_format_sharding(tmp_path: Path) -> None:
    json_out = tmp_path / "json_shards"
    manifest = build_curriculum_dataset(
        seed=99,
        pairs_per_theory=1,
        pairs_per_motif=0,
        theories=("bipartite_vertex_cover", "step_precedence", "weighted_exclusion"),
        output_dir=json_out,
        shard_size=5,
        output_format="json",
    )
    assert manifest["format"] == "json"
    assert manifest["total_records"] == 6
    assert [s["filename"] for s in manifest["shards"]] == [
        "shard_0000.json",
        "shard_0001.json",
    ]
    assert [s["count"] for s in manifest["shards"]] == [5, 1]

    for shard_info in manifest["shards"]:
        shard_path = json_out / shard_info["filename"]
        assert shard_path.is_file()
        raw_bytes = shard_path.read_bytes()
        assert hashlib.sha256(raw_bytes).hexdigest() == shard_info["sha256"]
        parsed = json.loads(raw_bytes.decode("utf-8"))
        assert isinstance(parsed, list)
        assert len(parsed) == shard_info["count"]


# ---------------------------------------------------------------------------
# 4. End-to-End tools/verify_puzzle.py --check-nontriviality --allow-unpaired
# ---------------------------------------------------------------------------


def test_end_to_end_verify_puzzle_nontriviality(
    seed42_batch_result: tuple[Path, dict[str, Any], list[dict[str, Any]]],
    tmp_path: Path,
) -> None:
    _, _, records = seed42_batch_result
    verify_dir = tmp_path / "verify_specs"
    verify_dir.mkdir(parents=True, exist_ok=True)

    sampled_paths: list[str] = []
    seen_slots: set[tuple[str, str, str | None, bool]] = set()
    for record in records:
        slot = (record["kind"], record["theory"], record["motif"], record["sat"])
        if slot in seen_slots:
            continue
        seen_slots.add(slot)
        spec_path = verify_dir / f"{record['record_id']}.json"
        spec_path.write_text(json.dumps(record["spec"], indent=2), encoding="utf-8")
        sampled_paths.append(str(spec_path))

    assert len(sampled_paths) == 36
    proc = subprocess.run(
        [
            sys.executable,
            str(_REPO_ROOT / "tools" / "verify_puzzle.py"),
            "--check-nontriviality",
            "--allow-unpaired",
            *sampled_paths,
        ],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"verify_puzzle failed:\n{proc.stdout}\n{proc.stderr}"
    assert "All PASS." in proc.stdout


# ---------------------------------------------------------------------------
# 5. CLI Subcommand Smoke Test (python -m cspgen build-training-batch)
# ---------------------------------------------------------------------------


def test_cli_build_training_batch_smoke(tmp_path: Path) -> None:
    cli_out = tmp_path / "cli_out"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "cspgen",
            "build-training-batch",
            "--pairs-per-theory",
            "1",
            "--pairs-per-motif",
            "1",
            "--theories",
            "bipartite_vertex_cover,step_precedence",
            "--motifs",
            "linear",
            "--seed",
            "123",
            "--output-dir",
            str(cli_out),
        ],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"CLI failed:\n{proc.stdout}\n{proc.stderr}"

    manifest_path = cli_out / "manifest.json"
    shard_path = cli_out / "shard_0000.jsonl"
    assert manifest_path.is_file()
    assert shard_path.is_file()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = [
        json.loads(line)
        for line in shard_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(records) == 6
    assert manifest["total_records"] == 6
    assert manifest["total_pairs"] == 3
    assert sum(1 for r in records if r["sat"] is True) == 3
    assert sum(1 for r in records if r["sat"] is False) == 3


def test_canonicalize_idempotent_and_macro_dag_none_edge_fields() -> None:
    sample_specs: list[dict[str, Any]] = [
        {
            "theory": "weighted_exclusion",
            "entities": ["a", "b", "c"],
            "weights": {"a": 1, "b": 2.5, "c": 3},
            "conflicts": [["a", "b"]],
            "budget": 1.0,
        },
        {
            "theory": "binary_clause_logic",
            "propositions": ["p0", "p1"],
            "clauses": [
                {
                    "type": "implication",
                    "ante": {"var": "p0", "negated": False},
                    "cons": {"var": "p1", "negated": True},
                }
            ],
        },
        {
            "theory": "temporal_clause_logic",
            "propositions": ["p0", "p1"],
            "horizon": 1,
            "clauses": [{"type": "assertion", "lit": {"var": "p0", "negated": False}}],
        },
        json.loads(
            (_MACRO_DAG_DIR / "linear_t11_t12b_sat.json").read_text(encoding="utf-8")
        ),
    ]
    for spec in sample_specs:
        once = canonicalize_spec(spec)
        twice = canonicalize_spec(once)
        assert twice == once
        assert fingerprint_spec(once) == fingerprint_spec(spec)

    dag_base = json.loads(
        (_MACRO_DAG_DIR / "linear_t11_t12b_sat.json").read_text(encoding="utf-8")
    )
    dag_omitted = copy.deepcopy(dag_base)
    dag_omitted["edges"][0].pop("causal_primitive", None)
    dag_omitted["edges"][0].pop("from_record_key", None)
    dag_with_none = copy.deepcopy(dag_omitted)
    dag_with_none["edges"][0]["causal_primitive"] = None
    dag_with_none["edges"][0]["from_record_key"] = None
    assert fingerprint_spec(dag_with_none) == fingerprint_spec(dag_omitted)


# ---------------------------------------------------------------------------
# 6. Issue #58 Dedup Enrichment, Exact Isomorphism & Duplicate Entity Tests
# ---------------------------------------------------------------------------


def _graph_to_theory_spec(
    theory: str,
    nodes: list[str],
    edges: list[tuple[str, str]],
) -> dict[str, Any]:
    if theory == "bipartite_vertex_cover":
        return {
            "theory": theory,
            "vertices": list(nodes),
            "edges": [[u, v] for u, v in edges],
            "k": 2,
        }
    if theory == "weighted_exclusion":
        return {
            "theory": theory,
            "entities": list(nodes),
            "weights": {u: 1 for u in nodes},
            "conflicts": [[u, v] for u, v in edges],
            "budget": 2.0,
        }
    if theory == "pair_exclusion":
        all_objects = ["escort", *nodes]
        return {
            "theory": theory,
            "objects": all_objects,
            "escort": "escort",
            "start": {obj: "L" for obj in all_objects},
            "goal": {obj: "R" for obj in all_objects},
            "predation": [[u, v] for u, v in edges],
            "capacity": 2,
        }
    if theory == "critical_path_scheduling":
        return {
            "theory": theory,
            "entities": list(nodes),
            "durations": {u: 1 for u in nodes},
            "dependencies": [[u, v] for u, v in edges],
            "deadline": 3,
        }
    if theory == "parallel_workflow_cover":
        return {
            "theory": theory,
            "entities": list(nodes),
            "dependencies": [[u, v] for u, v in edges],
            "workers": 2,
        }
    if theory == "step_precedence":
        return {
            "theory": theory,
            "entities": list(nodes),
            "dependencies": [[u, v] for u, v in edges],
        }
    raise ValueError(f"Unsupported graph theory: {theory!r}")


def _cycle_six_and_two_triangles() -> tuple[list[str], list[tuple[str, str]], list[tuple[str, str]]]:
    nodes = [f"v{i}" for i in range(6)]
    cycle_six = [
        ("v0", "v1"),
        ("v1", "v2"),
        ("v2", "v3"),
        ("v3", "v4"),
        ("v4", "v5"),
        ("v5", "v0"),
    ]
    two_triangles = [
        ("v0", "v1"),
        ("v1", "v2"),
        ("v2", "v0"),
        ("v3", "v4"),
        ("v4", "v5"),
        ("v5", "v3"),
    ]
    return nodes, cycle_six, two_triangles


def _cube_and_wagner_edges() -> tuple[list[str], list[tuple[str, str]], list[tuple[str, str]]]:
    nodes = [f"n{i}" for i in range(8)]
    cube_edges: list[tuple[str, str]] = []
    for i in range(8):
        for bit in (1, 2, 4):
            j = i ^ bit
            if i < j:
                cube_edges.append((f"n{i}", f"n{j}"))
    wagner_edges = [(f"n{i}", f"n{(i + 1) % 8}") for i in range(8)]
    wagner_edges.extend((f"n{i}", f"n{i + 4}") for i in range(4))
    return nodes, cube_edges, wagner_edges


def _rook_and_shrikhande_edges() -> tuple[list[str], list[tuple[str, str]], list[tuple[str, str]]]:
    nodes = [f"p_{r}_{c}" for r in range(4) for c in range(4)]
    rook_set: set[tuple[str, str]] = set()
    shrikhande_set: set[tuple[str, str]] = set()
    shrikhande_gens = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1))
    for r in range(4):
        for c in range(4):
            src = f"p_{r}_{c}"
            for k in range(4):
                if k != c:
                    dst = f"p_{r}_{k}"
                    rook_set.add((src, dst) if src < dst else (dst, src))
                if k != r:
                    dst = f"p_{k}_{c}"
                    rook_set.add((src, dst) if src < dst else (dst, src))
            for dr, dc in shrikhande_gens:
                dst = f"p_{(r + dr) % 4}_{(c + dc) % 4}"
                shrikhande_set.add((src, dst) if src < dst else (dst, src))
    return nodes, sorted(rook_set), sorted(shrikhande_set)


@pytest.mark.parametrize(
    "theory",
    [
        "bipartite_vertex_cover",
        "weighted_exclusion",
        "pair_exclusion",
        "step_precedence",
        "parallel_workflow_cover",
        "critical_path_scheduling",
    ],
)
def test_dedup_distinguishes_cycle_six_and_two_triangles(theory: str) -> None:
    nodes, cycle_six, two_triangles = _cycle_six_and_two_triangles()
    spec_cycle = _graph_to_theory_spec(theory, nodes, cycle_six)
    spec_tris = _graph_to_theory_spec(theory, nodes, two_triangles)

    fp_cycle = fingerprint_spec(spec_cycle)
    fp_tris = fingerprint_spec(spec_tris)
    assert fp_cycle.structure_hash != fp_tris.structure_hash
    assert fp_cycle.dedup_hash != fp_tris.dedup_hash
    assert specs_are_isomorphic(spec_cycle, spec_tris, check_bound=False) is False

    iso_cycle = _relabel_single_theory_spec(spec_cycle, "_relab")
    assert fingerprint_spec(iso_cycle).dedup_hash == fp_cycle.dedup_hash
    assert specs_are_isomorphic(spec_cycle, iso_cycle, check_bound=True) is True

    index = DedupIndex()
    accepted_first, _ = index.register(spec_cycle)
    assert accepted_first is True
    assert index.is_duplicate(spec_tris, check_held_out_structure=False) is False
    accepted_second, _ = index.register(spec_tris)
    assert accepted_second is True
    assert index.seen_count == 2


@pytest.mark.parametrize(
    "theory",
    [
        "bipartite_vertex_cover",
        "weighted_exclusion",
        "pair_exclusion",
    ],
)
def test_dedup_distinguishes_cube_and_wagner_graphs(theory: str) -> None:
    nodes, cube_edges, wagner_edges = _cube_and_wagner_edges()
    spec_cube = _graph_to_theory_spec(theory, nodes, cube_edges)
    spec_wagner = _graph_to_theory_spec(theory, nodes, wagner_edges)

    fp_cube = fingerprint_spec(spec_cube)
    fp_wagner = fingerprint_spec(spec_wagner)
    assert fp_cube.structure_hash != fp_wagner.structure_hash
    assert fp_cube.dedup_hash != fp_wagner.dedup_hash
    assert specs_are_isomorphic(spec_cube, spec_wagner, check_bound=False) is False

    index = DedupIndex()
    assert index.register(spec_cube)[0] is True
    assert index.register(spec_wagner)[0] is True


def test_dedup_distinguishes_rook_and_shrikhande_strongly_regular_graphs() -> None:
    nodes, rook_edges, shrikhande_edges = _rook_and_shrikhande_edges()
    spec_rook = _graph_to_theory_spec("bipartite_vertex_cover", nodes, rook_edges)
    spec_shrikhande = _graph_to_theory_spec(
        "bipartite_vertex_cover", nodes, shrikhande_edges
    )

    fp_rook = fingerprint_spec(spec_rook)
    fp_shrikhande = fingerprint_spec(spec_shrikhande)
    assert fp_rook.structure_hash != fp_shrikhande.structure_hash
    assert fp_rook.dedup_hash != fp_shrikhande.dedup_hash
    assert specs_are_isomorphic(spec_rook, spec_shrikhande, check_bound=False) is False

    iso_rook = _relabel_bipartite_vertex_cover(spec_rook, "_r")
    iso_shrikhande = _relabel_bipartite_vertex_cover(spec_shrikhande, "_s")
    assert fingerprint_spec(iso_rook).dedup_hash == fp_rook.dedup_hash
    assert fingerprint_spec(iso_shrikhande).dedup_hash == fp_shrikhande.dedup_hash

    index = DedupIndex()
    assert index.register(spec_rook)[0] is True
    assert index.register(spec_shrikhande)[0] is True
    assert index.seen_count == 2


def test_dedup_index_forced_hash_bucket_collision_uses_exact_isomorphism(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    nodes, cycle_six, two_triangles = _cycle_six_and_two_triangles()
    spec_cycle = _graph_to_theory_spec("bipartite_vertex_cover", nodes, cycle_six)
    spec_tris = _graph_to_theory_spec("bipartite_vertex_cover", nodes, two_triangles)
    spec_cycle_iso = _relabel_bipartite_vertex_cover(spec_cycle, "_iso")
    spec_cycle_shifted = {**spec_cycle, "k": 3}
    spec_tris_shifted = {**spec_tris, "k": 3}

    monkeypatch.setattr(dedup_module, "_sha256_json", lambda _payload: "a" * 64)

    # register() accepts non-isomorphic collider, rejects isomorphic relabeling.
    seen_index = DedupIndex()
    assert seen_index.register(spec_cycle)[0] is True
    assert seen_index.register(spec_tris)[0] is True
    assert seen_index.seen_count == 2
    assert seen_index.register(spec_cycle_iso)[0] is False
    assert seen_index.seen_count == 2

    # is_held_out() / find_held_out_matches() disambiguate colliding buckets.
    held_index = DedupIndex()
    held_index.add_held_out(spec_cycle, source="held_cycle")
    assert held_index.is_held_out(spec_tris, check_structure=True) is False
    assert held_index.is_held_out(spec_tris, check_structure=False) is False
    assert held_index.find_held_out_matches(spec_tris, check_structure=True) == ([], [])

    assert held_index.is_held_out(spec_cycle_iso, check_structure=False) is True
    matched_iso, sources_iso = held_index.find_held_out_matches(
        spec_cycle_iso, check_structure=True
    )
    assert "dedup_hash" in matched_iso
    assert sources_iso == ["held_cycle"]

    assert held_index.is_held_out(spec_cycle_shifted, check_structure=False) is False
    assert held_index.is_held_out(spec_cycle_shifted, check_structure=True) is True
    matched_shift, sources_shift = held_index.find_held_out_matches(
        spec_cycle_shifted, check_structure=True
    )
    assert "structure_hash" in matched_shift
    assert "dedup_hash" not in matched_shift
    assert sources_shift == ["held_cycle"]

    # Held-out bucket containing two colliding non-isomorphic specs returns exact source.
    held_index.add_held_out(spec_tris, source="held_tris")
    assert held_index.held_out_count == 2
    _, tris_sources = held_index.find_held_out_matches(spec_tris, check_structure=True)
    assert tris_sources == ["held_tris"]

    # register_pair() accepts non-isomorphic pair despite identical hashes, rejects isomorphic pair.
    pair_index = DedupIndex()
    assert pair_index.register_pair(spec_cycle, spec_tris)[0] is True
    assert pair_index.seen_count == 2
    assert pair_index.register_pair(spec_cycle_shifted, spec_tris_shifted)[0] is True
    assert pair_index.seen_count == 4
    assert pair_index.register_pair(spec_cycle_iso, {**spec_cycle, "k": 2})[0] is False
    assert pair_index.seen_count == 4


def test_dedup_macro_dag_bucket_hit_exact_isomorphism(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    nodes, cycle_six, two_triangles = _cycle_six_and_two_triangles()
    unit_cycle = _graph_to_theory_spec("bipartite_vertex_cover", nodes, cycle_six)
    unit_tris = _graph_to_theory_spec("bipartite_vertex_cover", nodes, two_triangles)
    sink_base = {
        "theory": "parallel_workflow_cover",
        "entities": ["t0", "t1", "t2"],
        "dependencies": [["t0", "t1"]],
        "workers": 2,
    }
    base_edges = [
        {
            "from": "u1:T1.1.out",
            "to": "u2:T2.2b.in",
            "scale": 1,
            "offset": 0,
            "causal_primitive": "limit_transfer",
            "from_record_key": "k",
        },
        {
            "from": "u1:T1.1.out",
            "to": "u2:T2.2b.in",
            "scale": 2,
            "offset": 1,
            "causal_primitive": "scaled_transfer",
            "from_record_key": "k",
        },
    ]
    dag_cycle: dict[str, Any] = {
        "format": "macro_dag",
        "unit_specs": {"u1:T1.1": unit_cycle, "u2:T2.2b": sink_base},
        "edges": base_edges,
    }
    dag_tris = {
        "format": "macro_dag",
        "unit_specs": {"u1:T1.1": unit_tris, "u2:T2.2b": sink_base},
        "edges": copy.deepcopy(base_edges),
    }
    dag_rewired = copy.deepcopy(dag_cycle)
    dag_rewired["edges"][1]["offset"] = 3
    dag_cycle_iso = _relabel_macro_dag(
        dag_cycle,
        {"u1:T1.1": "alpha:T1.1", "u2:T2.2b": "beta:T2.2b"},
        "_m",
    )

    assert specs_are_isomorphic(dag_cycle, dag_cycle_iso, check_bound=True) is True
    assert specs_are_isomorphic(dag_cycle, dag_tris, check_bound=False) is False
    assert specs_are_isomorphic(dag_cycle, dag_rewired, check_bound=False) is False

    monkeypatch.setattr(dedup_module, "_sha256_json", lambda _payload: "b" * 64)
    index = DedupIndex()
    assert index.register(dag_cycle)[0] is True
    assert index.register(dag_tris)[0] is True
    assert index.register(dag_rewired)[0] is True
    assert index.seen_count == 3
    assert index.register(dag_cycle_iso)[0] is False
    assert index.seen_count == 3


def test_dedup_canonicalizes_duplicate_entities_across_all_theories_and_macro_dag() -> None:
    clean_specs: list[tuple[str, dict[str, Any]]] = [
        (
            "vertices",
            {
                "theory": "bipartite_vertex_cover",
                "vertices": ["a", "b", "c"],
                "edges": [["a", "b"]],
                "k": 1,
            },
        ),
        (
            "entities",
            {
                "theory": "weighted_exclusion",
                "entities": ["a", "b", "c"],
                "weights": {"a": 1, "b": 2, "c": 3},
                "conflicts": [["a", "b"]],
                "budget": 1.0,
            },
        ),
        (
            "objects",
            {
                "theory": "pair_exclusion",
                "objects": ["guide", "a", "b"],
                "escort": "guide",
                "start": {"guide": "L", "a": "L", "b": "L"},
                "goal": {"guide": "R", "a": "R", "b": "R"},
                "predation": [["a", "b"]],
                "capacity": 1,
            },
        ),
        (
            "entities",
            {
                "theory": "critical_path_scheduling",
                "entities": ["t0", "t1"],
                "durations": {"t0": 2, "t1": 3},
                "dependencies": [["t0", "t1"]],
                "deadline": 5,
            },
        ),
        (
            "entities",
            {
                "theory": "parallel_workflow_cover",
                "entities": ["w0", "w1"],
                "dependencies": [["w0", "w1"]],
                "workers": 1,
            },
        ),
        (
            "entities",
            {
                "theory": "step_precedence",
                "entities": ["s0", "s1"],
                "dependencies": [["s0", "s1"]],
            },
        ),
        (
            "propositions",
            {
                "theory": "binary_clause_logic",
                "propositions": ["p0", "p1"],
                "clauses": [{"type": "assertion", "lit": {"var": "p0", "negated": False}}],
            },
        ),
        (
            "propositions",
            {
                "theory": "temporal_clause_logic",
                "propositions": ["q0", "q1"],
                "horizon": 1,
                "clauses": [{"type": "assertion", "lit": {"var": "q0", "negated": False}}],
            },
        ),
    ]
    for list_key, clean in clean_specs:
        dup = copy.deepcopy(clean)
        dup[list_key] = [*dup[list_key], dup[list_key][0], dup[list_key][-1]]
        assert canonicalize_spec(dup) == canonicalize_spec(clean)
        assert fingerprint_spec(dup) == fingerprint_spec(clean)
        index = DedupIndex()
        index.add_held_out(clean, source=f"held_{clean['theory']}")
        assert index.is_held_out(dup, check_structure=True) is True

    dag_clean: dict[str, Any] = {
        "format": "macro_dag",
        "unit_specs": {
            "u1:T1.1": clean_specs[0][1],
            "u2:T2.1": clean_specs[5][1],
        },
        "edges": [
            {
                "from": "u1:T1.1.out",
                "to": "u2:T2.1.in",
                "scale": 1,
                "offset": 0,
                "causal_primitive": "link",
                "from_record_key": "",
            }
        ],
    }
    dag_dup = copy.deepcopy(dag_clean)
    dag_dup["unit_specs"]["u1:T1.1"]["vertices"].append("a")
    dag_dup["unit_specs"]["u2:T2.1"]["entities"].append("s0")
    assert canonicalize_spec(dag_dup) == canonicalize_spec(dag_clean)
    assert fingerprint_spec(dag_dup) == fingerprint_spec(dag_clean)
    dag_index = DedupIndex()
    dag_index.add_held_out(dag_clean, source="held_dag")
    assert dag_index.is_held_out(dag_dup, check_structure=True) is True


def test_finding6_orphan_supergraph_unit_specs_rejected() -> None:
    unit_a: dict[str, Any] = {
        "theory": "bipartite_vertex_cover",
        "vertices": ["a", "b"],
        "edges": [["a", "b"]],
        "k": 1,
    }
    dag_orphan: dict[str, Any] = {
        "format": "macro_dag",
        "unit_specs": {"u1:T1.1": unit_a},
        "edges": [],
        "supergraph_unit_specs": {"orphan:T1.1": copy.deepcopy(unit_a)},
    }
    with pytest.raises(ValueError, match="not in unit_specs"):
        canonicalize_spec(dag_orphan)
    with pytest.raises(ValueError, match="not in unit_specs"):
        fingerprint_spec(dag_orphan)

    dag_bad_type: dict[str, Any] = {
        "format": "macro_dag",
        "unit_specs": {"u1:T1.1": unit_a},
        "edges": [],
        "supergraph_unit_specs": ["not_a_dict"],
    }
    with pytest.raises(ValueError, match="supergraph_unit_specs must be a dict"):
        canonicalize_spec(dag_bad_type)


def test_finding8_strict_ints_mixed_types_delimiters_endpoints_and_provenance() -> None:
    # 1. _canon_int rejects bool, float, str across scalar/duration/edge/step fields
    for bad_val in (True, 1.0, "1", None):
        with pytest.raises(ValueError):
            canonicalize_spec(
                {
                    "theory": "bipartite_vertex_cover",
                    "vertices": ["a", "b"],
                    "edges": [["a", "b"]],
                    "k": bad_val,
                }
            )
        with pytest.raises(ValueError):
            canonicalize_spec(
                {
                    "theory": "critical_path_scheduling",
                    "entities": ["t0", "t1"],
                    "durations": {"t0": bad_val, "t1": 2},
                    "dependencies": [["t0", "t1"]],
                    "deadline": 3,
                }
            )
        with pytest.raises(ValueError):
            canonicalize_spec(
                {
                    "format": "macro_dag",
                    "unit_specs": {
                        "u1:T1.1": {
                            "theory": "bipartite_vertex_cover",
                            "vertices": ["a", "b"],
                            "edges": [["a", "b"]],
                            "k": 1,
                        }
                    },
                    "edges": [
                        {
                            "from": "u1:T1.1.out",
                            "to": "u1:T1.1.in",
                            "scale": bad_val,
                            "offset": 0,
                        }
                    ],
                }
            )
        with pytest.raises(ValueError):
            canonicalize_spec(
                {
                    "theory": "temporal_clause_logic",
                    "propositions": ["p"],
                    "horizon": 1,
                    "clauses": [{"type": "assertion", "lit": {"var": "p", "step": bad_val, "negated": False}}],
                }
            )

    # 2. Mixed int/str entity collision rejected; identical duplicates allowed
    with pytest.raises(ValueError, match="Mixed-type entity collision"):
        canonicalize_spec(
            {
                "theory": "step_precedence",
                "entities": [1, "1"],
                "dependencies": [],
            }
        )
    with pytest.raises(ValueError, match="mixed-type key collision"):
        canonicalize_spec(
            {
                "theory": "weighted_exclusion",
                "entities": ["1"],
                "weights": {1: 1, "1": 2},
                "conflicts": [],
                "budget": 1.0,
            }
        )
    assert canonicalize_spec(
        {"theory": "step_precedence", "entities": [1, 1], "dependencies": []}
    )["entities"] == ["1"]

    # 3. Pipe delimiter inside causal_primitive / from_record_key cannot collide
    unit_base = {
        "theory": "bipartite_vertex_cover",
        "vertices": ["a", "b"],
        "edges": [["a", "b"]],
        "k": 1,
    }
    dag_pipe_a: dict[str, Any] = {
        "format": "macro_dag",
        "unit_specs": {"u1:T1.1": unit_base, "u2:T1.1": unit_base},
        "edges": [
            {
                "from": "u1:T1.1.out",
                "to": "u2:T1.1.in",
                "scale": 1,
                "offset": 0,
                "causal_primitive": "a|frk:b",
                "from_record_key": "c",
            }
        ],
    }
    dag_pipe_b = copy.deepcopy(dag_pipe_a)
    dag_pipe_b["edges"][0]["causal_primitive"] = "a"
    dag_pipe_b["edges"][0]["from_record_key"] = "b|c"
    assert fingerprint_spec(dag_pipe_a).dedup_hash != fingerprint_spec(dag_pipe_b).dedup_hash
    assert specs_are_isomorphic(dag_pipe_a, dag_pipe_b, check_bound=True) is False

    # 4. Empty-then-real source upgrades bucket provenance
    index = DedupIndex()
    index.add_held_out(unit_base, source="")
    assert index.find_held_out_matches(unit_base)[1] == []
    index.add_held_out(unit_base, source="real_catalog.json#0")
    matched, sources = index.find_held_out_matches(unit_base)
    assert "dedup_hash" in matched
    assert sources == ["real_catalog.json#0"]

    # 5. Unknown endpoints and escort absent from objects rejected
    with pytest.raises(ValueError, match="unknown node"):
        canonicalize_spec(
            {
                "theory": "bipartite_vertex_cover",
                "vertices": ["a", "b"],
                "edges": [["a", "ghost"]],
                "k": 1,
            }
        )
    with pytest.raises(ValueError, match="escort"):
        canonicalize_spec(
            {
                "theory": "pair_exclusion",
                "objects": ["a", "b"],
                "escort": "missing_escort",
                "start": {"a": "L", "b": "L"},
                "goal": {"a": "R", "b": "R"},
                "predation": [],
                "capacity": 1,
            }
        )
    with pytest.raises(ValueError, match="unknown proposition"):
        canonicalize_spec(
            {
                "theory": "binary_clause_logic",
                "propositions": ["p0"],
                "clauses": [{"type": "assertion", "lit": {"var": "ghost", "negated": False}}],
            }
        )


def test_round2_dedup_hardening_bare_str_bool_endpoints_and_falsy_edge_fields() -> None:
    with pytest.raises(ValueError, match="list or tuple"):
        canonicalize_spec(
            {
                "theory": "step_precedence",
                "entities": "abc",
                "dependencies": [],
            }
        )
    with pytest.raises(ValueError, match="Boolean endpoint"):
        canonicalize_spec(
            {
                "theory": "bipartite_vertex_cover",
                "vertices": ["True", "False"],
                "edges": [[True, False]],
                "k": 1,
            }
        )
    with pytest.raises(ValueError, match="Boolean endpoint"):
        canonicalize_spec(
            {
                "theory": "step_precedence",
                "entities": ["True", "False"],
                "dependencies": [[True, False]],
            }
        )
    with pytest.raises(ValueError, match="escort cannot be bool"):
        canonicalize_spec(
            {
                "theory": "pair_exclusion",
                "objects": ["True", "a"],
                "escort": True,
                "start": {"True": "L", "a": "L"},
                "goal": {"True": "R", "a": "R"},
                "predation": [],
                "capacity": 1,
            }
        )

    unit_base = {
        "theory": "bipartite_vertex_cover",
        "vertices": ["a", "b"],
        "edges": [["a", "b"]],
        "k": 1,
    }
    dag_zero: dict[str, Any] = {
        "format": "macro_dag",
        "unit_specs": {"u1:T1.1": unit_base, "u2:T1.1": unit_base},
        "edges": [
            {
                "from": "u1:T1.1.out",
                "to": "u2:T1.1.in",
                "scale": 1,
                "offset": 0,
                "causal_primitive": 0,
                "from_record_key": False,
            }
        ],
    }
    dag_none = copy.deepcopy(dag_zero)
    dag_none["edges"][0]["causal_primitive"] = None
    dag_none["edges"][0]["from_record_key"] = None
    canon_zero = canonicalize_spec(dag_zero)
    canon_none = canonicalize_spec(dag_none)
    assert canon_zero["edges"][0]["causal_primitive"] == "0"
    assert canon_zero["edges"][0]["from_record_key"] == "False"
    assert canon_none["edges"][0]["causal_primitive"] == ""
    assert canon_none["edges"][0]["from_record_key"] == ""
    assert fingerprint_spec(dag_zero).dedup_hash != fingerprint_spec(dag_none).dedup_hash



