"""
Focused unit tests for T1.1 and T1.2b support in scripts/macro_dag/synthesize_dag.py.

Tests cover:
  1. _calibrate_source_params for bipartite_vertex_cover and weighted_exclusion
     (positive scale, negative scale, and low-x_star ValueError bounds, plus input immutability).
  2. _synthesize_intermediates for weighted_exclusion.
  3. _strip_certified_fields for weighted_exclusion (no certified field leaks, input immutability).
  4. _validate_skeleton accepting fixed_spec + fixed_spec_unsat for weighted_exclusion.
"""

import copy

import pytest

from scripts.macro_dag.synthesize_dag import (
    _calibrate_source_params,
    _strip_certified_fields,
    _synthesize_intermediates,
    _synthesize_unsat_cover_source,
    _validate_skeleton,
)


def _skeleton_with_scale(from_unit: str, to_unit: str, scale: int) -> dict:
    return {
        "edges": [
            {
                "from": f"{from_unit}.Out",
                "to": f"{to_unit}.in_port",
                "scale": scale,
                "offset": 0,
            }
        ],
        "units": {
            from_unit: {"synthesizer_params": {}},
            to_unit: {"synthesizer_params": {}},
        },
    }


def test_calibrate_source_params_bipartite_vertex_cover_positive_scale() -> None:
    skeleton = _skeleton_with_scale("u1:T1.1", "u2:T1.2b", scale=1)
    original_params = {"max_retries": 50}
    snapshot = copy.deepcopy(original_params)

    calibrated = _calibrate_source_params(
        skeleton, "u1:T1.1", "bipartite_vertex_cover", x_star=2, params=original_params
    )
    assert calibrated["target_tau"] == 2
    assert original_params == snapshot


def test_calibrate_source_params_bipartite_vertex_cover_negative_scale() -> None:
    skeleton = _skeleton_with_scale("u1:T1.1", "u2:T1.2b", scale=-1)
    calibrated = _calibrate_source_params(
        skeleton, "u1:T1.1", "bipartite_vertex_cover", x_star=1, params={}
    )
    assert calibrated["target_tau"] == 1


@pytest.mark.parametrize("scale,bad_x_star", [(1, 1), (1, 0), (-1, 0)])
def test_calibrate_source_params_bipartite_vertex_cover_low_x_star_raises(
    scale: int, bad_x_star: int
) -> None:
    skeleton = _skeleton_with_scale("u1:T1.1", "u2:T1.2b", scale=scale)
    with pytest.raises(ValueError, match="x_star"):
        _calibrate_source_params(
            skeleton, "u1:T1.1", "bipartite_vertex_cover", x_star=bad_x_star, params={}
        )


def test_calibrate_source_params_weighted_exclusion_positive_scale() -> None:
    skeleton = _skeleton_with_scale("u1:T1.2b", "u2:T1.1", scale=1)
    original_params = {"max_retries": 200}
    snapshot = copy.deepcopy(original_params)

    calibrated = _calibrate_source_params(
        skeleton, "u1:T1.2b", "weighted_exclusion", x_star=3, params=original_params
    )
    assert calibrated["target_cut_weight"] == 3.0
    assert isinstance(calibrated["target_cut_weight"], float)
    assert original_params == snapshot


def test_calibrate_source_params_weighted_exclusion_negative_scale() -> None:
    skeleton = _skeleton_with_scale("u1:T1.2b", "u2:T1.1", scale=-1)
    calibrated = _calibrate_source_params(
        skeleton, "u1:T1.2b", "weighted_exclusion", x_star=1, params={}
    )
    assert calibrated["target_cut_weight"] == 1.0
    assert isinstance(calibrated["target_cut_weight"], float)


@pytest.mark.parametrize("scale,bad_x_star", [(1, 1), (1, 0), (-1, 0)])
def test_calibrate_source_params_weighted_exclusion_low_x_star_raises(
    scale: int, bad_x_star: int
) -> None:
    skeleton = _skeleton_with_scale("u1:T1.2b", "u2:T1.1", scale=scale)
    with pytest.raises(ValueError, match="x_star"):
        _calibrate_source_params(
            skeleton, "u1:T1.2b", "weighted_exclusion", x_star=bad_x_star, params={}
        )


def test_synthesize_intermediates_rejects_weighted_exclusion() -> None:
    skeleton = {
        "edges": [],
        "units": {
            "u2:T1.2b": {
                "synthesizer_params": {},
            }
        },
    }
    seed_iter = iter([101])
    with pytest.raises(NotImplementedError, match="Cut_weight=None"):
        _synthesize_intermediates(
            skeleton=skeleton,
            intermediate_unit_ids={"u2:T1.2b"},
            targets={"u2:T1.2b": 3},
            next_seed=lambda: next(seed_iter),
        )


def test_validate_skeleton_rejects_weighted_exclusion_intermediate_synth() -> None:
    skeleton = {
        "edges": [
            {"from": "u1:T1.1.Vertex_cover_size", "to": "u2:T1.2b.budget", "scale": 1, "offset": 0},
            {"from": "u2:T1.2b.Cut_weight", "to": "u3:T1.2b.budget", "scale": 1, "offset": 0},
        ],
        "units": {
            "u1:T1.1": {"synthesizer_params": {}},
            "u2:T1.2b": {"synthesizer_params": {}},
            "u3:T1.2b": {"synthesizer_params": {"target_cut_weight": 4.0}},
        },
    }
    with pytest.raises(ValueError, match="intermediate"):
        _validate_skeleton(skeleton)


def test_validate_skeleton_rejects_weighted_exclusion_intermediate_fixed_spec() -> None:
    fixed_sat = {
        "theory": "weighted_exclusion",
        "entities": ["a", "b"],
        "conflicts": [["a", "b"]],
        "weights": {"a": 2.0, "b": 3.0},
        "budget": 2.0,
    }
    fixed_unsat = {**fixed_sat, "budget": 1.0}
    skeleton = {
        "edges": [
            {"from": "u1:T1.1.Vertex_cover_size", "to": "u2:T1.2b.budget", "scale": 1, "offset": 0},
            {"from": "u2:T1.2b.Cut_weight", "to": "u3:T1.2b.budget", "scale": 1, "offset": 0},
        ],
        "units": {
            "u1:T1.1": {"synthesizer_params": {}},
            "u2:T1.2b": {"fixed_spec": fixed_sat, "fixed_spec_unsat": fixed_unsat},
            "u3:T1.2b": {"synthesizer_params": {"target_cut_weight": 4.0}},
        },
    }
    with pytest.raises(ValueError, match="intermediate"):
        _validate_skeleton(skeleton)


def test_synthesize_unsat_cover_source_bipartite_vertex_cover() -> None:
    params = {"max_retries": 50}
    snapshot = copy.deepcopy(params)
    seed_iter = iter([42])
    spec, delta = _synthesize_unsat_cover_source(
        unit_id="u1:T1.1",
        theory="bipartite_vertex_cover",
        edge_scale=1,
        x_star=3,
        params=params,
        next_seed=lambda: next(seed_iter),
    )
    assert params == snapshot
    assert delta is None
    assert spec["tau"] == 2
    assert spec["k"] == 3


def test_synthesize_unsat_cover_source_weighted_exclusion() -> None:
    params: dict = {}
    snapshot = copy.deepcopy(params)
    seed_iter = iter([42])
    spec, delta = _synthesize_unsat_cover_source(
        unit_id="u1:T1.2b",
        theory="weighted_exclusion",
        edge_scale=1,
        x_star=3,
        params=params,
        next_seed=lambda: next(seed_iter),
    )
    assert params == snapshot
    assert delta is None
    assert spec["cut_weight"] == 2.0
    assert spec["budget"] == 3.0


def test_synthesize_unsat_cover_source_negative_scale() -> None:
    params: dict = {}
    seed_iter = iter([42])
    spec, delta = _synthesize_unsat_cover_source(
        unit_id="u1:T1.2b",
        theory="weighted_exclusion",
        edge_scale=-1,
        x_star=2,
        params=params,
        next_seed=lambda: next(seed_iter),
    )
    assert delta is None
    assert spec["cut_weight"] == 3.0
    assert spec["budget"] == 3.0


def test_synthesize_unsat_cover_source_unknown_theory_raises() -> None:
    with pytest.raises(ValueError, match="unsupported cover theory"):
        _synthesize_unsat_cover_source(
            unit_id="u1:T1.1",
            theory="unknown_theory",
            edge_scale=1,
            x_star=3,
            params={},
            next_seed=lambda: 1,
        )


def test_strip_certified_fields_weighted_exclusion() -> None:
    full_spec = {
        "theory": "weighted_exclusion",
        "entities": ["a", "b"],
        "conflicts": [["a", "b"]],
        "weights": {"a": 2.0, "b": 3.0},
        "budget": 2.0,
        "cut_weight": 2.0,
        "Cut_weight": 2.0,
        "cover": ["a"],
        "bipartition": [["a"], ["b"]],
        "cut_partition": None,
        "flow_dict": {"a": {"b": 2.0}, "b": {}},
        "sat_certificate": {"type": "min_cover", "cover": ["a"]},
        "unsat_certificate": None,
        "sat": True,
        "n": 2,
        "solver_agreement": True,
    }
    snapshot = copy.deepcopy(full_spec)
    stripped = _strip_certified_fields(full_spec, "weighted_exclusion")

    assert full_spec == snapshot
    assert set(stripped.keys()) == {
        "theory",
        "entities",
        "conflicts",
        "weights",
        "budget",
    }


def test_validate_skeleton_accepts_fixed_spec_weighted_exclusion() -> None:
    fixed_sat = {
        "theory": "weighted_exclusion",
        "entities": ["a", "b"],
        "conflicts": [["a", "b"]],
        "weights": {"a": 2.0, "b": 3.0},
        "budget": 2.0,
    }
    fixed_unsat = {**fixed_sat, "budget": 1.0}
    skeleton = {
        "edges": [
            {
                "from": "u1:T1.2b.Cut_weight",
                "to": "u2:T1.2b.budget",
                "scale": 1,
                "offset": 0,
            }
        ],
        "units": {
            "u1:T1.2b": {
                "fixed_spec": fixed_sat,
                "fixed_spec_unsat": fixed_unsat,
            },
            "u2:T1.2b": {
                "synthesizer_params": {"target_cut_weight": 4.0},
            },
        },
    }
    _validate_skeleton(skeleton)
