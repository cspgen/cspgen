"""Tests for scripts/training/calibrate_batch.py."""

from __future__ import annotations

import copy
import json
import os
import shlex
import subprocess
import sys
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from typing import Any

import pytest

from cspgen._manifest import STAGES
from scripts.eval import run_receiver_pilot as pilot
from scripts.training import build_curriculum_dataset as builder
from scripts.training import calibrate_batch as cal

_REPO_ROOT = Path(__file__).resolve().parents[2]
_BUILDER_SCHEMA: dict[str, Any] = next(
    s for s in STAGES if s["name"] == "build-training-batch"
)["input_schema"]["properties"]


def _trials(
    name: str,
    passed: int,
    total: int,
    *,
    level: int = 0,
    reason: str = "sat_mismatch",
    infra: int = 0,
    finish_reason: str | None = None,
) -> list[pilot.TrialRecord]:
    """Build trial records: `total` model trials plus `infra` API failures."""
    is_motif = name in builder.MACRO_DAG_MOTIFS
    records = []
    for idx in range(total + infra):
        ok = idx < passed
        why = None if ok else reason if idx < total else "receiver_error: APIError: 529"
        records.append(
            pilot.TrialRecord(
                item_id=f"{name}_{idx // 2}_{'sat' if idx % 2 == 0 else 'unsat'}",
                kind="macro_dag" if is_motif else "single_theory",
                theory="macro_dag" if is_motif else name,
                level=level,
                model="test/model",
                expected_sat=idx % 2 == 0,
                predicted_sat=None,
                passed=ok,
                reason=why,
                unit_theories={"u1": "step_precedence"} if is_motif else {},
                unit_results={},
                finish_reason=finish_reason,
                motif=name if is_motif else None,
            )
        )
    return records


def _report(*groups: list[pilot.TrialRecord], bridge_mode: str = "explicit") -> dict[str, Any]:
    """Assemble a report through eval-pilot's real summary functions."""
    trials = [t for group in groups for t in group]
    report = {
        "ok": True,
        "schema_version": "1",
        "generated_at": "2026-01-01T00:00:00+00:00",
        "model": "test/model",
        "oracle": False,
        "bridge_mode": bridge_mode,
        "require_unsat_cert": True,
        "summary": pilot.compute_pilot_summary(trials),
        "trials": [asdict(t) for t in trials],
        "warnings": [],
    }
    return json.loads(json.dumps(report))


def _slice(result: dict[str, Any], name: str) -> dict[str, Any]:
    return next(rec for rec in result["slices"] if rec["name"] == name)


def _changes(record: dict[str, Any]) -> dict[str, Any]:
    return {chg["knob"]: chg["to"] for chg in record["changes"]}


def _config(result: dict[str, Any], name: str) -> dict[str, Any]:
    batch_id = _slice(result, name)["batch_id"]
    return next(b["config"] for b in result["batches"] if b["batch_id"] == batch_id)


def _parse_with_builder(argv: list[str]) -> dict[str, Any]:
    """Parse an emitted argv with the builder's own parser."""
    return vars(builder.build_parser().parse_args(argv[4:]))


def _assert_batches_valid(result: dict[str, Any]) -> None:
    placed = [name for batch in result["batches"] for name in batch["slices"]]
    assert sorted(placed) == sorted(rec["slice"] for rec in result["slices"])
    assert len(placed) == len(set(placed))
    dirs = [batch["config"]["output_dir"] for batch in result["batches"]]
    assert len(dirs) == len(set(dirs))
    json_types: dict[str, type] = {"integer": int, "string": str, "boolean": bool}
    for batch in result["batches"]:
        config = batch["config"]
        for key, val in config.items():
            prop = _BUILDER_SCHEMA[key]
            assert type(val) is json_types[prop["type"]], key
            assert val in prop.get("enum", [val])
        assert (config["pairs_per_theory"] == 0) == ("theories" not in config)
        assert (config["pairs_per_motif"] == 0) == ("motifs" not in config)
        assert batch["argv"][:4] == ["python3", "-m", "cspgen", "build-training-batch"]
        parsed = _parse_with_builder(batch["argv"])
        for key, val in config.items():
            got = parsed[key]
            assert (",".join(map(str, got)) if isinstance(got, tuple) else got) == val


def _only(report: dict[str, Any], current: dict[str, Any] | None = None) -> dict[str, Any]:
    """Calibrate a one-slice report and return its slice record."""
    (record,) = cal.calibrate_batch(report, current)["slices"]
    return record


# ---------------------------------------------------------------------------
# Bands and ladder moves
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("passed", "total", "band"),
    [
        (0, 100, "collapsed"),
        (9, 100, "collapsed"),
        (10, 100, "below_band"),
        (29, 100, "below_band"),
        (3, 10, "in_band"),
        (7, 10, "in_band"),
        (71, 100, "above_band"),
        (9, 10, "above_band"),
        (91, 100, "saturated"),
        (100, 100, "saturated"),
        (9, 9, "insufficient_data"),
        (0, 0, "insufficient_data"),
    ],
)
def test_band_boundaries(passed: int, total: int, band: str) -> None:
    assert cal.classify_band(passed, total, 10) == band


_LATENT = {"bridge_modes": ["latent"]}
_EXPLICIT = {"bridge_modes": ["explicit"]}


@pytest.mark.parametrize(
    ("name", "passed", "current", "changes"),
    [
        ("critical_path_scheduling", 20, {}, {"size_profile": "default", "slack_range": [0, 1]}),
        ("critical_path_scheduling", 16, {}, {"size_profile": "default"}),
        ("critical_path_scheduling", 10, {}, {}),
        # Easing raises the tight end of a range; it does not slide the whole range up.
        ("critical_path_scheduling", 4, {}, {"slack_range": [1, 2]}),
        ("critical_path_scheduling", 0, {}, {"slack_range": [1, 2], "deficit_range": [2, 2]}),
        ("critical_path_scheduling", 4, {"slack_range": [1, 1]}, {"slack_range": [2, 2]}),
        (
            "critical_path_scheduling",
            16,
            {"size_profile": "frontier", "slack_range": [2, 2]},
            {"slack_range": [1, 1]},
        ),
        # Easing stops at the builder's default upper bounds.
        ("critical_path_scheduling", 0, {"slack_range": [2, 2], "deficit_range": [2, 2]}, {}),
        ("step_precedence", 20, {}, {"size_profile": "frontier"}),
        ("step_precedence", 0, {"size_profile": "frontier"}, {"size_profile": "default"}),
        ("diamond", 16, _EXPLICIT, {"bridge_modes": ["explicit", "latent"]}),
        ("diamond", 20, _EXPLICIT, {"bridge_modes": ["latent"]}),
        ("diamond", 4, _LATENT, {"bridge_modes": ["explicit", "latent"]}),
        ("diamond", 0, _LATENT, {"bridge_modes": ["explicit"]}),
        # One pair renders a single bridge mode, so the mixed rung is skipped.
        ("diamond", 16, {**_EXPLICIT, "pairs_per_motif": 1}, {"bridge_modes": ["latent"]}),
    ],
)
def test_ladder_moves(
    name: str, passed: int, current: dict[str, Any], changes: dict[str, Any]
) -> None:
    result = cal.calibrate_batch(_report(_trials(name, passed, 20)), current)
    assert _changes(result["slices"][0]) == changes
    _assert_batches_valid(result)


def test_only_critical_path_moves_bounds_and_prose_never_moves() -> None:
    for name in (*builder.ALL_SINGLE_THEORIES, *builder.MACRO_DAG_MOTIFS):
        if name in builder.MACRO_DAG_MOTIFS:
            allowed = {"bridge_modes"}
        elif name == "critical_path_scheduling":
            allowed = {"size_profile", "slack_range", "deficit_range"}
        else:
            allowed = {"size_profile"}
        for passed in (0, 4, 10, 16, 20):
            for profile in cal.SIZE_PROFILE_LADDER:
                current = {
                    "size_profile": profile,
                    "levels": [2, 0],
                    "prompt_style": "reasoning_json",
                }
                result = cal.calibrate_batch(_report(_trials(name, passed, 20, level=1)), current)
                assert set(_changes(result["slices"][0])) <= allowed, name
                (batch,) = result["batches"]
                assert batch["config"]["levels"] == "2,0"
                assert batch["config"]["prompt_style"] == "reasoning_json"


def test_mixed_theories_and_motifs_share_only_equal_settings() -> None:
    result = cal.calibrate_batch(
        _report(
            _trials("weighted_exclusion", 10, 20),
            _trials("hourglass", 10, 20),
            _trials("diamond", 0, 20),
            _trials("skip", 20, 20),
            _trials("step_precedence", 16, 20),
        )
    )
    held = _config(result, "hourglass")
    assert (held["theories"], held["motifs"]) == ("weighted_exclusion", "hourglass")
    assert (held["pairs_per_theory"], held["pairs_per_motif"]) == (2, 2)
    assert held["size_profile"] == "eval_matched"
    assert _config(result, "diamond")["bridge_modes"] == "explicit"
    assert _config(result, "diamond")["pairs_per_theory"] == 0
    assert _config(result, "skip")["bridge_modes"] == "latent"
    assert _config(result, "step_precedence")["pairs_per_motif"] == 0
    assert len(result["batches"]) == 4
    _assert_batches_valid(result)


@pytest.mark.parametrize(
    "theory",
    [
        "step_precedence",
        "binary_clause_logic",
        "temporal_clause_logic",
        "pair_exclusion",
    ],
)
def test_equal_small_profiles_skip_the_no_op_rung(theory: str) -> None:
    record = _only(_report(_trials(theory, 16, 20)))
    assert (_changes(record), record["ladder_exhausted"]) == ({"size_profile": "frontier"}, False)
    record = _only(_report(_trials(theory, 20, 20)))
    assert (record["action"], record["rungs_requested"], record["rungs_applied"]) == ("harden", 2, 1)
    assert record["ladder_exhausted"] is False
    assert "re-evaluate at the new settings" in record["notes"][0]
    # default -> eval_matched would change nothing, so easing is exhausted instead.
    record = _only(_report(_trials(theory, 0, 20)), {"size_profile": "default"})
    assert (record["action"], record["changes"], record["rungs_applied"]) == ("exhausted", [], 0)
    assert "exhausted at its easiest end" in record["notes"][0]


def test_ladder_top_is_reported_as_exhausted() -> None:
    result = cal.calibrate_batch(
        _report(
            _trials("step_precedence", 20, 20),
            _trials("critical_path_scheduling", 20, 20),
            _trials("fan_out", 20, 20),
            bridge_mode="latent",
        ),
        {
            "size_profile": "frontier",
            "slack_range": [0, 0],
            "deficit_range": [1, 1],
            "bridge_modes": ["latent"],
        },
    )
    for record in result["slices"]:
        assert (record["action"], record["changes"]) == ("exhausted", [])
        assert record["ladder_exhausted"] is True
        assert "exhausted at its hardest end" in record["notes"][0]


def test_unmeasured_bridge_mode_is_not_called_exhausted() -> None:
    # Measured explicit, already building latent: nothing is known about latent.
    record = _only(_report(_trials("diamond", 20, 20)), _LATENT)
    assert (record["action"], record["ladder_exhausted"]) == ("hold", False)
    assert "latent, which this report did not measure" in record["notes"][0]
    # The same holds when the last rung leads into the unmeasured mode.
    record = _only(_report(_trials("diamond", 20, 20)))
    assert (record["action"], _changes(record)) == ("harden", _LATENT)
    assert (record["ladder_exhausted"], record["rungs_applied"]) == (False, 1)
    assert "did not measure" in record["notes"][0]


def test_prose_level_diagnostic_is_advisory_only() -> None:
    def notes(*groups: list[pilot.TrialRecord]) -> str:
        return " ".join(_only(_report(*groups))["notes"])

    exhausted = notes(_trials("step_precedence", 0, 20, level=2))
    assert "Rerun eval-pilot at the single level 0" in exhausted
    assert "Diagnostic" not in notes(_trials("step_precedence", 0, 20, level=0))
    mixed = notes(
        _trials("critical_path_scheduling", 0, 10, level=1),
        _trials("critical_path_scheduling", 0, 10, level=2),
    )
    assert "prose level(s) 1,2" in mixed
    assert notes(_trials("critical_path_scheduling", 0, 20, level=2)) == ""


# ---------------------------------------------------------------------------
# Ladder assumptions measured on instances from the live builder
# ---------------------------------------------------------------------------

_NODE_KEYS = ("vertices", "entities", "propositions")


def _mean_nodes(
    theory: str,
    profile: str,
    slack: tuple[int, int] = (0, 2),
    deficit: tuple[int, int] = (1, 2),
    draws: int = 200,
) -> float:
    """Synthesize real twin pairs as the builder does and return their mean node count."""
    rng = builder.random.Random(5)
    sizes: list[int] = []
    for _ in range(draws):
        try:
            if theory in builder.SCALAR_THEORIES:
                pair = builder._synthesize_scalar_theory_pair(
                    theory,
                    rng,
                    rng.randint(*slack),
                    rng.randint(*deficit),
                    check_nontriviality=True,
                    size_profile=profile,
                )
            else:
                pair = builder._synthesize_structural_theory_pair(
                    theory, rng, size_profile=profile
                )
        except (ValueError, RuntimeError):
            continue  # The builder retries with fresh draws.
        sizes.extend(len(next(spec[k] for k in _NODE_KEYS if k in spec)) for spec in pair)
    assert len(sizes) >= draws // 4
    return mean(sizes)


@pytest.mark.parametrize("profile", cal.SIZE_PROFILE_LADDER)
def test_critical_path_bounds_do_not_change_instance_size(profile: str) -> None:
    def size(slack: int, deficit: int) -> float:
        return _mean_nodes(
            "critical_path_scheduling", profile, (slack, slack), (deficit, deficit)
        )

    loosest = size(2, 2)
    for slack, deficit in ((1, 2), (0, 2), (2, 1), (0, 1)):
        assert size(slack, deficit) == pytest.approx(loosest, rel=0.05)


def test_tighter_bounds_shrink_other_scalar_theories() -> None:
    # Why slack is not a rung here: the "harder" bound builds a much smaller puzzle.
    loose = _mean_nodes("parallel_workflow_cover", "default", (2, 2), draws=40)
    assert _mean_nodes("parallel_workflow_cover", "default", (0, 0), draws=40) < 0.85 * loose


def test_bipartite_vertex_cover_size_does_not_follow_slack() -> None:
    # A size that grows with slack would reveal the bound, and with it the verdict.
    loose = _mean_nodes("bipartite_vertex_cover", "default", (2, 2), draws=200)
    tight = _mean_nodes("bipartite_vertex_cover", "default", (0, 0), draws=200)
    assert tight == pytest.approx(loose, rel=0.03)


@pytest.mark.parametrize(
    ("theory", "slack", "deficit", "draws"),
    [
        ("critical_path_scheduling", (0, 2), (1, 2), 200),
        ("step_precedence", (0, 2), (1, 2), 10),
        ("bipartite_vertex_cover", (0, 2), (1, 2), 300),
        ("bipartite_vertex_cover", (0, 2), (2, 2), 300),
        ("binary_clause_logic", (0, 2), (1, 2), 100),
        ("temporal_clause_logic", (0, 2), (1, 2), 40),
        ("parallel_workflow_cover", (1, 1), (1, 2), 40),
        ("parallel_workflow_cover", (0, 0), (1, 2), 20),
    ],
)
def test_first_size_rung_matches_built_instances(
    theory: str, slack: tuple[int, int], deficit: tuple[int, int], draws: int
) -> None:
    small = _mean_nodes(theory, "eval_matched", slack, deficit, draws)
    large = _mean_nodes(theory, "default", slack, deficit, draws)
    settings = {"slack_range": slack, "deficit_range": deficit}
    assert cal._size_rung_differs(theory, "default", settings) == (large > 1.03 * small)


@pytest.mark.parametrize(
    "theory", [name for name in builder.ALL_SINGLE_THEORIES if name != "pair_exclusion"]
)
def test_frontier_rung_builds_larger_instances(theory: str) -> None:
    assert cal._size_rung_differs(theory, "frontier", cal.default_settings())
    small = _mean_nodes(theory, "default", draws=20)
    assert _mean_nodes(theory, "frontier", draws=20) > 1.1 * small


_SIZE_KEYS = {
    "critical_path_scheduling": "target_n",
    "weighted_exclusion": "n_entities",
    "parallel_workflow_cover": "n",
    "bipartite_vertex_cover": "n_vertices",
    "pair_exclusion": "n_objects",
    "step_precedence": "target_n",
    "binary_clause_logic": "n",
    "temporal_clause_logic": "n",
}


@pytest.mark.parametrize("theory", builder.ALL_SINGLE_THEORIES)
def test_size_rungs_match_the_sizes_the_builder_requests(
    theory: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    requested: list[int] = []

    def record_request(**kwargs: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        requested.append(kwargs[_SIZE_KEYS[theory]])
        return {}, {}

    monkeypatch.setattr(builder, f"synthesize_{theory}_pair", record_request)

    def requested_range(profile: str, slack: int, deficit: int) -> tuple[int, int]:
        requested.clear()
        for seed in range(80):
            rng = builder.random.Random(seed)
            if theory in builder.SCALAR_THEORIES:
                builder._synthesize_scalar_theory_pair(
                    theory, rng, slack, deficit, check_nontriviality=True, size_profile=profile
                )
            else:
                builder._synthesize_structural_theory_pair(theory, rng, size_profile=profile)
        return min(requested), max(requested)

    changes: dict[tuple[str, int, int], bool] = {}
    for slack in range(6):
        for deficit in range(1, 6):
            settings = {"slack_range": (slack, slack), "deficit_range": (deficit, deficit)}
            sizes = [requested_range(p, slack, deficit) for p in cal.SIZE_PROFILE_LADDER]
            for small, large, profile in zip(
                sizes, sizes[1:], cal.SIZE_PROFILE_LADDER[1:], strict=False
            ):
                assert large == builder._size_range(theory, slack, deficit, profile)
                assert large[0] >= small[0] and large[1] >= small[1]
                grows = large != small
                changes[profile, slack, deficit] = grows
                assert cal._size_rung_differs(theory, profile, settings) == grows
    # A range of settings counts as larger when any slack and deficit in it does.
    for profile in cal.SIZE_PROFILE_LADDER[1:]:
        assert cal._size_rung_differs(
            theory, profile, {"slack_range": (0, 5), "deficit_range": (1, 5)}
        ) == any(changes[profile, slack, deficit] for slack in range(6) for deficit in range(1, 6))


def test_a_ladder_with_no_larger_size_left_is_exhausted() -> None:
    # With nothing left to change, the ladder must say so instead of naming a profile.
    capped = {"slack_range": (3, 3), "deficit_range": (2, 2)}
    record = _only(_report(_trials("pair_exclusion", 20, 20)), capped)
    assert (record["action"], record["changes"]) == ("exhausted", [])

    # Here default draws the same weighted_exclusion sizes as eval_matched: go past it.
    skipping = {"size_profile": "eval_matched", "slack_range": (3, 3), "deficit_range": (2, 2)}
    record = _only(_report(_trials("weighted_exclusion", 16, 20)), skipping)
    assert _changes(record) == {"size_profile": "frontier"}


def test_saturated_theories_build_a_real_frontier_batch(tmp_path: Path) -> None:
    result = cal.calibrate_batch(
        _report(*(_trials(name, 20, 20) for name in ("step_precedence", "binary_clause_logic"))),
        {"pairs_per_theory": 1},
        output_root=str(tmp_path),
    )
    (batch,) = result["batches"]
    assert batch["config"]["size_profile"] == "frontier"
    assert builder.main(batch["argv"][4:]) == 0
    out = Path(batch["config"]["output_dir"])
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["counts_by_slice"] == dict.fromkeys(batch["slices"], 2)


# ---------------------------------------------------------------------------
# Data sufficiency, confidence, output problems
# ---------------------------------------------------------------------------


def test_insufficient_data_holds_with_advice_per_slice() -> None:
    report = _report(_trials("step_precedence", 0, 4), _trials("diamond", 2, 2))
    result = cal.calibrate_batch(report)
    for record in result["slices"]:
        assert (record["band"], record["action"]) == ("insufficient_data", "hold")
        assert (record["changes"], record["confidence"]) == ([], "low")
    assert "larger --per-theory-pairs" in _slice(result, "step_precedence")["notes"][0]
    motif_note = _slice(result, "diamond")["notes"][0]
    assert "--per-theory-pairs adds no MacroDAG trials" in motif_note
    assert "extra MacroDAG spec files" in motif_note
    assert any("No slice has enough valid trials" in msg for msg in result["warnings"])
    lowered = cal.calibrate_batch(report, min_trials=4)
    assert _slice(lowered, "step_precedence")["band"] == "collapsed"


def test_confidence_uses_a_recomputed_wilson_interval() -> None:
    report = _report(_trials("step_precedence", 20, 20), _trials("weighted_exclusion", 9, 10))
    report["summary"]["by_theory"]["weighted_exclusion"]["pass_rate_ci95"] = [0.9, 0.9]
    result = cal.calibrate_batch(report)
    assert _slice(result, "step_precedence")["confidence"] == "ok"
    # The confidence cut-offs are the band edges: these lower bounds straddle 0.7.
    for passed, total, low, confidence in ((18, 20, 0.699, "low"), (19, 21, 0.711, "ok")):
        record = _only(_report(_trials("step_precedence", passed, total)))
        assert record["pass_rate_ci95"][0] == pytest.approx(low, abs=0.001)
        assert record["confidence"] == confidence
    record = _slice(result, "weighted_exclusion")
    assert record["confidence"] == "low"
    assert record["pass_rate_ci95"] == pilot._wilson_ci(9, 10)


def test_api_errors_are_excluded_not_read_as_collapse() -> None:
    result = cal.calibrate_batch(
        _report(
            _trials("critical_path_scheduling", 10, 12, infra=100),
            _trials("weighted_exclusion", 0, 0, infra=20),
            _trials("skip", 0, 20, reason="missing_response"),
            _trials("fan_in", 0, 20, reason="invalid_response_entry"),
        )
    )
    record = _slice(result, "critical_path_scheduling")
    assert (record["valid_trials"], record["infra_error_trials"]) == (12, 100)
    assert (record["band"], record["action"]) == ("above_band", "harden")
    assert record["pass_rate_ci95"] == pilot._wilson_ci(10, 12)
    for name in ("weighted_exclusion", "skip", "fan_in"):
        dead = _slice(result, name)
        assert (dead["valid_trials"], dead["pass_rate"], dead["changes"]) == (0, None, [])


@pytest.mark.parametrize(
    ("reason", "finish_reason", "bad", "action"),
    [
        ("parse_error", None, 20, "hold"),
        ("sat_mismatch", "length", 20, "hold"),
        ("invalid_sat_flag", "length", 10, "hold"),
        ("parse_error", None, 9, "ease"),
    ],
)
def test_output_failures_hold_instead_of_easing(
    reason: str, finish_reason: str | None, bad: int, action: str
) -> None:
    record = _only(
        _report(
            _trials("critical_path_scheduling", 0, bad, reason=reason, finish_reason=finish_reason),
            _trials("critical_path_scheduling", 0, 20 - bad),
        )
    )
    assert (record["band"], record["action"]) == ("collapsed", action)
    if action == "hold":
        assert (record["changes"], record["confidence"]) == ([], "low")
        assert (record["rungs_requested"], record["ladder_exhausted"]) == (0, False)
        assert f"{bad} of 20 failures are output problems" in record["notes"][0]
        assert "--max-tokens" in record["notes"][0] and "answer format" in record["notes"][0]
    else:
        assert record["notes"] == []


def test_truncation_count_ignores_infrastructure_errors() -> None:
    record = _only(_report(_trials("step_precedence", 0, 10, infra=10, finish_reason="length")))
    assert "10 of 10 failures are output problems (10 hit" in record["notes"][1]


def test_unclassified_motifs_are_skipped_with_a_warning() -> None:
    unclassified = _trials("skip", 1, 3)
    unclassified[0].motif = unclassified[1].motif = "other"
    unclassified[2].motif = None
    result = cal.calibrate_batch(_report(_trials("fan_in", 10, 20), unclassified))
    assert [rec["name"] for rec in result["slices"]] == ["fan_in"]
    text = " ".join(result["warnings"])
    assert "Skipped 2 MacroDAG trial(s) that eval-pilot labelled 'other'" in text
    assert "Skipped 1 MacroDAG trial(s) that eval-pilot labelled 'unknown'" in text


def test_measurement_mismatch_warnings() -> None:
    report = _report(_trials("fan_out", 10, 20, level=2))
    # The reuse warning is always present; matched settings add nothing to it.
    (reuse,) = cal.calibrate_batch(report, {"levels": [2], **_EXPLICIT})["warnings"]
    assert "one recommendation per re-evaluated checkpoint" in reuse
    assert "fixed held-out set" in reuse
    report["require_unsat_cert"] = False
    text = " ".join(cal.calibrate_batch(report)["warnings"])
    assert reuse in text
    assert "prose level(s) 2 but batches use levels 0,1,2" in text
    assert "bridge_mode explicit" in text
    assert "--require-unsat-cert" in text


# ---------------------------------------------------------------------------
# Malformed input
# ---------------------------------------------------------------------------


def _set(path: str, value: Any) -> Callable[[dict[str, Any]], None]:
    def mutate(report: dict[str, Any]) -> None:
        *parents, leaf = path.split("/")
        node: Any = report
        for key in parents:
            node = node[int(key) if isinstance(node, list) else key]
        node[int(leaf) if isinstance(node, list) else leaf] = value

    return mutate


_BUCKET = "summary/by_theory/step_precedence"


@pytest.mark.parametrize(
    ("path", "value", "match"),
    [
        ("summary", None, "missing 'summary'"),
        ("summary/by_theory", [], "by_theory"),
        ("summary/macro_dag_yield", None, "by_motif"),
        ("summary/by_theory/other", {}, "cannot generate: .'other'"),
        ("summary/macro_dag_yield/by_motif/made_up", {}, "made_up"),
        (_BUCKET, 3, "must be an object"),
        (f"{_BUCKET}/total_trials", True, "invalid counts"),
        (f"{_BUCKET}/passed_trials", 21, "invalid counts"),
        (f"{_BUCKET}/pass_rate", float("nan"), "pass_rate"),
        (f"{_BUCKET}/pass_rate", 10**400, "pass_rate"),
        (f"{_BUCKET}/pass_rate", None, "pass_rate"),
        (f"{_BUCKET}/pass_rate", 0.9, "does not match"),
        ("trials", None, "no 'trials' list"),
        ("trials", [], "trials show"),
        ("trials/0", "x", "must be an object"),
        ("trials/0/kind", ["weird"], "kind"),
        ("trials/0/passed", 1, "passed or level"),
        ("trials/0/passed", False, "trials show"),
        ("summary/by_theory", {}, "absent from the summary"),
        ("trials/0/reason", "receiver_error: x", "marked passed"),
        ("trials/0/reason", 3, "string or null"),
        ("oracle", True, "oracle"),
        ("bridge_mode", ["explicit"], "bridge_mode"),
    ],
)
def test_malformed_reports_are_refused(path: str, value: Any, match: str) -> None:
    report = _report(_trials("step_precedence", 10, 20))
    _set(path, value)(report)
    with pytest.raises(cal.CalibrationError, match=match):
        cal.calibrate_batch(report)


def test_unusable_reports_are_refused() -> None:
    for report in (None, [], "x", {}, {"ok": False, "message": "boom"}):
        with pytest.raises(cal.CalibrationError):
            cal.calibrate_batch(report)
    for report in (_report(), _report(_trials("weighted_exclusion", 0, 0, infra=20))):
        with pytest.raises(cal.CalibrationError, match="no usable slices"):
            cal.calibrate_batch(report)


def test_invalid_settings_are_refused() -> None:
    report = _report(_trials("step_precedence", 10, 20))
    for current in (
        {"nope": 1},
        {"size_profile": "huge"},
        {"slack_range": [2, 0]},
        {"slack_range": [0, True]},
        {"slack_range": [0, 1, 2]},
        {"deficit_range": [0, 1]},
        {"levels": [3]},
        {"levels": "0,1"},
        {"bridge_modes": []},
        {"pairs_per_theory": 0},
        {"require_unsat_cert": 1},
        {"max_prompt_chars": 0},
        {"prompt_style": "poem"},
    ):
        with pytest.raises(cal.CalibrationError):
            cal.calibrate_batch(report, current)


# ---------------------------------------------------------------------------
# Build manifests, and round trips through the real eval-pilot and builder
# ---------------------------------------------------------------------------


def _manifest(**changes: Any) -> dict[str, Any]:
    """Return a manifest-shaped payload that records what the builder records."""
    settings = cal.default_settings()
    for key in ("max_attempts_per_pair", "pairs_per_theory", "pairs_per_motif"):
        del settings[key]
    counts = {"single_theory:step_precedence": 4}
    payload = {**settings, "mode": "training", "counts_by_slice": counts, **changes}
    return json.loads(json.dumps(payload))


# (manifest key, recorded value, value expected in the emitted config)
_MANIFEST_CASES: list[tuple[str, Any, Any]] = [
    ("seed", 7, 7),
    ("slack_range", [1, 2], "1,2"),
    ("deficit_range", [2, 2], "2,2"),
    ("levels", [1], "1"),
    ("themes", ["logistics", "server_ops"], "logistics,server_ops"),
    ("bridge_modes", ["latent"], "latent"),
    ("shard_size", 9, 9),
    ("format", "json", "json"),
    ("check_nontriviality", False, False),
    ("include_rlvr_fields", True, True),
    ("export_format", "sft_chat", "sft_chat"),
    ("twin_split", "separate_shards", "separate_shards"),
    ("require_unsat_cert", False, False),
    ("prompt_style", "reasoning_json", "reasoning_json"),
    ("size_profile", "default", "default"),
    ("max_prompt_chars", 9000, 9000),
    ("counts_by_slice", {"single_theory:step_precedence": 6}, None),
]


@pytest.mark.parametrize(("key", "value", "emitted"), _MANIFEST_CASES)
def test_each_manifest_setting_reaches_the_command(key: str, value: Any, emitted: Any) -> None:
    current = cal.settings_from_manifest(_manifest(**{key: value}))
    result = cal.calibrate_batch(_report(_trials("step_precedence", 10, 20)), current)
    if key == "counts_by_slice":
        key, emitted = "pairs_per_theory", 3
    assert result["batches"][0]["config"][key] == emitted
    _assert_batches_valid(result)


def test_every_manifest_setting_is_covered() -> None:
    assert {key for key, _, _ in _MANIFEST_CASES} | {"mode"} == set(_manifest())


def test_malformed_build_manifests_are_refused() -> None:
    no_profile = _manifest()
    del no_profile["size_profile"]
    for manifest in (
        [],
        no_profile,
        _manifest(mode="benchmark"),
        _manifest(counts_by_slice=None),
        _manifest(counts_by_slice={"single_theory:a": 4, "single_theory:b": 6}),
        _manifest(counts_by_slice={"macro_dag:a": 3}),
        _manifest(counts_by_slice={"macro_dag:a": 0}),
        _manifest(counts_by_slice={"macro_dag:a": [4]}),
        _manifest(counts_by_slice={"macro_dag:a": 4, "macro_dag:b": {}}),
    ):
        with pytest.raises(cal.CalibrationError, match="build manifest"):
            cal.settings_from_manifest(manifest)


def test_max_prompt_chars_is_dropped_only_for_motif_batches() -> None:
    result = cal.calibrate_batch(
        _report(_trials("weighted_exclusion", 10, 20), _trials("skip", 10, 20)),
        {"max_prompt_chars": 9000},
    )
    assert _config(result, "weighted_exclusion")["max_prompt_chars"] == 9000
    assert "max_prompt_chars" not in _config(result, "skip")
    assert any("max_prompt_chars" in msg for msg in result["warnings"])
    _assert_batches_valid(result)


def test_real_pilot_report_round_trip() -> None:
    items = [
        item
        for item in pilot.load_canonical_suite(level=1, eval_suite="all")
        if item.theory in ("step_precedence", "weighted_exclusion")
        or item.motif in ("fan_out", "linear_2")
    ]
    responses: dict[str, Any] = {}
    for item in items:
        if item.theory == "step_precedence":
            responses[item.item_id] = {"error": "rate limited"}
        elif item.motif == "fan_out":
            responses[item.item_id] = "not json"
        else:
            responses[item.item_id] = pilot.build_oracle_response(item)
    report = pilot.run_pilot(items, "test/model", responses=responses)
    result = cal.calibrate_batch(report, min_trials=2)
    assert {rec["name"]: (rec["band"], rec["action"]) for rec in result["slices"]} == {
        "step_precedence": ("insufficient_data", "hold"),
        "weighted_exclusion": ("saturated", "harden"),
        "fan_out": ("collapsed", "hold"),
        "linear_2": ("saturated", "harden"),
    }
    assert _slice(result, "step_precedence")["infra_error_trials"] == 2
    _assert_batches_valid(result)
    with pytest.raises(cal.CalibrationError, match="oracle"):
        cal.calibrate_batch(pilot.run_pilot(items[:2], "oracle", oracle=True))


def test_documented_loop_evaluates_built_specs(tmp_path: Path) -> None:
    """Build, extract record["spec"], evaluate those files, calibrate from the manifest."""
    result = cal.calibrate_batch(
        _report(_trials("critical_path_scheduling", 4, 20), _trials("diamond", 0, 20)),
        {"pairs_per_theory": 5, "pairs_per_motif": 5, "seed": 7},
        output_root=str(tmp_path / "next"),
    )
    assert len(result["batches"]) == 2
    for batch in result["batches"]:
        assert builder.main(batch["argv"][4:]) == 0
        out = Path(batch["config"]["output_dir"])
        manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        assert list(manifest["counts_by_slice"]) == batch["slices"]
        specs = tmp_path / batch["batch_id"]
        specs.mkdir()
        for line in (out / "shard_0000.jsonl").read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            path = specs / f"{record['record_id']}.json"
            path.write_text(json.dumps(record["spec"]), encoding="utf-8")
        responses = tmp_path / "responses.json"
        responses.write_text(
            json.dumps({path.stem: '{"sat": true}' for path in specs.iterdir()}), encoding="utf-8"
        )
        report_path = tmp_path / f"{batch['batch_id']}.json"
        args = [str(specs), "--responses-file", str(responses), "-o", str(report_path)]
        assert pilot.main(args) == 0
        current = cal.settings_from_manifest(manifest)
        again = cal.calibrate_batch(json.loads(report_path.read_text(encoding="utf-8")), current)
        assert [rec["slice"] for rec in again["slices"]] == batch["slices"]
        assert again["slices"][0]["valid_trials"] == 10
        for key in ("size_profile", "slack_range", "deficit_range", "bridge_modes", "seed"):
            val = again["current_settings"][key]
            text = ",".join(map(str, val)) if isinstance(val, list) else val
            assert text == batch["config"][key]


# ---------------------------------------------------------------------------
# Determinism and CLI
# ---------------------------------------------------------------------------


def test_output_is_deterministic_and_order_independent() -> None:
    report = _report(
        _trials("skip", 20, 20),
        _trials("weighted_exclusion", 0, 20),
        _trials("pair_exclusion", 16, 20),
    )
    first = cal.calibrate_batch(copy.deepcopy(report))
    report["summary"]["by_theory"] = dict(reversed(report["summary"]["by_theory"].items()))
    report["trials"].reverse()
    report["generated_at"] = "2030-01-01T00:00:00+00:00"
    assert json.dumps(cal.calibrate_batch(report)) == json.dumps(first)
    names = [rec["name"] for rec in first["slices"]]
    assert names == ["weighted_exclusion", "pair_exclusion", "skip"]


def test_printed_commands_survive_the_shell() -> None:
    root = "out/b $(id) `id` ;'q\" caf\u00e9 *"
    result = cal.calibrate_batch(_report(_trials("skip", 10, 20)), output_root=root)
    (command,) = [line for line in cal.render_text(result).splitlines() if "--output-dir" in line]
    (batch,) = result["batches"]
    assert f"--output-dir={root}/batch_01" in batch["argv"]
    assert shlex.split(command) == batch["argv"]


def _run_cli(*args: str, **env: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "cspgen", "calibrate-batch", *args],
        cwd=_REPO_ROOT,
        capture_output=True,
        encoding="utf-8",
        env={**os.environ, "PYTHONIOENCODING": "utf-8", **env},
        check=False,
    )


@pytest.fixture
def report_path(tmp_path: Path) -> Path:
    path = tmp_path / "report.json"
    path.write_text(json.dumps(_report(_trials("step_precedence", 10, 20))), encoding="utf-8")
    return path


def test_cli_json_text_and_output(tmp_path: Path) -> None:
    report = _report(_trials("critical_path_scheduling", 20, 20, level=2))
    report["model"] = "caf\u00e9/model"
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    out = tmp_path / "deep" / "next.json"

    proc = _run_cli(str(path), "--levels", "2", "--slack-range", "0,1", "-o", str(out), "--json")
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.isascii()
    payload = json.loads(proc.stdout)
    assert json.loads(out.read_text(encoding="utf-8")) == payload
    assert _changes(payload["slices"][0]) == {"size_profile": "default", "slack_range": [0, 0]}
    assert payload["batches"][0]["config"]["levels"] == "2"
    assert len(payload["warnings"]) == 1

    root = str(tmp_path / "caf\u00e9")
    text = _run_cli(str(path), "--output-root", root)
    assert text.returncode == 0
    assert "size_profile eval_matched -> default" in text.stdout
    assert f"--output-dir={root}/batch_01" in text.stdout
    # A terminal that cannot show the path gets an error, not an altered command.
    text = _run_cli(str(path), "--output-root", root, PYTHONIOENCODING="ascii")
    assert (text.returncode, text.stdout) == (1, "")
    assert text.stderr.startswith("Error: ")


def test_cli_build_manifest_flags_and_warnings(
    report_path: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest = tmp_path / "manifest.json"
    base = [str(report_path), "--build-manifest", str(manifest), "--json"]

    def run(*extra: str, **changes: Any) -> tuple[dict[str, Any], str]:
        manifest.write_text(json.dumps(_manifest(**changes)), encoding="utf-8")
        assert cal.main([*base, *extra]) == 0
        payload = json.loads(capsys.readouterr().out)
        return payload["batches"][0]["config"], " ".join(payload["warnings"])

    config, warnings = run(size_profile="default", seed=5)
    assert (config["size_profile"], config["seed"]) == ("default", 5)
    assert "new --seed" in warnings
    lost = "does not record pairs_per_motif=2, max_attempts_per_pair=80; builder defaults"
    assert lost in warnings
    assert "no records for" not in warnings

    flags = ("--seed", "6", "--size-profile", "eval_matched", "--pairs-per-motif", "3")
    config, warnings = run(*flags, size_profile="default")
    assert (config["size_profile"], config["seed"]) == ("eval_matched", 6)
    assert "new --seed" not in warnings
    assert "does not record max_attempts_per_pair=80; builder defaults" in warnings


def _built(*counts: str, **changes: Any) -> dict[str, Any]:
    return _manifest(counts_by_slice=dict.fromkeys(counts, 4), **changes)


def test_each_slice_moves_from_the_settings_of_its_own_manifest() -> None:
    """Regression: one manifest's settings were applied to slices that it did not build."""
    critical, weighted = "critical_path_scheduling", "weighted_exclusion"
    manifests = [
        _built(f"single_theory:{weighted}", "macro_dag:skip", bridge_modes=["latent"]),
        _built(f"single_theory:{critical}", size_profile="default", slack_range=[0, 1]),
    ]
    report = _report(
        _trials(critical, 16, 20), _trials(weighted, 16, 20), _trials("skip", 10, 20)
    )
    for order in (manifests, manifests[::-1]):
        result = cal.calibrate_batch(report, built=cal.settings_by_slice(order, {"seed": 9}))
        assert _changes(_slice(result, critical)) == {"size_profile": "frontier"}
        assert _config(result, critical)["slack_range"] == "0,1"
        assert _changes(_slice(result, weighted)) == {"size_profile": "default"}
        assert _config(result, weighted)["slack_range"] == "0,2"
        assert _config(result, "skip")["bridge_modes"] == "latent"
        assert _slice(result, critical)["current_settings"] == {
            "size_profile": "default", "slack_range": [0, 1], "deficit_range": [1, 2],
            "bridge_modes": ["explicit", "latent"],
        }
        # Only the settings that all slices share are reported once for the whole run.
        assert result["current_settings"]["seed"] == 9
        assert not {"size_profile", "slack_range", "bridge_modes"} & set(result["current_settings"])
        _assert_batches_valid(result)


def test_slices_with_equal_settings_from_two_manifests_share_a_batch() -> None:
    """Each manifest can record only one of the pair counts; the other must not split them."""
    built = cal.settings_by_slice([
        _manifest(counts_by_slice={"single_theory:step_precedence": 10}),
        _manifest(counts_by_slice={"macro_dag:skip": 6}),
    ])
    report = _report(_trials("step_precedence", 10, 20), _trials("skip", 10, 20))
    (batch,) = cal.calibrate_batch(report, built=built)["batches"]
    assert (batch["config"]["pairs_per_theory"], batch["config"]["pairs_per_motif"]) == (5, 3)


def test_slices_without_a_manifest_are_held_and_not_built() -> None:
    built = cal.settings_by_slice([_built("single_theory:step_precedence")])
    report = _report(_trials("step_precedence", 10, 20), _trials("weighted_exclusion", 20, 20))
    result = cal.calibrate_batch(report, built=built)
    record = _slice(result, "weighted_exclusion")
    assert (record["band"], record["action"], record["changes"]) == ("saturated", "hold", [])
    assert (record["batch_id"], record["current_settings"]) == (None, None)
    assert "No build manifest covers this slice" in record["notes"][-1]
    assert [batch["slices"] for batch in result["batches"]] == [["single_theory:step_precedence"]]
    assert "weighted_exclusion" in cal.render_text(result)
    with pytest.raises(cal.CalibrationError, match="cover none of the slices"):
        cal.calibrate_batch(_report(_trials("skip", 10, 20)), built=built)


def test_built_slices_missing_from_the_report_are_carried_over() -> None:
    """Regression: these slices used to vanish from the next batch without a warning."""
    names = [f"single_theory:{name}" for name in builder.ALL_SINGLE_THEORIES]
    names += [f"macro_dag:{name}" for name in (*builder.MACRO_DAG_MOTIFS, "linear")]
    built = cal.settings_by_slice([_built(*names, size_profile="default")])
    result = cal.calibrate_batch(_report(_trials("step_precedence", 20, 20)), built=built)
    assert [rec["slice"] for rec in result["slices"]] == names
    _assert_batches_valid(result)
    assert _config(result, "step_precedence")["size_profile"] == "frontier"
    for record in result["slices"]:
        if record["name"] != "step_precedence":
            assert (record["action"], record["changes"], record["pass_rate"]) == ("hold", [], None)
            assert "not in this report" in record["notes"][0]
            assert _config(result, record["name"])["size_profile"] == "default"
    assert "linear_2" in _slice(result, "negative_scale")["notes"][1]


def test_measurement_warnings_ignore_slices_that_were_not_measured() -> None:
    built = cal.settings_by_slice([
        _built("single_theory:step_precedence", levels=[0]),
        _built("macro_dag:negative_scale", levels=[2]),
    ])
    report = _report(_trials("step_precedence", 10, 20))
    assert len(cal.calibrate_batch(report, built=built)["warnings"]) == 1


def test_ambiguous_or_unknown_manifest_slices_are_refused() -> None:
    twice = [_built("macro_dag:skip"), _built("macro_dag:skip", size_profile="default")]
    with pytest.raises(cal.CalibrationError, match="more than one build manifest"):
        cal.settings_by_slice(twice)
    with pytest.raises(cal.CalibrationError, match="unknown slice"):
        cal.settings_by_slice([_built("macro_dag:made_up")])
    built = cal.settings_by_slice(twice[:1])
    with pytest.raises(cal.CalibrationError, match="not both"):
        cal.calibrate_batch(_report(_trials("skip", 10, 20)), {"seed": 1}, built=built)


def test_cli_accepts_one_manifest_per_batch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    report = tmp_path / "report.json"
    report.write_text(
        json.dumps(_report(_trials("step_precedence", 10, 20), _trials("skip", 10, 20), _trials("fan_in", 10, 20))),
        encoding="utf-8",
    )
    args = [str(report), "--json"]
    assert cal.main(args) == 0
    assert "eval-pilot never reports negative_scale" in capsys.readouterr().out
    for idx, names in enumerate((["single_theory:step_precedence"], ["macro_dag:skip", "macro_dag:negative_scale"])):
        path = tmp_path / f"manifest_{idx}.json"
        path.write_text(json.dumps(_built(*names)), encoding="utf-8")
        args += ["--build-manifest", str(path)]
    assert cal.main(args) == 0
    payload = json.loads(capsys.readouterr().out)
    warnings = " ".join(payload["warnings"])
    assert "no records for macro_dag:fan_in, so" in warnings
    assert "no trials for macro_dag:negative_scale;" in warnings
    assert "never reports" not in warnings
    assert sorted(name for batch in payload["batches"] for name in batch["slices"]) == [
        "macro_dag:negative_scale", "macro_dag:skip", "single_theory:step_precedence",
    ]


def test_cli_warns_about_existing_output_directories(
    report_path: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cal, "builder_output_root", lambda: tmp_path)
    args = [str(report_path), "--json", "--output-root", "next"]
    assert cal.main(args) == 0
    assert "already exists" not in capsys.readouterr().out
    (tmp_path / "next" / "batch_01").mkdir(parents=True)
    assert cal.main(args) == 0
    warnings = json.loads(capsys.readouterr().out)["warnings"]
    assert any("already exists at next/batch_01" in msg for msg in warnings)


_NAN_REPORT = json.dumps({**_report(_trials("skip", 10, 20)), "cost": float("nan")}).encode()


@pytest.mark.parametrize(
    "content", [None, b"{", b"[]", b"\xff\xfe", _NAN_REPORT, b"[" * 200_000]
)
def test_cli_bad_files_fail_cleanly(
    content: bytes | None, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "report.json"
    if content is not None:
        path.write_bytes(content)
    assert cal.main([str(path), "--json"]) == 1
    envelope = json.loads(capsys.readouterr().out)
    assert (envelope["ok"], envelope["error_code"]) == (False, "INVALID_ARGS")
    assert cal.main([str(path)]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("Error: ")


def test_cli_invalid_flags_fail_without_touching_inputs(
    report_path: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(_manifest()), encoding="utf-8")
    link = tmp_path / "link.json"
    link.symlink_to(report_path)
    before = report_path.read_bytes(), manifest.read_bytes()
    for extra in (
        ["--levels", "x"],
        ["--levels", "5"],
        ["--bridge-modes", ""],
        ["--min-trials", "0"],
        ["--pairs-per-motif", "0"],
        ["--slack-range", "3,1"],
        ["--output-root", ""],
        ["--output", ""],
        ["--output", str(report_path)],
        ["--output", str(link)],
        ["--output", str(manifest)],
        ["--output", str(report_path / "x.json")],
    ):
        args = [str(report_path), "--build-manifest", str(manifest), "--json", *extra]
        assert cal.main(args) == 1, extra
        assert json.loads(capsys.readouterr().out)["error_code"] == "INVALID_ARGS"
    assert (report_path.read_bytes(), manifest.read_bytes()) == before


def test_cli_schema_matches_ladder_constants() -> None:
    proc = _run_cli("--schema")
    assert proc.returncode == 0
    stage = json.loads(proc.stdout)
    assert stage["name"] == "calibrate-batch"
    props = stage["input_schema"]["properties"]
    assert props["size_profile"]["enum"] == list(cal.SIZE_PROFILE_LADDER)
    assert props["min_trials"]["default"] == cal.DEFAULT_MIN_TRIALS
    # The builder and the ladder must know exactly the same profiles.
    assert set(_BUILDER_SCHEMA["size_profile"]["enum"]) == set(cal.SIZE_PROFILE_LADDER)


def test_settings_by_slice_is_order_independent_when_pair_counts_differ() -> None:
    """Differing pair counts across manifests must not make batch grouping depend on CLI order."""
    m1 = _manifest(counts_by_slice={"single_theory:step_precedence": 10})
    m2 = _manifest(counts_by_slice={"single_theory:weighted_exclusion": 20})
    m3 = _manifest(counts_by_slice={"macro_dag:skip": 6})
    report = _report(
        _trials("step_precedence", 10, 20),
        _trials("weighted_exclusion", 10, 20),
        _trials("skip", 10, 20),
    )
    results = [
        cal.calibrate_batch(report, built=cal.settings_by_slice(order))
        for order in ([m1, m2, m3], [m2, m1, m3], [m3, m2, m1])
    ]
    assert results[0] == results[1] == results[2]
    assert _config(results[0], "step_precedence")["pairs_per_theory"] == 5
    assert _config(results[0], "weighted_exclusion")["pairs_per_theory"] == 10
    assert _config(results[0], "skip")["pairs_per_motif"] == 3


def test_differing_non_knob_settings_appear_in_slice_current_settings() -> None:
    """Non-knob settings omitted from top-level current_settings must still appear per slice."""
    m_a = _built("single_theory:weighted_exclusion", max_prompt_chars=5000, seed=42, levels=[0, 1])
    m_b = _built("macro_dag:skip", max_prompt_chars=None, seed=43, levels=[2])
    report = _report(_trials("weighted_exclusion", 10, 20), _trials("skip", 10, 20))
    result = cal.calibrate_batch(report, built=cal.settings_by_slice([m_a, m_b]))
    for key in ("max_prompt_chars", "seed", "levels"):
        assert key not in result["current_settings"]
    w_settings = _slice(result, "weighted_exclusion")["current_settings"]
    s_settings = _slice(result, "skip")["current_settings"]
    assert (w_settings["max_prompt_chars"], w_settings["seed"], w_settings["levels"]) == (
        5000, 42, [0, 1]
    )
    assert (s_settings["max_prompt_chars"], s_settings["seed"], s_settings["levels"]) == (
        None, 43, [2]
    )


def test_swapped_per_slice_prose_level_mismatches_still_warn() -> None:
    """Complementary per-slice level mismatches must not cancel out in the global union."""
    built = cal.settings_by_slice([
        _built("single_theory:step_precedence", levels=[0]),
        _built("single_theory:weighted_exclusion", levels=[2]),
    ])
    report = _report(
        _trials("step_precedence", 10, 20, level=2),
        _trials("weighted_exclusion", 10, 20, level=0),
    )
    warnings = " ".join(cal.calibrate_batch(report, built=built)["warnings"])
    assert "Prose levels differ between report and batch" in warnings
    assert "single_theory:step_precedence" in warnings
    assert "single_theory:weighted_exclusion" in warnings


def test_output_problem_confidence_and_note_gating_across_bands() -> None:
    # in_band with all failures due to parse_error must report confidence="low" with note.
    in_band = _only(
        _report(
            _trials("step_precedence", 20, 20),
            _trials("step_precedence", 0, 20, reason="parse_error"),
        )
    )
    assert (in_band["band"], in_band["action"], in_band["confidence"]) == ("in_band", "hold", "low")
    assert "20 of 20 failures are output problems" in in_band["notes"][0]

    # saturated with 1/20 parse_error stays confident and does not emit the contradictory note.
    saturated = _only(
        _report(
            _trials("step_precedence", 19, 19),
            _trials("step_precedence", 0, 1, reason="parse_error"),
        )
    )
    assert (saturated["band"], saturated["action"], saturated["confidence"]) == (
        "saturated", "harden", "ok"
    )
    assert not any("says little about difficulty" in note for note in saturated["notes"])


@pytest.mark.parametrize("finish_reason", ["length", "max_tokens", "MAX_TOKENS"])
def test_truncation_recognizes_multi_provider_finish_reasons(finish_reason: str) -> None:
    record = _only(
        _report(_trials("critical_path_scheduling", 0, 20, reason="sat_mismatch", finish_reason=finish_reason))
    )
    assert (record["action"], record["confidence"]) == ("hold", "low")
    assert "20 of 20 failures are output problems (20 hit" in record["notes"][0]


@pytest.mark.parametrize("bad_motif", [0, False, [], {}])
def test_falsy_non_string_motif_is_rejected(bad_motif: Any) -> None:
    report = _report(_trials("skip", 10, 20))
    report["trials"][0]["motif"] = bad_motif
    with pytest.raises(cal.CalibrationError, match="motif must be a string or null"):
        cal.calibrate_batch(report)


def test_built_rejects_unknown_slice_keys_and_uncovered_does_not_mask_insufficient() -> None:
    report = _report(_trials("step_precedence", 2, 4), _trials("weighted_exclusion", 20, 20))
    with pytest.raises(cal.CalibrationError, match="unknown slice"):
        cal.calibrate_batch(
            report,
            built={"single_theory:step_precedence": {}, "single_theory:not_a_theory": {}},
        )
    result = cal.calibrate_batch(report, built={"single_theory:step_precedence": {}})
    assert any("No slice has enough valid trials" in msg for msg in result["warnings"])


def test_cli_help_renders_single_percent_signs() -> None:
    proc = _run_cli("--help")
    assert proc.returncode == 0
    assert "30%-70%" in proc.stdout
    assert "30%%" not in proc.stdout

