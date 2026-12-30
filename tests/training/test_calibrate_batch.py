"""Tests for scripts/training/calibrate_batch.py."""

from __future__ import annotations

import copy
import json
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
from scripts.training._macro_dag_training_adapters import prepare_training_skeleton

_REPO_ROOT = Path(__file__).resolve().parents[2]
_BUILDER_SCHEMA: dict[str, Any] = next(
    s for s in STAGES if s["name"] == "build-training-batch"
)["input_schema"]["properties"]
# The builder gains "frontier" in a separate change. Until then the profile is the one
# emitted value it rejects; once it is accepted these helpers check it like any other.
_BUILDER_HAS_FRONTIER = cal.FRONTIER_SIZE_PROFILE in _BUILDER_SCHEMA["size_profile"]["enum"]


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
    args = list(argv[4:])
    frontier = f"--size-profile={cal.FRONTIER_SIZE_PROFILE}"
    if frontier in args and not _BUILDER_HAS_FRONTIER:
        args.remove(frontier)
        return {**vars(builder.build_parser().parse_args(args)), "size_profile": "frontier"}
    return vars(builder.build_parser().parse_args(args))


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
            if "enum" in prop and (_BUILDER_HAS_FRONTIER or val != cal.FRONTIER_SIZE_PROFILE):
                assert val in prop["enum"]
        assert (config["pairs_per_theory"] == 0) == ("theories" not in config)
        assert (config["pairs_per_motif"] == 0) == ("motifs" not in config)
        assert batch["argv"][:4] == ["python3", "-m", "cspgen", "build-training-batch"]
        parsed = _parse_with_builder(batch["argv"])
        for key, val in config.items():
            got = parsed[key]
            assert (",".join(map(str, got)) if isinstance(got, tuple) else got) == val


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
        (30, 100, "in_band"),
        (3, 10, "in_band"),
        (7, 10, "in_band"),
        (70, 100, "in_band"),
        (71, 100, "above_band"),
        (90, 100, "above_band"),
        (9, 10, "above_band"),
        (91, 100, "saturated"),
        (100, 100, "saturated"),
        (9, 9, "insufficient_data"),
        (0, 0, "insufficient_data"),
    ],
)
def test_band_boundaries(passed: int, total: int, band: str) -> None:
    assert cal.classify_band(passed, total, 10) == band


def test_saturated_in_band_and_collapsed_theories() -> None:
    result = cal.calibrate_batch(
        _report(
            _trials("critical_path_scheduling", 20, 20),
            _trials("weighted_exclusion", 10, 20),
            _trials("bipartite_vertex_cover", 0, 20),
        )
    )
    assert _changes(_slice(result, "critical_path_scheduling")) == {
        "size_profile": "default",
        "slack_range": [0, 1],
    }
    held = _slice(result, "weighted_exclusion")
    assert (held["band"], held["action"], held["changes"]) == ("in_band", "hold", [])
    assert _config(result, "weighted_exclusion")["size_profile"] == "eval_matched"
    eased = _slice(result, "bipartite_vertex_cover")
    assert eased["action"] == "ease"
    # Already at the smallest size, so both rungs come from slack.
    assert _changes(eased) == {"slack_range": [2, 2]}
    assert len(result["batches"]) == 3
    _assert_batches_valid(result)


@pytest.mark.parametrize("name", [*builder.ALL_SINGLE_THEORIES, *builder.MACRO_DAG_MOTIFS])
@pytest.mark.parametrize("profile", cal.SIZE_PROFILE_LADDER)
def test_extreme_bands_move_at_least_as_far(name: str, profile: str) -> None:
    current = {"size_profile": profile, "bridge_modes": ["explicit"]}

    def applied(passed: int) -> int:
        result = cal.calibrate_batch(_report(_trials(name, passed, 20)), current)
        return _slice(result, name)["rungs_applied"]

    assert applied(0) >= applied(4)
    assert applied(20) >= applied(16)
    above = cal.climb_ladder("single_theory", "critical_path_scheduling", cal.default_settings(), 1, 1)
    top = cal.climb_ladder("single_theory", "critical_path_scheduling", cal.default_settings(), 1, 2)
    assert (above[1], top[1]) == (1, 2)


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
    assert held["theories"] == "weighted_exclusion"
    assert held["motifs"] == "hourglass"
    assert (held["pairs_per_theory"], held["pairs_per_motif"]) == (2, 2)
    assert _config(result, "diamond")["bridge_modes"] == "explicit"
    assert _config(result, "diamond")["pairs_per_theory"] == 0
    assert _config(result, "skip")["bridge_modes"] == "latent"
    assert _config(result, "step_precedence")["pairs_per_motif"] == 0
    _assert_batches_valid(result)


@pytest.mark.parametrize("theory", builder.STRUCTURAL_THEORIES)
def test_structural_theories_never_move_slack_or_deficit(theory: str) -> None:
    for passed in (0, 4, 16, 20):
        for profile in cal.SIZE_PROFILE_LADDER:
            result = cal.calibrate_batch(
                _report(_trials(theory, passed, 20)), {"size_profile": profile}
            )
            assert set(_changes(_slice(result, theory))) <= {"size_profile"}


@pytest.mark.parametrize(
    "theory", ["binary_clause_logic", "temporal_clause_logic", "pair_exclusion"]
)
def test_theories_with_equal_small_profiles_skip_the_no_op_rung(theory: str) -> None:
    report = _report(_trials(theory, 16, 20))
    record = _slice(cal.calibrate_batch(report), theory)
    assert _changes(record) == {"size_profile": "frontier"}
    assert record["ladder_exhausted"] is False

    # default -> eval_matched would change nothing, so easing is exhausted instead.
    eased = cal.calibrate_batch(_report(_trials(theory, 0, 20)), {"size_profile": "default"})
    record = _slice(eased, theory)
    assert (record["action"], record["changes"], record["rungs_applied"]) == ("exhausted", [], 0)
    assert "exhausted at its easiest end" in record["notes"][0]
    assert _config(eased, theory)["size_profile"] == "default"


def test_ladder_top_is_reported_as_exhausted() -> None:
    result = cal.calibrate_batch(
        _report(
            _trials("step_precedence", 20, 20),
            _trials("critical_path_scheduling", 20, 20),
            _trials("fan_out", 20, 20),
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
    _assert_batches_valid(result)


def test_partial_exhaustion_is_reported() -> None:
    record = _slice(
        cal.calibrate_batch(_report(_trials("binary_clause_logic", 20, 20))), "binary_clause_logic"
    )
    assert (record["action"], record["rungs_requested"], record["rungs_applied"]) == ("harden", 2, 1)
    assert record["ladder_exhausted"] is True


@pytest.mark.parametrize("name", [*builder.ALL_SINGLE_THEORIES, *builder.MACRO_DAG_MOTIFS])
@pytest.mark.parametrize("passed", [0, 4, 10, 16, 20])
def test_prose_levels_and_prompt_style_never_change(name: str, passed: int) -> None:
    for levels in ([0, 1, 2], [2], [0]):
        current = {"levels": levels, "prompt_style": "reasoning_json"}
        result = cal.calibrate_batch(_report(_trials(name, passed, 20, level=2)), current)
        assert result["current_settings"]["levels"] == levels
        for batch in result["batches"]:
            assert batch["config"]["levels"] == ",".join(map(str, levels))
            assert batch["config"]["prompt_style"] == "reasoning_json"
        changed = {chg["knob"] for rec in result["slices"] for chg in rec["changes"]}
        assert not changed & {"levels", "prompt_style"}


def test_prose_level_diagnostic_is_advisory_only() -> None:
    def notes(*groups: list[pilot.TrialRecord]) -> str:
        return " ".join(cal.calibrate_batch(_report(*groups))["slices"][0]["notes"])

    exhausted = notes(_trials("step_precedence", 0, 20, level=2))
    assert "Rerun eval-pilot at the single level 0" in exhausted
    mixed = notes(
        _trials("critical_path_scheduling", 0, 10, level=1),
        _trials("critical_path_scheduling", 0, 10, level=2),
    )
    assert "prose level(s) 1,2" in mixed
    assert "already used prose level 0" in notes(_trials("step_precedence", 0, 20, level=0))
    # Eased within the ladder at a single level: no diagnostic needed.
    assert notes(_trials("critical_path_scheduling", 0, 20, level=2)) == ""


# ---------------------------------------------------------------------------
# Ladder assumptions checked against the live builder
# ---------------------------------------------------------------------------

_SIZE_KEYS = {
    "bipartite_vertex_cover": "target_tau",
    "critical_path_scheduling": "target_n",
    "parallel_workflow_cover": "n",
    "weighted_exclusion": "target_cut_weight",
    "pair_exclusion": "n_objects",
    "step_precedence": "target_n",
    "binary_clause_logic": "n",
    "temporal_clause_logic": "n",
}


@pytest.fixture
def sampled_size(monkeypatch: pytest.MonkeyPatch) -> Callable[[str, str, int, int], float]:
    """Return a probe for the mean size parameter the builder requests from a synthesizer."""
    seen: list[float] = []

    def probe(theory: str, profile: str, slack: int, deficit: int) -> float:
        def record(**kwargs: Any) -> tuple[dict[str, Any], dict[str, Any]]:
            seen.append(float(kwargs[_SIZE_KEYS[theory]]))
            return {}, {}

        monkeypatch.setattr(builder, f"synthesize_{theory}_pair", record)
        seen.clear()
        rng = builder.random.Random(0)
        for _ in range(600):
            if theory in builder.SCALAR_THEORIES:
                builder._synthesize_scalar_theory_pair(
                    theory, rng, slack, deficit, check_nontriviality=True, size_profile=profile
                )
            else:
                builder._synthesize_structural_theory_pair(theory, rng, size_profile=profile)
        return mean(seen)

    return probe


@pytest.mark.parametrize("theory", builder.ALL_SINGLE_THEORIES)
@pytest.mark.parametrize(("slack", "deficit"), [(0, 1), (1, 1), (2, 1), (0, 2), (1, 2)])
def test_size_rungs_match_builder_sampling(
    theory: str,
    slack: int,
    deficit: int,
    sampled_size: Callable[[str, str, int, int], float],
) -> None:
    small = sampled_size(theory, "eval_matched", slack, deficit)
    large = sampled_size(theory, "default", slack, deficit)
    settings = cal.resolve_settings(
        {"slack_range": [slack, slack], "deficit_range": [deficit, deficit]}
    )
    is_rung = cal._size_rung_differs(theory, "eval_matched", "default", settings)
    assert is_rung == (large > small * 1.05), (small, large)


@pytest.mark.parametrize("theory", builder.SCALAR_THEORIES)
def test_range_knobs_do_not_shrink_the_instance(
    theory: str, sampled_size: Callable[[str, str, int, int], float]
) -> None:
    base = sampled_size(theory, "eval_matched", 1, 2)
    keeps_size = {
        "slack_range": sampled_size(theory, "eval_matched", 0, 2) > base * 0.95,
        "deficit_range": sampled_size(theory, "eval_matched", 1, 1) > base * 0.95,
    }
    for knob in cal._THEORY_RANGE_KNOBS.get(theory, ()):
        assert keeps_size[knob], (theory, knob)
    if theory in ("pair_exclusion", "parallel_workflow_cover"):
        assert not keeps_size["slack_range"]


def test_motif_deficit_caps_match_training_adapters() -> None:
    probes = [(1, 1), (1, 2), (2, 2), (1, 4), (3, 3)]
    for motif, caps in cal._MOTIF_DEFICIT_CAPS.items():
        skeletons = builder._MOTIF_SKELETONS[motif]
        assert len(caps) == len(skeletons)
        for idx, rel in enumerate(skeletons):
            path = _REPO_ROOT / rel
            raw = json.loads(path.read_text(encoding="utf-8"))
            if caps[idx] != 1:
                assert "t22a" in rel
            for value in probes:
                _, _, live = prepare_training_skeleton(
                    path, raw, sub_seed=0, slack_range=(0, 2), deficit_range=value
                )
                assert cal._effective_ranges("macro_dag", motif, value, len(caps))[idx] == live


def test_motif_moves_skip_clamped_deficits() -> None:
    record = _slice(
        cal.calibrate_batch(_report(_trials("hourglass", 20, 20)), {"bridge_modes": ["latent"]}),
        "hourglass",
    )
    assert record["action"] == "exhausted"
    current = {"bridge_modes": ["latent"], "deficit_range": [1, 4]}
    report = _report(_trials("fan_in", 16, 20))
    # fan_in clamps deficit to 2, so 1,4 -> 1,3 -> 1,2 would all build the same data.
    assert _changes(_slice(cal.calibrate_batch(report, current), "fan_in")) == {
        "deficit_range": [1, 1]
    }
    # One pair only reaches the first linear_2 skeleton, which ignores deficit.
    one_pair = {**current, "pairs_per_motif": 1}
    report = _report(_trials("linear_2", 16, 20))
    assert _slice(cal.calibrate_batch(report, one_pair), "linear_2")["action"] == "exhausted"


def test_bridge_ladder_order_and_single_pair() -> None:
    report = _report(_trials("diamond", 16, 20))
    explicit = {"bridge_modes": ["explicit"]}
    result = cal.calibrate_batch(report, explicit)
    assert _changes(_slice(result, "diamond")) == {"bridge_modes": ["explicit", "latent"]}
    result = cal.calibrate_batch(report, {**explicit, "pairs_per_motif": 1})
    assert _changes(_slice(result, "diamond")) == {"bridge_modes": ["latent"]}


# ---------------------------------------------------------------------------
# Data sufficiency, confidence, infrastructure errors
# ---------------------------------------------------------------------------


def test_insufficient_data_holds_settings() -> None:
    report = _report(_trials("step_precedence", 0, 4), _trials("weighted_exclusion", 20, 20))
    result = cal.calibrate_batch(report)
    record = _slice(result, "step_precedence")
    assert (record["band"], record["action"]) == ("insufficient_data", "hold")
    assert record["changes"] == []
    _assert_batches_valid(result)
    lowered = cal.calibrate_batch(report, min_trials=4)
    assert _slice(lowered, "step_precedence")["band"] == "collapsed"
    only = cal.calibrate_batch(_report(_trials("step_precedence", 0, 4)))
    assert any("No slice has enough valid trials" in msg for msg in only["warnings"])


def test_confidence_uses_the_wilson_interval() -> None:
    result = cal.calibrate_batch(
        _report(_trials("step_precedence", 20, 20), _trials("weighted_exclusion", 9, 10))
    )
    assert _slice(result, "step_precedence")["confidence"] == "ok"
    record = _slice(result, "weighted_exclusion")
    assert record["confidence"] == "low"
    assert record["pass_rate_ci95"] == pilot._wilson_ci(9, 10)


def test_api_errors_are_excluded_not_read_as_collapse() -> None:
    result = cal.calibrate_batch(
        _report(
            _trials("critical_path_scheduling", 10, 12, infra=100),
            _trials("weighted_exclusion", 0, 0, infra=20),
        )
    )
    record = _slice(result, "critical_path_scheduling")
    assert (record["valid_trials"], record["infra_error_trials"]) == (12, 100)
    assert (record["band"], record["action"]) == ("above_band", "harden")
    assert record["pass_rate_ci95"] == pilot._wilson_ci(10, 12)
    dead = _slice(result, "weighted_exclusion")
    assert (dead["band"], dead["pass_rate"], dead["changes"]) == ("insufficient_data", None, [])
    with pytest.raises(cal.CalibrationError, match="no usable slices"):
        cal.calibrate_batch(_report(_trials("weighted_exclusion", 0, 0, infra=20)))


@pytest.mark.parametrize("reason", ["missing_response", "invalid_response_entry"])
def test_missing_responses_are_infrastructure_errors(reason: str) -> None:
    groups = (_trials("step_precedence", 0, 20, reason=reason), _trials("skip", 10, 20))
    assert _slice(cal.calibrate_batch(_report(*groups)), "step_precedence")["valid_trials"] == 0


def test_format_failures_and_truncation_are_flagged() -> None:
    trials = _trials("step_precedence", 0, 20, reason="parse_error", finish_reason="length")
    notes = " ".join(cal.calibrate_batch(_report(trials))["slices"][0]["notes"])
    assert "20 of 20 failures are unparseable" in notes
    assert "completion token limit" in notes


def test_measurement_mismatch_warnings() -> None:
    report = _report(_trials("fan_out", 10, 20, level=2))
    matched = {"levels": [2], "bridge_modes": ["explicit"]}
    assert cal.calibrate_batch(report, matched)["warnings"] == []
    report["require_unsat_cert"] = False
    text = " ".join(cal.calibrate_batch(report)["warnings"])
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
    ("mutate", "match"),
    [
        (_set("summary", None), "missing 'summary'"),
        (_set("summary/by_theory", []), "by_theory"),
        (_set("summary/macro_dag_yield", None), "by_motif"),
        (_set("summary/by_theory/made_up", {}), "made_up"),
        (_set("summary/macro_dag_yield/by_motif/other", {}), "other"),
        (_set(_BUCKET, 3), "must be an object"),
        (_set(f"{_BUCKET}/total_trials", True), "invalid counts"),
        (_set(f"{_BUCKET}/total_trials", 20.0), "invalid counts"),
        (_set(f"{_BUCKET}/passed_trials", 21), "invalid counts"),
        (_set(f"{_BUCKET}/passed_trials", -1), "invalid counts"),
        (_set(f"{_BUCKET}/pass_rate", float("nan")), "pass_rate"),
        (_set(f"{_BUCKET}/pass_rate", float("inf")), "pass_rate"),
        (_set(f"{_BUCKET}/pass_rate", True), "pass_rate"),
        (_set(f"{_BUCKET}/pass_rate", 1.5), "pass_rate"),
        (_set(f"{_BUCKET}/pass_rate", 0.9), "does not match"),
        (_set(f"{_BUCKET}/pass_rate_ci95", [0.9, 1.0]), "ci95"),
        (_set(f"{_BUCKET}/pass_rate_ci95", [0.2, float("nan")]), "ci95"),
        (_set("trials", None), "no 'trials' list"),
        (_set("trials", []), "trials show"),
        (_set("trials/0", "x"), "must be an object"),
        (_set("trials/0/kind", "weird"), "kind"),
        (_set("trials/0/passed", 1), "passed or level"),
        (_set("trials/0/passed", False), "trials show"),
        (_set("trials/0/theory", "weighted_exclusion"), "absent from the summary"),
        (_set("trials/0/reason", "receiver_error: x"), "marked passed"),
        (_set("oracle", True), "oracle"),
        (_set("bridge_mode", ["explicit"]), "bridge_mode"),
    ],
)
def test_malformed_reports_are_refused(
    mutate: Callable[[dict[str, Any]], None], match: str
) -> None:
    report = _report(_trials("step_precedence", 10, 20))
    mutate(report)
    with pytest.raises(cal.CalibrationError, match=match):
        cal.calibrate_batch(report)


@pytest.mark.parametrize("report", [None, [], "x", 1, {}, {"ok": False, "message": "boom"}])
def test_non_reports_are_refused(report: Any) -> None:
    with pytest.raises(cal.CalibrationError):
        cal.calibrate_batch(report)


def test_empty_report_has_no_usable_slices() -> None:
    with pytest.raises(cal.CalibrationError, match="no usable slices"):
        cal.calibrate_batch(_report())


@pytest.mark.parametrize(
    "current",
    [
        {"nope": 1},
        {"size_profile": "huge"},
        {"slack_range": [2, 0]},
        {"slack_range": [0, True]},
        {"deficit_range": [0, 1]},
        {"levels": [3]},
        {"levels": "0,1"},
        {"bridge_modes": []},
        {"pairs_per_theory": 0},
        {"require_unsat_cert": 1},
        {"max_prompt_chars": 0},
        {"prompt_style": "poem"},
    ],
)
def test_invalid_settings_are_refused(current: dict[str, Any]) -> None:
    with pytest.raises(cal.CalibrationError):
        cal.calibrate_batch(_report(_trials("step_precedence", 10, 20)), current)


# ---------------------------------------------------------------------------
# Round trips through the real eval-pilot and builder
# ---------------------------------------------------------------------------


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
    bands = {rec["name"]: rec["band"] for rec in result["slices"]}
    assert bands == {
        "step_precedence": "insufficient_data",
        "weighted_exclusion": "saturated",
        "fan_out": "collapsed",
        "linear_2": "saturated",
    }
    assert _slice(result, "step_precedence")["infra_error_trials"] == 2
    _assert_batches_valid(result)
    with pytest.raises(cal.CalibrationError, match="oracle"):
        cal.calibrate_batch(pilot.run_pilot(items[:2], "oracle", oracle=True))


def test_emitted_batches_build_and_manifest_feeds_back(tmp_path: Path) -> None:
    result = cal.calibrate_batch(
        _report(
            _trials("bipartite_vertex_cover", 20, 20),
            _trials("critical_path_scheduling", 0, 20),
            _trials("linear_2", 0, 20),
        ),
        {"pairs_per_theory": 3, "seed": 7, "export_format": "rlvr", "require_unsat_cert": False},
        output_root=str(tmp_path),
    )
    _assert_batches_valid(result)
    for batch in result["batches"]:
        assert builder.main(batch["argv"][4:]) == 0
        config = batch["config"]
        path = Path(config["output_dir"]) / "manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        assert sorted(manifest["counts_by_slice"]) == sorted(
            batch["slices"]
        )
        recovered = cal.resolve_settings(cal.settings_from_manifest(manifest))
        for key in ("size_profile", "slack_range", "deficit_range", "bridge_modes", "levels"):
            val = recovered[key]
            assert (val if isinstance(val, str) else ",".join(map(str, val))) == config[key]
        assert (recovered["seed"], recovered["export_format"]) == (7, "rlvr")
        assert recovered["require_unsat_cert"] is False
        if "theories" in config:
            assert recovered["pairs_per_theory"] == 3


@pytest.mark.parametrize(
    "mutate",
    [
        lambda m: m.pop("size_profile"),
        lambda m: m.update(mode="benchmark"),
        lambda m: m.update(counts_by_slice=None),
        lambda m: m.update(counts_by_slice={"single_theory:a": 4, "single_theory:b": 6}),
        lambda m: m.update(counts_by_slice={"macro_dag:a": 3}),
    ],
)
def test_malformed_build_manifest_is_refused(mutate: Callable[[dict[str, Any]], Any]) -> None:
    manifest = {
        **{key: val for key, val in cal.default_settings().items()},
        "mode": "training",
        "counts_by_slice": {"single_theory:step_precedence": 4},
    }
    assert cal.settings_from_manifest(manifest)["pairs_per_theory"] == 2
    broken = copy.deepcopy(manifest)
    mutate(broken)
    with pytest.raises(cal.CalibrationError):
        cal.settings_from_manifest(broken)


def test_max_prompt_chars_is_dropped_only_for_motif_batches() -> None:
    result = cal.calibrate_batch(
        _report(_trials("weighted_exclusion", 10, 20), _trials("skip", 10, 20)),
        {"max_prompt_chars": 9000},
    )
    assert _config(result, "weighted_exclusion")["max_prompt_chars"] == 9000
    assert "max_prompt_chars" not in _config(result, "skip")
    assert any("max_prompt_chars" in msg for msg in result["warnings"])
    _assert_batches_valid(result)


# ---------------------------------------------------------------------------
# Determinism and CLI
# ---------------------------------------------------------------------------


def test_output_is_deterministic_and_order_independent() -> None:
    groups = [
        _trials("skip", 20, 20),
        _trials("weighted_exclusion", 0, 20),
        _trials("pair_exclusion", 16, 20),
    ]
    report = _report(*groups)
    first = cal.calibrate_batch(copy.deepcopy(report))
    report["summary"]["by_theory"] = dict(reversed(report["summary"]["by_theory"].items()))
    report["trials"].reverse()
    report["generated_at"] = "2030-01-01T00:00:00+00:00"
    assert json.dumps(cal.calibrate_batch(report)) == json.dumps(first)
    assert [rec["name"] for rec in first["slices"]] == [
        "weighted_exclusion",
        "pair_exclusion",
        "skip",
    ]


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "cspgen", "calibrate-batch", *args],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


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
    assert payload["warnings"] == []

    text = _run_cli(str(path))
    assert text.returncode == 0
    assert "size_profile eval_matched -> default" in text.stdout
    assert "python3 -m cspgen build-training-batch" in text.stdout


def test_cli_build_manifest_flags_override_and_warn(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    report = tmp_path / "report.json"
    report.write_text(json.dumps(_report(_trials("step_precedence", 10, 20))), encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    saved = {**cal.default_settings(), "mode": "training", "counts_by_slice": {}, "seed": 5}
    saved["size_profile"] = "default"
    manifest.write_text(json.dumps(saved), encoding="utf-8")

    base = [str(report), "--build-manifest", str(manifest), "--json"]
    assert cal.main(base) == 0
    payload = json.loads(capsys.readouterr().out)
    config = payload["batches"][0]["config"]
    assert (config["size_profile"], config["seed"]) == ("default", 5)
    assert any("new --seed" in msg for msg in payload["warnings"])

    assert cal.main([*base, "--seed", "6", "--size-profile", "eval_matched"]) == 0
    payload = json.loads(capsys.readouterr().out)
    config = payload["batches"][0]["config"]
    assert (config["size_profile"], config["seed"]) == ("eval_matched", 6)
    assert not any("new --seed" in msg for msg in payload["warnings"])


@pytest.mark.parametrize(
    "content", [None, b"{", b"[]", b"\xff\xfe", b'{"summary": NaN}', b"[" * 200_000]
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


def test_cli_invalid_flags_fail_cleanly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "report.json"
    path.write_text(json.dumps(_report(_trials("step_precedence", 10, 20))), encoding="utf-8")
    for extra in (
        ["--levels", "x"],
        ["--levels", "5"],
        ["--bridge-modes", ""],
        ["--min-trials", "0"],
        ["--pairs-per-motif", "0"],
        ["--slack-range", "3,1"],
        ["--output-root", ""],
        ["--output", str(tmp_path / "report.json" / "x.json")],
    ):
        assert cal.main([str(path), "--json", *extra]) == 1, extra
        assert json.loads(capsys.readouterr().out)["error_code"] == "INVALID_ARGS"


def test_cli_schema_matches_ladder_constants() -> None:
    proc = _run_cli("--schema")
    assert proc.returncode == 0
    stage = json.loads(proc.stdout)
    assert stage["name"] == "calibrate-batch"
    props = stage["input_schema"]["properties"]
    assert props["size_profile"]["enum"] == list(cal.SIZE_PROFILE_LADDER)
    assert props["min_trials"]["default"] == cal.DEFAULT_MIN_TRIALS
    # Every profile the builder accepts must have a place on the ladder.
    assert set(_BUILDER_SCHEMA["size_profile"]["enum"]) <= set(cal.SIZE_PROFILE_LADDER)
