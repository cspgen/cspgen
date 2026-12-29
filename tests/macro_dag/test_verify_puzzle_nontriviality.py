"""Tests for tools/verify_puzzle.py --check-nontriviality and --allow-unpaired."""
from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from generators.critical_path_scheduling.backward_synthesizer import (
    synthesize_pair as synthesize_critical_path_pair,
)
from generators.step_precedence.backward_synthesizer import (
    synthesize as synthesize_step_precedence,
)
from scripts.macro_dag.synthesize_dag import synthesize_dag
from theories.base import load_theory
from theories.macro_dag import MacroDAG
from tools.verify_puzzle import _check_macro_dag_spec, _verify_macro_dag

_REPO_ROOT = Path(__file__).resolve().parents[2]
_VERIFY_SCRIPT = _REPO_ROOT / "tools" / "verify_puzzle.py"
_CONFIGS_DIR = _REPO_ROOT / "configs" / "macro_dag"
_BENCH_DIR = _REPO_ROOT / "generated" / "macro_dag"


def test_default_verify_puzzle_accepts_benchmark_twins_without_nontriviality() -> None:
    """Default verification stays strict and unchanged without --check-nontriviality."""
    bench_sat = _BENCH_DIR / "linear_t11_t12b_sat.json"
    spec = json.loads(bench_sat.read_text(encoding="utf-8"))
    assert _verify_macro_dag(spec, bench_sat) is True
    # Confirm this benchmark twin hits U_triv under opt-in Gate 4 [nontriviality-cliff]
    with pytest.raises(RuntimeError, match="Gate 4a failed"):
        _check_macro_dag_spec(spec, bench_sat, check_nontriviality=True)


@pytest.mark.parametrize(
    ("config_name", "slack", "deficit"),
    [
        ("linear_t11_t12b.json", 1, 1),       # pure scalar
        ("linear_t21_t22a.json", 1, 2),       # mixed structural + scalar
    ],
    ids=["pure_scalar", "mixed_structural_scalar"],
)
def test_check_nontriviality_passes_pure_and_mixed_training_twins(
    tmp_path: Path,
    config_name: str,
    slack: int,
    deficit: int,
) -> None:
    """--check-nontriviality passes pure-scalar and mixed structural/scalar MacroDAG pairs."""
    sat_str, unsat_str = synthesize_dag(
        str(_CONFIGS_DIR / config_name),
        name="nontriv_pair",
        seed=42,
        output_dir=tmp_path,
        mode="training",
        slack=slack,
        deficit=deficit,
        check_nontriviality=True,
    )
    sat_path, unsat_path = Path(sat_str), Path(unsat_str)
    sat_spec = json.loads(sat_path.read_text(encoding="utf-8"))
    unsat_spec = json.loads(unsat_path.read_text(encoding="utf-8"))

    assert _verify_macro_dag(sat_spec, sat_path, check_nontriviality=True) is True
    assert _verify_macro_dag(unsat_spec, unsat_path, check_nontriviality=True) is True


def test_check_nontriviality_rejects_trivial_sat_and_trivial_unsat_mutations(
    tmp_path: Path,
) -> None:
    """Gate 4a [sat-upper-cliff] rejects SAT bound >= U_triv and Gate 4b [unsat-lower-cliff] rejects UNSAT core bound < L_triv."""
    sat_str, unsat_str = synthesize_dag(
        str(_CONFIGS_DIR / "linear_t11_t12b.json"),
        name="mut_pair",
        seed=42,
        output_dir=tmp_path,
        mode="training",
        slack=1,
        deficit=1,
        check_nontriviality=True,
    )
    sat_path, unsat_path = Path(sat_str), Path(unsat_str)
    sat_spec = json.loads(sat_path.read_text(encoding="utf-8"))
    unsat_spec = json.loads(unsat_path.read_text(encoding="utf-8"))

    # 1. Mutate SAT sink u2:T1.2b budget to U_triv (Gate 4a [sat-upper-cliff] failure)
    th_t12b = load_theory("weighted_exclusion")
    u_triv_t12b = th_t12b.trivial_sat_bound(sat_spec["unit_specs"]["u2:T1.2b"])
    # Adjust edge offset so projected budget equals U_triv exactly
    delta_t12b = float(u_triv_t12b) - float(sat_spec["unit_specs"]["u2:T1.2b"]["budget"])
    bad_sat = copy.deepcopy(sat_spec)
    bad_sat["edges"][0]["offset"] = int(round(delta_t12b))
    bad_sat["unit_specs"]["u2:T1.2b"]["budget"] = float(
        sat_spec["formal_records"]["u1:T1.1"]["tau"] + int(round(delta_t12b))
    )
    with pytest.raises(RuntimeError, match="Gate 4a failed"):
        _check_macro_dag_spec(bad_sat, sat_path, check_nontriviality=True)

    # 2. Mutate UNSAT non-core SAT source u1:T1.1 k to U_triv (Gate 4a [sat-upper-cliff] failure inside UNSAT twin)
    th_t11 = load_theory("bipartite_vertex_cover")
    u_triv_t11 = th_t11.trivial_sat_bound(unsat_spec["unit_specs"]["u1:T1.1"])
    bad_unsat_noncore = copy.deepcopy(unsat_spec)
    bad_unsat_noncore["unit_specs"]["u1:T1.1"]["k"] = u_triv_t11
    with pytest.raises(RuntimeError, match="Gate 4a failed"):
        _check_macro_dag_spec(bad_unsat_noncore, unsat_path, check_nontriviality=True)

    # 3. Mutate UNSAT core sink u2:T2.2a in linear_t21_t22a so deadline < L_triv (Gate 4b [unsat-lower-cliff] failure)
    sat_m_str, unsat_m_str = synthesize_dag(
        str(_CONFIGS_DIR / "linear_t21_t22a.json"),
        name="mut_mixed",
        seed=42,
        output_dir=tmp_path,
        mode="training",
        slack=1,
        deficit=1,
        check_nontriviality=True,
    )
    unsat_m_path = Path(unsat_m_str)
    unsat_m = json.loads(unsat_m_path.read_text(encoding="utf-8"))
    th_t22a = load_theory("critical_path_scheduling")
    l_triv_t22a = int(th_t22a.trivial_unsat_bound(unsat_m["unit_specs"]["u2:T2.2a"]))
    # Lower deadline to l_triv - 1 (>= 1) and update stored formal_records so replay passes and Gate 4b [unsat-lower-cliff] triggers
    target_deadline = max(1, l_triv_t22a - 1)
    assert target_deadline < l_triv_t22a
    bad_unsat_core = copy.deepcopy(unsat_m)
    hops = bad_unsat_core["formal_records"]["u1:T2.1"]["longest_path_hops"]
    bad_unsat_core["edges"][0]["offset"] = target_deadline - hops
    bad_unsat_core["unit_specs"]["u2:T2.2a"]["deadline"] = target_deadline
    bad_unsat_core["formal_records"] = MacroDAG.from_edge_list(
        bad_unsat_core["edges"], bad_unsat_core["unit_specs"]
    ).run()
    with pytest.raises(RuntimeError, match="Gate 4b failed"):
        _check_macro_dag_spec(bad_unsat_core, unsat_m_path, check_nontriviality=True)


def test_allow_unpaired_semantics(tmp_path: Path) -> None:
    """Verify --allow-unpaired handles missing/null/nonexistent twin_path while still catching bad twins."""
    sat_src = _BENCH_DIR / "linear_t21_t22a_sat.json"
    base_spec = json.loads(sat_src.read_text(encoding="utf-8"))

    # Standalone with omitted twin_path
    omitted = copy.deepcopy(base_spec)
    omitted.pop("twin_path", None)
    omitted_path = tmp_path / "omitted.json"
    omitted_path.write_text(json.dumps(omitted), encoding="utf-8")
    assert _verify_macro_dag(omitted, omitted_path, allow_unpaired=False) is False
    assert _verify_macro_dag(omitted, omitted_path, allow_unpaired=True) is True

    # Standalone with twin_path=None
    null_twin = copy.deepcopy(base_spec)
    null_twin["twin_path"] = None
    null_path = tmp_path / "null_twin.json"
    null_path.write_text(json.dumps(null_twin), encoding="utf-8")
    assert _verify_macro_dag(null_twin, null_path, allow_unpaired=False) is False
    assert _verify_macro_dag(null_twin, null_path, allow_unpaired=True) is True

    # Standalone whose twin_path file is absent on disk
    absent_path = tmp_path / "absent.json"
    absent_path.write_text(json.dumps(base_spec), encoding="utf-8")
    assert _verify_macro_dag(base_spec, absent_path, allow_unpaired=False) is False
    assert _verify_macro_dag(base_spec, absent_path, allow_unpaired=True) is True

    # Even with allow_unpaired=True, an existing twin file with SAME polarity or missing 'sat' fails
    bad_twin = copy.deepcopy(base_spec)
    (tmp_path / base_spec["twin_path"]).write_text(json.dumps(bad_twin), encoding="utf-8")
    assert _verify_macro_dag(base_spec, absent_path, allow_unpaired=True) is False

    missing_sat_twin = copy.deepcopy(base_spec)
    missing_sat_twin.pop("sat")
    (tmp_path / base_spec["twin_path"]).write_text(json.dumps(missing_sat_twin), encoding="utf-8")
    assert _verify_macro_dag(base_spec, absent_path, allow_unpaired=True) is False

    # Empty/whitespace twin_path rejected when allow_unpaired=False, accepted when True
    blank_twin = copy.deepcopy(base_spec)
    blank_twin["twin_path"] = "   "
    blank_path = tmp_path / "blank_twin.json"
    blank_path.write_text(json.dumps(blank_twin), encoding="utf-8")
    assert _verify_macro_dag(blank_twin, blank_path, allow_unpaired=False) is False
    assert _verify_macro_dag(blank_twin, blank_path, allow_unpaired=True) is True


def test_verify_puzzle_cli_flags_macro_dag_and_single_unit(tmp_path: Path) -> None:
    """CLI --check-nontriviality and --allow-unpaired work for MacroDAG and single-unit specs."""
    sat_str, unsat_str = synthesize_dag(
        str(_CONFIGS_DIR / "linear_t21_t22a.json"),
        name="cli_pair",
        seed=42,
        output_dir=tmp_path,
        mode="training",
        slack=1,
        deficit=2,
        check_nontriviality=True,
    )
    # Paired CLI --check-nontriviality passes
    ok_pair = subprocess.run(
        [sys.executable, str(_VERIFY_SCRIPT), "--check-nontriviality", sat_str, unsat_str],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok_pair.returncode == 0, ok_pair.stderr

    # Standalone copy without twin fails normally, passes with --allow-unpaired --check-nontriviality
    standalone = json.loads(Path(sat_str).read_text(encoding="utf-8"))
    standalone["twin_path"] = None
    standalone_path = tmp_path / "standalone_train_sat.json"
    standalone_path.write_text(json.dumps(standalone), encoding="utf-8")

    fail_unpaired = subprocess.run(
        [sys.executable, str(_VERIFY_SCRIPT), "--check-nontriviality", str(standalone_path)],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert fail_unpaired.returncode == 1

    ok_unpaired = subprocess.run(
        [
            sys.executable,
            str(_VERIFY_SCRIPT),
            "--allow-unpaired",
            "--check-nontriviality",
            str(standalone_path),
        ],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok_unpaired.returncode == 0, ok_unpaired.stderr

    # Single-unit specs with --check-nontriviality: SAT passes, UNSAT passes, trivial SAT/UNSAT fail, structural passes
    single_sat, single_unsat = synthesize_critical_path_pair(
        target_n=6,
        target_critical_path_min=4,
        target_critical_path_max=4,
        seed=42,
        slack=1,
        deficit=1,
        check_nontriviality=True,
    )
    single_path = tmp_path / "single_ok.json"
    single_path.write_text(json.dumps(single_sat), encoding="utf-8")
    ok_single = subprocess.run(
        [sys.executable, str(_VERIFY_SCRIPT), "--check-nontriviality", str(single_path)],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok_single.returncode == 0, ok_single.stderr

    single_unsat_path = tmp_path / "single_unsat_ok.json"
    single_unsat_path.write_text(json.dumps(single_unsat), encoding="utf-8")
    ok_single_unsat = subprocess.run(
        [sys.executable, str(_VERIFY_SCRIPT), "--check-nontriviality", str(single_unsat_path)],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok_single_unsat.returncode == 0, ok_single_unsat.stderr

    trivial_single = copy.deepcopy(single_sat)
    trivial_single["deadline"] = sum(trivial_single["durations"].values())
    trivial_path = tmp_path / "single_trivial.json"
    trivial_path.write_text(json.dumps(trivial_single), encoding="utf-8")
    fail_single = subprocess.run(
        [sys.executable, str(_VERIFY_SCRIPT), "--check-nontriviality", str(trivial_path)],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert fail_single.returncode == 1
    assert "Gate 4a failed" in fail_single.stderr

    trivial_unsat = copy.deepcopy(single_unsat)
    l_triv_single = int(
        load_theory("critical_path_scheduling").trivial_unsat_bound(trivial_unsat)
    )
    trivial_unsat["deadline"] = max(1, l_triv_single - 1)
    assert trivial_unsat["deadline"] < l_triv_single
    trivial_unsat_path = tmp_path / "single_trivial_unsat.json"
    trivial_unsat_path.write_text(json.dumps(trivial_unsat), encoding="utf-8")
    fail_single_unsat = subprocess.run(
        [sys.executable, str(_VERIFY_SCRIPT), "--check-nontriviality", str(trivial_unsat_path)],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert fail_single_unsat.returncode == 1
    assert "Gate 4b failed" in fail_single_unsat.stderr

    # Structural single-unit spec is skipped cleanly under --check-nontriviality
    struct_single = synthesize_step_precedence(target_n=4, target_N_ord=1, seed=42)
    struct_path = tmp_path / "struct_single.json"
    struct_path.write_text(json.dumps(struct_single), encoding="utf-8")
    ok_struct = subprocess.run(
        [sys.executable, str(_VERIFY_SCRIPT), "--check-nontriviality", str(struct_path)],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok_struct.returncode == 0, ok_struct.stderr
