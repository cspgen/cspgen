"""
Golden suite for the pair_exclusion synthesizer.

Freezes (tier, L_min, N_paths) for a fixed set of (tau, n, seed) inputs.
Catches grade regressions -- e.g. a tighten/prune change that raises N_paths
from S-tier to A-tier, or a puzzle_grade change that silently reclassifies
a previously-passing seed.

Fixture: tests/theories/pair_exclusion/golden/pair_exclusion_golden.json (frozen regression pin).
Verify with: make golden-check THEORY=pair_exclusion.
"""

import json
from pathlib import Path

import pytest

from generators.pair_exclusion.backward_synthesizer import synthesize

_FIXTURE_PATH = Path(__file__).parent / "golden" / "pair_exclusion_golden.json"


def _load_entries():
    return json.loads(_FIXTURE_PATH.read_text())


def _entry_id(entry):
    p = entry["params"]
    npaths = p.get("target_N_paths", "*")
    lmin = p.get("target_L_min", "*")
    return (
        f"tau{p['target_tau']}_n{p['n_objects']}"
        f"_lmin{lmin}_npaths{npaths}_seed{p['seed']}"
    )


def _param(entry):
    return pytest.param(entry, id=_entry_id(entry))


@pytest.mark.golden
@pytest.mark.parametrize("entry", [_param(e) for e in _load_entries()])
def test_golden_synthesizer(entry):
    result = synthesize(**entry["params"])
    exp = entry["expected"]
    assert result is not None, (
        f"synthesize returned None for {entry['params']} -- "
        "update tests/theories/pair_exclusion/golden/pair_exclusion_golden.json only for intentional behavior changes"
    )
    assert result["L_min"] == exp["L_min"], (
        f"L_min mismatch: got {result['L_min']}, expected {exp['L_min']}"
    )
    assert result["N_paths"] == exp["N_paths"], (
        f"N_paths mismatch: got {result['N_paths']}, expected {exp['N_paths']}"
    )
    assert result["puzzle_grade"]["tier"] == exp["tier"], (
        f"tier mismatch: got {result['puzzle_grade']['tier']}, expected {exp['tier']}"
    )
