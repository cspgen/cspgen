"""
Integration tests for generators/pair_exclusion/backward_synthesizer.py.

Goal: verify the generator round-trip -- that a certified output has the correct
target fields, correct certificates, and no residual target_ keys -- and that
the generator returns None when the target is infeasible within budget.
"""

import pytest

from generators.pair_exclusion import backward_synthesizer
from generators.pair_exclusion.backward_synthesizer import synthesize


def test_generator_round_trip():
    certified = synthesize(target_tau=1, n_objects=4, target_L_min=7, target_N_paths=2, seed=0)
    assert certified is not None
    assert certified["tau"] == 1
    assert certified["L_min"] == 7
    assert certified["N_paths"] == 2
    assert certified["sat_certificate"] == "SAT"
    assert certified["sat"] is True
    assert certified["unsat_certificate"] is None
    assert certified["semantics"] == {
        "capacity_excludes_escort": True,
        "escort_suppresses_predation_on_bank_and_boat": True,
        "predation_undirected": True,
    }
    assert not any(k.startswith("target_") for k in certified)


def test_generator_infeasible():
    # Catalog miss (no 999-path entry) falls through to planted loop, exhausting budget.
    assert synthesize(target_tau=1, n_objects=4, target_N_paths=999, budget=20, seed=1) is None


def test_generator_infeasible_tau_exceeds_max():
    # n_objects=4 -> 3 non-escort nodes -> max achievable tau = 1.
    # target_tau=2 is structurally impossible; synthesize must return None immediately.
    assert synthesize(target_tau=2, n_objects=4, budget=1000) is None


def test_generator_range_targets():
    # Verify [lo, hi] range matching on both L_min and N_paths.
    certified = synthesize(
        target_tau=1, n_objects=4,
        target_L_min=[5, 9], target_N_paths=[1, 5],
        budget=500, seed=7
    )
    assert certified is not None
    assert 5 <= certified["L_min"] <= 9
    assert 1 <= certified["N_paths"] <= 5


@pytest.mark.parametrize("bad_kwargs, match", [
    ({"target_tau": 0, "n_objects": 4}, "target_tau must be >= 1"),
    ({"target_tau": True, "n_objects": 4}, "target_tau must be >= 1"),
    ({"target_tau": 1, "n_objects": 1}, "n_objects must be >= 2"),
    ({"target_tau": 1, "n_objects": True}, "n_objects must be >= 2"),
    ({"target_tau": 1, "n_objects": 4, "budget": 0}, "budget must be >= 1"),
    ({"target_tau": 1, "n_objects": 4, "budget": True}, "budget must be >= 1"),
    ({"target_tau": 1, "n_objects": 4, "workers": True}, "workers must be >= 1"),
    ({"target_tau": 1, "n_objects": 4, "max_degree": True}, "max_degree must be >= 0"),
    ({"target_tau": 1, "n_objects": 4, "npaths_cap": True}, "npaths_cap must be >= 1"),
    ({"target_tau": 1, "n_objects": 4, "from_vector": (0,)*8, "vector_sample": True}, "mutually exclusive"),
])
def test_generator_boundary_validation_rejects(bad_kwargs, match):
    with pytest.raises(ValueError, match=match):
        synthesize(**bad_kwargs)


def test_catalog_terminal_rejection_does_not_reach_planted_loop(monkeypatch):
    """Confirm dispatcher stops on catalog rejection without falling through to planted loop."""
    # Inject sentinel directly: simulates _synthesize_from_catalog finding an entry
    # but rejecting it (e.g. gate failure after tighten).  This isolates the
    # dispatcher's sentinel-handling contract from catalog content.
    monkeypatch.setattr(backward_synthesizer, "_synthesize_from_catalog",
                        lambda *a, **kw: False)

    def _must_not_be_called(*args, **kwargs):
        raise AssertionError("_synthesize_planted_loop must not be called on catalog terminal rejection")
    monkeypatch.setattr(backward_synthesizer, "_synthesize_planted_loop", _must_not_be_called)

    result = synthesize(target_tau=1, n_objects=4, budget=10, seed=0)
    assert result is None


def test_generator_seeded_reproducibility():
    spec1 = synthesize(target_tau=1, n_objects=4, target_L_min=7, target_N_paths=2, seed=42)
    spec2 = synthesize(target_tau=1, n_objects=4, target_L_min=7, target_N_paths=2, seed=42)
    assert spec1 == spec2


def test_generator_does_not_mutate_global_rng():
    import random
    state_before = random.getstate()
    synthesize(target_tau=1, n_objects=4, target_L_min=7, target_N_paths=2, seed=42)
    state_after = random.getstate()
    assert state_before == state_after


def test_build_annotated_catalog_cross_check_disagreement_uses_n_cargo(monkeypatch):
    import networkx as nx

    from generators.pair_exclusion import build_annotated_catalog
    from theories.base import SolveResult

    G = nx.Graph([(0, 1), (1, 2)])
    mapping = {0: "A", 1: "B", 2: "C"}
    fake_nx = SolveResult(sat=False, model=None, formal_record={"tau": 1})
    monkeypatch.setattr(build_annotated_catalog, "solve_nx", lambda spec: fake_nx)
    with pytest.raises(RuntimeError, match="n=3"):
        build_annotated_catalog._build_entry(G, mapping, n_cargo=3, cross_check=True)


def test_missing_expected_catalog_raises_by_default(monkeypatch):
    from pathlib import Path

    orig_exists = Path.exists

    def _fake_exists(path_obj: Path) -> bool:
        if path_obj.name == "annotated_n4.json":
            return False
        return orig_exists(path_obj)

    monkeypatch.setattr(Path, "exists", _fake_exists)

    with pytest.raises(FileNotFoundError, match="annotated_n4.json"):
        backward_synthesizer._from_catalog(5, 1, None, None, 0)

    with pytest.raises(FileNotFoundError, match="annotated_n4.json"):
        synthesize(target_tau=1, n_objects=5, budget=5, seed=0)


def test_missing_expected_catalog_opt_in_fallback_warns_and_succeeds(monkeypatch, capsys):
    from pathlib import Path

    orig_exists = Path.exists

    def _fake_exists(path_obj: Path) -> bool:
        if path_obj.name == "annotated_n4.json":
            return False
        return orig_exists(path_obj)

    monkeypatch.setattr(Path, "exists", _fake_exists)

    entry = backward_synthesizer._from_catalog(
        5, 1, None, None, 0, allow_catalog_fallback=True
    )
    assert entry is None
    captured = capsys.readouterr()
    assert "annotated_n4.json not found" in captured.err
    assert "falling back to random sampling" in captured.err

    certified = synthesize(
        target_tau=1,
        n_objects=5,
        budget=10,
        seed=0,
        allow_catalog_fallback=True,
    )
    assert certified is not None
    assert certified["tau"] == 1


def test_out_of_range_catalog_does_not_raise_missing_error(monkeypatch):
    from pathlib import Path

    orig_exists = Path.exists

    def _fake_exists(path_obj: Path) -> bool:
        if path_obj.name == "annotated_n3.json":
            return False
        return orig_exists(path_obj)

    monkeypatch.setattr(Path, "exists", _fake_exists)
    assert backward_synthesizer._from_catalog(4, 1, None, None, 0) is None


@pytest.mark.parametrize("bad_flag", [1, 0, "yes", None])
def test_allow_catalog_fallback_rejects_non_bool(bad_flag):
    with pytest.raises(ValueError, match="allow_catalog_fallback must be a bool"):
        synthesize(
            target_tau=1,
            n_objects=4,
            budget=5,
            seed=0,
            allow_catalog_fallback=bad_flag,
        )
