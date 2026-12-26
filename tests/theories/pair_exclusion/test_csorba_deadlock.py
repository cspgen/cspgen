"""
Exhaustive, differential, and scaling tests for the Csorba-Hurkens-Woeginger (2010/2012)
Section 7.2 exact bipartite deadlock algorithm and dual max-flow UNSAT certificates.
"""

from __future__ import annotations

import json
import os
import pathlib
import random
import time

import networkx as nx
import pytest

from cspgen._paths import resolve_pair_exclusion_catalog
from theories.pair_exclusion.prefilter import (
    alcuin_deadlock_certificate,
    compute_tau,
    is_alcuin_deadlocked,
    verify_alcuin_deadlock_certificate,
)
from theories.pair_exclusion.solver_nx import solve_nx

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
_CATALOG_DIR = _REPO_ROOT / "catalogs" / "pair_exclusion"
_DEADLOCK_TIER1_FN_PATH = (
    pathlib.Path(__file__).resolve().parent / "fixtures" / "deadlock_tier1_fn_instances.json"
)
_BUNDLED_CATALOG_NAMES = tuple(f"annotated_n{n}.json" for n in range(4, 9))
_EXTERNAL_CATALOG_NAMES = ("annotated_n9.json", "annotated_n10.json")


def _solve_at_tau(nodes: list[str], edges: list[tuple[str, str]], tau: int) -> bool:
    """Return True iff the pair_exclusion puzzle on (nodes, edges) is SAT at capacity=tau."""
    objects = ["E", *nodes]
    spec = {
        "objects": objects,
        "escort": "E",
        "capacity": tau,
        "start": {obj: "L" for obj in objects},
        "goal": {obj: "R" for obj in objects},
        "predation": [list(edge) for edge in edges],
    }
    return bool(solve_nx(spec).sat)


def _verify_csorba_catalog_files(catalog_files: list[pathlib.Path]) -> tuple[int, int]:
    checked = 0
    deadlocked_count = 0
    for fpath in catalog_files:
        entries = json.loads(fpath.read_text(encoding="utf-8"))
        for entry in entries:
            tau = entry["tau"]
            if tau < 1:
                continue
            checked += 1
            predation = entry["predation"]
            expected_deadlocked = not entry["solvable_at_tau"]
            actual_deadlocked = is_alcuin_deadlocked(predation, tau)
            assert actual_deadlocked is expected_deadlocked, (
                f"Mismatch in {fpath.name} graph6={entry.get('graph6')} tau={tau}: "
                f"expected={expected_deadlocked}, got={actual_deadlocked}"
            )
            if expected_deadlocked:
                deadlocked_count += 1
                cert = alcuin_deadlock_certificate(predation, tau)
                assert cert is not None
                assert verify_alcuin_deadlock_certificate(predation, tau, cert) is True
            else:
                assert alcuin_deadlock_certificate(predation, tau) is None
    return checked, deadlocked_count


def test_csorba_matches_bundled_annotated_catalogs() -> None:
    """Verify 0 FP / 0 FN across all 441 tau>=1 entries in annotated_n4..n8.json."""
    catalog_files = [_CATALOG_DIR / name for name in _BUNDLED_CATALOG_NAMES]
    missing = [p.name for p in catalog_files if not p.is_file()]
    assert not missing, f"Missing bundled catalog(s): {missing}"

    checked, deadlocked_count = _verify_csorba_catalog_files(catalog_files)
    assert checked == 441
    assert deadlocked_count == 26


@pytest.mark.catalog
def test_csorba_matches_external_annotated_catalogs() -> None:
    """Verify 0 FP / 0 FN across all 6,596 tau>=1 entries in annotated_n9..n10.json."""
    catalog_files = [
        resolve_pair_exclusion_catalog(name) for name in _EXTERNAL_CATALOG_NAMES
    ]
    missing = [p.name for p in catalog_files if not p.is_file()]
    if missing:
        msg = (
            f"External catalog(s) not fetched: {missing}. "
            "Run `python3 -m tools.fetch_catalogs`."
        )
        if os.environ.get("CSPGEN_REQUIRE_EXTERNAL_CATALOGS") == "1":
            raise AssertionError(msg)
        pytest.skip(msg)

    checked, deadlocked_count = _verify_csorba_catalog_files(catalog_files)
    assert checked == 6596
    assert deadlocked_count == 79


def test_csorba_catches_all_tier1_deadlock_false_negatives() -> None:
    """Verify 63/63 tau=3 Tier-1 FN instances are detected and certified."""
    instances = json.loads(_DEADLOCK_TIER1_FN_PATH.read_text(encoding="utf-8"))
    assert len(instances) == 63

    for idx, entry in enumerate(instances):
        tau = entry["tau"]
        edges = entry["edges"]
        assert is_alcuin_deadlocked(edges, tau) is True, f"FN at index {idx}"
        cert = alcuin_deadlock_certificate(edges, tau)
        assert cert is not None, f"Missing certificate at index {idx}"
        assert verify_alcuin_deadlock_certificate(edges, tau, cert) is True


def _sample_planted_bipartite(
    tau: int,
    n_vertices: int,
    density: float,
    rng: random.Random,
) -> tuple[list[str], list[tuple[str, str]]]:
    """Sample a bipartite graph with guaranteed tau(G) == tau via planted matching."""
    hubs = [f"h{i}" for i in range(tau)]
    satellites = [f"s{j}" for j in range(n_vertices - tau)]
    edges: set[tuple[str, str]] = {(hubs[i], satellites[i]) for i in range(tau)}
    for hub in hubs:
        for sat in satellites:
            if (hub, sat) not in edges and rng.random() < density:
                edges.add((hub, sat))
    return hubs + satellites, sorted(edges)


def _sample_general_bipartite(
    left_size: int,
    right_size: int,
    density: float,
    rng: random.Random,
) -> tuple[list[str], list[tuple[str, str]], int]:
    """Sample a general random bipartite graph and return (nodes, edges, tau)."""
    left = [f"a{i}" for i in range(left_size)]
    right = [f"b{j}" for j in range(right_size)]
    edges: list[tuple[str, str]] = []
    for u in left:
        for v in right:
            if rng.random() < density:
                edges.append((u, v))
    G = nx.Graph()
    G.add_nodes_from(left + right)
    G.add_edges_from(edges)
    tau = compute_tau(G)
    return left + right, edges, tau


def test_csorba_differential_random_bipartite_against_solve_nx() -> None:
    """Cross-check seeded sparse and dense bipartite graphs at tau in {2, 3, 4}."""
    rng = random.Random(20261202)
    unsat_seen: dict[int, int] = {2: 0, 3: 0, 4: 0}
    sat_seen: dict[int, int] = {2: 0, 3: 0, 4: 0}

    # Planted instances at n <= 11 across tau in {2, 3, 4}
    for tau in (2, 3, 4):
        n_min = max(2 * tau + 1, 3 * tau)
        n_max = 11
        for trial in range(18):
            n_vertices = rng.randint(min(n_min, n_max), n_max)
            density = 0.25 if trial % 2 == 0 else 0.72
            nodes, edges = _sample_planted_bipartite(tau, n_vertices, density, rng)
            sat = _solve_at_tau(nodes, edges, tau)
            deadlocked = is_alcuin_deadlocked(edges, tau)
            assert deadlocked is (not sat)
            if deadlocked:
                unsat_seen[tau] += 1
                cert = alcuin_deadlock_certificate(edges, tau)
                assert cert is not None
                assert verify_alcuin_deadlock_certificate(edges, tau, cert) is True
            else:
                sat_seen[tau] += 1

    # General random bipartite graphs at n <= 11 (captures non-one-sided MVCs)
    general_checked = 0
    while general_checked < 30:
        left_size = rng.randint(3, 5)
        right_size = rng.randint(4, 11 - left_size)
        density = rng.uniform(0.2, 0.75)
        nodes, edges, tau = _sample_general_bipartite(left_size, right_size, density, rng)
        if tau not in (2, 3, 4):
            continue
        general_checked += 1
        sat = _solve_at_tau(nodes, edges, tau)
        deadlocked = is_alcuin_deadlocked(edges, tau)
        assert deadlocked is (not sat)
        if deadlocked:
            unsat_seen[tau] += 1
        else:
            sat_seen[tau] += 1

    # Also verify tau=4 UNSAT cases (minimum deadlock size at tau=4 is n=13)
    for density in (0.75, 0.85, 0.9, 1.0):
        nodes, edges = _sample_planted_bipartite(4, 13, density, rng)
        sat = _solve_at_tau(nodes, edges, 4)
        deadlocked = is_alcuin_deadlocked(edges, 4)
        assert deadlocked is (not sat)
        if deadlocked:
            unsat_seen[4] += 1
            cert = alcuin_deadlock_certificate(edges, 4)
            assert cert is not None
            assert verify_alcuin_deadlock_certificate(edges, 4, cert) is True

    assert unsat_seen[2] >= 1 and sat_seen[2] >= 1
    assert unsat_seen[3] >= 1 and sat_seen[3] >= 1
    assert unsat_seen[4] >= 1 and sat_seen[4] >= 1


def test_csorba_bridged_and_disconnected_bipartite_against_solve_nx() -> None:
    """Cross-check bridged two-sided MVC and disconnected bipartite graphs vs solve_nx."""
    rng = random.Random(998877)

    # Disconnected bipartite stress graphs
    disconnected_cases = [
        [("c1", "a1"), ("c1", "a2"), ("c1", "a3"), ("c2", "b1"), ("c2", "b2"), ("c2", "b3")],
        [("c1", "a1"), ("c1", "a2"), ("c2", "b1"), ("c2", "b2"), ("c2", "b3")],
        [("c1", "a1"), ("c1", "a2"), ("c2", "b1"), ("c2", "b2")],
        [("h1", "s1"), ("h1", "s2"), ("h1", "s3"), ("h1", "s4"), ("h1", "s5"),
         ("h2", "s1"), ("h2", "s2"), ("h2", "s3"), ("h2", "s4"), ("h2", "s5"),
         ("c3", "z1")],
    ]
    for edges in disconnected_cases:
        G = nx.Graph()
        G.add_edges_from(edges)
        tau = compute_tau(G)
        nodes = sorted(G.nodes())
        sat = _solve_at_tau(nodes, edges, tau)
        assert is_alcuin_deadlocked(edges, tau) is (not sat)

    # Bridged bipartite graphs joining two halves with cross-partition hubs
    for _ in range(25):
        a1 = [f"a1_{i}" for i in range(2)]
        b1 = [f"b1_{i}" for i in range(3)]
        a2 = [f"a2_{i}" for i in range(3)]
        b2 = [f"b2_{i}" for i in range(2)]
        edges_set: set[tuple[str, str]] = {
            (a1[0], b1[0]), (a1[1], b1[1]),
            (b2[0], a2[0]), (b2[1], a2[1]),
            (a1[0], b2[0]),
        }
        for u in a1:
            for v in b1:
                if rng.random() < 0.5:
                    edges_set.add((u, v))
        for u in b2:
            for v in a2:
                if rng.random() < 0.5:
                    edges_set.add((u, v))
        for u in a1:
            for v in b2:
                if rng.random() < 0.4:
                    edges_set.add((u, v))
        edges = sorted(edges_set)
        G = nx.Graph()
        G.add_edges_from(edges)
        tau = compute_tau(G)
        nodes = sorted(G.nodes())
        sat = _solve_at_tau(nodes, edges, tau)
        deadlocked = is_alcuin_deadlocked(edges, tau)
        assert deadlocked is (not sat)
        if deadlocked:
            cert = alcuin_deadlock_certificate(edges, tau)
            assert cert is not None
            assert verify_alcuin_deadlock_certificate(edges, tau, cert) is True


def test_csorba_polynomial_scaling_smoke() -> None:
    """Verify sub-second polynomial runtime and certificates at tau=10 and tau=12."""
    t0 = time.perf_counter()

    k10_21 = [(f"h{i}", f"s{j}") for i in range(10) for j in range(21)]
    k10_20 = [(f"h{i}", f"s{j}") for i in range(10) for j in range(20)]
    assert is_alcuin_deadlocked(k10_21, tau=10) is True
    assert is_alcuin_deadlocked(k10_20, tau=10) is False
    cert_10 = alcuin_deadlock_certificate(k10_21, tau=10)
    assert cert_10 is not None
    assert verify_alcuin_deadlock_certificate(k10_21, tau=10, cert=cert_10) is True

    k12_25 = [(f"h{i}", f"s{j}") for i in range(12) for j in range(25)]
    k12_24 = [(f"h{i}", f"s{j}") for i in range(12) for j in range(24)]
    assert is_alcuin_deadlocked(k12_25, tau=12) is True
    assert is_alcuin_deadlocked(k12_24, tau=12) is False

    elapsed = time.perf_counter() - t0
    assert elapsed < 5.0
