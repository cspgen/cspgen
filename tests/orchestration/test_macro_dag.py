"""
Tests for MacroDAG orchestrator (theories/macro_dag.py).

Tests cover:
  1. Clean 2-unit chain (T1.2 -> T2.2a): run() returns correct formal_record;
     injected deadline equals Min_solution_steps from u1.
  2. Cyclic edge list raises MacroDAGValidationError from from_edge_list().
  3. Structural violation (dimension mismatch) raises DimensionMismatchError
     from from_edge_list() / validate_inline_edge_list().
  4. Upstream UNSAT: run() raises UpstreamUnsatError.
  5. backward_targets() 2-unit chain: ceiling-division target matches expected.
  6. 3-unit chain (T2.2b -> T2.2b -> T1.2): topological order and inject values
     are correct end-to-end.
  7. Upstream-induced UNSAT: upstream SAT forces impossible parameter downstream; run()
     returns UNSAT formal_record without raising.
  8. backward_targets() 3-unit chain: threshold back-propagates through two edges.
  9. run() with non-unit scale: forward injection applies scale transform.
 10. T2.1.Longest_path_hops -> T2.2a.deadline: run() threads longest_path_hops as deadline;
     backward_targets() returns the required Ell target for the source unit.
 11. T2.2a.Critical_path_length -> T2.2a.deadline (two T2.2a instances):
     SAT boundary, UNSAT forced (upstream-induced UNSAT), and backward_targets().
 12. T3.1 -> T2.2b (True_count -> workers): CARDINALITY -> SPATIAL_CAPACITY.
 13. T1.1 -> T1.2b (Vertex_cover_size -> budget): CARDINALITY -> SPATIAL_CAPACITY (int -> float).
"""
import pytest

from theories.dimensions import DimensionMismatchError
from theories.interlock import UpstreamUnsatError
from theories.macro_dag import MacroDAG, MacroDAGValidationError

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

# Wolf-Goat-Cabbage: L_min=7, tau(G)=1
_WGC = {
    "theory": "pair_exclusion",
    "objects": ["F", "W", "G", "C"],
    "escort": "F",
    "start": {"F": "L", "W": "L", "G": "L", "C": "L"},
    "goal":  {"F": "R", "W": "R", "G": "R", "C": "R"},
    "predation": [["W", "G"], ["G", "C"]],
    "capacity": 1,
}

# 7-step unit-duration chain: critical_path_length=7.
# Intentionally omits "deadline" - it will be injected at runtime.
_critical_path_7step_no_deadline = {
    "theory": "critical_path_scheduling",
    "entities": ["a", "b", "c", "d", "e", "f", "g"],
    "dependencies": [
        ["a", "b"], ["b", "c"], ["c", "d"], ["d", "e"], ["e", "f"], ["f", "g"]
    ],
    "durations": {"a": 1, "b": 1, "c": 1, "d": 1, "e": 1, "f": 1, "g": 1},
}

# Same spec WITH deadline (for backward_targets internal solve)
_critical_path_7step_with_deadline = {
    **_critical_path_7step_no_deadline,
    "deadline": 7,
}

# ---------------------------------------------------------------------------
# Test 1: Clean 2-unit chain (T1.2 -> T2.2a)
# ---------------------------------------------------------------------------

def test_clean_2_unit_chain_run():
    """run() threads Min_solution_steps from T1.2 as deadline into T2.2a; both units return correct records."""
    edges = [
        {"from": "u1:T1.2.Min_solution_steps", "to": "u2:T2.2a.deadline", "scale": 1, "offset": 0},
    ]
    unit_specs = {
        "u1:T1.2": _WGC,
        "u2:T2.2a": _critical_path_7step_no_deadline,
    }
    dag = MacroDAG.from_edge_list(edges, unit_specs)
    records = dag.run()

    assert set(records.keys()) == {"u1:T1.2", "u2:T2.2a"}

    # u1: pair_exclusion SAT with L_min=7
    r1 = records["u1:T1.2"]
    assert r1["L_min"] == 7
    assert r1["N_paths"] == 2
    assert r1["sat_certificate"] == "SAT"

    # u2: deadline was injected as 7; critical_path_length=7 <= 7 -> SAT
    r2 = records["u2:T2.2a"]
    assert r2["critical_path_length"] == 7
    assert r2["sat"] is True

    # Verify the deadline injection value: critical_path_length matches L_min
    assert r2["critical_path_length"] == r1["L_min"]


# ---------------------------------------------------------------------------
# Test 2: Cyclic edge list raises MacroDAGValidationError
# ---------------------------------------------------------------------------

def test_cyclic_edge_list_raises_macro_dag_validation_error():
    """A cycle between two units raises MacroDAGValidationError (topology error)."""
    edges = [
        {"from": "u1:T1.2.Min_solution_steps",    "to": "u2:T2.2a.deadline"},
        {"from": "u2:T2.2a.Order",   "to": "u1:T1.2.objects"},
        # ^^^ Order -> objects: ORDERED_SEQUENCE -> ENTITY_SET is permitted;
        # but this creates u1 -> u2 -> u1 cycle at the unit level.
    ]
    unit_specs = {
        "u1:T1.2": _WGC,
        "u2:T2.2a": _critical_path_7step_no_deadline,
    }
    with pytest.raises(MacroDAGValidationError, match="cycle"):
        MacroDAG.from_edge_list(edges, unit_specs)


# ---------------------------------------------------------------------------
# Test 3: Structural violation raises the validate_inline_edge_list subclass
# ---------------------------------------------------------------------------

def test_dimension_mismatch_raises_from_validate_inline_edge_list():
    """Shortest_path_count (MULTIPLICITY) -> deadline (TEMPORAL_BUDGET) is not in
    DIMENSION_COMPATIBILITY; raises DimensionMismatchError from
    validate_inline_edge_list() called inside from_edge_list()."""
    edges = [
        {"from": "u1:T1.2.Shortest_path_count", "to": "u2:T2.2a.deadline"},
    ]
    unit_specs = {
        "u1:T1.2": _WGC,
        "u2:T2.2a": _critical_path_7step_no_deadline,
    }
    with pytest.raises(DimensionMismatchError, match="not in DIMENSION_COMPATIBILITY"):
        MacroDAG.from_edge_list(edges, unit_specs)


# ---------------------------------------------------------------------------
# Test 4: Upstream UNSAT raises UpstreamUnsatError
# ---------------------------------------------------------------------------

def test_upstream_unsat_raises_upstream_unsat_error(wgc_unsat_spec):
    """When u1 (pair_exclusion) is UNSAT, run() raises UpstreamUnsatError
    because inject() encounters Min_solution_steps=None in u1's formal_record."""
    edges = [
        {"from": "u1:T1.2.Min_solution_steps", "to": "u2:T2.2a.deadline"},
    ]
    unit_specs = {
        "u1:T1.2": wgc_unsat_spec,  # capacity=0 -> UNSAT -> Min_solution_steps=None
        "u2:T2.2a": _critical_path_7step_no_deadline,
    }
    dag = MacroDAG.from_edge_list(edges, unit_specs)
    with pytest.raises(UpstreamUnsatError, match="UNSAT result"):
        dag.run()


# ---------------------------------------------------------------------------
# Test 5: backward_targets() 2-unit chain
# ---------------------------------------------------------------------------

def test_backward_targets_2_unit_chain():
    """For u1:T1.2 -> u2:T2.2a (Min_solution_steps -> deadline, scale=1, offset=0):
    target_threshold("deadline") = 7 (critical_path_length of 7-step chain).
    Ceiling division: x_star = (7 - 0 + 1 - 1) // 1 = 7.
    backward_targets() returns {"u1:T1.2": 7}.
    """
    edges = [
        {"from": "u1:T1.2.Min_solution_steps", "to": "u2:T2.2a.deadline", "scale": 1, "offset": 0},
    ]
    # u2 spec intentionally omits "deadline" to exercise make_unconstrained path
    unit_specs = {
        "u1:T1.2": _WGC,
        "u2:T2.2a": _critical_path_7step_no_deadline,
    }
    dag = MacroDAG.from_edge_list(edges, unit_specs)
    targets = dag.backward_targets()

    assert targets == {"u1:T1.2": 7}


def test_backward_targets_ceiling_division():
    """Verify ceiling division arithmetic: scale=2, offset=1.
    k_star=7 -> x_star = ceil((7-1)/2) = ceil(3) = 3 = (7-1+2-1)//2 = (7)//2 = 3.
    """
    edges = [
        {"from": "u1:T1.2.Min_solution_steps", "to": "u2:T2.2a.deadline", "scale": 2, "offset": 1},
    ]
    unit_specs = {
        "u1:T1.2": _WGC,
        "u2:T2.2a": _critical_path_7step_no_deadline,
    }
    dag = MacroDAG.from_edge_list(edges, unit_specs)
    targets = dag.backward_targets()

    # k_star=7, scale=2, offset=1: x_star = (7 - 1 + 2 - 1) // 2 = 7 // 2 = 3
    assert targets == {"u1:T1.2": 3}


# ---------------------------------------------------------------------------
# Test 6: 3-unit chain (T2.2b -> T2.2b -> T1.2)
# ---------------------------------------------------------------------------

# u1:T2.2b: chain A->B->C, antichain_size=1, workers=99 (any valid)
_parallel_chain_abc = {
    "theory": "parallel_workflow_cover",
    "entities": ["a", "b", "c"],
    "dependencies": [["a", "b"], ["b", "c"]],
    "workers": 99,
}

# u2:T2.2b: chain X->Y->Z, antichain_size=1; workers will be injected at run() time.
# "workers" is required by parallel_workflow_cover's authoring spec, but from_edge_list()
# does NOT validate specs - they are stored as-is and only passed to solve() after
# injection has already added the missing field.
_parallel_chain_xyz_no_workers = {
    "theory": "parallel_workflow_cover",
    "entities": ["x", "y", "z"],
    "dependencies": [["x", "y"], ["y", "z"]],
}

# u3:T1.2: WGC without capacity (will be injected at run() time).
# "capacity" is required by pair_exclusion's authoring spec, but from_edge_list()
# does NOT validate specs - they are stored as-is and only passed to solve() after
# injection has already added the missing field.
_WGC_no_capacity = {
    "theory": "pair_exclusion",
    "objects": ["F", "W", "G", "C"],
    "escort": "F",
    "start": {"F": "L", "W": "L", "G": "L", "C": "L"},
    "goal":  {"F": "R", "W": "R", "G": "R", "C": "R"},
    "predation": [["W", "G"], ["G", "C"]],
}


def test_3_unit_chain_run():
    """3-unit chain T2.2b -> T2.2b -> T1.2 executes in topological order.

    Chain:
      u1:T2.2b (chain A->B->C): Antichain_size=1 injected as u2's workers.
      u2:T2.2b (chain X->Y->Z): Antichain_size=1 injected as u3's capacity.
      u3:T1.2 (WGC): L_min=7 with capacity=1.

    Verifies that inject values propagate correctly across two inject edges.
    """
    edges = [
        # Antichain_size (CARDINALITY) -> workers (SPATIAL_CAPACITY): permitted
        {
            "from": "u1:T2.2b.Antichain_size",
            "to":   "u2:T2.2b.workers",
            "scale": 1, "offset": 0,
        },
        # Antichain_size (CARDINALITY) -> capacity (SPATIAL_CAPACITY): permitted
        {
            "from": "u2:T2.2b.Antichain_size",
            "to":   "u3:T1.2.capacity",
            "scale": 1, "offset": 0,
        },
    ]
    unit_specs = {
        "u1:T2.2b": _parallel_chain_abc,
        "u2:T2.2b": _parallel_chain_xyz_no_workers,
        "u3:T1.2":  _WGC_no_capacity,
    }
    dag = MacroDAG.from_edge_list(edges, unit_specs)
    records = dag.run()

    assert set(records.keys()) == {"u1:T2.2b", "u2:T2.2b", "u3:T1.2"}

    # u1: antichain_size of A->B->C chain = 1
    r1 = records["u1:T2.2b"]
    assert r1["Antichain_size"] == 1

    # u2: workers was injected as 1 from u1's Antichain_size;
    # antichain_size of X->Y->Z = 1 <= workers=1 -> SAT
    # (T2.2b formal_record has no "sat" key; use unsat_certificate is None)
    r2 = records["u2:T2.2b"]
    assert r2["Antichain_size"] == 1
    assert r2["unsat_certificate"] is None

    # u3: capacity was injected as 1 from u2's Antichain_size;
    # WGC with capacity=1 -> SAT, L_min=7
    # (T1.2 formal_record has no "sat" key; use sat_certificate instead)
    r3 = records["u3:T1.2"]
    assert r3["L_min"] == 7
    assert r3["sat_certificate"] == "SAT"


# ---------------------------------------------------------------------------
# Test 7: Upstream-induced UNSAT - upstream SAT forces impossible parameter downstream
# ---------------------------------------------------------------------------

def test_upstream_sat_forces_downstream_unsat():
    """Upstream-induced UNSAT at the MacroDAG level.

    u1:T1.2 (WGC) is SAT, returning L_min=7. That value is injected as
    deadline into u2:T2.2a whose critical path is 10 steps (length > 7).
    run() completes without raising; u2's formal_record carries sat=False
    and a populated unsat_certificate (the critical path exceeds the deadline).
    This is distinct from unit-local UNSAT: the upstream unit is SAT and inject()
    does not raise - the UNSAT evidence is local to u2.
    """
    edges = [
        {"from": "u1:T1.2.Min_solution_steps", "to": "u2:T2.2a.deadline", "scale": 1, "offset": 0},
    ]
    unit_specs = {
        "u1:T1.2": _WGC,  # SAT, L_min=7
        "u2:T2.2a": {
            "theory": "critical_path_scheduling",
            "entities": ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"],
            "dependencies": [
                ["a", "b"], ["b", "c"], ["c", "d"], ["d", "e"],
                ["e", "f"], ["f", "g"], ["g", "h"], ["h", "i"], ["i", "j"],
            ],
            "durations": {k: 1 for k in ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"]},
            # deadline intentionally absent - injected at runtime as 7
        },
    }
    dag = MacroDAG.from_edge_list(edges, unit_specs)
    records = dag.run()  # must not raise

    r1 = records["u1:T1.2"]
    assert r1["L_min"] == 7  # upstream is SAT

    r2 = records["u2:T2.2a"]
    assert r2["sat"] is False           # downstream is UNSAT
    assert r2["critical_path_length"] == 10  # local certificate: CP > deadline
    assert r2["unsat_certificate"] is not None
    assert r2["unsat_certificate"]["type"] == "deadline_exceeded"


# ---------------------------------------------------------------------------
# Test 8: backward_targets() 3-unit chain
# ---------------------------------------------------------------------------

def test_backward_targets_3_unit_chain():
    """backward_targets() propagates threshold back through two inject edges.

    Chain: u1:T2.2b -> u2:T2.2b -> u3:T1.2 (all scale=1, offset=0).

    Backward sweep:
      u3 (WGC sink): target_threshold("capacity") = tau(G) = 1.
      u2 -> u3 edge: x_star = (1 - 0 + 1 - 1) // 1 = 1; required_out[u2] = 1.
      u1 -> u2 edge: x_star = (1 - 0 + 1 - 1) // 1 = 1; required_out[u1] = 1.

    backward_targets() returns only in-degree=0 (source) units, so only u1:T2.2b.
    """
    edges = [
        {"from": "u1:T2.2b.Antichain_size", "to": "u2:T2.2b.workers",  "scale": 1, "offset": 0},
        {"from": "u2:T2.2b.Antichain_size", "to": "u3:T1.2.capacity",  "scale": 1, "offset": 0},
    ]
    unit_specs = {
        "u1:T2.2b": _parallel_chain_abc,
        "u2:T2.2b": _parallel_chain_xyz_no_workers,
        "u3:T1.2":  _WGC_no_capacity,
    }
    dag = MacroDAG.from_edge_list(edges, unit_specs)
    targets = dag.backward_targets()

    assert targets == {"u1:T2.2b": 1}


# ---------------------------------------------------------------------------
# Test 9: run() with non-unit scale - verifies forward injection transform
# ---------------------------------------------------------------------------

def test_run_with_nonunit_scale():
    """run() applies scale/offset during forward injection: injected = scale * upstream + offset.

    u1 (WGC): L_min=7. scale=2, offset=0 -> injected deadline = 2 * 7 = 14.
    u2: 10-step chain, CP=10. 10 <= 14 -> SAT.
    If scale were ignored and raw 7 were injected, 10 > 7 -> UNSAT.
    SAT outcome here is only reachable if the scaling transform fired.
    """
    edges = [
        {"from": "u1:T1.2.Min_solution_steps", "to": "u2:T2.2a.deadline", "scale": 2, "offset": 0},
    ]
    unit_specs = {
        "u1:T1.2": _WGC,  # SAT, L_min=7
        "u2:T2.2a": {
            "theory": "critical_path_scheduling",
            "entities": ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"],
            "dependencies": [
                ["a", "b"], ["b", "c"], ["c", "d"], ["d", "e"],
                ["e", "f"], ["f", "g"], ["g", "h"], ["h", "i"], ["i", "j"],
            ],
            "durations": {k: 1 for k in ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"]},
            # deadline omitted - injected at runtime as 2 * 7 = 14
        },
    }
    dag = MacroDAG.from_edge_list(edges, unit_specs)
    records = dag.run()

    r1 = records["u1:T1.2"]
    assert r1["L_min"] == 7

    r2 = records["u2:T2.2a"]
    assert r2["sat"] is True             # SAT because 10 <= 14 (scaled deadline)
    assert r2["critical_path_length"] == 10


# ---------------------------------------------------------------------------
# Test 10: T2.1.Longest_path_hops -> T2.2a.deadline
# ---------------------------------------------------------------------------

# u1:T2.1 - chain A->B->C->D; dag_longest_path_length (edge-count) = 3 = Longest_path_hops.
# formal_record stores this as "longest_path_hops"; INTERLOCK_REGISTRY declares
# formal_record_key="longest_path_hops" on Longest_path_hops, so MacroDAG.run() resolves it automatically.
_step_precedence_abcd = {
    "theory": "step_precedence",
    "entities": ["A", "B", "C", "D"],
    "dependencies": [["A", "B"], ["B", "C"], ["C", "D"]],
}

# u2:T2.2a - 3-node unit-duration chain; critical_path_length = 1+1+1 = 3.
# "deadline" omitted - injected at runtime from u1's Longest_path_hops.
_critical_path_3step_no_deadline = {
    "theory": "critical_path_scheduling",
    "entities": ["x", "y", "z"],
    "dependencies": [["x", "y"], ["y", "z"]],
    "durations": {"x": 1, "y": 1, "z": 1},
}


def test_step_precedence_ell_to_critical_path_scheduling_deadline_run():
    """run() injects T2.1's Longest_path_hops (edge-count longest path = 3) as T2.2a's deadline.

    Longest_path_hops is stored in step_precedence's formal_record under "longest_path_hops".
    INTERLOCK_REGISTRY declares formal_record_key="longest_path_hops" on Longest_path_hops, so
    MacroDAG.run() resolves the key automatically - no from_record_key in the edge dict.
    u2's 3-step chain has critical_path_length=3; injected deadline=3 -> SAT.
    """
    edges = [
        {
            "from": "u1:T2.1.Longest_path_hops",
            "to": "u2:T2.2a.deadline",
            "scale": 1,
            "offset": 0,
        },
    ]
    unit_specs = {
        "u1:T2.1": _step_precedence_abcd,
        "u2:T2.2a": _critical_path_3step_no_deadline,
    }
    dag = MacroDAG.from_edge_list(edges, unit_specs)
    records = dag.run()

    assert set(records.keys()) == {"u1:T2.1", "u2:T2.2a"}

    # u1: step_precedence SAT; Longest_path_hops=3 stored as "longest_path_hops"
    r1 = records["u1:T2.1"]
    assert r1["sat_certificate"] == "SAT"
    assert r1["longest_path_hops"] == 3  # Ell for A->B->C->D

    # u2: injected deadline=3; critical_path_length=3 <= 3 -> SAT
    r2 = records["u2:T2.2a"]
    assert r2["sat"] is True
    assert r2["critical_path_length"] == 3
    assert r2["critical_path_length"] == r1["longest_path_hops"]


def test_step_precedence_ell_to_critical_path_scheduling_deadline_backward_targets():
    """backward_targets() propagates deadline threshold back to Longest_path_hops requirement.

    Sink u2:T2.2a has critical_path_length=3; target_threshold("deadline")=3.
    Ceiling division (scale=1, offset=0): x_star=3.
    Returns {"u1:T2.1": 3}.
    Registry-driven formal_record_key resolution: no from_record_key in edge dict.
    """
    edges = [
        {
            "from": "u1:T2.1.Longest_path_hops",
            "to": "u2:T2.2a.deadline",
            "scale": 1,
            "offset": 0,
        },
    ]
    unit_specs = {
        "u1:T2.1": _step_precedence_abcd,
        "u2:T2.2a": _critical_path_3step_no_deadline,
    }
    dag = MacroDAG.from_edge_list(edges, unit_specs)
    targets = dag.backward_targets()

    assert targets == {"u1:T2.1": 3}


# ---------------------------------------------------------------------------
# Test 11: T2.2a.Critical_path_length -> T2.2a.deadline (two T2.2a instances)
# ---------------------------------------------------------------------------

# u1: 5-step unit-duration chain -> critical_path_length=5
_critical_path_5step = {
    "theory": "critical_path_scheduling",
    "entities": ["a", "b", "c", "d", "e"],
    "dependencies": [["a", "b"], ["b", "c"], ["c", "d"], ["d", "e"]],
    "durations": {"a": 1, "b": 1, "c": 1, "d": 1, "e": 1},
    "deadline": 5,
}

# u2: 5-step unit-duration chain (no deadline - injected at runtime)
_critical_path_5step_no_deadline = {
    "theory": "critical_path_scheduling",
    "entities": ["p", "q", "r", "s", "t"],
    "dependencies": [["p", "q"], ["q", "r"], ["r", "s"], ["s", "t"]],
    "durations": {"p": 1, "q": 1, "r": 1, "s": 1, "t": 1},
}

# u1 (short): 3-step unit-duration chain -> critical_path_length=3
_critical_path_3step_with_deadline = {
    **_critical_path_3step_no_deadline,
    "deadline": 3,
}


def test_critical_path_length_to_deadline_sat_boundary():
    """Two T2.2a instances: u1's Critical_path_length injected as u2's deadline.

    u1 has critical_path_length=5; injected deadline=5; u2 also has
    critical_path_length=5. Tight SAT boundary: 5 <= 5.

    Critical_path_length is stored in T2.2a's formal_record as "critical_path_length"
    (lowercase). INTERLOCK_REGISTRY declares formal_record_key="critical_path_length"
    on Critical_path_length, so MacroDAG.run() resolves the key automatically.
    """
    edges = [
        {
            "from": "u1:T2.2a.Critical_path_length",
            "to": "u2:T2.2a.deadline",
            "scale": 1,
            "offset": 0,
        },
    ]
    unit_specs = {
        "u1:T2.2a": _critical_path_5step,
        "u2:T2.2a": _critical_path_5step_no_deadline,
    }
    dag = MacroDAG.from_edge_list(edges, unit_specs)
    records = dag.run()

    assert set(records.keys()) == {"u1:T2.2a", "u2:T2.2a"}

    r1 = records["u1:T2.2a"]
    assert r1["sat"] is True
    assert r1["critical_path_length"] == 5

    # Injected deadline = 5; critical_path_length = 5 <= 5 -> SAT
    r2 = records["u2:T2.2a"]
    assert r2["sat"] is True
    assert r2["critical_path_length"] == 5


def test_critical_path_length_to_deadline_unsat_forced():
    """Upstream-induced UNSAT: u1 SAT with critical_path_length=3 injected as deadline into
    u2 whose critical_path_length=5. run() must not raise; u2 carries sat=False.

    Registry-driven formal_record_key resolution: no from_record_key in edge dict.
    """
    edges = [
        {
            "from": "u1:T2.2a.Critical_path_length",
            "to": "u2:T2.2a.deadline",
            "scale": 1,
            "offset": 0,
        },
    ]
    unit_specs = {
        "u1:T2.2a": _critical_path_3step_with_deadline,
        "u2:T2.2a": _critical_path_5step_no_deadline,
    }
    dag = MacroDAG.from_edge_list(edges, unit_specs)
    records = dag.run()  # must not raise

    r1 = records["u1:T2.2a"]
    assert r1["sat"] is True
    assert r1["critical_path_length"] == 3  # upstream SAT

    # Injected deadline=3; critical_path_length=5 > 3 -> UNSAT
    r2 = records["u2:T2.2a"]
    assert r2["sat"] is False
    assert r2["critical_path_length"] == 5
    assert r2["unsat_certificate"] is not None
    assert r2["unsat_certificate"]["type"] == "deadline_exceeded"


def test_critical_path_length_to_deadline_backward_targets():
    """backward_targets() for T2.2a -> T2.2a chain.

    Sink u2: critical_path_length=5; target_threshold("deadline")=5.
    Ceiling division (scale=1, offset=0): x_star=5.
    Returns {"u1:T2.2a": 5}.
    """
    edges = [
        {
            "from": "u1:T2.2a.Critical_path_length",
            "to": "u2:T2.2a.deadline",
            "scale": 1,
            "offset": 0,
            "from_record_key": "critical_path_length",
        },
    ]
    unit_specs = {
        "u1:T2.2a": _critical_path_5step,
        "u2:T2.2a": _critical_path_5step_no_deadline,
    }
    dag = MacroDAG.from_edge_list(edges, unit_specs)
    targets = dag.backward_targets()
    assert targets == {"u1:T2.2a": 5}


# ---------------------------------------------------------------------------
# Test 12: T3.1 -> T2.2b (True_count -> workers): CARDINALITY -> SPATIAL_CAPACITY
# ---------------------------------------------------------------------------

# u1:T3.1 -- two propositions, both forced True -> true_count=2
_binary_clause_logic_two_true = {
    "theory": "binary_clause_logic",
    "propositions": ["P", "Q"],
    "clauses": [
        {"type": "assertion", "lit": {"var": "P", "negated": False}},
        {"type": "assertion", "lit": {"var": "Q", "negated": False}},
    ],
}

# u1:T3.1 -- one proposition forced True -> true_count=1
_binary_clause_logic_one_true = {
    "theory": "binary_clause_logic",
    "propositions": ["P", "Q"],
    "clauses": [
        {"type": "assertion", "lit": {"var": "P", "negated": False}},
        {"type": "assertion", "lit": {"var": "Q", "negated": True}},
    ],
}

# u2:T2.2b -- two independent entities (no dependencies); antichain_size=2.
# workers is injected at run() time.
_parallel_two_independent_no_workers = {
    "theory": "parallel_workflow_cover",
    "entities": ["X", "Y"],
    "dependencies": [],
}


def test_t31_true_count_to_t22b_workers_sat():
    """T3.1.True_count (CARDINALITY) -> T2.2b.workers (SPATIAL_CAPACITY): SAT path.

    u1: P and Q both forced True -> true_count=2.
    Inject: workers=2 into u2.
    u2: two independent entities; antichain_size=2 <= workers=2 -> SAT.
    """
    edges = [
        {
            "from": "u1:T3.1.True_count",
            "to": "u2:T2.2b.workers",
            "scale": 1,
            "offset": 0,
        },
    ]
    unit_specs = {
        "u1:T3.1": _binary_clause_logic_two_true,
        "u2:T2.2b": _parallel_two_independent_no_workers,
    }
    dag = MacroDAG.from_edge_list(edges, unit_specs)
    records = dag.run()

    assert set(records.keys()) == {"u1:T3.1", "u2:T2.2b"}

    # T3.1 formal_record has no "sat" key; use Model is not None for SAT.
    r1 = records["u1:T3.1"]
    assert r1["Model"] is not None
    assert r1["true_count"] == 2

    # T2.2b formal_record has no "sat" key; use unsat_certificate is None for SAT.
    r2 = records["u2:T2.2b"]
    assert r2["Antichain_size"] == 2
    assert r2["unsat_certificate"] is None
    assert r2["Antichain_size"] == r1["true_count"]


def test_t31_true_count_to_t22b_workers_unsat_forced():
    """T3.1.True_count -> T2.2b.workers: upstream SAT forces impossible downstream.

    u1: P forced True, Q forced False -> true_count=1.
    Inject: workers=1 into u2.
    u2: two independent entities; antichain_size=2 > workers=1 -> UNSAT.
    run() must not raise; u2 carries unsat_reason="budget_exceeded".
    """
    edges = [
        {
            "from": "u1:T3.1.True_count",
            "to": "u2:T2.2b.workers",
            "scale": 1,
            "offset": 0,
        },
    ]
    unit_specs = {
        "u1:T3.1": _binary_clause_logic_one_true,
        "u2:T2.2b": _parallel_two_independent_no_workers,
    }
    dag = MacroDAG.from_edge_list(edges, unit_specs)
    records = dag.run()

    r1 = records["u1:T3.1"]
    assert r1["Model"] is not None
    assert r1["true_count"] == 1

    r2 = records["u2:T2.2b"]
    assert r2["Antichain_size"] == 2
    assert r2["unsat_reason"] == "budget_exceeded"
    assert r2["unsat_certificate"] is not None


# ---------------------------------------------------------------------------
# Test 13: T1.1 -> T1.2b (Vertex_cover_size -> budget): CARDINALITY -> SPATIAL_CAPACITY (int -> float)
# ---------------------------------------------------------------------------

_t11_tau3 = {
    "theory": "bipartite_vertex_cover",
    "vertices": ["a0", "a1", "a2", "b0", "b1", "b2"],
    "edges": [["a0", "b0"], ["a1", "b1"], ["a2", "b2"]],
    "k": 3,
}

_t11_tau2 = {
    "theory": "bipartite_vertex_cover",
    "vertices": ["a0", "a1", "b0", "b1"],
    "edges": [["a0", "b0"], ["a1", "b1"]],
    "k": 3,
}

# Asymmetric weights: cover {y} has weight 3.0 (vs {x} weight 5.0).
_t12b_cut3_no_budget = {
    "theory": "weighted_exclusion",
    "entities": ["x", "y"],
    "conflicts": [["x", "y"]],
    "weights": {"x": 5.0, "y": 3.0},
}

_t12b_unsat_upstream = {
    "theory": "weighted_exclusion",
    "entities": ["p", "q"],
    "conflicts": [["p", "q"]],
    "weights": {"p": 4.0, "q": 3.0},
    "budget": 2.0,
}


def test_t11_vertex_cover_size_to_t12b_budget_sat():
    """T1.1.Vertex_cover_size (int=3) -> T1.2b.budget (3 <= cut_weight=3.0): SAT."""
    edges = [
        {
            "from": "u1:T1.1.Vertex_cover_size",
            "to": "u2:T1.2b.budget",
            "scale": 1,
            "offset": 0,
            "causal_primitive": "CAPACITY_ALLOCATION",
        },
    ]
    unit_specs = {
        "u1:T1.1": _t11_tau3,
        "u2:T1.2b": _t12b_cut3_no_budget,
    }
    dag = MacroDAG.from_edge_list(edges, unit_specs)
    records = dag.run()

    r1 = records["u1:T1.1"]
    assert r1["tau"] == 3
    assert r1["unsat_certificate"] is None

    r2 = records["u2:T1.2b"]
    assert r2["cut_weight"] == 3.0
    assert r2["Cut_weight"] == 3.0
    assert r2["sat_certificate"] == "SAT"
    assert r2["unsat_certificate"] is None


def test_t11_vertex_cover_size_to_t12b_budget_unsat_forced():
    """T1.1 tau=2 injected as budget=2 < cut_weight=3.0 -> u2 UNSAT without raising."""
    edges = [
        {
            "from": "u1:T1.1.Vertex_cover_size",
            "to": "u2:T1.2b.budget",
            "scale": 1,
            "offset": 0,
            "causal_primitive": "CAPACITY_ALLOCATION",
        },
    ]
    unit_specs = {
        "u1:T1.1": _t11_tau2,
        "u2:T1.2b": _t12b_cut3_no_budget,
    }
    dag = MacroDAG.from_edge_list(edges, unit_specs)
    records = dag.run()

    r1 = records["u1:T1.1"]
    assert r1["tau"] == 2
    assert r1["unsat_certificate"] is None

    r2 = records["u2:T1.2b"]
    assert r2["cut_weight"] == 3.0
    assert r2["Cut_weight"] is None
    assert r2["cover"] is None
    assert r2["unsat_certificate"] is not None
    assert r2["unsat_certificate"]["type"] == "min_cut"


def test_t11_to_t12b_backward_targets():
    """backward_targets() resolves T1.2b target_threshold('budget')=3.0 -> x_star=3."""
    edges = [
        {
            "from": "u1:T1.1.Vertex_cover_size",
            "to": "u2:T1.2b.budget",
            "scale": 1,
            "offset": 0,
            "causal_primitive": "CAPACITY_ALLOCATION",
        },
    ]
    unit_specs = {
        "u1:T1.1": _t11_tau3,
        "u2:T1.2b": _t12b_cut3_no_budget,
    }
    dag = MacroDAG.from_edge_list(edges, unit_specs)
    targets = dag.backward_targets()
    assert targets == {"u1:T1.1": 3}


def test_t12b_upstream_unsat_raises_upstream_unsat_error():
    """UNSAT T1.2b sets Cut_weight=None, causing inject() to raise UpstreamUnsatError."""
    edges = [
        {
            "from": "u1:T1.2b.Cut_weight",
            "to": "u2:T1.2b.budget",
            "scale": 1,
            "offset": 0,
        },
    ]
    unit_specs = {
        "u1:T1.2b": _t12b_unsat_upstream,
        "u2:T1.2b": _t12b_cut3_no_budget,
    }
    dag = MacroDAG.from_edge_list(edges, unit_specs)
    with pytest.raises(UpstreamUnsatError):
        dag.run()


def test_backward_bounds_and_targets_mixed_sign_fan_out_order_independent():
    """Mixed-sign fan-out computes feasible (lo, hi) regardless of edge order and fails on lo > hi."""
    u1_source = {
        "theory": "bipartite_vertex_cover",
        "vertices": ["a0", "a1", "b0", "b1"],
        "edges": [["a0", "b0"], ["a1", "b1"]],
        "k": 2,
    }
    u2_pos_sink = {
        "theory": "weighted_exclusion",
        "entities": ["x", "y"],
        "conflicts": [["x", "y"]],
        "weights": {"x": 5.0, "y": 2.0},
    }
    u3_neg_sink = {
        "theory": "parallel_workflow_cover",
        "entities": ["p", "q"],
        "dependencies": [],
    }
    pos_edge = {
        "from": "u1:T1.1.Vertex_cover_size",
        "to": "u2:T1.2b.budget",
        "scale": 1,
        "offset": 0,
    }
    neg_edge = {
        "from": "u1:T1.1.Vertex_cover_size",
        "to": "u3:T2.2b.workers",
        "scale": -1,
        "offset": 5,
    }
    unit_specs = {
        "u1:T1.1": u1_source,
        "u2:T1.2b": u2_pos_sink,
        "u3:T2.2b": u3_neg_sink,
    }

    dag_a = MacroDAG.from_edge_list([pos_edge, neg_edge], unit_specs)
    dag_b = MacroDAG.from_edge_list([neg_edge, pos_edge], unit_specs)

    assert dag_a.backward_bounds() == {"u1:T1.1": (2, 3)}
    assert dag_b.backward_bounds() == {"u1:T1.1": (2, 3)}
    assert dag_a.backward_targets() == {"u1:T1.1": 2}
    assert dag_b.backward_targets() == {"u1:T1.1": 2}

    contradictory_neg_edge = {**neg_edge, "offset": 3}  # hi = (2 - 3) // -1 = 1 < lo = 2
    dag_bad = MacroDAG.from_edge_list([pos_edge, contradictory_neg_edge], unit_specs)
    with pytest.raises(ValueError, match="contradictory outgoing bounds"):
        dag_bad.backward_bounds()
    with pytest.raises(ValueError, match="contradictory outgoing bounds"):
        dag_bad.backward_targets()


def test_backward_targets_same_sign_fan_out_max_and_min():
    """Same-sign fan-out takes max for positive scales and min for negative scales."""
    u1_source = {
        "theory": "bipartite_vertex_cover",
        "vertices": ["a0", "a1", "a2", "b0", "b1", "b2"],
        "edges": [["a0", "b0"], ["a1", "b1"], ["a2", "b2"]],
        "k": 3,
    }
    u2_sink = {
        "theory": "weighted_exclusion",
        "entities": ["x", "y"],
        "conflicts": [["x", "y"]],
        "weights": {"x": 5.0, "y": 2.0},
    }
    u3_sink = {
        "theory": "weighted_exclusion",
        "entities": ["m", "n"],
        "conflicts": [["m", "n"]],
        "weights": {"m": 5.0, "n": 4.0},
    }
    unit_specs = {
        "u1:T1.1": u1_source,
        "u2:T1.2b": u2_sink,
        "u3:T1.2b": u3_sink,
    }

    pos_edges = [
        {"from": "u1:T1.1.Vertex_cover_size", "to": "u2:T1.2b.budget", "scale": 1, "offset": 0},
        {"from": "u1:T1.1.Vertex_cover_size", "to": "u3:T1.2b.budget", "scale": 1, "offset": 0},
    ]
    dag_pos = MacroDAG.from_edge_list(pos_edges, unit_specs)
    assert dag_pos.backward_bounds() == {"u1:T1.1": (4, None)}
    assert dag_pos.backward_targets() == {"u1:T1.1": 4}

    neg_edges = [
        {"from": "u1:T1.1.Vertex_cover_size", "to": "u2:T1.2b.budget", "scale": -1, "offset": 6},
        {"from": "u1:T1.1.Vertex_cover_size", "to": "u3:T1.2b.budget", "scale": -1, "offset": 6},
    ]
    dag_neg = MacroDAG.from_edge_list(neg_edges, unit_specs)
    assert dag_neg.backward_bounds() == {"u1:T1.1": (None, 2)}
    assert dag_neg.backward_targets() == {"u1:T1.1": 2}


def test_backward_targets_4_unit_deep_chain_include_intermediates():
    """4-unit deep chain back-propagates thresholds through two intermediate relay nodes."""
    edges = [
        {"from": "u1:T3.1.True_count", "to": "u2:T2.2b.workers", "scale": 1, "offset": 0},
        {"from": "u2:T2.2b.Antichain_size", "to": "u3:T1.1.k", "scale": 1, "offset": 0},
        {"from": "u3:T1.1.Vertex_cover_size", "to": "u4:T1.2b.budget", "scale": 1, "offset": 0},
    ]
    unit_specs = {
        "u1:T3.1": _binary_clause_logic_two_true,
        "u2:T2.2b": _parallel_two_independent_no_workers,
        "u3:T1.1": _t11_tau3,
        "u4:T1.2b": _t12b_cut3_no_budget,
    }
    dag = MacroDAG.from_edge_list(edges, unit_specs)
    assert dag.backward_targets() == {"u1:T3.1": 3}
    assert dag.backward_targets(include_intermediates=True) == {
        "u1:T3.1": 3,
        "u2:T2.2b": 3,
        "u3:T1.1": 3,
    }
