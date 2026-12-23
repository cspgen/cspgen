"""
Unit tests for CriticalPathTheory.equivalence_check (priority 10).

Four checks in order:
  1. Entity-set equality (order-independent)
  2. Reduced edge-set equality after transitive reduction
  3. Duration equality per step
  4. Deadline equality

The first failure short-circuits. Cyclic input to spec_extr returns False
without raising (DAG guard in check_dag_equivalence).
"""


from theories.critical_path_scheduling.solver import CriticalPathTheory

_THEORY = CriticalPathTheory()

_CHAIN_3 = {
    "entities": ["A", "B", "C"],
    "dependencies": [["A", "B"], ["B", "C"]],
    "durations": {"A": 3, "B": 4, "C": 2},
    "deadline": 9,
}


# ---------------------------------------------------------------------------
# Accepts
# ---------------------------------------------------------------------------

def test_accepts_identical_spec(regression_spec):
    import copy
    assert _THEORY.equivalence_check(regression_spec, copy.deepcopy(regression_spec)) is True


def test_accepts_transitive_closure_variant():
    # A->B, B->C, A->C is the TC of A->B, B->C; same partial order after reduction
    spec_reduced = {**_CHAIN_3, "dependencies": [["A", "B"], ["B", "C"]]}
    spec_with_tc  = {**_CHAIN_3, "dependencies": [["A", "B"], ["B", "C"], ["A", "C"]]}
    assert _THEORY.equivalence_check(spec_reduced, spec_with_tc) is True
    assert _THEORY.equivalence_check(spec_with_tc, spec_reduced) is True


def test_accepts_permuted_entities_list():
    # Entity-set equality, not list-order equality
    spec_a = {**_CHAIN_3, "entities": ["A", "B", "C"]}
    spec_b = {**_CHAIN_3, "entities": ["C", "A", "B"]}
    assert _THEORY.equivalence_check(spec_a, spec_b) is True


def test_accepts_diamond_with_tc_edge():
    base = {
        "entities": ["A", "B", "C", "D"],
        "dependencies": [["A", "B"], ["A", "C"], ["B", "D"], ["C", "D"]],
        "durations": {"A": 1, "B": 5, "C": 1, "D": 1},
        "deadline": 7,
    }
    with_tc = {
        **base,
        "dependencies": [["A", "B"], ["A", "C"], ["B", "D"], ["C", "D"], ["A", "D"]],
    }
    assert _THEORY.equivalence_check(base, with_tc) is True


# ---------------------------------------------------------------------------
# Rejects - check 1: entity set
# ---------------------------------------------------------------------------

def test_rejects_extra_entity():
    extra = {
        "entities": ["A", "B", "C", "D"],
        "dependencies": [["A", "B"], ["B", "C"]],
        "durations": {"A": 3, "B": 4, "C": 2, "D": 1},
        "deadline": 9,
    }
    assert _THEORY.equivalence_check(_CHAIN_3, extra) is False


def test_rejects_missing_entity():
    missing = {
        "entities": ["A", "B"],
        "dependencies": [["A", "B"]],
        "durations": {"A": 3, "B": 4},
        "deadline": 9,
    }
    assert _THEORY.equivalence_check(_CHAIN_3, missing) is False


def test_rejects_renamed_entity():
    renamed = {
        "entities": ["A", "B", "X"],
        "dependencies": [["A", "B"], ["B", "X"]],
        "durations": {"A": 3, "B": 4, "X": 2},
        "deadline": 9,
    }
    assert _THEORY.equivalence_check(_CHAIN_3, renamed) is False


# ---------------------------------------------------------------------------
# Rejects - check 2: edge set
# ---------------------------------------------------------------------------

def test_rejects_different_edge_structure():
    # A->C, B->C instead of A->B, B->C - different reduced graph
    different_edges = {
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "C"], ["B", "C"]],
        "durations": {"A": 3, "B": 4, "C": 2},
        "deadline": 9,
    }
    assert _THEORY.equivalence_check(_CHAIN_3, different_edges) is False


# ---------------------------------------------------------------------------
# Rejects - check 3: durations
# ---------------------------------------------------------------------------

def test_rejects_different_duration_one_step():
    # Same topology, B duration changed from 4 to 3
    spec_b = {**_CHAIN_3, "durations": {"A": 3, "B": 3, "C": 2}}
    assert _THEORY.equivalence_check(_CHAIN_3, spec_b) is False


def test_rejects_different_duration_all_steps():
    spec_b = {**_CHAIN_3, "durations": {"A": 1, "B": 1, "C": 1}}
    assert _THEORY.equivalence_check(_CHAIN_3, spec_b) is False


def test_rejects_extraneous_duration_key():
    extraneous = {**_CHAIN_3, "durations": {"A": 3, "B": 4, "C": 2, "X": 9}}
    assert _THEORY.equivalence_check(_CHAIN_3, extraneous) is False


# ---------------------------------------------------------------------------
# Rejects - check 4: deadline
# ---------------------------------------------------------------------------

def test_rejects_different_deadline():
    spec_b = {**_CHAIN_3, "deadline": 8}
    assert _THEORY.equivalence_check(_CHAIN_3, spec_b) is False


def test_rejects_deadline_off_by_one():
    spec_b = {**_CHAIN_3, "deadline": 10}
    assert _THEORY.equivalence_check(_CHAIN_3, spec_b) is False


def test_rejects_bool_deadline():
    # 1 == True in Python; the bool guard must block before the equality check
    spec_b = {**_CHAIN_3, "deadline": True}
    assert _THEORY.equivalence_check(_CHAIN_3, spec_b) is False


def test_rejects_missing_deadline():
    # .get("deadline") returns None for both; None is None must not short-circuit to True
    no_dl = {k: v for k, v in _CHAIN_3.items() if k != "deadline"}
    assert _THEORY.equivalence_check(no_dl, no_dl) is False


# ---------------------------------------------------------------------------
# Rejects - cyclic spec_extr: must return False, not raise
# ---------------------------------------------------------------------------

def test_rejects_cyclic_spec_extr_no_exception():
    cyclic = {
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "B"], ["B", "C"], ["C", "A"]],
        "durations": {"A": 3, "B": 4, "C": 2},
        "deadline": 9,
    }
    result = _THEORY.equivalence_check(_CHAIN_3, cyclic)
    assert result is False


def test_rejects_cyclic_spec_orig_no_exception():
    cyclic = {
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "B"], ["B", "C"], ["C", "A"]],
        "durations": {"A": 3, "B": 4, "C": 2},
        "deadline": 9,
    }
    result = _THEORY.equivalence_check(cyclic, _CHAIN_3)
    assert result is False


def test_accepts_canonical_semantics_and_rejects_invalid_semantics_or_unhashable():
    with_sem = {
        **_CHAIN_3,
        "semantics": {
            "dependency_direction": "finish_to_start",
            "deadline_inclusive": True,
            "unlimited_parallelism": True,
        },
    }
    assert _THEORY.equivalence_check(_CHAIN_3, with_sem) is True
    assert _THEORY.equivalence_check(
        _CHAIN_3, {**_CHAIN_3, "semantics": {"deadline_inclusive": False}}
    ) is False
    assert _THEORY.equivalence_check(
        _CHAIN_3, {**_CHAIN_3, "entities": [[]], "durations": {}}
    ) is False
    assert _THEORY.equivalence_check(
        _CHAIN_3, {**_CHAIN_3, "dependencies": [[{}, "B"]]}
    ) is False
