"""
Unit tests for theories/step_precedence/solver.py - SAT path (priority 4).

UNSAT path tests are in this same file, added in priority 5.
Each SAT test checks sat=True, N_ord, longest_path_hops, and that the
returned ordering satisfies every dependency edge.
"""

import networkx as nx
import pytest

from theories.step_precedence.solver import StepPrecedenceTheory, apply_vocab

_THEORY = StepPrecedenceTheory()


# --- helpers -----------------------------------------------------------------

def _ordering_is_valid(ordering, dependencies):
    pos = {step: i for i, step in enumerate(ordering)}
    return all(pos[a] < pos[b] for a, b in dependencies)


# --- SAT path ----------------------------------------------------------------

def test_regression_pin(regression_spec):
    result = _THEORY.solve(regression_spec)
    assert result.sat is True
    assert result.formal_record["N_ord"] == 1
    assert result.formal_record["longest_path_hops"] == 2
    assert result.formal_record["sat_certificate"] == "SAT"
    assert result.formal_record["unsat_certificate"] is None
    assert result.model is not None
    assert result.model["Order"] == ["plant_seed", "harvest_grain", "grind_flour"]
    assert _ordering_is_valid(result.model["Order"], regression_spec["dependencies"])


def test_linear_chain_4():
    spec = {
        "entities": ["A", "B", "C", "D"],
        "dependencies": [["A", "B"], ["B", "C"], ["C", "D"]],
    }
    result = _THEORY.solve(spec)
    assert result.sat is True
    assert result.formal_record["N_ord"] == 1
    assert result.formal_record["longest_path_hops"] == 3
    assert result.model is not None
    assert _ordering_is_valid(result.model["Order"], spec["dependencies"])


def test_diamond():
    # A->B, A->C, B->D, C->D - two valid orderings: ABCD and ACBD
    spec = {
        "entities": ["A", "B", "C", "D"],
        "dependencies": [["A", "B"], ["A", "C"], ["B", "D"], ["C", "D"]],
    }
    result = _THEORY.solve(spec)
    assert result.sat is True
    assert result.formal_record["N_ord"] == 2
    assert result.formal_record["longest_path_hops"] == 2
    assert result.model is not None
    assert _ordering_is_valid(result.model["Order"], spec["dependencies"])


def test_antichain():
    # no edges - all 3! = 6 orderings are valid
    spec = {"entities": ["A", "B", "C"], "dependencies": []}
    result = _THEORY.solve(spec)
    assert result.sat is True
    assert result.formal_record["N_ord"] == 6
    assert result.formal_record["longest_path_hops"] == 0
    assert result.model is not None
    assert set(result.model["Order"]) == {"A", "B", "C"}


def test_transitive_closure_edges():
    # A->B, B->C, A->C - transitive closure of chain; same partial order as chain
    # N_ord = 1 (total order A < B < C)
    spec = {
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "B"], ["B", "C"], ["A", "C"]],
    }
    result = _THEORY.solve(spec)
    assert result.sat is True
    assert result.formal_record["N_ord"] == 1
    assert result.formal_record["longest_path_hops"] == 2
    assert result.model is not None
    assert _ordering_is_valid(result.model["Order"], spec["dependencies"])


def test_hourglass():
    # {A,B}->M->{C,D} - cut vertex M; N_ord = 4
    spec = {
        "entities": ["A", "B", "M", "C", "D"],
        "dependencies": [["A", "M"], ["B", "M"], ["M", "C"], ["M", "D"]],
    }
    result = _THEORY.solve(spec)
    assert result.sat is True
    assert result.formal_record["N_ord"] == 4
    assert result.formal_record["longest_path_hops"] == 2
    assert result.model is not None
    assert _ordering_is_valid(result.model["Order"], spec["dependencies"])


def test_n_shape():
    # U1->V1, U2->V1, U2->V2 - minimal non-series-parallel DAG; N_ord = 5
    spec = {
        "entities": ["U1", "U2", "V1", "V2"],
        "dependencies": [["U1", "V1"], ["U2", "V1"], ["U2", "V2"]],
    }
    result = _THEORY.solve(spec)
    assert result.sat is True
    assert result.formal_record["N_ord"] == 5
    assert result.formal_record["longest_path_hops"] == 1
    assert result.model is not None
    assert _ordering_is_valid(result.model["Order"], spec["dependencies"])


def test_isolated_node_is_included():
    # chain A->B plus isolated node C; C can appear anywhere - N_ord = 3
    spec = {
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "B"]],
    }
    result = _THEORY.solve(spec)
    assert result.sat is True
    assert result.formal_record["N_ord"] == 3
    assert result.model is not None
    assert "C" in result.model["Order"]
    assert _ordering_is_valid(result.model["Order"], spec["dependencies"])


def test_model_contains_ordering():
    result = _THEORY.solve({"entities": ["X", "Y"], "dependencies": [["X", "Y"]]})
    assert result.sat is True
    assert result.model is not None
    assert "Order" in result.model
    assert result.model["Order"] == ["X", "Y"]


def test_missing_required_key_raises():
    with pytest.raises(KeyError, match="entities"):
        _THEORY.solve({"dependencies": []})


# --- UNSAT path (priority 5) -------------------------------------------------

def _cycle_edges_are_in_spec(cycle, dependencies):
    dep_set = {(a, b) for a, b in dependencies}
    return all(tuple(e) in dep_set for e in cycle)


def test_cyclic_c3():
    # minimal UNSAT certificate: C_3 cycle
    spec = {
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "B"], ["B", "C"], ["C", "A"]],
    }
    result = _THEORY.solve(spec)
    assert result.sat is False
    assert result.model is None
    assert result.formal_record["is_dag"] is False
    assert result.formal_record["N_ord"] is None
    assert result.formal_record["Order"] is None
    assert result.formal_record["sat_certificate"] is None
    cert = result.formal_record["unsat_certificate"]
    assert cert["type"] == "cycle"
    assert len(cert["cycle"]) == 3
    assert _cycle_edges_are_in_spec(cert["cycle"], spec["dependencies"])
    assert "cycle" in cert["proof"]


def test_adversarial_pair():
    # transitive K3 (SAT, N_ord=1) vs cyclic C3 (UNSAT) - same undirected skeleton,
    # single edge direction flip separates the two outcomes
    sat_spec = {
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "B"], ["B", "C"], ["A", "C"]],  # transitive closure
    }
    unsat_spec = {
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "B"], ["B", "C"], ["C", "A"]],  # back-edge closes cycle
    }
    sat_result = _THEORY.solve(sat_spec)
    unsat_result = _THEORY.solve(unsat_spec)
    assert sat_result.sat is True
    assert sat_result.formal_record["N_ord"] == 1
    assert unsat_result.sat is False
    assert unsat_result.formal_record["unsat_certificate"] is not None


def test_two_node_cycle():
    spec = {"entities": ["A", "B"], "dependencies": [["A", "B"], ["B", "A"]]}
    result = _THEORY.solve(spec)
    assert result.sat is False
    cert = result.formal_record["unsat_certificate"]
    assert cert["type"] == "cycle"
    assert len(cert["cycle"]) == 2


def test_self_loop():
    spec = {"entities": ["A", "B"], "dependencies": [["A", "A"]]}
    result = _THEORY.solve(spec)
    assert result.sat is False
    cert = result.formal_record["unsat_certificate"]
    assert cert["type"] == "cycle"


def test_unsat_twin_of_regression_pin(regression_spec):
    # regression pin + back-edge grind_flour->plant_seed
    twin_spec = {
        "entities": regression_spec["entities"],
        "dependencies": regression_spec["dependencies"] + [
            ["grind_flour", "plant_seed"]
        ],
    }
    result = _THEORY.solve(twin_spec)
    assert result.sat is False
    cert = result.formal_record["unsat_certificate"]
    assert cert["type"] == "cycle"
    assert len(cert["cycle"]) == 3
    assert _cycle_edges_are_in_spec(cert["cycle"], twin_spec["dependencies"])


def test_cycle_embedded_in_larger_graph():
    # D->A is a valid prefix; A->B->C->A is the cycle - whole graph UNSAT
    spec = {
        "entities": ["A", "B", "C", "D"],
        "dependencies": [["D", "A"], ["A", "B"], ["B", "C"], ["C", "A"]],
    }
    result = _THEORY.solve(spec)
    assert result.sat is False
    assert result.formal_record["unsat_certificate"]["type"] == "cycle"


def test_certificate_cycle_edges_form_closed_path():
    # verify the cycle edges returned are self-consistent: last node -> first node
    spec = {
        "entities": ["A", "B", "C", "D"],
        "dependencies": [["A", "B"], ["B", "C"], ["C", "D"], ["D", "A"]],
    }
    result = _THEORY.solve(spec)
    assert result.sat is False
    cycle = result.formal_record["unsat_certificate"]["cycle"]
    # each edge's tail must equal the next edge's head
    for i in range(len(cycle)):
        assert cycle[i][1] == cycle[(i + 1) % len(cycle)][0]


# --- make_twin (priority 6) --------------------------------------------------


def test_make_twin_regression_pin(regression_spec):
    twin = _THEORY.make_twin(regression_spec)
    assert len(twin["dependencies"]) == len(regression_spec["dependencies"]) + 1


def test_make_twin_result_is_cyclic(regression_spec):
    twin = _THEORY.make_twin(regression_spec)
    G = nx.DiGraph(twin["dependencies"])
    assert not nx.is_directed_acyclic_graph(G)


def test_make_twin_original_not_mutated(regression_spec):
    original_deps = [list(e) for e in regression_spec["dependencies"]]
    _THEORY.make_twin(regression_spec)
    assert regression_spec["dependencies"] == original_deps


def test_make_twin_solves_unsat(regression_spec):
    twin = _THEORY.make_twin(regression_spec)
    result = _THEORY.solve(twin)
    assert result.sat is False
    assert result.formal_record["unsat_certificate"]["type"] == "cycle"


def test_make_twin_back_edge_closes_cycle(regression_spec):
    twin = _THEORY.make_twin(regression_spec)
    added = [e for e in twin["dependencies"]
             if e not in regression_spec["dependencies"]]
    assert len(added) == 1
    v, u = added[0]
    # v->u was added; path u->...->v must exist in the original graph
    G_orig = nx.DiGraph(regression_spec["dependencies"])
    assert nx.has_path(G_orig, u, v)


def test_make_twin_diamond():
    spec = {
        "entities": ["A", "B", "C", "D"],
        "dependencies": [["A", "B"], ["A", "C"], ["B", "D"], ["C", "D"]],
    }
    twin = _THEORY.make_twin(spec)
    result = _THEORY.solve(twin)
    assert result.sat is False


def test_make_twin_raises_on_empty_deps():
    spec = {"entities": ["A", "B", "C"], "dependencies": []}
    with pytest.raises(ValueError, match="no edges"):
        _THEORY.make_twin(spec)


def test_make_twin_raises_on_cyclic_spec():
    spec = {
        "entities": ["A", "B", "C"],
        "dependencies": [["A", "B"], ["B", "C"], ["C", "A"]],
    }
    with pytest.raises(ValueError, match="already cyclic"):
        _THEORY.make_twin(spec)


def test_make_twin_deterministic():
    # nx.descendants returns a set whose iteration order varies
    # under PYTHONHASHSEED. Fan-out from A gives multiple back-edge candidates.
    spec = {
        "entities": ["A", "B", "C", "D"],
        "dependencies": [["A", "B"], ["A", "C"], ["A", "D"]],
    }
    results = [_THEORY.make_twin(spec) for _ in range(20)]
    first = results[0]["dependencies"]
    for r in results[1:]:
        assert r["dependencies"] == first


# --- make_unconstrained (priority 7) -----------------------------------------


def test_make_unconstrained_returns_deep_copy(regression_spec):
    result = _THEORY.make_unconstrained(regression_spec)
    assert result is not regression_spec
    assert result["entities"] is not regression_spec["entities"]
    assert result["dependencies"] is not regression_spec["dependencies"]


def test_make_unconstrained_content_unchanged(regression_spec):
    result = _THEORY.make_unconstrained(regression_spec)
    assert result["entities"] == regression_spec["entities"]
    assert result["dependencies"] == regression_spec["dependencies"]


def test_make_unconstrained_does_not_mutate(regression_spec):
    original_entities = list(regression_spec["entities"])
    original_deps = [list(e) for e in regression_spec["dependencies"]]
    _THEORY.make_unconstrained(regression_spec)
    assert regression_spec["entities"] == original_entities
    assert regression_spec["dependencies"] == original_deps


def test_make_unconstrained_still_sat(regression_spec):
    unconstrained = _THEORY.make_unconstrained(regression_spec)
    result = _THEORY.solve(unconstrained)
    assert result.sat is True
    assert result.formal_record["N_ord"] == 1


# --- Boundary validation & semantics -----------------------------------------


@pytest.mark.parametrize(
    "bad_spec",
    [
        "not-a-dict",
        {"entities": "ABC", "dependencies": []},
        {"entities": ["A", "B"], "dependencies": "A->B"},
        {"entities": [], "dependencies": []},
        {"entities": ["A", "A"], "dependencies": []},
        {"entities": [["A"], "B"], "dependencies": []},
        {"entities": ["A", "B"], "dependencies": [["A"]]},
        {"entities": ["A", "B"], "dependencies": [[{}, "B"]]},
        {"entities": ["A", "B"], "dependencies": [["A", "GHOST"]]},
        {"entities": ["A", "B"], "dependencies": [["A", "B"]], "semantics": {"strict_total_order": False}},
        {"entities": ["A", "B"], "dependencies": [["A", "B"]], "semantics": {"strict_total_order": 1}},
        {"entities": ["A", "B"], "dependencies": [["A", "B"]], "semantics": {"dependency_direction": "reverse"}},
        {"entities": ["A", "B"], "dependencies": [["A", "B"]], "semantics": {"unknown": True}},
        {"entities": ["A", "B"], "dependencies": [["A", "B"]], "semantics": "canonical"},
    ],
)
def test_solve_and_make_twin_reject_invalid_specs_and_semantics(bad_spec):
    with pytest.raises(ValueError):
        _THEORY.solve(bad_spec)
    with pytest.raises(ValueError):
        _THEORY.make_twin(bad_spec)


def test_apply_vocab_handles_null_order():
    spec = {
        "entities": ["step_0", "step_1"],
        "dependencies": [["step_0", "step_1"]],
        "Order": None,
    }
    renamed = apply_vocab(spec, ["alpha", "beta"])
    assert renamed["entities"] == ["alpha", "beta"]
    assert renamed["Order"] is None


def test_apply_vocab_handles_cyclic_unsat_spec():
    spec = {
        "entities": ["step_0", "step_1", "step_2"],
        "dependencies": [["step_0", "step_1"], ["step_1", "step_2"], ["step_2", "step_0"]],
        "Order": None,
        "unsat_certificate": {
            "type": "cycle",
            "cycle": [["step_0", "step_1"], ["step_1", "step_2"], ["step_2", "step_0"]],
            "proof": "directed cycle of length 3",
        },
    }
    renamed = apply_vocab(spec, ["alpha", "beta", "gamma"])
    assert renamed["entities"] == ["alpha", "beta", "gamma"]
    assert renamed["dependencies"] == [
        ["alpha", "beta"],
        ["beta", "gamma"],
        ["gamma", "alpha"],
    ]
    assert renamed["Order"] is None
    assert renamed["unsat_certificate"]["cycle"] == [
        ["alpha", "beta"],
        ["beta", "gamma"],
        ["gamma", "alpha"],
    ]


def test_apply_vocab_uses_explicit_name_map_and_rejects_missing_entity():
    spec = {
        "entities": ["step_0", "step_1"],
        "dependencies": [["step_0", "step_1"]],
        "Order": ["step_0", "step_1"],
    }
    renamed = apply_vocab(
        spec,
        [],
        name_map={"step_0": "omega", "step_1": "alpha"},
    )
    assert renamed["entities"] == ["omega", "alpha"]
    assert renamed["dependencies"] == [["omega", "alpha"]]
    assert renamed["Order"] == ["omega", "alpha"]

    with pytest.raises(ValueError, match="step_1"):
        apply_vocab(spec, [], name_map={"step_0": "omega"})


def test_apply_vocab_renames_unsat_twin():
    spec = {
        "entities": ["step_0", "step_1"],
        "dependencies": [["step_0", "step_1"]],
        "Order": ["step_0", "step_1"],
        "unsat_twin": {
            "entities": ["step_0", "step_1"],
            "dependencies": [["step_0", "step_1"], ["step_1", "step_0"]],
        },
    }
    renamed = apply_vocab(spec, ["alpha", "beta"])
    assert renamed["unsat_twin"] == {
        "entities": ["alpha", "beta"],
        "dependencies": [["alpha", "beta"], ["beta", "alpha"]],
    }
