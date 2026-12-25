"""
Prefilter for critical_path_scheduling (T2.2a).

Responsibilities:
  - build_dependency_graph: re-exported from graph_utils for use by solver.py
  - prefilter: validate spec integrity (entities, durations, deadline, semantics)
    and verify acyclicity of the dependency graph.
  - check_dag_equivalence: checks 1 and 2 of the equivalence gate (entity-set
    and reduced edge-set equality); called by equivalence_check in solver.py
    which adds checks 3 and 4 (duration and deadline equality).

Called by the generator/pipeline on proposed SAT candidates only.
Must NOT be called on the UNSAT twin (deadline < CP by construction, which
is structurally valid but metric-infeasible).
"""

import networkx as nx

from theories.critical_path_scheduling.valid_state import validate_semantics
from theories.graph_utils import build_dependency_graph


def _has_valid_durations_and_deadline(spec: dict, entity_set: set) -> bool:
    """Validate durations domain/values (bool excluded) and positive integer deadline."""
    durations = spec.get("durations")
    if not isinstance(durations, dict):
        return False
    if set(durations.keys()) != entity_set:
        return False
    for val in durations.values():
        if isinstance(val, bool) or not isinstance(val, int) or val < 1:
            return False
    deadline = spec.get("deadline", 0)
    return not isinstance(deadline, bool) and isinstance(deadline, int) and deadline >= 1


def _has_valid_dependencies(dependencies: object, entity_set: set) -> bool:
    """Validate dependency edge arity, endpoint hashability/membership, and absence of self-loops."""
    if not isinstance(dependencies, (list, tuple)):
        return False
    for edge in dependencies:
        if not isinstance(edge, (list, tuple)) or len(edge) != 2:
            return False
        u, v = edge[0], edge[1]
        try:
            u_in = u in entity_set
            v_in = v in entity_set
        except TypeError:
            return False
        if not u_in or not v_in or u == v:
            return False
    return True


def prefilter(spec: dict) -> bool:
    """
    Returns True iff spec is structurally valid: non-empty entities, all
    durations present and >= 1, deadline >= 1, canonical semantics, no ghost
    nodes or self-loops, and the dependency graph is a DAG.
    """
    if not isinstance(spec, dict):
        return False
    try:
        validate_semantics(spec)
    except ValueError:
        return False

    entities = spec.get("entities", [])
    if not isinstance(entities, (list, tuple)) or not entities:
        return False
    try:
        entity_set = set(entities)
    except TypeError:
        return False
    if len(entity_set) != len(entities):
        return False

    if not _has_valid_durations_and_deadline(spec, entity_set):
        return False
    if not _has_valid_dependencies(spec.get("dependencies", []), entity_set):
        return False

    G = build_dependency_graph(spec)
    return nx.is_directed_acyclic_graph(G)


def check_dag_equivalence(spec_orig: dict, spec_extr: dict) -> bool:
    """
    Checks 1 and 2 of the T2.2a equivalence gate:
      1. Entity-set equality (order-independent).
      2. Reduced edge-set equality after transitive reduction.

    Returns False (no exception) if either graph is cyclic - nx.transitive_reduction
    raises nx.NetworkXError on cyclic DiGraph input, so the DAG guard is mandatory.
    """
    if set(spec_orig["entities"]) != set(spec_extr["entities"]):
        return False

    G_orig = build_dependency_graph(spec_orig)
    G_extr = build_dependency_graph(spec_extr)

    if not (nx.is_directed_acyclic_graph(G_orig) and nx.is_directed_acyclic_graph(G_extr)):
        return False

    G_orig_red = nx.transitive_reduction(G_orig)
    G_extr_red = nx.transitive_reduction(G_extr)
    return set(G_orig_red.edges()) == set(G_extr_red.edges())
