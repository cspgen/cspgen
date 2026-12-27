from collections.abc import Iterable, Sequence
from typing import Any

import networkx as nx

from theories.graph_utils import build_dependency_graph

_SPEC_REQUIRED = frozenset({"entities", "dependencies", "workers"})


def _validate_spec(spec: dict) -> set:
    if not isinstance(spec, dict):
        raise TypeError(f"spec must be a dict, got {type(spec).__name__}")
    missing = _SPEC_REQUIRED - spec.keys()
    if missing:
        raise KeyError(f"spec missing required keys: {sorted(missing, key=str)}")

    entities = spec["entities"]
    if not isinstance(entities, (list, tuple, set, frozenset)) or not entities:
        raise ValueError("spec 'entities' must be a non-empty collection")
    try:
        entity_set = set(entities)
    except TypeError as err:
        raise ValueError(f"all entities must be hashable: {err}") from err
    if len(entity_set) != len(entities):
        raise ValueError("spec 'entities' must not contain duplicates")

    deps = spec["dependencies"]
    if not isinstance(deps, (list, tuple, set, frozenset)):
        raise ValueError("spec 'dependencies' must be a collection")
    for dep in deps:
        if not isinstance(dep, (list, tuple)) or len(dep) != 2:
            raise ValueError(f"dependency must be a 2-element sequence, got {dep!r}")
        u, v = dep
        try:
            u_in = u in entity_set
            v_in = v in entity_set
        except TypeError as err:
            raise ValueError(f"dependency endpoints must be hashable: {err}") from err
        if not u_in or not v_in:
            raise ValueError(f"dependency {dep!r} references unknown entity")

    workers = spec["workers"]
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError(f"spec 'workers' must be an int >= 1, got {workers!r}")

    return entity_set


def _validate_order(
    order: object,
    entity_set: set[Any],
    dependencies: Iterable[Sequence[Any]],
) -> bool:
    if not isinstance(order, list):
        return False
    try:
        order_set = set(order)
    except TypeError:
        return False
    if len(order) != len(entity_set) or order_set != entity_set:
        return False
    pos = {entity: idx for idx, entity in enumerate(order)}
    for u, v in dependencies:
        if pos[u] >= pos[v]:
            return False
    return True


def replay_validator(spec: dict, model: dict) -> bool:
    # P5: spec defects are benchmark corruption - raise, not return False
    entity_set = _validate_spec(spec)

    # P5: candidate defects - return False, never raise
    if not isinstance(model, dict):
        return False

    chain_cover = model.get("chain_cover")
    if not isinstance(chain_cover, list) or not chain_cover:
        return False

    # Check 1: every entity appears in exactly one non-empty chain
    seen = []
    for chain in chain_cover:
        if not isinstance(chain, list) or not chain:
            return False
        seen.extend(chain)
    try:
        if set(seen) != entity_set or len(seen) != len(entity_set):
            return False
    except TypeError:
        return False

    # Check 2: chain count within worker budget
    if len(chain_cover) > spec["workers"]:
        return False

    # Check 3: graph must be acyclic and each consecutive pair in a chain has a directed path in G
    G = build_dependency_graph(spec)
    if not nx.is_directed_acyclic_graph(G):
        return False
    G_star = nx.transitive_closure(G)
    for chain in chain_cover:
        for i in range(len(chain) - 1):
            if not G_star.has_edge(chain[i], chain[i + 1]):
                return False

    # Check 4: if Order is provided, it must be a valid topological ordering of entities
    if "Order" in model and not _validate_order(
        model["Order"], entity_set, spec["dependencies"]
    ):
        return False

    return True
