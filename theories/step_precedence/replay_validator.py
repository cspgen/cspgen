"""
Pattern 3 - Solver Replay Validation for step_precedence.
Called by StepPrecedenceTheory.validate_witness() inside verifiers/gates.py during
catalog generation. NOT reachable from tools/verify_puzzle.py.

Pure Python, no solver dependency. Checks that a topological ordering
satisfies all dependency edges in the spec.

One-sided: catches false-SAT only. Returns False on an invalid witness the
solver called SAT - caller must hard-fail, not certify.
"""

from typing import Any

from theories.step_precedence.valid_state import validate_semantics


def _validate_replay_spec(spec: dict[str, Any]) -> tuple[list[Any], set[Any], list[Any]]:
    """Validate spec structure, semantics, entities, and dependencies (R7)."""
    if not isinstance(spec, dict):
        raise ValueError(f"spec must be a dict, got {type(spec).__name__}")
    required_spec = {"entities", "dependencies"}
    missing = required_spec - spec.keys()
    if missing:
        raise KeyError(f"spec missing required keys: {sorted(missing, key=str)}")
    validate_semantics(spec)

    entities = spec["entities"]
    dependencies = spec["dependencies"]
    if not isinstance(entities, list):
        raise TypeError(f"spec 'entities' must be a list; got {type(entities).__name__}")
    if not isinstance(dependencies, list):
        raise TypeError(f"spec 'dependencies' must be a list; got {type(dependencies).__name__}")
    if not entities:
        raise ValueError("spec 'entities' must be non-empty")

    try:
        entity_set = set(entities)
    except TypeError as err:
        raise ValueError(f"spec 'entities' contains unhashable element: {err}") from err
    if len(entities) != len(entity_set):
        duplicates = {x for x in entities if entities.count(x) > 1}
        raise ValueError(
            f"spec 'entities' must be unique; duplicates: {sorted(duplicates, key=str)}"
        )

    for dep in dependencies:
        if not isinstance(dep, (list, tuple)) or len(dep) != 2:
            raise ValueError(
                f"each dependency must be a 2-element list [before, after]; got {dep!r}"
            )
        a, b = dep
        try:
            a_in = a in entity_set
            b_in = b in entity_set
        except TypeError as err:
            raise ValueError(f"dependency endpoints must be hashable: {dep!r}") from err
        if a == b:
            raise ValueError(f"dependency [{a!r}, {b!r}] cannot link a step to itself")
        if not (a_in and b_in):
            missing_entities = [x for x in (a, b) if x not in entity_set]
            raise ValueError(
                f"dependency [{a!r}, {b!r}] references {missing_entities!r} which is not in entities"
            )
    return entities, entity_set, dependencies


def replay_validator(spec: dict[str, Any], model: dict[str, Any]) -> bool:
    # 1. Spec boundary validation
    entities, entity_set, dependencies = _validate_replay_spec(spec)

    # 2. Model ingress check (P5: malformed candidate returns False, never raises)
    if not isinstance(model, dict):
        return False
    if "Order" not in model:
        return False
    ordering = model["Order"]

    # 3. Witness validation (returns False on invalid witness without raising)
    if not isinstance(ordering, list):
        return False

    try:
        ordering_set = set(ordering)
    except TypeError:
        return False

    if len(ordering) != len(entities) or ordering_set != entity_set:
        return False

    pos = {step: i for i, step in enumerate(ordering)}
    for a, b in dependencies:
        if pos[a] >= pos[b]:
            return False

    return True
