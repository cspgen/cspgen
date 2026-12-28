"""
Pattern 3 - Solver Replay Validation for pair_exclusion.
Called by PairExclusionTheory.validate_witness() inside verifiers/gates.py during
catalog generation. NOT reachable from tools/verify_puzzle.py.

Pure Python, no Z3 dependency.  Replays a step-indexed model dict against the
puzzle spec and verifies all six constraint classes (endpoints, predation safety,
escort crossing, cargo boarding rules, frame axiom, capacity).

One-sided: catches false-SAT only. If this returns False on a witness Z3 labelled
SAT, the caller hard-fails - it is a solver encoding error.
"""

from theories.pair_exclusion.valid_state import validate_semantics

_VALID_BANKS = {"L", "R"}


def _validate_bank_mappings(spec: dict, obj_set: set) -> None:
    for field in ("start", "goal"):
        bank_map = spec[field]
        if not isinstance(bank_map, dict) or set(bank_map.keys()) != obj_set:
            raise ValueError(f"spec['{field}'] must be a dict covering all objects")
        for v in bank_map.values():
            if not isinstance(v, str) or v not in _VALID_BANKS:
                raise ValueError(f"spec['{field}'] values must be in {_VALID_BANKS}")
    if spec["start"] == spec["goal"]:
        raise ValueError("spec['start'] and 'goal' must differ")


def _validate_spec(spec: dict) -> None:
    """Validate puzzle spec schema and relational constraints (R7). Raises KeyError/ValueError."""
    if not isinstance(spec, dict):
        raise ValueError(f"spec must be a dict, got {type(spec).__name__}")
    required = {"objects", "escort", "capacity", "start", "goal", "predation"}
    missing = required - spec.keys()
    if missing:
        raise KeyError(f"spec missing required keys: {sorted(missing)}")

    objects = spec["objects"]
    if not isinstance(objects, (list, tuple)) or len(objects) < 2:
        raise ValueError("spec['objects'] must be a sequence with at least 2 identifiers")
    try:
        obj_set = set(objects)
    except TypeError as err:
        raise ValueError(f"spec['objects'] contains unhashable element: {err}") from err
    if len(objects) != len(obj_set):
        raise ValueError("spec['objects'] must be a non-empty list of unique identifiers")

    escort = spec["escort"]
    try:
        escort_in = escort in obj_set
    except TypeError as err:
        raise ValueError(f"spec['escort'] must be hashable: {err}") from err
    if not escort_in:
        raise ValueError(f"spec['escort'] ({escort!r}) not in spec['objects']")

    capacity = spec["capacity"]
    if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 0:
        raise ValueError("spec['capacity'] must be a non-negative integer")

    _validate_bank_mappings(spec, obj_set)

    predation = spec["predation"]
    if not isinstance(predation, (list, tuple)):
        raise ValueError(f"spec['predation'] must be a sequence, got {type(predation).__name__}")
    for pair in predation:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"predation pair {pair!r} must be a 2-element sequence")
        u, v = pair
        try:
            u_in = u in obj_set
            v_in = v in obj_set
        except TypeError as err:
            raise ValueError(f"predation pair {pair!r} contains unhashable endpoint: {err}") from err
        if not u_in or not v_in or u == v or u == escort or v == escort:
            raise ValueError(f"predation pair {pair!r} contains invalid object identifiers")
    validate_semantics(spec)


def _validate_model_structure(model: object, obj_set: set) -> list[int] | None:
    """Validate candidate solver model structure without raising (P5)."""
    if not isinstance(model, dict) or not model:
        return None
    try:
        if not all(type(k) is int for k in model):
            return None
        steps = sorted(model.keys())
        horizon = steps[-1]
        if steps != list(range(horizon + 1)):
            return None
        for state in model.values():
            if not isinstance(state, dict) or set(state.keys()) != obj_set:
                return None
            if not all(isinstance(bank, str) and bank in _VALID_BANKS for bank in state.values()):
                return None
    except (TypeError, KeyError):
        return None
    return steps


def replay_validator(spec: dict, model: dict) -> bool:
    """
    Pure-Python SAT witness checker. No Z3 dependency.

    Simulates the move sequence in `model` against the puzzle rules in `spec`.
    Returns True iff the witness satisfies all constraints at every step.

    Checks (in order):
      1. model[0] matches spec['start']
      2. model[T] matches spec['goal']
      3. Predation: no pair (a,b) both on the unattended bank at any state 0..T
      4. Escort crosses at every step t -> t+1
      5. Any non-escort object that moved was on the escort's bank at step t
         and arrived at the escort's bank at step t+1
      6. Number of moved non-escort objects per step <= spec['capacity']

    If this returns False on a witness Z3 called SAT, that is a solver error --
    the caller (gates.py) must hard-fail, not certify.
    """
    # 1. Spec validation
    _validate_spec(spec)

    objects = spec["objects"]
    escort = spec["escort"]
    capacity = spec["capacity"]
    obj_set = set(objects)
    predation = spec["predation"]
    non_escort = [o for o in objects if o != escort]

    # 2. Model structure validation -- malformed solver output returns False
    steps = _validate_model_structure(model, obj_set)
    if steps is None:
        return False
    horizon = steps[-1]

    # 3. Endpoints
    if model[0] != spec["start"] or model[horizon] != spec["goal"]:
        return False

    # 4. Predation safety at every state
    for t in steps:
        state = model[t]
        escort_bank = state[escort]
        for a, b in predation:
            if state[a] != escort_bank and state[a] == state[b]:
                return False

    # 5. Transition validity
    for t in range(horizon):
        s_t = model[t]
        s_t1 = model[t + 1]
        escort_bank = s_t[escort]

        if s_t1[escort] == escort_bank:
            return False

        crossing = []
        for o in non_escort:
            if s_t1[o] == s_t[o]:
                continue
            if s_t[o] != escort_bank or s_t1[o] != s_t1[escort]:  # must board and land at the escort's banks
                return False
            crossing.append(o)

        if len(crossing) > capacity:
            return False

    return True
