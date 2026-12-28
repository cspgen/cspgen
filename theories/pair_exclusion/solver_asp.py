"""
Independent Clingo/ASP solver for pair_exclusion.

Architecturally distinct from Z3 BMC and BFS: uses declarative rule compilation
with CDNL (conflict-driven no-good learning) via the clingo Python API.

Interface: solve_asp(spec) -> {"sat": True, "L_min": int, "N_paths": int}
Raises HorizonExhaustedError if heuristic bound is exhausted (SAT undetermined).

No imports from solver.py or solver_nx.py.  The encoding is derived independently
from the spec schema, not from shared helper functions.
"""

import clingo

from theories.pair_exclusion.valid_state import validate_semantics

_BANK = {"L": 0, "R": 1}


class HorizonExhaustedError(RuntimeError):
    """Raised when solve_asp exhausts the heuristic horizon without finding a solution."""


def _validate_bank_mappings(spec: dict, obj_set: set) -> None:
    for field in ("start", "goal"):
        bank_map = spec[field]
        if not isinstance(bank_map, dict):
            raise ValueError(f"spec['{field}'] must be a dict mapping objects to banks")
        keys_set = set(bank_map.keys())
        if keys_set != obj_set:
            missing_objs = obj_set - keys_set
            extra_objs = keys_set - obj_set
            reasons = []
            if missing_objs:
                reasons.append(f"missing entries for {sorted(missing_objs, key=str)}")
            if extra_objs:
                reasons.append(f"unknown entries for {sorted(extra_objs, key=str)}")
            raise ValueError(f"spec['{field}'] keys must match objects: {', '.join(reasons)}")
        bad_vals = {k: v for k, v in bank_map.items() if v not in ("L", "R") or not isinstance(v, str)}
        if bad_vals:
            raise ValueError(f"spec['{field}'] values must be 'L' or 'R', got: {bad_vals}")


def _validate_predation(predation: object, obj_set: set, escort: object) -> None:
    if not isinstance(predation, (list, tuple)):
        raise ValueError(f"spec['predation'] must be a sequence, got {type(predation).__name__}")
    for pair in predation:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"predation pair must be a 2-element sequence, got {pair!r}")
        u, v = pair
        try:
            any_missing = u not in obj_set or v not in obj_set
        except TypeError as err:
            raise ValueError(
                f"predation pair {tuple(pair)!r} contains unhashable endpoint: {err}"
            ) from err
        if any_missing:
            raise ValueError(f"predation pair {tuple(pair)!r} contains unknown object(s)")
        if u == escort or v == escort:
            raise ValueError(f"predation pair {tuple(pair)!r} must not include escort {escort!r}")
        if u == v:
            raise ValueError(f"predation pair {tuple(pair)!r} is self-referential")


def _validate_spec(spec: dict) -> None:
    """Full spec contract validation at the solve_asp entry point."""
    if not isinstance(spec, dict):
        raise ValueError(f"spec must be a dict, got {type(spec).__name__}")
    required = {"objects", "escort", "capacity", "start", "goal", "predation"}
    missing = required - spec.keys()
    if missing:
        raise KeyError(f"spec missing required keys: {sorted(missing)}")

    objects = spec["objects"]
    escort = spec["escort"]
    cap = spec["capacity"]

    if not isinstance(objects, (list, tuple)) or len(objects) < 2:
        raise ValueError("spec['objects'] must be a sequence with at least 2 identifiers")
    try:
        obj_set = set(objects)
    except TypeError as err:
        raise ValueError(f"spec['objects'] contains unhashable element: {err}") from err
    if len(obj_set) != len(objects):
        raise ValueError("spec['objects'] must be a non-empty list of unique identifiers")
    try:
        escort_in = escort in obj_set
    except TypeError as err:
        raise ValueError(f"spec['escort'] must be hashable: {err}") from err
    if not escort_in:
        raise ValueError(f"spec['escort'] ({escort!r}) is not in spec['objects']")
    if isinstance(cap, bool) or not isinstance(cap, int) or cap < 1:
        raise ValueError(f"spec['capacity'] must be a positive integer, got {cap!r}")

    _validate_bank_mappings(spec, obj_set)
    if spec["start"] == spec["goal"]:
        raise ValueError("spec['start'] and 'goal' must differ")
    _validate_predation(spec["predation"], obj_set, escort)
    validate_semantics(spec)


def _build_asp_program(spec: dict, H: int) -> str:
    """Build the ASP program string for a fixed horizon H.

    Objects are mapped to integer indices 0..n-1 to avoid ASP atom naming
    conflicts (ASP treats uppercase-first identifiers as variables, not constants).
    Banks: 0 = Left, 1 = Right.
    """
    objects = spec["objects"]
    escort = spec["escort"]
    ei = objects.index(escort)
    predation = spec["predation"]
    cap = spec["capacity"]
    n = len(objects)
    start = spec["start"]
    goal = spec["goal"]

    assert isinstance(H, int) and H > 0, f"Horizon H must be a positive integer, got {H!r}"
    assert escort in objects, "Escort must exist in objects"
    assert cap >= 1, "Capacity must be positive"
    assert len(objects) == len(set(objects)), "Object identifiers must be unique"

    L = []

    effective_cap = min(cap, n - 1)
    L.append(f"obj(0..{n - 1}).")
    L.append(f"escort_idx({ei}).")
    L.append(f"capacity({effective_cap}).")

    # Predation facts (both directions -- predation is symmetric)
    for a, b in predation:
        ai, bi = objects.index(a), objects.index(b)
        L.append(f"pred({ai},{bi}).")
        L.append(f"pred({bi},{ai}).")

    for i, obj in enumerate(objects):
        L.append(f"pos({i},{_BANK[start[obj]]},0).")

    # Escort always crosses at every step (deterministic)
    L.append(f"pos({ei},1,T+1) :- pos({ei},0,T), T < {H}.")
    L.append(f"pos({ei},0,T+1) :- pos({ei},1,T), T < {H}.")

    # Non-escort objects: choose to cross or not at each step
    # Eligible: currently on the same bank as the escort
    L.append(
        f"{{ cross(I,T) : obj(I), I != {ei}, pos(I,B,T), pos({ei},B,T) }}"
        f" :- T = 0..{H - 1}."
    )

    # Capacity constraint: at most cap objects cross per step
    L.append(f":- T = 0..{H - 1}, #count{{ I : cross(I,T) }} > C, capacity(C).")

    # Movement: crossing objects swap bank; non-crossing objects stay
    L.append("pos(I,1,T+1) :- cross(I,T), pos(I,0,T).")
    L.append("pos(I,0,T+1) :- cross(I,T), pos(I,1,T).")
    L.append(
        f"pos(I,B,T+1) :- obj(I), I != {ei}, not cross(I,T), pos(I,B,T), T < {H}."
    )

    # Validity constraint: predation pair on the same bank without the escort is forbidden
    # Applies at every time step including T=0
    L.append(
        f":- pred(A,B), pos(A,K,T), pos(B,K,T),"
        f" escort_idx(EI), pos(EI,K2,T), K != K2, T = 0..{H}."
    )

    # Goal: each object must be on its target bank at time H
    for i, obj in enumerate(objects):
        L.append(f":- not pos({i},{_BANK[goal[obj]]},{H}).")

    return "\n".join(L)


def _count_models(ctl: clingo.Control, H: int) -> int:
    """Count stable models; raise RuntimeError on unknown or interrupted solve status."""
    try:
        n_models = 0
        with ctl.solve(yield_=True) as handle:
            for _ in handle:
                n_models += 1
            result = handle.get()
    except RuntimeError as err:
        raise RuntimeError(f"Clingo solving failed at horizon H={H}: {err}") from err
    if result.unknown or result.interrupted:
        raise RuntimeError(
            f"Clingo solver returned unknown or interrupted status at horizon H={H}"
        )
    return n_models


def solve_asp(spec: dict) -> dict:
    """Solve a pair_exclusion puzzle via Clingo ASP.

    Uses iterative deepening: tries H = 1, 2, ..., max_H.  The first H
    that yields at least one stable model is L_min.  The count of all
    stable models at that H is N_paths (each stable model encodes a
    distinct assignment of which objects cross at each step).

    Returns {"sat": True, "L_min": int, "N_paths": int} on success.
    Raises HorizonExhaustedError if the heuristic bound is exhausted without finding
    a solution (SAT status is undetermined, not proved UNSAT).
    """
    _validate_spec(spec)

    n_non_escort = len(spec["objects"]) - 1
    # Star-graph (tau=1, K_{1,k}) upper bound is 2*n_non_escort+1; +2 buffer for unclassified cases
    max_H = 2 * n_non_escort + 3

    for H in range(1, max_H + 1):
        program = _build_asp_program(spec, H)
        try:
            ctl = clingo.Control(["--models=0", "--warn=none"])  # 0 = enumerate all models
            ctl.add("base", [], program)
            ctl.ground([("base", [])])
        except RuntimeError as err:
            raise RuntimeError(f"Clingo grounding failed at horizon H={H}: {err}") from err

        n_models = _count_models(ctl, H)
        if n_models > 0:
            return {"sat": True, "L_min": H, "N_paths": n_models}

    raise HorizonExhaustedError(
        f"Horizon exhausted: no solution found up to heuristic max_H={max_H}; "
        f"SAT status undetermined."
    )
