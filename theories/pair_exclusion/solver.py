"""
Primary solver for pair_exclusion puzzles.

Architecture: Z3 incremental BMC is the main solver; BFS independently
cross-checks L_min and provides exact N_paths.

  Z3 BMC  -- unrolls time-step axioms, asks satisfiability at each horizon T;
             returns witness model and L_min on SAT
  BFS     -- explores reachable states level-by-level; cross-checks L_min and
             certifies UNSAT by exhausting the reachable component
  Both must agree; disagreement raises ValueError before any result is returned.

PairExclusionTheory (TheoryBase subclass) is the public entry point for the
catalog pipeline.  Module-level helpers (_bfs_solve, _solve_z3_incremental, bfs_one_path)
are also used directly by tests and analysis scripts.
"""

import copy
import math
from collections import defaultdict, deque
from collections.abc import Sequence
from itertools import combinations

import networkx as nx
from z3 import Bool, Implies, Not, Or, PbLe, Solver, is_true, sat, unknown, unsat

from theories.base import SolveResult, TheoryBase
from theories.pair_exclusion.prefilter import (
    build_predation_graph,
    compute_tau,
    min_split_capacity,
)
from theories.pair_exclusion.valid_state import validate_semantics

_SPEC_REQUIRED = frozenset({'objects', 'escort', 'capacity', 'start', 'goal', 'predation'})


def _validate_bank_mappings(spec: dict, obj_set: set, context: str) -> None:
    for field in ('start', 'goal'):
        bank_map = spec[field]
        if not isinstance(bank_map, dict):
            raise ValueError(f"{context}: {field} must be a dict, got {type(bank_map).__name__}")
        if bank_map.keys() != obj_set:
            raise ValueError(f"{context}: {field} keys do not match objects {sorted(obj_set, key=str)}")
        for bank in bank_map.values():
            if not isinstance(bank, str) or bank not in ('L', 'R'):
                raise ValueError(f"{context}: {field} contains bank values outside {{'L', 'R'}}")


def _validate_predation(spec: dict, non_escort: set, context: str) -> None:
    predation = spec['predation']
    if not isinstance(predation, (list, tuple)):
        raise ValueError(f"{context}: predation must be a sequence, got {type(predation).__name__}")
    for item in predation:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(f"{context}: predation item {item!r} is not a 2-element sequence")
        u, v = item
        try:
            endpoint_missing = u not in non_escort or v not in non_escort
        except TypeError as err:
            raise ValueError(
                f"{context}: predation endpoints ({u!r}, {v!r}) contain unhashable value: {err}"
            ) from err
        if endpoint_missing:
            raise ValueError(
                f"{context}: predation endpoints ({u!r}, {v!r}) must be non-escort objects in {sorted(non_escort, key=str)}"
            )
        if u == v:
            raise ValueError(f"{context}: predation pair ({u!r}, {v!r}) cannot link an object to itself")


def _parse_integer_deficit(deficit: int | float) -> int:
    """Validate and return a positive integer UNSAT deficit >= 1."""
    if (
        isinstance(deficit, bool)
        or not isinstance(deficit, (int, float))
        or not math.isfinite(deficit)
    ):
        raise ValueError(
            f"pair_exclusion.make_twin: deficit must be a positive integer (>= 1), got {deficit!r}"
        )
    if isinstance(deficit, float) and not deficit.is_integer():
        raise ValueError(
            f"pair_exclusion.make_twin: deficit must be an integer (>= 1), got {deficit!r}"
        )
    deficit_int = int(deficit)
    if deficit_int < 1:
        raise ValueError(
            f"pair_exclusion.make_twin: deficit must be >= 1, got {deficit!r}"
        )
    return deficit_int


def _greedy_matching_size(G: nx.Graph) -> int:
    """Deterministic max-degree-sum greedy maximal matching size on G."""
    deg = dict(G.degree())
    edges = sorted(
        G.edges(),
        key=lambda e: (-(deg[e[0]] + deg[e[1]]), min(str(e[0]), str(e[1])), max(str(e[0]), str(e[1]))),
    )
    used: set = set()
    matched = 0
    for u, v in edges:
        if u not in used and v not in used:
            used.add(u)
            used.add(v)
            matched += 1
    return matched


def _bipartite_two_coloring_bound(G: nx.Graph) -> int:
    """Sum over connected components of min(|L_C|, |R_C|) from bipartite 2-coloring."""
    total = 0
    for comp in nx.connected_components(G):
        sub = G.subgraph(comp)
        if sub.number_of_edges() == 0:
            continue
        color = nx.bipartite.color(sub)
        c0 = sum(1 for v in comp if color[v] == 0)
        c1 = len(comp) - c0
        total += min(c0, c1)
    return total


def _c_split_bipartite(G: nx.Graph) -> int:
    """Exact minimum capacity C >= 1 such that non-escort splits into 2 independent sets <= C."""
    return min_split_capacity(G)


def _require_spec(spec: dict, context: str) -> None:
    if not isinstance(spec, dict):
        raise ValueError(f"{context}: spec must be a dict, got {type(spec).__name__}")
    missing = _SPEC_REQUIRED - spec.keys()
    if missing:
        raise KeyError(f"{context}: spec missing required keys {sorted(missing)}")
    capacity = spec['capacity']
    if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 0:
        raise ValueError(f"{context}: capacity must be an integer >= 0, got {capacity!r}")
    objects = spec['objects']
    if not isinstance(objects, (list, tuple)) or len(objects) < 2:
        raise ValueError(f"{context}: objects must be a sequence with at least 2 identifiers")
    try:
        obj_set = set(objects)
    except TypeError as err:
        raise ValueError(f"{context}: objects contains unhashable element: {err}") from err
    if len(obj_set) != len(objects):
        raise ValueError(f"{context}: objects contains duplicate identifiers")
    escort = spec['escort']
    try:
        escort_in = escort in obj_set
    except TypeError as err:
        raise ValueError(f"{context}: escort {escort!r} must be hashable: {err}") from err
    if not escort_in:
        raise ValueError(f"{context}: escort {escort!r} not in objects")
    _validate_bank_mappings(spec, obj_set, context)
    if spec['start'] == spec['goal']:
        raise ValueError(f"{context}: start and goal states must differ")
    _validate_predation(spec, obj_set - {escort}, context)
    validate_semantics(spec)


def _spec_valid(spec: object) -> bool:
    if not isinstance(spec, dict):
        return False
    try:
        _require_spec(spec, '_spec_valid')
        return True
    except (KeyError, ValueError):
        return False


# --- BFS ---

def _bfs_state_valid(state: tuple, idx: dict, escort: object, predation: Sequence) -> bool:
    escort_bank = state[idx[escort]]
    for a, b in predation:
        if state[idx[a]] != escort_bank and state[idx[a]] == state[idx[b]]:
            return False
    return True


def _bfs_solve(spec: dict, depth_max: int | None = None, npaths_cap: int | None = None) -> dict:
    """
    Exact BFS over the explicit state graph.
    Returns {'L_min': int|None, 'N_paths': int, 'fully_explored': bool}.

    fully_explored is True iff the reachable component from start was completely
    traversed (frontier became empty before depth_max), giving a mathematical
    proof that goal is unreachable. fully_explored is False if depth_max was
    reached with a non-empty frontier -- reachability is inconclusive.

    counts[state] at each depth = number of distinct move sequences of exactly
    that length reaching state. At L_min, no path can contain a repeated state
    (removing the cycle would yield a shorter solution, contradicting minimality),
    so the count is exact.
    """
    objects = spec['objects']
    escort = spec['escort']
    non_escort = [o for o in objects if o != escort]
    capacity = spec['capacity']
    idx = {o: i for i, o in enumerate(objects)}
    assert capacity >= 0, f"capacity must be >= 0, got {capacity}"
    assert len(objects) >= 2, f"spec must have escort + at least one non-escort object, got {objects}"

    start = tuple(spec['start'][o] for o in objects)
    goal = tuple(spec['goal'][o] for o in objects)
    if start == goal:
        raise ValueError("_bfs_solve: start and goal states must differ")

    predation = spec['predation']

    def successors(state: tuple):
        escort_bank = state[idx[escort]]
        next_bank = 'R' if escort_bank == 'L' else 'L'
        boardable = [o for o in non_escort if state[idx[o]] == escort_bank]
        for size in range(min(capacity, len(boardable)) + 1):
            for subset in combinations(boardable, size):
                ns_list = list(state)
                ns_list[idx[escort]] = next_bank
                for o in subset:
                    ns_list[idx[o]] = next_bank
                ns = tuple(ns_list)
                if _bfs_state_valid(ns, idx, escort, predation):
                    yield ns

    if not _bfs_state_valid(start, idx, escort, predation):
        return {'L_min': None, 'N_paths': 0, 'fully_explored': True}

    if depth_max is None:
        depth_max = 4 * len(objects)  # heuristic; no formal diameter proof; exhaustion handled explicitly below

    counts = defaultdict(int)
    counts[start] = 1
    visited = {start}

    for depth in range(1, depth_max + 1):
        next_counts = defaultdict(int)
        new_states = False
        for state, c in counts.items():
            for s in successors(state):
                if npaths_cap is not None:
                    # Cap at npaths_cap + 1, not npaths_cap, so callers can distinguish
                    # "count == cap" from "count exceeded cap" by checking > npaths_cap.
                    next_counts[s] = min(next_counts[s] + c, npaths_cap + 1)
                else:
                    next_counts[s] += c
                if s not in visited:
                    visited.add(s)
                    new_states = True
        counts = next_counts
        if not counts or not new_states:
            # Frontier empty OR no new state discovered: reachable component exhausted.
            # Cycles keep frontier non-empty but add no new states once exhausted.
            return {'L_min': None, 'N_paths': 0, 'fully_explored': True}
        if goal in counts:
            return {'L_min': depth, 'N_paths': counts[goal]}

    return {'L_min': None, 'N_paths': 0, 'fully_explored': False, 'exhausted': True}


def _reconstruct_path(cur: tuple, parent: dict, move_of: dict) -> list:
    path = []
    while move_of[cur] is not None:
        path.append(move_of[cur])
        cur = parent[cur]
    path.reverse()
    return path


def _bfs_one_path_successors(
    state: tuple,
    eloc: str,
    escort: str,
    non_escort: list,
    cap: int,
    predation: list,
):
    sd = dict(state)
    dest = 'R' if eloc == 'L' else 'L'
    eligible = [o for o in non_escort if sd[o] == eloc]
    for sz in range(min(cap, len(eligible)) + 1):
        for cargo in combinations(eligible, sz):
            new_sd = dict(sd)
            new_sd[escort] = dest
            for o in cargo:
                new_sd[o] = dest
            unattended = {o for o in non_escort if new_sd[o] == eloc}
            # eloc is the bank the escort just left; objects remaining there are unattended.
            # Predation fires between any pair both left on that abandoned bank.
            if any(p[0] in unattended and p[1] in unattended for p in predation):
                continue
            yield tuple(sorted(new_sd.items())), dest, {'cargo': sorted(cargo), 'dir': f'{eloc}->{dest}'}


def bfs_one_path(spec: dict) -> list | None:
    """
    Return one BFS-shortest solution as a list of {cargo, dir} step dicts, or None.

    Each step dict: {'cargo': [obj, ...], 'dir': 'L->R' or 'R->L'}.
    cargo is the sorted list of non-escort objects that crossed with the escort.
    """
    _require_spec(spec, 'bfs_one_path')
    escort = spec['escort']
    non_escort = [o for o in spec['objects'] if o != escort]

    start = tuple(sorted(spec['start'].items()))
    goal = tuple(sorted(spec['goal'].items()))

    parent: dict[tuple, tuple | None] = {start: None}
    move_of: dict[tuple, tuple | None] = {start: None}
    queue = deque([(start, spec['start'][escort])])

    while queue:
        state, eloc = queue.popleft()
        if state == goal:
            return _reconstruct_path(state, parent, move_of)
        for next_state, next_eloc, move in _bfs_one_path_successors(
            state, eloc, escort, non_escort, spec['capacity'], spec['predation']
        ):
            if next_state not in parent:
                parent[next_state] = state
                move_of[next_state] = move
                queue.append((next_state, next_eloc))
    return None


# --- Z3 incremental BMC ---

def _extract_model(m, pos: dict, objects: list, T: int) -> dict:
    """Convert a Z3 model into a step-indexed bank assignment dict."""
    return {
        step: {o: ('R' if is_true(m.eval(pos[o][step])) else 'L') for o in objects}
        for step in range(T + 1)
    }


def _solve_z3_incremental(spec: dict, T_max: int = 30) -> dict:
    """
    Incremental Z3 BMC: adds one step at a time, reusing learned clauses.
    Returns {'sat': bool, 'model': dict|None, 'L_min': int|None}.
    model is {step: {obj: bank}} for steps 0..L_min.

    Boundary contract (see docs/theories/pair_exclusion.md):
      - Move variables:      steps 0..T-1  (carrier acts between states)
      - Predation check:     states 0..T   (after carrier docks at each state)
      - Goal assertion:      pushed/popped at each T; permanently added on SAT
      - Frame axiom:         explicit for every unmoved object at every step
    """
    objects = spec['objects']
    escort = spec['escort']
    non_escort = [o for o in objects if o != escort]
    capacity = spec['capacity']
    assert capacity >= 0, f"capacity must be >= 0, got {capacity}"
    if spec['start'] == spec['goal']:
        raise ValueError("_solve_z3_incremental: start and goal states must differ")

    s = Solver()
    pos = {o: {} for o in objects}
    moved = {o: {} for o in non_escort}

    # State 0: initial positions and predation check
    for o in objects:
        pos[o][0] = Bool(f'pos_{o}_0')
        # (spec['start'][o] == 'R') is a Python bool; Z3 accepts it as a boolean constant.
        s.add(pos[o][0] == (spec['start'][o] == 'R'))
    for a, b in spec['predation']:
        s.add(Or(pos[a][0] != pos[b][0], pos[a][0] == pos[escort][0]))

    for T in range(1, T_max + 1):
        t = T - 1  # step index between states t and T

        # Allocate new variables for this step
        for o in non_escort:
            moved[o][t] = Bool(f'mov_{o}_{t}')
        for o in objects:
            pos[o][T] = Bool(f'pos_{o}_{T}')

        # Escort always crosses
        s.add(pos[escort][T] != pos[escort][t])

        for o in non_escort:
            # Object can only board from the escort's current bank
            s.add(Implies(moved[o][t], pos[o][t] == pos[escort][t]))
            # Moved objects arrive at the escort's new bank
            s.add(Implies(moved[o][t], pos[o][T] == pos[escort][T]))
            # Frame axiom: unmoved objects stay on their current bank
            s.add(Implies(Not(moved[o][t]), pos[o][T] == pos[o][t]))

        # Capacity: at most `capacity` non-escort objects move per crossing
        effective_capacity = min(capacity, len(non_escort))
        if effective_capacity < len(non_escort):
            s.add(PbLe([(moved[o][t], 1) for o in non_escort], effective_capacity))

        # Predation at state T (after carrier docks)
        for a, b in spec['predation']:
            s.add(Or(pos[a][T] != pos[b][T], pos[a][T] == pos[escort][T]))

        # Test goal at T without permanently committing it
        s.push()
        for o in objects:
            # Same Python-bool-as-Z3-constant idiom as state 0 initialisation above.
            s.add(pos[o][T] == (spec['goal'][o] == 'R'))

        result = s.check()
        if result == sat:
            m = s.model()
            model = _extract_model(m, pos, objects, T)
            s.pop()
            return {'sat': True, 'model': model, 'L_min': T}
        if result == unknown:
            s.pop()
            raise RuntimeError(
                f"Z3 returned unknown at T={T} -- solver timeout or resource exhaustion. "
                f"Result is inconclusive; cannot assert unsolvability."
            )
        if result != unsat:
            s.pop()
            raise RuntimeError(f"Z3 returned unexpected check status at T={T}: {result!r}")

        s.pop()

    return {'sat': False, 'model': None, 'L_min': None, 'exhausted': True}


def _build_graph(spec: dict):
    """Build a NetworkX graph from spec predation list. Returns (ok, G) or (False, None)."""
    import networkx as nx
    escort = spec['escort']
    valid = {o for o in spec['objects'] if o != escort}
    for item in spec['predation']:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            return False, None
        u, v = item
        if u == escort or v == escort or u not in valid or v not in valid:
            return False, None
    G = nx.Graph()
    G.add_nodes_from(valid)
    G.add_edges_from(spec['predation'])
    return True, G


def _apply_iso(k: str, phi: dict, orig_escort: str, extr_escort: str) -> str:
    # phi is a GraphMatcher node mapping over the predation graph, which excludes the escort.
    # The escort must be handled separately; phi[orig_escort] would KeyError.
    return extr_escort if k == orig_escort else phi[k]


def _build_diagnose_graph(spec: dict):
    """Build predation graph for diagnose(), returning (G, error_message)."""
    import networkx as nx

    escort = spec["escort"]
    valid = {o for o in spec["objects"] if o != escort}
    for item in spec["predation"]:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            return None, "invalid_predation: each entry must be a 2-element list [u, v]"
        u, v = item
        if u == escort or v == escort:
            return None, f"invalid_predation: escort '{escort}' appears in a predation pair"
        if u not in valid:
            return None, f"invalid_predation: predation endpoint '{u}' not in objects"
        if v not in valid:
            return None, f"invalid_predation: predation endpoint '{v}' not in objects"
    G = nx.Graph()
    G.add_nodes_from(valid)
    G.add_edges_from(spec["predation"])
    return G, None


# --- Theory class ---

class PairExclusionTheory(TheoryBase):

    _tau: int | None = None  # cached after solve(); read by target_threshold()

    def prefilter(self, spec: dict) -> bool:
        from theories.pair_exclusion.prefilter import prefilter as _prefilter
        return _prefilter(spec)

    def solve(self, spec: dict, npaths_cap: int | None = None) -> SolveResult:
        """
        Z3 incremental BMC is primary: finds L_min and provides the witness model.
        BFS cross-checks L_min and provides exact N_paths (fast for N <= ~15).
        UNSAT is certified only when BFS fully explores the reachable component
        (frontier empties before depth_max). If Z3 exhausts its bound and BFS
        does not fully explore, reachability is inconclusive and RuntimeError is raised.
        """
        self._tau = None
        _require_spec(spec, 'PairExclusionTheory.solve')
        G = build_predation_graph(spec)
        tau = compute_tau(G)
        T_max = max(20, 4 * len(spec['objects']))  # heuristic; solve() raises RuntimeError on exhaustion

        z3 = _solve_z3_incremental(spec, T_max)
        bfs = _bfs_solve(spec, depth_max=T_max, npaths_cap=npaths_cap)

        if z3['sat'] != (bfs['L_min'] is not None):
            raise ValueError(
                f"Z3/BFS SAT disagreement: Z3={'SAT' if z3['sat'] else 'UNSAT'}, "
                f"BFS L_min={bfs['L_min']}"
            )

        if not z3['sat']:
            if not bfs['fully_explored']:
                raise RuntimeError(
                    f"Search bound {T_max} exhausted; BFS did not fully explore the reachable "
                    f"component. Instance reachability is inconclusive."
                )
            self._tau = tau
            return SolveResult(
                sat=False,
                model=None,
                formal_record={
                    'tau': tau,
                    'L_min': None,
                    'N_paths': 0,
                    'unsat_certificate': 'UNSAT',
                },
            )

        if z3['L_min'] != bfs['L_min']:
            raise ValueError(
                f"Z3/BFS L_min mismatch: Z3={z3['L_min']}, BFS={bfs['L_min']} -- "
                "check frame axioms and BMC boundary in _solve_z3_incremental"
            )

        self._tau = tau
        return SolveResult(
            sat=True,
            model=z3['model'],
            formal_record={
                'tau': tau,
                'L_min': z3['L_min'],
                'N_paths': bfs['N_paths'],
                'sat_certificate': 'SAT',
            },
        )

    def make_twin(self, spec: dict, *, deficit: int | float = 1) -> dict:
        parsed_deficit = _parse_integer_deficit(deficit)
        _require_spec(spec, 'make_twin')
        G = build_predation_graph(spec)
        tau = compute_tau(G)
        if tau < 1:
            raise ValueError(
                f"make_twin requires tau >= 1 (got tau={tau}); "
                "predation graph has no edges so an UNSAT twin cannot be constructed"
            )
        twin_cap = tau - parsed_deficit
        if twin_cap < 0:
            raise ValueError(
                f"make_twin requires deficit <= tau (got deficit={parsed_deficit}, tau={tau})"
            )
        twin = copy.deepcopy(spec)
        twin['capacity'] = twin_cap  # capacity=0 when tau == deficit is intentional: escort travels alone
        return twin

    def scalar_bound(self, spec: dict) -> int:
        _require_spec(spec, 'scalar_bound')
        return int(spec['capacity'])

    def trivial_sat_bound(self, spec: dict) -> int:
        _require_spec(spec, 'trivial_sat_bound')
        G = build_predation_graph(spec)
        if not nx.is_bipartite(G):
            raise ValueError("Predation graph is not bipartite; trivial_sat_bound is undefined.")
        if G.number_of_nodes() == 0:
            return 0
        if G.number_of_edges() == 0:
            return 1
        return min(_bipartite_two_coloring_bound(G) + 1, _c_split_bipartite(G))

    def trivial_unsat_bound(self, spec: dict) -> int:
        _require_spec(spec, 'trivial_unsat_bound')
        G = build_predation_graph(spec)
        if not nx.is_bipartite(G):
            raise ValueError("Predation graph is not bipartite; trivial_unsat_bound is undefined.")
        return max(1, _greedy_matching_size(G))

    def make_unconstrained(self, spec: dict) -> dict:
        _require_spec(spec, 'make_unconstrained')
        unconstrained = copy.deepcopy(spec)
        # len(objects) includes the escort, so this exceeds the n-1 maximum useful cargo.
        # Intentional: large enough that the capacity constraint never binds.
        unconstrained['capacity'] = len(spec['objects'])
        return unconstrained

    def valid_state(self, spec: dict, state: dict) -> bool:
        _require_spec(spec, 'valid_state')
        from theories.pair_exclusion.valid_state import valid_state as _valid_state
        return _valid_state(spec, state)

    def validate_boundary_conditions(self, spec: dict) -> None:
        from theories.base import SpecContractError, TheoryBoundaryError
        try:
            if not self.valid_state(spec, spec['start']):
                raise TheoryBoundaryError("start state violates pair_exclusion constraints")
            if not self.valid_state(spec, spec['goal']):
                raise TheoryBoundaryError("goal state violates pair_exclusion constraints")
        except TheoryBoundaryError:
            raise
        except (KeyError, TypeError, ValueError) as exc:
            raise SpecContractError(f"spec structure invalid at boundary check: {exc}") from exc

    def validate_witness(self, spec: dict, model: dict) -> bool:
        _require_spec(spec, 'validate_witness')
        from theories.pair_exclusion.replay_validator import replay_validator
        return replay_validator(spec, model)

    def equivalence_check(self, spec_orig: dict, spec_extr: dict) -> bool:
        import networkx as nx
        from networkx.algorithms.isomorphism import GraphMatcher

        if not _spec_valid(spec_orig) or not _spec_valid(spec_extr):
            return False

        ok_orig, G_orig = _build_graph(spec_orig)
        ok_extr, G_extr = _build_graph(spec_extr)
        if not ok_orig or not ok_extr:
            return False
        if not nx.is_bipartite(G_orig) or not nx.is_bipartite(G_extr):
            return False

        if spec_extr['capacity'] != spec_orig['capacity']:
            return False

        gm = GraphMatcher(G_orig, G_extr)
        for phi in gm.isomorphisms_iter():
            if {_apply_iso(k, phi, spec_orig['escort'], spec_extr['escort']): v
                    for k, v in spec_orig['start'].items()} != spec_extr['start']:
                continue
            if {_apply_iso(k, phi, spec_orig['escort'], spec_extr['escort']): v
                    for k, v in spec_orig['goal'].items()} != spec_extr['goal']:
                continue
            return True

        return False

    # ------------------------------------------------------------------
    # Prose pipeline interface
    # ------------------------------------------------------------------

    def format_template_vars(self, spec: dict, theme_data: dict) -> dict:
        """Return template variable dict for spec_to_prose.wrap()."""
        tau = spec.get("tau") or compute_tau(build_predation_graph(spec))
        pairs = spec["predation"]
        predation_str = "(none)" if not pairs else "\n".join(f"- {a} and {b}" for a, b in pairs)
        escort = spec["escort"]
        non_escort = {k: v for k, v in spec["start"].items() if k != escort}
        start_str = ", ".join(f"{k}:{v}" for k, v in sorted(non_escort.items(), key=lambda kv: str(kv[0])))
        non_escort_goal = {k: v for k, v in spec["goal"].items() if k != escort}
        goal_str = ", ".join(f"{k}:{v}" for k, v in sorted(non_escort_goal.items(), key=lambda kv: str(kv[0])))
        _num_words = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five",
                      6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}
        capacity_sat = spec["capacity"]
        return {
            "objects":        ", ".join(o for o in spec["objects"] if o != escort),
            "escort":         escort,
            "predation_pairs": predation_str,
            "pair_count":     len(pairs),
            "capacity_sat":   capacity_sat,
            "capacity_unsat": tau - 1,
            "capacity_words": _num_words.get(capacity_sat, str(capacity_sat)),
            "start":          start_str,
            "goal":           goal_str,
            "theme_intro":    theme_data.get("theme_intro", ""),
            "transport_noun": theme_data.get("transport_noun", ""),
            "escort_roles":   theme_data.get("escort_roles", ""),
            "exemplar":       theme_data.get("exemplar", ""),
        }

    def extractor_schema(self) -> type:
        """Return Pydantic model for structured extraction."""
        from pydantic import BaseModel

        class _PairExclusionExtractedSpec(BaseModel):
            theory: str
            objects: list[str]
            escort: str
            start: dict[str, str]
            goal: dict[str, str]
            predation: list[list[str]]
            capacity: int

        return _PairExclusionExtractedSpec

    def required_fields(self) -> frozenset:
        return frozenset({"objects", "escort", "start", "goal", "predation", "capacity"})

    def out_port_keys(self) -> frozenset:
        return frozenset({"Min_solution_steps", "Shortest_path_count"})

    def target_threshold(self, in_port: str) -> int:
        if in_port != "capacity":
            raise NotImplementedError(
                f"PairExclusionTheory has no threshold for in_port={in_port!r}"
            )
        if self._tau is None:
            raise ValueError(
                "target_threshold() requires solve() to have been called first"
            )
        return self._tau

    def solve_required_fields(self) -> frozenset:
        return frozenset({'objects', 'escort', 'capacity', 'start', 'goal', 'predation'})

    def diagnose(self, spec_orig: dict, spec_extr: dict) -> str:  # noqa: C901  # Structural: mathematical decision cascade
        """Narrow a failed equivalence_check to a specific error code for correction hints."""
        from networkx.algorithms.isomorphism import GraphMatcher

        if spec_extr["escort"] not in spec_extr["objects"]:
            return f"escort_mismatch: '{spec_extr['escort']}' is not listed in objects"

        if spec_extr["capacity"] != spec_orig["capacity"]:
            return f"capacity_mismatch: expected {spec_orig['capacity']}, got {spec_extr['capacity']}"

        G_orig, err_orig = _build_diagnose_graph(spec_orig)
        if err_orig:
            return err_orig

        G_extr, err_extr = _build_diagnose_graph(spec_extr)
        if err_extr:
            return err_extr

        n_orig, n_extr = G_orig.number_of_nodes(), G_extr.number_of_nodes()
        if n_orig != n_extr:
            return f"node_count_mismatch: expected {n_orig} non-escort objects, found {n_extr}"

        e_orig, e_extr = G_orig.number_of_edges(), G_extr.number_of_edges()
        if e_orig != e_extr:
            return f"edge_count_mismatch: expected {e_orig} predation relationships, found {e_extr}"

        matcher = GraphMatcher(G_orig, G_extr)
        if not matcher.is_isomorphic():
            return "graph_not_isomorphic: predatory relationships do not match the target graph structure"

        escort_orig = spec_orig["escort"]
        escort_extr = spec_extr["escort"]
        matched_any_start = False

        for phi in matcher.isomorphisms_iter():
            def _map(name, _phi=phi):
                return escort_extr if name == escort_orig else _phi[name]

            try:
                mapped_start = {_map(k): v for k, v in spec_orig["start"].items()}
                mapped_goal  = {_map(k): v for k, v in spec_orig["goal"].items()}
            except KeyError:
                continue

            if mapped_start == spec_extr["start"]:
                matched_any_start = True
                if mapped_goal == spec_extr["goal"]:
                    return "role_mapping_anomaly"

        return "goal_mismatch" if matched_any_start else "start_mismatch"

    def constraint_leak_patterns(self) -> list[tuple[str, str]]:
        """Patterns for explicit constraint language that breaks pair_exclusion's narrative encoding."""
        return [
            (r"\bcannot\b",          "cannot"),
            (r"\bmust not\b",        "must not"),
            (r"\bforbidden\b",       "forbidden"),
            (r"\bmust never\b",      "must never"),
            (r"capacity\s*:",        "capacity:"),
            (r"\btherefore\b",       "therefore"),
            (r"\bit follows that\b", "it follows that"),
        ]
