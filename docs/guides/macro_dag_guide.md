# MacroDAG Usage Guide

How to wire multiple theory units into a pipeline, run it, and calibrate upstream generators using the backward sweep. Uses the `T1.2 -> T2.2a` (pair\_exclusion -> critical\_path\_scheduling) chain as an introductory walkthrough, and covers all 8 Core Suite theories (`T1.1`, `T1.2`, `T1.2b`, `T2.1`, `T2.2a`, `T2.2b`, `T3.1`, `T3.2`) and all 22 skeletons / 44 certified twin files across 9 topology motifs (10 training motifs including `negative_scale`) in `generated/macro_dag/`.

See `theories/interlock_registry.py` and `theories/dimensions.py` for the topology contracts, `InjectContract`, dimensional typing, and `ThresholdProtocol`. For the architectural rationale behind these invariants, see [Design Rationale](../design_rationale.md).

---

## What the MacroDAG is

`MacroDAG` (`theories/macro_dag.py`) is a directed acyclic graph of certified CSP units. Each node is a theory solver instance; each edge is an inject contract - the certified output of an upstream unit is either transformed by a linear function and placed into a downstream scalar slot, or projected as an active `ENTITY_SET` induced subgraph onto a downstream entity/object port before the downstream solver runs.

The four public methods cover the full lifecycle:

| Method | What it does |
|---|---|
| `MacroDAG.from_edge_list(edges, unit_specs)` | Validates structure and topology; builds the graph |
| `.run()` | Solves all units in topological order, threading scalar and induced-subgraph inject values |
| `.backward_bounds(include_intermediates=False, sink_slack=None)` | Reverse sweep: computes inclusive `(lo, hi)` required bounds per source unit across fan-out / mixed-sign edges, applying optional `sink_slack` before edge inversion |
| `.backward_targets(include_intermediates=False, sink_slack=None)` | Reverse sweep: computes the scalar point target each source unit must produce (lower bound of `.backward_bounds()`, or upper bound when only `hi` exists) |

---

## Slug format

Every node and port is identified by a **slug**:

```
u{id}:T{axis}.{level}{variant?}.{port?}
```

Examples:

| Slug | Meaning |
|---|---|
| `u1:T1.2` | Unit 1, theory T1.2 (pair\_exclusion), no port |
| `u1:T1.2.Min_solution_steps` | Out-port `Min_solution_steps` of unit 1 |
| `u2:T2.2a.deadline` | In-port `deadline` of unit 2 (T2.2a variant) |
| `u3:T2.2b.Antichain_size` | Out-port `Antichain_size` of unit 3 (T2.2b variant) |

Port direction is encoded by case: **out-ports start with uppercase** (`Min_solution_steps`, `Order`, `Antichain_size`); **in-ports are lowercase** (`deadline`, `capacity`, `workers`).

Unit IDs used in `unit_specs` keys must match the unit-ID portion of the slugs in the edge list (everything up to and including the level/variant - e.g. `"u1:T1.2"`, `"u2:T2.2a"`).

`validate_inline_edge_list()` (`theories/interlock.py`) parses slugs with:

```python
SLUG_REGEX = re.compile(
    r"^u(?P<id>\d+):"
    r"T(?P<axis>\d+)"
    r"(?:_(?P<axis_name>[a-z]{3,6}))?\."
    r"(?P<level>\d+)"
    r"(?P<variant>[a-z])?"
    r"(?:\.(?P<port>[A-Za-z0-9_]+))?$"
)
```

Because none of the capture groups allow `.`, `slug.split(".")` is guaranteed unambiguous: `parts[0] + "." + parts[1]` is always the unit ID and optional `parts[2]` is always the port name.

---

## Step 1 - Write unit specs

Each unit spec is a plain dict following the theory's spec schema. **Omit any field that will be injected at runtime.** `from_edge_list()` does not validate specs - they are stored as-is and only passed to `solve()` after injection has already added the missing field.

```python
# u1: pair_exclusion (Wolf-Goat-Cabbage, WGC) - provides Min_solution_steps; capacity is a local parameter here
wgc_spec = {
    "theory": "pair_exclusion",
    "objects": ["F", "W", "G", "C"],
    "escort": "F",
    "start": {"F": "L", "W": "L", "G": "L", "C": "L"},
    "goal":  {"F": "R", "W": "R", "G": "R", "C": "R"},
    "predation": [["W", "G"], ["G", "C"]],
    "capacity": 1,
}

# u2: critical_path_scheduling - "deadline" intentionally absent; will be injected
cps_spec = {
    "theory": "critical_path_scheduling",
    "entities": ["a", "b", "c", "d", "e", "f", "g"],
    "dependencies": [
        ["a", "b"], ["b", "c"], ["c", "d"], ["d", "e"], ["e", "f"], ["f", "g"]
    ],
    "durations": {"a": 1, "b": 1, "c": 1, "d": 1, "e": 1, "f": 1, "g": 1},
}
```

---

## Step 2 - Write the edge list

Each edge is a dict with `"from"` and `"to"` slug strings. Optional numeric fields control the linear transform applied to the upstream value before injection:

| Field | Default | Meaning |
|---|---|---|
| `"from"` | required | Source port slug (unit + out-port) |
| `"to"` | required | Target port slug (unit + in-port) |
| `"scale"` | `1` | Multiplier: injected = scale × upstream + offset |
| `"offset"` | `0` | Additive shift |
| `"causal_primitive"` | `""` | Stage 2 lookup key (leave empty until prose layer is built) |
| `"from_record_key"` | `""` | Explicit override for the key read from upstream `formal_record`. **Normally omitted** - `MacroDAG.run()` auto-resolves it from `INTERLOCK_REGISTRY["ports_out"][port]["formal_record_key"]` when the port declares one (e.g. `T2.1.Longest_path_hops`, `T2.2a.Critical_path_length`). Provide it only for out-of-registry or experimental edges. |

`scale=0` is rejected at parse time — it severs causal dependency (injected value becomes `offset` regardless of upstream output). `scale<0` is permitted on scalar edges for upper-bound primitives such as `BUDGET_CONSUMPTION` (shared budget depletion); `backward_bounds()` / `backward_targets()` handle the polarity inversion automatically via `_resolve_unit_bounds`.

**`ENTITY_SET` / `ORDERED_SEQUENCE -> ENTITY_SET` edges:** When the destination port has dimension `ENTITY_SET` (`T1.2.objects`, `T2.1.entities`, `T2.2a.entities`, `T2.2b.entities`), `scale=1` and `offset=0` are required (`ScaleConstraintError` otherwise). Rather than injecting a scalar bound, `inject()` performs pure induced-subgraph projection over the upstream non-empty `list[str]` subset `S`: filtering `entities`/`objects` to `S`, filtering binary relations (`dependencies`, `edges`, `conflicts`, `predation`) to pairs with both endpoints in `S`, projecting entity maps (`durations`, `weights`, `start`, `goal`) onto `S`, and preserving `escort` on `T1.2`. Unknown entity IDs or empty subsets raise `ValueError`.

```python
edges = [
    {"from": "u1:T1.2.Min_solution_steps", "to": "u2:T2.2a.deadline", "scale": 1, "offset": 0},
]
```

---

## Step 3 - Build the DAG

```python
from theories.macro_dag import MacroDAG

unit_specs = {
    "u1:T1.2": wgc_spec,
    "u2:T2.2a": cps_spec,
}

dag = MacroDAG.from_edge_list(edges, unit_specs)
```

`from_edge_list()` runs these checks in order before returning:

1. **Edge-list structural validation** (`validate_inline_edge_list()`): `scale` / `offset` integer checks (rejecting `bool` and `scale == 0`), slug syntax, type consistency, port casing, mnemonic-axis consistency, registry membership, port existence (Check 5b -> `UnregisteredPortError`), dimension compatibility, unit `ENTITY_SET` transform (`scale=1, offset=0`), and unique destination ports. Two edges cannot both set `u3:T1.2b.budget`, even with different sources or scales. Bind distinct inputs instead. Both `synthesize-dag --json` and `verify --json` report a duplicate as `INVALID_ARGS`.
2. **Unit completeness**: every unit ID in the edge list must appear in `unit_specs`.
3. **Registry membership**: every bare type (e.g. `T1.2`, `T2.2a`) must be in `INTERLOCK_REGISTRY`.
4. **Acyclicity**: raises `MacroDAGValidationError` (topology) if the unit graph has a directed cycle.

---

## Step 4 - Run forward

```python
records = dag.run()
```

`run()` executes all units in topological order. For each unit it:

1. Copies the unit spec.
2. Applies each incoming inject edge - translates the upstream `formal_record` value through the linear transform and writes it into the spec copy.
3. Calls `theory_cls().solve(spec_copy)`.
4. Stores the resulting `formal_record`.

Returns `{unit_id: formal_record}` for every unit.

```python
records["u1:T1.2"]["L_min"]              # 7
records["u1:T1.2"]["sat_certificate"]    # "SAT"
records["u2:T2.2a"]["critical_path_length"]  # 7
records["u2:T2.2a"]["sat"]               # True (7 <= 7)
```

Verified output (Wolf-Goat-Cabbage (WGC) 4-object, 7-step linear chain, capacity=1):

```
u1  L_min                = 7
u1  sat_certificate      = SAT
u2  critical_path_length = 7
u2  sat                  = True
```

### Checking SAT/UNSAT in formal records

Different theories use different keys:

| Theory | SAT key | UNSAT key |
|---|---|---|
| `bipartite_vertex_cover` (T1.1) | `sat_certificate == "SAT"`, `Vertex_cover is not None` | `unsat_certificate` populated, `Vertex_cover is None` |
| `pair_exclusion` (T1.2) | `sat_certificate == "SAT"` | `unsat_certificate == "UNSAT"`, `L_min is None` |
| `weighted_exclusion` (T1.2b) | `sat_certificate == "SAT"`, `Cut_weight is not None` | `unsat_certificate` populated, `Cut_weight is None` |
| `step_precedence` (T2.1) | `is_dag is True` | `is_dag is False`, `unsat_certificate` populated |
| `critical_path_scheduling` (T2.2a) | `sat is True` | `sat is False`, `unsat_certificate` populated |
| `parallel_workflow_cover` (T2.2b) | `sat_certificate is not None` | `unsat_certificate` populated, `unsat_reason` populated |
| `binary_clause_logic` (T3.1) | `sat_certificate is not None`, `Model is not None` | `unsat_certificate` populated, `Model is None`, `contradiction_var` populated |
| `temporal_clause_logic` (T3.2) | `sat_certificate is not None`, `Model is not None` | `unsat_certificate` populated, `Model is None`, `contradiction_var`/`contradiction_step` populated |

### Graph-intrinsic vs. `None`-sentinel UNSAT out-ports

`MacroDAG.run()` halts with `UpstreamUnsatError` **only** when an injected upstream port resolves to `None`:

- **`None`-sentinel (UNSAT-gated) ports:** `T1.2.Min_solution_steps` (`L_min=None`), `T1.2b.Cut_weight` (`None` on UNSAT), `T1.1.Vertex_cover` (`None`), `T2.2b.Order` (`None`), `T3.1` / `T3.2` `Model` (`None`). Edges reading these ports raise `UpstreamUnsatError` when the upstream unit fails.
- **Graph-intrinsic ports:** `T1.1.Vertex_cover_size` (`tau`) and acyclic `T2.2b.Antichain_size` / `Antichain_members` remain well-defined even when the unit fails its own scalar bound, so `MacroDAG.run()` continues executing downstream units without raising `UpstreamUnsatError`.

### Runtime `inject()` validation checks

`inject()` (`theories/interlock.py`) is pure (non-mutating) and checks inputs fail-fast before applying `scale * value + offset` (there is no separate `TypeMismatchError`):

- `contract.scale` / `contract.offset` must be `int` and not `bool` (`ScaleConstraintError`).
- `contract.from_record_key` must be non-empty (`ValueError`; `MacroDAG.run()` populates it from `INTERLOCK_REGISTRY`).
- `from_key` must exist in `source_record` (`KeyError`) and not be `None` (`UpstreamUnsatError`).
- Scalar values must be finite `int` or `float` and not `bool` (rejecting `NaN` / `inf` with `ValueError`).
- `ENTITY_SET` targets require `scale == 1, offset == 0` (`ScaleConstraintError`) and a non-empty `list[str]` of declared entity IDs (`ValueError`).

---

## Step 5 - Backward targets (generator calibration)

Before generating u1's puzzle spec, query what value `Min_solution_steps` must produce for the pipeline to be SAT end-to-end:

```python
targets = dag.backward_targets()
# {"u1:T1.2": 7}
```

Verified output:

```
backward_targets = {'u1:T1.2': 7}
```

Pass `target_L_min=targets["u1:T1.2"]` to u1's backward synthesizer for the SAT twin. For the UNSAT twin, use `targets["u1:T1.2"] - 2` (not `-1`) - T1.2 `L_min` is always odd, so subtracting 1 would land on an even value that is infeasible. See T1.2 parity note in the CLI section below.

`backward_targets()` returns point targets **only for source units** (in-degree=0) unless `include_intermediates=True` is passed, corresponding to `lo` from `backward_bounds()` (falling back to `hi` on negative-scale-only fan-out). Intermediate relays are computed internally and returned only if `include_intermediates=True`.

### `ThresholdProtocol` per-theory contract

All 5 scalar-bounded theories (`has_scalar_bound() == True`) implement `target_threshold(in_port)` (`theories/base.py`; tested in `tests/orchestration/test_threshold_protocol.py`):

| Slug | Theory | Accepted `in_port` | Returned threshold (type) |
|---|---|---|---|
| `T1.1` | `bipartite_vertex_cover` | `"k"` | `tau` (`int`) |
| `T1.2` | `pair_exclusion` | `"capacity"` | `tau` (`int`) |
| `T1.2b` | `weighted_exclusion` | `"budget"` | `cut_weight` (`float`) |
| `T2.2a` | `critical_path_scheduling` | `"deadline"` | `critical_path_length` (`int`) |
| `T2.2b` | `parallel_workflow_cover` | `"workers"` | `antichain_size` (`int`) |

- Structural theories (`T2.1`, `T3.1`, `T3.2`) and any other `in_port` raise `NotImplementedError`.
- Calling `target_threshold()` before `solve()` raises `ValueError`.
- Metric UNSAT (bound below threshold) still populates the structural threshold. Structural failure (e.g., cyclic `T2.2a` / `T2.2b` or non-bipartite error) clears any prior cached value so a reused solver instance raises `ValueError`.

### Controlled sink slack (`sink_slack`) and validation guards

Both `backward_bounds(..., sink_slack=None)` and `backward_targets(..., sink_slack=None)` accept an optional `sink_slack: dict[str, int] | None` mapping terminal sink unit IDs to non-negative integer SAT slack. For each scalar incoming edge at sink $v$ with threshold `k_star`, the sweep forms `k_eff = k_star + sink_slack.get(v, 0)` **before** calling `_solve_for_x(k_eff, scale, offset)`. Because `k_eff` is shifted at the sink port before inversion, positive `scale > 0` edges produce tight integer ceiling lower bounds (`(k_eff - offset + scale - 1) // scale`) and negative `scale < 0` (`BUDGET_CONSUMPTION`) edges produce tight integer floor upper bounds (`(k_eff - offset) // scale`).

`_validate_sink_slack()` and `_check_non_passive_t12_intermediates()` enforce three validation groups:
- Rejects non-dict `sink_slack`, `bool` or negative integer values, unknown unit IDs, and non-sink units (`out_degree != 0`).
- Rejects `sink_slack[v] > 0` on structural sinks (`has_scalar_bound() == False`) or sinks without a scalar incoming edge.
- Rejects `sink_slack[v] > 0` downstream of any scalar-emitting `T1.2` (`pair_exclusion`) intermediate (`_check_non_passive_t12_intermediates`), whose `L_min` depends functionally on capacity.

### Mixed-sign fan-out & interval bounds (`backward_bounds()`)

When a unit fans out to multiple downstream consumers with both `scale > 0` and `scale < 0` edges (for example, `T3.1 -> {T1.1, T2.2b}` with `+1 / 0` and `-1 / 5`), each outgoing branch constrains the source output from below or above. `backward_bounds()` aggregates per-unit `(lo, hi)` intervals cleanly regardless of edge order (`lo = max(lower_bounds)`, `hi = min(upper_bounds)`), raising `ValueError` if constraints produce an empty interval (`lo > hi`). Edges targeting `Dimension.ENTITY_SET` are skipped during numeric backward propagation so scalar threshold back-calibration propagates strictly along scalar edges.

### Scale/offset in the backward sweep

The backward sweep inverts the edge transform using integer ceiling division for `scale > 0` (and floor division for `scale < 0`):

```
x_star = (k_eff - offset + scale - 1) // scale   # scale > 0
x_star = (k_eff - offset) // scale               # scale < 0
```

For `scale=2, offset=1` with a 7-step critical path (`k_star=7`, `sink_slack=0`):

```python
x_star = (7 - 1 + 2 - 1) // 2  # = 3
targets  # {"u1:T1.2": 3}
```

u1 must produce `Min_solution_steps >= 3` for `2 * Min_solution_steps + 1 >= 7` to hold.

### Formal Verification (Lean 4)

The integer affine calibration and single-UNSAT-core (TC4 [`single-unsat-core`]) isolation logic are machine-checked in a companion Lean 4 / Mathlib `v4.36.0` proof (`MacroDAGCalibration.lean`, `914` lines, `0 sorry`, `0 native_decide`, standard axioms `[propext, Classical.choice, Quot.sound]`, maintained separately as external formal-proof work):

- **Exact integer inversion (`_solve_for_x`, `_solve_unsat_x`):** `solveForX_pos_iff`, `solveForX_neg_iff`, `solveForX_eq_fdiv`, `solveUnsatX_pos_iff`, `solveUnsatX_neg_iff`, and `solveUnsatXPy_eq_solveUnsatX` prove exact ceiling/floor equivalence with Python's `//` and single-step UNSAT adjustment.
- **Mixed-sign fan-out interval calibration & sibling guard (`_resolve_unit_bounds`, `_compute_backward_bounds`, `_compute_unsat_source_target`, `_verify_fanout_sibling_safety`):** `exists_sat_fanout_iff`, `exists_unsat_fanout_iff`, `BoundInterval.resolveWitness_mem`, `pickUnsatWitness_sound`, `pickUnsatWitness_complete`, `waveS3Guard_sound`, and `waveS3Guard_complete_same_sign` certify interval existence, completeness, and sibling-margin preservation.
- **Multi-hop upstream inversion & passive-relay TC4 [`single-unsat-core`] isolation (`_solve_upstream_x`):** `solveUpstreamX_iff`, `solveChainUnsat_iff`, `PassiveRelayFanout.nonChild_invariant`, `PassiveRelayFanout.child_monotone`, and `PassiveRelayFanout.tc4_single_unsat_unit` prove multi-hop signed chain soundness and single-UNSAT-unit preservation.
- **`pair_exclusion` odd-parity alignment (`_align_pair_exclusion_sat_target`, `_compute_unsat_source_target`):** `exists_oddValid_inInterval_iff`, `pickOddValidWitness_sound`, `alignSatTarget_sound`, `pairExclusion_unsat_step_ge_five`, and `alignUnsatTarget_sound` certify `x >= 3` odd parity for both SAT and UNSAT shifts.

---

## Error types

| Exception | Where raised | Cause |
|---|---|---|
| `theories.interlock.MacroDAGValidationError` (base) | `from_edge_list()` | Malformed slug, type inconsistency, port casing |
| `ConflictingTypeError` | `from_edge_list()` | Same unit ID declared with two theory types |
| `PortDirectionError` | `from_edge_list()` | Out-port starts lowercase, or in-port starts uppercase |
| `MnemonicAxisMismatchError` | `from_edge_list()` | Mnemonic tag contradicts axis index (e.g. `T1_prec`) |
| `UnregisteredTheoryError` | `from_edge_list()` | Bare type not in `INTERLOCK_REGISTRY` |
| `UnregisteredPortError` | `from_edge_list()` | Out-port or in-port not declared in `INTERLOCK_REGISTRY[bare_type]` |
| `DuplicateInputPortError` | `from_edge_list()` / skeleton validation | Two edges bind the same input of a single unit |
| `DimensionMismatchError` | `from_edge_list()` | Port pair not in `DIMENSION_COMPATIBILITY` (e.g. `MULTIPLICITY -> TEMPORAL_BUDGET`) |
| `ScaleConstraintError` | `from_edge_list()` / `inject()` | `scale=0`, non-int/`bool` `scale` or `offset`, or non-identity `(scale, offset)` on an `ENTITY_SET` target (`scale<0` is permitted on scalar edges for upper-bound primitives) |
| `theories.macro_dag.MacroDAGValidationError` | `from_edge_list()` | Missing `unit_specs` entry, unregistered unit type, or directed cycle in unit graph |
| `UpstreamUnsatError` | `run()` / `inject()` | Upstream unit was UNSAT (`formal_record[port] is None`) |

> [!NOTE]
> **Dual `MacroDAGValidationError` inheritance roots:** `theories.interlock.MacroDAGValidationError` subclasses `ValueError` (parse-time edge-list structural errors), whereas `theories.macro_dag.MacroDAGValidationError` subclasses `Exception` directly (topology/completeness errors). Catch both classes explicitly when handling all `from_edge_list()` validation failures.

`DimensionMismatchError` is a common one to hit when wiring new chains. Check `DIMENSION_COMPATIBILITY` in `theories/dimensions.py` for the permitted bindings.

---

## Upstream-induced UNSAT - upstream SAT forces downstream UNSAT

When u1 is SAT but its certified output is too tight for u2, `run()` completes normally - `UpstreamUnsatError` is not raised. The UNSAT evidence is local to u2's `formal_record`:

```python
# u1 (WGC): SAT, L_min=7
# u2: 10-step chain, critical_path_length=10; injected deadline=7 < 10 -> UNSAT
records = dag.run()
records["u1:T1.2"]["L_min"]           # 7    (SAT)
records["u2:T2.2a"]["sat"]            # False (UNSAT)
records["u2:T2.2a"]["unsat_certificate"]["type"]  # "deadline_exceeded"
```

Verified output:

```
u1  L_min                = 7   (injected as deadline)
u2  critical_path_length = 10  (> injected deadline)
u2  sat                  = False
u2  unsat_certificate    = {'type': 'deadline_exceeded', 'critical_path': ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j'],
                             'critical_path_duration': 10,
                             'proof': 'critical path duration 10 exceeds deadline 7 -- no schedule can complete on time'}
```

This is distinct from a unit-local upstream UNSAT, where `inject()` raises `UpstreamUnsatError` because the upstream port value is `None`.

---

## Multi-unit chain example (3 units)

```python
from theories.macro_dag import MacroDAG

# u1: T2.2b (parallel_workflow_cover) - chain A->B->C, antichain_size=1
u1_spec = {
    "theory": "parallel_workflow_cover",
    "entities": ["a", "b", "c"],
    "dependencies": [["a", "b"], ["b", "c"]],
    "workers": 99,
}

# u2: T2.2b - workers injected from u1's Antichain_size
u2_spec = {
    "theory": "parallel_workflow_cover",
    "entities": ["x", "y", "z"],
    "dependencies": [["x", "y"], ["y", "z"]],
    # "workers" omitted - injected at runtime
}

# u3: T1.2 (pair_exclusion) - capacity injected from u2's Antichain_size
u3_spec = {
    "theory": "pair_exclusion",
    "objects": ["F", "W", "G", "C"],
    "escort": "F",
    "start": {"F": "L", "W": "L", "G": "L", "C": "L"},
    "goal":  {"F": "R", "W": "R", "G": "R", "C": "R"},
    "predation": [["W", "G"], ["G", "C"]],
    # "capacity" omitted - injected at runtime
}

edges = [
    {"from": "u1:T2.2b.Antichain_size", "to": "u2:T2.2b.workers",  "scale": 1, "offset": 0},
    {"from": "u2:T2.2b.Antichain_size", "to": "u3:T1.2.capacity",  "scale": 1, "offset": 0},
]
unit_specs = {"u1:T2.2b": u1_spec, "u2:T2.2b": u2_spec, "u3:T1.2": u3_spec}

dag = MacroDAG.from_edge_list(edges, unit_specs)
records = dag.run()

records["u1:T2.2b"]["Antichain_size"]        # 1
records["u2:T2.2b"]["Antichain_size"]        # 1 (workers=1 injected, still antichain_size=1)
records["u3:T1.2"]["L_min"]                  # 7 (WGC with capacity=1)

targets = dag.backward_targets()
# {"u1:T2.2b": 1}  - u1 must produce Antichain_size >= 1
```

Verified output:

```
u1  Antichain_size = 1  (workers=99, chain a-b-c is totally ordered, antichain size 1)
u2  Antichain_size = 1  (workers=1 injected, chain x-y-z, antichain size 1)
u3  L_min          = 7  (capacity=1 injected, WGC 4-object)
u3  sat_certificate= SAT
backward_targets   = {'u1:T2.2b': 1}
```

---

## Registered theories and their ports

Current `INTERLOCK_REGISTRY` entries (`theories/interlock_registry.py`):

| Key | Theory | Synthesis role | Out-ports | In-ports |
|---|---|---|---|---|
| `T1.1` | `bipartite_vertex_cover` | Source, intermediate, sink, or fixed unit (`_FIXED_SPEC_THEORIES`) | `Vertex_cover_size` (CARDINALITY) - `formal_record_key: "tau"`, `Vertex_cover` (ENTITY\_SET), `Max_matching` (dim=None) | `k` (SPATIAL\_CAPACITY), `vertices` (dim=None), `edges` (dim=None) |
| `T1.2` | `pair_exclusion` | Source, synthesized sink, fixed intermediate (`fixed_spec` only under `slack=0`), or fixed sink (`_FIXED_SPEC_THEORIES`) | `Min_solution_steps` (STEP\_COUNT) - `formal_record_key: "L_min"`, `Shortest_path_count` (MULTIPLICITY) - `formal_record_key: "N_paths"` | `capacity` (SPATIAL\_CAPACITY), `objects` (ENTITY\_SET), `start` (STATE\_ASSIGNMENT), `goal` (STATE\_ASSIGNMENT), `escort` (dim=None), `predation` (dim=None) |
| `T1.2b` | `weighted_exclusion` | Source, sink, or fixed source/sink (`_FIXED_SPEC_THEORIES`; non-passive intermediate forbidden) | `Cut_weight` (CARDINALITY — `float`, `None` on UNSAT) | `budget` (SPATIAL\_CAPACITY — `float`), `entities` (dim=None), `conflicts` (dim=None), `weights` (dim=None) |
| `T2.1` | `step_precedence` | Source, intermediate relay, sink, or fixed unit (`_FIXED_SPEC_THEORIES`) | `Order` (ORDERED\_SEQUENCE), `Ordering_count` (MULTIPLICITY) - `formal_record_key: "N_ord"`, `Longest_path_hops` (STEP\_COUNT) - `formal_record_key: "longest_path_hops"` | `entities` (ENTITY\_SET), `dependencies` (dim=None) |
| `T2.2a` | `critical_path_scheduling` | Source, intermediate relay, sink, or fixed unit (`_FIXED_SPEC_THEORIES`) | `Critical_path_length` (TEMPORAL\_BUDGET) - `formal_record_key: "critical_path_length"`, `Critical_path` (ORDERED\_SEQUENCE) - `formal_record_key: "critical_path"`, `Order` (ORDERED\_SEQUENCE) | `deadline` (TEMPORAL\_BUDGET), `entities` (ENTITY\_SET), `dependencies` (dim=None), `durations` (dim=None) |
| `T2.2b` | `parallel_workflow_cover` | Source, intermediate, sink, or fixed unit (`_FIXED_SPEC_THEORIES`) | `Antichain_size` (CARDINALITY), `Antichain_members` (ENTITY\_SET), `Order` (ORDERED\_SEQUENCE), `Chain_cover` (dim=None) | `workers` (SPATIAL\_CAPACITY), `entities` (ENTITY\_SET), `dependencies` (dim=None) |
| `T3.1` | `binary_clause_logic` | Source (`target_true_count` backward-calibrated), standalone sink, or fixed unit (`_FIXED_SPEC_THEORIES`) | `True_count` (CARDINALITY) - `formal_record_key: "true_count"`, `Model` (dim=None) | `propositions` (dim=None), `clauses` (dim=None) |
| `T3.2` | `temporal_clause_logic` | Source (`target_true_count` backward-calibrated), standalone sink, or fixed unit (`_FIXED_SPEC_THEORIES`) | `True_count` (CARDINALITY) - `formal_record_key: "true_count"`, `Model` (dim=None) | `propositions` (dim=None), `clauses` (dim=None), `horizon` (dim=None) |

Ports annotated with `formal_record_key` store their value under that key in `formal_record`, not under the port name. `MacroDAG.run()` resolves the key automatically - callers do not need to set `"from_record_key"` on edges using these ports.

**Why `T1.2b.Cut_weight` omits `formal_record_key`:** `weighted_exclusion` stores lowercase `"cut_weight"` as a non-null `float` even on UNSAT (for diagnostics and duality certificates), whereas uppercase `"Cut_weight"` is set to `None` on UNSAT. Omitting `formal_record_key` in `INTERLOCK_REGISTRY` makes `MacroDAG.run()` read `"Cut_weight"` so upstream UNSAT still triggers `UpstreamUnsatError`.

Ports with `dim=None` (structured or domain-specific ports: `vertices`, `edges`, `entities` on T1.2b, `conflicts`, `weights`, `horizon`, `dependencies`, `durations`, `escort`, `predation`, `Chain_cover`, `Max_matching`, `propositions`, `clauses`, `Model`) are not scalar inject candidates and are skipped by the dimension check.

Permitted cross-dimensional bindings (from `DIMENSION_COMPATIBILITY`):

| From dimension | To dimension | Example edge |
|---|---|---|
| `STEP_COUNT` | `TEMPORAL_BUDGET` | `T1.2.Min_solution_steps -> T2.2a.deadline` |
| `CARDINALITY` | `SPATIAL_CAPACITY` | `T2.2b.Antichain_size -> T1.2.capacity` |
| `ORDERED_SEQUENCE` | `ENTITY_SET` | `T2.2a.Critical_path -> T2.2b.entities` |
| `ENTITY_SET` | `ENTITY_SET` | `T1.1.Vertex_cover -> T2.2a.entities` |

Same-dimension identity bindings are always permitted. `MULTIPLICITY` as a source is blocked - no downstream role is defined.

---

## MacroDAG spec file format

Certified MacroDAG specs live in `generated/macro_dag/`. Every puzzle is a **twin pair**: a SAT file and an UNSAT file, each carrying a pointer to the other.

```json
{
  "format": "macro_dag",
  "sat": true,
  "twin_path": "linear_min_t12_t22a_unsat.json",
  "edges": [
    {"from": "u1:T1.2.Min_solution_steps", "to": "u2:T2.2a.deadline",
     "scale": 1, "offset": 0, "causal_primitive": "TIME_CONSUMPTION"}
  ],
  "unit_specs": {
    "u1:T1.2": {"theory": "pair_exclusion", "objects": [...], ...},
    "u2:T2.2a": {"theory": "critical_path_scheduling", "entities": [...], "deadline": 7, ...}
  },
  "formal_records": {
    "u1:T1.2": {"tau": 2, "L_min": 7, "N_paths": 2, "sat_certificate": "SAT"},
    "u2:T2.2a": {"sat": true, "critical_path_length": 7, "critical_path": [...], ...}
  }
}
```

Key rules:

- `"format": "macro_dag"` is the dispatch key. `verify` and `certify-prose-dag` both read this field. Single-theory specs use `"theory"` instead; MacroDAG specs do not have a top-level `"theory"` field.
- `"sat"` is a top-level bool, not nested inside `formal_records`.
- `"twin_path"` is a bare filename, resolved relative to the spec file's parent directory (not CWD).
- `"unit_specs"` stores the fully materialised specs - including any scalar fields or projected entity subsets injected at synthesis time (e.g. `deadline`, projected `entities`). The stored specs must agree with what `dag.run()` would produce.
- `"formal_records"` stores the certified outputs from `dag.run()`. The verifier re-runs `dag.run()` and compares key-for-key.
- `"supergraph_unit_specs"` (optional, present on `ENTITY_SET` twins) stores the pre-projection downstream supergraph specs so `prose/macro_dag_render.py` renders byte-identical `latent` downstream phases between SAT and UNSAT twins (even when different active subsets are induced upstream).
- `"curriculum_metadata"` (optional, omitted in default `benchmark` mode) is written only in `--mode training` as `{"mode": "training", "sink_slack": ..., "sink_deficit": ...}` so Benchmark/Eval files remain byte-identical.

The UNSAT twin is structurally identical but has `"sat": false` and a `unit_specs`/`formal_records` where the terminal sink is UNSAT. For T1.2 -> T2.2a in benchmark mode, the UNSAT twin has `deadline = L_min - 2` (see T1.2 parity below).

Naming convention: `{motif}_{unit_chain}_{sat|unsat}.json`, e.g. `linear_min_t12_t22a_sat.json`.

## Post-execution audit: CertifiedMacroDAGSpec

`CertifiedMacroDAGSpec` (`theories/macro_dag_certified.py`) validates a MacroDAG spec file from disk without re-running the pipeline (including optional `curriculum_metadata: dict[str, Any] | None = None`), and exports `schemas/macro_dag/certified_puzzle_spec.json` via `python -m theories.macro_dag_certified --write`. Use it to assert that a stored file is internally consistent before passing it downstream.

```python
import json
from pathlib import Path
from theories.macro_dag_certified import CertifiedMacroDAGSpec

raw = json.loads(Path("generated/macro_dag/linear_min_t12_t22a_sat.json").read_text())
CertifiedMacroDAGSpec.model_validate(raw)  # raises ValidationError on any violation
```

Three validation passes run in order:

**Pass 1 - Theory record dispatch.** For each unit in `formal_records`, validates the record against its theory's certified model:

- `critical_path_scheduling` (`_MERGED_MODELS`): merges `unit_specs[id] | formal_records[id]` and validates against `CertifiedCriticalPathSchedulingSpec` (full structural checks including certificate integrity and path correctness).
- `bipartite_vertex_cover`, `binary_clause_logic`, `pair_exclusion`, `step_precedence`, `parallel_workflow_cover`, `temporal_clause_logic`, `weighted_exclusion` (`_RECORD_ONLY_MODELS`): validates `formal_records[id]` alone against the theory's bare `*UnitResult` model matching solver output exactly. These theories do not emit `sat: bool` in their formal_records, so the full certified spec — which requires the enriched document — cannot apply.

**Pass 2 - Port linkage.** For each inject edge, resolves `formal_record_key` in order: per-edge `from_record_key` override > registry `formal_record_key` > port name fallback:

- For `ENTITY_SET` / `ORDERED_SEQUENCE` source ports (`T1.1.Vertex_cover`, `T2.2b.Antichain_members`, `T2.1.Order`, `T2.2a.Critical_path`): asserts the source unit's `formal_record` has a non-empty `list[str]`, and requires `scale == 1, offset == 0` when targeting `Dimension.ENTITY_SET`.
- For `int` or `float` source ports: asserts the source unit's `formal_record` has a non-null integer (`bool` excluded) for `int` ports, or a finite numeric value (`isinstance(value, (int, float))` excluding `bool` and `math.isfinite(value)`) for `float` ports (e.g. `T1.2b.Cut_weight`). This catches stored files where the inject source was UNSAT (null port value in the formal_record).

**Pass 3 - Supergraph projection.** When `ENTITY_SET` edges exist, requires `supergraph_unit_specs` to cover every `ENTITY_SET` target unit and verifies that projecting `supergraph_unit_specs[dst]` via `inject()` reproduces `unit_specs[dst]`; rejects `supergraph_unit_specs` when no `ENTITY_SET` edges are present.

All 44 files across the 22 skeletons in `generated/macro_dag/` pass all three checks (enforced continuously by `tests/meta/test_macro_dag_suite_policy.py`).

---

## Skeleton file format

Skeletons live in `configs/macro_dag/` and declare the DAG topology plus per-unit synthesis parameters without pre-solving anything.

```json
{
  "edges": [
    {"from": "u1:T1.2.Min_solution_steps", "to": "u2:T2.2a.deadline",
     "scale": 1, "offset": 0, "causal_primitive": "TIME_CONSUMPTION"}
  ],
  "units": {
    "u1:T1.2": {
      "synthesizer_params": {"target_tau": 2, "n_objects": 7, "budget": 500}
    },
    "u2:T2.2a": {
      "synthesizer_params": {
        "target_n": 7, "duration_range": [1, 3],
        "target_critical_path_min": 7, "target_critical_path_max": 7,
        "budget": 500
      }
    }
  }
}
```

Rules:

- `"edges"` is the same format as in a spec file. All edges must carry a non-empty `"causal_primitive"` before the prose stage can run.
- `"units"` keys are unit IDs (e.g. `"u1:T1.2"`), not full slugs.
- `"synthesizer_params"` keys match the keyword arguments of each theory's `synthesize()` function.
- **`fixed_spec`/`fixed_spec_unsat` (alternative to `synthesizer_params`):** All 8 Core Suite theories in `_FIXED_SPEC_THEORIES` (`binary_clause_logic`, `bipartite_vertex_cover`, `critical_path_scheduling`, `pair_exclusion`, `parallel_workflow_cover`, `step_precedence`, `temporal_clause_logic`, `weighted_exclusion`) support verbatim fixed-spec authoring as an explicit override. `_validate_skeleton_units()` requires `"fixed_spec_unsat"` whenever `"fixed_spec"` is present for schema uniformity, even for passive intermediate units or converging supergraphs whose UNSAT comes from an upstream diff: during UNSAT twin generation, non-target fixed units and passive intermediates reuse `"fixed_spec"` unchanged so both twins share identical specs outside the designated defect unit (TC4 [`single-unsat-core`]). When `"fixed_spec"` is present, it takes precedence over `"synthesizer_params"`. T3.1 (`binary_clause_logic`) and T3.2 (`temporal_clause_logic`) also support dynamic backward-calibrated source synthesis via `"synthesizer_params"` (`target_true_count` injected from `backward_targets()`).
- **Optional UNSAT control metadata:** Top-level `"unsat_target_unit"` designates the single unit holding the UNSAT defect in multi-sink or branching DAGs (fan-out, parallel chains, n-shape, hourglass) under `TC4 [single-unsat-core]`. Optional `"unsat_pattern"` (`"sink_local"` vs `"upstream_induced"`) selects upstream-induced UNSAT where upstream units remain SAT, the downstream sink spec is unchanged, and upstream outputs violate the sink bound across the bridge.
- **Source units** (in-degree = 0): do not include the target output value (e.g. no `target_L_min`). `synthesize-dag` computes it from `backward_targets()` and injects it. Exception: fixed-spec source units bypass this entirely.
- **Sink units** (out-degree = 0, e.g. T2.2a): must include `target_critical_path_min` and `target_critical_path_max` - they are required by the T2.2a synthesizer and cannot come from backward sweep.

**T1.2 n_objects / parity guidance (for `tau >= 2`):**

| n_objects | cargo | achievable L_min (`tau >= 2`) |
|---|---|---|
| <= 5 | <= 4 | {3} only (for `tau >= 2`; at `tau <= 1`, e.g. WGC `n_objects=4, tau=1`, $L_{\min} = 2n-1 = 7$ or $2n+1 = 9$) |
| 6-7 | 5-6 | {5, 7} |
| 8 | 7 | {7, 9} |
| 9 | 8 | {7, 9, 11} |

For a T2.2a sink targeting `critical_path_length = 7`: use `n_objects=6` or `n_objects=7`. Use an **exact odd** target (`target_critical_path_min = target_critical_path_max = odd`) to eliminate parity retries entirely.

---

## CLI: generating a MacroDAG twin pair

```
python3 -m cspgen synthesize-dag <skeleton_path> [--name NAME] [--seed SEED] \
  [--mode {benchmark,training}] [--slack N] [--deficit N] \
  [--slack-range MIN,MAX] [--deficit-range MIN,MAX] \
  [--output-dir DIR] [--check-nontriviality]
```

Default `--mode benchmark` uses `slack = 0`, `deficit = 1` (odd-aligned to `2` for `T1.2`), writes to `generated/macro_dag/`, and omits `"curriculum_metadata"`. Passing `--mode training` samples or pins positive slack and controlled deficit, validates `_validate_no_non_passive_t12_training()`, isolates outputs to `--output-dir` (or `generated/macro_dag_training/` by default in training mode), and records `"curriculum_metadata"`.

**Synthesis procedure (automated):**

1. Synthesise sink units first (out-degree = 0) using `synthesizer_params` from the skeleton (or load `fixed_spec`), and run `_resolve_entity_set_pre_pass()` so upstream `ENTITY_SET` suppliers determine exact induced subgraphs for any converging node before scalar backward calibration.
2. Build a DAG stub with sink specs pre-loaded; source/intermediate units start as empty placeholders.
3. Call `dag.backward_bounds(sink_slack=...)` / `dag.backward_targets(sink_slack=...)` to compute required bounds for each source unit (supporting mixed-sign fan-out, positive sink slack in training mode, and skipping `ENTITY_SET` edges).
4. Synthesise source units and backward-calibrated intermediate units (`bipartite_vertex_cover`, `parallel_workflow_cover`, `step_precedence`, `critical_path_scheduling`) using `synthesizer_params` merged with the required output target (or load `fixed_spec` directly). **Restrictions on intermediates:** `_validate_no_non_passive_intermediates()` rejects `T1.2b` intermediates and non-`fixed_spec` `T1.2` intermediates, and `_validate_no_non_passive_t12_training()` rejects `T1.2` scalar-emitting intermediates when positive training slack is requested.
5. Assemble full `unit_specs` (capturing `supergraph_unit_specs` on `ENTITY_SET` targets). Call `dag.run()` to certify; when `--check-nontriviality` is active, `_ensure_sink_nontrivial_headroom()` tops up any non-fixed scalar sink whose injected SAT bound hits $U_{\mathrm{triv}}$ and `_verify_dag_nontriviality()` enforces Gate 4 [`nontriviality-cliff`] across all scalar-bounded units.
6. Materialise injected values back into `unit_specs` (so stored specs agree with `dag.run()` output).
7. Build the UNSAT twin respecting `"unsat_target_unit"` and `"unsat_pattern"` (`"sink_local"` vs `"upstream_induced"`), then run `_verify_unsat_core_isolation()` so exactly one unit is UNSAT (TC4 [`single-unsat-core`]). In sink-side UNSAT calibration (`_solve_unsat_x()` and `_solve_upstream_x()`), `k_unsat = k_star - deficit` is applied at the target sink *before* inverting edges with `-1`/`+1` stepping whenever `|scale| > 1` does not drop below `k_star`, tracking inequality direction across multi-hop signed chains (`want_upper`). The source delta and calibration guards depend on the source theory:

- **T1.2 (`pair_exclusion`), `scale > 0`:** enforce odd-parity `L_min >= 3` (`_align_pair_exclusion_sat_target` shifts SAT upward to odd when needed; UNSAT steps down to odd `L_min` so `scale * x + offset <= k_unsat`).
- **T1.2 (`pair_exclusion`), `scale < 0`:** align SAT downward to odd `L_min` and step UNSAT upward to odd `L_min`.
- **T1.2 minimal-edit UNSAT search (TC5 [`minimal-unsat-edit`]):** before falling back to independent synthesis, `_synthesize_unsat_pair_exclusion_source()` runs bounded local edge-edit search (`_minimize_twin_edit`: `max_depth=2`, `edit_budget=1000`, bipartite-preserving via `nx.is_bipartite`, evaluated with `_bfs_solve`, and checked against `trivial_sat_bound` when `check_nontriviality=True`) starting from `G_sat`. The symmetric edge difference is recorded in `formal_records[unit_id]["edit_distance"]` (`PairExclusionUnitResult.edit_distance`) as an informational field, not a hard gate.
- **T2.1 (`step_precedence`), `scale > 0`:** set `target_n = x_unsat + 1` (produces `hops = x_unsat`). T2.1 hop counts have no odd-parity constraint.
- **T2.1 (`step_precedence`), `scale < 0`:** set `target_n = x_unsat + 1` where `x_unsat` steps above `x_star`.
- **T1.1 (`bipartite_vertex_cover`) / T1.2b (`weighted_exclusion`):** solve upstream source for `target_tau = x_unsat` (`target_cut_weight = float(x_unsat)`). Under `"upstream_induced"` with `edge_scale > 0`, anti-shortcut calibration pins the UNSAT source's own feasibility bound to `x_sat` (`spec["k"] = x_sat` for T1.1 or `spec["budget"] = float(x_sat)` for T1.2b, matching the SAT twin rather than `x_star`) so the source stays SAT (`<= x_sat`) while injecting an infeasible bound downstream (TC4 [`single-unsat-core`] isolation). `_verify_fanout_sibling_safety()` further verifies every direct non-target sibling branch $w$ from source $u$ satisfies $y_w^{\mathrm{UNSAT}} \ge k_w^*$ (with full multi-hop isolation confirmed by `_verify_unsat_core_isolation()`). See the companion Lean 4 proof (`MacroDAGCalibration.lean`) for machine-checked proofs of `_solve_unsat_x()`, `_solve_upstream_x()`, `_verify_fanout_sibling_safety()`, TC4 [`single-unsat-core`] passive-relay isolation, and `T1.2` odd-parity alignment.
- **T2.2b (`parallel_workflow_cover`):** set `target_antichain_size = x_unsat`.
- **T3.1 (`binary_clause_logic`) / T3.2 (`temporal_clause_logic`):** when configured with `synthesizer_params`, backward calibration sets `target_true_count = x_star` on SAT (verified against `formal_record["true_count"]` and downstream bounds) and re-synthesizes at `target_true_count = x_unsat` for `upstream_induced` UNSAT (with `min_feasible = 0` for T3.1 and `min_feasible = 1` for T3.2 to preserve non-static temporal flips). Under `sink_local`, the source is copied unchanged; standalone T3.1/T3.2 sinks with `out-degree = 0` generate balanced UNSAT twins via `synthesize_pair(..., balanced_twin=True)` (enforcing clause-count parity, TC1 [`unit-propagation-prefilter`] `prefilter`, `run_gates()`, and cross-step contradiction SCCs on T3.2). When `fixed_spec`/`fixed_spec_unsat` are provided (e.g. `configs/macro_dag/linear_t32_t11.json`), those explicit specs take precedence verbatim.
8. Write both files atomically (SAT file is not written until UNSAT synthesis succeeds).

**Output:** JSON printed to stdout with `{"sat": "<path>", "unsat": "<path>"}`. Output paths also printed to stderr.

```
# Benchmark/Eval mode (default: slack=0, deficit=1)
python3 -m cspgen synthesize-dag configs/macro_dag/linear_min_t12_t22a.json --seed 42

# Teacher/Training mode (non-zero slack + controlled deficit + Gate 4 check -> separate dir)
python3 -m cspgen synthesize-dag configs/macro_dag/linear_min_t12_t22a.json \
  --mode training --slack-range 1,2 --deficit-range 2,4 --output-dir generated/macro_dag_training --check-nontriviality --seed 42

# T2.1 / T3.1 / T3.2 skeletons
python3 -m cspgen synthesize-dag configs/macro_dag/linear_t21_t22a.json --seed 42
python3 -m cspgen synthesize-dag configs/macro_dag/proposition_count_t31_t22b.json
python3 -m cspgen synthesize-dag configs/macro_dag/linear_t32_t11.json
```

**Verify the twin pair:**

```
python3 -m cspgen verify generated/macro_dag/linear_min_t12_t22a_sat.json generated/macro_dag/linear_min_t12_t22a_unsat.json
python3 -m cspgen verify generated/macro_dag_training/linear_min_t12_t22a_sat.json generated/macro_dag_training/linear_min_t12_t22a_unsat.json --check-nontriviality
python3 -m cspgen verify generated/macro_dag/linear_t21_t22a_sat.json generated/macro_dag/linear_t21_t22a_unsat.json
python3 -m cspgen verify generated/macro_dag/proposition_count_t31_t22b_sat.json generated/macro_dag/proposition_count_t31_t22b_unsat.json
python3 -m cspgen verify generated/macro_dag/linear_t32_t11_sat.json generated/macro_dag/linear_t32_t11_unsat.json
```

`verify` dispatches on `"format": "macro_dag"`. It re-runs `dag.run()`, compares `formal_records` (including tie-broken witness normalization via `_check_parallel_workflow_cover_record` and `_check_bipartite_vertex_cover_record`), and checks TC4 [`single-unsat-core`] (UNSAT isolated to terminal sink; non-terminal units must be SAT). Optional `--check-nontriviality` runs Gate 4 [`nontriviality-cliff`] (`scalar_bound < trivial_sat_bound` on SAT units, `scalar_bound >= trivial_unsat_bound` on the UNSAT unit) per unit guarded by `theory.has_scalar_bound()`, and `--allow-unpaired` permits standalone training files without a paired `twin_path`.

---

## CLI: prose certification

```bash
# Preview composed L2 MacroDAG prose without LLM calls (--no-gate; P8 [prose-cert-loop])
python3 -m cspgen certify-prose-dag generated/macro_dag/linear_min_t12_t22a_sat.json --level 2 --no-gate

# Template-First Cascade at L2 across any N-unit MacroDAG SAT spec
PROSE_MODEL=openrouter/google/gemini-2.5-flash \
  python3 -m cspgen certify-prose-dag generated/macro_dag/antichain_cover_t22b_t11_t12_synth_sat.json --level 2

# Offline latent-bridge preview (--bridge-mode latent --no-gate)
python3 -m cspgen certify-prose-dag generated/macro_dag/budget_t12_t22a_sat.json --level 2 --bridge-mode latent --no-gate
```

Runs **Template-First Cascade** (`prose/macro_dag_render.py` + `scripts/macro_dag/certify_prose_dag.py`) for any N-unit MacroDAG SAT spec:

1. Validate the input spec with `CertifiedMacroDAGSpec.model_validate(spec)` and require `sat is True`.
2. Order all units deterministically in topological order (`nx.lexicographical_topological_sort`), supporting all `9` topology motifs (`10` training motifs including `negative_scale`) across 2-to-5+ unit DAGs.
3. Render each unit via `render_deterministic()` (controlled by `--bridge-mode {explicit,latent}`: `explicit` states injected bounds; `latent` withholds injected bounds and uses `supergraph_unit_specs` on `ENTITY_SET` targets so downstream phases stay byte-identical across SAT/UNSAT twins) and compose causal bridge sentences keyed by `causal_primitive` (`TIME_CONSUMPTION`, `BUDGET_CONSUMPTION`, `CAPACITY_ALLOCATION`, `POPULATION_CAPACITY`, `SEQUENTIAL_HANDOFF`, `SUBSET_ACTIVATION`, `CRITICAL_SUBSET`) incorporating exact `scale`/`offset` or active subset projections. Units linked by an `ENTITY_SET` edge share coupled themed entity names via `build_macro_dag_unit_themes()`, while scalar-only units receive strictly disjoint theme slices.
4. Run `prose_checks.check()` with aggregated `constraint_leak_patterns()` across all units; any `CRITICAL` finding short-circuits extraction with zero LLM calls.
5. Call greedy extraction (`temperature=0.0`) using `prose/prompts/macro_dag/extractor.txt` populated with each unit's `extractor_schema()`.
6. Run `equivalence_gate.check()` per unit against the original `unit_specs`.
7. Degrade cleanly down the cascade (`adapt-L3 -> template-L2 -> template-L1 -> template-L0`) without leaking operational faults across phases, and write a `CascadeResult`-compatible certificate to `generated/prose_dag/{name}_cert.json` (or `--output`).

**Certificate format** (`generated/prose_dag/{name}_cert.json`):

```json
{
  "schema_version": "1",
  "format": "macro_dag",
  "spec_path": "...",
  "certified": true,
  "winning_mode": "template",
  "output_level": 2,
  "target_level": 2,
  "target_level_met": true,
  "degraded": false,
  "bridge_mode": "explicit",
  "draft_sha256": "...",
  "unit_order": ["u1:T1.2", "u2:T2.2a"],
  "causal_primitives": ["TIME_CONSUMPTION"],
  "prose": "...",
  "extracted_unit_specs": {"u1:T1.2": {...}, "u2:T2.2a": {...}},
  "cascade_log": [...],
  "generated_at": "..."
}
```

Exits `0` on certified pass at `--target-level`, `2` on degraded certification (unless `--accept-degraded`), and `1` on failure or validation error.

---

## Skeleton catalog

22 skeletons (`configs/macro_dag/*.json`, producing 44 certified twin files in `generated/macro_dag/`) span all 8 Core Suite theories across 9 topology motifs (10 training motifs including `negative_scale`; `12` canonical linear + `5` scalar multi-branch + `5` converging `ENTITY_SET` skeletons):

| Skeleton | Motif | Edge chain | Causal primitive(s) | Scale / offset | Synthesis mode |
|---|---|---|---|---|---|
| `linear_min_t12_t22a` | `linear_2` | `T1.2.Min_solution_steps -> T2.2a.deadline` | `TIME_CONSUMPTION` | +1 / 0 | Calibrated source + sink |
| `budget_t12_t22a` | `linear_2` | `T1.2.Min_solution_steps -> T2.2a.deadline` | `BUDGET_CONSUMPTION` | -1 / 12 | Calibrated source + sink |
| `linear_t21_t22a` | `linear_2` | `T2.1.Longest_path_hops -> T2.2a.deadline` | `TIME_CONSUMPTION` | +1 / 0 | Calibrated source + sink |
| `budget_t21_t22a` | `linear_2` | `T2.1.Longest_path_hops -> T2.2a.deadline` | `BUDGET_CONSUMPTION` | -1 / 12 | Calibrated source + sink |
| `proposition_count_t31_t22b` | `linear_2` | `T3.1.True_count -> T2.2b.workers` | `POPULATION_CAPACITY` | +1 / 0 | Fixed-spec source + sink |
| `budget_t31_t22b` | `linear_2` | `T3.1.True_count -> T2.2b.workers` | `BUDGET_CONSUMPTION` | -1 / 3 | Fixed-spec source + sink |
| `linear_t31_t11` | `linear_2` | `T3.1.True_count -> T1.1.k` | `POPULATION_CAPACITY` | +1 / 0 | Fixed-spec source + sink |
| `linear_t31_t12` | `linear_2` | `T3.1.True_count -> T1.2.capacity` | `CAPACITY_ALLOCATION` | +1 / 0 | Fixed-spec source + sink |
| `linear_t32_t11` | `linear_2` | `T3.2.True_count -> T1.1.k` | `POPULATION_CAPACITY` | +1 / 0 | Fixed-spec source + sink |
| `linear_t11_t12b` | `linear_2` | `T1.1.Vertex_cover_size -> T1.2b.budget` | `CAPACITY_ALLOCATION` | +1 / 0 | Calibrated source + sink |
| `antichain_t22b_t12` | `linear_2` | `T2.2b.Antichain_size -> T1.2.capacity` | `CAPACITY_ALLOCATION` | +1 / 0 | Calibrated source + sink |
| `antichain_cover_t22b_t11_t12_synth` | `chain_deep` | `T2.2b.Antichain_size -> T1.1.k`, `T1.1.Vertex_cover_size -> T1.2.capacity` | `CAPACITY_ALLOCATION` | +1 / 0 | 3-unit calibrated chain |
| `chain4_t31_t22b_t11_t12b` | `chain_deep` | `T3.1.True_count -> T2.2b.workers`, `T2.2b.Antichain_size -> T1.1.k`, `T1.1.Vertex_cover_size -> T1.2b.budget` | `POPULATION_CAPACITY`, `CAPACITY_ALLOCATION` | +1 / 0 | 4-unit cross-axis upstream-induced (`u2`) |
| `chain3_t11_t22b_t12b` | `chain_deep` | `T1.1.Vertex_cover_size -> T2.2b.workers`, `T2.2b.Antichain_size -> T1.2b.budget` | `CAPACITY_ALLOCATION` | +1 / 0 | 3-unit upstream-induced (`u2`) |
| `fan_out_t31_t11_t22b` | `fan_out` | `T3.1.True_count -> {T1.1.k, T2.2b.workers}` | `POPULATION_CAPACITY`, `BUDGET_CONSUMPTION` | +1 / 0, -1 / 5 | Mixed-sign fan-out upstream-induced (`u2`) |
| `fan_out_t22b_t11_t12b` | `fan_out` | `T2.2b.Antichain_size -> {T1.1.k, T1.2b.budget}` | `CAPACITY_ALLOCATION` | +1 / 0 | Calibrated fan-out upstream-induced (`u2`) |
| `parallel_t11_t12b__t21_t22a` | `parallel_chains` | `(T1.1.Vertex_cover_size -> T1.2b.budget) \|\| (T2.1.Longest_path_hops -> T2.2a.deadline)` | `CAPACITY_ALLOCATION`, `TIME_CONSUMPTION` | +1 / 0 | 2 decoupled components upstream-induced (`u2`) |
| `fan_in_t11_t21_t22a` | `fan_in` | `T1.1.Vertex_cover -> T2.2a.entities`, `T2.1.Longest_path_hops -> T2.2a.deadline` | `SUBSET_ACTIVATION`, `TIME_CONSUMPTION` | +1 / 0 | `ENTITY_SET` + scalar converge (`u3`) |
| `diamond_t22b_t11_t21_t22a` | `diamond` | `T2.2b -> {T1.1.k, T2.1.entities}`, `{T1.1.Vertex_cover, T2.1.Longest_path_hops} -> T2.2a` | `CAPACITY_ALLOCATION`, `SUBSET_ACTIVATION`, `TIME_CONSUMPTION` | +1 / 0 | 4-unit diverge + re-converge (`u4`) |
| `skip_t11_t21_t22a` | `skip` | `T1.1.Vertex_cover -> {T2.1.entities, T2.2a.entities}`, `T2.1.Longest_path_hops -> T2.2a.deadline` | `SUBSET_ACTIVATION`, `TIME_CONSUMPTION` | +1 / 0, +2 / +1 | 3-unit bypass `ENTITY_SET` (`u3`, 13-node supergraph) |
| `n_shape_t22b_t11_t22a_t12b` | `n_shape` | `T2.2a.Critical_path -> T2.2b.entities`, `T1.1.Vertex_cover_size -> {T2.2b.workers, T1.2b.budget}` | `CRITICAL_SUBSET`, `CAPACITY_ALLOCATION` | +1 / 0 | Asymmetric converge + side sink (`u3`) |
| `hourglass_t31_t11_t22b_t22a_t12b` | `hourglass` | `{T3.1.True_count, T1.1.Vertex_cover} -> T2.2b -> {T2.2a.entities, T1.2b.budget}` | `POPULATION_CAPACITY`, `SUBSET_ACTIVATION`, `CAPACITY_ALLOCATION` | +1 / 0 | 5-unit converge -> bottleneck -> split (`u3`) |

**Suite policy & structural invariants (`tests/meta/test_macro_dag_suite_policy.py`):**

- **Zero same-theory adjacent edges:** Cross-compositional suite configs forbid `from_bare == to_bare` across all `configs/macro_dag/` and `generated/macro_dag/` files.
- **Dyadic dual-port limit:** No converging unit may receive `> 1` incoming scalar edge or `> 1` incoming `ENTITY_SET` edge.
- **Crown / W-shape exclusion (TC4 [`single-unsat-core`]):** Dual-sink shared-pivot topologies (`u1 -> v1; u2 -> {v1, v2}; u3 -> v2`) are rejected so UNSAT defects always isolate to a single minimal UNSAT core (`len(unsat_units) == 1` on every `_unsat.json`, `0` on every `_sat.json`).
- **Anti-shortcut `ENTITY_SET` supergraphs:** Every `supergraph_unit_specs[uid]` must contain inactive nodes with load-bearing distractor relations that strictly perturb the unit's primary metric (and flip bounded SAT targets from `SAT` to `UNSAT`) when solved without subset filtering.

---

## Authoring Anti-Shortcut `ENTITY_SET` Supergraphs & Difficulty Calibration

When authoring new `SUBSET_ACTIVATION` / `CRITICAL_SUBSET` MacroDAG skeletons (or scaling existing ones for frontier models), enforce the following design rules learned from empirical receiver audits:

### 1. Eliminate "No-Filtering" Supergraph Shortcuts

An `ENTITY_SET` supergraph that leaves inactive nodes isolated — or only attaches short distractor paths that never dominate the active subgraph — lets a receiver ignore `SUBSET_ACTIVATION` completely and still compute the right scalar bridge or SAT/UNSAT verdict:

- **Zero-edge inactive nodes (`skip` failure mode):** If inactive nodes (`v0..v3, v8`) carry zero edges in `u2:T2.1` or `u3:T2.2a`, an unfiltered solve on the SAT twin still reads the exact active `longest_path_hops` and `critical_path_length`.
- **Weak distractors (`diamond` failure mode):** Even with `8/10` edges touching inactive nodes in `u4:T2.2a`, if no inactive path exceeds the active critical path duration (`3`), skipping subset filtering on `u4` produces the exact same `critical_path_length = 3` and SAT/UNSAT verdict.
- **Loose local bound slack (`hourglass` failure mode):** If a bounded `ENTITY_SET` target (such as `u4:T2.2a`) has a fixed `deadline = 6` that accommodates both active (`CP = 4`) and unfiltered (`CP = 6`) paths, skipping filtering never flips `u4` from `SAT` to `UNSAT`.

**Required anti-shortcut invariant** (enforced across `generated/macro_dag/` by `tests/meta/test_macro_dag_suite_policy.py::test_entity_set_supergraphs_prevent_unfiltered_shortcuts`):

1. Every `supergraph_unit_specs[uid]` must be a strict node superset of `unit_specs[uid]` and include at least one relation (`dependencies`, `edges`, `conflicts`, or `predation`) incident to an inactive node.
2. Solving `supergraph_unit_specs[uid]` unfiltered (with the true injected scalar bound from `unit_specs[uid]`, if present) must strictly perturb the theory's primary metric on **both** the SAT and UNSAT twins (`longest_path_hops` for `T2.1`, `critical_path_length` for `T2.2a`, `Antichain_size` for `T2.2b`, `L_min`/verdict for `T1.2`).
3. On every **SAT twin**, any bounded `ENTITY_SET` target (`T2.2a`, `T2.2b`, `T1.2`) must flip from `sat = True` (active) to `sat = False` (unfiltered). Where an intermediate `T2.1` feeds a downstream `T2.2a` via a `skip` or `diamond` edge, calibrate distractors so that skipping filtering on `u2` alone, on `u3` alone, *or* on both `u2` and `u3` breaks either the SAT or UNSAT verdict.

### 2. Check Both Twins Separately While Preserving Latent Invariance

A single edge touching a node that is active on SAT and inactive on UNSAT can break unfiltered solving on the UNSAT twin while silently leaving a shortcut on the SAT twin. Always audit **both** `_sat.json` and `_unsat.json` independently, while keeping `supergraph_unit_specs[uid]` **byte-identical** between `fixed_spec` and `fixed_spec_unsat` so `render_macro_dag(..., hide_bridge_values=True)` leaks zero twin identity (`test_coupled_theming_explicit_bridges_and_latent_invariance`).

### 3. `explicit` vs. `latent` Supergraph Rendering Boundary

`prose/macro_dag_render.py` uses `supergraph_unit_specs` **only when `hide_bridge_values=True` (`--bridge-mode latent`)**. In `explicit` mode, downstream units render directly from the already-projected `unit_specs[uid]` (and state the active subset in the bridge sentence), so inactive supergraph nodes and distractor edges never appear in `explicit` prose. Always evaluate `ENTITY_SET` subset-projection difficulty in `--bridge-mode latent`.

### 4. Frontier Difficulty Calibration Checklist (Beyond `T1.2`)

In earlier receiver pilot evaluations, fast/flash-tier models solved small canonical single-theory `T1.1`, `T2.1`, and `T2.2a` instances at `10/10` (`100%`). When generating new non-`T1.2` MacroDAG data intended to challenge frontier models:

- **Scale beyond tiny unit-duration lines:** Prefer `10-16` supergraph nodes (`5-8` active nodes), branching active DAGs (`N_ord > 1` with decoy near-critical branches), non-unit durations/weights (`1..5`), and non-identity bridge transforms (`scale != 1`, `offset != 0`, or negative `BUDGET_CONSUMPTION` scales) over 4-node unit-duration paths.
- **Respect theme pool headroom:** Coupled `ENTITY_SET` chains inherit entity names across units via `build_macro_dag_unit_themes()`. All three Core Suite themes (`logistics`, `lab_protocol`, `server_ops`) currently map up to `16` unique entities cleanly for `T1.1`, `T2.1`, and `T2.2a`; verify `load_theme_data(..., strict=True)` if scaling above `16`.
- **Keep `ENTITY_SET` suppliers strictly unique:** Every `ENTITY_SET` supplier (`T1.1.Vertex_cover`, `T2.2b.Antichain_members`, `T2.2a.Critical_path`) must maintain `count == 1` optimal witness under `assert_unique_entity_set_witnesses()` on both SAT and UNSAT twins (a bipartite comb with an unmatched leaf forces a unique minimum vertex cover via Koenig propagation).
- **Remember exact witness grading:** `run_receiver_pilot.py` validates every SAT witness against the **projected** `unit_specs[uid]` (`T2.2a` expects `{"Order": [...], "critical_path": [...], "critical_path_length": <int>}`, not a `schedule` map), so leaking any inactive supergraph entity into `Order` or `critical_path` also fails `validate_witness()`.

Detailed motif walkthroughs for the primary `T1.2 -> T2.2a`, `T2.1 -> T2.2a`, and `T3.1 -> T2.2b` pairs follow below.

### T1.2 → T2.2a (pair_exclusion upstream)

Both skeletons use the same T1.2 (pair_exclusion, 7 objects) → T2.2a (critical_path_scheduling, CP = 7) chain. The difference is entirely in the inject edge.

| Property | `linear_min_t12_t22a` | `budget_t12_t22a` |
|---|---|---|
| Causal primitive | `TIME_CONSUMPTION` | `BUDGET_CONSUMPTION` |
| Scale / offset | +1 / 0 | -1 / 12 |
| `u2.deadline` formula | `L_min` | `12 - L_min` |
| SAT L_min | 7 (5 conflict edges) | 5 (5 conflict edges) |
| UNSAT L_min | 5 (3 conflict edges) | 7 (6 conflict edges) |
| Edit distance | 2 (removes `[A,F]`, `[C,G]`) | 1 (adds `[A,C]`) |
| N_paths SAT / UNSAT | 2 / 2 | 4 / 116 |
| Reasoning layer tested | Graph structure (L_min computation) | Causal model (depletion formula) |
| Failure direction | Shorter crossing fails (fewer constraints → lower L_min → deadline too short) | Longer crossing fails (more constraints → higher L_min → budget exhausted) |

### `linear_min` — anti-heuristic trap

Removing two conflict edges lowers `tau` and therefore `L_min`, which shortens the deadline and causes `u2` to fail. This inverts the common assumption that fewer constraints make a puzzle easier or more solvable. The `[F, G]` edge is retained in the UNSAT graph as a decoy — it looks load-bearing but does not prevent a 5-step crossing.

**False-positive risk under non-optimal solving.** A solver that takes 7 turns on the UNSAT crossing (instead of the correct minimum 5) computes `deadline = 7 = CP` and incorrectly concludes SAT. The error is silent — no constraint fires, no contradiction surfaces. This puzzle is only answered correctly if the solver finds the actual minimum-step crossing, not just a valid one.

### `budget` — depletion trap

`u1` and `u2` share a fixed 12-unit budget. Every trip the ferry takes consumes one unit; the remainder becomes `u2`'s deadline. Taking 5 trips leaves 7 units (SAT). Taking 7 trips leaves only 5 (UNSAT). The failure is caused by adding one conflict edge, which forces an additional 2-trip detour.

**N_paths = 116 on the UNSAT side.** There are 116 distinct valid 7-step crossings. A solver that stops after finding any valid crossing and does not propagate the budget formula will wrongly conclude SAT. Correct evaluation requires applying `deadline = 12 - L_min` and checking it against CP.

### Why both T1.2 skeletons together

*This rationale applies to the `linear_min_t12_t22a` / `budget_t12_t22a` pair (T1.2 upstream).*

A benchmark using only `budget` could be gamed by a solver that learns the depletion formula without computing L_min correctly. A benchmark using only `linear_min` could be gamed by one that minimises crossings without understanding the causal link. Together they require both skills: correct L_min computation and correct causal formula application.

---

### T2.1 → T2.2a (step_precedence upstream)

Both skeletons use a T2.1 (step_precedence) → T2.2a (critical_path_scheduling, CP = 7) chain. The upstream unit is a task dependency DAG; its `Longest_path_hops` (edge count along the longest path) is injected as `u2`'s deadline. `synthesize-dag` calibrates T2.1 as a linear chain (`target_N_ord=1`) so the hop count is deterministic: `hops = target_n - 1`.

| Property | `linear_t21_t22a` | `budget_t21_t22a` |
|---|---|---|
| Causal primitive | `TIME_CONSUMPTION` | `BUDGET_CONSUMPTION` |
| Scale / offset | +1 / 0 | -1 / 12 |
| `u2.deadline` formula | `hops` | `12 - hops` |
| SAT u1 entities / hops | 8 / 7 | 6 / 5 |
| UNSAT u1 entities / hops | 7 / 6 | 7 / 6 |
| u2 CP (both twins) | 7 | 7 |
| SAT deadline | 7 | 7 (= 12 − 5) |
| UNSAT deadline | 6 | 6 (= 12 − 6) |
| Reasoning layer tested | Path length in dependency graph | Budget depletion via dependency graph depth |
| Failure direction | Shorter dependency chain (one fewer task) → fewer hops → deadline too short | Deeper dependency chain (more tasks) → more hops → budget exhausted |

**Synthesizer note.** T2.1 has no direct `target_Longest_path_hops` parameter. `synthesize-dag` converts the backward target `x_star` (required hop count) to `target_n = x_star + 1` with `target_N_ord = 1`, which forces a linear chain of exactly `x_star` hops. The UNSAT twin uses `target_n = x_star` (scale > 0) or `target_n = x_star + 2` (scale < 0). **This calibration is only valid when `target_N_ord` is absent or set to `1` in the skeleton's `synthesizer_params`.** If `target_N_ord > 1`, the longest-path hop count is no longer `target_n - 1` and the backward target will be wrong silently. Calibration logic: `scripts/macro_dag/synthesize_dag.py`.

**Verified output (`--seed 42`):**

```
linear_t21_t22a SAT:   u1 hops=7  u2 deadline=7  CP=7  sat=True
linear_t21_t22a UNSAT: u1 hops=6  u2 deadline=6  CP=7  sat=False
budget_t21_t22a SAT:   u1 hops=5  u2 deadline=7  CP=7  sat=True
budget_t21_t22a UNSAT: u1 hops=6  u2 deadline=6  CP=7  sat=False
```

### Why both T2.1 skeletons together

A benchmark using only `linear_t21_t22a` could be gamed by a solver that memorises the hop-count formula without correctly counting hops in a dependency graph — a shorter chain passes trivially. A benchmark using only `budget_t21_t22a` could be gamed by a solver that applies the depletion formula correctly but counts hops in the wrong direction. Together they require both skills: correct hop enumeration along the longest path and correct application of the causal formula (identity or depletion) that maps hops to deadline.

**`linear_t21_t22a` failure direction.** One fewer task in the dependency chain → one fewer hop → deadline too short. The solver must correctly compute the longest path length, not merely confirm that a valid ordering exists.

**`budget_t21_t22a` failure direction.** One more task → one more hop → larger hop count → smaller remaining budget via `12 - hops` → deadline exhausted. A solver that only checks whether a scheduling order is feasible, without propagating the budget formula, will wrongly conclude SAT.

**Prose certification status.** `T2.1` (`step_precedence`) and `T2.2a` (`critical_path_scheduling`) — along with all `8` Core Suite theories — have full Template-First Cascade `L0`–`L3` prose renderers (`prose/renderers/`), theme configs, `prose/macro_dag_render.py` bridge phrasing (`explicit` and `latent`), and end-to-end `certify-prose-dag` certification. All `T2.1 -> T2.2a` MacroDAG twins pass `verify`, `CertifiedMacroDAGSpec` validation, offline `--oracle` evaluation, and blind round-trip extraction.

---

### T3.1 → T2.2b (binary_clause_logic upstream)

This canonical skeleton uses a T3.1 (`binary_clause_logic`) source unit whose `true_count` output is injected into T2.2b (`parallel_workflow_cover`) as `workers`. In this canonical config, the T3.1 unit uses explicit `fixed_spec`/`fixed_spec_unsat` overrides (dynamic `synthesizer_params` with backward-calibrated `target_true_count` is also supported for T3.1 and T3.2 sources).

| Property | `proposition_count_t31_t22b` |
|---|---|
| Causal primitive | `POPULATION_CAPACITY` |
| Scale / offset | +1 / 0 |
| `u2.workers` formula | `true_count` |
| SAT T3.1 true_count | 2 (prop_0 and prop_1 asserted true) |
| UNSAT T3.1 true_count | 1 (prop_1 asserted false; only prop_0 true) |
| u2 Antichain_size (both twins) | 2 |
| SAT: workers=2 ≥ antichain_size=2 | SAT |
| UNSAT: workers=1 < antichain_size=2 | UNSAT, `unsat_reason: budget_exceeded` |

**Fixed-spec UNSAT pattern (canonical config).** In `configs/macro_dag/proposition_count_t31_t22b.json`, the UNSAT twin is authored explicitly: `fixed_spec_unsat` has `prop_1` asserted false instead of true, reducing `true_count` from 2 to 1, and both fixed specs are used verbatim by `synthesize-dag`. Dynamic skeletons omitting `fixed_spec` instead calibrate `target_true_count` via `backward_targets()`.

**Reasoning layer tested.** The solver must (1) correctly evaluate the binary clause logic puzzle to find the satisfying assignment and count true propositions, then (2) recognize that the resulting `true_count` determines whether enough workers exist to cover the parallel workflow's antichain. Swapping one assertion from true to false reduces `true_count` by 1, which is exactly the threshold that makes the downstream cover infeasible.

