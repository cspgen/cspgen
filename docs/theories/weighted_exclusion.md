# `weighted_exclusion` — Theory Reference (T1.2b)

Mathematical object, theorems, solver contracts, and pipeline integration for the `weighted_exclusion` theory.

For the base exclusion model (conflict graph definition, Koenig's theorem, bipartiteness requirement) see [`bipartite_vertex_cover` §1–§2](bipartite_vertex_cover.md#2-conflict-graph). For implementation steps see [Theory Guide](../guides/theory_implementation_guide.md), [Spec Model Guide](../guides/spec_model_guide.md), [Verifier Patterns Guide](../guides/verifier_patterns_guide.md), and [MacroDAG Guide](../guides/macro_dag_guide.md). For canonical terminology see [Glossary](../glossary.md). For exported JSON schemas see `schemas/weighted_exclusion/`. For pipeline architecture see [Architecture](../architecture.md).

---

## 1. Model

A set of **entities** $V$ with per-entity **weights** $w : V \to \mathbb{R}^+$ and a set of **conflict pairs** $E$ are given alongside a **weight budget** $W \ge 0$. A **weighted vertex cover** is a set $C \subseteq V$ such that every conflict pair has at least one member in $C$; the cover's **total weight** is $\sum_{v \in C} w(v)$. The puzzle asks: does a weighted vertex cover of total weight $\le W$ exist? A SAT/UNSAT [twin pair](../glossary.md) pairs two specs sharing the same weighted conflict graph $G_w$ whose budgets sit on opposite sides of $\tau_w(G)$, while a structural **prefilter** checks bipartiteness and computes the minimum cut before downstream solving. The **UNSAT twin** sets $W$ below the minimum achievable cover weight — proved infeasible by the Max-Flow Min-Cut dual.

This is the [Level 2](../glossary.md) composite of [`bipartite_vertex_cover`](bipartite_vertex_cover.md#1-model) (T1.1). The structural layer is Koenig matching with per-node weights; the operational overlay is a minimum-weight vertex cover computed via Min-Cut on an $s$–$t$ flow network (LP duality on the totally unimodular bipartite incidence matrix).

---

## 2. Weighted conflict graph and Min-Cut dual

**Definition.** The **weighted conflict graph** $G_w = (V, E, w)$ is the bipartite conflict graph $G = (V, E)$ from [`bipartite_vertex_cover` §2](bipartite_vertex_cover.md#2-conflict-graph) with a positive real weight $w(v)$ assigned to each vertex $v \in V$.

**Minimum weighted vertex cover $\tau_w(G)$.**

$$\tau_w(G) = \min_{\substack{C \subseteq V \\ C \text{ is a vertex cover}}} \sum_{v \in C} w(v)$$

**Max-Flow Min-Cut dual.** The minimum weighted vertex cover on a bipartite graph equals the maximum flow in $N$ (LP duality: the covering LP relaxation has an integer optimal solution — a consequence of total unimodularity on bipartite graphs, stated below — and the LP dual, realised as a max-flow problem on $N$, achieves the same optimal value by strong LP duality). Construct the flow network $N$:

- Add source $s$ and sink $t$.
- For each vertex $u$ in the left partition $V_L$: add edge $s \to u$ with capacity $w(u)$.
- For each vertex $v$ in the right partition $V_R$: add edge $v \to t$ with capacity $w(v)$.
- For each conflict pair $(u, v) \in E$ with $u \in V_L$, $v \in V_R$: add edge $u \to v$ with capacity $\infty$.

**Node identifier assumption.** The flow terminals $s$ and $t$ must not be members of $V$. If entity names are unconstrained, use reserved identifiers that cannot collide with entity names (e.g., Python sentinel objects `object()`, or prefixed strings such as `"__source__"`). A collision would merge an entity node with a terminal, corrupting capacities and making the extraction rule $C^* = (V_L \cap T) \cup (V_R \cap S)$ ambiguous.

The minimum $s$–$t$ cut in $N$ equals $\tau_w(G)$. The cut partition $(S, T)$ (where $s \in S$, $t \in T$) identifies the minimum weighted cover: include $u \in V_L$ in the cover iff $u \in T$ (the $s \to u$ edge crosses the cut); include $v \in V_R$ in the cover iff $v \in S$ (the $v \to t$ edge crosses the cut).

**Max-Flow Min-Cut theorem.** For any $s$–$t$ flow network, the maximum $s$–$t$ flow value equals the minimum $s$–$t$ cut capacity (strong duality). Weak duality — any feasible flow value $\le$ any cut capacity — holds without this theorem and is directly verifiable from flow conservation. Together with the TU argument below, the equality min-cut$(N) = \tau_w(G)$ follows: the LP relaxation of weighted vertex cover has an integer optimum (TU), its dual achieves the same value via the flow network, and by MFMC that equals min-cut$(N)$.

**Total unimodularity.** The constraint matrix of the LP relaxation of weighted vertex cover on bipartite graphs is the bipartite edge–vertex incidence matrix (rows = edge constraints, columns = vertex variables), which is totally unimodular. Consequently, the LP relaxation always has an integer optimal solution — no branch-and-bound required, and the problem remains in P for any positive rational weights.

**SAT / UNSAT decision.**

| Condition | Verdict |
|---|---|
| $\tau_w(G) \le W$ | SAT — a weighted cover within budget $W$ exists |
| $\tau_w(G) > W$ | UNSAT — no weighted cover within $W$ exists |

---

## 3. Notation

Conflict graph notation ($G$, $n$, $\tau(G)$, $\nu(G)$, `nx.is_bipartite(G)`) is defined in [`bipartite_vertex_cover` §3](bipartite_vertex_cover.md#3-notation). Additional symbols:

| Symbol | Definition |
|---|---|
| $w : V \to \mathbb{R}^+$ | Weight function — $w(v)$ is the weight of entity $v$ |
| $W$ | Weight budget — maximum permitted total weight of the cover |
| $\tau_w(G)$ | Minimum weighted vertex cover weight |
| $N$ | Flow network derived from $G_w$: source $s$, sink $t$, capacity-weighted edges |
| $\text{Cut\_weight}$ | Certified output: $\tau_w(G)$ (the min-cut value) |
| $(S, T)$ | Min-cut partition of $N$; encodes the minimum weighted cover |
| SAT twin | $W = \tau_w(G) + \sigma$ ($\sigma \ge 0$, canonical $\sigma = 0$); a weighted cover within budget exists |
| UNSAT twin | $W = \tau_w(G) - \delta < \tau_w(G)$ via `make_twin(spec, *, deficit=1.0)` for finite numeric $\delta > 0$ satisfying $0 \le \tau_w(G) - \delta < \tau_w(G)$ (canonical form for integer weights with $\tau_w(G) \ge 1$ uses $\delta = 1.0$, $W = \tau_w(G) - 1$); when $E = \emptyset$, $\tau_w(G) = 0$ and no UNSAT twin exists (any $W < 0$ violates $W \ge 0$) |

---

## 4. Spec fields (theory-specific)

Authoring fields (`WeightedExclusionSpec` in `theories/weighted_exclusion/spec_models.py`, schema `schemas/weighted_exclusion/weighted_exclusion_spec.json`):

- **Base field:** `theory` (`"weighted_exclusion"`).
- **Theory-specific & semantic fields:**

| Field | Type | Meaning |
|---|---|---|
| `entities` | `list[str]` (`min_length=2` / `minItems: 2`) | List of unique entity names; vertices $V$ |
| `conflicts` | `list[list[str]]` | Undirected edge list of $G$; each `[u, v]` is an unordered conflict pair (unique under `frozenset({u, v})`, no mirror duplicates, no self-loops) |
| `weights` | `dict[str, PosFloat]` | Maps each entity name bidirectionally to its finite strictly positive weight $w(v) > 0$ (`bool` and `NaN`/`Inf` excluded) |
| `budget` | `NonNegFloat` (`>= 0`) | Finite weight budget $W \ge 0$ (`bool` and `NaN`/`Inf` excluded); SAT iff $\tau_w(G) \le W$ |
| `semantics` | `WeightedExclusionSemantics` (optional) | Operational semantics disambiguation: `budget_inclusive: True`, `conflicts_undirected: True`, `cover_requirement: "at_least_one_endpoint_per_conflict"` (defaulted when omitted; validated fail-fast by `valid_state.validate_semantics`) |

Certified fields (`CertifiedWeightedExclusionSpec` in `theories/weighted_exclusion/spec_models.py`, schema `schemas/weighted_exclusion/certified_puzzle_spec.json`; bare [MacroDAG](../glossary.md) unit output validated by `WeightedExclusionUnitResult`) enforce single-verdict mutual exclusivity via `sat: StrictBool`, with `bipartition` and `flow_dict` required on both SAT and UNSAT branches:
- **SAT (`sat=True`):** requires `cut_weight`, `cover`, `bipartition`, `flow_dict`, and `sat_certificate` (`WeightedExclusionSatCertificate`: `{"type": "min_cover", "cover": [...], "cover_weight": ..., "proof": ...}`); `cut_partition` and `unsat_certificate` are `None`. Strong duality (`|f*| == cover_weight == cut_weight <= budget`) certifies exact optimality in $O(|V| + |E|)$.
- **UNSAT (`sat=False`):** requires `cut_weight > budget`, `bipartition`, `cut_partition`, `flow_dict`, and `unsat_certificate` (`MinCutUnsatCertificate`, `type: "min_cut"`); `cover` and `sat_certificate` are `None`. Optional fields include `twin_path`, `n`, `solver_agreement`, and `name`.

**Why `budget` not `capacity`.** [T1.1](bipartite_vertex_cover.md#4-spec-fields-theory-specific) uses `k` (and [T1.2](pair_exclusion.md#4-spec-fields-theory-specific) uses `capacity`) for the integer count budget $K$. T1.2b uses `budget` for the real-valued weight threshold $W$. The field name change signals the shift from cardinality to metric — both are in-ports on the same axis, but they are type-incompatible (`int` vs. `float`) and semantically distinct.

The SAT twin sets `budget = tau_w(G) + slack` (default `slack = 0.0`). The UNSAT twin via `make_twin(spec, *, deficit=1.0)` sets `budget = tau_w(G) - deficit` for any finite positive `deficit <= tau_w(G)` satisfying strict IEEE-754 inequality `cut_weight - deficit < cut_weight` (canonical integer-weight twin: `deficit = 1.0`, `budget = tau_w(G) - 1`); when $E = \emptyset$, $\tau_w(G) = 0$ and no UNSAT twin exists. Both `spec_models.py` and the verifiers (`verifier.py`, `certifying_verifier.py`) enforce general `budget < cut_weight`.

---

## 5. UNSAT certificate

**Condition.** $\tau_w(G) > W$.

**Precondition.** $G$ is bipartite (established by the bipartiteness prefilter, [§6](#6-solver-contract)). The bipartition $V_L / V_R$ is required to construct $N$; without it the flow network is undefined and the equality min-cut$(N) = \tau_w(G)$ does not hold.

**Certificate.** The min-cut partition $(S, T)$ in $N$ with cut weight $= \tau_w(G) > W$. The cut encodes the minimum weighted cover $C^*$:

$$C^* = \{u \in V_L \mid u \in T\} \cup \{v \in V_R \mid v \in S\}$$

**Bipartition recovery.** A disconnected bipartite graph has $2^k$ valid 2-colorings ($k$ = number of components). The verifier must use the same bipartition $(V_L, V_R)$ as the solver. Extract from the certified `bipartition` output ([§6](#6-solver-contract)) — do not infer from $f^*$ key enumeration and do not re-run 2-coloring. Inference from $f^*$ is unsafe: the certified `flow_dict` strips the `s`/`t` sentinel rows and columns (storing only entity-to-entity edges $u \to v$ with $u \in V_L$, $v \in V_R$), and zero-flow edges or isolated vertices may be absent in a sparse representation, so `bipartition` cannot be recovered reliably from `flow_dict` keys. An independently re-run coloring may invert any component's partition, causing the cover extraction rule above to select wrong vertices.

**Flow dict completeness.** While raw NetworkX `nx.maximum_flow` returns a complete flow dictionary including `s`, `t`, and zero-flow edges, the solver strips the `s`/`t` sentinel rows and columns before emitting the certified `flow_dict` (`theories/weighted_exclusion/solver.py:_strip_flow_sentinels`). Verifiers validate the entity-to-entity `flow_dict` directly against `conflicts` and `bipartition` without reconstructing `s`/`t` rows, treating absent `(u, v)` entries as $f^*(u, v) = 0$ in step (c) below.

**Verification.** The certificate is the 4-tuple: `bipartition` $(V_L, V_R)$, the cut partition $(S \setminus \{s\}, T \setminus \{t\})$ with `cut_weight` (note the `Cut_weight` out-port is `None` on UNSAT), the stripped entity-to-entity co-certificate flow dictionary $f^*$, and $|f^*| = \text{cut\_weight}$. Steps: (a) $O(\lvert V \rvert + \lvert E \rvert)$: validate `bipartition` — confirm $V_L \cap V_R = \emptyset$ and $V_L \cup V_R = V$ ($O(\lvert V \rvert)$); for every conflict pair $(u, v) \in E$, confirm exactly one endpoint is in $V_L$ and the other in $V_R$ ($O(\lvert E \rvert)$); (b) $O(\lvert V \rvert + \lvert E \rvert)$: construct $C^*$ from the validated `bipartition` and `cut_partition` via the extraction rule above ($O(\lvert V \rvert)$); confirm $C^*$ is a valid cover (hash-set membership per conflict edge, $O(\lvert E \rvert)$); compute $\sum_{v \in C^*} w(v)$ and confirm it equals $\text{Cut\_weight}$ — this establishes $\text{cap}(S, T) = \text{Cut\_weight}$; (c) $O(\lvert E(N) \rvert + \lvert V(N) \rvert)$: verify every declared entry in the stripped `flow_dict` maps a crossing conflict edge $u \to v$ ($u \in V_L, v \in V_R$) with $f^*(u, v) \ge 0$; verify vertex capacities $\text{out}_u = \sum_v f^*(u, v) \le w(u)$ for $u \in V_L$ and $\text{in}_v = \sum_u f^*(u, v) \le w(v)$ for $v \in V_R$ (equivalently conserving implicit $s \to u$ and $v \to t$ flows); confirm $|f^*| = \sum_{u \in V_L} \text{out}_u = \text{cut\_weight} > W$. Soundness: step (b) establishes $\text{cap}(S, T) = \text{Cut\_weight}$, so $\tau_w(G) \le \text{Cut\_weight}$ (any valid cut is an upper bound on $\tau_w(G)$); step (c) establishes $f^*$ is a feasible flow with $|f^*| = \text{Cut\_weight}$; by weak duality, $|f^*| \le \text{min-cut}(N) = \tau_w(G)$ (the equality from [§2](#2-weighted-conflict-graph-and-min-cut-dual)). Together: $\tau_w(G) \le \text{Cut\_weight} = |f^*| \le \tau_w(G)$, forcing $\tau_w(G) = \text{Cut\_weight} > W$. The structural correspondence from [§2](#2-weighted-conflict-graph-and-min-cut-dual) is cited once; no solver re-run required.

**Relationship to T1.1 UNSAT.** [T1.1](bipartite_vertex_cover.md#5-koenigs-theorem-and-structural-properties) proves infeasibility via a maximum matching of size $\tau(G) \ge K+1$ (cardinality argument). T1.2b proves it via a minimum cut of weight $> W$ (metric argument). Koenig's theorem is a special case of the Max-Flow Min-Cut duality applied to unit-capacity bipartite matching networks; T1.2b is the general-capacity instance of the same network flow LP duality. $(S, T)$ denotes the cut partition here — $S$ is the source-side node set of $N$ (includes $s$, some vertices of $V$), distinct from the minimum cover $C^* \subseteq V$ derived from it.

**Boundary cases.**

| Condition | Certificate |
|---|---|
| All weights equal 1 | $\tau_w(G) = \tau(G)$; reduces to T1.1; both certify the same value. Conversion directions: (1) T1.2b (cut + $f^*$ dict) $\to$ T1.1 matching: $O(\lvert E \rvert)$ — for an *integral* optimal flow $f^*$ (not enforced by `spec_models.py`/`certifying_verifier.py` — e.g., $f^* \equiv 0.5$ on $C_4$ with $w \equiv 1$ has zero unit-flow edges), scan $f^*$ for unit-flow edges; (2) T1.1 matching $M^*$ $\to$ T1.2b full certificate 4-tuple: $O(\lvert V \rvert + \lvert E \rvert)$ — routing $M^*$ through $N$ gives $f^*$ in $O(\lvert M^* \rvert)$, but the cut partition $(S, T)$ requires BFS from unmatched $V_L$ nodes in the residual graph; (3) T1.2b cut-only (no $f^*$) $\to$ T1.1 matching: requires max-flow re-run $O(\lvert E \rvert \sqrt{\lvert V \rvert})$ |
| Single conflict pair, $W < \min(w(u), w(v))$ | Either endpoint alone covers; UNSAT only if both endpoint weights exceed $W$ |
| $E = \emptyset$ | $\tau_w(G) = 0$; trivially SAT at any $W \ge 0$; no UNSAT twin ($W = -\delta < 0$ is ill-formed; boundary excluded, mirroring [`bipartite_vertex_cover` §5](bipartite_vertex_cover.md#5-koenigs-theorem-and-structural-properties)) |

---

## 6. Solver contract

| Case | Algorithm | Certified outputs |
|---|---|---|
| SAT ($\tau_w(G) \le W$) | Empty-conflict fast path (`cut_weight=0.0`, `cover=[]`); otherwise `nx.minimum_cut(N, s, t)` + `nx.maximum_flow(N, s, t)` on $N$; `cover` extracted as $C^* = \{u \in V_L \mid u \in T\} \cup \{v \in V_R \mid v \in S\}$ | `cut_weight` (float — $\tau_w(G)$), `Cut_weight` (float — $\tau_w(G)$), `cover` (sorted list), `bipartition` (`[V_L, V_R]`), `flow_dict` (entity-to-entity max-flow dict with `s`/`t` stripped), `sat_certificate` (`"SAT"` in `solver.py`; `WeightedExclusionSatCertificate` `type: "min_cover"` in `CertifiedWeightedExclusionSpec`/`canonical.json`), `unsat_certificate: None` |
| UNSAT ($\tau_w(G) > W$) | `nx.minimum_cut(N, s, t)` (returns `(cut_value, (S, T))`) and `nx.maximum_flow(N, s, t)` (returns `flow_dict`) on flow network $N$ | `cut_weight` (float — $\tau_w(G)$), `Cut_weight: None` (UNSAT out-port sentinel), `cover: None`, `bipartition` (`[V_L, V_R]`), `flow_dict` (entity-to-entity max-flow dict with `s`/`t` stripped), `sat_certificate: None`, `unsat_certificate` (`type: "min_cut"`, `cut_weight`, `bipartition`, `cut_partition: [S\{s}, T\{t}]`, `flow_dict`, `proof`, `argument`) |

**Verification layers & cross-check engines:**
- **[Pattern 1](../guides/verifier_patterns_guide.md#pattern-1-multi-solver-consensus-verifierpy) (`verifier.py`):** `verify(spec, name="spec", require_cert=False)` cross-checks primary NetworkX MFMC (`WeightedExclusionTheory.solve`) against pure-Python `solver_bf.solve_bf` (exhaustive $2^n$ subset enumeration, `BF_CAP = 15`, degrading gracefully to `INCONCLUSIVE` when $n > 15$), plus modality-gated certificate checks on `cover`, `bipartition`, `flow_dict`, and `unsat_certificate`.
- **[Pattern 2](../guides/verifier_patterns_guide.md#pattern-2-linear-certifying-verification-certifying_verifierpy) (`certifying_verifier.py`):** Standalone `verify_candidate(spec) -> tuple[bool, str]` checks bipartition, conflict crossing, cover/cut validity, capacity/flow conservation, and strong duality $|f^*| = \text{cut\_weight}$ in $O(|V| + |E|)$ without `pydantic`, `spec_models`, or solver calls (swept over `catalogs/weighted_exclusion/canonical.json`).
- **[Pattern 3](../guides/verifier_patterns_guide.md#pattern-3-solver-replay-validation-replay_validatorpy) (`replay_validator.py`):** `validate_witness(spec, model)` validates `model["cover"]` feasibility (`sum(weights[v]) <= budget` and edge coverage) in pure Python.

**Prefilter — bipartiteness check and partition extraction.** Use `nx.bipartite.color(G)`, which checks bipartiteness and returns the 2-coloring in one pass ($O(\lvert V \rvert + \lvert E \rvert)$); derive $(V_L, V_R)$ from the coloring dict directly. Do not use `nx.bipartite.sets(G)` — it raises `AmbiguousSolution` on disconnected graphs. Do not use `nx.is_bipartite(G)` alone — it provides no partition, requiring a separate coloring call.

**Infinity capacity.** Conflict-pair edges use `float('inf')` as capacity; NetworkX flow algorithms accept this directly. A finite approximation $M > \sum_{v \in V} w(v)$ is also sufficient — no min-cut saturates a conflict-pair edge (doing so would exceed total source-side capacity).

**Cover uniqueness.** When multiple minimum cuts exist, `nx.minimum_cut` returns one implementation-determined cut; the resulting cover $C^*$ may differ across NetworkX versions. The certified `cover` is a valid minimum-weight cover, not necessarily unique.

**[Invariant 2](#8-admission-invariants) note.** `nx.minimum_cut` and `nx.maximum_flow` (both run on both SAT and UNSAT branches for non-empty conflict graphs) are pure NetworkX. T1.2b satisfies Invariant 2 at Level 2 — no Z3, no external solver. Unlike [`pair_exclusion`](pair_exclusion.md#1-model) (T1.2), the operational layer here is a polynomial network flow, not a state-space search.

**[Cliff interface](../glossary.md) & opt-in [Gate 4](../glossary.md).** `WeightedExclusionTheory.has_scalar_bound()` returns `True`, `scalar_bound(spec) = float(spec["budget"])`, `trivial_sat_bound(spec)` computes the per-component 2-coloring upper cliff $U_{\text{triv}}(G_w) = \sum_{\Gamma \in \text{cc}(G)} \min(w(L_\Gamma), w(R_\Gamma))$ (isolated vertices contribute `0.0`), and `trivial_unsat_bound(spec)` computes the single-edge lower cliff $L_{\text{triv}}(G_w) = \max_{(u,v) \in E} \min(w(u), w(v))$ (raising `ValueError` on empty conflicts). Opt-in Gate 4 enforces $\tau_w(G) \le W_{\text{SAT}} < U_{\text{triv}}(G_w)$ and $L_{\text{triv}}(G_w) \le W_{\text{UNSAT}} < \tau_w(G)$. Synthesis accepts `slack: float = 0.0`, `deficit: float = 1.0`, and `check_nontriviality: bool = False`, filtering candidates to enforce the strict non-triviality window. *Implementation:* `theories/weighted_exclusion/solver.py` (`WeightedExclusionTheory`) and `generators/weighted_exclusion/backward_synthesizer.py` (`_passes_nontrivial_window`, `_synthesize_core`, `synthesize`, `synthesize_pair`).

**Frontier generation.** Use `python -m cspgen synthesize --theory weighted_exclusion --target-cut-weight 14 --seed 77 --frontier`. The opt-in profile requires a mixed-side optimum, Gate 4 and a minimum degree of 3. A planted matching provides a lower bound: assign each matched independent vertex at least the weight of its paired cover vertex, so the sum of the cheaper matched endpoints equals the planted cover weight. Extra independent vertices make both partition weights strictly larger than the requested SAT budget. All candidates still go through solver and certificate checks. A specified frontier target must be an integer at least twice the effective degree floor (positive integer weights); omit it to sample a target. `--min-degree D` independently imposes a minimum degree without requiring the frontier construction unless combined with positive slack or `--check-nontriviality`; that combination uses the planted mixed-side sampler and the same integer target lower bound. `--check-nontriviality` independently enables Gate 4 without a degree floor. Frontier raises the effective floor to at least 3. The same options are available as Python keywords (`frontier`, `min_degree`, `check_nontriviality`). All modes use neutral, randomly permuted IDs, with weights remapped and edge presentation randomized; exact historical seed-to-label output changes, but existing catalogs are not regenerated. The existing brute-force cross-check cap still applies.

**Port naming (MacroDAG interface).** Following the port schema in `theories/interlock_registry.py` (see [MacroDAG slug syntax](../guides/macro_dag_guide.md#slug-format)):
- Out-ports (UpperSnakeCase): `Cut_weight` (float — $\tau_w(G)$, the minimum weighted cover weight)
- In-ports (snake_case): `entities` (list), `conflicts` (list), `weights` (dict), `budget` (float)

**Active T1.1 -> T1.2b [inject contract](../glossary.md).** `T1.1.Vertex_cover_size -> T1.2b.budget` (`CARDINALITY -> SPATIAL_CAPACITY`, `int -> float` lossless injection, `causal_primitive: "CAPACITY_ALLOCATION"`). The upstream unweighted cover cardinality $\tau(G_1)$ supplies the downstream weight budget $W$ via `scale * tau + offset`. Canonical config: `configs/macro_dag/linear_t11_t12b.json` (generates `generated/macro_dag/linear_t11_t12b_{sat,unsat}.json`).

---

## 7. Equivalence check

After prose rendering and LLM extraction, the [equivalence check](../glossary.md) verifies that the extracted spec (`spec_extr`) represents the same puzzle as the original spec (`spec_orig`), extending the [`bipartite_vertex_cover` §7](bipartite_vertex_cover.md#7-equivalence-check) gate with weight and budget checks (guarded by [P5](../guides/code_audit_criteria.md#project-specific-invariants) schema and bipartiteness validation in `theories/weighted_exclusion/solver.py:_spec_valid`):

1. **Entity-set equality** — same entity names ([`bipartite_vertex_cover` §7](bipartite_vertex_cover.md#7-equivalence-check)).
2. **Named edge-set equality** — same conflict structure under the identity (name-preserving) bijection ([`bipartite_vertex_cover` §7](bipartite_vertex_cover.md#7-equivalence-check)).
3. **Weight equality** — for every entity $v$, $w_\text{orig}(v) = w_\text{extr}(v)$.
4. **Budget equality** — $W_\text{orig} = W_\text{extr}$.

No solver in the gate — all four checks are structural or scalar comparisons.

```python
import math

def equivalence_check(spec_orig: dict, spec_extr: dict) -> bool:
    if not _spec_valid(spec_orig) or not _spec_valid(spec_extr):
        return False
    if set(spec_orig["entities"]) != set(spec_extr["entities"]):
        return False
    edges_orig = frozenset(frozenset(e) for e in spec_orig["conflicts"])
    edges_extr = frozenset(frozenset(e) for e in spec_extr["conflicts"])
    if edges_orig != edges_extr:
        return False
    for v in spec_orig["entities"]:
        w1 = float(spec_orig["weights"][v])
        w2 = float(spec_extr["weights"][v])
        if not math.isclose(w1, w2, rel_tol=1e-9, abs_tol=1e-9):
            return False
    b1 = float(spec_orig["budget"])
    b2 = float(spec_extr["budget"])
    return math.isclose(b1, b2, rel_tol=1e-9, abs_tol=1e-9)
```

**Why checks 3–4 are not absorbed by the graph gate.** Two specs with identical bipartite structure but different weights or budget produce different $\tau_w(G)$ values and different SAT/UNSAT outcomes. They are distinct puzzles even if the unweighted graphs are isomorphic.

**Note on `budget` comparison.** `budget` is an authored input `float` (derived from `nx.minimum_cut` in `make_twin` / `backward_synthesizer.py`). Exact `==` is correct when both sides parse the same serialised value (JSON round-trip preserves bit pattern). If either value is independently recomputed by the solver, use `math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)` — the `abs_tol` term is required when comparing `0.0` against a small non-zero floating-point residual (whereas `math.isclose(0.0, 0.0, rel_tol=1e-9, abs_tol=0.0)` returns `True`). The same idiom applies to weight comparisons in check 3.

---

## 8. Admission invariants

The Core Suite defines four suite-wide mathematical [admission invariants](../glossary.md) (see [Design Rationale](../design_rationale.md#admission-criteria-and-distinctness-guard) and [`bipartite_vertex_cover` §8](bipartite_vertex_cover.md#8-admission-invariants)). `weighted_exclusion` satisfies all four.

| Invariant | Requirement | `weighted_exclusion` |
|---|---|---|
| 1. Tractability | Polynomial | Polynomial-time max-flow / min-cut on $N$ (`nx.minimum_cut`, `nx.maximum_flow`) |
| 2. Zero solver dependencies | Primary solver NetworkX only | Pure NetworkX (`nx.bipartite.color`, `nx.minimum_cut`, `nx.maximum_flow`); no Z3 or external solver (offline [Pattern 1](../guides/verifier_patterns_guide.md#pattern-1-multi-solver-consensus-verifierpy) `verifier.py` cross-checks against `solver_bf.py` up to `BF_CAP = 15`) |
| 3. Compact UNSAT certificate | Local, structural, polynomial to verify | `bipartition`, cut partition $(S \setminus \{s\}, T \setminus \{t\})$, `cut_weight`, and stripped entity-to-entity flow $f^*$; verified in $O(\lvert V \rvert + \lvert E \rvert)$ |
| 4. Isomorphism-based equivalence check | No solver in equivalence check | Named entity/edge-set equality plus floating-point weight and budget comparisons; no solver dependency |

---

## References

- Ford, L. R., Jr., & Fulkerson, D. R. (1956). Maximal flow through a network. *Canadian Journal of Mathematics*, 8, 399–404.
- Kőnig, D. (1931). *Gráfok és mátrixok* [Graphs and matrices]. *Matematikai és Fizikai Lapok*, 38, 116–119.
- Base unweighted model and Koenig matching references: [`bipartite_vertex_cover` References](bipartite_vertex_cover.md#references).
- Verification patterns: [Verifier Patterns Guide](../guides/verifier_patterns_guide.md).
