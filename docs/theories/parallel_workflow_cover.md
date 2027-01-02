# `parallel_workflow_cover` — Theory Reference (T2.2b)

Mathematical object, theorems, solver contracts, and pipeline integration for the `parallel_workflow_cover` theory.

For the base dependency model (DAG definition, acyclicity, transitive closure) see [`step_precedence` §1–§2](step_precedence.md#2-dependency-graph). For implementation steps see [Theory Guide](../guides/theory_implementation_guide.md), [Spec Model Guide](../guides/spec_model_guide.md), [Verifier Patterns Guide](../guides/verifier_patterns_guide.md), and [MacroDAG Guide](../guides/macro_dag_guide.md). For canonical terminology see [Glossary](../glossary.md). For exported JSON schemas see `schemas/parallel_workflow_cover/`. For pipeline architecture see [Architecture](../architecture.md).

---

## 1. Model

Each instance is delivered as a matched [twin pair](../glossary.md) — a solvable **SAT** puzzle and an unsolvable **UNSAT** twin sharing the same dependency graph $G$ and differing only in the worker budget $K$ — and a structural prefilter rejects cyclic graphs before the budget solver runs.

A set of **steps** $V$ must be executed under a set of directed precedence constraints, and a fleet of $K$ **workers** is available. Each worker executes a **chain** - a totally ordered subsequence of steps connected by a directed path in the dependency graph $G = (V, E)$. The puzzle is to assign all steps to at most $K$ workers, where no worker is assigned two incomparable steps. A valid assignment exists if and only if $K$ is at least as large as the minimum number of chains required to cover all steps. The **UNSAT twin** is a valid DAG whose minimum chain cover strictly exceeds $K$: a feasible ordering exists, but no $K$-worker assignment can cover every step.

For the base precedence model (DAG definition, topological sort, structural UNSAT via back-edge) see [`step_precedence` §1–§2](step_precedence.md#2-dependency-graph).

---

## 2. Dilworth's theorem and chain cover

A **chain** in $G$ is a set $C \subseteq V$ such that every pair $(u, v) \in C \times C$ is **comparable** - a directed path from $u$ to $v$ or from $v$ to $u$ exists in $G$. An **antichain** is a set $A \subseteq V$ such that no pair is comparable. A **chain cover** of $G$ is a partition of $V$ into chains $C_1 \cup \cdots \cup C_k = V$ (every step belongs to exactly one chain; each chain is totally ordered by reachability in $G$).

**Dilworth's theorem** (1950). For any finite partially ordered set (equivalently, any DAG $G$):

$$\alpha(G) = \gamma(G)$$

where $\alpha(G) = \max \{ |A| : A \subseteq V,\; A \text{ an antichain} \}$ is the **maximum antichain size** and $\gamma(G) = \min \{ k : V = C_1 \cup \cdots \cup C_k,\; \text{each } C_i \text{ a chain} \}$ is the **minimum chain cover size**. A minimum chain cover requires exactly $\alpha(G)$ workers.

**Relation to T2.2a.** $\gamma(G) = \alpha(G)$ is the **parallel width** of the DAG - the minimum number of sequential threads needed to cover all steps. The [T2.2a (`critical_path_scheduling`)](critical_path_scheduling.md#2-critical-path) critical path $CP(G, w)$ is the **serial depth** - the longest single thread, weighted by step durations. The two constraints are orthogonal: a deep narrow DAG may need only one worker but miss a tight deadline; a wide shallow DAG may complete instantly along its critical path but exceed the worker budget.

**Algorithm.** Dilworth's theorem is proved by reduction to Koenig's theorem on bipartite matching. Construct the **comparability bipartite graph** $B = (V_L \cup V_R,\, F)$ where:

- $V_L = \{u_L : u \in V\}$ and $V_R = \{v_R : v \in V\}$ are two copies of the vertex set
- $F = \{(u_L,\, v_R) : u \ne v \text{ and a directed path from } u \text{ to } v \text{ exists in } G\}$

The edge set $F$ is read from the transitive closure $G^* = (V, E^*)$ of $G$: $(u_L, v_R) \in F \iff (u, v) \in E^*$. Let $\mu = |M|$ where $M$ is a maximum matching in $B$. Then:

$$\alpha(G) = \gamma(G) = |V| - \mu$$

The maximum antichain $A^*$ is extracted from the minimum vertex cover of $B$ via Koenig's theorem: let $Z$ be the set of vertices in $B$ reachable by alternating paths from unmatched left nodes; the minimum vertex cover is $S = (V_L \setminus Z) \cup (V_R \cap Z)$; the maximum antichain is $A^* = V \setminus (\{u : u_L \in S\} \cup \{v : v_R \in S\})$. A minimum chain cover is then read from the matched pairs: each matched edge $(u_L, v_R) \in M$ links step $u$ directly before step $v$ in a chain. Concatenating matched edges via vertex identification - $((u_1)_L, (u_2)_R) \in M$, $((u_2)_L, (u_3)_R) \in M, \ldots$ - decomposes $V$ into $|V| - \mu$ vertex-disjoint chains $u_1 \prec u_2 \prec u_3 \prec \cdots$ in $G$.

**Complexity.** Transitive closure (`nx.transitive_closure(G)`) runs in $O(|V|(|V| + |E|))$, and Hopcroft-Karp on $B$ (which has $|F| = O(|V|^2)$ edges) runs in $O(|F|\sqrt{|V|}) = O(|V|^{5/2})$; Hopcroft-Karp dominates on sparse DAGs ($|E| = o(|V|^{3/2})$), while transitive closure matches or dominates only for dense DAGs ($|E| = \Omega(|V|^{3/2})$). Total cost is polynomial. `nx.bipartite.maximum_matching(B, top_nodes=V_L)` computes $\mu$ directly - `top_nodes=V_L` is mandatory because every non-empty finite DAG has at least one source $s$ (leaving $s_R$ isolated) and one sink $t$ (leaving $t_L$ isolated), so $B$ is always disconnected and omitting `top_nodes` raises `nx.AmbiguousSolution`. Antichain extraction requires an alternating-path scan from unmatched left nodes - a standard $O(|V| + |F|)$ derivation, not a built-in NetworkX call.

**SAT / UNSAT decision.**

| Condition | Verdict | Meaning |
|---|---|---|
| $G$ has a cycle | UNSAT (structural) | No valid ordering exists - inherited from T2.1 |
| $G$ is a DAG and $\alpha(G) \le K$ | SAT | A valid $K$-worker assignment exists |
| $G$ is a DAG and $\alpha(G) > K$ | UNSAT (budget) | A valid ordering exists but $K$ workers cannot cover all steps |

---

## 3. Notation

DAG notation ($G$, $n$, $(A,B) \in E$, $\text{topo}(G)$, $N_{\text{ord}}$, $\ell(G)$, `is_dag`) is defined in [`step_precedence` §3](step_precedence.md#3-notation). Additional symbols:

| Symbol | Definition |
|---|---|
| $K$ | Worker budget - maximum number of chains permitted; $K \ge 1$ |
| $\alpha(G)$ | Maximum antichain size; equals $\gamma(G)$ by Dilworth's theorem; $\alpha(G) \ge 1$ for any non-empty $G$ |
| $\gamma(G)$ | Minimum chain cover size; $\gamma(G) = \alpha(G)$ |
| $\mu$ | Maximum matching size in the comparability bipartite graph $B$; $\alpha(G) = \lvert V\rvert - \mu$ |
| $G^*$ | Transitive closure of $G$ - directed graph on $V$ with edge $(u,v)$ iff a directed path from $u$ to $v$ exists in $G$ |
| $B = (V_L \cup V_R, F)$ | Comparability bipartite graph derived from $G^*$ |
| $S$ | Minimum vertex cover of $B$ from Koenig's theorem, $S = (V_L \setminus Z) \cup (V_R \cap Z)$; used to extract $A^*$ (written `C` in `solver.py`) |
| $A^*$ | A maximum antichain - a set of steps realising $\alpha(G)$; the UNSAT certificate |
| $H(G)$ | Height of $G$ - maximum number of vertices on a directed path in $G$: $H(G) = \ell(G) + 1$, where $\ell(G)$ is the edge/hop length from [`step_precedence` §3](step_precedence.md#3-notation) |
| $w_{\text{greedy}}(G)$ | Chain count from deterministic longest-chain peeling on $G^*$ (see [§6](#6-solver-contract)) |
| $U_{\text{triv}}(G)$ | Trivial SAT upper cliff bound for opt-in [Gate 4](../glossary.md) (see [§6](#6-solver-contract)) |
| $L_{\text{triv}}(G)$ | Trivial UNSAT lower cliff bound for opt-in [Gate 4b](../glossary.md) (see [§6](#6-solver-contract)) |
| SAT twin | A DAG with $\alpha(G) \le K$; a valid $K$-worker assignment exists |
| UNSAT twin | A DAG with $\alpha(G) > K$; ordering exists but $K$ workers cannot cover all steps |
| `Antichain_size` | Certified integer output: $\alpha(G)$ |
| `Antichain_members` | Certified list output: the ordered sequence of step names in $A^*$ |
| `Chain_cover` | Certified list output: the partition of $V$ into $\gamma(G)$ chains, each a list of step names in execution order |

---

## 4. Spec fields (theory-specific)

Universal field (`theory`) and certified output fields are defined in [Spec Model Guide](../guides/spec_model_guide.md) and `schemas/parallel_workflow_cover/`. Theory-specific fields:

| Field | Type | Meaning |
|---|---|---|
| `entities` | `[str]` | Inherited from T2.1 - ordered list of step names; vertices $V$ of $G$ |
| `dependencies` | `[[str, str]]` | Inherited from T2.1 - edge list of $G$; each `[A, B]` means $A$ must precede $B$ |
| `workers` | `int` | Worker budget $K \ge 1$; SAT iff $\alpha(G) \le K$ |

The SAT twin sets `workers = alpha(G) + slack` (default `slack = 0`, generalized `slack >= 0`). The UNSAT twin sets `workers = alpha(G) - deficit` via `make_twin(spec, *, deficit=1)` (canonical tightest infeasible budget at `deficit = 1`; integer `deficit >= 1` requiring `alpha(G) - deficit >= 1`). This is the direct analogue of `deadline = CP(G, w) - deficit` in `critical_path_scheduling` (T2.2a) and `capacity = tau(G) - deficit` in `pair_exclusion` (where $\tau(G)$ is the minimum vertex cover size - see [`pair_exclusion` §2](pair_exclusion.md#2-predation-graph)): one targeted scalar change makes the puzzle impossible, and the certificate is local and verifiable without re-running the solver.

**Transitive closure note.** Prose may make implied ordering constraints explicit (if the original spec has $\{A \to B,\, B \to C\}$, an extractor may add $A \to C$). The equivalence check normalises both sides via transitive reduction before comparing edge sets; `workers` is matched by value after reduction (see [§7](#7-equivalence-check)). The comparability bipartite graph $B$ is always built from the transitive closure of $G$ - not from the raw (possibly redundant) edge set - so the matching is computed on the canonical DAG regardless of prose expansion.

---

## 5. UNSAT certificate

**Condition.** $G$ is a DAG (acyclicity confirmed by the prefilter - structural UNSAT via `nx.find_cycle` supersedes this certificate if $G$ contains a cycle) and $\alpha(G) > K$.

**Certificate.** A maximum antichain $A^* = (v_1, v_2, \ldots, v_m)$ with $m = \alpha(G) = K + \delta > K$ (canonical $\delta = 1 \implies m = K + 1$) where no pair $(v_i, v_j)$ is comparable in $G$:

$$\forall\, i \ne j :\quad \text{no directed path from } v_i \text{ to } v_j \text{ or } v_j \text{ to } v_i \text{ exists in } G, \qquad |A^*| = \alpha(G) > K$$

**Verification.** $O(|A^*|(|V| + |E|))$ in `spec_models.py` and `certifying_verifier.py` ([Pattern 2](../glossary.md)): run one DFS per member $m \in A^*$ and verify the reachable set does not intersect $A^*$; confirm $|A^*| > K$. (`verifier.py`, [Pattern 1](../glossary.md), instead precomputes `G_star = nx.transitive_closure(G)` in $O(|V|(|V| + |E|))$ and checks all $\binom{|A^*|}{2}$ pairs via $O(|A^*|^2)$ edge lookups. Online witness replay in `replay_validator.py` implements [Pattern 3](../glossary.md) via `validate_witness`.) No solver call required - the certificate is self-contained. Both `spec_models.py` and the verifiers (`verifier.py`, `certifying_verifier.py`) validate general `len(members) > workers` to support multi-deficit UNSAT twins ($\delta \ge 1$).

**Relationship to T2.1 structural UNSAT.** The directed cycle certificate is the T2.1 UNSAT and is detected by the prefilter before the T2.2b solver runs. The T2.2b puzzle specifically targets the budget case: the DAG is structurally valid and a topological ordering exists, but $K$ workers cannot cover all steps simultaneously. A model that finds a valid ordering without checking the worker constraint has not solved the puzzle.

**Boundary cases.**

| Condition | Certificate |
|---|---|
| Minimal budget UNSAT: $n = 2$ independent steps, $K = 1$ | $A^* = \{v_1, v_2\}$, $\alpha(G) = 2 > 1$; tightest domain-valid UNSAT instance under $K \ge 1$. (For $n = 1$, $\alpha(G) = 1$, so no budget UNSAT twin exists within the valid domain.) |
| $\alpha(G) = K + 1$ | Tightest infeasible case - canonical UNSAT twin configuration (`deficit = 1`) |
| $\alpha(G) = K + \delta$ ($\delta \ge 1$) | Multi-deficit UNSAT twin (`make_twin(spec, deficit=delta)`, requiring $K \ge L_{\text{triv}}(G)$ for [Gate 4b](../glossary.md) non-triviality) |
| $A^*$ consists entirely of sources | $\lvert A^*\rvert$ steps with no in-edges and no paths between them; comparability check is trivially $O(\lvert A^*\rvert^2)$ |

**Worked example.** Three steps in a fan-in: $A \xrightarrow{} C$, $B \xrightarrow{} C$. No path between $A$ and $B$.

$\alpha(G) = 2$ (antichain $\{A, B\}$). Matching: the bipartite graph has edges $F = \{(A_L, C_R),\, (B_L, C_R)\}$; max matching size $\mu = 1$; $\alpha(G) = 3 - 1 = 2$. SAT twin: $K = 2$ (Worker 1 handles $A \to C$, Worker 2 handles $B$ alone - or symmetrically). Canonical UNSAT twin: $K = 1$. Certificate: $\{A, B\}$, $|A^*| = 2 > 1$. Verification: confirm no path $A \to B$ or $B \to A$ in $G$; $|A^*| = 2 > K = 1$. $\checkmark$

---

## 6. Solver contract

| Case | Algorithm | Certified outputs |
|---|---|---|
| SAT | `nx.transitive_closure` -> bipartite matching -> Dilworth chain decomposition + `nx.topological_sort` | `Antichain_size`, `Antichain_members`, `Chain_cover`, `Order` |
| UNSAT - budget | `nx.transitive_closure` -> bipartite matching -> alternating-path antichain extraction | `Antichain_size`, `Antichain_members`, `unsat_certificate: {"type": "antichain", "members": ..., "proof": ...}`; solver `formal_record` also includes `unsat_reason: "budget_exceeded"` |
| UNSAT - structural | `nx.find_cycle` (prefilter catches before solver) | `unsat_certificate: {"type": "cycle", "cycle": ..., "proof": ...}`; solver `formal_record` also includes `unsat_reason: "cycle"` |

`Antichain_size` and `Antichain_members` are emitted in both SAT and UNSAT-budget cases - the antichain is the key certified output regardless of outcome. `Chain_cover` and `Order` are emitted only on SAT (a valid assignment confirming the schedule is feasible). In `CertifiedParallelWorkflowCoverSpec` (`extra="forbid"`), `unsat_reason` is not a permitted field (only `ParallelWorkflowCoverUnitResult` and raw `formal_record` carry it), and `cycle` is always nested at `unsat_certificate["cycle"]`.

**Invariant 2 note.** The solver is pure NetworkX: `nx.transitive_closure`, `nx.bipartite.maximum_matching`, `nx.topological_sort`, `nx.find_cycle`. No Z3, no BFS beyond standard graph traversal. T2.2b satisfies [Invariant 2](../glossary.md) (one of the suite's [Admission invariants](../design_rationale.md#admission-criteria-and-distinctness-guard)) at both [Level 1 and Level 2](../glossary.md).

**[Cliff interface](../glossary.md), opt-in [Gate 4](../glossary.md), & greedy-trap synthesizer.** `ParallelWorkflowCoverTheory.has_scalar_bound()` returns `True`, and `scalar_bound(spec) = spec["workers"]`. `trivial_sat_bound(spec)` computes:

$$U_{\text{triv}}(G) = \min\!\big(|V| - H(G) + 1,\; w_{\text{greedy}}(G)\big)$$

where $H(G) = \ell(G) + 1$ is the height of $G$ (maximum number of vertices on a directed path in $G$, with $\ell(G)$ the edge/hop length defined in [`step_precedence` §3](step_precedence.md#3-notation)) and $w_{\text{greedy}}(G)$ is the number of chains produced by deterministic longest-chain peeling on the transitive closure $G^*$: repeatedly find a longest directed path via dynamic programming over a lexicographical topological sort (`nx.lexicographical_topological_sort` keyed by `str`), remove its vertices from the remaining graph, and increment the chain count until no vertices remain (the vertex count of the first removed path equals $H(G)$). `trivial_unsat_bound(spec)` computes $L_{\text{triv}}(G) = \max(2, |\text{sources}(G)|, |\text{sinks}(G)|)$ if $\alpha(G) \ge 3$ else $1$. Opt-in Gate 4 enforces $\alpha(G) \le K_{\text{SAT}} < U_{\text{triv}}(G)$ and $L_{\text{triv}}(G) \le K_{\text{UNSAT}} < \alpha(G)$.

`synthesize` and `synthesize_pair` accept `*, target_antichain_size: int | None = None, slack: int = 0, deficit: int = 1, check_nontriviality: bool = False`. At the default settings (`slack = 0`, `deficit = 1`, `check_nontriviality = False`), synthesis uses random-DAG sampling or baseline targeted construction. When `slack > 0`, `check_nontriviality = True`, or (in targeted mode) `deficit > 1`, synthesis uses a planted multi-chain greedy-trap construction that combines nested width-2 trap pairs (depths 0, 1, or 2 using 2, 6, or 14 nodes respectively) with a universal source/sink bottleneck whenever $\alpha(G) \ge 3$. `synthesize_pair(..., randomize_trap_shape=True)` varies that construction, so that counts such as the widest level or the largest degree do not equal $\alpha(G)$; training batches use it (`generators/parallel_workflow_cover/randomized_trap.py`). (Code mapping: `theories/parallel_workflow_cover/solver.py` and `generators/parallel_workflow_cover/backward_synthesizer.py`.)

**Port naming (MacroDAG interface).** Following the port schema in `theories/interlock_registry.py` (see [MacroDAG slug / port syntax](../glossary.md) and [MacroDAG Guide](../guides/macro_dag_guide.md#slug-format); `T2.2b` needs no [`formal_record_key`](../glossary.md) alias because its out-port names match its `formal_record` dict keys directly):
- Out-ports (UpperSnakeCase): `Antichain_size` (int), `Antichain_members` (list), `Chain_cover` (list), `Order` (list - topological ordering)
- In-ports (snake_case): `workers` (int), `entities` (list), `dependencies` (list)

**Active inject contracts (including `T2.2b -> T1.1`).** The certified `Antichain_size` out-port feeds downstream `bipartite_vertex_cover` units across 4 `configs/macro_dag/` configs (`antichain_cover_t22b_t11_t12_synth.json`, `chain4_t31_t22b_t11_t12b.json`, `diamond_t22b_t11_t21_t22a.json`, `fan_out_t22b_t11_t12b.json`). Dilworth's theorem can be proved constructively via reduction to Koenig matching on the comparability bipartite graph (Fulkerson 1956); passing `Antichain_size` from `T2.2b` to the vertex-cover budget parameter `k` of `T1.1` (typed with `Dimension.SPATIAL_CAPACITY`) couples the two theories via this shared min-max duality framework, making `T2.2b.Antichain_size -> T1.1.k` a structurally grounded injection rather than an arbitrary parameter pass. This direction complements T1->T2 inject contracts such as `T1.2.Min_solution_steps -> T2.2a.deadline` (`budget_t12_t22a.json`, `linear_min_t12_t22a.json`). `Antichain_members` is a companion `ENTITY_SET` port actively injected into `entities` of `T2.1` (`diamond_t22b_t11_t21_t22a.json`) and `T2.2a` (`hourglass_t31_t11_t22b_t22a_t12b.json`); it cannot target `T1.1`, which uses `vertices` (entity-set projection in `theories/interlock.py` supports only `entities` and `objects`; code mapping: `_inject_entity_set`).

---

## 7. Equivalence check

The [equivalence check](../glossary.md) verifies whether an LLM-extracted spec (`spec_extr`) represents the same puzzle as the original spec (`spec_orig`) after prose rendering and extraction.

It extends the T2.1 equivalence check (entity-set equality + edge-set equality after transitive reduction - see [`step_precedence` §7](step_precedence.md#7-equivalence-check)) with one additional scalar check:

1. **Entity-set equality** - same step names. (T2.1)
2. **Edge-set equality after transitive reduction** - same partial order. (T2.1)
3. **Worker budget equality** - $K_{\text{orig}} = K_{\text{extr}}$.

No solver in the gate - all three checks are structural or scalar comparisons. A spec passing checks 1-2 but failing 3 defines a different resource allocation problem: same topology, different capacity constraint.

```python
def _spec_valid(spec: object) -> bool:
    """Return True iff spec passes schema validation, has no self-loops, and is a DAG."""
    try:
        if not isinstance(spec, dict):
            return False
        _validate_spec_schema(spec)
        for u, v in spec["dependencies"]:
            if u == v:
                return False
        G = build_dependency_graph(spec)
        return nx.is_directed_acyclic_graph(G)
    except (TypeError, KeyError, ValueError):
        return False


def equivalence_check(spec_orig: dict, spec_extr: dict) -> bool:
    """Entity-set, transitively reduced edge-set, and worker budget equality check."""
    if not _spec_valid(spec_orig) or not _spec_valid(spec_extr):
        return False
    if set(spec_orig["entities"]) != set(spec_extr["entities"]):
        return False
    G_orig = build_dependency_graph(spec_orig)
    G_extr = build_dependency_graph(spec_extr)
    if set(nx.transitive_reduction(G_orig).edges()) != set(
        nx.transitive_reduction(G_extr).edges()
    ):
        return False
    return spec_orig["workers"] == spec_extr["workers"]
```

Note: `_spec_valid`'s DAG guard prevents `nx.transitive_reduction` from raising `nx.NetworkXError` on cyclic `DiGraph` inputs.

**Why check 3 is not absorbed by the graph gate.** Two specs with identical DAG structure but different worker budgets have the same $\alpha(G)$ but different SAT/UNSAT outcomes. They are distinct puzzles. The equivalence check must reject them even though they share the same topology.

**Note on duration-free structure.** Unlike T2.2a, the T2.2b gate requires no duration equality check - `parallel_workflow_cover` carries no step weights. The three-check gate (entity-set, edge-set, scalar budget) is the minimal gate for this theory. The gate code is structurally identical to T2.2a's gate with `workers` substituted for `deadline` and the duration loop omitted.

---

## References

- **Dilworth (1950):** Dilworth, R. P. (1950). A decomposition theorem for partially ordered sets. *Annals of Mathematics*, 51(1), 161–166.
- **Fulkerson (1956):** Fulkerson, D. R. (1956). Note on Dilworth's decomposition theorem for partially ordered sets. *Proceedings of the American Mathematical Society*, 7(4), 701–702.
