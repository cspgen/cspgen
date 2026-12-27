# `bipartite_vertex_cover` — Theory Reference (T1.1)

Mathematical object, theorems, solver contracts, and pipeline integration for the `bipartite_vertex_cover` theory.

For implementation steps see [Theory Guide](../guides/theory_implementation_guide.md), [Spec Model Guide](../guides/spec_model_guide.md), [Verifier Patterns Guide](../guides/verifier_patterns_guide.md), and [MacroDAG Guide](../guides/macro_dag_guide.md). For canonical terminology see [Glossary](../glossary.md). For exported JSON schemas see `schemas/bipartite_vertex_cover/`. For pipeline architecture see [Architecture](../architecture.md).

---

## 1. Model

A set of **entities** $V$ is governed by a set of **conflict pairs** $E$ — pairs of entities that cannot both be left unmonitored simultaneously. A **vertex cover** is a set $S \subseteq V$ such that every conflict pair has at least one member in $S$. The puzzle asks: does a vertex cover of size $\le K$ exist? A SAT/UNSAT [twin pair](../glossary.md) pairs two specs sharing the same conflict graph $G$ whose budgets sit on opposite sides of $\tau(G)$, while a structural **prefilter** rejects non-bipartite inputs in $O(\lvert V \rvert + \lvert E \rvert)$ before any solver runs. The canonical **UNSAT twin** (`deficit = 1`) sets $K = \tau(G) - 1$, where $\tau(G)$ is the minimum cover size — one below the structural threshold (generalized via `make_twin(spec, *, deficit=1)` to any integer $K = \tau(G) - \delta$ with $1 \le \delta \le \tau(G)$). No cover of that size exists, and the certificate is the maximum matching that proves it.

This is the [Level 1](../glossary.md) kernel underlying [`pair_exclusion`](pair_exclusion.md#1-model) (T1.2). The river-crossing state-space search is removed; only the static Koenig question remains: *is the minimum vertex cover $\le K$?*

---

## 2. Conflict graph

The conflict pairs are encoded in an undirected graph.

**Definition.** Let $V$ be the set of entities and $E \subseteq \binom{V}{2}$ the set of conflict pairs. The **conflict graph** $G = (V, E)$.

$G$ must be **bipartite**. Removing bipartiteness breaks all downstream components:

| Component | Requires bipartite $G$ |
|---|---|
| $\tau(G)$ computation | Koenig's theorem; vertex cover is NP-hard on general graphs |
| UNSAT certificate | Maximum matching of size $\tau(G)$ — Koenig duality; no analogue for general graphs |

A non-bipartite conflict graph defines a distinct theory (vertex cover in general graphs is NP-hard; the admission criteria exclude it). The generator rejects non-bipartite candidates in $O(\lvert V \rvert + \lvert E \rvert)$ before any solver call.

**Minimum vertex cover $\tau(G)$.** A **vertex cover** of $G$ is a set $S \subseteq V$ such that every edge has at least one endpoint in $S$. The **minimum vertex cover** is:

$$\tau(G) = \min_{\substack{S \subseteq V \\ S \text{ is a vertex cover}}} \lvert S \rvert$$

**Maximum matching $\nu(G)$.** A **matching** of $G$ is a set $M \subseteq E$ of pairwise vertex-disjoint edges. The **maximum matching** is:

$$\nu(G) = \max_{\substack{M \subseteq E \\ M \text{ is a matching}}} \lvert M \rvert$$

**Koenig's theorem.** For bipartite $G$:

$$\tau(G) = \nu(G)$$

*Proof sketch.* $\tau(G) \ge \nu(G)$: any vertex cover must include at least one endpoint from each matching edge; since matching edges are vertex-disjoint, the cover has size $\ge \lvert M \rvert$ for any matching $M$, hence $\ge \nu(G)$. $\tau(G) \le \nu(G)$: given a maximum matching of bipartite $G$, the Koenig–Egerváry construction (BFS from unmatched vertices over alternating paths to partition $V$ into the minimum cover) derives a vertex cover of the same size; the construction is not reproduced here. $\square$

A maximum matching and a minimum vertex cover of size $\tau(G)$ can be found in sequence: Hopcroft-Karp ($O(\lvert E \rvert \sqrt{\lvert V \rvert})$) finds $M^*$; the Koenig–Egerváry post-processing step ($O(\lvert V \rvert + \lvert E \rvert)$) derives $S^*$ from $M^*$. The overall bound is $O(\lvert V \rvert + \lvert E \rvert \sqrt{\lvert V \rvert})$.

**SAT / UNSAT decision.**

| Condition | Verdict |
|---|---|
| $\tau(G) \le K$ | SAT — a cover of size $\le K$ exists (minimum cover has size $\tau(G)$) |
| $\tau(G) > K$ | UNSAT — no cover of size $\le K$ exists |

---

## 3. Notation

| Symbol | Definition |
|---|---|
| $G = (V, E)$ | Conflict graph ($V$ = entities, $E$ = conflict pairs) |
| $n = \lvert V \rvert$ | Number of entities |
| $\tau(G)$ | Minimum vertex cover size of $G$ (= $\nu(G)$ by Koenig) |
| $\nu(G)$ | Maximum matching size of $G$ |
| $K$ | Cover budget — maximum permitted cover size |
| $S^*$ | A minimum vertex cover of $G$, $\lvert S^* \rvert = \tau(G)$ |
| $M^*$ | A maximum matching of $G$, $\lvert M^* \rvert = \nu(G) = \tau(G)$ |
| SAT twin | $K = \tau(G) + s$ ($s \ge 0$, canonical $s = 0$); a cover of size $\le K$ exists |
| UNSAT twin | $K = \tau(G) - \delta$ ($1 \le \delta \le \tau(G)$, canonical $\delta = 1$: $K = \tau(G) - 1$); an infeasible budget |
| `nx.is_bipartite(G)` | True iff $G$ is 2-colorable; the structural SAT precondition (prefilter check, not a schema or `formal_record` field) |

---

## 4. Spec fields (theory-specific)

Universal field (`theory`) and certified output fields are defined in [Spec Model Guide](../guides/spec_model_guide.md) and `schemas/bipartite_vertex_cover/`. Theory-specific fields:

| Field | Type | Meaning |
|---|---|---|
| `vertices` | `[str]` (`minItems: 2`) | List of unique vertex names; the vertices $V$ of $G$ |
| `edges` | `[[str, str]]` | Edge list of $G$; each `[u, v]` is an unordered conflict pair |
| `k` | `int` ($\ge 0$) | Cover budget $K$; SAT iff $\tau(G) \le K$ |

The SAT twin uses `k = tau(G) + slack` (default `slack = 0`). The UNSAT twin via `make_twin(spec, *, deficit=1)` uses `k = tau(G) - deficit` (canonical tightest infeasible twin at `deficit = 1`, general `0 <= k < tau(G)`). Both `spec_models.py` and the verifiers (`verifier.py`, `certifying_verifier.py`) enforce general `k < tau`. This mirrors the [`pair_exclusion`](pair_exclusion.md#4-spec-fields-theory-specific) pattern structurally: in T1.2, `capacity` is the boat's crossing cargo limit; in T1.1, `k` is the vertex cover size budget. The Koenig threshold is the same structural object in both theories.

---

## 5. Koenig's theorem and structural properties

**Min-Max duality.** Koenig's theorem is a Min-Max duality theorem: the minimum of one combinatorial quantity (vertex cover) equals the maximum of another (matching). This is the same structural pattern as LP duality over the bipartite incidence matrix, which is totally unimodular — guaranteeing that the LP relaxation of the vertex cover problem always has an integer optimal solution on bipartite graphs. On non-bipartite graphs, fractional solutions exist and the LP relaxation does not certify integrality; NP-hardness follows.

**UNSAT certificate.** A maximum matching $M^*$ with $\lvert M^* \rvert \ge K + 1$ is a compact certificate that no vertex cover of size $\le K$ exists (`unsat_certificate` with `type: "matching"`, `matching` list of `[u, v]` pairs, `tau`, `proof`, `argument`, accompanied by `Max_matching`). Verification: (a) each pair in `matching` is an edge of $G$; (b) all pairs in `matching` are vertex-disjoint; (c) $\lvert \mathtt{matching} \rvert = \tau > k$ (note: `nx.bipartite.maximum_matching` internally returns a symmetric dict `{u: v, v: u}` of length $2\lvert M^* \rvert$, which the solver normalizes into `[u, v]` pairs). Inference: since any vertex cover must include at least one distinct endpoint from each edge of $M^*$ (matching edges are vertex-disjoint), every vertex cover has size $\ge \lvert M^* \rvert \ge K + 1 > K$. Cost: $O(\lvert M^* \rvert)$. This soundness argument uses only the universal weak inequality $\tau(G) \ge \nu(G)$; bipartiteness is not required for UNSAT soundness.

**SAT certificate.** The certified outputs `Vertex_cover` (list), `Max_matching` (list of `[u, v]` pairs), `tau` (int), and `sat_certificate` (`"SAT"` in bare solver `formal_record`, or `{"type": "vertex_cover", "cover": [...], "proof": ...}` in `CertifiedBipartiteVertexCoverSpec`) claim $S^*$ is a minimum vertex cover of size $\tau(G) \le K$. Verification: (a) cover validity — for every edge $(u, v) \in E$, check that $u \in \mathtt{Vertex\_cover}$ or $v \in \mathtt{Vertex\_cover}$; cost $O(\lvert E \rvert)$ with a hash set; (b) feasibility — $\lvert \mathtt{Vertex\_cover} \rvert \le k$; cost $O(1)$; (c) minimality — $\lvert \mathtt{Vertex\_cover} \rvert = \tau(G)$. Minimality cannot be confirmed from `Vertex_cover` alone in $O(\lvert E \rvert)$: it requires cross-checking against an independently computed $\nu(G)$ (by Koenig, $\tau = \nu$) or checking the accompanying `Max_matching` $M^*$ of size $\tau(G)$ via weak duality in $O(\lvert M^* \rvert)$. Without `Max_matching`, a verifier must either re-run Hopcroft-Karp or trust the solver for minimality.

**Independent set complement.** A set $I \subseteq V$ is a **maximum independent set** if no two vertices in $I$ are adjacent and $\lvert I \rvert$ is maximum. By complementation (a set $S$ is a vertex cover iff $V \setminus S$ is an independent set, for any graph):

$$\alpha(G) = n - \tau(G)$$

where $\alpha(G)$ is the maximum independent set size. This identity holds for all graphs, bipartite and non-bipartite alike. On bipartite $G$, $\alpha(G)$ is also computable in $O(\lvert E \rvert \sqrt{\lvert V \rvert})$.

**Structural patterns.**

| Graph type | $\tau(G)$ | $\nu(G)$ | Notes |
|---|---|---|---|
| Empty graph ($E = \emptyset$) | 0 | 0 | No conflicts; empty cover; no UNSAT twin exists |
| Path $P_n$ (n even) | $n / 2$ | $n / 2$ | Alternating cover: every other vertex |
| Path $P_n$ (n odd) | $(n-1)/2$ | $(n-1)/2$ | One unmatched leaf; same Koenig value |
| Complete bipartite $K_{a,b}$ ($a \le b$) | $a$ | $a$ | Cover = the smaller partition class |
| Star $K_{1,m}$ ($m \ge 1$) | 1 | 1 | Hub alone is the minimum cover; special case of $K_{a,b}$ with $a = 1$ |
| Perfect matching ($M = E$) | $\lvert E \rvert$ | $\lvert E \rvert$ | Every edge needs a distinct cover vertex |

*Omitted: cycles $C_n$.* Odd cycles are non-bipartite and excluded by the bipartite precondition. Even cycles $C_{2m}$ are bipartite ($\tau = \nu = m$) but are omitted from the table; they can be included as needed.

**Boundary cases.**

| $\tau(G)$ | Interpretation |
|---|---|
| 0 | Empty conflict graph; trivially SAT at any $K \ge 0$; no UNSAT twin |
| 1 | Star plus isolated vertices ($K_{1,m} \sqcup r K_1$, $m \ge 1, r \ge 0$); hub alone covers all edges; SAT at $K = 1$ |
| $\ge 2$ | General bipartite case; canonical UNSAT twin at $K = \tau(G) - 1$ |

**Connection to [`pair_exclusion`](pair_exclusion.md#5-capacity-threshold) (T1.2).** The structural layer of `pair_exclusion` is exactly T1.1: the predation graph is a bipartite conflict graph, and the prefilter computes $\tau(G)$ via Koenig matching to determine the minimum boat capacity. The condition $C \ge \tau(G)$ in T1.2 is *necessary* (matching T1.1's $K \ge \tau(G)$ with $K = C$), but not sufficient at $C = \tau(G)$ because [Alcuin $> \tau$ deadlocks](../glossary.md) (such as $K_{1,3}$ at $\tau = 1$ and [Csorba §7.2 deadlocks](pair_exclusion.md#6c-unified-deadlock-alcuin--tau-tau-ge-2) at $\tau \ge 2$) are still UNSAT. T1.1 is the static graph question; T1.2 adds the river-crossing state-space search over it.

---

## 6. Solver contract

| Case | Algorithm | Certified outputs |
|---|---|---|
| SAT ($\tau(G) \le k$) | Hopcroft-Karp bipartite matching (`nx.bipartite.maximum_matching`); Koenig alternating-path BFS for the cover | `Vertex_cover` (list of vertex names — minimum vertex cover $S^*$), `Max_matching` (list of `[u, v]` pairs — maximum matching $M^*$), `tau` (int — $\tau(G)$), `sat_certificate` (`"SAT"` in bare `formal_record`; `{"type": "vertex_cover", "cover": [...], "proof": ...}` in certified spec) |
| UNSAT ($\tau(G) > k$) | Hopcroft-Karp bipartite matching (`nx.bipartite.maximum_matching`) | `Max_matching` (list of `[u, v]` pairs — maximum matching $M^*$ of size $\tau(G)$), `tau` (int), `unsat_certificate` (`{"type": "matching", "matching": ..., "tau": ..., "proof": ..., "argument": ...}`), `Vertex_cover: None`, `sat_certificate: None` |

**NetworkX call.** `nx.bipartite.maximum_matching(G, top_nodes=left_nodes)` returns a maximum matching as a symmetric dict `{u: v, v: u}`; a Koenig alternating-path BFS from unmatched vertices in `left_nodes` then derives $S^*$ (implemented in `theories/bipartite_vertex_cover/solver.py:BipartiteVertexCoverTheory._extract_cover`). The `top_nodes` argument (one side of the bipartition) must be supplied explicitly — omitting it from `maximum_matching` causes `nx.bipartite.sets(G)` to be invoked internally, which raises `AmbiguousSolution` for disconnected graphs (e.g., isolated vertices with no edges). The bipartition is obtained from `nx.bipartite.color(G)`, which returns a dict mapping each vertex to 0 or 1 in $O(\lvert V \rvert + \lvert E \rvert)$, handles disconnected graphs correctly, and raises `NetworkXError` on non-bipartite input; `left_nodes` is then `{n for n, c in color.items() if c == 0}`.

**Prefilter — bipartiteness check.** `nx.is_bipartite(G)` runs in $O(\lvert V \rvert + \lvert E \rvert)$ and rejects non-bipartite conflict graphs before the matching algorithm runs. In `solver.py`, `nx.bipartite.color(G)` then provides a valid 2-coloring (`left_nodes` / `right_nodes`) for `nx.bipartite.maximum_matching`.

**[Invariant 2](#8-admission-invariants) note.** The primary solver (`theories/bipartite_vertex_cover/solver.py`) is pure NetworkX throughout — no Z3, no external solver. [Pattern 1](../guides/verifier_patterns_guide.md#pattern-1-multi-solver-consensus-verifierpy) offline consensus (`theories/bipartite_vertex_cover/verifier.py`) cross-checks the primary NetworkX solver against `solver_z3.py` (0/1 ILP via Z3 `Optimize`, orthogonal to matching) and `solver_bf.py` (exhaustive subset enumeration up to `BF_CAP = 15`). [Pattern 2](../guides/verifier_patterns_guide.md#pattern-2-linear-certifying-verification-certifying_verifierpy) (`certifying_verifier.py`) validates certified specs in $O(\lvert V \rvert + \lvert E \rvert)$ pure Python.

**[Cliff interface](../glossary.md), opt-in [Gate 4](../glossary.md), & Connected Split-Cover Construction.** `BipartiteVertexCoverTheory.has_scalar_bound()` returns `True`, `scalar_bound(spec) = spec["k"]`, `trivial_sat_bound(spec)` computes $U_{\text{triv}}(G) = \sum_{C \in \text{cc}(G)} \min(\lvert L_C \rvert, \lvert R_C \rvert)$ (per-component bipartite 2-coloring upper cliff), and `trivial_unsat_bound(spec)` computes $L_{\text{triv}}(G) = \max(1, \nu_{\text{greedy}}(G))$ via deterministic max-degree-sum greedy maximal matching (so [Gate 4b](../glossary.md) implies $K_{\text{UNSAT}} \ge \lceil \tau(G)/2 \rceil$). Opt-in Gate 4 enforces $\tau(G) \le K_{\text{SAT}} < U_{\text{triv}}(G)$ and $L_{\text{triv}}(G) \le K_{\text{UNSAT}} < \tau(G)$. Default synthesis parameters (`unique_cover=False, slack=0, deficit=1, check_nontriviality=False`) preserve the default structural sampling strategy, but IDs and edge presentation are independently permuted (historical seed-to-label output is intentionally not preserved). When `slack > 0` or `check_nontriviality=True`, synthesis uses a connected split-cover construction: partition $L = L_1 \cup L_2$ and $R = R_1 \cup R_2$, place edges in $L_1 \times R_2$ and $R_1 \times L_2$ with zero edges in $L_2 \times R_2$, and add $L_1 \times R_1$ bridges (guaranteed single-component connected when `unique_cover=True` via a Hall-surplus path backbone; when `unique_cover=False`, rare disconnected draws are filtered by `trivial_sat_bound` / [Gate 4a](../glossary.md)). This yields $U_{\text{triv}}(G) = \min(\lvert L \rvert, \lvert R \rvert) = \tau + \text{margin}$ while preserving $\tau = a + b$ and `count_min_vertex_covers == 1` when `unique_cover=True`. *Implementation:* `theories/bipartite_vertex_cover/solver.py` (`_greedy_matching_size`, `BipartiteVertexCoverTheory`) and `generators/bipartite_vertex_cover/backward_synthesizer.py` (`_sample_split_cover_bipartite_graph`, `_synthesize_core`, `synthesize`, `synthesize_pair`).

**Frontier generation.** Use `python -m cspgen synthesize --theory bipartite_vertex_cover --target-tau 10 --seed 77 --frontier`. The opt-in profile enforces Gate 4 and a minimum vertex degree of 3, with both sides strictly larger than the SAT budget. The split-cover sampler keeps a matching of size $\tau$ and adds edges only incident to the planted cover; the solver and gate chain still certify the SAT/UNSAT pair. The two partition sizes can differ. `--min-degree D` independently raises the degree floor (without requiring mixed-side covers unless Gate 4 is requested); with `--frontier` the effective floor is $\max(3,D)$. Mixed-side degree-constrained generation requires `target_tau >= 2 * min_degree` for the planted split; without Gate 4 or slack, `target_tau >= min_degree` suffices. When the CLI target is omitted it defaults to 2 (frontier: at least 10 and above twice the degree floor), increased as necessary for the degree floor. Python callers can use the corresponding `frontier` and `min_degree` keyword arguments in `synthesize` / `synthesize_pair`. The `--check-nontriviality` flag enables Gate 4 without imposing a degree floor. Standalone generation uses randomly permuted neutral IDs and random edge orientation/order. MacroDAG unique-cover suppliers linked to authored fixed ENTITY_SET consumers preserve the canonical cover IDs. Existing catalogs are not regenerated.

**Port naming (MacroDAG interface).** Following the port schema in `theories/interlock_registry.py` (see [MacroDAG slug syntax](../guides/macro_dag_guide.md#slug-format) and [`formal_record_key`](../glossary.md)):
- Out-ports (UpperSnakeCase): `Vertex_cover_size` (int — minimum vertex cover size $\tau(G)$; formal_record_key: "tau"), `Vertex_cover` (list — vertex names in minimum cover), `Max_matching` (list — maximum matching pairs; dim=None, not a scalar inject candidate)
- In-ports (snake_case): `vertices` (list), `edges` (list), `k` (int)

**Active T2.2b $\to$ T1.1 [inject contract](../glossary.md) (Dilworth's theorem).** The `u1:T2.2b.Antichain_size -> u2:T1.1.k` inject contract is active in 4 `configs/macro_dag/` configs (`antichain_cover_t22b_t11_t12_synth.json`, `chain4_t31_t22b_t11_t12b.json`, `diamond_t22b_t11_t21_t22a.json`, `fan_out_t22b_t11_t12b.json`; see [`parallel_workflow_cover` §6](parallel_workflow_cover.md#6-solver-contract)). `T2.1` itself exposes no `Antichain_size` out-port (`theories/interlock_registry.py`); `T2.2b` supplies it via Dilworth's theorem (coupling parallel width $\alpha(G)$ to vertex-cover budget `k`).

---

## 7. Equivalence check

After prose rendering and LLM extraction, the [equivalence check](../glossary.md) verifies that the extracted spec (`spec_extr`) represents the same puzzle as the original spec (`spec_orig`) using vertex-set equality, named edge-set equality, and cover-budget equality (`k`), guarded by schema and bipartiteness validation (`theories/bipartite_vertex_cover/solver.py:_spec_valid`).

1. **[P5](../guides/code_audit_criteria.md#project-specific-invariants) boundary & bipartiteness guard** — verify both specs are valid dicts passing schema validation (unique hashable `vertices`, distinct valid non-self-loop `edges`, non-bool `int` `k >= 0`) and `nx.is_bipartite(G)`, returning `False` cleanly on any malformed or non-bipartite input.
2. **Vertex-set equality** — same vertex names: `set(spec_orig["vertices"]) == set(spec_extr["vertices"])`.
3. **Named edge-set equality** — same conflict structure under the identity bijection: `frozenset(frozenset(e) for e in spec_orig["edges"]) == frozenset(frozenset(e) for e in spec_extr["edges"])`. Vertex names are semantically fixed; `wolf` and `entity_0` are different vertices even in structurally isomorphic graphs. Because check 2 has already confirmed vertex-set equality, named edge-set equality is strictly stronger than `nx.is_isomorphic` — it enforces the identity mapping, not any arbitrary structure-preserving bijection.
4. **Budget equality** — `spec_orig["k"] == spec_extr["k"]`.

No transitive reduction is needed — the conflict graph stores raw edges with no implied-edge expansion; both sides contain exactly the edges specified.

**Why topology + budget alone is insufficient.** Two specs with the same vertex set and $K$ but different edge assignments are different puzzles — the cover identifies which specific vertices must be monitored. A star centred on vertex $A$ and a star centred on vertex $B$ are structurally isomorphic but name distinct vertices as the required monitor. Check 3 catches this drift by comparing named edge sets directly, not graph topology.

```python
def _spec_valid(spec: object) -> bool:
    try:
        if not isinstance(spec, dict):
            return False
        _validate_spec_schema(spec)
        G = nx.Graph()
        G.add_nodes_from(spec["vertices"])
        G.add_edges_from(spec["edges"])
        return nx.is_bipartite(G)
    except (KeyError, TypeError, ValueError):
        return False


def equivalence_check(spec_orig: dict, spec_extr: dict) -> bool:
    if not _spec_valid(spec_orig) or not _spec_valid(spec_extr):
        return False
    if set(spec_orig["vertices"]) != set(spec_extr["vertices"]):
        return False
    edges_orig = frozenset(frozenset(e) for e in spec_orig["edges"])
    edges_extr = frozenset(frozenset(e) for e in spec_extr["edges"])
    if edges_orig != edges_extr:
        return False
    return spec_orig["k"] == spec_extr["k"]
```

No solver in the gate — named edge-set comparison and integer comparison only.

---

## 8. Admission invariants

The Core Suite defines four suite-wide mathematical [admission invariants](../glossary.md) (see [Design Rationale](../design_rationale.md#admission-criteria-and-distinctness-guard); `binary_clause_logic` adds a fifth T3-specific uniqueness admission gate). `bipartite_vertex_cover` satisfies all four. (Separately, `tests/orchestration/test_interlock_registry.py` enforces port-registry parity and `tests/meta/test_code_invariants.py` enforces AST, API-parity, and hygiene rules — not the mathematical admission invariants.)

| Invariant | Requirement | `bipartite_vertex_cover` |
|---|---|---|
| 1. Tractability | $O(V + E)$ or polynomial | Hopcroft-Karp: $O(\lvert E \rvert \sqrt{\lvert V \rvert})$ — polynomial |
| 2. Zero solver dependencies | Primary solver NetworkX only | `nx.bipartite.color`, `nx.bipartite.maximum_matching`, Koenig alternating-path BFS; no Z3 in primary `solver.py` (offline [Pattern 1](../guides/verifier_patterns_guide.md#pattern-1-multi-solver-consensus-verifierpy) `verifier.py` cross-checks with `solver_z3.py` and `solver_bf.py`) |
| 3. Compact UNSAT certificate | Local, structural, polynomial to verify | Maximum matching $M^*$ with $\lvert M^* \rvert \ge K + 1$; $O(\lvert M^* \rvert)$ to verify |
| 4. Isomorphism-based equivalence check | No solver in equivalence check | Named edge-set equality + `k` comparison; no solver dependency |

**On the unoriented edge topology.** T1 is the first fundamental edge topology: **undirected / unoriented** ($A \sim B \iff B \sim A$; coexistence / conflict is symmetric). The Min-Max dual is Koenig's theorem; the UNSAT certificate is a maximum matching. Total unimodularity of the bipartite incidence matrix is the algebraic buffer that keeps T1 tractable under metric extension — adding node weights (T1.2b [`weighted_exclusion`](weighted_exclusion.md#1-model)) or flow capacities stays in P, governed by LP integrality.

---

## References

- Kőnig, D. (1931). *Gráfok és mátrixok* [Graphs and matrices]. *Matematikai és Fizikai Lapok*, 38, 116–119.
- Hopcroft, J. E., & Karp, R. M. (1973). An $n^{5/2}$ algorithm for maximum matchings in bipartite graphs. *SIAM Journal on Computing*, 2(4), 225–231.
- Alcuin deadlock characterization: [`pair_exclusion` References](pair_exclusion.md#references).
- Pipeline contracts & verification: [Theory Guide](../guides/theory_implementation_guide.md) and [Verifier Patterns Guide](../guides/verifier_patterns_guide.md).
