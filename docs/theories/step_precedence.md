# `step_precedence` — Theory Reference (T2.1)

Mathematical object, theorems, solver contracts, and pipeline integration for the `step_precedence` theory.

For implementation steps see [Theory Guide](../guides/theory_implementation_guide.md), [Spec Model Guide](../guides/spec_model_guide.md), [Verifier Patterns Guide](../guides/verifier_patterns_guide.md), and [MacroDAG Guide](../guides/macro_dag_guide.md). For canonical terminology see [Glossary](../glossary.md). For exported JSON schemas see `schemas/step_precedence/`. For pipeline architecture see [Architecture](../architecture.md).

---

## 1. Model

`step_precedence` (`T2.1`) is the [Level 1](../glossary.md) atomic basis theory for directed precedence: each instance is paired as a [SAT/UNSAT twin](../glossary.md) (one acyclic solvable graph vs. one cyclic impossible variant) after a fast prefilter screens structural validity and optional synthesis bounds.

A set of **steps** $V$ must be executed in a sequence that respects a set of **precedence constraints**: if step $A$ must precede step $B$, then $A$ must appear earlier in any valid execution order. A **valid ordering** is a complete linear sequence of all steps satisfying every constraint. The **puzzle** is to find a valid ordering. The **UNSAT twin** introduces one additional constraint that closes a cycle - an impossible requirement where $A$ must precede $B$ must precede $\cdots$ must precede $A$.

---

## 2. Dependency graph

The precedence constraints are encoded in a directed graph.

**Definition.** Let $V$ be the set of steps and $E \subseteq V \times V$ the set of precedence constraints. The **dependency graph** $G = (V, E)$, where edge $(A, B) \in E$ denotes that step $A$ must be completed before step $B$ begins.

$G$ must be a **directed acyclic graph (DAG)** for the puzzle to be solvable. This is the structural SAT condition, not a modelling convenience:

| Component | Requires acyclicity |
|---|---|
| Topological sort | Exists if and only if $G$ is a DAG; `nx.topological_sort` raises on cyclic input |
| Valid execution order | Guaranteed by any DAG; no valid ordering exists for any cyclic graph |
| UNSAT certificate | A directed cycle is the compact local proof of impossibility |

The structural acyclicity check (`nx.is_directed_acyclic_graph`) runs in $O(|V| + |E|)$. In `theories/step_precedence/prefilter.py`, `prefilter(spec)` validates `semantics` (`validate_semantics`), unique hashable `entities`, valid 2-element non-self-loop `dependencies`, DAG acyclicity, and optional synthesis target bounds (`target_n` and `target_N_ord` compatibility via longest-path and isolated-vertex factorial bounds). Non-DAG or target-incompatible candidates are rejected before any solver call.

**Topological sort.** A **topological ordering** of $G$ is a linear sequence $(v_1, v_2, \ldots, v_n)$ of all steps such that for every edge $(A, B) \in E$, step $A$ appears before step $B$:

$$\text{topo}(G) = (v_1, v_2, \ldots, v_n) \quad \text{s.t.} \quad (A, B) \in E \;\Rightarrow\; \text{pos}(A) < \text{pos}(B)$$

A topological ordering exists if and only if $G$ is a DAG. The number of distinct valid orderings, $N_{\text{ord}}$, is the puzzle's solution count, capped at `N_ORD_CAP = 10_000` (`N_ORD_CAP_STR = ">10000"` in `theories/step_precedence/constants.py`).

**UNSAT certificate.** A directed cycle $C = (v_1 \to v_2 \to \cdots \to v_k \to v_1)$ in $G$ is a compact certificate of impossibility: no linear ordering can simultaneously satisfy every edge in $C$. `nx.find_cycle` locates one in $O(|V| + |E|)$.

---

## 3. Notation

| Symbol | Definition |
|---|---|
| $G = (V, E)$ | Dependency graph ($V$ = steps, $E$ = directed precedence edges) |
| $n = \lvert V \rvert$ | Number of steps |
| $(A, B) \in E$ | Step $A$ must be completed before step $B$ begins |
| DAG | Directed acyclic graph; the structural SAT condition for $G$ |
| $\text{topo}(G)$ | A valid topological ordering of $G$ |
| $N_{\text{ord}}$ | Number of distinct valid topological orderings of $G$ (exact int $\le 10{,}000$, or `">10000"` when `N_ORD_CAP = 10_000` is exceeded) |
| $\ell(G)$ | Longest directed path edge (hop) count in $G$ (maximum number of edges on a directed path; distinct from vertex count $\ell(G) + 1$ and from weighted critical path $CP(G, w)$ in T2.2a) |
| $\text{pos}(v)$ | Index of step $v$ in a topological ordering $(v_1, \ldots, v_n)$; $\text{pos}(v_i) = i$ |
| SAT twin | A DAG spec; admits at least one valid ordering |
| UNSAT twin | The same spec with one added back-edge that closes a directed cycle |
| `is_dag` | True iff $G$ contains no directed cycle |

**Notation note.** The symbol $P$ is overloaded in [§5](#5-dag-topology-and-puzzle-properties): it denotes the strict partial order relation set in the proof sketch ($P \cup \{(u, v)\}$), the path graph $P_n$ in the Boundary cases table, and (in `critical_path_scheduling`) a directed path. The order-theoretic operators $\prec$ (strict order), $\parallel$ (parallel composition), and $\cdot$ (series composition) are standard and used without further definition.

---

## 4. Spec fields (theory-specific)

Authoring fields (`StepPrecedenceSpec` in `theories/step_precedence/spec_models.py`, schema `schemas/step_precedence/step_precedence_spec.json`):

- **Base field:** `theory` (`"step_precedence"`).
- **Theory-specific & semantic fields:**

| Field | Type | Meaning |
|---|---|---|
| `entities` | `list[str]` (`min_length=1`) | Ordered list of unique step names; these are the vertices $V$ of $G$ |
| `dependencies` | `list[list[str]]` | Directed edge list of $G$; each `[A, B]` means step $A$ must precede step $B$ |
| `semantics` | `StepPrecedenceSemantics` (optional) | Operational semantics disambiguation: `dependency_direction: "prerequisite_before_dependent"`, `strict_total_order: True` (defaulted when omitted; validated fail-fast by `valid_state.validate_semantics`) |

Certified fields (`CertifiedStepPrecedenceSpec` in `theories/step_precedence/spec_models.py`, schema `schemas/step_precedence/certified_puzzle_spec.json`, which enforces single-verdict mutual exclusivity via `sat: StrictBool`; bare [MacroDAG](../glossary.md) unit output validated by `StepPrecedenceUnitResult`, which uses `is_dag: StrictBool` with no `sat` field): SAT entries carry `N_ord`, `Order`, `longest_path_hops`, and `sat_certificate: "SAT"` (`unsat_certificate: None`); UNSAT entries carry `unsat_certificate` (`type: "cycle"`, `cycle: [[u, v], ...]`, `proof`) and set `N_ord`, `Order`, `longest_path_hops`, and `sat_certificate` to `None`. Optional catalog metadata includes `name`, `n`, `twin_path`, `unsat_twin` (`StepPrecedenceSpec`), and `solver_agreement`.

**Transitive closure note.** Prose sources often make implied constraints explicit - if the original spec has edges $\{A \to B,\, B \to C\}$, an extractor may add the implied edge $A \to C$. Both represent the same partial order. For acyclic specs, `StepPrecedenceTheory.equivalence_check` in `theories/step_precedence/solver.py` normalises both sides via `nx.transitive_reduction` before comparison (see [§7](#7-equivalence-check)). **Open gap for cyclic UNSAT twins:** `equivalence_check` guards with `nx.is_directed_acyclic_graph` and returns `False` if either spec is cyclic (since `nx.transitive_reduction` is undefined on cyclic graphs and transitive closure collapses distinct cycle orientations). Sound equivalence checking for cyclic T2.1 UNSAT twins remains unimplemented.

---

## 5. DAG topology and puzzle properties

The dependency graph's topology simultaneously determines three puzzle properties: whether a valid ordering exists (the SAT condition), how many valid orderings exist ($N_{\text{ord}}$), and how constrained the execution is ($\ell(G)$, the longest directed path edge (hop) count — distinct from vertex count and from the weighted critical path $CP(G, w)$ in [`critical_path_scheduling`](critical_path_scheduling.md#2-critical-path)).

**Structural patterns.** Seven recurring shapes, each producing a distinct puzzle character:

| Pattern | Graph shape | $N_{\text{ord}}$ | $\ell(G)$ | Puzzle character |
|---|---|---|---|---|
| Antichain | $E = \emptyset$; no constraints | $n!$ | 0 | All orderings valid; trivial |
| Linear chain | $v_1 \to v_2 \to \cdots \to v_n$ | 1 | $n - 1$ | Unique solution; deterministic |
| Fan-out | $a \to \{b_1, \ldots, b_k\}$ | $(n-1)!$ | 1 | Root fixed, leaves freely ordered |
| Fan-in | $\{a_1, \ldots, a_k\} \to d$ | $(n-1)!$ | 1 | Sink fixed, sources freely ordered |
| Diamond | $a \to \{b, c\} \to d$ | 2 | 2 | Two valid orderings ($abcd$, $acbd$); symmetric choice |
| N-shape | $u_1 \to v_1 \leftarrow u_2 \to v_2$ | 5 | 1 | Asymmetric entanglement; minimal non-series-parallel DAG |
| Hourglass | $\{a_1, a_2\} \to m \to \{b_1, b_2\}$ | 4 | 2 | Cut vertex $m$; mandatory phase separation between two free sub-sequences |

The five patterns antichain through diamond are **series-parallel**: they can be built by series and parallel composition of single elements. The **N-shape** is the minimal forbidden subposet: a finite poset is series-parallel iff it contains no induced subposet isomorphic to the 4-element $N$ (Valdes, Tarjan & Lawler 1979, Theorem 4; Rival 1986 is an expository treatment). Note that $N$ has three comparabilities ($u_1 < v_1$, $u_2 < v_1$, $u_2 < v_2$) and must not be confused with $\mathbf{2}+\mathbf{2}$ (two disjoint 2-element chains, 2 comparabilities), which is series-parallel and characterises interval orders. The Hourglass is series-parallel ($((a_1 \parallel a_2) \cdot m \cdot (b_1 \parallel b_2))$), but its cut vertex creates a qualitatively different puzzle constraint and warrants its own entry.

**Unique ordering condition.** $N_{\text{ord}} = 1$ iff the transitive reduction of $G$ is a Hamiltonian path - a directed path visiting every vertex exactly once (i.e., $G$ defines a total order). Equivalently: every pair of steps is comparable - for every $A, B \in V$, either $A$ must precede $B$ or $B$ must precede $A$ in the unique valid ordering. The generator supports arbitrary `target_N_ord` integers or `[lo, hi]` ranges (as well as `">10000"`), while MacroDAG `T2.1 -> T2.2a` calibration pins `target_N_ord = 1` for deterministic single-answer linear chains.

*Proof sketch.* ($\Rightarrow$) If $N_{\text{ord}} = 1$, all pairs of vertices must be comparable in the transitive closure: if an incomparable pair $\{u, v\}$ existed, then both $P \cup \{(u, v)\}$ and $P \cup \{(v, u)\}$ would be valid acyclic extensions (each extends to a strict partial order under transitive closure) - introducing either edge cannot create a cycle, since $u$ and $v$ are incomparable (a cycle would require $v \prec u$ or $u \prec v$, contradicting incomparability); extending each to a linear order yields two distinct topological sorts, contradicting $N_{\text{ord}} = 1$. Hence $G$ induces a total order, whose unique transitive reduction is a directed Hamiltonian path. (A total order $v_1 \prec v_2 \prec \cdots \prec v_n$ has covering relations $(v_i, v_{i+1})$ only; removing all transitively implied edges leaves exactly this chain, which is a directed Hamiltonian path.) ($\Leftarrow$) A Hamiltonian path $v_1 \to v_2 \to \cdots \to v_n$ fixes $\text{pos}(v_i) = i$ for all $i$; no other ordering can satisfy all the edges. $\square$

**Boundary cases.**

| $G$ | $N_{\text{ord}}$ | $\ell(G)$ | Notes |
|---|---|---|---|
| $E = \emptyset$ (antichain) | $n!$ | 0 | No constraints; always SAT; no puzzle |
| $P_n$ (path graph, total order) | 1 | $n - 1$ | Unique answer; no UNSAT twin without adding a back-edge |
| Diamond ($n = 4$) | 2 | 2 | Symmetric choice between two interchangeable steps |
| N-shape ($n = 4$) | 5 | 1 | Minimal non-series-parallel; asymmetric constraint topology |
| Hourglass ($n = 5$) | 4 | 2 | Phase separation at cut vertex |
| Transitive $K_3$ ($n = 3$, edges $A \to B$, $B \to C$, $A \to C$) | 1 | 2 | Total order on 3 steps; $A \to C$ is the transitive closure edge |
| Cyclic $C_2$ ($n = 2$, edges $A \to B$, $B \to A$) | 0 | - | No valid ordering exists; minimal directed cycle in simple digraphs (matches `min_length=2` in `UnsatCertificate` and `make_twin`) |
| Cyclic $C_3$ ($n = 3$, edges $A \to B$, $B \to C$, $C \to A$) | 0 | - | No valid ordering exists; 3-cycle (shares undirected skeleton with transitive $K_3$) |
| General DAG | $1 \le N_{\text{ord}} \le n!$ | $0 \le \ell \le n - 1$ | - |

The transitive $K_3$ and cyclic $C_3$ share an identical undirected skeleton (3 nodes, 3 edges). A single edge direction flip - reversing $A \to C$ to $C \to A$ - takes the puzzle from the most deterministic possible SAT case ($N_{\text{ord}} = 1$) to an impossible one ($N_{\text{ord}} = 0$). This is the sharpest adversarial pair the theory produces: graph density and undirected structure are identical; only edge orientation changes the outcome.

**Note on $\ell(G)$ scope.** For sequential execution (one step per time unit), all $n$ steps always take exactly $n$ rounds regardless of $\ell(G)$. The quantity $\ell(G) + 1$ (the number of vertices on the longest directed path, matching $CP(G, \mathbf{1})$ under unit weights in [`critical_path_scheduling` §2](critical_path_scheduling.md#2-critical-path)) governs the parallel lower bound - the minimum rounds when independent steps may proceed simultaneously; $\ell(G)$ counts edges (hops), not rounds. In the single-unit solver, $N_{\text{ord}}$ is the primary structural invariant, while `longest_path_hops` ($\ell(G)$) is recorded in `formal_record` and wired as the `Longest_path_hops` MacroDAG out-port (e.g., `T2.1.Longest_path_hops -> T2.2a.deadline`; see [MacroDAG slug syntax](../guides/macro_dag_guide.md#slug-format) and [Glossary](../glossary.md)).

**UNSAT back-edge.** The UNSAT twin adds one directed edge $(v_j, v_i)$ where a path $v_i \to \cdots \to v_j$ already exists in $G$, closing a cycle. The minimal perturbation is a single added back-edge $(v_j, v_i)$ on an existing path; the self-contained UNSAT certificate returned by `nx.find_cycle` (and required by `UnsatCertificate`) is the complete closed simple directed cycle `[[u, v], ...]`. This is the direct analogue of setting $C = \tau(G) - 1$ in [`pair_exclusion` §5](pair_exclusion.md#5-capacity-threshold): one targeted structural change makes the puzzle impossible, and the certificate is local and verifiable in $O(\lvert V \rvert + \lvert E \rvert)$.

**Connection to MacroDAG topology.** The same fan-out, fan-in, and diamond patterns appear at two levels in the pipeline: within a single `step_precedence` unit (as shapes in the dependency graph $G$) and across units in the MacroDAG (as routing topologies between certified puzzle units - see [MacroDAG Guide](../guides/macro_dag_guide.md)). The patterns are the same mathematical structure at different scales; the layer determines what is being ordered (steps within a puzzle vs. puzzle units within a chain).

**Excluded patterns.** Four additional topologies appear in the literature but are omitted from the table:

| Pattern | Why excluded |
|---|---|
| $K_{2,2}$ bipartite cross: $\{a_1, a_2\} \to \{b_1, b_2\}$ | Series-parallel; decomposes as $(a_1 \parallel a_2) \cdot (b_1 \parallel b_2)$. $N_{\text{ord}} = 4$, same puzzle character as Hourglass without a cut vertex. Not a distinct canonical motif. |
| Fence (alternating chain): $a_1 \to b_1 \leftarrow a_2 \to b_2 \leftarrow \cdots$ | Generates Euler zigzag numbers ($E_n$: $1, 1, 2, 5, 16, 61, \ldots$; André 1879) for $N_{\text{ord}}$; locally tight, globally loose. Correct structure but not a practical motif at the puzzle scales this theory targets ($n \le 20$). |
| Crown $S_k^0$: $a_i \to b_j$ for all $i \ne j$ | Minimal poset of dimension $k$ for $k \ge 3$; relevant in dimension theory. $N_{\text{ord}} = 48$ for $k=3$. Out of scope for puzzle generation. |
| Parallel chains: $(a_1 \to \cdots \to a_p) \parallel (b_1 \to \cdots \to b_q)$ | Disjoint union of two linear chains; $N_{\text{ord}} = \binom{p+q}{p}$. Representable as an antichain of two chains in the existing vocabulary - not a new canonical motif. |

---

## 6. Solver contract

| Case | Algorithm | Certified outputs |
|---|---|---|
| SAT | `nx.all_topological_sorts(G)` count (capped at `N_ORD_CAP = 10_000` -> `">10000"`) + `nx.topological_sort(G)` + `nx.dag_longest_path_length(G)` | `is_dag: True`, `N_ord`, `Order`, `longest_path_hops`, `sat_certificate: "SAT"`, `unsat_certificate: None` |
| UNSAT | `nx.find_cycle(G)` | `is_dag: False`, `N_ord: None`, `Order: None`, `longest_path_hops: None`, `sat_certificate: None`, `unsat_certificate: {"type": "cycle", "cycle": [[u, v], ...], "proof": ...}` |

**Verification layers and admission invariants:**
`step_precedence` satisfies all four Core Suite [admission invariants](../design_rationale.md#admission-criteria-and-distinctness-guard) (including [Invariant 2](../glossary.md): pure NetworkX and stdlib in the structural core, with no external solver dependency):
- **[Pattern 1](../glossary.md) (`verifier.py`; see [Verifier Patterns Guide](../guides/verifier_patterns_guide.md#pattern-1-multi-solver-consensus-verifierpy)):** `verify(spec, name="spec", require_cert=False)` cross-checks primary NetworkX (`StepPrecedenceTheory.solve`) against stdlib `solver_graphlib.solve_graphlib` (`graphlib.TopologicalSorter` + bitmask DP for `N_ord` + topological DP for `longest_path_hops`) on `sat`, `N_ord`, and `longest_path_hops`, plus $O(|V| + |E|)$ checks on stored `Order`, `N_ord`, `longest_path_hops`, and `unsat_certificate.cycle`.
- **[Pattern 3](../glossary.md) (`replay_validator.py`; see [Verifier Patterns Guide](../guides/verifier_patterns_guide.md#pattern-3-solver-replay-validation-replay_validatorpy)):** `replay_validator(spec, model)` validates `model["Order"]` as a bijection over `entities` respecting all `dependencies` in pure Python (also serving the [Pattern 2](../glossary.md) `Order`-grading role directly without a separate `certifying_verifier.py`).

**Port naming (MacroDAG interface).** Following the port schema in `theories/interlock_registry.py`:
- Out-ports (UpperSnakeCase): `Order` (list - topological ordering; `formal_record` uses key `Order`), `Ordering_count` (int - number of valid topological orderings; [formal_record_key](../glossary.md): "N_ord"), `Longest_path_hops` (int - longest directed path edge (hop) count $\ell(G)$; [formal_record_key](../glossary.md): "longest_path_hops")
- In-ports (snake_case): `entities` (list), `dependencies` (list)

Fan-in constraint: `entities` and `dependencies` are co-dependent (`dependencies` references entity names), so splitting injection across them from independent upstream units causes referential integrity errors without an orchestrator-level join. T2.1 is ineligible as a fan-in sink under the current dyadic scope (see [MacroDAG Guide](../guides/macro_dag_guide.md)).

---

## 7. Equivalence check

The [equivalence check](../glossary.md) verifies whether an LLM-extracted spec (`spec_extr`) represents the same puzzle as the original spec (`spec_orig`) after prose rendering and extraction.

`StepPrecedenceTheory.equivalence_check(spec_orig, spec_extr)` in `theories/step_precedence/solver.py` compares two authoring specs without running the primary solver:

1. **Ingress & semantics validation:** Both specs must pass schema, operational semantics, entity uniqueness/hashability, and dependency endpoint checks; malformed inputs return `False` without raising ([P5](../glossary.md); code: `theories/step_precedence/solver.py:_validate_solver_spec` and `validate_semantics`).
2. **Entity-set equality:** `set(spec_orig["entities"]) == set(spec_extr["entities"])`.
3. **Acyclicity guard:** Both graphs must be DAGs (`nx.is_directed_acyclic_graph`); cyclic specs return `False`.
4. **Partial-order equality:** Compare `set(nx.transitive_reduction(G_orig).edges()) == set(nx.transitive_reduction(G_extr).edges())` so extracted specs that spell out transitively implied edges match the minimal reduction.

```python
def equivalence_check(self, spec_orig: dict, spec_extr: dict) -> bool:
    try:
        for spec in (spec_orig, spec_extr):
            _validate_solver_spec(spec, "equivalence_check")
    except (KeyError, TypeError, ValueError):
        return False

    if set(spec_orig["entities"]) != set(spec_extr["entities"]):
        return False

    try:
        G_orig_raw = build_dependency_graph(spec_orig)
        G_extr_raw = build_dependency_graph(spec_extr)
        if not nx.is_directed_acyclic_graph(G_orig_raw) or not nx.is_directed_acyclic_graph(
            G_extr_raw
        ):
            return False
        G_orig = nx.transitive_reduction(G_orig_raw)
        G_extr = nx.transitive_reduction(G_extr_raw)
    except (KeyError, TypeError, ValueError):
        return False

    return set(G_orig.edges()) == set(G_extr.edges())
```

Sound equivalence checking for cyclic T2.1 UNSAT twins remains an open implementation gap (returning `False` via the DAG guard above).

---

## References

- André, D. (1879). *Développements de séc x et de tang x*. *Comptes Rendus de l'Académie des Sciences*, 88, 965–967. (Relates $\sec x$ and $\tan x$ series coefficients to alternating permutations / Euler zigzag numbers $E_n$, which count linear extensions of fence posets; see [§5](#5-dag-topology-and-puzzle-properties).)
- Rival, I. (1986). *Stories about order and the letter N*. In *Combinatorics and Ordered Sets*, Contemporary Mathematics, Vol. 57, American Mathematical Society. (Expository treatment of $N$-free and series-parallel posets; see [§5](#5-dag-topology-and-puzzle-properties).)
- Valdes, J., Tarjan, R. E., & Lawler, E. L. (1979). *The recognition of series parallel digraphs*. In *Proceedings of the 11th Annual ACM Symposium on Theory of Computing (STOC '79)*, 1–12. DOI: `10.1145/800135.804393`. (Series-parallel digraph recognition and forbidden $N$-subposet characterization, Theorem 4; see [§5](#5-dag-topology-and-puzzle-properties).)
