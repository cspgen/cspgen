# `pair_exclusion` — Theory Reference (T1.2)

Mathematical object, theorems, solver contracts, and pipeline integration for the `pair_exclusion` theory.

For the base exclusion model (conflict graph definition, Koenig's theorem, bipartiteness requirement) see [`bipartite_vertex_cover` §1–§2](bipartite_vertex_cover.md#2-conflict-graph). For implementation steps see [Theory Guide](../guides/theory_implementation_guide.md), [Spec Model Guide](../guides/spec_model_guide.md), [Verifier Patterns Guide](../guides/verifier_patterns_guide.md), and [MacroDAG Guide](../guides/macro_dag_guide.md). For canonical terminology see [Glossary](../glossary.md). For exported JSON schemas see `schemas/pair_exclusion/`. For pipeline architecture see [Architecture](../architecture.md).

---

## 1. Model

`pair_exclusion` (`T1.2`) is a [Level 2](../glossary.md) operational composite built on the [Level 1](../glossary.md) `bipartite_vertex_cover` (`T1.1`) conflict-graph model. A carrier (**escort**) ferries non-escort objects $V$ across a river in a boat with cargo capacity $C$. The escort may cross alone (0 objects) or with up to $C$ non-escort objects per crossing. Certain pairs of objects are **incompatible**: they cannot share a bank while the escort is absent. **Predation is suppressed wherever the escort is present** - on the escort's current bank and in the boat. A **state** is valid when no incompatible pair is simultaneously on the unattended bank. The **puzzle** is to move all objects from left to right in fewest crossings.

Each generated instance forms a [**twin pair**](../glossary.md) - a solvable SAT twin and an unsolvable UNSAT twin sharing the same predation graph - with a polynomial-time prefilter rejecting non-bipartite and structurally deadlocked graphs before invoking the solvers. The canonical **UNSAT twin** (`deficit = 1`) reduces capacity by one ($C = \tau(G) - 1$), generalized via `make_twin(spec, *, deficit=1)` to any integer $C = \tau(G) - \delta$ ($0 \le C < \tau(G)$ in `solver.py`/`make_twin`/`UnsatCertificate`, though serialized `CertifiedPuzzleSpec`, `_certify_unsat`, and `verifier.verify` require `capacity >= 1`) - structurally impossible to solve.

Formal Lean 4 proofs and structural derivations for `pair_exclusion` are maintained separately (external companion work, not bundled in this repository; see [Appendix](#appendix-historical-heuristics-and-external-formalization-identifiers) for lemma identifiers).

---

## 2. Predation graph

The compatibility constraints are encoded in a graph.

**Definition.** Let $V$ be the set of non-escort objects and $E \subseteq \binom{V}{2}$ the set of incompatible pairs. The **predation graph** is $G = (V, E)$.

$G$ must be **bipartite**. Removing bipartiteness breaks all three downstream components:

| Component | Requires bipartite $G$ |
|---|---|
| $\tau(G)$ computation | Koenig's theorem; vertex cover is NP-hard on general graphs |
| Unified deadlock criterion ([§6c](#6c-unified-deadlock-alcuin--tau-tau-ge-2)) | Derived from Koenig's dual structure and `[R1, Sec. 7.2]` |
| $L_{\min}$ classification ([§7](#7-l_min-structure)) | All confirmed theorems assume bipartiteness |

A non-bipartite predation graph defines a distinct theory. The generator rejects non-bipartite candidates in $O(|V| + |E|)$ before any solver call.

**Minimum vertex cover $\tau(G)$.** A **vertex cover** of $G$ is a set $S \subseteq V$ such that every edge has at least one endpoint in $S$:

$$\tau(G) = \min_{S \text{ vertex cover}} |S|$$

| Symbol | Definition |
|---|---|
| $\tau(G)$ | Size of a minimum vertex cover (MVC) of $G$ |
| $\nu(G)$ | Size of a maximum matching of $G$ |
| $n = \lvert V \rvert$ | Number of non-escort objects |

**Koenig's theorem.** For bipartite $G$: $\tau(G) = \nu(G)$.

A maximum matching of size $\tau(G)$ can be computed by bipartite maximum matching (Hopcroft-Karp, $O(\lvert V \rvert + \lvert E \rvert \sqrt{\lvert V \rvert})$). This is the algorithm in `theories/pair_exclusion/prefilter.py:compute_tau`, which returns $\tau(G)$ only (`compute_tau_with_matching` returns `(tau, matching_pairs)`); neither extracts an explicit minimum vertex cover.

---

## 3. Notation

| Symbol | Definition |
|---|---|
| $G = (V, E)$ | Predation graph ($V$ = non-escort objects, $E$ = incompatible pairs) |
| $n = \lvert V \rvert$ | Number of non-escort objects |
| $\tau(G)$ | Minimum vertex cover (MVC) size of $G$ (= max matching by Koenig) |
| $\nu(H)$ | Maximum matching size of graph $H$ |
| $a(G)$ | Alcuin number: minimum boat capacity $b \ge 1$ admitting a valid crossing plan |
| $C$ | Boat capacity (non-escort objects per crossing) |
| $\sigma$ | Capacity slack above $\tau(G)$ ($C = \tau(G) + \sigma$, $\sigma \ge 0$) |
| $\delta$ | Capacity deficit below $\tau(G)$ ($C = \tau(G) - \delta$, $\delta \ge 1$) |
| $L_{\min}$ | Minimum crossing count to solve the puzzle |
| $N_{\text{paths}}$ | Number of distinct solutions of length $L_{\min}$ |
| SAT twin | The puzzle at $C = \tau(G) + \sigma$ ($\sigma \ge 0$, canonical $\sigma = 0$) |
| UNSAT twin | The same puzzle at $C = \tau(G) - \delta$ ($\delta \ge 1$, $0 \le C < \tau(G)$ in `solver.py`/`make_twin`; serialized specs/verifiers require $C \ge 1$; canonical $\delta = 1$: $C = \tau(G) - 1$) |
| `can_split` | True iff $V$ partitions into two independent sets each of size $\le C$ |
| $k_{\text{shared}}$ | *(Appendix: Tier 1 heuristic)* Neighbors adjacent to **all** members of a core $U$ |
| $G_{\text{private}}$ | *(Appendix: Tier 1 heuristic)* Bipartite subgraph of non-shared neighbors vs. core vertices |

The escort is a named field in the spec; it is not an element of $V$ and does not appear in the predation graph.

---

## 4. Spec fields (theory-specific)

Authoring fields (`PairExclusionSpec` in `theories/pair_exclusion/spec_models.py`, schema `schemas/pair_exclusion/pair_exclusion_spec.json`):

- **Base fields:** `theory` (`"pair_exclusion"`), `objects` (`list[str]`, `min_length=2`), `escort` (`str` in `objects`), `start` (`dict[str, Literal["L", "R"]]`), `goal` (`dict[str, Literal["L", "R"]]`; must differ from `start`), optional `tau` (`int | None`, `ge=0`).
- **Theory-specific & semantic fields:**

| Field | Type | Meaning |
|---|---|---|
| `predation` | `list[tuple[str, str]]` | Undirected edge list of $G$ (non-escort pairs); symmetric, order within each pair does not matter |
| `capacity` | `int` (`>= 1`) | Boat non-escort cargo capacity $C$ |
| `semantics` | `PairExclusionSemantics` (optional) | Operational semantics disambiguation: `capacity_excludes_escort: True`, `escort_suppresses_predation_on_bank_and_boat: True`, `predation_undirected: True` (defaulted when omitted; validated fail-fast by `valid_state.validate_semantics`) |

Certified fields (`CertifiedPuzzleSpec` in `theories/pair_exclusion/spec_models.py`, schema `schemas/pair_exclusion/certified_puzzle_spec.json`; bare MacroDAG unit output validated by `PairExclusionUnitResult`) add `sat: StrictBool`, optional `twin_path: str | None`, `tau`, `L_min`, `N_paths`, `sat_certificate`, `witness` (`list[WitnessStep]`), `puzzle_grade`, `optimality_certificate`, and `unsat_certificate`. The SAT twin uses `capacity = tau(G) + slack` (canonical `slack = 0`, `sat=True`; catalog entries in `annotated_n*.json` with `tau > 0` also retain a paired Koenig `0 <= C < tau` `unsat_certificate`). The UNSAT twin uses `capacity = tau(G) - deficit` (`0 <= capacity < tau`, canonical `deficit = 1`: `tau(G) - 1`; serialized `CertifiedPuzzleSpec` requires `capacity >= 1`, `sat=False`, `L_min=None`, `N_paths=None`, `witness=None`, `puzzle_grade=None`, `sat_certificate=None`, `optimality_certificate=None`, and Koenig `unsat_certificate` with `unsat_certificate.capacity == capacity` when `tau > 0`).

---

## 5. Capacity threshold

$\tau(G)$ is the crossing threshold:

- **SAT at $C = \tau(G)$** - a valid solution exists for all bipartite $G$ except the [Alcuin deadlock](../glossary.md) ($a(G) > \tau(G)$) families ([§6b](#6b-star-deadlock-alcuin--tau-tau--1), [§6c](#6c-unified-deadlock-alcuin--tau-tau-ge-2)).
- **Structural UNSAT at $C < \tau(G)$** - no solution exists. *Proof.* In the initial state all objects $V$ reside on the left bank. On the first crossing ($L \to R$), the escort departs with cargo $B \subseteq V$ ($|B| \le C$), leaving $V \setminus B$ unattended on the left bank. For the left bank to be valid, $V \setminus B$ must be an independent set - equivalently, $B$ must be a **vertex cover** of $G$. Any vertex cover satisfies $|B| \ge \tau(G)$, so if $C < \tau(G)$ no legal first crossing exists. A maximum matching $M$ with $|M| = \tau(G)$ is the compact certificate: every vertex cover must contain at least one endpoint from each edge of $M$, confirming $|B| \ge |M| > C$. $\square$

**Boundary cases.**

| $\tau(G)$ | Interpretation |
|---|---|
| 0 | Empty predation graph ($n K_1$); always SAT at $C = 1$ ($L_{\min} = 2n - 1$ for $n \ge 1$, $L_{\min} = 1$ at $n = 0$); no UNSAT twin exists |
| 1 | Graph is a star plus isolated vertices ($K_{1,k} \sqcup m K_1$); SAT at $C = 1$ iff $k \le 2$ ([§6b](#6b-star-deadlock-alcuin--tau-tau--1)) |
| $\ge 2$ | General bipartite case; canonical SAT twin at $C = \tau(G)$, UNSAT twin at $C = \tau(G) - 1$ (generalized to $C = \tau(G) + \sigma$ / $0 \le C = \tau(G) - \delta < \tau(G)$) |

---

## 6. UNSAT certificates

Three mechanisms produce structurally UNSAT puzzles, each with a different certificate.

### 6a. Koenigian structural UNSAT (UNSAT twin, any $\tau \ge 1$)

**Condition:** $0 \le C < \tau(G)$ in `solver.py`/`make_twin`/`UnsatCertificate` (canonical UNSAT twin: $C = \tau(G) - 1$; multi-deficit $\delta \ge 1$: $C = \tau(G) - \delta$). Note that serialized `CertifiedPuzzleSpec`, `backward_synthesizer._certify_unsat`, and `verifier.verify` (as well as `solver_nx.py`, `solver_asp.py`, and `replay_validator.py`) enforce `capacity >= 1` and reject $C = 0$.

**Certificate:** a maximum matching $M$ of $G$ with $|M| = \tau(G)$.

**Verification:** (a) each pair in $M$ is an edge of $G$; (b) all pairs in $M$ are vertex-disjoint; (c) $0 \le C < \tau(G)$ (with `capacity >= 1` enforced by `CertifiedPuzzleSpec`, `_certify_unsat`, and `verifier.verify`) and `unsat_certificate.capacity == spec["capacity"]` (enforced across `UnsatCertificate`, `CertifiedPuzzleSpec`, `verifier._check_koenig_matching`, and `backward_synthesizer._certify_unsat`). Cost: $O(\lvert E \rvert)$ from a raw edge list (since $\tau(G) \le \lvert E \rvert$ and the verifiers build `pred_set` from `spec["predation"]`), or $O(\tau(G))$ given a prebuilt edge hash set.

This certificate is computed as a by-product of the pre-filter - no additional solver call is needed for the UNSAT twin.

### 6b. Star deadlock (Alcuin $> \tau$, $\tau = 1$)

**Condition:** $\tau(G) = 1$ and $G = K_{1,k} \sqcup m K_1$ for $k \ge 3$ (a star with $\ge 3$ leaves, plus any number $m \ge 0$ of isolated vertices).

**Status:** PROVED - Csorba, Hurkens & Woeginger [R1] & external Lean 4 formalization (see [Appendix](#appendix-historical-heuristics-and-external-formalization-identifiers)); independently confirmed across `annotated_n4..10.json` ($n \le 10$).

At $C = 1$, the hub $h$ cannot be permanently transported to the right bank. Proof sketch: once $h$ and any leaf $\ell_i$ are both on the right bank while the escort is absent, the right bank is unattended with a predation pair - invalid. To avoid this, the escort must always bring $h$ back when returning for more leaves. With $k \ge 3$ leaves and $C = 1$, this forces a permanent cycle; the goal is unreachable (and adding isolated vertices cannot help). The Alcuin number for all $K_{1,k}$ ($k \ge 3$) is 2.

The generator pre-filter rejects $K_{1,k} \sqcup m K_1$ stars ($k \ge 3$) at $\tau = 1$ before any solver call.

### 6c. Unified deadlock (Alcuin $> \tau$, $\tau \ge 2$)

Exact deadlock characterization for bipartite graphs at arbitrary $\tau \ge 1$ follows Csorba, Hurkens & Woeginger [R1, Theorem 3.1] and its polynomial-time $s$-$t$ min-cut reduction [R1, Sec. 7.2]. Earlier Tier 1–3 heuristics, Venn-completeness conjectures, the dual-scan heuristic history, and external companion Lean 4 lemma identifiers are collected in the [Appendix](#appendix-historical-heuristics-and-external-formalization-identifiers).

**Definitions.**
- The **Alcuin number** $a(G)$ is the minimum boat capacity $b \ge 1$ admitting a valid river-crossing plan for $G$.
- A **minimum vertex cover (MVC)** of $G$ is a vertex cover of size $\tau(G)$.
- **`Safe(Y*)`** denotes that $G$ has a unique MVC $Y^*$ and that $Y^*$ is an independent set of $G$ (no edge of $G$ has both endpoints in $Y^*$); its complement $X := V \setminus Y^*$ is also independent because $Y^*$ covers every edge.

**Theorem ([R1, Theorem 3.1]).** For a nonempty graph $G = (V, E)$ and boat capacity $b \ge 1$, a feasible crossing schedule exists iff there exist five subsets $X_1, X_2, X_3, Y_1, Y_2 \subseteq V$ such that:

1. $X_1, X_2, X_3$ are pairwise disjoint and $X := X_1 \cup X_2 \cup X_3$ is an independent (stable) set in $G$;
2. $Y := V \setminus X$ satisfies $|Y| \le b$, and $Y_1, Y_2$ are nonempty (not necessarily disjoint) subsets of $Y$;
3. $X_1 \cup Y_1$ and $X_2 \cup Y_2$ are both independent sets in $G$;
4. $|X_3| \le |Y_1| + |Y_2|$.

**Reduction to $s$-$t$ min-cut ([R1, Sec. 7.2]).** Consider a bipartite graph $G$ with $\tau := \tau(G) \ge 1$ at capacity $b = \tau$. Conditions (1)–(2) force $|Y| = \tau$, so $Y$ must be an MVC of $G$. By [R1, Sec. 7.2] and its bipartite corollaries (proved in external Lean 4; see [Appendix](#appendix-historical-heuristics-and-external-formalization-identifiers)), deadlock at $b = \tau$ occurs only when `Safe(Y*)` holds; if $G$ has two or more distinct MVCs, or if its unique MVC contains an internal edge, a feasible crossing schedule always exists at capacity $\tau$.

When `Safe(Y*)` holds (with $X = V \setminus Y^*$), fix any pair $(y_1, y_2) \in Y^* \times Y^*$ and build the directed flow network on $(2\tau + 2|X| + 2)$ vertices:

$$\{s, t\} \;\cup\; \{A(y), B(y) : y \in Y^*\} \;\cup\; \{C(x), D(x) : x \in X\}$$

with capacities (setting `inf_cap = 2 * tau + |X| + 1`, which strictly exceeds the sum of all unit-capacity arcs so no minimum cut breaks an infinite-capacity arc):

- $s \to A(y)$: capacity `inf_cap` for $y = y_1$, and $1$ for all $y \in Y^* \setminus \{y_1\}$;
- $B(y) \to t$: capacity `inf_cap` for $y = y_2$, and $1$ for all $y \in Y^* \setminus \{y_2\}$;
- $C(x) \to D(x)$: capacity $1$ for each $x \in X$;
- $A(y) \to C(x)$ and $D(x) \to B(y)$: capacity `inf_cap` for each edge $\{y, x\} \in E$ with $y \in Y^*, x \in X$.

For any finite-capacity $s$-$t$ cut $(S, T)$, define $Y_1 = \{y \in Y^* : A(y) \in S\}$ (forced to contain $y_1$, hence nonempty), $Y_2 = \{y \in Y^* : B(y) \in T\}$ (forced to contain $y_2$, hence nonempty), $X_1 = \{x \in X : C(x) \in T\}$, $X_2 = \{x \in X : D(x) \in S\} \setminus X_1$, and $X_3 = \{x \in X : C(x) \in S \land D(x) \in T\}$. Because no `inf_cap` arc crosses from $S$ to $T$, both $X_1 \cup Y_1$ and $X_2 \cup Y_2$ are independent sets, and $X_1, X_2, X_3$ partition $X$. The cut value is:

$$(\tau - |Y_1|) + (\tau - |Y_2|) + |X_3| = 2\tau - (|Y_1| + |Y_2|) + |X_3|.$$

Condition (4) ($|X_3| \le |Y_1| + |Y_2|$) therefore holds for some nonempty $Y_1, Y_2 \subseteq Y^*$ iff some pair $(y_1, y_2)$ admits a cut of value $\le 2\tau$. Equivalently, $G$ is deadlocked at $b = \tau$ iff:

$$\operatorname{mincut}(y_1, y_2) \ge 2\tau + 1 \qquad \forall\, y_1, y_2 \in Y^*.$$

By network symmetry (reversing every arc and swapping $A \leftrightarrow B$, $C \leftrightarrow D$, $s \leftrightarrow t$), checking the $\binom{\tau + 1}{2}$ unordered pairs (including $y_1 = y_2$) suffices.

**Two-shuttle solvability caveat.** For one-sided $\tau$-covers ($\tau \ge 1$) with at most $2\tau$ constrained neighbors, explicit 2-shuttle plans exist at capacity $\tau$. However, $L_{\min} \le 7$ holds only when there are no isolated vertices; adding isolated vertices can push $L_{\min} \ge 9$ (witnessed by $K_{3,6} \sqcup 4K_1$ on 13 non-escort objects; see [Appendix](#appendix-historical-heuristics-and-external-formalization-identifiers)).

**Status:**
- Exact bipartite deadlock characterization ($\iff$ UNSAT, all $\tau \ge 1, n$): **PROVED** via [R1, Theorem 3.1] and [R1, Sec. 7.2] (formalized in external Lean 4; see [Appendix](#appendix-historical-heuristics-and-external-formalization-identifiers)) and **implemented in Python** (`0 FP`, `0 FN` across all `7,037` $\tau \ge 1$ `annotated_n4..n10.json` entries, `63` previously missed Tier-1 deadlock cases, and seeded `solve_nx` differential sweeps in `tests/theories/pair_exclusion/test_csorba_deadlock.py`).
- Prior Tier 1–3 soundness ($\implies$ UNSAT): **PROVED unconditionally** in external Lean 4 (Tier 1 for all $\tau, n, G$; Tiers 2–3 for all $n$ on `Safe` 3-hub cores and on bipartite graphs without assuming `Safe`).
- CERTIFIED $n \le 10$ (exhaustive catalog, 0 FP/FN).
- Earlier Venn-completeness conjectures ($\tau = 3$ and $\tau = 4$): **SUPERSEDED** by [R1, Theorem 3.1] and the exact [R1, Sec. 7.2] $s$-$t$ min-cut prefilter.

**Implementation note.** `theories/pair_exclusion/prefilter.py:is_alcuin_deadlocked` verifies bipartiteness and $\tau(G)$ via Koenig's theorem, compares the two extremal Koenig MVCs via alternating-path reachability to test whether a unique independent MVC $Y^*$ exists, and runs $\binom{\tau + 1}{2}$ deterministic Edmonds-Karp $s$-$t$ min-cut queries on the [R1, Sec. 7.2] flow network. Dual max-flow UNSAT certificate generation and independent verification live in `theories/pair_exclusion/prefilter.py` (`alcuin_deadlock_certificate`, `verify_alcuin_deadlock_certificate`), exposed as an opt-in grading mode via `--alcuin-deadlock-cert` on `eval-pilot` and `alcuin_deadlock_cert=True` in `theories/unsat_grading.py` and `verifiers/rlvr_reward.py`. `is_alcuin_deadlocked` is called in the backward synthesizer's candidate loop rather than in the main `prefilter()` gate. For generation-quality edit distance between SAT/UNSAT twin predation graphs ([TC5](../glossary.md)), see the bounded local edge-edit search in `scripts/macro_dag/synthesize_dag.py` (which records informational `edit_distance`).

---

## 7. $L_{\min}$ structure

**Lemma (Parity).** $L_{\min}$ is always odd.

*Proof.* The escort starts on the left bank; the goal places it on the right. Each crossing flips the escort's bank. Reaching right from left requires an odd number of crossings. $\square$

**Lemma (Capacity Floor).** $L_{\min} \ge 2\lceil n/C \rceil - 1$.

*Proof.* At most $C$ non-escort objects move per forward trip. Delivering all $n$ requires at least $\lceil n/C \rceil$ forward trips; between consecutive forward trips the escort must return. $\square$

**Lemma (Capacity Slack).** For any valid plan with $k$ forward crossings at capacity $C$ on $n$ non-escort objects:

$$\sum_{i=1}^{k-1} |R_i| \le kC - n$$

where $|R_i|$ is the number of non-escort objects returned on return trip $i$.

*Proof.* Total forward capacity is $kC$. Each object must reach the right ($n$ net forward slots). Each returned object consumes an extra forward slot. So $n + \sum |R_i| \le kC$. $\square$

The quantity $kC - n$ is the **return-cargo budget** for a $k$-forward-trip plan. Define **`can_cross(k, C, b)`** to be true iff there exists a valid $(2k - 1)$-crossing plan at boat capacity $C$ with total returned cargo $\sum_{i=1}^{k-1} |R_i| \le b$. The Slack Ladder Principle states that $L_{\min} = 2k - 1$ where $k$ is the lowest rung satisfying the predation constraints within the return budget:

$$\boxed{L_{\min} = 2k - 1 \iff \neg\text{can\_cross}(k-1,\,C,\,(k-1)C-n) \;\land\; \text{can\_cross}(k,\,C,\,kC-n)}$$

**Status:** PROVED in external Lean 4 (see [Appendix](#appendix-historical-heuristics-and-external-formalization-identifiers)) for non-bipartite graphs and for $n \ge 1, L_{\min} \le 7$ ($1 \le k \le 4$); CONFIRMED $n \le 10$; bipartite $L_{\min} \ge 9$ CONJECTURED. The ordered-crossing slack predicate `can_ordered_kcross_slack(k, C, kC - n)` is formally proved equivalent to the existence of a valid $(2k - 1)$-crossing plan with nonempty forward trips, with the standard boundary rule that the final forward crossing leaves the left bank empty and therefore triggers no unattended-bank predation check on `left`.

### Classification table

Status labels indicate proof strength: PROVED = formal argument; CONFIRMED $n \le k$ = exhaustive solver verification through that $n$; CONJECTURED = pattern holds but unproved.

**Crossing-plan predicates.** Three ordered-crossing predicates appear in the table below (Python checks live in `generators/pair_exclusion/build_annotated_catalog.py`):

- **`can_ordered_3cross`** *(external Lean 4 only; not implemented in Python)*: the 3-forward-trip (5-crossing) ordered predicate used in the $\tau = 2$ row.
- **`can_5cross`** *(Python catalog builder, used in the $\tau = 3$ row; confirmed 0 mismatches at $n = 7, 8$)*: true iff a **3-forward-trip (5-crossing)** plan $F_1, B_1, F_2, B_2, F_3$ exists in which the **first return trip $B_1$ is always empty** (so if $A_1$ is the cargo carried on $F_1$, both $V \setminus A_1$ and $A_1$ must be independent) and **only the second return trip $B_2$ carries cargo**, with returned cargo $R_2$ bounded by $|R_2| \le \max(0, 3C - n)$.
- **`can_ordered_4cross`** *(Python catalog builder, used at both $\tau = 2$ and $\tau = 3$ when the 5-crossing predicate is false)*: true iff a **4-forward-trip (7-crossing)** plan $F_1, B_1, F_2, B_2, F_3, B_3, F_4$ exists with combined return cargo $|R_1| + |R_2| + |R_3| \le \max(0, 4C - n)$, checking only unguarded banks (left after $F_1, F_2, F_3$; right after $B_1, B_2, B_3$; the final forward trip $F_4$ checks only that at most $C$ objects remain on the left bank).

The **split regime** ($L_{\min} = 3$, `can_split = True` at $C = \tau(G) \ge 1$) covers puzzles where $V$ partitions into two independent sets each fitting in the boat (for bipartite $G$ at $C = \tau(G) \ge 1$, both color classes are vertex covers so $2\tau \le n$, repairing an earlier false $n < 2C$ non-backtracking lemma that failed on $P_3$ and on $K_{1,4}$ at $C > \tau$): ferry $V_1$ right, return empty, ferry $V_2$ right. The **shuttle regime** ($L_{\min} \ge 5$, `can_split = False`) covers puzzles where no such partition exists; objects must be ferried individually with return trips.

All $L_{\min}$ values in the $n \le 10$ dataset (`catalogs/pair_exclusion/annotated_n4..10.json`; `n4..n8` bundled, `n9..n10` hosted in `cspgen/cspgen-datasets` and fetched via `python3 -m cspgen fetch-catalogs` or `python3 -m tools.fetch_catalogs`) are explained by a confirmed predicate. For $\tau \ge 4$ at $n \le 8$: bipartite partition forces `can_split = True`; all entries are $L_{\min} = 3$. Non-split instances at $\tau \ge 4$ first appear at $n = 9$.

| Condition | $L_{\min}$ | $N_{\text{paths}}$ | Status |
|---|---|---|---|
| $\tau = 0$ (empty predation, $C = 1$, $n \ge 1$) | $2n - 1$ | $n!$ | $L_{\min}$ PROVED (external Lean 4 for $n \ge 1$; $L_{\min} = 1$ at $n = 0$; see [Appendix](#appendix-historical-heuristics-and-external-formalization-identifiers)); $N_{\text{paths}}$ deferred |
| $\tau = 1$, $K_{1,1} \sqcup m K_1$ ($\lvert E \rvert = 1$) | $2n - 1$ | $2(n-2)!$ | $L_{\min}$ PROVED (external Lean 4, $n \ge 2$, arbitrary isolated vertices; see [Appendix](#appendix-historical-heuristics-and-external-formalization-identifiers)); $N_{\text{paths}}$ CONFIRMED $n = 4..8$ |
| $\tau = 1$, $K_{1,2} \sqcup m K_1$ ($\lvert E \rvert = 2$) | $2n + 1$ | $2(n-2)!$ | $L_{\min}$ PROVED (external Lean 4, $n \ge 3$, arbitrary isolated vertices; see [Appendix](#appendix-historical-heuristics-and-external-formalization-identifiers)); $N_{\text{paths}}$ CONFIRMED $n = 4..8$ |
| $\tau = 1$, $K_{1,k} \sqcup m K_1$ $k \ge 3$ | UNSOLVABLE at $\tau$ | - | PROVED ([R1] & external Lean 4; see [Appendix](#appendix-historical-heuristics-and-external-formalization-identifiers)) |
| $\tau \ge 1$, `can_split` (at $C = \tau(G) \ge 1$, bipartite $2\tau \le n$) | $3$ | varies | PROVED (external Lean 4; see [Appendix](#appendix-historical-heuristics-and-external-formalization-identifiers)) |
| $\tau \ge 2$, $\neg\text{can\_split}$, deadlocked ([§6c](#6c-unified-deadlock-alcuin--tau-tau-ge-2)) | UNSOLVABLE at $\tau$ | - | Exact [R1, Theorem 3.1] + [R1, Sec. 7.2] reduction **PROVED** in external Lean 4 (all $\tau \ge 1$; see [Appendix](#appendix-historical-heuristics-and-external-formalization-identifiers)); exact [R1, Sec. 7.2] $s$-$t$ min-cut check + dual max-flow UNSAT certificates implemented in `prefilter.py` (`0 FP / 0 FN` for all $\tau, n$; CERTIFIED $n \le 10$); prior Tier 1–3 soundness **PROVED** unconditionally in external Lean 4 |
| $\tau = 2$, shuttle, `can_ordered_3cross` | $5$ | varies | CONFIRMED $n = 5, 6$ |
| $\tau = 2$, shuttle, $\neg\text{3cross}$, `can_ordered_4cross` | $7$ | varies | CONFIRMED $n \le 8$ |
| $\tau = 2$, shuttle, Slack Ladder rungs $k = 5, 6$ | $9, 11$ | varies | CONFIRMED $n \le 9$ |
| $\tau = 3$, shuttle, `can_5cross` | $5$ | varies | CONFIRMED $n = 7, 8$ |
| $\tau = 3$, shuttle, $\neg\text{5cross}$, `can_ordered_4cross` ($k=4$, slack$=12-n$) | $7$ | varies | CONFIRMED $n = 7, 8$ |

---

## 8. Solvers & verifiers

Four solvers, architecturally distinct. The first two run on every `PairExclusionTheory.solve()` call; all engines participate in offline verification and catalog cross-checking:

| Solver | Algorithm | Output | When used |
|---|---|---|---|
| Z3 BMC (primary) | Incremental BMC; unrolls 1 step at a time; adds goal at each depth | $L_{\min}$, witness model | Every `solve()` / `verifier.py` run |
| BFS (cross-check) | Explicit state-graph BFS; counts paths; proves UNSAT by frontier exhaustion | $L_{\min}$ (agrees with Z3), $N_{\text{paths}}$, UNSAT proof | Every `solve()` / `verifier.py` run |
| NetworkX state-graph (`solver_nx.py`) | Enumerates valid states as DiGraph; `nx.single_source_shortest_path_length` (plus `nx.shortest_path` for the witness) | $L_{\min}$, $N_{\text{paths}}$ | `verifier.py` & `build_annotated_catalog.py --cross-check` |
| Clingo/ASP (`solver_asp.py`) | Declarative rules; iterative deepening; counts stable models | $L_{\min}$, $N_{\text{paths}}$ | `verifier.py` & `build_annotated_catalog.py --cross-check-asp` |

**Verification layers:**
- **[Pattern 1](../glossary.md) (`verifier.py`):** `verify(spec, name="spec", require_cert=False)` cross-checks Z3+BFS, `solver_nx.solve_nx`, and `solver_asp.solve_asp` (degrading gracefully on `HorizonExhaustedError` or `RuntimeError`/`z3.Z3Exception`, raising `RuntimeError` if fewer than 2 engines are conclusive; Z3/ASP encodings clamp effective cargo capacity to `min(capacity, n)`). When `require_cert=True` (or certificates are present), validates `sat_certificate`, `tau`, `L_min`, `N_paths`, replay-validated `witness` on SAT, and `unsat_certificate` (`Koenig`, `Star_Deadlock`, or `bfs_frontier`) on UNSAT.
- **[Pattern 3](../glossary.md) (`replay_validator.py`) & state predicate (`valid_state.py`):** `valid_state(spec, state)` checks unattended-bank predation safety in pure Python; `validate_semantics(spec)` enforces canonical `semantics` flags; `replay_validator(spec, model)` simulates step-by-step crossings (feasibility over a `0..T` dict, not optimality `L_min`) for `PairExclusionTheory.validate_witness()`.
- **Catalog builder (`generators/pair_exclusion/build_annotated_catalog.py`):** Enumerates `annotated_n4..10.json` using primary Z3+BFS, optionally cross-checked against `solver_nx` (`--cross-check`) and `solver_asp` (`--cross-check-asp`). Smaller catalogs (`annotated_n4..8.json`) are bundled in-repo; large catalogs (`annotated_n9.json`, `annotated_n10.json`) are hosted in `https://github.com/cspgen/cspgen-datasets` and fetched with SHA-256 verification via `python3 -m cspgen fetch-catalogs` (`python3 -m tools.fetch_catalogs`, `make fetch-catalogs`).

**Why dual primary (Z3 + BFS).** Z3 BMC finds $L_{\min}$ and provides the witness model but does not count paths. BFS counts $N_{\text{paths}}$ exactly and proves UNSAT by exhaustion when the frontier empties. Neither alone provides both outputs. Disagreement between Z3 and BFS is a hard error (`ValueError` in `solver.py`).

**BMC encoding invariants.** Two silent correctness hazards (see [Verifier Patterns Guide](../guides/verifier_patterns_guide.md#the-verification-taxonomy)):

- *Frame axiom omission:* every non-moved object must be explicitly held in place at each step. Without frame axioms, Z3 can freely reassign unmoved objects, producing a wrong result with no error.
- *BMC boundary off-by-one:* move variables index steps $0 \ldots T-1$; predation checks apply at states $0 \ldots T$; goal assertion fires at step $T$ exactly. Misplaced boundary produces wrong $L_{\min}$ silently.

Regression pin: Wolf-Goat-Cabbage ($\tau = 1$, $L_{\min} = 7$, $N_{\text{paths}} = 2$). Both hazards corrupt this pin, so it catches either.

**[Cliff interface](../glossary.md), opt-in [Gate 4](../glossary.md), & split-cover synthesis.** `PairExclusionTheory.has_scalar_bound()` returns `True`, and `scalar_bound(spec) = int(spec["capacity"])`. For $|E| > 0$, `trivial_sat_bound(spec)` computes:

$$U_{\text{triv}}(G) = \min\!\big(B(G) + 1,\; C_{\text{split}}(G)\big), \qquad B(G) = \sum_{\Gamma \in \text{cc}(G),\, |E_\Gamma| > 0} \min(|L_\Gamma|, |R_\Gamma|)$$

(with $U_{\text{triv}} = 1$ when $|E| = 0, n \ge 1$, and $0$ when $n = 0$), where $\Gamma$ ranges over connected components with at least one edge, $(L_\Gamma, R_\Gamma)$ is a 2-coloring of $\Gamma$, and $C_{\text{split}}(G)$ is the minimum capacity of a bipartite split cover. Using $B(G) + 1$ (rather than $B(G)$) is SAT-sound for ferry capacity via an explicit $O(|V|)$ shuttle plan carrying the lighter color class plus 1 item from the heavier class one at a time, avoiding $a(G) = \tau(G) + 1$ deadlocks such as $K_{1,3}$. `trivial_unsat_bound(spec)` computes $L_{\text{triv}}(G) = \max(1, \nu_{\text{greedy}}(G))$ from a greedy matching. Opt-in Gate 4 enforces $\tau(G) \le C_{\text{SAT}} < U_{\text{triv}}(G)$ ([Gate 4a](../glossary.md)) and $L_{\text{triv}}(G) \le C_{\text{UNSAT}} < \tau(G)$ ([Gate 4b](../glossary.md)).

*Implementation note.* In `theories/pair_exclusion/solver.py`, `trivial_sat_bound` combines a bipartite 2-coloring bound with subset-sum DP for $C_{\text{split}}(G)$, and `trivial_unsat_bound` calls a greedy matching helper. In `generators/pair_exclusion/backward_synthesizer.py`, `synthesize` and `synthesize_pair` accept `slack: int = 0`, `deficit: int = 1`, and `check_nontriviality: bool = False`: when `slack > 0`, `deficit != 1`, or `check_nontriviality=True`, the synthesizer skips the catalog fast-path; when `slack > 0` or `check_nontriviality=True`, it samples connected split-cover predation graphs, requires at least 1 backtracking step when `slack > 0` (matching `puzzle_grade.py`'s `"all_returns_empty"` guard), computes exact `(alcuin, solvable_at_tau)`, and checks `min_split_capacity(pred_graph) <= spec["capacity"]` during SAT certification. `varied_degrees=True` draws target counts and then searches for a graph that comes close to them, so that the counts say less about the verdict of a SAT/UNSAT twin; training batches use it. The main count is the number of objects with three or more conflicts plus the conflicts that touch none of them. It is never below $\tau(G)$, and in most graphs equals it, so the target is often larger. The number of conflicts, and how many of them the busiest objects hold, are drawn around values that do not depend on $\tau(G)$ directly. At $\tau(G) = 2 \cdot \text{deficit}$, Gate 4 [`nontriviality-cliff`] leaves almost only graphs where the main count equals $\tau(G)$, so the verdict stays easy to guess there; see the [training dataset guide](../guides/training_dataset_guide.md#verdict-leakage).

**Split-cover minimum-cover uniqueness policy.** `generators/pair_exclusion/backward_synthesizer.py` intentionally does **not** enforce `count_min_vertex_covers == 1` (unlike `T1.1` `bipartite_vertex_cover`). Because `pair_exclusion` exposes only scalar out-ports (`Min_solution_steps` -> `L_min`, `Shortest_path_count` -> `N_paths`) and no `ENTITY_SET` out-ports, vertex-cover multiplicity in the predation graph does not introduce witness ambiguity on MacroDAG edges; runtime synthesis checks already enforce exact $\tau(G)$, $L_{\min}$, $N_{\text{paths}}$, backtracking, and Gate 4 cliff bounds.

**Port naming (MacroDAG interface).** Following the port schema in `theories/interlock_registry.py`:
- Out-ports (UpperSnakeCase): `Min_solution_steps` (int - certified minimum crossing count; [`formal_record_key`](../glossary.md): "L_min"), `Shortest_path_count` (int - number of distinct minimum-length solutions; `formal_record_key`: "N_paths")
- In-ports (snake_case): `objects` (list), `escort` (str), `start` (dict), `goal` (dict), `predation` (list), `capacity` (int)

An active inject contract (among 22 configs in `configs/macro_dag/`, used in `budget_t12_t22a.json` and `linear_min_t12_t22a.json`) uses [MacroDAG slug / port syntax](../glossary.md) (`u1:T1.2.Min_solution_steps -> u2:T2.2a.deadline`; see [MacroDAG Guide](../guides/macro_dag_guide.md#slug-format)) - the certified minimum crossing count from a `pair_exclusion` unit becomes the scheduling deadline for a `critical_path_scheduling` unit. Both ports are integer-typed; the injection is type-safe.

---

## 9. Equivalence check

After prose rendering and extraction, the [equivalence check](../glossary.md) verifies whether an LLM-extracted spec (`spec_extr`) represents the same puzzle as the original spec (`spec_orig`).

`PairExclusionTheory.equivalence_check(spec_orig, spec_extr)` in `solver.py` returns True iff two specs encode the same puzzle.

**Three-part check:**
1. $G_{\text{orig}} \cong G_{\text{extr}}$ (predation graph isomorphism via `nx.GraphMatcher`)
2. $C_{\text{extr}} = C_{\text{orig}}$ (capacity equality)
3. Under the isomorphism $\phi$: `start`, `goal`, and `escort` roles map correctly

**Why topology + capacity alone is insufficient.** A permuted extraction can produce an isomorphic predation graph with matching capacity but a different puzzle - start and goal swapped, escort assigned to the wrong object, etc. The role check under $\phi$ catches these permutations. Two distinct puzzles cannot agree on isomorphic predation graphs, capacity, and all role assignments simultaneously; the check is exact for `pair_exclusion`.

**Why no solver in the equivalence check.** Graph isomorphism + capacity + role verification uniquely determines the puzzle. $L_{\min}$, $N_{\text{paths}}$, and SAT/UNSAT all follow deterministically from these inputs. Running the solver here would add no information. This also satisfies admission invariant 4 ([§10](#10-admission-invariants)).

**No transitive reduction required.** The predation graph stores raw edges with no implied-edge expansion, so both sides of the comparison contain exactly the edges specified in their respective specs.

---

## 10. Admission invariants

The Core Suite defines four suite-wide mathematical [Admission invariants](../glossary.md) (see [Design Rationale](../design_rationale.md#admission-criteria-and-distinctness-guard); `binary_clause_logic` adds a fifth T3-specific uniqueness admission gate). `pair_exclusion` satisfies all four. (Separately, `tests/orchestration/test_interlock_registry.py` enforces port-registry parity and `tests/meta/test_code_invariants.py` enforces AST, API-parity, and hygiene rules - not the mathematical admission invariants.)

| Invariant | Requirement | pair_exclusion |
|---|---|---|
| 1. Tractability | Structural layer polynomial; operational layer bounded | Structural: Koenig $O(\lvert V \rvert + \lvert E \rvert \sqrt{\lvert V \rvert})$ - polynomial. Operational (BFS + Z3 BMC): exponential in state space, bounded by $n \le 20$ in practice. Invariant 1 scopes to the structural layer. |
| 2. Zero solver dependencies (structural layer) ([Invariant 2](../glossary.md)) | NetworkX only for the structural layer | `compute_tau` is pure NetworkX; Z3 is in the operational layer (BMC) only; the structural UNSAT proof (Koenig matching) is solver-free |
| 3. Compact UNSAT certificate | Local, structural, polynomial to verify | Maximum matching of size $\tau(G)$; $O(\lvert E \rvert)$ to verify from a raw edge list ($O(\tau)$ with a prebuilt edge hash set) |
| 4. Isomorphism-based equivalence check | Equivalence check runs without a solver | Graph isomorphism + capacity + role check; no solver dependency |

**On Invariant 2.** `pair_exclusion` has a two-layer architecture. The **structural layer** (predation graph -> $\tau(G)$ via Koenig, $O(|V| + |E|\sqrt{|V|})$, pure NetworkX) satisfies Invariant 2. The **operational layer** (river-crossing BFS + Z3 BMC -> $L_{\min}$, $N_{\text{paths}}$, witness) uses Z3. Z3's incremental BMC is retained because the backward synthesizer calls the solver hundreds of times per run; incremental solving (start at $T=1$, step up until SAT) avoids rebuilding the full state graph per candidate. Invariant 2 applies to the structural layer; the operational layer is outside its scope.

**Structural layer as standalone puzzle.** The structural layer is mathematically self-contained and can function as a puzzle without the river-crossing wrapper. A pure structural variant presents the conflict graph directly and asks: what is the minimum set of objects that must be monitored to cover all incompatible pairs? This is equivalent to finding $\tau(G)$ - the same Koenig computation the prefilter runs. The river-crossing scenario is a thematic framing for the underlying graph question: *is $\tau(G) \le C$?* Separating the layers is useful when testing structural reasoning in isolation, independent of the combinatorial state-space mechanics.

**MacroDAG interface.** Port contracts are declared in [§8](#8-solvers--verifiers) (Port naming block). An active inject contract (among 22 `configs/macro_dag/` configs; used in `budget_t12_t22a.json` and `linear_min_t12_t22a.json`) is `u1:T1.2.Min_solution_steps -> u2:T2.2a.deadline`, which uses the certified `L_min` output (`Min_solution_steps` port) from the operational layer. The structural layer output ($\tau(G)$) is not currently wired as a port on T1.2 (see T1.1 `bipartite_vertex_cover` for standalone `Vertex_cover_size` -> `tau`). When synthesizing UNSAT `pair_exclusion` sources inside a MacroDAG, the generator runs bounded local edge-edit search ([TC5](../glossary.md)) before falling back to independent synthesis and records informational `formal_records[unit_id]["edit_distance"]`; see [MacroDAG Guide](../guides/macro_dag_guide.md#cli-generating-a-macrodag-twin-pair).

---

## Appendix: Historical Heuristics and External Formalization Identifiers

This appendix preserves superseded deadlock heuristics and the exact lemma identifiers from the external companion Lean 4 repository (not bundled in `cspgen`). None of the heuristics below are used in the active Python deadlock check ([§6c](#6c-unified-deadlock-alcuin--tau-tau-ge-2)), which implements the exact [R1, Sec. 7.2] $s$-$t$ min-cut algorithm.

### Superseded Tier 1–3 heuristics

- **Tier 1 core score (sound for all $\tau, n, G$).** For any $\tau$-element subset (core) $U = \{u_1, \ldots, u_\tau\} \subseteq V_i$:
  - $k_{\text{shared}} = |\{v \in V_j \mid \forall u \in U,\, (u, v) \in E\}|$ (neighbors adjacent to **all** core members);
  - $G_{\text{private}}$ is the bipartite subgraph between $U$ and neighbors adjacent to at least $1$ but fewer than $\tau$ core members, with maximum matching size $\nu(G_{\text{private}})$.
  - If $k_{\text{shared}} + \nu(G_{\text{private}}) \ge 2\tau + 1$, the graph is unsolvable at capacity $\tau$ (without assuming bipartiteness or vertex-cover minimality). Any such core also satisfies $S_{\text{shared}} \neq \emptyset$ and lies on one side of any bipartition.
- **Tiers 2 & 3 ($\tau = 3$ extensions).** Extended Tier 1 using constrained-neighbor count $m_{\text{constr}}$, minimum degree $\deg_{\min}$, zero-slack count $s_{\text{zeros}}$, and minimum pair score:
  - **Tier 2:** min pair score $\ge 6$ AND $m_{\text{constr}} \ge 7$.
  - **Tier 3:** min pair score $= 5$ AND $\deg_{\min} \ge 5$ AND $s_{\text{zeros}} \le 1$.
  - Both are unconditionally sound for all $n$ on independent 3-hub cores (`Safe G {h1, h2, h3}` satisfying `Tier2Fires` or `Tier3Fires`), and on any bipartite graph without assuming `Safe`.

### Superseded conjectures and dual-scan heuristic

- **Venn-completeness conjectures ($\tau = 3$ and $\tau = 4$):** earlier conjectures claiming Venn-parameter completeness for $\tau = 3, n \ge 11$ and $\tau = 4$ were superseded by [R1, Theorem 3.1] and the exact [R1, Sec. 7.2] $s$-$t$ min-cut check.
- **Dual-scan heuristic:** an earlier prey-core heuristic scanned one-sided $\tau$-covers across $\binom{V_1}{\tau} \cup \binom{V_2}{\tau}$. It missed cross-bipartition MVCs such as `dualScanBadGraph` (`dual_scan_counterexample`), although it was sufficient for Tier 1–3 soundness.

### External companion Lean 4 identifiers

- **Star deadlock ([§6b](#6b-star-deadlock-alcuin--tau-tau--1)):** `PairExclusion.star_unsolvable_cap_one`.
- **Tier 1 soundness (`Deadlock.lean`):** `PairExclusion.tier1_soundness`, `tier1_shared_nonempty`, `tier1_core_one_sided`.
- **Tiers 2 & 3 soundness (`Tier23Soundness.lean`):** `PairExclusion.tier2_soundness`, `PairExclusion.tier3_soundness`, `bipartite_tier2_soundness`, `bipartite_tier3_soundness`, `pairScore_ge5_same_side`, `tier2_core_one_sided`, `tier3_core_one_sided`.
- **Exact Csorba characterization (`CsorbaSmallBoat.lean`):** `csorba_theorem_3_1`, `solvable_of_two_mvcs`, `solvable_of_bipartite_cross_mvc`, `solvable_of_bipartite_not_safe_mvc`, `unique_mvc_strict_hall`, `csorba_unique_independent_mvc_iff`, `evacuation_two_shuttle_solvable_gen`, `csorba_complete_bipartite`, `evacuation_two_shuttle_no_iso_gen`, `k36Iso4Graph`, `evacuation_iso_needs_more_than_7_witness`, `dualScanBadGraph`, `dual_scan_counterexample`.
- **$L_{\min}$ & Slack Ladder ([§7](#7-l_min-structure)):** `fwdNonempty_of_not_bipartite`, `slack_ladder_of_not_bipartite`, `fwdNonempty_of_isLmin_le_seven`, `slack_ladder_le_seven`, `PairExclusion.canOrderedKCrossSlack_of_plan_fwdNonempty`, `bipartite_two_tau_le_card`, `split_lemma_counterexample_p3`, `split_counterexample_k14`, `bipartite_lmin_three_iff_canSplit`, `empty_lmin`, `empty_lmin_zero`, `k11_lmin`, `k12_lmin`, `star_unsolvable_cap_one`.

---

## References

- [R1] Csorba, P., Hurkens, C.A.J. & Woeginger, G.J. (2010). The Alcuin number of a graph and its connections to the vertex cover number. *SIAM Journal on Discrete Mathematics*, 24(3), 757-769 (conference version: ESA 2008; SIGEST *SIAM Review*, 54(1), 141-154, 2012). Proves that $K_{1,k}$ ($k \ge 3$) is the unique Alcuin $> \tau$ family among $\tau = 1$ bipartite graphs, and establishes `[R1, Theorem 3.1]` and the `[R1, Sec. 7.2]` bipartite exact characterization for all $\tau \ge 1$ (formalized in external companion Lean 4 proof `CsorbaSmallBoat.lean` and implemented as the exact polynomial-time `[R1, Sec. 7.2]` $s$-$t$ min-cut check + dual max-flow certificate helpers in `theories/pair_exclusion/prefilter.py`; see [§6c](#6c-unified-deadlock-alcuin--tau-tau-ge-2)).
- Solver encoding hazards: [Verifier Patterns Guide](../guides/verifier_patterns_guide.md#the-verification-taxonomy)
