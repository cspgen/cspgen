# `binary_clause_logic` — Theory Reference (T3.1)

Mathematical object, theorems, solver contracts, and pipeline integration for the `binary_clause_logic` theory.

For implementation steps see [Theory Guide](../guides/theory_implementation_guide.md), [Spec Model Guide](../guides/spec_model_guide.md), [Verifier Patterns Guide](../guides/verifier_patterns_guide.md), and [MacroDAG Guide](../guides/macro_dag_guide.md). For canonical terminology see [Glossary](../glossary.md). For exported JSON schemas see `schemas/binary_clause_logic/`. For pipeline architecture see [Architecture](../architecture.md).

---

## 1. Model

Each benchmark instance is a paired **SAT/UNSAT [twin pair](../glossary.md)**: a satisfiable base puzzle and a minimally perturbed unsatisfiable counterpart obtained by adding one conflicting clause (an optional fast unit-conflict prefilter can reject trivial contradictions before graph construction).

A set of **propositions** $V$ (Boolean variables) must each be assigned **True** or **False** so that all **clauses** hold simultaneously. Each clause constrains at most two literals — a **disjunction** ($A \vee B$), an **implication** ($A \to B$), or a **unit assertion** ($A$ or $\neg A$). In **general 2-SAT** (the decision problem implemented by `solve()`), a formula is SAT if *at least one* truth assignment satisfies all clauses. By contrast, **unique-SAT** is enforced by the generator's [admission invariant 5](#8-admission-invariants): every SAT instance emitted for a twin pair has *exactly one* satisfying truth assignment. The **UNSAT twin** adds one clause that creates a contradiction — a variable and its negation become simultaneously forced by the implication graph.

This is 2-SAT. It covers AND (all clauses hold simultaneously), OR (explicit disjunction within clauses), and NOT (negated literals) as distinct reasoning moves.

---

## 2. Implication graph

The clause set is encoded as a directed graph on literals.

**Definition.** Let $L = \{x, \neg x \mid x \in V\}$ be the set of literals ($2n$ nodes). The **implication graph** $H = (L, E)$, where each clause adds up to two directed edges by the standard 2-SAT encoding:

| Clause type | Clause | Edges added to $H$ |
|---|---|---|
| Disjunction | $A \vee B$ | $\neg A \to B$ and $\neg B \to A$ |
| Implication | $A \to B$ | $A \to B$ and $\neg B \to \neg A$ (contrapositive) |
| Unit assertion | $A$ | $\neg A \to A$ (forces $A = \text{True}$) |
| Unit negation | $\neg A$ | $A \to \neg A$ (forces $A = \text{False}$) |

Each binary clause (disjunction or implication) contributes at most two edges; each unit clause contributes one edge (the contrapositive edge $\overline{A} \to \overline{\neg A} = \neg A \to A$ is the same edge). Because `nx.DiGraph` deduplicates parallel edges (from duplicate, equivalent, or degenerate clauses), $\lvert E \rvert \le 2\lvert \text{binary clauses} \rvert + \lvert \text{unit clauses} \rvert \le 2\lvert \text{clauses} \rvert$.

**Contrapositive symmetry.** By construction, for every edge $\ell_1 \to \ell_2$ in $H$, the contrapositive edge $\overline{\ell_2} \to \overline{\ell_1}$ also exists (where $\overline{x} = \neg x$ and $\overline{\neg x} = x$). $H$ is **skew-symmetric**: if a directed path from $\ell_1$ to $\ell_2$ exists in $H$, a path from $\overline{\ell_2}$ to $\overline{\ell_1}$ also exists. This is the signed-involutive edge topology that distinguishes T3 from T1 (undirected) and T2 (directed without polarity involution).

**2-SAT decision (Tarjan SCC).** The clause set is satisfiable if and only if no variable $x$ has both $x$ and $\neg x$ in the same strongly connected component (SCC) of $H$ ([Tarjan, 1972](#references); [Aspvall–Plass–Tarjan, 1979](#references)).

*Proof sketch.* Every edge $\ell_1 \to \ell_2$ in $H$ is a material implication under any satisfying assignment: $M(\ell_1) = \text{True} \implies M(\ell_2) = \text{True}$ (verifiable per clause type by inspection). If $x$ and $\neg x$ share an SCC, paths $x \to^* \neg x$ and $\neg x \to^* x$ both exist. Setting $x = \text{True}$ propagates to $\neg x = \text{True}$ (contradiction); setting $x = \text{False}$ propagates to $x = \text{True}$ (contradiction). Neither assignment satisfies all clauses. Conversely, if no variable has both literals in one SCC, the condensation DAG is **polarity-separated** (no SCC contains both $\ell$ and $\overline{\ell}$ for any literal $\ell$) and the SCC topological ordering yields a valid assignment (clause satisfaction — no implication edge runs from True to False — is proved by the topological inequality chain in the next paragraph).

**Satisfying assignment from SCCs.** Let $\text{ord}(C)$ be the topological index of SCC $C$ in the condensation DAG of $H$, with sources (no incoming edges) assigned lower indices. Then:

$$x = \text{True} \iff \text{ord}(C_{\neg x}) < \text{ord}(C_x)$$

**Note on NetworkX output order.** `nx.strongly_connected_components(H)` does not contractually guarantee topological ordering across NetworkX versions. To obtain source-first indices compatible with the assignment rule above, use `nx.condensation(H)` followed by `nx.topological_sort` (the same pattern used in [T3.2 §6](temporal_clause_logic.md#6-solver-contract)).

Asymmetry of $<$ guarantees well-definedness: if $\text{ord}(C_{\neg x}) < \text{ord}(C_x)$, then $\text{ord}(C_x) > \text{ord}(C_{\neg x})$, so $\neg x$ is assigned False — no variable receives both values. Clause satisfaction follows from contrapositive symmetry: suppose edge $\ell_1 \to \ell_2$ exists with $M(\ell_1) = \text{True}$ and $M(\ell_2) = \text{False}$. Then $\text{ord}(C_{\overline{\ell_1}}) < \text{ord}(C_{\ell_1}) \le \text{ord}(C_{\ell_2}) < \text{ord}(C_{\overline{\ell_2}}) \le \text{ord}(C_{\overline{\ell_1}})$, which is a contradiction. Hence no implication edge can go from True to False, and all clauses are satisfied. $\square$

*Scope of the assignment rule.* The rule $x = \text{True} \iff \text{ord}(C_{\neg x}) < \text{ord}(C_x)$ extracts a valid satisfying model for any polarity-separated formula. It yields the unique satisfying model if and only if every variable satisfies the unique model condition ([§5](#5-clause-structure-and-model-uniqueness)) — i.e., $C_{\neg x}$ and $C_x$ are comparable in the condensation DAG (a directed path exists between them). When free variables exist, $C_{\neg x}$ and $C_x$ are incomparable; different topological linearisations of the condensation DAG may yield different valid models.

**UNSAT certificate.** A variable $x$ such that $C_x = C_{\neg x}$ (same SCC). Verification: confirm both $x$ and $\neg x$ appear in the same entry of `nx.strongly_connected_components(H)`. Cost: $O(\lvert L \rvert + \lvert E \rvert) = O(n + \lvert \text{clauses} \rvert)$.

---

## 3. Notation

| Symbol | Definition |
|---|---|
| $V$ | Set of propositions (Boolean variables) |
| $n = \lvert V \rvert$ | Number of propositions |
| $x, y, z$ | Proposition variables in $V$ |
| $\ell$ | Literal: $x$ (positive) or $\neg x$ (negative) for variable $x \in V$ |
| $\overline{\ell}$ | Negation of literal $\ell$: $\overline{x} = \neg x$; $\overline{\neg x} = x$ |
| $L = \{x, \neg x \mid x \in V\}$ | Set of all literals; $\lvert L \rvert = 2n$ |
| $H = (L, E)$ | Implication graph; $2n$ nodes, directed edges from clause encoding |
| $C_\ell$ | Strongly connected component of $H$ containing literal $\ell$ |
| $\text{ord}(C)$ | Topological index of SCC $C$ in condensation DAG of $H$ |
| $M$ | Satisfying assignment: $M : V \to \{\text{True}, \text{False}\}$ |
| SAT condition | No variable $x$ has $C_x = C_{\neg x}$ (general 2-SAT) |
| UNSAT certificate | Variable $x$ with $C_x = C_{\neg x}$ |
| SAT twin | Clause set with exactly one satisfying assignment (unique-SAT; see [§8](#8-admission-invariants)) |
| UNSAT twin | Clause set where some variable $x$ has $C_x = C_{\neg x}$ |

---

## 4. Spec fields (theory-specific)

Universal field (`theory`) and certified output fields are defined in [Spec Model Guide](../guides/spec_model_guide.md) and `schemas/binary_clause_logic/`. Theory-specific fields:

| Field | Type | Meaning |
|---|---|---|
| `propositions` | `[str]` (uniqueness enforced in Python validators; not emitted as `uniqueItems: true` in exported JSON schemas) | List of proposition names; the Boolean variables $V$ |
| `clauses` | `[clause]` | List of clauses; each a dict with `type` and literal fields (see below). Must be non-empty (`minItems: 1`); the empty case ($2^n$ models, no puzzle) is disallowed by the generator. |

**Clause types and schema.**

| `"type"` | Required fields | Semantics |
|---|---|---|
| `"implication"` | `"ante"`, `"cons"` — each `{"var": str, "negated": bool}` | If ante then cons |
| `"disjunction"` | `"literals"` — `[{"var": str, "negated": bool}, {"var": str, "negated": bool}]` (exactly two entries) | At least one of the two literals holds |
| `"assertion"` | `"lit"` — `{"var": str, "negated": bool}` | The literal is forced |

Literals use `{"var": string, "negated": bool}` — no string-encoded negation (`_negated` suffix, `not_`, `!`). Lightweight extraction models produce inconsistent negation suffixes; the structured literal field eliminates the ambiguity at the schema level.

**Example spec.**

```json
{
  "theory": "binary_clause_logic",
  "propositions": ["north_gate_breached", "alarm_silent", "south_gate_breached"],
  "clauses": [
    {"type": "disjunction",  "literals": [{"var": "north_gate_breached", "negated": false},
                                         {"var": "south_gate_breached",  "negated": false}]},
    {"type": "implication",  "ante": {"var": "north_gate_breached", "negated": false},
                             "cons": {"var": "alarm_silent",         "negated": true}},
    {"type": "assertion",    "lit":  {"var": "alarm_silent",         "negated": false}}
  ]
}
```

The SAT twin has no contradiction SCC and exactly one satisfying assignment. The UNSAT twin adds one clause that closes a contradiction cycle — a variable and its negation become mutually reachable in $H$.

---

## 5. Clause structure and model uniqueness

**AND/OR/NOT coverage.**

| Operator | Role in 2-SAT | Required in solver path? |
|---|---|---|
| AND | All clauses must hold simultaneously; the clause set is a conjunction | Yes — the implication graph encodes every clause |
| OR | `"disjunction"` clause type; disjunctive syllogism forces a value when one disjunct is ruled out | Yes — required on the critical solution path; pure implication chains do not exercise OR |
| NOT | Negated literals; unit assertions; UNSAT when $x$ and $\neg x$ collapse into one SCC | Yes — contradiction detection and unit propagation |

**OR coverage requirement.** A clause set built entirely from *positive* (definite Horn) implications ($A \to B$ with positive literals) and unit assertions is Horn logic — solved by forward Modus Ponens (and backward Modus Tollens from negative units) chain traversal alone, with no disjunctive reasoning. Note that the schema's `"implication"` form also permits negated antecedents ($\neg A \to B \equiv A \vee B$, which is non-Horn). OR is genuinely exercised only when the puzzle forces a disjunctive syllogism: given $A \vee B$ and $\neg A$, the solver must conclude $B$. The generator must budget at least one bare disjunction clause on the critical solution path.

**Unique model condition.** For twin-pair generation ([admission invariant 5](#8-admission-invariants)), the puzzle requires exactly one satisfying assignment. A 2-SAT formula over $n$ variables has a unique model if and only if for every variable $x$, exactly one of the following holds in $H$:
- $\neg x \to^* x$: path from $\neg x$ to $x$ exists — forces $x = \text{True}$
- $x \to^* \neg x$: path from $x$ to $\neg x$ exists — forces $x = \text{False}$

If both paths exist: $C_x = C_{\neg x}$ $\to$ UNSAT. If neither: $x$ is **free** — neither $\phi \models x$ nor $\phi \models \neg x$ holds, meaning each truth value of $x$ can be extended to at least one satisfying assignment (assuming no other variable causes UNSAT), so there are multiple satisfying models.

Structural check (applies only after SAT is confirmed, i.e. $C_x \ne C_{\neg x}$ for all $x$): for every $x$, exactly one of $C_{\neg x} \to^+ C_x$ (directed path from $C_{\neg x}$ to $C_x$ in the condensation DAG) or $C_x \to^+ C_{\neg x}$ holds. Any variable where neither path exists in the condensation DAG is free and must be forced by an additional clause. Note: $\text{ord}(C_{\neg x}) \ne \text{ord}(C_x)$ (total topological index inequality) does not imply a path between the two SCCs — incomparable components in the DAG poset receive distinct indices under any linearisation but have no directed path between them.

**Boundary cases.**

| Condition | Outcome |
|---|---|
| $n = 1$, clauses $A$ and $\neg A$ | UNSAT; $C_A = C_{\neg A}$; minimal contradiction |
| All clauses are units, one per variable | Unique model; no cross-variable implication edges; $H$ has only unit-forcing edges (e.g. $\neg A \to A$) |
| All clauses are implications, no disjunctions | Positive-only implications form Horn logic (negated antecedents encode $A \vee B$); bare disjunctions required by generator |
| No clauses | $2^n$ models; no puzzle |
| Contradiction via chain: $A \to B \to \neg A$ (clauses $A \to B$, $B \to \neg A$) plus unit $A$ (adding $\neg A \to A$) | $A$ and $\neg A$ in same SCC; cycle $A \to B \to \neg A \to A$; UNSAT certificate: variable $A$ with $C_A = C_{\neg A}$ |
| Contradiction via mutual implication: $A \to \neg A$ and $\neg A \to A$ | $C_A = C_{\neg A}$; UNSAT certificate: variable $A$ with $C_A = C_{\neg A}$ |

---

## 6. Solver contract

| Case | Algorithm | Certified outputs |
|---|---|---|
| SAT | Tarjan SCC on $H$; compute $\text{ord}(C)$ via `nx.condensation(H)` followed by `nx.topological_sort`; extract assignment via $\text{ord}(C_{\neg x}) < \text{ord}(C_x)$ | `Model` (dict: proposition -> bool), `true_count` (int: `sum(Model.values())`), `uniqueness_by: "generator_admission"` (str, constant — records that uniqueness is guaranteed by the [admission gate](#8-admission-invariants), not the solver certificate), `sat_certificate` (`{"type": "truth_assignment", "assignment": Model}`). Verification: evaluate `Model` against all clauses and check `true_count` — $O(n + \lvert \text{clauses} \rvert)$; confirms satisfiability only. Both [Pattern 1](../glossary.md) (`verifier.py`) and [Pattern 2](../glossary.md) (`certifying_verifier.py`) additionally run forced-uniqueness reachability verification — checking whether $\neg x \to^* x$ or $x \to^* \neg x$ holds in $H$ for every variable $x \in V$ in $O(\lvert L \rvert(\lvert L \rvert + \lvert E \rvert))$ (where $\lvert L \rvert = 2n$; implemented via `_check_forced_uniqueness` calling `nx.has_path`) — whenever `uniqueness_by == "generator_admission"`. Condensation DAG reachability gives the same uniqueness check in $O(n(n + \lvert \text{clauses} \rvert))$ via DFS from each SCC, or $O(n^3)$ via Floyd-Warshall. |
| UNSAT | Tarjan SCC on $H$; find variable $x$ with $C_x = C_{\neg x}$ (`solve()` always runs SCC and never calls `prefilter()`) | `contradiction_var` (str), `contradiction_scc` (sorted maximal SCC $C_x$ containing both $x$ and `¬x` using Unicode negation prefix `¬`, `\u00ac`; witnesses mutual reachability), `unsat_reason: "contradiction"`, `unsat_certificate` (`{"type": "contradiction", "var": contradiction_var, "scc": contradiction_scc, "proof": ...}`). |

**Unit-propagation prefilter.** Before building $H$: if any unit clause $A$ and unit clause $\neg A$ both appear in the spec, `prefilter()` detects the immediate contradiction and returns `bool` (`False`) only — it does not construct or return a minimal 2-literal list. Cost: $O(n + \lvert \text{clauses} \rvert)$. `solve()` never calls `prefilter()`; it always builds $H$, runs Tarjan SCC, and emits the full sorted maximal SCC `contradiction_scc` using Unicode negation prefix `¬` (`\u00ac`).

**[Invariant 2](../design_rationale.md#admission-criteria-and-distinctness-guard) note.** The solver is pure NetworkX: `nx.strongly_connected_components` (Tarjan SCC). No Z3, no external solver. The core SAT/UNSAT decision requires no BFS — Tarjan SCC alone suffices. Uniqueness verification (detecting free variables) requires reachability between SCCs in the condensation DAG, which Tarjan SCC does not provide; this step uses DFS/BFS on the condensation. T3.1 satisfies Invariant 2 at [Level 1](../glossary.md); its [Level 2](../glossary.md) composite `temporal_clause_logic` also satisfies it — time-horizon unrolling is a graph construction, not a solver call.

**Port naming (MacroDAG interface).** Following the [MacroDAG](../glossary.md) port schema in `theories/interlock_registry.py`:
- Out-ports (UpperSnakeCase): `Model` (dict — satisfying truth assignment, proposition name -> bool; maps directly from `formal_record["Model"]`), `True_count` (int — count of True propositions in satisfying model; [`formal_record_key`](../glossary.md): `"true_count"`; `None` on UNSAT)
- In-ports (snake_case): `propositions` (list), `clauses` (list)

---

## 7. Equivalence check

The equivalence check verifies whether an LLM-extracted spec (`spec_extr`) represents the same puzzle as the original spec (`spec_orig`) after prose rendering and extraction, using exact truth-table comparison under variable renaming (with a polynomial implication-graph fallback for large canonical specs).

For each of the $n!$ bijections $\pi : V_{\text{extr}} \to V_{\text{orig}}$, evaluate both formula sets across all $2^n$ assignments and check:

$$F_{\text{orig}}(\mathbf{x}) \leftrightarrow F_{\text{extr}}^{\pi}(\mathbf{x}) \quad \text{for all } \mathbf{x} \in \{0,1\}^n$$

where $F_{\text{extr}}^{\pi}$ denotes $F_{\text{extr}}$ with every proposition name $p$ replaced by $\pi(p)$ (implemented in `theories/binary_clause_logic/solver.py` via `_rename_propositions`). Both sides are then evaluated over the same variable domain $V_{\text{orig}}$. The check passes iff there exists a $\pi$ under which the two formula sets agree on every assignment. When $V_{\text{orig}} = V_{\text{extr}}$ (same variable names), proposition names carry bound semantic domain meanings; the identity $\pi = \text{id}$ is the only permitted mapping and the gate returns the identity check result directly. The bijection search is reserved for cases where the extractor used non-canonical variable names.

**[P5](../glossary.md) (`candidate-contract`) ingress guard & Complexity.** Before comparing formulas, a non-raising schema guard (`_spec_valid` in `theories/binary_clause_logic/solver.py`) validates both specs (requiring dicts with non-empty unique proposition names without leading `¬`, non-empty clause list, valid clause types, and valid literal dicts), returning `False` on any malformed input. On canonical variable sets (`set(props_orig) == set(props_extr)`), the check evaluates compiled bitmask clauses across all $2^n$ assignments for $n \le 16$ (`_truth_tables_equal`), and falls back to polynomial implication-graph equivalence for $n > 16$ (`_implication_graphs_equivalent`), checking UNSAT-to-UNSAT agreement or mutual clause entailment via the strict transitive closures of $H_{\text{orig}}$ and $H_{\text{extr}}$. On non-canonical variable sets, at $n = 5$: $120 \times 32 = 3{,}840$ assignment evaluations (around 10–50 ms in Python). At $n = 7$: $5{,}040 \times 128 = 645{,}120$ bitmask evaluations. For $n > 7$ with non-canonical variable names ($\text{set}(\texttt{props\_orig}) \ne \text{set}(\texttt{props\_extr})$): the $n!$ permutation search is impractical; the gate returns `None` — meaning *equivalence cannot be established*, distinct from `False` (*established non-equivalent*). Callers must handle three return values: `True` (equivalent confirmed), `False` (non-equivalent confirmed), `None` (undecidable: permutation search impractical at this $n$ with non-canonical names). Safe assertion pattern: `result is True` (avoids Python's truthiness collapsing `None` to `False`). **This requires the extraction pipeline precondition that extracted specs preserve canonical proposition names for $n > 7$**; violation returns `None` rather than a false negative. When proposition name sets coincide at $n > 7$, the canonical branch runs normally (bitmask truth-table evaluation for $n \le 16$, implication-graph entailment for $n > 16$) and is not subject to this precondition.

**Why not single-model identity.** Checking only whether the two formulas share the same unique satisfying model is insufficient: an under-constrained extraction (one that admits additional satisfying models beyond the target) passes a single-model check but is semantically weaker than the original. The full truth-table check catches this — an under-constrained formula evaluates True on some non-satisfying assignment of the original, and the gate rejects. (Note: two formulas that share the same unique satisfying model are logically equivalent — they agree on every assignment — so the truth-table check correctly accepts them; the check distinguishes well-constrained equivalence from under- or over-constrained extraction.)

```python
# Implementation in theories/binary_clause_logic/solver.py
def equivalence_check(spec_orig: dict, spec_extr: dict) -> bool | None:
    if not _spec_valid(spec_orig) or not _spec_valid(spec_extr):
        return False
    props_orig = spec_orig["propositions"]
    props_extr = spec_extr["propositions"]
    if len(props_orig) != len(props_extr):
        return False
    if set(props_orig) == set(props_extr):
        # Canonical names: proposition names carry bound semantic domain meanings.
        # Permuting them conflates distinct entities (e.g. north_gate vs south_gate).
        if len(props_orig) <= 16:
            return _truth_tables_equal(spec_orig, spec_extr, props_orig)
        return _implication_graphs_equivalent(
            sorted(props_orig), spec_orig["clauses"], spec_extr["clauses"]
        )
    if len(props_orig) > 7:
        return None  # n > 7 with non-canonical names: undecidable (None ≠ False).
    for perm in itertools.permutations(props_orig):
        mapping = dict(zip(props_extr, perm, strict=True))
        renamed = _rename_propositions(spec_extr, mapping)
        if _truth_tables_equal(spec_orig, renamed, props_orig):
            return True
    return False
```

No external solver in the gate — truth-table evaluation is purely propositional for small $n$, and canonical $n > 16$ falls back to Tarjan SCC (`nx.strongly_connected_components`) + `nx.transitive_closure` mutual entailment.

---

## 8. Admission invariants

The Core Suite requires four suite-wide mathematical [admission invariants](../glossary.md) (see [Design Rationale](../design_rationale.md#admission-criteria-and-distinctness-guard)), plus one T3-specific fifth invariant (the unique-model generator admission gate, exercised in `tests/theories/binary_clause_logic/test_generator.py` and `tests/adversarial/test_forced_uniqueness_verification.py`). `binary_clause_logic` satisfies all five. (Separately, `tests/orchestration/test_interlock_registry.py` enforces port-registry parity and `tests/meta/test_code_invariants.py` enforces AST, API-parity, and hygiene rules — not the mathematical admission invariants.)

| Invariant | Requirement | `binary_clause_logic` |
|---|---|---|
| 1. Tractability | $O(V + E)$ decision; polynomial verification | Tarjan SCC on $H$: $O(\lvert L \rvert + \lvert E \rvert) = O(n + \lvert \text{clauses} \rvert)$ (core SAT decision and model extraction). Uniqueness verification requires reachability on the condensation DAG: $O(n(n + \lvert \text{clauses} \rvert))$. |
| 2. Zero solver dependencies | NetworkX only | `nx.strongly_connected_components`; no Z3, no external solver. Core SAT decision: no BFS. Uniqueness verification: DFS/BFS on condensation DAG required (see [§6](#6-solver-contract)). |
| 3. Compact UNSAT certificate | Local, structural, polynomial to verify | Variable $x$ with $C_x = C_{\neg x}$; $O(n + \lvert \text{clauses} \rvert)$ to verify independently (run Tarjan SCC from scratch; confirm $x$ and $\neg x$ appear in the same component). |
| 4. Isomorphism-based equivalence check | No solver in equivalence check | Truth-table evaluation under variable renaming (plus Tarjan SCC + `nx.transitive_closure` mutual entailment for canonical $n > 16$); no external SAT solver. **Precondition for $n > 7$:** extraction pipeline must preserve canonical proposition names; equivalence for non-canonical names is not verified at $n > 7$ (returns `None` — undecidable — if violated). |
| 5. Admission gate | Generator pre-verifies uniqueness before emitting spec | For every variable $x$, the generator confirms exactly one of $C_{\neg x} \to^+ C_x$ or $C_x \to^+ C_{\neg x}$ holds in the condensation DAG before emitting the spec. Specs with free variables are rejected at generation time. Uniqueness of the SAT output is guaranteed by this gate, not by the solver certificate (see [§6](#6-solver-contract)). |

**On the signed-involutive edge topology.** T3 is the third fundamental edge topology after T1 (undirected / unoriented) and T2 (directed / oriented). The distinguishing property is the **contrapositive involution**: for every implication edge $A \to B$, the edge $\neg B \to \neg A$ exists by construction. This skew-symmetry is what enables the $O(V + E)$ 2-SAT algorithm — without it, clause satisfiability is NP-complete (3-SAT). The involution also determines the UNSAT structure: it is not an isolated cycle (T2) or a missing cover (T1), but a **polarity collapse** — a node and its negation become reachable from each other, collapsing the polarity partition the assignment relies on.

---

## References

- Aspvall, B., Plass, M. F., & Tarjan, R. E. (1979). A linear-time algorithm for testing the truth of certain quantified boolean formulas. *Information Processing Letters*, 8(3), 121–123. Linear-time 2-SAT decision and satisfying-assignment extraction via strongly connected components of the implication graph.
- Tarjan, R. E. (1972). Depth-first search and linear graph algorithms. *SIAM Journal on Computing*, 1(2), 146–160. Linear-time strongly connected components algorithm.
