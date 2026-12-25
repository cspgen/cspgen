# `temporal_clause_logic` — Theory Reference (T3.2)

Mathematical object, theorems, solver contracts, and pipeline integration for the `temporal_clause_logic` theory.

For the base 2-SAT model (implication graph definition, Tarjan SCC, contrapositive symmetry) see [`binary_clause_logic` §1–§2](binary_clause_logic.md). For implementation steps see [Theory Guide](../guides/theory_implementation_guide.md). For pipeline architecture see [Architecture](../architecture.md).

---

## 1. Model

A set of **propositions** $V$ are indexed over a bounded **time horizon** $T$ — each proposition $x$ becomes a sequence of time-stamped variables $x(0), x(1), \ldots, x(T)$. **Temporal clauses** can relate literals at different time steps: $x(t) \to y(t+1)$, $\neg x(t) \vee z(t)$, etc. A puzzle is SAT if there exists an assignment of truth values to all time-stamped variables $x(t)$ simultaneously satisfying all clauses. The **UNSAT twin** adds one clause that creates a contradiction in the unrolled implication graph.

This is T3.1 applied to a time-unrolled implication graph. The static $2n$-node graph of T3.1 becomes an $(T+1) \times 2n$-node graph; the Tarjan SCC algorithm is unchanged.

> **Scope note.** This theory formalizes bounded, time-unrolled 2-SAT over a discrete horizon (analogous to Bounded Model Checking / SAT-based planning encodings), not modal temporal logics (LTL/CTL) with operators such as $\Box$, $\Diamond$, or $\mathcal{U}$.

---

## 2. Time-indexed implication graph

**Unrolling.** For time horizon $T$ and $n$ propositions, create $(T+1) \times 2n$ nodes: one positive and one negative literal per proposition per time step.

$$L_T = \{x(t), \neg x(t) \mid x \in V,\; t \in \{0, 1, \ldots, T\}\}$$

Each temporal clause adds edges to the unrolled graph $G_T = (L_T, A_T)$ by the same encoding as T3.1, applied to the time-stamped literals:

| Clause type | Example | Edges added |
|---|---|---|
| Temporal implication | $x(t) \to y(t+1)$ | $x(t) \to y(t+1)$ and $\neg y(t+1) \to \neg x(t)$ |
| Temporal disjunction | $x(t) \vee y(t+1)$ | $\neg x(t) \to y(t+1)$ and $\neg y(t+1) \to x(t)$ |
| Unit assertion | $x(t)$ | $\neg x(t) \to x(t)$ |
| Atemporal (same step) | $x(t) \to y(t)$ | $x(t) \to y(t)$ and $\neg y(t) \to \neg x(t)$ |

**Graph size.** $\lvert L_T \rvert = 2n(T+1)$; Let $m_s$ / $u_s$ be the number of step-specific binary clauses / unit assertions and $m_0$ / $u_0$ the stepless counts (each stepless item expands to $T+1$ copies at construction time). Binary clauses contribute at most 2 edges each; unit assertions contribute at most 1 edge each (before `nx.DiGraph` deduplication of parallel edges from duplicate, equivalent, or degenerate clauses). The full edge count satisfies:

$$\lvert A_T \rvert \le 2m_s + 2(T+1)m_0 + u_s + (T+1)u_0$$

Tarjan SCC runs in $O(n(T+1) + m_s + (T+1)m_0 + u_s + (T+1)u_0)$, which is linear in the unrolled graph size. When all items are step-specific ($m_0 = 0, u_0 = 0$) this simplifies to $O(n(T+1) + m_s + u_s)$. The **node set** grows by a factor of $T+1$ relative to T3.1; step-specific edges (at most $2m_s + u_s$) do not grow with $T$, so the overall graph size factor is less than $T+1$ when $m_s + u_s > 0$.

**Contrapositive symmetry is preserved.** The unrolling maps each binary temporal clause to two edges related by the contrapositive involution on time-stamped literals. $G_T$ is skew-symmetric: if a path $\ell_1(t_1) \to^* \ell_2(t_2)$ exists in $G_T$, a path $\overline{\ell_2(t_2)} \to^* \overline{\ell_1(t_1)}$ also exists. Structural consequence: any SCC of $G_T$ that spans multiple time steps must contain both forward-time edges (increasing $t$) and backward-time edges (decreasing $t$, from contrapositives of forward-time clauses or from explicit backward-time clauses in the specification). A purely forward-time path can never form a cycle on its own.

**SAT / UNSAT decision.** Identical to T3.1 on the unrolled graph: satisfiable iff no time-stamped literal $x(t)$ has both $x(t)$ and $\neg x(t)$ in the same SCC of $G_T$.

**UNSAT certificate.** A time-stamped literal $x(t)$ with $C_{x(t)} = C_{\neg x(t)}$. The contradiction SCC may span literals from different time steps — a **cross-step contradiction** — or be confined to a single time step.

---

## 3. Notation

Static 2-SAT notation ($V$, $n$, $L$, $C_\ell$, $\text{ord}(C)$, SAT/UNSAT conditions) is defined in [`binary_clause_logic` §3](binary_clause_logic.md). Additional symbols:

| Symbol | Definition |
|---|---|
| $T$ | Time horizon — maximum step index; propositions range over $t \in \{0, 1, \ldots, T\}$ ($T+1$ steps total) |
| $x$ | Proposition variable ($x \in V$) |
| $x(t)$ | Time-stamped variable / positive literal: proposition $x$ at time step $t$ |
| $\neg x(t)$ | Negative literal: negation of proposition $x$ at time step $t$ |
| $L_T$ | Set of all time-stamped literals; $L_T = \{x(t), \neg x(t) \mid x \in V,\; t \in \{0, \ldots, T\}\}$, with $\lvert L_T \rvert = 2n(T+1)$ |
| $G_T = (L_T, A_T)$ | Time-unrolled implication graph |
| $C_{x(t)}$ | SCC of $G_T$ containing literal $x(t)$ |
| SAT condition | No time-stamped literal $x(t)$ has $C_{x(t)} = C_{\neg x(t)}$ |
| UNSAT certificate | Time-stamped literal $x(t)$ with $C_{x(t)} = C_{\neg x(t)}$ (the certifying SCC may span multiple time steps, but the certificate variable and step are single-valued) |
| SAT twin | Temporal clause set with exactly one satisfying assignment across all time steps |
| UNSAT twin | Temporal clause set where some $C_{x(t)} = C_{\neg x(t)}$ |

---

## 4. Spec fields (theory-specific)

Authoring fields (`TemporalClauseLogicSpec` in `theories/temporal_clause_logic/spec_models.py`, schema `schemas/temporal_clause_logic/temporal_clause_logic_spec.json`):

- **Base field:** `theory` (`"temporal_clause_logic"`).
- **Theory-specific & semantic fields:**

| Field | Type | Meaning |
|---|---|---|
| `propositions` | `list[str]` (`min_length=1`) | Inherited from T3.1 - non-empty list of unique non-empty proposition names |
| `horizon` | `StrictInt` (`>= 1`) | Time horizon $T \ge 1$; propositions are instantiated at $t \in \{0, \ldots, T\}$ |
| `clauses` | `list[TemporalClause]` (`min_length=1`) | Non-empty list of temporal 2-SAT clauses (see below) |
| `semantics` | `TemporalClauseLogicSemantics` (optional) | Operational semantics disambiguation: `horizon_steps_inclusive: True` ($0 \dots T$), `stepless_quantification: "forall_steps_0_to_horizon"`, `implication_direction: "ante_implies_cons"` (defaulted when omitted; validated fail-fast by `valid_state.validate_semantics`) |

Certified fields (`CertifiedTemporalClauseLogicSpec` in `theories/temporal_clause_logic/spec_models.py`, schema `schemas/temporal_clause_logic/certified_puzzle_spec.json`, enforces strict mutual exclusion via `sat: StrictBool`; bare MacroDAG unit output validated by `TemporalClauseLogicUnitResult` omits `sat` and enforces mutual exclusion via certificate XOR between `sat_certificate` and `unsat_certificate`):
- **SAT (`sat=True`):** requires `Model`, `true_count`, and `sat_certificate` (`TemporalClauseLogicSatCertificate`: `{"type": "truth_assignment", "assignment": ...}`); optional `uniqueness_by` (`str | None`, set to `"generator_admission"` by `solver.py`, which triggers forced-uniqueness checks in verifiers); `contradiction_var`, `contradiction_step`, `contradiction_scc`, `unsat_reason`, and `unsat_certificate` must be `None`.
- **UNSAT (`sat=False`):** requires `contradiction_var`, `contradiction_step`, `contradiction_scc`, `unsat_reason: "contradiction"`, and `unsat_certificate` (`TemporalClauseLogicUnsatCertificate`), with exact maximal SCC verification via symbolic lazy-BFS `_compute_exact_scc` (without unrolling the horizon in Pydantic); `Model`, `true_count`, `uniqueness_by`, and `sat_certificate` must be `None`. Optional fields include `twin_path`, `name`, `n`, and `solver_agreement`.

**Temporal clause schema.** Extends T3.1 clause types with an optional `"step"` field on each literal object:

*1. Implication (`ante` $\to$ `cons`):*
```json
{
  "type": "implication",
  "ante": {"var": "alarm_triggered", "negated": false, "step": 0},
  "cons": {"var": "gate_locked",     "negated": false, "step": 1}
}
```

*2. Disjunction (`literals[0]` $\vee$ `literals[1]`):*
```json
{
  "type": "disjunction",
  "literals": [
    {"var": "alarm_triggered", "negated": false, "step": 0},
    {"var": "gate_locked",     "negated": true,  "step": 1}
  ]
}
```

*3. Unit assertion (`lit`):*
```json
{
  "type": "assertion",
  "lit": {"var": "alarm_triggered", "negated": false, "step": 0}
}
```

The `"step"` field is an integer in $\{0, \ldots, T\}$ (non-bool) and is a property of each **literal object** (`ante`, `cons`, `literals[i]`, or `lit`) individually. **Explicit `"step": null` is rejected** (`ClauseLiteral._reject_explicit_null_step` and `solver.py`/`verifier.py` literal validators raise `ValueError` on `"step": null`, while `prefilter.py`/`certifying_verifier.py` return `False` — stepless literals must omit the `"step"` key altogether; note the exported JSON schemas still emit `anyOf: [{"minimum": 0, "type": "integer"}, {"type": "null"}]`, so JSON-Schema-only validation does not catch explicit `"step": null`). Atemporal clauses (both literals at the same step) are valid; cross-step clauses connect different time steps. A clause where all literals omit `"step"` is treated as stepless: it expands to $T+1$ atemporal copies, one at each step $t \in \{0, \ldots, T\}$ (clause-level synchronous expansion). Binary stepless clauses contribute $2(T+1)$ edges each (matching the $2(T+1)m_0$ term in §2); stepless unit assertions contribute $T+1$ edges each (matching the $(T+1)u_0$ term in §2). Asymmetric binary clauses — where one literal specifies `"step"` and the other omits it — are a schema validation error and are rejected before graph construction. (Unit assertions have only one literal, which may independently specify `"step"` for a step-specific unit or omit `"step"` for a stepless unit).

**Horizon constraint.** Keep $T \le 5$ for practical puzzle generation. At $T = 5$, $n = 5$: the unrolled graph has $2n(T+1) = 60$ literal nodes. The maximum edge count depends on the clause budget rule:

- **Expanded clause budget (recommended):** If the pipeline's clause cap ($\le 60$) applies to the total expanded clause count $m_{\text{eff}} = m_s + (T+1)m_0 + u_s + (T+1)u_0 \le 60$, then the unrolled graph contains at most $2m_{\text{eff}} \le 120$ directed edges.
- **Raw clause budget:** If the cap ($\le 60$) applies to raw specification items before expansion, a single stepless binary clause contributes $2(T+1) = 12$ edges; a spec of 60 stepless clauses can produce up to $12 \times 60 = 720$ edges.

Generators should enforce $m_{\text{eff}} \le 60$ to guarantee that $G_T$ stays within 120 edges. (A 2-SAT graph on $60$ nodes can hold thousands of directed edges in general; the bound here is a generation constraint, not a graph-theoretic limit.) Larger $T$ or uncontrolled stepless expansion inflates the graph size and generates prose that is too long for reliable extraction.

---

## 5. Unrolling and boundary cases

**Unrolling is a graph construction, not a solver call.** The time-indexed implication graph $G_T$ is built by instantiating the clause set at each time step and applying the standard T3.1 edge encoding to time-stamped literals. No Z3, no BFS in `solve()` — the unrolled graph is a larger static 2-SAT instance, and Tarjan SCC (plus condensation topological sort) is the only algorithm required for solving and assignment extraction. (Outside `solve()`, BFS/reachability is used by `make_twin()`, verifier uniqueness checks via `nx.has_path`, and the lazy SCC validator `_compute_exact_scc` via `_bfs_reachable`.)

**Relationship to T3.1.** At $T = 0$: $G_T$ has $2n$ nodes and is identical to the T3.1 implication graph on $n$ propositions. T3.1 is the theoretical special case $T = 0$. Note: the spec schema (§4) constrains $T \ge 1$ — a T3.2 puzzle spec with $T = 0$ fails schema validation. This is a theoretical embedding, not an instantiable pipeline input.

**Cross-step contradiction SCCs.** In T3.1, contradiction SCCs are strictly atemporal (all literals exist at an implicit single step). In T3.2, implication cycles can span multiple time steps. While a cross-step SCC can be completely satisfiable (e.g., mutual temporal dependency $x(0) \leftrightarrow y(1)$ forms SCCs $\{x(0), y(1)\}$ and $\{\neg x(0), \neg y(1)\}$ without contradiction), any cross-step SCC that contains *at least one* contradictory pair $x(t)$ and $\neg x(t)$ is a **cross-step contradiction SCC**. By contrapositive involution, if $C$ contains $\{x(t), \neg x(t)\}$, then for every literal $\ell(s) \in C$, its complement $\overline{\ell(s)}$ also belongs to $C$. Consequently, a cross-step contradiction SCC forces valid intra-step UNSAT certificates at *every* time step it visits.

*Example:* Consider the cross-step chain $x(0) \to y(1) \to \neg x(2) \to \neg y(1) \to x(0)$. Adding contrapositive edges completes the 6-node SCC $\{x(0), \neg x(0), y(1), \neg y(1), x(2), \neg x(2)\}$. All three intra-step complementary pairs land in this single SCC, yielding valid certificates at step 0 ($C_{x(0)} = C_{\neg x(0)}$), step 1 ($C_{y(1)} = C_{\neg y(1)}$), and step 2 ($C_{x(2)} = C_{\neg x(2)}$). (Note: $x(0)$ and $\neg x(2)$ co-occurring in the SCC is not itself a certificate; the 2-SAT certificate contract requires $C_{z(t)} = C_{\neg z(t)}$ for the same variable and step.)

**Unique model condition.** Inherited from T3.1, applied to all $n(T+1)$ time-stamped variables. Each $x(t)$ must be forced by the unrolled implication graph; free variables at any time step yield multiple satisfying assignments. At $T = 3$, $n = 4$: $n(T+1) = 16$ variables must each be forced — approximately $\Omega(n(T+1) \log(n(T+1)))$ clauses under *planted* random generation (unplanted uniform random 2-SAT crosses its UNSAT threshold at $m = n(T+1)$). Explicit forcing via directed temporal chains (as used by `generators/temporal_clause_logic/backward_synthesizer.py`) is more reliable.

**Boundary cases.**

| Condition | Outcome |
|---|---|
| $T = 0$, no `"step"` fields | Theoretical embedding only (not a valid schema instance — §4 requires $T \ge 1$); unrolled graph is identical to the static T3.1 implication graph |
| All clauses step-specific atemporal | No cross-step propagation; decomposes into $T+1$ independent T3.1 instances — the temporal puzzle is SAT iff *all* $T+1$ steps are SAT, and UNSAT iff *at least one* step is UNSAT |
| All clauses stepless atemporal | No cross-step propagation; $T+1$ structurally identical copies of the same T3.1 base graph — all steps are SAT iff the base graph is SAT |
| Single cross-step chain: $x(0) \to \neg x(0) \to y(1) \to \neg y(1) \to x(0)$ | All four literals in one SCC (closed 4-cycle via contrapositives); UNSAT at step 0 and step 1 — both $x(0)$ and $y(1)$ certify |
| $T > 5$ | Unrolled graph may exceed practical generation bounds; see horizon constraint |

**SAT/UNSAT inheritance.** T3.2 SAT does not imply T3.1 SAT on the same propositions: a proposition may be $x(0) = \text{True}$ and $x(1) = \text{False}$ in T3.2, which collapses to $x \wedge \neg x$ in static T3.1. T3.1 UNSAT **guarantees** T3.2 UNSAT **if** the T3.1 clauses are mapped to stepless T3.2 clauses, or are all instantiated at the same step $t^*$. This is a sufficient condition only — T3.1 UNSAT clauses mapped to cross-step positions can still yield T3.2 UNSAT if the cross-step implication structure reconstructs the contradiction cycle.

---

## 6. Solver contract

| Case | Algorithm | Certified outputs |
|---|---|---|
| SAT | Tarjan SCC on $G_T$; compute global condensation DAG topological order $\text{ord}(C)$; assign $x(t) = \text{True} \iff \text{ord}(C_{\neg x(t)}) < \text{ord}(C_{x(t)})$ for each proposition $x \in V$ and step $t \in \{0, \ldots, T\}$ (Aspvall–Plass–Tarjan rule evaluated across all time-stamped variables) | `Model` (dict: `{proposition: [bool, bool, …]}` — one bool per time step), `true_count` (int: count of True time-stamped variables across all propositions and steps $t \in \{0, \ldots, T\}$), `uniqueness_by` (`"generator_admission"`), `sat_certificate` (`{"type": "truth_assignment", "assignment": ...}`), `unsat_certificate: None` |
| UNSAT | Tarjan SCC on $G_T$; find time-stamped literal $x(t)$ with $C_{x(t)} = C_{\neg x(t)}$ | `Model: None`, `true_count: None`, `uniqueness_by: None`, `sat_certificate: None`, `contradiction_var` (str), `contradiction_step` (int), `contradiction_scc` (sorted `list[TimeStampedLiteral]` dicts `[{"var": str, "step": int, "negated": bool}, ...]`), `unsat_reason: "contradiction"`, `unsat_certificate` (`{"type": "contradiction", "var": ..., "step": ..., "scc": [...], "proof": ...}`) |

**Verification layers & cross-check engines:**
- **Pattern 1 (`verifier.py`):** `verify(spec, name="spec", require_cert=False)` cross-checks primary NetworkX Tarjan SCC (`_nx_solve`) against pure-Python `solver_bf.solve_bf` (exhaustive bitmask truth-table enumeration up to `BF_CAP = 16` over `n * (horizon + 1)` variables, degrading gracefully to `INCONCLUSIVE` above `BF_CAP`), plus modality-gated checks on `Model`/`true_count`/`sat_certificate` and `contradiction_var`/`contradiction_step`/`contradiction_scc`/`unsat_certificate`.
- **Pattern 2 (`certifying_verifier.py`):** Standalone `verify_candidate(spec) -> tuple[bool, str]` checks `Model` clause satisfaction on SAT and exact maximal Tarjan SCC closure on UNSAT in $O(|L_T| + |A_T|)$ without `pydantic` or `spec_models` (swept over `catalogs/temporal_clause_logic/canonical.json`); on SAT with `uniqueness_by == "generator_admission"`, both Pattern 1 and Pattern 2 additionally run `_check_forced_uniqueness` via `nx.has_path` in $O(|L_T|(|L_T| + |A_T|))$.
- **Pattern 3 (`replay_validator.py`):** `replay_validator(spec, model)` validates `model["Model"]` against all expanded temporal clauses in pure Python (zero NetworkX or external solver dependencies).

**Active T3.2 -> T1.1 MacroDAG interlock.** `u1:T3.2.True_count -> u2:T1.1.k` (`POPULATION_CAPACITY`, `configs/macro_dag/linear_t32_t11.json` -> `generated/macro_dag/linear_t32_t11_{sat,unsat}.json`).

**Unit-propagation prefilter.** Inherited from T3.1: if conflicting unit clauses for the same variable appear, reject before building $G_T$. This prefilter detects a contradiction if any proposition $x$ has an assertion of $x$ and an assertion of $\neg x$ in any of the following combinations:
1. **Both step-specific:** Unit $x(t)$ and unit $\neg x(t)$ with identical step $t$.
2. **Both stepless:** Stepless unit $x$ and stepless unit $\neg x$ (contradicts at all steps $t \in \{0, \ldots, T\}$).
3. **Mixed stepless / step-specific:** A stepless unit of one polarity and a step-specific unit of the opposite polarity for any $k \in \{0, \ldots, T\}$ (i.e., stepless $x$ with step-specific $\neg x(k)$, or stepless $\neg x$ with step-specific $x(k)$; contradicts at step $k$).

Any complex multi-clause contradictions beyond direct unit assertions are left to Tarjan SCC on $G_T$.

**Invariant 2 note.** UNSAT detection: `nx.strongly_connected_components` on the unrolled graph $G_T$ (component membership only). SAT assignment extraction additionally requires `nx.condensation(G_T)` followed by `nx.topological_sort` to obtain $\text{ord}(C)$ for the APT rule — `nx.strongly_connected_components` alone returns components in arbitrary order and cannot be used directly for assignment. No Z3 anywhere in T3.2, and no BFS inside `solve()`. (Outside `solve()`, `make_twin()`, uniqueness verification via `nx.has_path`, and `spec_models.py`'s `_compute_exact_scc` use BFS.) T3.2 satisfies Invariant 2 at Level 2 — the time-horizon unrolling is a graph construction step, not a solver call.

**Port naming (MacroDAG interface).** Following the port schema in `theories/interlock_registry.py`:
- Out-ports (UpperSnakeCase): `Model` (dict — time-indexed truth assignment, proposition -> list of bools indexed by time step), `True_count` (int — count of True time-stamped variables across all propositions and time steps; `formal_record_key: "true_count"`; `None` on UNSAT)
- In-ports (snake_case): `propositions` (list), `clauses` (list), `horizon` (int)

---

## 7. Equivalence check

Extends the T3.1 gate with a horizon check. Unlike T3.1 (`bool | None`), T3.2 performs no variable-renaming permutation search and returns `False` (never `None`) whenever proposition-name sets or horizons differ. For propositions with preserved canonical names (the standard extraction path):

1. **Proposition-set equality** — same proposition names.
2. **Horizon equality** — `spec_orig["horizon"] == spec_extr["horizon"]`.
3. **Truth-table equality on the unrolled formula** — evaluate both clause sets on all $2^{n(T+1)}$ time-indexed assignments and check agreement.

At $T = 3$, $n = 4$: $n(T+1) = 16$, yielding $2^{16} = 65{,}536$ assignments — fast ($< 1$ second in Python). Full truth-table evaluation cost is $O(m_{\text{eff}} \cdot 2^{n(T+1)})$ where $m_{\text{eff}} = m_s + (T+1)m_0 + u_s + (T+1)u_0$ is the total expanded clause count. To guarantee test execution stays well within timeout limits, the enumeration threshold is capped at $n(T+1) \le 16$.

**Practical fallback for $n(T+1) > 16$ (2-SAT Mutual Clause Entailment):**
When $n(T+1) > 16$, exact truth-table evaluation is replaced by mutual 2-CNF clause entailment using reachability on the unrolled implication graphs. This runs in $O(\lvert L_T \rvert^3 + m_{\text{eff}})$ time without an external SAT solver.

1. **Satisfiability Check (Tarjan SCC):**
   - If both specifications are UNSAT (each contains at least one contradiction SCC $C_{\ell} = C_{\overline{\ell}}$), they are semantically equivalent ($\mathcal{M} = \emptyset$). Return `True`.
   - If exactly one specification is UNSAT, return `False`.

2. **Mutual Entailment Check (for SAT instances):**
   Two satisfiable 2-CNF formulas $\Phi_1$ and $\Phi_2$ are equivalent iff $\Phi_1 \models \Phi_2$ and $\Phi_2 \models \Phi_1$. Given the strict transitive reachability relation $R = \{ (u, v) \mid u \to^+ v \text{ in } G_T \}$ computed via `nx.transitive_closure(..., reflexive=False)` (default; tautologies are handled explicitly via `u == _neg(v)`):
   - A unit clause $(u)$ is entailed by $R$ iff $(\overline{u}, u) \in R$ (i.e., $\overline{u}$ reaches $u$, forcing $u = \text{True}$).
   - A binary clause $(u \vee v)$ is entailed by $R$ iff:

     $$u = \overline{v} \quad\lor\quad (\overline{u}, u) \in R \quad\lor\quad (\overline{v}, v) \in R \quad\lor\quad (\overline{u}, v) \in R$$

     (either the clause is a tautology, $u$ is forced True, $v$ is forced True, or $\overline{u}$ implies $v$).

This check is mathematically exact for all 2-CNF formulas: it correctly collapses transitive shortcuts, alternative cycle bases, subsumed clauses from forced variables, and distinct UNSAT contradiction proofs without false negatives.

```python
import networkx as nx

def _compile_bitmask_clauses(
    clauses: list[dict], prop_to_idx: dict[str, int], horizon: int,
) -> tuple[list[tuple[int, int]], list[tuple[int, int, int, int]]]:
    stride = horizon + 1
    units: list[tuple[int, int]] = []
    binaries: list[tuple[int, int, int, int]] = []
    for clause in clauses:
        ctype = clause["type"]
        if ctype == "assertion":
            lit = clause["lit"]
            v_off = prop_to_idx[lit["var"]] * stride
            neg = int(lit["negated"])
            if "step" in lit:
                units.append((v_off + lit["step"], neg))
            else:
                for t in range(stride):
                    units.append((v_off + t, neg))
        elif ctype == "implication":
            ante, cons = clause["ante"], clause["cons"]
            a_off = prop_to_idx[ante["var"]] * stride
            c_off = prop_to_idx[cons["var"]] * stride
            a_neg_disj, c_neg = int(not ante["negated"]), int(cons["negated"])
            if "step" in ante:
                binaries.append((a_off + ante["step"], a_neg_disj, c_off + cons["step"], c_neg))
            else:
                for t in range(stride):
                    binaries.append((a_off + t, a_neg_disj, c_off + t, c_neg))
        elif ctype == "disjunction":
            l0, l1 = clause["literals"]
            off0, off1 = prop_to_idx[l0["var"]] * stride, prop_to_idx[l1["var"]] * stride
            neg0, neg1 = int(l0["negated"]), int(l1["negated"])
            if "step" in l0:
                binaries.append((off0 + l0["step"], neg0, off1 + l1["step"], neg1))
            else:
                for t in range(stride):
                    binaries.append((off0 + t, neg0, off1 + t, neg1))
        else:
            raise ValueError(f"unknown clause type {ctype!r}")
    return units, binaries

def _mask_satisfies(mask: int, units: list[tuple[int, int]], binaries: list[tuple[int, int, int, int]]) -> bool:
    for idx, falsified_bit in units:
        if ((mask >> idx) & 1) == falsified_bit:
            return False
    for idx0, fb0, idx1, fb1 in binaries:
        if ((mask >> idx0) & 1) == fb0 and ((mask >> idx1) & 1) == fb1:
            return False
    return True

def _clause_entailed(TC: nx.DiGraph, disj_clause: tuple[LitNode, ...]) -> bool:
    if len(disj_clause) == 1:
        u = disj_clause[0]
        return TC.has_edge(_neg(u), u)
    u, v = disj_clause
    return (
        u == _neg(v)
        or TC.has_edge(_neg(u), v)
        or TC.has_edge(_neg(u), u)
        or TC.has_edge(_neg(v), v)
    )

# Method on TemporalClauseLogicTheory (theories/temporal_clause_logic/solver.py)
def equivalence_check(self, spec_orig: dict, spec_extr: dict) -> bool:
    if not _spec_valid(spec_orig) or not _spec_valid(spec_extr):
        return False
    props_orig = set(spec_orig["propositions"])
    props_extr = set(spec_extr["propositions"])
    if props_orig != props_extr or spec_orig["horizon"] != spec_extr["horizon"]:
        return False

    horizon: int = spec_orig["horizon"]
    sorted_props = sorted(props_orig)
    total_vars = len(sorted_props) * (horizon + 1)

    if total_vars <= 16:
        prop_to_idx = {p: i for i, p in enumerate(sorted_props)}
        units_orig, bins_orig = _compile_bitmask_clauses(
            spec_orig["clauses"], prop_to_idx, horizon
        )
        units_extr, bins_extr = _compile_bitmask_clauses(
            spec_extr["clauses"], prop_to_idx, horizon
        )
        for mask in range(1 << total_vars):
            sat_o = _mask_satisfies(mask, units_orig, bins_orig)
            sat_e = _mask_satisfies(mask, units_extr, bins_extr)
            if sat_o != sat_e:
                return False
        return True

    G_orig = _build_implication_graph(sorted_props, spec_orig["clauses"], horizon)
    G_extr = _build_implication_graph(sorted_props, spec_extr["clauses"], horizon)

    unsat_orig = _find_contradiction_scc(G_orig, sorted_props, horizon) is not None
    unsat_extr = _find_contradiction_scc(G_extr, sorted_props, horizon) is not None
    if unsat_orig or unsat_extr:
        return unsat_orig == unsat_extr

    TC_orig = nx.transitive_closure(G_orig)
    TC_extr = nx.transitive_closure(G_extr)

    expanded_orig = _expand_disjunctive_clauses(spec_orig["clauses"], horizon)
    expanded_extr = _expand_disjunctive_clauses(spec_extr["clauses"], horizon)

    return all(_clause_entailed(TC_orig, c) for c in expanded_extr) and all(
        _clause_entailed(TC_extr, c) for c in expanded_orig
    )
```

No external solver in the gate.
