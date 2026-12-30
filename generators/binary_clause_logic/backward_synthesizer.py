"""
Backward synthesizer for binary_clause_logic puzzles (T3.1).

Samples a random proposition set, picks a target assignment M, builds a
forcing implication per variable (guarantees all variables are forced by
construction), adds at least one disjunction clause (OR coverage constraint),
then runs the admission gate, the solver, the twin check, and the full gate
chain before certifying.

OR coverage constraint: every spec must contain at least one disjunction
clause on the critical solution path so that pure Horn logic is not the
only exercised path.

Admission gate (invariant 5): before emitting a spec, every variable must
have exactly one forcing direction in the implication graph H. Free variables
(no forcing path in either direction) cause re-sampling.
"""

import argparse
import copy
import json
import random
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import networkx as nx

from cspgen._cli_envelope import emit_json, emit_synthesis_error, parse_args_json_aware
from theories.binary_clause_logic.certifying_verifier import verify_candidate
from theories.binary_clause_logic.solver import (
    BinaryClauseLogicTheory,
    _build_implication_graph,
)
from theories.binary_clause_logic.spec_models import CertifiedBinaryClauseLogicSpec
from verifiers.gates import run_gates

_THEORY = BinaryClauseLogicTheory()


def _all_variables_forced(H: nx.DiGraph, propositions: list) -> bool:
    """
    Invariant 5: every variable must have a forcing path in exactly one direction.

    A variable x is forced True  iff has_path(H, neg_x, x).
    A variable x is forced False iff has_path(H, x, neg_x).
    Returns False if any variable has no path in either direction (free variable).
    """
    for x in propositions:
        forced_true = nx.has_path(H, "\u00ac" + x, x)
        forced_false = nx.has_path(H, x, "\u00ac" + x)
        if not forced_true and not forced_false:
            return False
    return True


def _certify_sat(spec: dict, result_sat) -> dict:
    """
    Build a certified dict from spec + SAT formal_record.
    Copies spec deeply, adds all formal_record fields required by
    CertifiedBinaryClauseLogicSpec.
    """
    certified = copy.deepcopy(spec)
    rec = result_sat.formal_record
    certified["Model"] = copy.deepcopy(rec["Model"])
    certified["true_count"] = rec["true_count"]
    certified["uniqueness_by"] = rec["uniqueness_by"]
    certified["contradiction_var"] = rec["contradiction_var"]
    certified["contradiction_scc"] = rec["contradiction_scc"]
    certified["unsat_reason"] = rec["unsat_reason"]
    certified["sat_certificate"] = copy.deepcopy(rec["sat_certificate"])
    certified["unsat_certificate"] = rec["unsat_certificate"]
    return certified


def _certify_unsat(twin_spec: dict, result_unsat) -> dict:
    """
    Build a certified dict from twin_spec + UNSAT formal_record.
    """
    certified = copy.deepcopy(twin_spec)
    rec = result_unsat.formal_record
    certified["Model"] = rec["Model"]
    certified["true_count"] = rec["true_count"]
    certified["uniqueness_by"] = rec["uniqueness_by"]
    certified["contradiction_var"] = rec["contradiction_var"]
    certified["contradiction_scc"] = copy.deepcopy(rec["contradiction_scc"])
    certified["unsat_reason"] = rec["unsat_reason"]
    certified["sat_certificate"] = rec["sat_certificate"]
    certified["unsat_certificate"] = copy.deepcopy(rec["unsat_certificate"])
    return certified


def _build_critical_path_clauses(
    propositions: list[str],
    assignment: dict[str, bool],
    rng: random.Random,
) -> list[dict]:
    """Build a multi-step critical-path chain forcing all propositions to assignment."""
    order = list(propositions)
    rng.shuffle(order)

    def _true_lit(p: str) -> dict:
        return {"var": p, "negated": not assignment[p]}

    def _false_lit(p: str) -> dict:
        return {"var": p, "negated": assignment[p]}

    # Seed order[0] via unit assertion
    clauses: list[dict] = [{"type": "assertion", "lit": _true_lit(order[0])}]

    # Force order[1] via a critical-path disjunction
    first_pair = [_false_lit(order[0]), _true_lit(order[1])]
    if rng.random() < 0.5:
        first_pair.reverse()
    clauses.append({"type": "disjunction", "literals": first_pair})

    # Chain remaining propositions from order[1..k-1]
    for k in range(2, len(order)):
        prev = order[k - 1] if k == 2 else order[rng.randrange(1, k)]
        if k == 2 or rng.random() < 0.7:
            clauses.append({
                "type": "implication",
                "ante": _true_lit(prev),
                "cons": _true_lit(order[k]),
            })
        else:
            pair = [_false_lit(prev), _true_lit(order[k])]
            if rng.random() < 0.5:
                pair.reverse()
            clauses.append({"type": "disjunction", "literals": pair})

    rng.shuffle(clauses)
    return clauses


def _clause_vars(clause: dict) -> set[str]:
    ctype = clause["type"]
    if ctype == "assertion":
        return {clause["lit"]["var"]}
    if ctype == "implication":
        return {clause["ante"]["var"], clause["cons"]["var"]}
    return {clause["literals"][0]["var"], clause["literals"][1]["var"]}


def _forced_vars(H: nx.DiGraph, propositions: list[str]) -> dict[str, bool]:
    """Return mapping of uniquely forced propositions to their forced truth values."""
    forced: dict[str, bool] = {}
    for x in propositions:
        forced_true = nx.has_path(H, "\u00ac" + x, x)
        forced_false = nx.has_path(H, x, "\u00ac" + x)
        if forced_true and not forced_false:
            forced[x] = True
        elif forced_false and not forced_true:
            forced[x] = False
    return forced


def _preserves_critical_disjunction(
    propositions: list[str],
    clauses: list[dict],
) -> bool:
    non_disj = [c for c in clauses if c["type"] != "disjunction"]
    H_non_disj = _build_implication_graph(propositions, non_disj)
    return not _all_variables_forced(H_non_disj, propositions)


def _add_balanced_extra_clause(
    propositions: list[str],
    assignment: dict[str, bool],
    clauses: list[dict],
    rng: random.Random,
) -> list[dict]:
    """
    Append one compatible binary clause so replacing a binary clause in UNSAT
    preserves full proposition coverage, clause count, and clause-type counts.
    """
    def _true_lit(p: str) -> dict:
        return {"var": p, "negated": not assignment[p]}

    def _false_lit(p: str) -> dict:
        return {"var": p, "negated": assignment[p]}

    counts = {p: 0 for p in propositions}
    for c in clauses:
        for v in _clause_vars(c):
            counts[v] += 1

    pairs = [(a, b) for a in propositions for b in propositions if a != b]
    rng.shuffle(pairs)
    # Prefer touching leaf propositions (degree 1) so replacing a leaf forcing clause
    # still leaves every proposition referenced in the UNSAT twin.
    pairs.sort(key=lambda ab: min(counts[ab[0]], counts[ab[1]]))

    for a, b in pairs:
        clause_types = ["implication", "disjunction"]
        rng.shuffle(clause_types)
        for ctype in clause_types:
            if ctype == "implication":
                extra: dict = {
                    "type": "implication",
                    "ante": _true_lit(a),
                    "cons": _true_lit(b),
                }
            else:
                lits = [_false_lit(a), _true_lit(b)]
                if rng.random() < 0.5:
                    lits.reverse()
                extra = {"type": "disjunction", "literals": lits}
            if extra in clauses:
                continue
            augmented = list(clauses) + [extra]
            if _preserves_critical_disjunction(propositions, augmented):
                rng.shuffle(augmented)
                return augmented
    return list(clauses)


def _make_balanced_twin(spec: dict, rng: random.Random) -> dict:
    """
    Construct an UNSAT twin with exact same clause count and clause-type counts.

    Replaces a binary clause whose removal leaves >= 2 forced variables (preferring
    removals that keep every proposition referenced) with a contradicting clause
    of the exact same type over two distinct already-forced variables.
    """
    propositions: list[str] = spec["propositions"]
    clauses: list[dict] = spec["clauses"]
    prop_set = set(propositions)

    full_cover: list[tuple[int, str, dict[str, bool]]] = []
    partial_cover: list[tuple[int, str, dict[str, bool]]] = []
    single_forced: list[tuple[int, str, dict[str, bool]]] = []

    for idx, clause in enumerate(clauses):
        ctype = clause["type"]
        if ctype not in ("implication", "disjunction"):
            continue
        remaining = clauses[:idx] + clauses[idx + 1 :]
        if not remaining:
            continue
        H_minus = _build_implication_graph(propositions, remaining)
        forced = _forced_vars(H_minus, propositions)
        if len(forced) >= 2:
            covered = set().union(*(_clause_vars(c) for c in remaining))
            if covered == prop_set:
                full_cover.append((idx, ctype, forced))
            else:
                partial_cover.append((idx, ctype, forced))
        elif len(forced) == 1:
            single_forced.append((idx, ctype, forced))

    bucket = full_cover or partial_cover or single_forced
    if not bucket:
        raise ValueError("balanced twin: no replaceable binary clause found")

    idx, ctype, forced = rng.choice(bucket)
    forced_names = sorted(forced.keys())
    if len(forced_names) >= 2:
        a, b = rng.sample(forced_names, 2)
    else:
        a = b = forced_names[0]

    a_true = {"var": a, "negated": not forced[a]}
    a_false = {"var": a, "negated": forced[a]}
    b_false = {"var": b, "negated": forced[b]}

    if ctype == "implication":
        replacement: dict = {"type": "implication", "ante": a_true, "cons": b_false}
    else:
        pair = [a_false, b_false]
        if rng.random() < 0.5:
            pair.reverse()
        replacement = {"type": "disjunction", "literals": pair}

    twin = copy.deepcopy(spec)
    twin["clauses"][idx] = replacement
    return twin


def _unit_propagation_depths(clauses: list[dict]) -> dict[str, int]:
    """Return, per proposition, the unit-propagation round (from 0) that first forces it."""
    lits_by_clause: list[list[tuple[str, bool]]] = []
    for c in clauses:
        if c["type"] == "assertion":
            lits_by_clause.append([(c["lit"]["var"], c["lit"]["negated"])])
        elif c["type"] == "implication":
            lits_by_clause.append([
                (c["ante"]["var"], not c["ante"]["negated"]),
                (c["cons"]["var"], c["cons"]["negated"]),
            ])
        else:
            lits_by_clause.append([(lit["var"], lit["negated"]) for lit in c["literals"]])
    falsified: set[tuple[str, bool]] = set()
    depths: dict[str, int] = {}
    depth = 0
    while True:
        units = {
            open_lits[0]
            for lits in lits_by_clause
            if len(open_lits := [lit for lit in lits if lit not in falsified]) == 1
            and open_lits[0][0] not in depths
        }
        if not units:
            return depths
        for var, negated in units:
            depths[var] = depth
            falsified.add((var, not negated))
        depth += 1


def _make_paired_decoy_twins(
    propositions: list[str],
    assignment: dict[str, bool],
    base: list[dict],
    rng: random.Random,
) -> tuple[list[dict], list[dict]]:
    """
    Add three clauses to a uniquely forced base and return (SAT clauses, UNSAT clauses).

    _make_balanced_twin replaces a clause with one that opposes a forced literal, so two
    clauses concluding X and not X, or a variable mentioned less often, give UNSAT away.
    Here no base clause is dropped. Writing xT / xF for the literals of x that are true /
    false under the forced assignment, the added clauses are

        both:   xF -> uF   (redundant)
        SAT:    uF -> vF   (vacuous)          uT -> wT  (redundant)
        UNSAT:  uT -> vF   (contradiction)    uF -> wT  (vacuous)

    Only the pairing of antecedents with consequents differs. Both twins share every clause
    position and type, every literal's number of uses as antecedent and as consequent, and
    every pair of variables that share a clause. The shared clause gives uF a supporting
    clause too, so finding which of uT and uF holds takes propagation from the assertion.
    x and w are forced no later than u and the round after u, so that neither redundant
    clause shortens the propagation.
    """
    depths = _unit_propagation_depths(base)
    pairs = {frozenset(_clause_vars(c)) for c in base}
    choices = [
        (u, v, w, x)
        for u in propositions
        if depths[u] > 0
        for v in propositions
        if v != u and frozenset((u, v)) not in pairs
        for w in propositions
        if w not in (u, v) and frozenset((u, w)) not in pairs
        if depths[w] <= depths[u] + 1
        for x in propositions
        if x not in (u, v, w) and depths[x] <= depths[u]
    ]
    if not choices:
        raise ValueError("paired decoys: no proposition with two unlinked partners")
    deep = [c for c in choices if depths[c[1]] >= depths[c[0]] - 1]
    u, v, w, x = rng.choice(deep or choices)

    def _shape(ante_var: str, cons_var: str, cons_true: bool) -> tuple[dict, dict]:
        """Return the clause for a false and for a true antecedent, in one shared layout."""
        cons = {"var": cons_var, "negated": assignment[cons_var] != cons_true}
        as_disjunction = rng.random() < 0.5
        reverse = rng.random() < 0.5
        variants = []
        for ante_true in (False, True):
            ante = {"var": ante_var, "negated": assignment[ante_var] != ante_true}
            if as_disjunction:
                lits = [{**ante, "negated": not ante["negated"]}, dict(cons)]
                if reverse:
                    lits.reverse()
                variants.append({"type": "disjunction", "literals": lits})
            else:
                variants.append({"type": "implication", "ante": ante, "cons": dict(cons)})
        return variants[0], variants[1]

    support, _ = _shape(x, u, False)
    vacuous_v, contradiction = _shape(u, v, False)
    vacuous_w, redundant = _shape(u, w, True)

    order = list(range(len(base) + 3))
    rng.shuffle(order)
    twins = []
    for decoys in ([vacuous_v, redundant], [contradiction, vacuous_w]):
        clauses = copy.deepcopy([*base, support, *decoys])
        twins.append([clauses[i] for i in order])
    return twins[0], twins[1]


def _validate_synth_params(
    n: int | None,
    budget: int,
    target_true_count: int | None,
) -> None:
    """Validate boundary parameters for binary_clause_logic synthesis."""
    if isinstance(budget, bool) or not isinstance(budget, int) or budget <= 0:
        raise ValueError(f"budget must be >= 1 (integer, not bool), got {budget!r}")
    if n is not None:
        if isinstance(n, bool) or not isinstance(n, int) or n < 2:
            raise ValueError(f"n must be an integer >= 2, got {n!r}")
    if target_true_count is not None:
        if isinstance(target_true_count, bool) or not isinstance(target_true_count, int):
            raise ValueError(
                f"target_true_count must be an integer >= 0 (not bool), got {target_true_count!r}"
            )
        if target_true_count < 0:
            raise ValueError(
                f"target_true_count must be >= 0, got {target_true_count!r}"
            )
        if n is not None and target_true_count > n:
            raise ValueError(
                f"target_true_count ({target_true_count}) exceeds n ({n})"
            )


def _choose_proposition_count(
    n: int | None,
    target_true_count: int | None,
    rng: random.Random,
) -> int:
    """Select proposition count n compatible with target_true_count."""
    if n is not None:
        return n
    if target_true_count is None:
        return rng.choice([3, 4, 5])
    default_compatible = [nv for nv in (3, 4, 5) if nv >= target_true_count]
    if default_compatible:
        return rng.choice(default_compatible)
    return rng.choice([target_true_count, target_true_count + 1, target_true_count + 2])


def _sample_target_assignment(
    propositions: list[str],
    target_true_count: int | None,
    rng: random.Random,
) -> dict[str, bool]:
    """Sample a target truth assignment, optionally matching exact target_true_count."""
    if target_true_count is None:
        return {prop: rng.random() < 0.5 for prop in propositions}
    true_props = set(rng.sample(propositions, target_true_count))
    return {prop: (prop in true_props) for prop in propositions}


def _synthesize_core(  # noqa: C901  # Structural: inherent budget search loop
    n: int | None,
    budget: int = 500,
    seed=None,
    *,
    balanced_twin: bool = False,
    paired_decoys: bool = False,
    target_true_count: int | None = None,
):
    """
    Run the synthesis loop.
    Returns (candidate, result_sat, twin, result_unsat) or None if budget exhausted.
    """
    _validate_synth_params(n, budget, target_true_count)
    if paired_decoys and not balanced_twin:
        raise ValueError("paired_decoys requires balanced_twin=True")
    if paired_decoys and n is not None and n < 4:
        raise ValueError(f"paired_decoys requires n >= 4, got {n!r}")

    rng = random.Random(seed)

    for _ in range(budget):
        # Step 1: sample n propositions
        actual_n = _choose_proposition_count(n, target_true_count, rng)
        propositions = [f"prop_{i}" for i in range(actual_n)]

        # Step 2: choose target assignment M
        assignment = _sample_target_assignment(propositions, target_true_count, rng)

        # Step 3: build multi-step critical-path chain (assertion + disjunction + implications)
        clauses = _build_critical_path_clauses(propositions, assignment, rng)
        paired_twin: dict | None = None
        if paired_decoys:
            try:
                clauses, unsat_clauses = _make_paired_decoy_twins(
                    propositions, assignment, clauses, rng
                )
            except ValueError:
                continue
            if not _preserves_critical_disjunction(propositions, clauses):
                continue
            paired_twin = {
                "theory": "binary_clause_logic",
                "propositions": list(propositions),
                "clauses": unsat_clauses,
            }
        elif balanced_twin:
            clauses = _add_balanced_extra_clause(propositions, assignment, clauses, rng)

        candidate = {
            "theory": "binary_clause_logic",
            "propositions": propositions,
            "clauses": clauses,
        }

        # Step 4: prefilter (TC1 unit-propagation check)
        if not _THEORY.prefilter(candidate):
            continue

        # Step 5: solve and verify true_count when requested
        result_sat = _THEORY.solve(candidate)
        if not result_sat.sat:
            continue
        if (
            target_true_count is not None
            and result_sat.formal_record["true_count"] != target_true_count
        ):
            continue

        # Step 6: admission gate -- invariant 5
        H = _build_implication_graph(propositions, clauses)
        if not _all_variables_forced(H, propositions):
            continue

        # Step 7: build UNSAT twin; solve it; verify it is UNSAT
        try:
            if paired_twin is not None:
                twin = paired_twin
            elif balanced_twin:
                twin = _make_balanced_twin(candidate, rng)
            else:
                twin = _THEORY.make_twin(candidate)
        except ValueError:
            continue

        if balanced_twin and len(twin["clauses"]) != len(candidate["clauses"]):
            continue

        result_unsat = _THEORY.solve(twin)
        if result_unsat.sat:
            continue

        # Step 8: run full gate chain
        gate_result = run_gates(candidate, result_sat, result_unsat)
        if not gate_result.passed:
            continue

        return candidate, result_sat, twin, result_unsat

    return None


def synthesize(
    n: int | None = None,
    budget: int = 500,
    seed=None,
    target_true_count: int | None = None,
) -> dict | None:
    """
    Return a certified SAT binary_clause_logic spec dict, or None if budget exhausted.

    n:                 number of propositions; None means sample a compatible n.
    budget:            max candidate proposals before giving up.
    seed:              RNG seed for reproducibility.
    target_true_count: optional exact count of True propositions in the unique model (0..n).
    """
    result = _synthesize_core(n, budget, seed, target_true_count=target_true_count)
    if result is None:
        return None
    candidate, result_sat, _twin, _result_unsat = result
    certified = _certify_sat(candidate, result_sat)
    ok, reason = verify_candidate(certified)
    if not ok:
        raise RuntimeError(f"synthesize: verify_candidate failed on SAT output: {reason}")
    CertifiedBinaryClauseLogicSpec.model_validate(certified)
    if target_true_count is not None and certified["true_count"] != target_true_count:
        raise RuntimeError(
            f"synthesize: certified true_count={certified['true_count']} "
            f"does not match target_true_count={target_true_count}"
        )
    return certified


def synthesize_pair(
    n: int | None = None,
    budget: int = 500,
    seed=None,
    target_true_count: int | None = None,
    *,
    balanced_twin: bool = False,
    paired_decoys: bool = False,
) -> tuple[dict, dict]:
    """
    Return (certified SAT dict, certified UNSAT dict) for a binary_clause_logic puzzle.

    When balanced_twin=True, the UNSAT twin matches the SAT spec's exact clause count
    and clause-type counts by replacing a binary clause with a contradicting clause
    of the same type over already-forced variables.

    paired_decoys=True (requires balanced_twin=True and n >= 4 when n is given) also makes
    both twins use every literal equally often; see _make_paired_decoy_twins.

    Raises RuntimeError if budget is exhausted.
    """
    result = _synthesize_core(
        n,
        budget,
        seed,
        balanced_twin=balanced_twin,
        paired_decoys=paired_decoys,
        target_true_count=target_true_count,
    )
    if result is None:
        raise RuntimeError(
            f"No certifiable puzzle found within budget={budget} for n={n!r}"
        )
    candidate, result_sat, twin, result_unsat = result

    sat_certified = _certify_sat(candidate, result_sat)
    ok_sat, reason_sat = verify_candidate(sat_certified)
    if not ok_sat:
        raise RuntimeError(f"synthesize_pair: verify_candidate failed on SAT output: {reason_sat}")
    CertifiedBinaryClauseLogicSpec.model_validate(sat_certified)
    if target_true_count is not None and sat_certified["true_count"] != target_true_count:
        raise RuntimeError(
            f"synthesize_pair: certified true_count={sat_certified['true_count']} "
            f"does not match target_true_count={target_true_count}"
        )

    unsat_certified = _certify_unsat(twin, result_unsat)
    ok_unsat, reason_unsat = verify_candidate(unsat_certified)
    if not ok_unsat:
        raise RuntimeError(
            f"synthesize_pair: verify_candidate failed on UNSAT output: {reason_unsat}"
        )
    CertifiedBinaryClauseLogicSpec.model_validate(unsat_certified)

    if balanced_twin and len(unsat_certified["clauses"]) != len(sat_certified["clauses"]):
        raise RuntimeError("synthesize_pair: balanced_twin violated clause count parity")

    return sat_certified, unsat_certified


def build_parser(cfg: dict[str, Any] | None = None) -> argparse.ArgumentParser:
    """Build CLI argument parser for binary_clause_logic synthesis."""
    _ = cfg
    parser = argparse.ArgumentParser(
        description="Synthesize a certified binary_clause_logic puzzle pair."
    )
    parser.add_argument(
        "--n",
        type=int,
        default=None,
        help="Number of propositions (default: sampled from {3, 4, 5}).",
    )
    parser.add_argument(
        "--target-true-count",
        type=int,
        default=None,
        dest="target_true_count",
        help="Target count of True propositions in the unique SAT model (0..n).",
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=500,
        help="Max candidate proposals (default: 500).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="RNG seed for reproducibility.",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        help="Output path stem. Writes <stem>_sat.json and <stem>_unsat.json.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Emit structured JSON result or error envelope to stdout.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for binary_clause_logic synthesis."""
    args, json_mode, code = parse_args_json_aware(build_parser(), argv)
    if args is None:
        return code

    sat_path: Path | None = None
    unsat_path: Path | None = None
    try:
        sat_spec, unsat_spec = synthesize_pair(
            n=args.n,
            budget=args.budget,
            seed=args.seed,
            target_true_count=args.target_true_count,
        )
        if args.output:
            base = Path(args.output)
            name_stem = base.stem if base.suffix.lower() == ".json" else base.name
            sat_path = base.parent / f"{name_stem}_sat.json"
            unsat_path = base.parent / f"{name_stem}_unsat.json"
            sat_path.parent.mkdir(parents=True, exist_ok=True)
            sat_path.write_text(json.dumps(sat_spec, indent=2) + "\n", encoding="utf-8")
            unsat_path.write_text(json.dumps(unsat_spec, indent=2) + "\n", encoding="utf-8")
    except (RuntimeError, ValueError, TypeError, OSError) as exc:
        if json_mode:
            return emit_synthesis_error(exc)
        if isinstance(exc, OSError) and not isinstance(exc, TimeoutError):
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        raise

    if args.output and not json_mode:
        print(f"Written: {sat_path}", file=sys.stderr)
        print(f"Written: {unsat_path}", file=sys.stderr)

    if json_mode:
        emit_json(
            {
                "ok": True,
                "theory": "binary_clause_logic",
                "output_path": str(sat_path) if sat_path is not None else None,
                "unsat_output_path": str(unsat_path) if unsat_path is not None else None,
                "spec": sat_spec,
            }
        )
    else:
        print(json.dumps(sat_spec, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
