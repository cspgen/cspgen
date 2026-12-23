"""Theory-aware L3 adapt() prompt builder, 1-shot exemplars, and semantic repair diffs."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

_PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"

_BANNED_PHRASES = (
    "cannot, can't, must not, must never, forbidden, prohibited, "
    "not permitted, not allowed, unable, therefore, it follows that, "
    "capacity:, k:, budget:, deadline:, workers:, horizon:, clauses:"
)

_THEORY_GUIDANCE: dict[str, tuple[str, str]] = {
    "pair_exclusion": (
        "transport crossing narrative",
        "Keep every traveler name, the escort name, every incompatible pair, and the exact "
        "passenger capacity numeral intact. Paragraph 1 introduces the escort and travelers; "
        "Paragraph 2 describes the setting and exact vessel capacity; Paragraph 3 conveys "
        "which pairs clash when left unsupervised without the escort.",
    ),
    "bipartite_vertex_cover": (
        "network monitoring narrative",
        "Keep every vertex name verbatim, every direct link/edge between pairs of vertices, "
        "and the exact cover limit numeral intact so every link has at least one chosen endpoint.",
    ),
    "weighted_exclusion": (
        "weighted selection narrative",
        "Keep every item name verbatim, every item's exact numeric weight, every conflicting "
        "pair (at least one member of each pair must be selected), and the exact total weight budget.",
    ),
    "step_precedence": (
        "sequential workflow narrative",
        "Keep every task name verbatim and every directed before->after precedence dependency "
        "clear across the story without adding or dropping tasks or dependencies.",
    ),
    "critical_path_scheduling": (
        "parallel project scheduling narrative",
        "Keep every task name verbatim, every task's exact duration, every directed ordering "
        "dependency, the fact that independent tasks may run concurrently, and the exact deadline.",
    ),
    "parallel_workflow_cover": (
        "multi-worker workflow routing narrative",
        "Keep every task name verbatim, every directed ordering dependency, the exact available "
        "worker count, and the rule that consecutive tasks on one worker must have a direct or "
        "transitive dependency path while independent tasks go on separate workers.",
    ),
    "binary_clause_logic": (
        "propositional state narrative",
        "Keep every proposition name verbatim and preserve the exact polarity and connective "
        "(assertion, implication, or disjunction) of every clause without omitting or altering any.",
    ),
    "temporal_clause_logic": (
        "discrete-step temporal monitoring narrative",
        "Keep every proposition name verbatim, state the exact maximum step index horizon "
        "(discrete steps 0 through T inclusive), distinguish stepped clauses (at step t) from "
        "stepless clauses (at every step 0..T), and preserve every literal polarity and connective.",
    ),
}

_LIST_ENTITY_KEYS: tuple[str, ...] = ("objects", "entities", "vertices", "propositions")
_PAIR_RELATION_KEYS: tuple[tuple[str, bool], ...] = (
    ("predation", False),
    ("edges", False),
    ("conflicts", False),
    ("dependencies", True),
)
_SCALAR_KEYS: tuple[str, ...] = ("capacity", "k", "budget", "deadline", "workers", "horizon")
_ENTITY_MAP_KEYS: tuple[str, ...] = ("durations", "weights")


def load_adapt_exemplar(theory_name: str) -> str:
    """Load the curated 1-shot L3 exemplar for a Core Suite theory."""
    path = _PROMPTS_DIR / theory_name / "adapt_exemplar.txt"
    if not path.is_file():
        raise FileNotFoundError(
            f"L3 adapt exemplar not found for theory {theory_name!r} (expected {path})"
        )
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"L3 adapt exemplar is empty: {path}")
    return text


def build_adapt_prompt(
    l0_prose: str,
    theory_name: str = "pair_exclusion",
    *,
    repair_summary: str | None = None,
) -> str:
    """Build the theory-specific 3-paragraph L3 adaptation prompt with 1-shot exemplar."""
    setting_label, theory_rule = _THEORY_GUIDANCE.get(
        theory_name,
        (
            "continuous three-paragraph narrative",
            "Keep every entity name, relation, and numeric bound exact and verifiable.",
        ),
    )
    exemplar = load_adapt_exemplar(theory_name)
    parts = [
        f"Rewrite the scene below as a {setting_label} in exactly three continuous prose "
        "paragraphs separated by one blank line.\n\n"
        f"Theory requirements: {theory_rule}\n\n"
        "Never state a rule, limit, or prohibition in meta-puzzle terms. Do not use any of "
        f"these words or phrases anywhere in the text: {_BANNED_PHRASES}.\n\n"
        "Format: exactly three plain prose paragraphs. No headings, bullet points, numbered "
        "lists, bold, italics, tables, or labels such as 'Paragraph 1'.\n\n"
        "Objects: do not mention cages, boxes, crates, barrels, sacks, ropes, leashes, carts, "
        "rafts, or second boats.\n\n"
        "Names & numbers: keep every identifier name and exact numeral verbatim from the scene "
        "below. Do not add or drop entities, relations, clauses, or bounds.\n\n"
        "Reference exemplar (match this three-paragraph style and constraint density, but use "
        "ONLY the names, relations, and numbers from your Scene below):\n"
        f"{exemplar}",
    ]
    if repair_summary and repair_summary.strip():
        parts.append(
            "Revision focus from verification of the previous draft (fix ONLY these missing or "
            "mismatched items while keeping all three paragraphs and all style rules intact):\n"
            f"{repair_summary.strip()}"
        )
    parts.append(f"Scene:\n{l0_prose}")
    return "\n\n".join(parts)


def build_macro_dag_adapt_prompt(
    l0_draft: str,
    unit_order: Sequence[str],
    *,
    repair_summary: str | None = None,
) -> str:
    """Build the multi-phase L3 adaptation prompt for MacroDAG narratives."""
    phase_list = ", ".join(
        f"Phase {i + 1} ({uid})" for i, uid in enumerate(unit_order)
    )
    parts = [
        f"Rewrite the multi-phase scene below as continuous prose paragraphs covering {phase_list}. "
        "Keep every entity, task, vertex, proposition, dependency, edge, conflict, clause, "
        "duration, weight, capacity, deadline, worker count, horizon, and bridge quantity intact "
        "and verifiable.\n\n"
        "Do not use markdown headings, bullet lists, tables, bold, italics, or key: value labels. "
        f"Never use these words or phrases: {_BANNED_PHRASES}. "
        "Do not mention cages, boxes, crates, barrels, sacks, ropes, leashes, carts, rafts, "
        "or second boats.",
    ]
    if repair_summary and repair_summary.strip():
        parts.append(
            "Revision focus from verification of the previous draft (fix ONLY these missing or "
            "mismatched phase items while keeping every intact item and all formatting rules):\n"
            f"{repair_summary.strip()}"
        )
    parts.append(f"Draft:\n{l0_draft}")
    return "\n\n".join(parts)


def _norm_pair(pair: Any, *, directed: bool) -> tuple[str, str] | None:
    if not isinstance(pair, (list, tuple)) or len(pair) != 2:
        return None
    u, v = str(pair[0]), str(pair[1])
    if directed or u <= v:
        return (u, v)
    return (v, u)


def _diff_entity_lists(
    expected_spec: dict[str, Any],
    extracted_spec: dict[str, Any],
) -> list[str]:
    lines: list[str] = []
    for key in _LIST_ENTITY_KEYS:
        if key not in expected_spec or not isinstance(expected_spec.get(key), list):
            continue
        exp_set = {str(x) for x in expected_spec[key]}
        ext_raw = extracted_spec.get(key)
        ext_set = {str(x) for x in ext_raw} if isinstance(ext_raw, list) else set()
        missing = sorted(exp_set - ext_set)
        extra = sorted(ext_set - exp_set)
        if missing:
            lines.append(f"- Missing {key}: {', '.join(missing[:12])}")
        if extra:
            lines.append(f"- Unexpected {key}: {', '.join(extra[:12])}")
    return lines


def _diff_pair_relations(
    expected_spec: dict[str, Any],
    extracted_spec: dict[str, Any],
) -> list[str]:
    lines: list[str] = []
    for key, directed in _PAIR_RELATION_KEYS:
        if key not in expected_spec or not isinstance(expected_spec.get(key), list):
            continue
        exp_pairs = {
            p for p in (_norm_pair(raw, directed=directed) for raw in expected_spec[key]) if p
        }
        ext_raw = extracted_spec.get(key)
        ext_pairs = (
            {p for p in (_norm_pair(raw, directed=directed) for raw in ext_raw) if p}
            if isinstance(ext_raw, list)
            else set()
        )
        missing = sorted(exp_pairs - ext_pairs)
        extra = sorted(ext_pairs - exp_pairs)
        sep = "->" if directed else "--"
        if missing:
            formatted = ", ".join(f"({u} {sep} {v})" for u, v in missing[:10])
            lines.append(f"- Missing {key}: {formatted}")
        if extra:
            formatted = ", ".join(f"({u} {sep} {v})" for u, v in extra[:10])
            lines.append(f"- Unexpected {key}: {formatted}")
    return lines


def _diff_scalars_and_maps(
    expected_spec: dict[str, Any],
    extracted_spec: dict[str, Any],
) -> list[str]:
    lines: list[str] = []
    if "escort" in expected_spec:
        exp_e = expected_spec.get("escort")
        ext_e = extracted_spec.get("escort")
        if exp_e != ext_e:
            lines.append(f"- Escort mismatch: expected {exp_e!r}, extracted {ext_e!r}")
    for key in _SCALAR_KEYS:
        if key in expected_spec and expected_spec.get(key) != extracted_spec.get(key):
            lines.append(
                f"- Scalar {key} mismatch: expected {expected_spec.get(key)!r}, "
                f"extracted {extracted_spec.get(key)!r}"
            )
    for key in _ENTITY_MAP_KEYS:
        exp_map = expected_spec.get(key)
        if not isinstance(exp_map, dict):
            continue
        ext_map = extracted_spec.get(key)
        ext_dict = ext_map if isinstance(ext_map, dict) else {}
        diffs = [
            f"{ent}: expected {val}, got {ext_dict.get(ent)!r}"
            for ent, val in sorted(exp_map.items())
            if ext_dict.get(ent) != val
        ]
        if diffs:
            lines.append(f"- {key} mismatches: {'; '.join(diffs[:10])}")
    return lines


def _diff_clauses(
    expected_spec: dict[str, Any],
    extracted_spec: dict[str, Any],
) -> list[str]:
    exp_clauses = expected_spec.get("clauses")
    if not isinstance(exp_clauses, list):
        return []
    ext_clauses = extracted_spec.get("clauses")
    ext_count = len(ext_clauses) if isinstance(ext_clauses, list) else 0
    if len(exp_clauses) != ext_count:
        return [
            f"- Clause count mismatch: expected {len(exp_clauses)} clauses, "
            f"extracted {ext_count} clauses; verify every assertion, implication, and disjunction."
        ]
    return [
        "- Clause logic mismatch: preserve exact literal polarities, antecedent->consequent "
        "direction, and stepped vs. stepless scope for every clause."
    ]


def build_semantic_repair_summary(
    theory_name: str,
    expected_spec: dict[str, Any],
    extracted_spec: dict[str, Any],
    diag_code: str,
) -> str | None:
    """Build a sanitized structured semantic diff for adapt() retries.

    Returns None when equivalence was undecidable or inputs are not structured dicts.
    """
    if diag_code == "equivalence_undecidable":
        return None
    if not isinstance(expected_spec, dict) or not isinstance(extracted_spec, dict):
        return None

    lines: list[str] = [f"Diagnostic code: {diag_code}"]
    lines.extend(_diff_entity_lists(expected_spec, extracted_spec))
    lines.extend(_diff_pair_relations(expected_spec, extracted_spec))
    lines.extend(_diff_scalars_and_maps(expected_spec, extracted_spec))
    if theory_name in ("binary_clause_logic", "temporal_clause_logic"):
        lines.extend(_diff_clauses(expected_spec, extracted_spec))
    return "\n".join(lines)
