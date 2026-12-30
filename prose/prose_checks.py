"""
deterministic quality checks on LLM wrapper output.

Checks:
  cheat_format        CRITICAL  prose uses tables, bullet rosters, or explicit character mappings
  constraint_leak     CRITICAL  prose states constraints as explicit rules rather than narrative
                                (only fires when the theory contributes constraint_leak_patterns)
  meta_framing        WARNING   prose uses puzzle/riddle framing (breaks narrative immersion)
  markdown_residue    WARNING   prose contains markdown markup (headings, bold, italics)
  resource_drift      WARNING   prose mentions a prohibited object (cage, rope, cart, ...) that
                                the spec does not contain; can read as an extra resource

Returns a list of CheckResult. CRITICAL findings should short-circuit the extract
step; the correction field feeds back as a correction_hint for the next wrap attempt.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass

from prose.prose_params import VALID_LAYOUTS, UnsupportedParameterCombinationError


@dataclass
class CheckResult:
    rule_id: str
    severity: str   # "CRITICAL" | "WARNING"
    message: str
    correction: str


_STRUCTURED_LAYOUT_PATTERNS = [
    r"\|.*?\|.*?\|",            # markdown table row (>=3 pipes)
    r"^\s*[-*\u2022]\s+\S[^:]*:",    # bullet-label: definition list or character roster
]

_ALWAYS_CHEAT_PATTERNS = [
    r"\b(name\s*:|alias\s*:)",  # explicit key-value name assignment
    r"^\s*\*{2}[^*]+\*{2}\s*:", # bold character lead-in header (e.g. **The Wolf:**)
    # serialised character roster: "Name, the X; Name, the Y;" x 2+
    r"(?:[A-Z][a-z]+, the [^;]{1,40};\s*){2,}",
]

_CHEAT_FORMAT_PATTERNS = [
    *_STRUCTURED_LAYOUT_PATTERNS,
    *_ALWAYS_CHEAT_PATTERNS,
]

_META_FRAMING_PATTERNS = [
    (r"\bpuzzle\b",   "puzzle"),
    (r"\briddle\b",   "riddle"),
    (r"\bscenario\b", "scenario"),
    (r"\bobjective\b","objective"),
    (r"\bcan you\s+(?:solve|figure|deduce|determine|help\s+\w+\s+(?:cross|solve))\b", "reader challenge"),
]

# Markdown markup: headings, bold, and italics. Prose for the extractor should be plain text.
_MARKDOWN_PATTERNS = [
    (r"^\s{0,3}#{1,6}\s+\S", "heading"),
    (r"\*\*[^*\n]+\*\*", "bold"),
    (r"(?<![\w*])__[^_\n]+__(?![\w_])", "bold"),
    (r"(?<![\w*])\*[^*\s][^*\n]*\*(?![\w*])", "italic"),
]

# Prohibited object words from the plan's Category A rule (adapt prompt). Boats and vessels
# are excluded: the spec requires a carrier. Inert props with an inertness signal are allowed
# by the plan, so this is a WARNING for review, not a CRITICAL failure.
_RESOURCE_DRIFT_PATTERN = (
    r"\b(cages?|boxes?|crates?|barrels?|sacks?|ropes?|leash(?:es)?|carts?|rafts?|"
    r"secondary\s+boats?|second\s+boats?)\b"
)


def check(
    prose: str,
    constraint_leak_patterns: Sequence[tuple[str, str]] = (),
    *,
    layout: str = "flat",
) -> list[CheckResult]:
    """
    Run deterministic prose checks on a wrapper output before passing to the extractor.

    constraint_leak_patterns: theory-contributed (pattern, label) pairs for the constraint_leak
    check. Pass theory.constraint_leak_patterns() here. Default empty - check does not fire.
    layout: prose layout ('flat', 'grouped', or 'manifest'). When layout=='manifest',
    structured Markdown tables and bullet lists are permitted while all other checks remain active.

    Returns a list of CheckResult. Each CRITICAL result means the prose violates a
    structural rule that the extractor will either fail on or silently misread.
    Callers should short-circuit the extract step on any CRITICAL finding and feed
    result.correction back as a correction_hint for the next wrap attempt.
    """
    if not isinstance(layout, str) or layout not in VALID_LAYOUTS:
        raise UnsupportedParameterCombinationError(
            f"Unsupported prose layout: {layout!r}. "
            f"Supported layouts: {sorted(VALID_LAYOUTS)}."
        )

    results = []

    # structured-format gate - applies to all theories
    active_cheat_patterns = (
        _ALWAYS_CHEAT_PATTERNS if layout == "manifest" else _CHEAT_FORMAT_PATTERNS
    )
    matched_format = [
        p for p in active_cheat_patterns
        if re.search(p, prose, re.MULTILINE | re.IGNORECASE)
    ]
    if matched_format:
        if layout == "manifest":
            cheat_message = (
                "prose contains an explicit character mapping, bold lead-in header, "
                "or serialised character roster"
            )
            cheat_correction = (
                "Do not use explicit name/alias assignments, bold lead-in headers, "
                "or serialised character rosters."
            )
        else:
            cheat_message = (
                "prose contains a table, bullet roster, or explicit character mapping"
            )
            cheat_correction = (
                "Do not use tables, bullet lists, or explicit name-assignment lines. "
                "Introduce every character inside continuous prose paragraphs only."
            )
        results.append(CheckResult(
            rule_id="cheat_format",
            severity="CRITICAL",
            message=cheat_message,
            correction=cheat_correction,
        ))

    # constraint-language leak gate - only fires when the theory contributes patterns
    if constraint_leak_patterns:
        leaked = [label for pattern, label in constraint_leak_patterns
                  if re.search(pattern, prose, re.IGNORECASE)]
        if leaked:
            results.append(CheckResult(
                rule_id="constraint_leak",
                severity="CRITICAL",
                message=f"prose contains explicit constraint language: {', '.join(leaked)}",
                correction=(
                    "Do not state constraints or relationships as explicit rules. "
                    "Embed constraints organically into character motivations, physical setting, "
                    "or narrative obstacles. The constraints must be inferred from the story, never stated."
                ),
            ))

    # meta-framing gate (WARNING: degrades narrative immersion; does not break extraction)
    meta_leaked = [label for pattern, label in _META_FRAMING_PATTERNS
                   if re.search(pattern, prose, re.IGNORECASE)]
    if meta_leaked:
        results.append(CheckResult(
            rule_id="meta_framing",
            severity="WARNING",
            message=f"prose contains meta-puzzle language: {', '.join(meta_leaked)}",
            correction=(
                "Do not use puzzle or riddle framing. Write fully immersive fiction. "
                "Remove second-person callouts and meta-language (puzzle, riddle, scenario, objective)."
            ),
        ))

    # markdown residue (WARNING: the extractor can read past it, but it is not narrative prose)
    markdown_found = [label for pattern, label in _MARKDOWN_PATTERNS
                      if re.search(pattern, prose, re.MULTILINE)]
    if markdown_found:
        results.append(CheckResult(
            rule_id="markdown_residue",
            severity="WARNING",
            message=f"prose contains markdown markup: {', '.join(sorted(set(markdown_found)))}",
            correction=(
                "Output plain prose only. No markdown headings, bold, or italics. "
                "Names are written as ordinary words."
            ),
        ))

    # resource drift (WARNING: an inert prop with an explicit inertness signal is allowed)
    drift = sorted({m.group(0).lower() for m in re.finditer(_RESOURCE_DRIFT_PATTERN, prose, re.IGNORECASE)})
    if drift:
        results.append(CheckResult(
            rule_id="resource_drift",
            severity="WARNING",
            message=f"prose mentions prohibited objects: {', '.join(drift)}",
            correction=(
                "Remove any container, binding, or transport object that the spec does not contain. "
                "Only the carrier and the listed entities may appear as physical resources."
            ),
        ))

    return results
