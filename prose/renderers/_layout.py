"""Shared partition-blind grouping and formatting helpers for grouped and manifest layouts."""

from __future__ import annotations

import re
import zlib
from collections.abc import Sequence

from prose.renderers._ordering import crc32_permute

_INDEXED_ID_RE = re.compile(r"^([A-Za-z_]+)(0|[1-9][0-9]*)$")


def format_list_prose(items: Sequence[str], *, conjunction: str = "and") -> str:
    """Format a sequence of items into natural English with an Oxford comma."""
    count = len(items)
    if count == 0:
        return ""
    if count == 1:
        return items[0]
    if count == 2:
        return f"{items[0]} {conjunction} {items[1]}"
    return f"{', '.join(items[:-1])}, {conjunction} {items[-1]}"


def detect_contiguous_range(
    display_ids: Sequence[str],
    *,
    min_len: int = 4,
) -> tuple[str, str] | None:
    """Return (first_id, last_id) if display_ids form a contiguous indexed neutral range.

    Rejects leading zeros (e.g. 'v01') and duplicate IDs so range reconstruction is exact.
    """
    if len(display_ids) < min_len:
        return None
    prefix: str | None = None
    indices: list[int] = []
    seen: set[int] = set()
    for raw in display_ids:
        match = _INDEXED_ID_RE.match(raw)
        if not match:
            return None
        cur_prefix, num_str = match.group(1), match.group(2)
        if prefix is None:
            prefix = cur_prefix
        elif cur_prefix != prefix:
            return None
        idx = int(num_str)
        if idx in seen:
            return None
        seen.add(idx)
        indices.append(idx)
    lo = min(indices)
    hi = max(indices)
    if hi - lo + 1 != len(indices):
        return None
    if prefix is None:
        return None
    return (f"{prefix}{lo}", f"{prefix}{hi}")


def format_entity_count_phrase(
    display_ids: Sequence[str],
    singular: str,
    plural: str,
    *,
    min_range_len: int = 4,
) -> str:
    """Return compact count phrase with range compression for contiguous neutral IDs."""
    count = len(display_ids)
    contiguous = detect_contiguous_range(display_ids, min_len=min_range_len)
    if contiguous is not None:
        return f"{count} {plural} indexed {contiguous[0]} through {contiguous[1]}"
    if count == 1:
        return f"1 {singular}"
    return f"{count} {plural}"


def format_isolated_sentence(
    isolated_display: Sequence[str],
    singular: str,
    plural: str,
    relation_phrase: str,
) -> str | None:
    """Render an explicit pure-prose sentence naming all degree-0 entities."""
    if not isolated_display:
        return None
    if len(isolated_display) == 1:
        return f"{singular.capitalize()} {isolated_display[0]} has no {relation_phrase}."
    return f"{plural.capitalize()} {format_list_prose(isolated_display)} have no {relation_phrase}."


def undirected_edge_rank(node: str, seed_material: str) -> tuple[int, str]:
    """Return a deterministic, partition-blind CRC32 rank for an undirected graph node."""
    tag = zlib.crc32(f"{seed_material}:anchor:{node}".encode()) & 0xFFFFFFFF
    return (tag, node)


def group_undirected_edges(
    edges: Sequence[tuple[str, str]],
    seed_material: str,
    *,
    deduplicate: bool = True,
) -> list[tuple[str, list[str]]]:
    """Group undirected edges by CRC32-ranked anchor.

    Guarantees:
    - Orientation invariance: (u, v) and (v, u) map to the exact same anchor/partner.
    - Input-order invariance: output is independent of input edge list order.
    - Partition-blindness: anchors are assigned uniformly across sides of any bipartition
      or planted cover, regardless of vertex naming conventions (e.g. L*/R*, v0..vN).
    - Deduplication (default True): duplicate undirected pairs appear once so 'listed once'
      headers stay truthful and symmetric disjunctions do not repeat partners.
    """
    grouped: dict[str, list[str]] = {}
    seen_pairs: set[tuple[str, str]] = set()
    for raw_u, raw_v in edges:
        lo, hi = (raw_u, raw_v) if raw_u <= raw_v else (raw_v, raw_u)
        if deduplicate:
            if (lo, hi) in seen_pairs:
                continue
            seen_pairs.add((lo, hi))
        if undirected_edge_rank(lo, seed_material) <= undirected_edge_rank(hi, seed_material):
            anchor, partner = lo, hi
        else:
            anchor, partner = hi, lo
        grouped.setdefault(anchor, []).append(partner)

    ordered_anchors = crc32_permute(
        list(grouped.keys()),
        f"{seed_material}:anchors",
        str,
    )
    result: list[tuple[str, list[str]]] = []
    for anchor in ordered_anchors:
        ordered_partners = crc32_permute(
            grouped[anchor],
            f"{seed_material}:partners:{anchor}",
            str,
        )
        result.append((anchor, ordered_partners))
    return result


def group_directed_edges(
    edges: Sequence[tuple[str, str]],
    seed_material: str,
) -> list[tuple[str, list[str]]]:
    """Group directed edges (u, v) by source u, preserving multiplicity and scrambling order."""
    grouped: dict[str, list[str]] = {}
    for src, dst in edges:
        grouped.setdefault(src, []).append(dst)

    ordered_sources = crc32_permute(
        list(grouped.keys()),
        f"{seed_material}:sources",
        str,
    )
    result: list[tuple[str, list[str]]] = []
    for src in ordered_sources:
        ordered_targets = crc32_permute(
            grouped[src],
            f"{seed_material}:targets:{src}",
            str,
        )
        result.append((src, ordered_targets))
    return result


def escape_md_cell(value: str) -> str:
    """Keep Markdown table cells single-line while preserving identifier text."""
    return " ".join(value.replace("|", r"\|").splitlines())


def format_markdown_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
) -> str:
    """Render a clean single-block Markdown table using single newlines only (no '\\n\\n')."""
    header_line = "| " + " | ".join(escape_md_cell(h) for h in headers) + " |"
    sep_line = "| " + " | ".join("---" for _ in headers) + " |"
    body_lines = [
        "| " + " | ".join(escape_md_cell(cell) for cell in row) + " |"
        for row in rows
    ]
    return "\n".join([header_line, sep_line, *body_lines])
