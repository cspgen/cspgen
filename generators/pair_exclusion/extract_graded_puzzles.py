"""
Write playable catalog entries as certified puzzle specs.

Default: writes a single graded_puzzles.json array to puzzles/pair_exclusion/.
Pass --split to also write one file per puzzle (useful for ad-hoc use).

Usage:
  python3 -m generators.pair_exclusion.extract_graded_puzzles --min-tier {S,A,B} --split
  Default: --min-tier B (writes S + A + B).
"""

import argparse
import json
from collections import defaultdict

from cspgen._paths import _is_existing_file, output_root, resolve_pair_exclusion_catalog
from theories.pair_exclusion.spec_models import PairExclusionSemantics

_TIER_ORDER = {"S": 0, "A": 1, "B": 2, "REJECT": 3}

_REQUIRED_ENTRY_KEYS = {"puzzle_grade", "N_paths", "L_min"}


def _validate_entry(entry: dict, source: str) -> None:
    if not isinstance(entry, dict):
        raise ValueError(f"{source}: expected a dict, got {type(entry).__name__}")
    missing = _REQUIRED_ENTRY_KEYS - entry.keys()
    if missing:
        raise ValueError(f"{source}: entry missing keys {sorted(missing)}")
    pg = entry["puzzle_grade"]
    if not isinstance(pg, dict):
        raise ValueError(f"{source}: 'puzzle_grade' must be a dict, got {type(pg).__name__}")
    if "tier" not in pg:
        raise ValueError(f"{source}: 'puzzle_grade' missing 'tier'")
    if pg["tier"] not in _TIER_ORDER:
        raise ValueError(f"{source}: unknown tier {pg['tier']!r}")
    if "score" not in pg:
        raise ValueError(f"{source}: 'puzzle_grade' missing 'score'")
    score = pg["score"]
    if isinstance(score, bool) or not isinstance(score, int):
        raise ValueError(f"{source}: 'puzzle_grade.score' must be an int, got {score!r}")
    if pg["tier"] != "REJECT":
        for field in ("N_paths", "L_min"):
            val = entry[field]
            if isinstance(val, bool) or not isinstance(val, int) or val < 1:
                raise ValueError(f"{source}: '{field}' must be a positive int, got {val!r}")


def _to_spec(entry):
    """Extract certified spec fields from a catalog entry."""
    return {
        "theory": "pair_exclusion",
        "objects": entry["objects"],
        "escort": entry.get("escort", entry["objects"][0]),
        "start": {o: "L" for o in entry["objects"]},
        "goal": {o: "R" for o in entry["objects"]},
        "predation": entry["predation"],
        "capacity": entry["capacity"],
        "tau": entry["tau"],
        "L_min": entry["L_min"],
        "N_paths": entry["N_paths"],
        "sat_certificate": "SAT",
        "unsat_certificate": entry["unsat_certificate"],
        "witness": entry["witness"],
        "puzzle_grade": entry["puzzle_grade"],
        "n": entry["n"],
        "N": entry["N"],
        "regime": entry["regime"],
        "alcuin": entry["alcuin"],
        "solvable_at_tau": entry.get("solvable_at_tau", True),
        "solver_agreement": entry.get("solver_agreement", "Z3+BFS"),
        "optimality_certificate": entry.get("optimality_certificate"),
        "semantics": PairExclusionSemantics().model_dump(),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Extract S/A/B-tier catalog entries as certified puzzle specs."
    )
    parser.add_argument(
        "--min-tier", choices=["S", "A", "B"], default="B",
        help="Minimum tier to extract (default: B -- writes S + A + B).",
    )
    parser.add_argument(
        "--split", action="store_true",
        help="Also write one JSON file per puzzle in addition to the merged array.",
    )
    args = parser.parse_args(argv)
    threshold = _TIER_ORDER[args.min_tier]

    entries = []
    for n in range(4, 11):
        path = resolve_pair_exclusion_catalog(f"annotated_n{n}.json")
        if not _is_existing_file(path):
            continue
        try:
            loaded = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Failed to load catalog {path}: {exc}") from exc
        if not isinstance(loaded, list):
            raise ValueError(f"{path}: expected a JSON array, got {type(loaded).__name__}")
        for i, entry in enumerate(loaded):
            _validate_entry(entry, source=f"{path}[{i}]")
        entries.extend(loaded)

    playable = [
        e for e in entries
        if _TIER_ORDER[e["puzzle_grade"]["tier"]] <= threshold
    ]
    playable.sort(key=lambda e: (
        _TIER_ORDER[e["puzzle_grade"]["tier"]],
        -e["puzzle_grade"]["score"],
        e["N_paths"],
        -e["L_min"],
    ))

    out_dir = output_root() / "puzzles" / "pair_exclusion"
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = [_to_spec(e) for e in playable]

    merged_path = out_dir / "graded_puzzles.json"
    merged_path.write_text(json.dumps(specs, indent=2))
    print(f"Wrote {len(specs)} puzzles -> {merged_path}")

    tier_counts: dict[str, int] = defaultdict(int)
    for e in playable:
        tier_counts[e["puzzle_grade"]["tier"]] += 1
    for tier in ["S", "A", "B"]:
        if tier_counts[tier]:
            print(f"  {tier}: {tier_counts[tier]}")

    if args.split:
        stem_counts: dict[str, int] = defaultdict(int)
        written = []
        for e in playable:
            g = e["puzzle_grade"]
            stem = f"grade_{g['tier']}_n{e['n']}_tau{e['tau']}_lmin{e['L_min']}_np{e['N_paths']}"
            stem_counts[stem] += 1
            idx = stem_counts[stem]
            fname = f"{stem}.json" if idx == 1 else f"{stem}_{idx}.json"
            out = out_dir / fname
            out.write_text(json.dumps(_to_spec(e), indent=2))
            written.append(fname)
        print(f"\nAlso wrote {len(written)} individual files to {out_dir}/")


if __name__ == "__main__":
    main()
