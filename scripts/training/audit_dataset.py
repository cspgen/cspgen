"""Audit training datasets, shards, and loose spec/catalog files for integrity, leakage, telemetry, and oracle validity."""

from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import io
import json
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeGuard, cast

import networkx as nx

from cspgen._cli_envelope import parse_args_json_aware
from cspgen._paths import data_root
from theories.base import load_theory
from theories.dedup import (
    DedupIndex,
    SpecFingerprint,
    canonicalize_spec,
    fingerprint_spec,
    specs_are_isomorphic,
)

_REPO_ROOT = data_root()
_REQUIRED_MANIFEST_KEYS: tuple[str, ...] = (
    "schema_version",
    "format",
    "shards",
    "total_records",
    "sat_records",
    "unsat_records",
)
_SLICE_DIMENSIONS: tuple[str, ...] = (
    "kind",
    "theory",
    "motif",
    "level",
    "theme",
    "bridge_mode",
)


@dataclass
class _LoadedEntry:
    source: str
    record_format: str
    record_id: str
    kind: str | None
    theory: str | None
    motif: str | None
    sat: bool | None
    level: int | None
    theme: str | None
    bridge_mode: str | None
    prose_text: str | None
    spec: dict[str, Any] | None
    stored_hashes: dict[str, str | None]
    curriculum_metadata: dict[str, Any] | None
    oracle_target: dict[str, Any] | None
    oracle_response: str | None
    require_unsat_cert: bool
    schema_valid: bool
    prompt_turns: list[Any] | None = None
    raw_prompt_text: str | None = None
    raw_prompt_invalid: bool = False
    prompt_style: str | None = None
    prompt_style_invalid: bool = False
    alcuin_deadlock_cert: bool = False
    alcuin_deadlock_cert_invalid: bool = False
    diagnostic_trace: bool = False
    diagnostic_trace_invalid: bool = False
    require_unsat_cert_present: bool = False
    require_unsat_cert_invalid: bool = False
    name_map: dict[str, str] | None = None
    unit_name_maps: dict[str, dict[str, str]] | None = None
    unit_order: list[str] | None = None
    unit_theories: dict[str, str] | None = None
    metadata_consistency_errors: list[str] = field(default_factory=list)
    level_present: bool = False
    level_invalid: bool = False
    oracle_response_invalid: bool = False
    manifest_levels: tuple[int, ...] | None = None
    manifest_prompt_style: str | None = None
    manifest_require_unsat_cert: bool | None = None
    manifest_include_rlvr_fields: bool | None = None


def _add_finding(
    findings: list[dict[str, Any]],
    severity: str,
    code: str,
    source: str,
    message: str,
    **extra: Any,
) -> None:
    """Append a structured audit finding dict."""
    entry: dict[str, Any] = {
        "severity": severity,
        "code": code,
        "source": source,
        "message": message,
    }
    for key, val in extra.items():
        if val is not None:
            entry[key] = val
    findings.append(entry)


def _is_non_bool_int(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> TypeGuard[int | float]:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _load_theory_safe(
    theory_name: str,
    *,
    source: str,
    record_id: str,
    findings: list[dict[str, Any]],
    emit_finding: bool = True,
) -> Any | None:
    """Load theory solver safely, emitting unknown_theory on missing/invalid theory."""
    try:
        return load_theory(theory_name)
    except (ImportError, KeyError, ValueError) as exc:
        if emit_finding:
            _add_finding(
                findings,
                "error",
                "unknown_theory",
                source,
                f"Unknown or unloadable theory {theory_name!r} for {record_id!r}: {exc}",
                record_id=record_id,
                theory=theory_name,
            )
        return None


def _json_dumps_strict(obj: Any, *, indent: int | None = None) -> str:
    return json.dumps(obj, indent=indent, ensure_ascii=True, allow_nan=False)


def _read_ascii_bytes(
    path: Path,
    findings: list[dict[str, Any]],
    source: str,
) -> tuple[bytes | None, bool]:
    """Read file bytes and verify UTF-8 + pure-ASCII compliance."""
    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        _add_finding(findings, "error", "unreadable_file", source, f"Failed to read file: {exc}")
        return None, False

    if not raw_bytes.isascii():
        _add_finding(
            findings,
            "error",
            "non_ascii_bytes",
            source,
            "File contains non-ASCII bytes.",
        )
        return raw_bytes, False

    try:
        raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        _add_finding(
            findings,
            "error",
            "invalid_utf8",
            source,
            f"File is not valid UTF-8: {exc}",
        )
        return raw_bytes, False

    return raw_bytes, True


def _parse_json_file(
    path: Path,
    findings: list[dict[str, Any]],
    source: str,
) -> tuple[bytes | None, Any, bool]:
    """Read and parse a pure-ASCII JSON file."""
    raw_bytes, ascii_ok = _read_ascii_bytes(path, findings, source)
    if raw_bytes is None:
        return None, None, ascii_ok
    try:
        text = raw_bytes.decode("utf-8")
        parsed = json.loads(text)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        _add_finding(findings, "error", "invalid_json", source, f"Invalid JSON: {exc}")
        return raw_bytes, None, ascii_ok
    return raw_bytes, parsed, ascii_ok


def _parse_jsonl_file(
    path: Path,
    findings: list[dict[str, Any]],
    source: str,
) -> tuple[bytes | None, list[tuple[int, Any]] | None, bool]:
    """Read and parse a pure-ASCII JSONL file into (1-based line_no, obj) pairs."""
    raw_bytes, ascii_ok = _read_ascii_bytes(path, findings, source)
    if raw_bytes is None:
        return None, None, ascii_ok
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return raw_bytes, None, ascii_ok

    rows: list[tuple[int, Any]] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append((line_no, json.loads(line)))
        except json.JSONDecodeError as exc:
            _add_finding(
                findings,
                "error",
                "invalid_json",
                f"{source}:{line_no}",
                f"Invalid JSONL line {line_no}: {exc}",
            )
            return raw_bytes, None, ascii_ok
    return raw_bytes, rows, ascii_ok


def _extract_prose_from_turns(turns: list[Any]) -> str | None:
    """Extract problem prose from the last user turn in a chat turn list."""
    for turn in reversed(turns):
        if isinstance(turn, dict) and turn.get("role") == "user":
            content = turn.get("content")
            if isinstance(content, str):
                if "\n\nProblem:\n" in content:
                    return content.split("\n\nProblem:\n", 1)[1]
                return content
    return None


def _check_turns_ascii_and_shape(
    turns: Any,
    field_name: str,
    source: str,
    findings: list[dict[str, Any]],
) -> bool:
    """Validate chat turn list structure and pure-ASCII content."""
    if not isinstance(turns, list) or not turns:
        _add_finding(
            findings,
            "error",
            "invalid_record_schema",
            source,
            f"Field '{field_name}' must be a non-empty list of chat turns.",
        )
        return False
    valid = True
    for idx, turn in enumerate(turns):
        if (
            not isinstance(turn, dict)
            or not isinstance(turn.get("role"), str)
            or not isinstance(turn.get("content"), str)
        ):
            _add_finding(
                findings,
                "error",
                "invalid_record_schema",
                source,
                f"Turn {idx} in '{field_name}' must have string 'role' and 'content'.",
            )
            valid = False
            continue
        if not turn["content"].isascii():
            _add_finding(
                findings,
                "error",
                "non_ascii_text",
                source,
                f"Turn {idx} in '{field_name}' contains non-ASCII text.",
            )
    return valid


def _detect_record_format(raw_obj: dict[str, Any], expected_format: str | None) -> str:
    """Detect record format ('raw', 'rlvr', 'sft_chat', or 'loose_spec')."""
    if expected_format in ("raw", "rlvr", "sft_chat"):
        return expected_format
    if "ground_truth" in raw_obj or (
        "prompt" in raw_obj
        and "oracle_response" in raw_obj
        and isinstance(raw_obj.get("prompt"), list)
    ):
        return "rlvr"
    if "messages" in raw_obj and "metadata" in raw_obj and "spec" not in raw_obj:
        return "sft_chat"
    if (
        "schema_version" in raw_obj
        or "record_id" in raw_obj
        or ("curriculum_metadata" in raw_obj and "spec" in raw_obj)
    ):
        return "raw"
    return "loose_spec"


def _extract_stored_hashes(obj: dict[str, Any]) -> tuple[dict[str, str | None], list[str]]:
    """Read dedup/structure/exact hashes from top-level or nested metadata, flagging invalid values."""
    raw_meta = obj.get("metadata")
    meta: dict[str, Any] = raw_meta if isinstance(raw_meta, dict) else {}
    hashes: dict[str, str | None] = {}
    invalid_keys: list[str] = []
    for key in ("dedup_hash", "structure_hash", "exact_hash"):
        if key in obj:
            val = obj[key]
        elif key in meta:
            val = meta[key]
        else:
            hashes[key] = None
            continue
        if isinstance(val, str) and bool(val.strip()):
            hashes[key] = val
        else:
            hashes[key] = None
            invalid_keys.append(key)
    return hashes, invalid_keys


def _check_raw_schema_fields(
    obj: dict[str, Any],
    source: str,
    findings: list[dict[str, Any]],
) -> bool:
    """Validate schema_version='1' raw record required keys and field types."""
    required = (
        "schema_version",
        "record_id",
        "pair_id",
        "kind",
        "theory",
        "sat",
        "level",
        "prose",
        "spec",
        "dedup_hash",
        "structure_hash",
        "exact_hash",
        "curriculum_metadata",
    )
    missing = [key for key in required if key not in obj]
    if missing:
        _add_finding(
            findings,
            "error",
            "invalid_record_schema",
            source,
            f"Raw record missing required field(s): {missing}",
        )
        return False

    schema_ok = True
    if (
        obj.get("schema_version") != "1"
        or not isinstance(obj.get("record_id"), str)
        or not obj.get("record_id")
        or not isinstance(obj.get("pair_id"), str)
        or not obj.get("pair_id")
        or not isinstance(obj.get("kind"), str)
        or not isinstance(obj.get("theory"), str)
        or not isinstance(obj.get("sat"), bool)
        or not _is_non_bool_int(obj.get("level"))
        or not isinstance(obj.get("prose"), str)
        or not obj.get("prose")
        or not isinstance(obj.get("spec"), dict)
        or not isinstance(obj.get("curriculum_metadata"), dict)
    ):
        schema_ok = False
        _add_finding(
            findings,
            "error",
            "invalid_record_schema",
            source,
            "Raw record has invalid field type(s) or empty required string.",
        )

    for hash_key in ("dedup_hash", "structure_hash", "exact_hash"):
        val = obj.get(hash_key)
        if not isinstance(val, str) or not val.strip():
            schema_ok = False
            _add_finding(
                findings,
                "error",
                "invalid_record_schema",
                source,
                f"Raw record field '{hash_key}' must be a non-empty string.",
            )
    return schema_ok


def _check_optional_text_ascii(
    obj: dict[str, Any],
    fields: tuple[str, ...],
    label: str,
    source: str,
    findings: list[dict[str, Any]],
) -> None:
    """Verify optional string fields on a record contain pure-ASCII text."""
    for field_name in fields:
        val = obj.get(field_name)
        if isinstance(val, str) and not val.isascii():
            _add_finding(
                findings,
                "error",
                "non_ascii_text",
                source,
                f"{label} '{field_name}' contains non-ASCII text.",
            )


def _extract_strict_bool_flag(
    mapping: dict[str, Any],
    key: str,
    *,
    default: bool,
) -> tuple[bool, bool, bool]:
    """Return (value, present, invalid) validating strict bool type when non-None."""
    if key not in mapping or mapping[key] is None:
        return default, False, False
    val = mapping[key]
    if type(val) is bool:
        return val, True, False
    return default, True, True


def _extract_prompt_style(mapping: dict[str, Any]) -> tuple[str | None, bool]:
    """Return (prompt_style, invalid) validating non-blank str type when non-None."""
    if "prompt_style" not in mapping or mapping["prompt_style"] is None:
        return None, False
    val = mapping["prompt_style"]
    if isinstance(val, str) and bool(val.strip()):
        return val, False
    return None, True


def _extract_str_dict(
    mapping: dict[str, Any],
    key: str,
    errors: list[str],
) -> dict[str, str] | None:
    """Validate optional dict[str, str] field."""
    if key not in mapping or mapping[key] is None:
        return None
    val = mapping[key]
    if not isinstance(val, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in val.items()
    ):
        errors.append(f"field '{key}' must be a dict mapping str to str")
        return None
    return dict(val)


def _extract_nested_str_dict(
    mapping: dict[str, Any],
    key: str,
    errors: list[str],
) -> dict[str, dict[str, str]] | None:
    """Validate optional dict[str, dict[str, str]] field."""
    if key not in mapping or mapping[key] is None:
        return None
    val = mapping[key]
    if not isinstance(val, dict):
        errors.append(f"field '{key}' must be a dict mapping str to dict[str, str]")
        return None
    out: dict[str, dict[str, str]] = {}
    for outer_k, inner in val.items():
        if not isinstance(outer_k, str) or not isinstance(inner, dict) or not all(
            isinstance(ik, str) and isinstance(iv, str) for ik, iv in inner.items()
        ):
            errors.append(f"field '{key}' must be a dict mapping str to dict[str, str]")
            return None
        out[outer_k] = dict(inner)
    return out


def _extract_str_list(
    mapping: dict[str, Any],
    key: str,
    errors: list[str],
) -> list[str] | None:
    """Validate optional list[str] field."""
    if key not in mapping or mapping[key] is None:
        return None
    val = mapping[key]
    if not isinstance(val, list) or not all(isinstance(item, str) for item in val):
        errors.append(f"field '{key}' must be a list of str")
        return None
    return list(val)


def _extract_strict_str_optional(
    mapping: dict[str, Any],
    key: str,
) -> tuple[str | None, bool, bool]:
    """Return (value, present, invalid) allowing absent, None, or str."""
    if key not in mapping:
        return None, False, False
    val = mapping[key]
    if val is None:
        return None, True, False
    if isinstance(val, str):
        return val, True, False
    return None, True, True


def _extract_strict_int_optional(
    mapping: dict[str, Any],
    key: str,
) -> tuple[int | None, bool, bool]:
    """Return (value, present, invalid) allowing absent or exact non-bool int (null is invalid)."""
    if key not in mapping:
        return None, False, False
    val = mapping[key]
    if _is_non_bool_int(val):
        return val, True, False
    return None, True, True


def _check_optional_str_fields(
    mapping: dict[str, Any],
    keys: tuple[str, ...],
    label: str,
    errors: list[str],
) -> dict[str, str | None]:
    """Validate optional string/null fields and record errors for non-str non-None values."""
    out: dict[str, str | None] = {}
    for key in keys:
        val, _, invalid = _extract_strict_str_optional(mapping, key)
        if invalid:
            errors.append(f"{label} '{key}' must be a string or null, got {type(mapping[key]).__name__}")
        out[key] = val
    return out


def _values_strict_equal(left: Any, right: Any) -> bool:
    """Compare values with exact type distinction (so bool != int)."""
    return type(left) is type(right) and left == right


def _coerce_raw_entry(
    obj: dict[str, Any],
    source: str,
    findings: list[dict[str, Any]],
) -> _LoadedEntry:
    """Validate and coerce a schema_version='1' raw training record."""
    schema_ok = _check_raw_schema_fields(obj, source, findings)
    _check_optional_text_ascii(
        obj, ("prose", "prompt", "oracle_response"), "Raw record", source, findings
    )

    raw_spec = obj.get("spec")
    spec: dict[str, Any] | None = raw_spec if isinstance(raw_spec, dict) else None
    sat = obj["sat"] if isinstance(obj.get("sat"), bool) else None
    if sat is not None and spec is not None and isinstance(spec.get("sat"), bool):
        if spec["sat"] != sat:
            schema_ok = False
            _add_finding(
                findings,
                "error",
                "sat_polarity_mismatch",
                source,
                f"Raw record sat={sat!r} disagrees with spec['sat']={spec['sat']!r}.",
                record_id=str(obj.get("record_id") or source),
                expected_sat=sat,
                spec_sat=spec["sat"],
            )

    prose = obj.get("prose") if isinstance(obj.get("prose"), str) else None
    oracle_resp_present = "oracle_response" in obj and obj["oracle_response"] is not None
    oracle_resp = (
        obj["oracle_response"]
        if (oracle_resp_present and isinstance(obj["oracle_response"], str) and obj["oracle_response"].strip())
        else None
    )
    oracle_resp_invalid = oracle_resp_present and oracle_resp is None
    raw_prompt_present = "prompt" in obj and obj["prompt"] is not None
    raw_prompt_text = obj["prompt"] if (raw_prompt_present and isinstance(obj["prompt"], str)) else None
    raw_prompt_invalid = raw_prompt_present and not isinstance(obj["prompt"], str)

    prompt_style, prompt_style_invalid = _extract_prompt_style(obj)
    req_cert, req_cert_present, req_cert_invalid = _extract_strict_bool_flag(
        obj, "require_unsat_cert", default=True
    )
    alcuin_cert, _, alcuin_cert_invalid = _extract_strict_bool_flag(
        obj, "alcuin_deadlock_cert", default=False
    )
    diag_trace, _, diag_trace_invalid = _extract_strict_bool_flag(
        obj, "diagnostic_trace", default=False
    )

    consistency_errors: list[str] = []
    if oracle_resp_invalid:
        schema_ok = False
        consistency_errors.append("raw 'oracle_response' must be a non-empty string or null")
        _add_finding(
            findings,
            "error",
            "invalid_record_schema",
            source,
            "Raw record field 'oracle_response' must be a non-empty string or null.",
        )

    opt_strs = _check_optional_str_fields(
        obj, ("theme", "motif", "bridge_mode"), "raw", consistency_errors
    )
    if any(
        key in obj and obj[key] is not None and not isinstance(obj[key], str)
        for key in ("theme", "motif", "bridge_mode")
    ):
        schema_ok = False
        _add_finding(
            findings,
            "error",
            "invalid_record_schema",
            source,
            "Raw record optional fields 'theme'/'motif'/'bridge_mode' must be string or null.",
        )

    level, level_present, level_invalid = _extract_strict_int_optional(obj, "level")
    name_map = _extract_str_dict(obj, "name_map", consistency_errors)
    unit_name_maps = _extract_nested_str_dict(obj, "unit_name_maps", consistency_errors)
    unit_order = _extract_str_list(obj, "unit_order", consistency_errors)
    unit_theories = _extract_str_dict(obj, "unit_theories", consistency_errors)

    cm = obj["curriculum_metadata"] if isinstance(obj.get("curriculum_metadata"), dict) else None
    if cm is not None:
        for key in ("level", "theme", "bridge_mode", "motif"):
            if key in cm and (key not in obj or not _values_strict_equal(cm[key], obj[key])):
                consistency_errors.append(
                    f"top-level '{key}'={obj.get(key)!r} disagrees with "
                    f"curriculum_metadata['{key}']={cm[key]!r}"
                )

    stored_hashes, _ = _extract_stored_hashes(obj)
    return _LoadedEntry(
        source=source,
        record_format="raw",
        record_id=str(obj.get("record_id") or source),
        kind=str(obj["kind"]) if isinstance(obj.get("kind"), str) else None,
        theory=str(obj["theory"]) if isinstance(obj.get("theory"), str) else None,
        motif=opt_strs["motif"],
        sat=sat,
        level=level,
        theme=opt_strs["theme"],
        bridge_mode=opt_strs["bridge_mode"],
        prose_text=prose,
        spec=spec,
        stored_hashes=stored_hashes,
        curriculum_metadata=cm,
        oracle_target=obj if oracle_resp is not None else None,
        oracle_response=oracle_resp,
        require_unsat_cert=req_cert,
        schema_valid=schema_ok,
        raw_prompt_text=raw_prompt_text,
        raw_prompt_invalid=raw_prompt_invalid,
        prompt_style=prompt_style,
        prompt_style_invalid=prompt_style_invalid,
        alcuin_deadlock_cert=alcuin_cert,
        alcuin_deadlock_cert_invalid=alcuin_cert_invalid,
        diagnostic_trace=diag_trace,
        diagnostic_trace_invalid=diag_trace_invalid,
        require_unsat_cert_present=req_cert_present,
        require_unsat_cert_invalid=req_cert_invalid,
        name_map=name_map,
        unit_name_maps=unit_name_maps,
        unit_order=unit_order,
        unit_theories=unit_theories,
        metadata_consistency_errors=consistency_errors,
        level_present=level_present,
        level_invalid=level_invalid,
        oracle_response_invalid=oracle_resp_invalid,
    )


def _check_rlvr_polarity_consistency(
    *,
    record_id: str,
    source: str,
    gt_sat: bool | None,
    meta_sat: bool | None,
    spec: dict[str, Any] | None,
    findings: list[dict[str, Any]],
) -> bool:
    """Verify ground_truth.expected_sat, metadata.expected_sat, and spec.sat agree."""
    consistent = True
    if gt_sat is not None and meta_sat is not None and gt_sat != meta_sat:
        consistent = False
        _add_finding(
            findings,
            "error",
            "sat_polarity_mismatch",
            source,
            f"RLVR ground_truth.expected_sat={gt_sat!r} disagrees with metadata.expected_sat={meta_sat!r}.",
            record_id=record_id,
            expected_sat=gt_sat,
            metadata_sat=meta_sat,
        )
    ref_sat = gt_sat if gt_sat is not None else meta_sat
    if ref_sat is not None and spec is not None and isinstance(spec.get("sat"), bool):
        if spec["sat"] != ref_sat:
            consistent = False
            _add_finding(
                findings,
                "error",
                "sat_polarity_mismatch",
                source,
                f"RLVR expected_sat={ref_sat!r} disagrees with spec['sat']={spec['sat']!r}.",
                record_id=record_id,
                expected_sat=ref_sat,
                spec_sat=spec["sat"],
            )
    return consistent


def _coerce_rlvr_entry(
    obj: dict[str, Any],
    source: str,
    findings: list[dict[str, Any]],
) -> _LoadedEntry:
    """Validate and coerce an RLVR trainer export record."""
    required = ("item_id", "prompt", "ground_truth", "oracle_response", "metadata")
    missing = [key for key in required if key not in obj]
    schema_ok = not missing
    if missing:
        _add_finding(
            findings,
            "error",
            "invalid_record_schema",
            source,
            f"RLVR record missing required field(s): {missing}",
        )

    raw_oracle_resp = obj.get("oracle_response")
    if schema_ok and (
        not isinstance(obj.get("item_id"), str)
        or not obj.get("item_id")
        or not isinstance(obj.get("ground_truth"), dict)
        or not isinstance(raw_oracle_resp, str)
        or not raw_oracle_resp.strip()
        or not isinstance(obj.get("metadata"), dict)
    ):
        schema_ok = False
        _add_finding(
            findings,
            "error",
            "invalid_record_schema",
            source,
            "RLVR record has invalid field type(s) or empty required string.",
        )

    turns_ok = _check_turns_ascii_and_shape(obj.get("prompt"), "prompt", source, findings)
    schema_ok = schema_ok and turns_ok
    _check_optional_text_ascii(obj, ("oracle_response",), "RLVR record", source, findings)

    raw_gt = obj.get("ground_truth")
    gt: dict[str, Any] = raw_gt if isinstance(raw_gt, dict) else {}
    raw_meta = obj.get("metadata")
    meta: dict[str, Any] = raw_meta if isinstance(raw_meta, dict) else {}
    spec = gt.get("spec") if isinstance(gt.get("spec"), dict) else None
    gt_sat = gt.get("expected_sat") if isinstance(gt.get("expected_sat"), bool) else None
    raw_gt_kind = gt.get("kind")
    raw_gt_theory = gt.get("theory")
    gt_kind = raw_gt_kind if isinstance(raw_gt_kind, str) and raw_gt_kind.strip() else None
    gt_theory = raw_gt_theory if isinstance(raw_gt_theory, str) and raw_gt_theory.strip() else None
    if spec is None or gt_sat is None or gt_kind is None or gt_theory is None:
        schema_ok = False
        _add_finding(
            findings,
            "error",
            "invalid_record_schema",
            source,
            "RLVR 'ground_truth' must contain 'spec' (dict), 'expected_sat' (bool), 'kind', and 'theory'.",
        )

    record_id = str(obj.get("item_id") or source)
    consistency_errors: list[str] = []
    meta_sat: bool | None = None
    if "expected_sat" in meta:
        if type(meta["expected_sat"]) is bool:
            meta_sat = meta["expected_sat"]
        else:
            schema_ok = False
            consistency_errors.append(
                f"metadata['expected_sat'] must be a strict bool, got {meta['expected_sat']!r}"
            )
            _add_finding(
                findings,
                "error",
                "invalid_record_schema",
                source,
                f"RLVR metadata['expected_sat'] must be a bool, got {meta['expected_sat']!r}.",
                record_id=record_id,
            )

    if not _check_rlvr_polarity_consistency(
        record_id=record_id,
        source=source,
        gt_sat=gt_sat,
        meta_sat=meta_sat,
        spec=spec,
        findings=findings,
    ):
        schema_ok = False

    sat = gt_sat if gt_sat is not None else meta_sat
    meta_level, meta_level_present, meta_level_invalid = _extract_strict_int_optional(meta, "level")
    gt_level, gt_level_present, gt_level_invalid = _extract_strict_int_optional(gt, "level")
    level_present = meta_level_present or gt_level_present
    level_invalid = meta_level_invalid or gt_level_invalid
    if level_invalid:
        consistency_errors.append("RLVR 'level' must be an exact non-bool int")
    level = meta_level if meta_level_present else gt_level

    meta_strs = _check_optional_str_fields(
        meta, ("theme", "motif", "bridge_mode"), "metadata", consistency_errors
    )
    gt_strs = _check_optional_str_fields(
        gt, ("theme", "motif", "bridge_mode"), "ground_truth", consistency_errors
    )
    if any(
        key in mapping and mapping[key] is not None and not isinstance(mapping[key], str)
        for mapping in (meta, gt)
        for key in ("theme", "motif", "bridge_mode")
    ):
        schema_ok = False
        _add_finding(
            findings,
            "error",
            "invalid_record_schema",
            source,
            "RLVR optional fields 'theme'/'motif'/'bridge_mode' must be string or null.",
            record_id=record_id,
        )

    theme = meta_strs["theme"] if "theme" in meta else gt_strs["theme"]
    motif = meta_strs["motif"] if "motif" in meta else gt_strs["motif"]
    bridge_mode = meta_strs["bridge_mode"] if "bridge_mode" in meta else gt_strs["bridge_mode"]

    prompt_style, prompt_style_invalid = _extract_prompt_style(meta)
    req_cert, req_cert_present, req_cert_invalid = _extract_strict_bool_flag(
        meta, "require_unsat_cert", default=True
    )
    alcuin_cert, _, alcuin_cert_invalid = _extract_strict_bool_flag(
        meta, "alcuin_deadlock_cert", default=False
    )
    diag_trace, _, diag_trace_invalid = _extract_strict_bool_flag(
        meta, "diagnostic_trace", default=False
    )

    for key in ("kind", "theory", "level", "theme", "motif", "bridge_mode"):
        if key in meta and key in gt and not _values_strict_equal(meta[key], gt[key]):
            consistency_errors.append(
                f"metadata['{key}']={meta[key]!r} disagrees with "
                f"ground_truth['{key}']={gt[key]!r}"
            )
    name_map = _extract_str_dict(gt, "name_map", consistency_errors)
    unit_name_maps = _extract_nested_str_dict(gt, "unit_name_maps", consistency_errors)
    unit_order = _extract_str_list(gt, "unit_order", consistency_errors)
    unit_theories = _extract_str_dict(gt, "unit_theories", consistency_errors)

    stored_hashes, invalid_hash_keys = _extract_stored_hashes(obj)
    for hash_key in invalid_hash_keys:
        schema_ok = False
        _add_finding(
            findings,
            "error",
            "invalid_record_schema",
            source,
            f"RLVR stored hash field '{hash_key}' must be a non-empty string.",
            record_id=record_id,
        )

    raw_prompt = obj.get("prompt")
    prompt_list: list[Any] = raw_prompt if isinstance(raw_prompt, list) else []
    prose_text = _extract_prose_from_turns(prompt_list)
    oracle_resp = obj.get("oracle_response") if isinstance(obj.get("oracle_response"), str) else None
    spec_cm = (
        spec["curriculum_metadata"]
        if spec is not None and isinstance(spec.get("curriculum_metadata"), dict)
        else None
    )

    return _LoadedEntry(
        source=source,
        record_format="rlvr",
        record_id=record_id,
        kind=gt_kind or (str(meta["kind"]) if isinstance(meta.get("kind"), str) else None),
        theory=gt_theory or (str(meta["theory"]) if isinstance(meta.get("theory"), str) else None),
        motif=motif,
        sat=sat,
        level=level,
        theme=theme,
        bridge_mode=bridge_mode,
        prose_text=prose_text,
        spec=spec,
        stored_hashes=stored_hashes,
        curriculum_metadata=spec_cm,
        oracle_target=gt if gt else None,
        oracle_response=oracle_resp,
        require_unsat_cert=req_cert,
        schema_valid=schema_ok,
        prompt_turns=raw_prompt if isinstance(raw_prompt, list) else None,
        prompt_style=prompt_style,
        prompt_style_invalid=prompt_style_invalid,
        alcuin_deadlock_cert=alcuin_cert,
        alcuin_deadlock_cert_invalid=alcuin_cert_invalid,
        diagnostic_trace=diag_trace,
        diagnostic_trace_invalid=diag_trace_invalid,
        require_unsat_cert_present=req_cert_present,
        require_unsat_cert_invalid=req_cert_invalid,
        name_map=name_map,
        unit_name_maps=unit_name_maps,
        unit_order=unit_order,
        unit_theories=unit_theories,
        metadata_consistency_errors=consistency_errors,
        level_present=level_present,
        level_invalid=level_invalid,
    )


def _coerce_sft_chat_entry(
    obj: dict[str, Any],
    source: str,
    findings: list[dict[str, Any]],
) -> _LoadedEntry:
    """Validate and coerce an SFT-chat trainer export record."""
    required = ("item_id", "messages", "metadata")
    missing = [key for key in required if key not in obj]
    schema_ok = not missing
    if missing:
        _add_finding(
            findings,
            "error",
            "invalid_record_schema",
            source,
            f"SFT-chat record missing required field(s): {missing}",
        )

    if schema_ok and (
        not isinstance(obj.get("item_id"), str)
        or not obj.get("item_id")
        or not isinstance(obj.get("metadata"), dict)
    ):
        schema_ok = False
        _add_finding(
            findings,
            "error",
            "invalid_record_schema",
            source,
            "SFT-chat record has invalid 'item_id' or 'metadata'.",
        )

    turns_ok = _check_turns_ascii_and_shape(obj.get("messages"), "messages", source, findings)
    schema_ok = schema_ok and turns_ok

    record_id = str(obj.get("item_id") or source)
    raw_meta = obj.get("metadata")
    meta: dict[str, Any] = raw_meta if isinstance(raw_meta, dict) else {}
    consistency_errors: list[str] = []

    sat: bool | None = None
    if "expected_sat" not in meta or type(meta["expected_sat"]) is not bool:
        schema_ok = False
        consistency_errors.append(
            f"metadata['expected_sat'] must be a strict bool, got {meta.get('expected_sat')!r}"
        )
        _add_finding(
            findings,
            "error",
            "invalid_record_schema",
            source,
            f"SFT-chat metadata['expected_sat'] must be a bool, got {meta.get('expected_sat')!r}.",
            record_id=record_id,
        )
    else:
        sat = meta["expected_sat"]

    level, level_present, level_invalid = _extract_strict_int_optional(meta, "level")
    if level_invalid:
        consistency_errors.append("SFT-chat metadata['level'] must be an exact non-bool int")

    opt_strs = _check_optional_str_fields(
        meta, ("theme", "motif", "bridge_mode"), "metadata", consistency_errors
    )
    if any(
        key in meta and meta[key] is not None and not isinstance(meta[key], str)
        for key in ("theme", "motif", "bridge_mode")
    ):
        schema_ok = False
        _add_finding(
            findings,
            "error",
            "invalid_record_schema",
            source,
            "SFT-chat optional fields 'theme'/'motif'/'bridge_mode' must be string or null.",
            record_id=record_id,
        )

    prompt_style, prompt_style_invalid = _extract_prompt_style(meta)
    req_cert, req_cert_present, req_cert_invalid = _extract_strict_bool_flag(
        meta, "require_unsat_cert", default=True
    )
    alcuin_cert, _, alcuin_cert_invalid = _extract_strict_bool_flag(
        meta, "alcuin_deadlock_cert", default=False
    )
    diag_trace, _, diag_trace_invalid = _extract_strict_bool_flag(
        meta, "diagnostic_trace", default=False
    )

    stored_hashes, invalid_hash_keys = _extract_stored_hashes(obj)
    for hash_key in invalid_hash_keys:
        schema_ok = False
        _add_finding(
            findings,
            "error",
            "invalid_record_schema",
            source,
            f"SFT-chat stored hash field '{hash_key}' must be a non-empty string.",
            record_id=record_id,
        )

    raw_messages = obj.get("messages")
    messages_list: list[Any] = raw_messages if isinstance(raw_messages, list) else []
    prose_text = _extract_prose_from_turns(messages_list)

    return _LoadedEntry(
        source=source,
        record_format="sft_chat",
        record_id=record_id,
        kind=str(meta["kind"]) if isinstance(meta.get("kind"), str) else None,
        theory=str(meta["theory"]) if isinstance(meta.get("theory"), str) else None,
        motif=opt_strs["motif"],
        sat=sat,
        level=level,
        theme=opt_strs["theme"],
        bridge_mode=opt_strs["bridge_mode"],
        prose_text=prose_text,
        spec=None,
        stored_hashes=stored_hashes,
        curriculum_metadata=None,
        oracle_target=None,
        oracle_response=None,
        require_unsat_cert=req_cert,
        schema_valid=schema_ok,
        prompt_turns=raw_messages if isinstance(raw_messages, list) else None,
        prompt_style=prompt_style,
        prompt_style_invalid=prompt_style_invalid,
        alcuin_deadlock_cert=alcuin_cert,
        alcuin_deadlock_cert_invalid=alcuin_cert_invalid,
        diagnostic_trace=diag_trace,
        diagnostic_trace_invalid=diag_trace_invalid,
        require_unsat_cert_present=req_cert_present,
        require_unsat_cert_invalid=req_cert_invalid,
        metadata_consistency_errors=consistency_errors,
        level_present=level_present,
        level_invalid=level_invalid,
    )


def _infer_loose_spec_sat(
    spec: dict[str, Any],
    theory: str | None,
    *,
    is_unsat_twin: bool,
) -> bool | None:
    """Determine SAT polarity for a loose spec without mutating it."""
    if isinstance(spec.get("sat"), bool):
        return bool(spec["sat"])
    if is_unsat_twin:
        return False
    if theory is None or theory == "macro_dag":
        return None
    try:
        th = load_theory(theory)
        return bool(th.solve(spec).sat)
    except (ImportError, KeyError, ValueError, RuntimeError, TypeError):
        return None


def _coerce_loose_spec_entry(
    obj: dict[str, Any],
    source: str,
    inferred_theory: str | None,
    findings: list[dict[str, Any]],
    *,
    is_unsat_twin: bool = False,
) -> _LoadedEntry:
    """Coerce a loose puzzle spec or catalog entry (including unsat_twin)."""
    is_macro_dag = obj.get("format") in ("macro_dag", "macro_dag_v1")
    spec = dict(obj)
    schema_valid = True
    motif: str | None = None
    if is_macro_dag:
        kind = "macro_dag"
        theory: str | None = "macro_dag"
        from verifiers.rlvr_reward import classify_macro_dag_motif

        if (
            not isinstance(spec.get("unit_specs"), dict)
            or not spec.get("unit_specs")
            or not isinstance(spec.get("edges"), list)
        ):
            schema_valid = False
            _add_finding(
                findings,
                "error",
                "invalid_record_schema",
                source,
                "MacroDAG loose spec must contain non-empty 'unit_specs' dict and 'edges' list.",
            )
        else:
            try:
                motif = classify_macro_dag_motif(spec)
            except (TypeError, ValueError, KeyError, AttributeError, nx.NetworkXError) as exc:
                schema_valid = False
                _add_finding(
                    findings,
                    "error",
                    "invalid_record_schema",
                    source,
                    f"Malformed MacroDAG loose spec: {exc}",
                )
    else:
        kind = "single_theory"
        raw_theory = spec.get("theory")
        theory = str(raw_theory) if isinstance(raw_theory, str) and raw_theory else inferred_theory
        if theory is not None and "theory" not in spec:
            spec["theory"] = theory

    if theory is None:
        schema_valid = False
        _add_finding(
            findings,
            "error",
            "invalid_record_schema",
            source,
            "Loose spec is missing 'theory' (and parent directory did not identify one).",
        )

    _check_optional_text_ascii(obj, ("prose",), "Loose spec", source, findings)
    prose = obj.get("prose") if isinstance(obj.get("prose"), str) else None
    sat = _infer_loose_spec_sat(spec, theory, is_unsat_twin=is_unsat_twin)
    level, level_present, level_invalid = _extract_strict_int_optional(obj, "level")
    record_id = str(obj.get("name") or source)
    consistency_errors: list[str] = []
    opt_strs = _check_optional_str_fields(
        obj, ("theme", "bridge_mode"), "loose_spec", consistency_errors
    )
    if consistency_errors:
        schema_valid = False
        _add_finding(
            findings,
            "error",
            "invalid_record_schema",
            source,
            "Loose spec optional fields 'theme'/'bridge_mode' must be string or null.",
            record_id=record_id,
        )
    return _LoadedEntry(
        source=source,
        record_format="loose_spec",
        record_id=record_id,
        kind=kind,
        theory=theory,
        motif=motif,
        sat=sat,
        level=level,
        theme=opt_strs["theme"],
        bridge_mode=opt_strs["bridge_mode"],
        prose_text=prose,
        spec=spec,
        stored_hashes={},
        curriculum_metadata=(
            obj["curriculum_metadata"]
            if isinstance(obj.get("curriculum_metadata"), dict)
            else None
        ),
        oracle_target=None,
        oracle_response=None,
        require_unsat_cert=True,
        schema_valid=schema_valid,
        metadata_consistency_errors=consistency_errors,
        level_present=level_present,
        level_invalid=level_invalid,
    )


def _coerce_item(
    raw_obj: Any,
    source: str,
    *,
    expected_format: str | None,
    inferred_theory: str | None,
    findings: list[dict[str, Any]],
) -> list[_LoadedEntry]:
    """Coerce a parsed JSON object (record or loose spec/catalog entry) into _LoadedEntry list."""
    if not isinstance(raw_obj, dict):
        _add_finding(
            findings,
            "error",
            "invalid_record_schema",
            source,
            f"Expected JSON object, got {type(raw_obj).__name__}.",
        )
        return []

    fmt = _detect_record_format(raw_obj, expected_format)
    if fmt == "raw":
        return [_coerce_raw_entry(raw_obj, source, findings)]
    if fmt == "rlvr":
        return [_coerce_rlvr_entry(raw_obj, source, findings)]
    if fmt == "sft_chat":
        return [_coerce_sft_chat_entry(raw_obj, source, findings)]

    entries = [_coerce_loose_spec_entry(raw_obj, source, inferred_theory, findings)]
    twin = raw_obj.get("unsat_twin")
    if isinstance(twin, dict):
        parent_theory = entries[0].theory or inferred_theory
        entries.append(
            _coerce_loose_spec_entry(
                twin,
                f"{source}:unsat_twin",
                parent_theory,
                findings,
                is_unsat_twin=True,
            )
        )
    return entries


def _validate_manifest_header(
    manifest_path: Path,
    findings: list[dict[str, Any]],
) -> tuple[dict[str, Any] | None, bool]:
    """Validate manifest.json ASCII encoding, JSON object shape, and required keys."""
    source = str(manifest_path)
    _, parsed, ascii_ok = _parse_json_file(manifest_path, findings, source)
    if not isinstance(parsed, dict):
        if parsed is not None:
            _add_finding(
                findings,
                "error",
                "manifest_invalid",
                source,
                "manifest.json must contain a JSON object.",
            )
        return None, ascii_ok

    missing = [key for key in _REQUIRED_MANIFEST_KEYS if key not in parsed]
    if missing:
        _add_finding(
            findings,
            "error",
            "manifest_invalid",
            source,
            f"manifest.json missing required key(s): {missing}",
        )
        return None, ascii_ok

    if parsed.get("format") not in ("jsonl", "json"):
        _add_finding(
            findings,
            "error",
            "manifest_invalid",
            source,
            f"manifest.json 'format' must be 'jsonl' or 'json', got {parsed.get('format')!r}.",
        )
        return None, ascii_ok

    if not isinstance(parsed.get("shards"), list):
        _add_finding(
            findings,
            "error",
            "manifest_invalid",
            source,
            "manifest.json 'shards' must be a list.",
        )
        return None, ascii_ok

    for count_key in ("total_records", "sat_records", "unsat_records"):
        val = parsed.get(count_key)
        if not _is_non_bool_int(val) or val < 0:
            _add_finding(
                findings,
                "error",
                "manifest_invalid",
                source,
                f"manifest.json '{count_key}' must be a non-negative integer, got {val!r}.",
            )
            return None, ascii_ok

    return parsed, ascii_ok


def _read_shard_raw_records(
    shard_path: Path,
    file_format: str,
    findings: list[dict[str, Any]],
) -> tuple[bytes | None, list[tuple[str, Any]], bool]:
    """Read and parse a .jsonl or .json shard into labeled raw objects."""
    shard_src = str(shard_path)
    if file_format == "jsonl":
        raw_bytes, parsed_rows, ascii_ok = _parse_jsonl_file(shard_path, findings, shard_src)
        raw_records: list[tuple[str, Any]] = (
            [(f"{shard_src}:{ln}", row) for ln, row in parsed_rows]
            if parsed_rows is not None
            else []
        )
        return raw_bytes, raw_records, ascii_ok

    raw_bytes, parsed_obj, ascii_ok = _parse_json_file(shard_path, findings, shard_src)
    if parsed_obj is None:
        return raw_bytes, [], ascii_ok
    if isinstance(parsed_obj, list):
        return (
            raw_bytes,
            [(f"{shard_src}#{idx}", item) for idx, item in enumerate(parsed_obj)],
            ascii_ok,
        )
    _add_finding(
        findings,
        "error",
        "invalid_record_schema",
        shard_src,
        "JSON shard must contain a JSON array of records.",
    )
    return raw_bytes, [], ascii_ok


def _validate_shard_records(
    raw_records: list[tuple[str, Any]],
    *,
    filename: str,
    split: Any,
    expected_export_format: str | None,
    findings: list[dict[str, Any]],
) -> list[_LoadedEntry]:
    """Coerce shard records and check split polarity."""
    entries: list[_LoadedEntry] = []
    for rec_src, rec_obj in raw_records:
        coerced = _coerce_item(
            rec_obj,
            rec_src,
            expected_format=expected_export_format,
            inferred_theory=None,
            findings=findings,
        )
        for entry in coerced:
            if split in ("sat", "unsat") and entry.sat is not None:
                expected_sat = split == "sat"
                if entry.sat != expected_sat:
                    _add_finding(
                        findings,
                        "error",
                        "shard_split_polarity_mismatch",
                        rec_src,
                        f"Record in {split!r} shard {filename} has sat={entry.sat!r}.",
                        expected_sat=expected_sat,
                        observed_sat=entry.sat,
                    )
        entries.extend(coerced)
    return entries


def _load_manifest_shard(
    batch_dir: Path,
    shard_info: Any,
    shard_idx: int,
    *,
    file_format: str,
    expected_export_format: str | None,
    findings: list[dict[str, Any]],
) -> tuple[list[_LoadedEntry], dict[str, Any], bool, str | None]:
    """Load, hash-check, and parse one declared shard from manifest['shards']."""
    manifest_src = str(batch_dir / "manifest.json")
    findings_before = len(findings)
    if not isinstance(shard_info, dict):
        _add_finding(
            findings,
            "error",
            "manifest_invalid",
            manifest_src,
            f"manifest.json shards[{shard_idx}] must be an object.",
        )
        return [], {"filename": None, "passed": False}, True, None

    filename = shard_info.get("filename")
    expected_count = shard_info.get("count")
    expected_sha256 = shard_info.get("sha256")
    split = shard_info.get("split")

    if (
        not isinstance(filename, str)
        or not filename
        or not _is_non_bool_int(expected_count)
        or expected_count < 0
        or not isinstance(expected_sha256, str)
        or not expected_sha256
    ):
        _add_finding(
            findings,
            "error",
            "manifest_invalid",
            manifest_src,
            f"manifest.json shards[{shard_idx}] has invalid descriptor fields.",
        )
        return (
            [],
            {"filename": filename, "passed": False},
            True,
            filename if isinstance(filename, str) else None,
        )

    if split is not None and split not in ("sat", "unsat"):
        _add_finding(
            findings,
            "error",
            "manifest_invalid",
            manifest_src,
            f"Shard {filename!r} has invalid split {split!r}; expected 'sat' or 'unsat'.",
        )

    shard_path = batch_dir / filename
    shard_src = str(shard_path)
    if not shard_path.is_file():
        _add_finding(
            findings,
            "error",
            "missing_shard_file",
            shard_src,
            f"Declared shard file does not exist: {filename}",
        )
        return (
            [],
            {
                "filename": filename,
                "expected_count": expected_count,
                "observed_count": 0,
                "passed": False,
            },
            True,
            filename,
        )

    raw_bytes, raw_records, ascii_ok = _read_shard_raw_records(
        shard_path, file_format, findings
    )

    observed_sha256: str | None = None
    if raw_bytes is not None:
        observed_sha256 = hashlib.sha256(raw_bytes).hexdigest()
        if observed_sha256 != expected_sha256:
            _add_finding(
                findings,
                "error",
                "shard_sha256_mismatch",
                shard_src,
                f"SHA-256 mismatch for {filename}: expected {expected_sha256}, observed {observed_sha256}.",
                expected_sha256=expected_sha256,
                observed_sha256=observed_sha256,
            )

    observed_count = len(raw_records)
    if observed_count != expected_count:
        _add_finding(
            findings,
            "error",
            "shard_count_mismatch",
            shard_src,
            f"Record count mismatch for {filename}: expected {expected_count}, observed {observed_count}.",
            expected_count=expected_count,
            observed_count=observed_count,
        )

    entries = _validate_shard_records(
        raw_records,
        filename=filename,
        split=split,
        expected_export_format=expected_export_format,
        findings=findings,
    )
    shard_has_error = any(f["severity"] == "error" for f in findings[findings_before:])
    shard_summary = {
        "filename": filename,
        "split": split,
        "expected_count": expected_count,
        "observed_count": observed_count,
        "expected_sha256": expected_sha256,
        "observed_sha256": observed_sha256,
        "passed": ascii_ok and not shard_has_error,
    }
    return entries, shard_summary, ascii_ok, filename


def _validate_manifest_policy_fields(
    manifest: dict[str, Any],
    manifest_src: str,
    findings: list[dict[str, Any]],
) -> tuple[str | None, tuple[int, ...] | None, str | None, bool | None, bool | None, bool]:
    """Strictly validate optional manifest policy fields, emitting manifest_invalid on errors."""
    from verifiers.rlvr_reward import PROMPT_STYLE_SYSTEM_PROMPTS

    ok = True
    expected_export: str | None = None
    if "export_format" in manifest:
        raw_export = manifest["export_format"]
        if isinstance(raw_export, str) and raw_export in ("raw", "rlvr", "sft_chat"):
            expected_export = raw_export
        else:
            ok = False
            _add_finding(
                findings,
                "error",
                "manifest_invalid",
                manifest_src,
                f"manifest.json 'export_format' must be 'raw', 'rlvr', or 'sft_chat', got {raw_export!r}.",
            )

    if "mode" in manifest and manifest["mode"] != "training":
        ok = False
        _add_finding(
            findings,
            "error",
            "manifest_invalid",
            manifest_src,
            f"manifest.json 'mode' must be 'training', got {manifest['mode']!r}.",
        )

    manifest_levels: tuple[int, ...] | None = None
    allowed_levels = (0, 1, 2)
    if "levels" not in manifest:
        if manifest.get("mode") == "training":
            ok = False
            _add_finding(
                findings,
                "error",
                "manifest_invalid",
                manifest_src,
                "manifest.json with mode='training' must declare 'levels'.",
            )
    else:
        raw_levels = manifest["levels"]
        if (
            isinstance(raw_levels, list)
            and len(raw_levels) > 0
            and all(_is_non_bool_int(item) and item in allowed_levels for item in raw_levels)
        ):
            manifest_levels = tuple(raw_levels)
        else:
            ok = False
            _add_finding(
                findings,
                "error",
                "manifest_invalid",
                manifest_src,
                (
                    f"manifest.json 'levels' must be a non-empty list of ints in "
                    f"{list(allowed_levels)}, got {raw_levels!r}."
                ),
            )

    manifest_prompt_style: str | None = None
    if "prompt_style" in manifest:
        raw_style = manifest["prompt_style"]
        if isinstance(raw_style, str) and raw_style in PROMPT_STYLE_SYSTEM_PROMPTS:
            manifest_prompt_style = raw_style
        else:
            ok = False
            _add_finding(
                findings,
                "error",
                "manifest_invalid",
                manifest_src,
                f"manifest.json 'prompt_style' must be one of {sorted(PROMPT_STYLE_SYSTEM_PROMPTS)}, got {raw_style!r}.",
            )

    manifest_require_unsat_cert: bool | None = None
    if "require_unsat_cert" in manifest:
        raw_req = manifest["require_unsat_cert"]
        if type(raw_req) is bool:
            manifest_require_unsat_cert = raw_req
        else:
            ok = False
            _add_finding(
                findings,
                "error",
                "manifest_invalid",
                manifest_src,
                f"manifest.json 'require_unsat_cert' must be a bool, got {raw_req!r}.",
            )

    manifest_include_rlvr_fields: bool | None = None
    if "include_rlvr_fields" in manifest:
        raw_inc = manifest["include_rlvr_fields"]
        if type(raw_inc) is bool:
            manifest_include_rlvr_fields = raw_inc
        else:
            ok = False
            _add_finding(
                findings,
                "error",
                "manifest_invalid",
                manifest_src,
                f"manifest.json 'include_rlvr_fields' must be a bool, got {raw_inc!r}.",
            )

    return (
        expected_export,
        manifest_levels,
        manifest_prompt_style,
        manifest_require_unsat_cert,
        manifest_include_rlvr_fields,
        ok,
    )


def _load_training_batch_dir(
    batch_dir: Path,
    findings: list[dict[str, Any]],
) -> tuple[list[_LoadedEntry], dict[str, Any], list[dict[str, Any]], bool]:
    """Load and validate a training batch directory containing manifest.json."""
    manifest_path = batch_dir / "manifest.json"
    manifest, manifest_ascii_ok = _validate_manifest_header(manifest_path, findings)
    if manifest is None:
        return [], {"path": str(manifest_path), "passed": False}, [], manifest_ascii_ok

    file_format = str(manifest["format"])
    (
        expected_export,
        manifest_levels,
        manifest_prompt_style,
        manifest_require_unsat_cert,
        manifest_include_rlvr_fields,
        policy_ok,
    ) = _validate_manifest_policy_fields(manifest, str(manifest_path), findings)

    all_entries: list[_LoadedEntry] = []
    shard_checks: list[dict[str, Any]] = []
    declared_filenames: set[str] = set()
    ascii_ok = manifest_ascii_ok
    dup_shard_found = False

    for idx, shard_info in enumerate(manifest["shards"]):
        shard_entries, shard_summary, shard_ascii_ok, fname = _load_manifest_shard(
            batch_dir,
            shard_info,
            idx,
            file_format=file_format,
            expected_export_format=expected_export,
            findings=findings,
        )
        if fname is not None:
            if fname in declared_filenames:
                dup_shard_found = True
                shard_summary["passed"] = False
                _add_finding(
                    findings,
                    "error",
                    "duplicate_shard_declaration",
                    str(manifest_path),
                    f"manifest.json declares duplicate shard filename: {fname}",
                    filename=fname,
                )
            else:
                declared_filenames.add(fname)
        for entry in shard_entries:
            entry.manifest_levels = manifest_levels
            entry.manifest_prompt_style = manifest_prompt_style
            entry.manifest_require_unsat_cert = manifest_require_unsat_cert
            entry.manifest_include_rlvr_fields = manifest_include_rlvr_fields
        all_entries.extend(shard_entries)
        shard_checks.append(shard_summary)
        ascii_ok = ascii_ok and shard_ascii_ok

    unlisted: list[str] = []
    for candidate in sorted(
        [*batch_dir.glob("shard_*.json"), *batch_dir.glob("shard_*.jsonl")],
        key=lambda p: p.name,
    ):
        if candidate.name not in declared_filenames:
            unlisted.append(candidate.name)
            _add_finding(
                findings,
                "warning",
                "unlisted_shard_file",
                str(candidate),
                f"Unlisted shard file present in batch directory: {candidate.name}",
            )

    observed_total = len(all_entries)
    observed_sat = sum(1 for e in all_entries if e.sat is True)
    observed_unsat = sum(1 for e in all_entries if e.sat is False)
    expected_total = int(manifest["total_records"])
    expected_sat = int(manifest["sat_records"])
    expected_unsat = int(manifest["unsat_records"])

    counts_match = (
        observed_total == expected_total
        and observed_sat == expected_sat
        and observed_unsat == expected_unsat
    )
    if not counts_match:
        _add_finding(
            findings,
            "error",
            "manifest_count_mismatch",
            str(manifest_path),
            (
                f"Manifest count mismatch: expected total={expected_total}, sat={expected_sat}, "
                f"unsat={expected_unsat}; observed total={observed_total}, sat={observed_sat}, "
                f"unsat={observed_unsat}."
            ),
        )

    manifest_passed = (
        counts_match
        and policy_ok
        and not dup_shard_found
        and all(s["passed"] for s in shard_checks)
        and ascii_ok
    )
    manifest_summary = {
        "path": str(manifest_path),
        "schema_version": manifest.get("schema_version"),
        "format": file_format,
        "export_format": expected_export,
        "expected_total": expected_total,
        "observed_total": observed_total,
        "expected_sat": expected_sat,
        "observed_sat": observed_sat,
        "expected_unsat": expected_unsat,
        "observed_unsat": observed_unsat,
        "shards_verified": len(shard_checks),
        "unlisted_shards": unlisted,
        "passed": manifest_passed,
    }
    return all_entries, manifest_summary, shard_checks, ascii_ok


def _load_loose_file(
    file_path: Path,
    findings: list[dict[str, Any]],
) -> tuple[list[_LoadedEntry], bool]:
    """Load one loose .json or .jsonl spec, catalog, or shard file."""
    source = str(file_path)
    parent_name = file_path.parent.name
    from theories.registry import THEORY_REGISTRY

    inferred_theory = parent_name if parent_name in THEORY_REGISTRY else None

    if file_path.suffix == ".jsonl":
        _, rows, ascii_ok = _parse_jsonl_file(file_path, findings, source)
        if rows is None:
            return [], ascii_ok
        entries: list[_LoadedEntry] = []
        for line_no, obj in rows:
            entries.extend(
                _coerce_item(
                    obj,
                    f"{source}:{line_no}",
                    expected_format=None,
                    inferred_theory=inferred_theory,
                    findings=findings,
                )
            )
        return entries, ascii_ok

    _, parsed, ascii_ok = _parse_json_file(file_path, findings, source)
    if parsed is None:
        return [], ascii_ok
    if isinstance(parsed, list):
        entries = []
        for idx, obj in enumerate(parsed):
            entries.extend(
                _coerce_item(
                    obj,
                    f"{source}#{idx}",
                    expected_format=None,
                    inferred_theory=inferred_theory,
                    findings=findings,
                )
            )
        return entries, ascii_ok

    return (
        _coerce_item(
            parsed,
            source,
            expected_format=None,
            inferred_theory=inferred_theory,
            findings=findings,
        ),
        ascii_ok,
    )


def _load_all_inputs(
    inputs: Sequence[str | Path],
    findings: list[dict[str, Any]],
) -> tuple[list[_LoadedEntry], dict[str, Any]]:
    """Load all positional inputs and build the integrity summary."""
    entries: list[_LoadedEntry] = []
    input_modes: list[str] = []
    manifest_checks: list[dict[str, Any]] = []
    shard_checks: list[dict[str, Any]] = []
    files_checked = 0
    ascii_ok = True

    if not inputs:
        _add_finding(findings, "error", "no_inputs_provided", "<cli>", "No input paths provided.")

    for raw_input in inputs:
        path = Path(raw_input)
        if not path.exists():
            _add_finding(
                findings,
                "error",
                "missing_input_path",
                str(raw_input),
                f"Input path does not exist: {raw_input}",
            )
            continue

        if path.is_dir():
            if (path / "manifest.json").is_file():
                input_modes.append("training_batch")
                batch_entries, m_summary, s_checks, batch_ascii = _load_training_batch_dir(
                    path, findings
                )
                entries.extend(batch_entries)
                manifest_checks.append(m_summary)
                shard_checks.extend(s_checks)
                files_checked += 1 + len(s_checks)
                ascii_ok = ascii_ok and batch_ascii
            else:
                input_modes.append("spec_directory")
                candidates = sorted(
                    p
                    for p in path.iterdir()
                    if p.is_file() and p.suffix in (".json", ".jsonl")
                )
                if not candidates:
                    _add_finding(
                        findings,
                        "warning",
                        "empty_input_directory",
                        str(path),
                        f"Directory contains no .json or .jsonl files: {path}",
                    )
                for file_path in candidates:
                    file_entries, file_ascii = _load_loose_file(file_path, findings)
                    entries.extend(file_entries)
                    files_checked += 1
                    ascii_ok = ascii_ok and file_ascii
        else:
            input_modes.append("loose_file")
            file_entries, file_ascii = _load_loose_file(path, findings)
            entries.extend(file_entries)
            files_checked += 1
            ascii_ok = ascii_ok and file_ascii

    detected_formats: dict[str, int] = {}
    for entry in entries:
        detected_formats[entry.record_format] = detected_formats.get(entry.record_format, 0) + 1

    integrity_passed = not any(
        f["severity"] == "error" for f in findings
    )
    integrity = {
        "passed": integrity_passed,
        "input_modes": sorted(set(input_modes)),
        "manifests_checked": len(manifest_checks),
        "shards_checked": len(shard_checks),
        "files_checked": files_checked,
        "records_loaded": len(entries),
        "detected_formats": dict(sorted(detected_formats.items())),
        "ascii_ok": ascii_ok,
        "manifest_checks": manifest_checks,
        "shard_checks": shard_checks,
    }
    return entries, integrity


def _match_seen_dedup(
    *,
    dedup_hash: str | None,
    exact_hash: str | None,
    canon: dict[str, Any] | None,
    seen_dedup: dict[str, list[tuple[dict[str, Any] | None, str]]],
    seen_exact: dict[str, list[tuple[dict[str, Any] | None, str]]],
) -> list[str]:
    """Return collision descriptions if entry duplicates an earlier seen record."""
    collisions: list[str] = []
    if dedup_hash is not None and dedup_hash in seen_dedup:
        for prev_canon, prev_source in seen_dedup[dedup_hash]:
            if (
                canon is None
                or prev_canon is None
                or specs_are_isomorphic(canon, prev_canon, check_bound=True)
            ):
                collisions.append(f"dedup_hash={prev_source}")
                break
    if exact_hash is not None and exact_hash in seen_exact:
        for prev_canon, prev_source in seen_exact[exact_hash]:
            if canon is None or prev_canon is None or canon == prev_canon:
                collisions.append(f"exact_hash={prev_source}")
                break
    return collisions


def _check_held_out_and_seen(
    *,
    entry: _LoadedEntry,
    canon: dict[str, Any] | None,
    dedup_hash: str | None,
    structure_hash: str | None,
    exact_hash: str | None,
    dedup_index: DedupIndex,
    seen_dedup: dict[str, list[tuple[dict[str, Any] | None, str]]],
    seen_exact: dict[str, list[tuple[dict[str, Any] | None, str]]],
    findings: list[dict[str, Any]],
) -> tuple[bool, bool]:
    """Check one entry's fingerprints against held-out and intra-dataset seen sets."""
    if canon is not None:
        matched_hashes, unique_sources = dedup_index.find_held_out_matches(
            canon, check_structure=True
        )
    else:
        matched_hashes = []
        raw_sources: list[str] = []
        checks = (
            ("dedup_hash", dedup_hash, dedup_index.held_out_dedup_hashes),
            ("exact_hash", exact_hash, dedup_index.held_out_exact_hashes),
            ("structure_hash", structure_hash, dedup_index.held_out_structure_hashes),
        )
        for hash_name, hash_val, pool in checks:
            if hash_val is not None and hash_val in pool:
                matched_hashes.append(hash_name)
                src = dedup_index.held_out_sources.get(hash_val)
                if src:
                    raw_sources.append(src)
        unique_sources = sorted(set(raw_sources))

    leaked = False
    if matched_hashes:
        leaked = True
        primary_src = unique_sources[0] if unique_sources else "unknown"
        _add_finding(
            findings,
            "error",
            "held_out_leak",
            entry.source,
            (
                f"Record {entry.record_id!r} matches held-out pool on {matched_hashes} "
                f"(source={primary_src})."
            ),
            record_id=entry.record_id,
            matched_hashes=matched_hashes,
            held_out_source=primary_src,
            held_out_sources=unique_sources,
        )

    dup_collisions = _match_seen_dedup(
        dedup_hash=dedup_hash,
        exact_hash=exact_hash,
        canon=canon,
        seen_dedup=seen_dedup,
        seen_exact=seen_exact,
    )
    dup = bool(dup_collisions)
    if dup:
        _add_finding(
            findings,
            "error",
            "intra_dataset_duplicate",
            entry.source,
            f"Record {entry.record_id!r} duplicates earlier dataset record ({', '.join(dup_collisions)}).",
            record_id=entry.record_id,
            collisions=dup_collisions,
        )
    else:
        if dedup_hash is not None:
            seen_dedup.setdefault(dedup_hash, []).append((canon, entry.source))
        if exact_hash is not None:
            seen_exact.setdefault(exact_hash, []).append((canon, entry.source))

    return leaked, dup


def _check_leakage(
    entries: Sequence[_LoadedEntry],
    dedup_index: DedupIndex,
    findings: list[dict[str, Any]],
) -> dict[str, Any]:
    """Audit all entries for hash tampering, held-out leakage, and intra-dataset duplicates."""
    seen_dedup: dict[str, list[tuple[dict[str, Any] | None, str]]] = {}
    seen_exact: dict[str, list[tuple[dict[str, Any] | None, str]]] = {}
    held_out_leaks = 0
    intra_duplicates = 0
    hash_mismatches = 0
    records_checked = 0

    for entry in entries:
        records_checked += 1
        if entry.spec is not None:
            try:
                canon = canonicalize_spec(entry.spec)
                fp: SpecFingerprint = fingerprint_spec(canon)
            except Exception as exc:
                _add_finding(
                    findings,
                    "error",
                    "fingerprint_failed",
                    entry.source,
                    f"Failed to fingerprint spec for {entry.record_id!r}: {exc}",
                    record_id=entry.record_id,
                )
                continue

            for key in ("dedup_hash", "structure_hash", "exact_hash"):
                stored = entry.stored_hashes.get(key)
                computed = getattr(fp, key)
                if stored is not None and stored != computed:
                    hash_mismatches += 1
                    _add_finding(
                        findings,
                        "error",
                        "hash_mismatch",
                        entry.source,
                        f"Stored '{key}' mismatch on {entry.record_id!r}: stored={stored}, computed={computed}.",
                        record_id=entry.record_id,
                        hash_field=key,
                        expected_hash=computed,
                        stored_hash=stored,
                    )

            leaked, dup = _check_held_out_and_seen(
                entry=entry,
                canon=canon,
                dedup_hash=fp.dedup_hash,
                structure_hash=fp.structure_hash,
                exact_hash=fp.exact_hash,
                dedup_index=dedup_index,
                seen_dedup=seen_dedup,
                seen_exact=seen_exact,
                findings=findings,
            )
            held_out_leaks += int(leaked)
            intra_duplicates += int(dup)
            continue

        # sft_chat or spec-less records: audit stored metadata hashes
        d_hash = entry.stored_hashes.get("dedup_hash")
        s_hash = entry.stored_hashes.get("structure_hash")
        e_hash = entry.stored_hashes.get("exact_hash")
        if d_hash is None and s_hash is None and e_hash is None:
            _add_finding(
                findings,
                "warning",
                "missing_dedup_hashes",
                entry.source,
                f"Record {entry.record_id!r} omits spec and stored metadata hashes.",
                record_id=entry.record_id,
            )
            continue
        leaked, dup = _check_held_out_and_seen(
            entry=entry,
            canon=None,
            dedup_hash=d_hash,
            structure_hash=s_hash,
            exact_hash=e_hash,
            dedup_index=dedup_index,
            seen_dedup=seen_dedup,
            seen_exact=seen_exact,
            findings=findings,
        )
        held_out_leaks += int(leaked)
        intra_duplicates += int(dup)

    return {
        "held_out_indexed": dedup_index.held_out_count,
        "records_checked": records_checked,
        "held_out_leaks": held_out_leaks,
        "intra_dataset_duplicates": intra_duplicates,
        "hash_mismatches": hash_mismatches,
        "passed": (
            held_out_leaks == 0
            and intra_duplicates == 0
            and hash_mismatches == 0
        ),
    }


def _percentile(sorted_vals: list[float | int], q: float) -> float | int:
    """Compute inclusive linear-interpolated percentile on a non-empty sorted sequence."""
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    val = float(sorted_vals[lo]) + frac * (float(sorted_vals[hi]) - float(sorted_vals[lo]))
    return round(val, 6)


def _build_distribution_summary(
    values: list[int | float],
    *,
    include_histogram: bool,
    include_p90: bool,
) -> dict[str, Any]:
    """Summarize a numeric sample with min/p50/(p90)/max and optional histogram."""
    if not values:
        summary: dict[str, Any] = {
            "count": 0,
            "min": None,
            "p50": None,
            "max": None,
        }
        if include_p90:
            summary["p90"] = None
        if include_histogram:
            summary["histogram"] = {}
        return summary

    sorted_vals = sorted(values)
    summary = {
        "count": len(sorted_vals),
        "min": sorted_vals[0],
        "p50": _percentile(sorted_vals, 0.50),
        "max": sorted_vals[-1],
    }
    if include_p90:
        summary["p90"] = _percentile(sorted_vals, 0.90)
    if include_histogram:
        counts: dict[str, int] = {}
        for val in sorted_vals:
            key = str(val)
            counts[key] = counts.get(key, 0) + 1
        summary["histogram"] = counts
    return summary


def _append_numeric_metric(
    cm: dict[str, Any],
    scalar_key: str,
    sink_key: str,
    target: list[int | float],
) -> None:
    """Append finite scalar or per-sink numeric metrics from curriculum_metadata."""
    raw_scalar = cm.get(scalar_key)
    if _is_finite_number(raw_scalar):
        target.append(raw_scalar)
    sink_map = cm.get(sink_key)
    if isinstance(sink_map, dict):
        for val in sink_map.values():
            if _is_finite_number(val):
                target.append(val)


def _collect_slack_and_deficit(
    entries: Sequence[_LoadedEntry],
) -> tuple[list[int | float], list[int | float]]:
    """Collect finite slack (SAT) and deficit (UNSAT) values from curriculum_metadata."""
    slacks: list[int | float] = []
    deficits: list[int | float] = []
    for entry in entries:
        cm = entry.curriculum_metadata
        if not isinstance(cm, dict):
            continue
        if entry.sat is not False:
            _append_numeric_metric(cm, "slack", "sink_slack", slacks)
        if entry.sat is not True:
            _append_numeric_metric(cm, "deficit", "sink_deficit", deficits)
    return slacks, deficits


def _record_cliff_violation(
    *,
    entry: _LoadedEntry,
    unit_id: str | None,
    theory_name: str,
    polarity: str,
    reason: str,
    violations: list[dict[str, Any]],
    findings: list[dict[str, Any]],
    scalar_bound: int | float | None = None,
    trivial_bound: int | float | None = None,
    margin: int | float | None = None,
) -> None:
    """Append a Gate 4 cliff violation record and matching error finding."""
    violation: dict[str, Any] = {
        "source": entry.source,
        "record_id": entry.record_id,
        "unit_id": unit_id,
        "theory": theory_name,
        "polarity": polarity,
        "reason": reason,
    }
    if scalar_bound is not None:
        violation["scalar_bound"] = scalar_bound
    if trivial_bound is not None:
        violation["trivial_bound"] = trivial_bound
    if margin is not None:
        violation["margin"] = margin
    violations.append(violation)
    extra = {k: v for k, v in violation.items() if k != "source"}
    _add_finding(findings, "error", "gate4_cliff_violation", entry.source, reason, **extra)


def _check_single_unit_cliff(
    *,
    entry: _LoadedEntry,
    unit_id: str | None,
    theory_name: str,
    th: Any,
    unit_spec: dict[str, Any],
    unit_is_sat: bool,
    sat_margins: list[int | float],
    unsat_margins: list[int | float],
    violations: list[dict[str, Any]],
    findings: list[dict[str, Any]],
) -> None:
    """Compute Gate 4 cliff margin for one scalar-bounded unit."""
    if not th.has_scalar_bound():
        return

    unit_label = f"{entry.record_id}:{unit_id}" if unit_id else entry.record_id
    try:
        bound = th.scalar_bound(unit_spec)
        if not _is_finite_number(bound):
            raise ValueError(f"non-finite scalar_bound={bound!r}")
        if unit_is_sat:
            triv = th.trivial_sat_bound(unit_spec)
            if not _is_finite_number(triv):
                raise ValueError(f"non-finite trivial_sat_bound={triv!r}")
            margin = triv - bound
            sat_margins.append(margin)
            if not (margin > 0):
                reason = f"Gate 4a violation on SAT {unit_label}: scalar_bound={bound} >= trivial_sat_bound={triv}"
                _record_cliff_violation(
                    entry=entry,
                    unit_id=unit_id,
                    theory_name=theory_name,
                    polarity="sat",
                    reason=reason,
                    violations=violations,
                    findings=findings,
                    scalar_bound=bound,
                    trivial_bound=triv,
                    margin=margin,
                )
        else:
            triv = th.trivial_unsat_bound(unit_spec)
            if not _is_finite_number(triv):
                raise ValueError(f"non-finite trivial_unsat_bound={triv!r}")
            margin = bound - triv
            unsat_margins.append(margin)
            if not (margin >= 0):
                reason = f"Gate 4b violation on UNSAT {unit_label}: scalar_bound={bound} < trivial_unsat_bound={triv}"
                _record_cliff_violation(
                    entry=entry,
                    unit_id=unit_id,
                    theory_name=theory_name,
                    polarity="unsat",
                    reason=reason,
                    violations=violations,
                    findings=findings,
                    scalar_bound=bound,
                    trivial_bound=triv,
                    margin=margin,
                )
    except (ValueError, KeyError, TypeError, RuntimeError) as exc:
        reason = f"Gate 4 cliff check failed on {unit_label} ({theory_name}): {exc}"
        _record_cliff_violation(
            entry=entry,
            unit_id=unit_id,
            theory_name=theory_name,
            polarity="sat" if unit_is_sat else "unsat",
            reason=reason,
            violations=violations,
            findings=findings,
        )


def _resolve_unit_polarity(
    *,
    entry: _LoadedEntry,
    unit_id: str,
    unit_theory: str,
    th: Any,
    unit_spec: dict[str, Any],
    formal_records: Any,
) -> bool:
    """Determine SAT polarity for one MacroDAG unit without mutating spec."""
    from tools.verify_puzzle import _unit_is_sat

    if isinstance(formal_records, dict) and isinstance(formal_records.get(unit_id), dict):
        return _unit_is_sat(unit_theory, formal_records[unit_id])
    try:
        return bool(th.solve(unit_spec).sat)
    except (ValueError, KeyError, TypeError, RuntimeError):
        return bool(entry.sat) if entry.sat is not None else True


def _check_macro_dag_cliffs(
    entry: _LoadedEntry,
    sat_margins: list[int | float],
    unsat_margins: list[int | float],
    violations: list[dict[str, Any]],
    findings: list[dict[str, Any]],
) -> None:
    """Run Gate 4 cliff margin checks on every scalar-bounded unit in a MacroDAG spec."""
    spec = entry.spec
    if spec is None:
        return
    unit_specs = spec.get("unit_specs")
    if not isinstance(unit_specs, dict):
        return
    formal_records = spec.get("formal_records")

    for uid in sorted(unit_specs):
        unit_spec = unit_specs[uid]
        if not isinstance(unit_spec, dict):
            continue
        unit_theory = unit_spec.get("theory")
        if not isinstance(unit_theory, str) or not unit_theory:
            continue
        th = _load_theory_safe(
            unit_theory,
            source=entry.source,
            record_id=f"{entry.record_id}:{uid}",
            findings=findings,
        )
        if th is None or not th.has_scalar_bound():
            continue
        unit_is_sat = _resolve_unit_polarity(
            entry=entry,
            unit_id=uid,
            unit_theory=unit_theory,
            th=th,
            unit_spec=unit_spec,
            formal_records=formal_records,
        )
        _check_single_unit_cliff(
            entry=entry,
            unit_id=uid,
            theory_name=unit_theory,
            th=th,
            unit_spec=unit_spec,
            unit_is_sat=unit_is_sat,
            sat_margins=sat_margins,
            unsat_margins=unsat_margins,
            violations=violations,
            findings=findings,
        )


def _check_single_theory_cliffs(
    entry: _LoadedEntry,
    sat_margins: list[int | float],
    unsat_margins: list[int | float],
    violations: list[dict[str, Any]],
    findings: list[dict[str, Any]],
) -> None:
    """Run Gate 4 cliff margin check on a single-theory spec."""
    spec = entry.spec
    if spec is None:
        return
    theory_name = entry.theory or (
        str(spec["theory"]) if isinstance(spec.get("theory"), str) else ""
    )
    if not theory_name:
        return
    th = _load_theory_safe(
        theory_name,
        source=entry.source,
        record_id=entry.record_id,
        findings=findings,
    )
    if th is None or not th.has_scalar_bound():
        return

    single_is_sat: bool | None = entry.sat
    if single_is_sat is None:
        if isinstance(spec.get("sat"), bool):
            single_is_sat = bool(spec["sat"])
        else:
            try:
                single_is_sat = bool(th.solve(spec).sat)
            except (ValueError, KeyError, TypeError, RuntimeError):
                single_is_sat = True

    _check_single_unit_cliff(
        entry=entry,
        unit_id=None,
        theory_name=theory_name,
        th=th,
        unit_spec=spec,
        unit_is_sat=bool(single_is_sat),
        sat_margins=sat_margins,
        unsat_margins=unsat_margins,
        violations=violations,
        findings=findings,
    )


def _compute_cliff_margins(
    entries: Sequence[_LoadedEntry],
    findings: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute Gate 4 cliff margins across all scalar-bounded single-theory and MacroDAG units."""
    sat_margins: list[int | float] = []
    unsat_margins: list[int | float] = []
    violations: list[dict[str, Any]] = []

    for entry in entries:
        if entry.spec is None:
            continue
        is_macro = entry.kind == "macro_dag" or entry.spec.get("format") in (
            "macro_dag",
            "macro_dag_v1",
        )
        if is_macro:
            _check_macro_dag_cliffs(entry, sat_margins, unsat_margins, violations, findings)
        else:
            _check_single_theory_cliffs(entry, sat_margins, unsat_margins, violations, findings)

    return {
        "sat_margin_stats": _build_distribution_summary(
            sat_margins, include_histogram=False, include_p90=False
        ),
        "unsat_margin_stats": _build_distribution_summary(
            unsat_margins, include_histogram=False, include_p90=False
        ),
        "violation_count": len(violations),
        "violations": violations,
    }


def _compute_telemetry(
    entries: Sequence[_LoadedEntry],
    findings: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute distribution, slice, cliff margin, and prose length telemetry."""
    total_records = len(entries)
    sat_count = sum(1 for e in entries if e.sat is True)
    unsat_count = sum(1 for e in entries if e.sat is False)
    sat_ratio = round(sat_count / total_records, 6) if total_records > 0 else None

    if total_records > 0 and sat_count != unsat_count:
        _add_finding(
            findings,
            "warning",
            "sat_unsat_imbalance",
            "<dataset>",
            f"Dataset SAT/UNSAT counts are imbalanced: sat={sat_count}, unsat={unsat_count}.",
            sat_count=sat_count,
            unsat_count=unsat_count,
        )

    counts_by_slice: dict[str, dict[str, int]] = {dim: {} for dim in _SLICE_DIMENSIONS}
    char_lengths: list[int | float] = []
    word_lengths: list[int | float] = []

    for entry in entries:
        slice_vals = {
            "kind": entry.kind,
            "theory": entry.theory,
            "motif": entry.motif,
            "level": entry.level,
            "theme": entry.theme,
            "bridge_mode": entry.bridge_mode,
        }
        for dim in _SLICE_DIMENSIONS:
            raw_val = slice_vals[dim]
            label = str(raw_val) if raw_val is not None else "none"
            counts_by_slice[dim][label] = counts_by_slice[dim].get(label, 0) + 1

        if entry.prose_text is not None:
            char_lengths.append(len(entry.prose_text))
            word_lengths.append(len(entry.prose_text.split()))

    sorted_slices = {
        dim: dict(sorted(counts.items()))
        for dim, counts in counts_by_slice.items()
    }
    slacks, deficits = _collect_slack_and_deficit(entries)

    return {
        "total_records": total_records,
        "sat_count": sat_count,
        "unsat_count": unsat_count,
        "sat_ratio": sat_ratio,
        "counts_by_slice": sorted_slices,
        "slack_distribution": _build_distribution_summary(
            slacks, include_histogram=True, include_p90=False
        ),
        "deficit_distribution": _build_distribution_summary(
            deficits, include_histogram=True, include_p90=False
        ),
        "cliff_margins": _compute_cliff_margins(entries, findings),
        "prose_length": {
            "chars": _build_distribution_summary(
                char_lengths, include_histogram=False, include_p90=True
            ),
            "words": _build_distribution_summary(
                word_lengths, include_histogram=False, include_p90=True
            ),
        },
    }


def _check_verified_polarity(
    entry: _LoadedEntry,
    actual_sat: bool | None,
    findings: list[dict[str, Any]],
) -> bool:
    """Confirm record sat / expected_sat matches solved spec polarity."""
    if entry.sat is None or actual_sat is None or entry.sat == actual_sat:
        return True
    _add_finding(
        findings,
        "error",
        "sat_polarity_mismatch",
        entry.source,
        (
            f"Record {entry.record_id!r} claims sat={entry.sat!r}, "
            f"but solved spec satisfiability is {actual_sat!r}."
        ),
        record_id=entry.record_id,
        expected_sat=entry.sat,
        actual_sat=actual_sat,
    )
    return False


def _verify_single_spec_oracle(
    entry: _LoadedEntry,
    spec_obj: dict[str, Any],
    findings: list[dict[str, Any]],
) -> bool:
    """Verify one entry's spec using THEORY_REGISTRY or _check_macro_dag_spec."""
    from theories.registry import THEORY_REGISTRY
    from tools.verify_puzzle import _check_macro_dag_spec

    spec = copy.deepcopy(spec_obj)
    is_macro = entry.kind == "macro_dag" or spec.get("format") in ("macro_dag", "macro_dag_v1")
    if is_macro:
        path_stub = Path(f"{entry.record_id}.json")
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                _check_macro_dag_spec(
                    spec,
                    path_stub,
                    check_nontriviality=False,
                    allow_unpaired=True,
                )
        except Exception as exc:
            _add_finding(
                findings,
                "error",
                "spec_verification_failed",
                entry.source,
                f"MacroDAG spec verification failed for {entry.record_id!r}: {exc}",
                record_id=entry.record_id,
            )
            return False
        actual_sat = spec.get("sat") if isinstance(spec.get("sat"), bool) else None
        return _check_verified_polarity(entry, actual_sat, findings)

    theory_name = entry.theory or (
        str(spec["theory"]) if isinstance(spec.get("theory"), str) else ""
    )
    if theory_name not in THEORY_REGISTRY:
        already_flagged = any(
            f["code"] == "unknown_theory" and f["source"] == entry.source
            for f in findings
        )
        if not already_flagged:
            _add_finding(
                findings,
                "error",
                "unknown_theory",
                entry.source,
                f"Unknown theory {theory_name!r} for spec verification on {entry.record_id!r}.",
                record_id=entry.record_id,
                theory=theory_name,
            )
        return False

    verifier = cast(Callable[..., bool], THEORY_REGISTRY[theory_name])
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            verified = bool(verifier(spec, name=entry.record_id))
    except Exception as exc:
        _add_finding(
            findings,
            "error",
            "spec_verification_failed",
            entry.source,
            f"Spec verifier raised on {entry.record_id!r} ({theory_name}): {exc}",
            record_id=entry.record_id,
        )
        return False

    if not verified:
        _add_finding(
            findings,
            "error",
            "spec_verification_failed",
            entry.source,
            f"Spec verifier returned False for {entry.record_id!r} ({theory_name}).",
            record_id=entry.record_id,
        )
        return False

    solved_sat: bool | None = None
    if isinstance(spec.get("sat"), bool):
        solved_sat = bool(spec["sat"])
    else:
        th = _load_theory_safe(
            theory_name,
            source=entry.source,
            record_id=entry.record_id,
            findings=findings,
            emit_finding=False,
        )
        if th is not None:
            try:
                solved_sat = bool(th.solve(spec).sat)
            except (ValueError, KeyError, TypeError, RuntimeError):
                solved_sat = None
    return _check_verified_polarity(entry, solved_sat, findings)


def _validate_prompt_metadata_and_manifest(
    entry: _LoadedEntry,
) -> tuple[str | None, list[str]]:
    """Validate record prompt metadata types and manifest-level consistency."""
    from verifiers.rlvr_reward import PROMPT_STYLE_SYSTEM_PROMPTS

    errors = list(entry.metadata_consistency_errors)
    flag_checks = (
        (entry.raw_prompt_invalid, "raw 'prompt' field must be a string"),
        (entry.prompt_style_invalid, "'prompt_style' field must be a non-empty string"),
        (entry.alcuin_deadlock_cert_invalid, "'alcuin_deadlock_cert' must be a strict bool"),
        (entry.diagnostic_trace_invalid, "'diagnostic_trace' must be a strict bool"),
        (entry.require_unsat_cert_invalid, "'require_unsat_cert' must be a strict bool"),
    )
    for is_invalid, msg in flag_checks:
        if is_invalid:
            errors.append(msg)

    prompt_style: str | None = (
        entry.prompt_style
        if entry.prompt_style is not None
        else (
            entry.manifest_prompt_style
            if entry.manifest_prompt_style is not None
            else "json_only"
        )
    )
    if prompt_style not in PROMPT_STYLE_SYSTEM_PROMPTS:
        errors.append(f"unknown prompt_style {prompt_style!r}")
        prompt_style = None

    if (
        entry.manifest_levels is not None
        and entry.level is not None
        and entry.level not in entry.manifest_levels
    ):
        errors.append(
            f"record level={entry.level} is not allowed by manifest levels={list(entry.manifest_levels)}"
        )
    if (
        entry.manifest_prompt_style is not None
        and entry.prompt_style is not None
        and entry.prompt_style != entry.manifest_prompt_style
    ):
        errors.append(
            f"record prompt_style={entry.prompt_style!r} disagrees with "
            f"manifest prompt_style={entry.manifest_prompt_style!r}"
        )
    if (
        entry.manifest_require_unsat_cert is not None
        and entry.require_unsat_cert_present
        and entry.require_unsat_cert != entry.manifest_require_unsat_cert
    ):
        errors.append(
            f"record require_unsat_cert={entry.require_unsat_cert!r} disagrees with "
            f"manifest require_unsat_cert={entry.manifest_require_unsat_cert!r}"
        )
    return prompt_style, errors


def _effective_require_unsat_cert(entry: _LoadedEntry) -> bool:
    if entry.require_unsat_cert_present:
        return entry.require_unsat_cert
    if entry.manifest_require_unsat_cert is not None:
        return entry.manifest_require_unsat_cert
    return entry.require_unsat_cert


def _verify_turn_shape_exact(
    turns: Any,
    expected_roles: tuple[str, ...],
) -> list[str]:
    """Verify exact turn count, keys, roles, and string content."""
    if not isinstance(turns, list):
        return ["prompt/messages must be a list of turn dicts"]
    if len(turns) != len(expected_roles):
        return [f"expected {len(expected_roles)} turns {list(expected_roles)}, got {len(turns)}"]
    errors: list[str] = []
    for idx, (turn, expected_role) in enumerate(zip(turns, expected_roles, strict=True)):
        if not isinstance(turn, dict):
            errors.append(f"turn {idx} must be a dict")
            continue
        if set(turn.keys()) != {"role", "content"}:
            errors.append(
                f"turn {idx} must have exact keys ['content', 'role'], got {sorted(str(k) for k in turn.keys())}"
            )
            continue
        if turn["role"] != expected_role:
            errors.append(f"turn {idx} role={turn['role']!r}, expected {expected_role!r}")
        if not isinstance(turn["content"], str):
            errors.append(f"turn {idx} content must be a string")
    return errors


def _build_macro_dag_header(
    *,
    prompt_style: str,
    require_unsat_cert: bool,
    diagnostic_trace: bool,
) -> str:
    """Build exact MacroDAG user prompt header matching verifiers.rlvr_reward."""
    from verifiers.rlvr_reward import _json_instruction_line

    unit_witness_header = (
        "Expected witness schema per unit "
        "(each unit witness MUST be a JSON object matching its schema, NOT a bare JSON list):\n"
    )
    if not require_unsat_cert and not diagnostic_trace:
        instr = _json_instruction_line('"sat" and "unit_witnesses"', prompt_style)
        return (
            "Solve the coupled multi-phase problem described below.\n"
            f"{instr}\n"
            "{\n"
            '  "sat": true or false,\n'
            '  "unit_witnesses": {"<unit_id>": <witness>, ...} if sat is true, else null\n'
            "}\n\n"
            + unit_witness_header
        )
    if not require_unsat_cert and diagnostic_trace:
        instr = _json_instruction_line(
            '"sat", "unit_witnesses", "bridge_values", and "unit_sat"',
            prompt_style,
        )
        return (
            "Solve the coupled multi-phase problem described below.\n"
            f"{instr}\n"
            "{\n"
            '  "sat": true or false,\n'
            '  "unit_witnesses": {"<unit_id>": <witness>, ...} if sat is true, else null,\n'
            '  "bridge_values": {"<from> -> <to>": <number>, ...},\n'
            '  "unit_sat": {"<unit_id>": true or false, ...}\n'
            "}\n\n"
            + unit_witness_header
        )
    if require_unsat_cert and not diagnostic_trace:
        instr = _json_instruction_line(
            '"sat", "unit_witnesses", "unsat_unit", and "unsat_certificate"',
            prompt_style,
        )
        return (
            "Solve the coupled multi-phase problem described below.\n"
            f"{instr}\n"
            "{\n"
            '  "sat": true or false,\n'
            '  "unit_witnesses": {"<unit_id>": <witness>, ...} '
            "(all units if sat is true; required upstream SAT units if sat is false, else null),\n"
            '  "unsat_unit": "<unit_id>" if sat is false, else null,\n'
            '  "unsat_certificate": <unsat_certificate_for_unsat_unit> if sat is false, else null\n'
            "}\n\n"
            + unit_witness_header
        )
    instr = _json_instruction_line(
        '"sat", "unit_witnesses", "unsat_unit", "unsat_certificate", '
        '"bridge_values", and "unit_sat"',
        prompt_style,
    )
    return (
        "Solve the coupled multi-phase problem described below.\n"
        f"{instr}\n"
        "{\n"
        '  "sat": true or false,\n'
        '  "unit_witnesses": {"<unit_id>": <witness>, ...} '
        "(all units if sat is true; required upstream SAT units if sat is false, else null),\n"
        '  "unsat_unit": "<unit_id>" if sat is false, else null,\n'
        '  "unsat_certificate": <unsat_certificate_for_unsat_unit> if sat is false, else null,\n'
        '  "bridge_values": {"<from> -> <to>": <number>, ...},\n'
        '  "unit_sat": {"<unit_id>": true or false, ...}\n'
        "}\n\n"
        + unit_witness_header
    )


_MACRO_UNIT_SCHEMA_LINE_RE = re.compile(r"- (\S+) \(([a-z0-9_]+)\): (.+)")
_MACRO_BRIDGE_LINE_RE = re.compile(r"- (\S+) -> (\S+): <numeric bridge value>")


def _parse_macro_unit_schema_section(
    block: str,
    *,
    section_name: str,
    alcuin_deadlock_cert: bool,
) -> tuple[list[tuple[str, str]], list[str]]:
    """Parse and strictly verify MacroDAG per-unit witness or unsat_certificate lines."""
    from theories.interlock import validate_unit_id
    from theories.interlock_registry import INTERLOCK_REGISTRY
    from verifiers.rlvr_reward import _WITNESS_SCHEMA_HINTS, unsat_cert_schema_hint

    if not block:
        return [], [f"sft_chat macro_dag {section_name} section is empty"]
    pairs: list[tuple[str, str]] = []
    seen_uids: set[str] = set()
    seen_instance_ids: dict[str, str] = {}
    instance_registry: dict[str, str] = {}
    errors: list[str] = []
    for line in block.split("\n"):
        match = _MACRO_UNIT_SCHEMA_LINE_RE.fullmatch(line)
        if match is None:
            errors.append(f"sft_chat macro_dag invalid {section_name} line: {line!r}")
            continue
        uid, theory, schema_text = match.groups()
        if uid in seen_uids:
            errors.append(f"sft_chat macro_dag duplicate unit {uid!r} in {section_name}")
            continue
        seen_uids.add(uid)
        try:
            parsed_uid = validate_unit_id(uid, instance_registry)
        except ValueError as exc:
            errors.append(f"sft_chat macro_dag invalid unit id {uid!r} in {section_name}: {exc}")
            continue
        norm_id = parsed_uid["id"].lstrip("0") or "0"
        if norm_id in seen_instance_ids:
            errors.append(
                f"sft_chat macro_dag duplicate instance id u{norm_id} "
                f"({seen_instance_ids[norm_id]!r} vs {uid!r}) in {section_name}"
            )
            continue
        seen_instance_ids[norm_id] = uid
        if theory not in _WITNESS_SCHEMA_HINTS:
            errors.append(f"sft_chat macro_dag unknown theory {theory!r} in {section_name}")
            continue
        bare_type = str(parsed_uid["bare_type"])
        expected_cls = INTERLOCK_REGISTRY[bare_type]["class"]
        if type(load_theory(theory)) is not expected_cls:
            errors.append(
                f"sft_chat macro_dag unit {uid!r} bare_type={bare_type!r} disagrees with "
                f"theory={theory!r} in {section_name}"
            )
            continue
        expected_text = (
            _WITNESS_SCHEMA_HINTS[theory]
            if section_name == "witness"
            else unsat_cert_schema_hint(theory, alcuin_deadlock_cert=alcuin_deadlock_cert)
        )
        if schema_text != expected_text:
            errors.append(
                f"sft_chat macro_dag {section_name} schema mismatch for {uid!r} ({theory})"
            )
            continue
        pairs.append((uid, theory))
    return pairs, errors


def _verify_sft_chat_bridge_block(
    bridge_block: str,
    witness_uid_set: set[str],
) -> list[str]:
    """Validate MacroDAG bridge_values lines against slugs, ports, units, sorting, edge rules, and acyclicity."""
    from theories.dimensions import DimensionMismatchError
    from theories.interlock import (
        MacroDAGValidationError,
        _parse_slug,
        validate_inline_edge_list,
    )
    from theories.macro_dag import _port_from_slug, _unit_id_from_slug

    if not bridge_block:
        return ["sft_chat macro_dag bridge_values section is empty"]
    if bridge_block == "- (none)":
        return []
    errors: list[str] = []
    seen_edges: set[tuple[str, str]] = set()
    edge_pairs: list[tuple[str, str]] = []
    unit_edges: list[tuple[str, str]] = []
    for idx, line in enumerate(bridge_block.split("\n")):
        match = _MACRO_BRIDGE_LINE_RE.fullmatch(line)
        if match is None:
            errors.append(f"sft_chat macro_dag invalid bridge_values line: {line!r}")
            continue
        src, dst = match.groups()
        try:
            _parse_slug(src, idx, "from")
            _parse_slug(dst, idx, "to")
        except MacroDAGValidationError as exc:
            errors.append(f"sft_chat macro_dag invalid bridge slug: {exc}")
            continue
        if _port_from_slug(src) is None or _port_from_slug(dst) is None:
            errors.append(
                f"sft_chat macro_dag bridge line must include both ports: {src} -> {dst}"
            )
            continue
        src_uid = _unit_id_from_slug(src)
        dst_uid = _unit_id_from_slug(dst)
        if src_uid not in witness_uid_set or dst_uid not in witness_uid_set:
            errors.append(
                f"sft_chat macro_dag bridge line references unknown unit(s): {src} -> {dst}"
            )
            continue
        if src_uid == dst_uid:
            errors.append(
                f"sft_chat macro_dag bridge line contains self-loop: {src} -> {dst}"
            )
            continue
        pair = (src, dst)
        if pair in seen_edges:
            errors.append(f"sft_chat macro_dag duplicate bridge line: {src} -> {dst}")
            continue
        seen_edges.add(pair)
        edge_pairs.append(pair)
        unit_edges.append((src_uid, dst_uid))
    if edge_pairs != sorted(edge_pairs):
        errors.append("sft_chat macro_dag bridge_values lines are not sorted")
    if edge_pairs:
        try:
            validate_inline_edge_list([{"from": s, "to": d} for s, d in edge_pairs])
        except (MacroDAGValidationError, DimensionMismatchError, ValueError) as exc:
            errors.append(f"sft_chat macro_dag invalid bridge edge list: {exc}")
        bridge_graph = nx.DiGraph()
        bridge_graph.add_edges_from(unit_edges)
        if not nx.is_directed_acyclic_graph(bridge_graph):
            errors.append("sft_chat macro_dag bridge_values graph contains a cycle")
    return errors


def _verify_sft_chat_macro_dag_tail(
    prefix: str,
    expected_header: str,
    *,
    req_cert: bool,
    diagnostic_trace: bool,
    alcuin_deadlock_cert: bool,
) -> list[str]:
    """Strictly validate every line between expected_header and Problem separator."""
    if not prefix.startswith(expected_header):
        return ["sft_chat macro_dag user instruction header mismatch"]
    rest = prefix[len(expected_header) :]
    unsat_marker = "\n\nExpected unsat_certificate schema per unit:\n"
    bridge_marker = "\n\nExpected bridge_values keys:\n"
    errors: list[str] = []
    if not req_cert and unsat_marker in rest:
        return ["sft_chat macro_dag unexpected unsat_certificate section"]
    if not diagnostic_trace and bridge_marker in rest:
        return ["sft_chat macro_dag unexpected bridge_values section"]

    unsat_block: str | None = None
    bridge_block: str | None = None
    if req_cert:
        if rest.count(unsat_marker) != 1:
            return ["sft_chat macro_dag missing or duplicate unsat_certificate section"]
        witness_block, after_unsat = rest.split(unsat_marker, 1)
        if diagnostic_trace:
            if after_unsat.count(bridge_marker) != 1:
                return ["sft_chat macro_dag missing or duplicate bridge_values section"]
            unsat_block, bridge_block = after_unsat.split(bridge_marker, 1)
        else:
            unsat_block = after_unsat
    elif diagnostic_trace:
        if rest.count(bridge_marker) != 1:
            return ["sft_chat macro_dag missing or duplicate bridge_values section"]
        witness_block, bridge_block = rest.split(bridge_marker, 1)
    else:
        witness_block = rest

    witness_pairs, witness_errors = _parse_macro_unit_schema_section(
        witness_block, section_name="witness", alcuin_deadlock_cert=alcuin_deadlock_cert
    )
    errors.extend(witness_errors)
    if unsat_block is not None:
        unsat_pairs, unsat_errors = _parse_macro_unit_schema_section(
            unsat_block,
            section_name="unsat_certificate",
            alcuin_deadlock_cert=alcuin_deadlock_cert,
        )
        errors.extend(unsat_errors)
        if not unsat_errors and not witness_errors and unsat_pairs != witness_pairs:
            errors.append("sft_chat macro_dag unsat_certificate unit list disagrees with witness list")
    if bridge_block is not None:
        errors.extend(
            _verify_sft_chat_bridge_block(bridge_block, {uid for uid, _ in witness_pairs})
        )
    return errors


def _verify_sft_chat_prompt_framing(
    entry: _LoadedEntry,
    prompt_style: str,
) -> list[str]:
    """Verify sft_chat turn shape, metadata, system prompt, and exact user instruction framing."""
    from theories.registry import THEORY_REGISTRY
    from verifiers.rlvr_reward import (
        _WITNESS_SCHEMA_HINTS,
        PROMPT_STYLE_SYSTEM_PROMPTS,
        EvalItem,
        build_receiver_prompt,
    )

    if entry.level_invalid or entry.level not in (0, 1, 2, 3):
        return [f"sft_chat has invalid or missing level {entry.level!r}"]

    turn_errors = _verify_turn_shape_exact(
        entry.prompt_turns, ("system", "user", "assistant")
    )
    if turn_errors:
        return turn_errors
    turns = cast(list[dict[str, str]], entry.prompt_turns)
    errors: list[str] = []
    if turns[0]["content"] != PROMPT_STYLE_SYSTEM_PROMPTS[prompt_style]:
        errors.append(f"sft_chat system prompt does not match prompt_style={prompt_style!r}")
    if not turns[2]["content"].strip():
        errors.append("sft_chat assistant content is empty")
    user_content = turns[1]["content"]
    if "\n\nProblem:\n" not in user_content:
        errors.append("sft_chat user content missing '\\n\\nProblem:\\n' separator")
        return errors
    prefix, body = user_content.split("\n\nProblem:\n", 1)
    if not body.strip():
        errors.append("sft_chat user content has empty problem body")

    req_cert = _effective_require_unsat_cert(entry)
    if entry.kind == "single_theory":
        if entry.bridge_mode is not None:
            errors.append(
                f"sft_chat single_theory must have bridge_mode=None, got {entry.bridge_mode!r}"
            )
            return errors
        if (
            not isinstance(entry.theory, str)
            or entry.theory not in THEORY_REGISTRY
            or entry.theory not in _WITNESS_SCHEMA_HINTS
        ):
            errors.append(f"sft_chat single_theory has unknown theory {entry.theory!r}")
            return errors
        stub = EvalItem(
            item_id=entry.record_id,
            kind="single_theory",
            theory=entry.theory,
            level=entry.level,
            prose="",
            spec={},
            expected_sat=bool(entry.sat),
        )
        try:
            expected_prefix = build_receiver_prompt(
                stub,
                diagnostic_trace=entry.diagnostic_trace,
                require_unsat_cert=req_cert,
                prompt_style=prompt_style,
                alcuin_deadlock_cert=entry.alcuin_deadlock_cert,
            )
        except Exception as exc:
            errors.append(f"failed to rebuild sft_chat framing: {exc}")
            return errors
        if prefix + "\n\nProblem:\n" != expected_prefix:
            errors.append("sft_chat single_theory user instruction prefix mismatch")
    elif entry.kind == "macro_dag":
        if entry.theory != "macro_dag":
            errors.append(
                f"sft_chat macro_dag requires theory='macro_dag', got {entry.theory!r}"
            )
            return errors
        if entry.bridge_mode not in ("explicit", "latent"):
            errors.append(
                f"sft_chat macro_dag requires bridge_mode in ('explicit', 'latent'), got {entry.bridge_mode!r}"
            )
            return errors
        expected_header = _build_macro_dag_header(
            prompt_style=prompt_style,
            require_unsat_cert=req_cert,
            diagnostic_trace=entry.diagnostic_trace,
        )
        errors.extend(
            _verify_sft_chat_macro_dag_tail(
                prefix,
                expected_header,
                req_cert=req_cert,
                diagnostic_trace=entry.diagnostic_trace,
                alcuin_deadlock_cert=entry.alcuin_deadlock_cert,
            )
        )
    else:
        errors.append(f"sft_chat has unsupported kind {entry.kind!r}")
    return errors


def _compare_deterministic_rendered_fields(
    entry: _LoadedEntry,
    expected_item: Any,
    expected_system: str,
    expected_user: str,
) -> list[str]:
    """Compare stored prompt, prose, and name/unit maps against freshly rendered values."""
    errors: list[str] = []
    if entry.record_format == "rlvr":
        turn_errors = _verify_turn_shape_exact(entry.prompt_turns, ("system", "user"))
        if turn_errors:
            return turn_errors
        turns = cast(list[dict[str, str]], entry.prompt_turns)
        if turns[0]["content"] != expected_system:
            errors.append("rlvr system prompt mismatch")
        if turns[1]["content"] != expected_user:
            errors.append("rlvr user prompt mismatch")
    elif entry.record_format == "raw":
        if entry.prose_text != expected_item.prose:
            errors.append("raw prose mismatch against deterministic re-render")
        if entry.raw_prompt_text is not None and entry.raw_prompt_text != expected_user:
            errors.append("raw prompt string mismatch against deterministic re-render")
    elif entry.record_format == "loose_spec":
        if entry.prose_text is not None and entry.prose_text != expected_item.prose:
            errors.append("loose_spec prose mismatch against deterministic re-render")

    if entry.name_map is not None and entry.name_map != expected_item.name_map:
        errors.append("name_map mismatch against deterministic re-render")
    if (
        entry.unit_name_maps is not None
        and entry.unit_name_maps != expected_item.unit_name_maps
    ):
        errors.append("unit_name_maps mismatch against deterministic re-render")
    if entry.unit_order is not None and entry.unit_order != expected_item.unit_order:
        errors.append("unit_order mismatch against deterministic re-render")
    if (
        entry.unit_theories is not None
        and entry.unit_theories != expected_item.unit_theories
    ):
        errors.append("unit_theories mismatch against deterministic re-render")
    return errors


def _verify_l3_prompt_framing(
    entry: _LoadedEntry,
    synth_record: dict[str, Any],
    *,
    prompt_style: str,
    require_unsat_cert: bool,
) -> list[str]:
    """Verify system prompt, instruction prefix, and MacroDAG unit metadata for L3 records."""
    from verifiers.rlvr_reward import (
        PROMPT_STYLE_SYSTEM_PROMPTS,
        _record_to_eval_item,
        build_receiver_prompt,
    )

    try:
        framing_item = _record_to_eval_item({**synth_record, "prose": ""}, need_prose=False)
        expected_system = PROMPT_STYLE_SYSTEM_PROMPTS[prompt_style]
        expected_prefix = build_receiver_prompt(
            framing_item,
            diagnostic_trace=entry.diagnostic_trace,
            require_unsat_cert=require_unsat_cert,
            prompt_style=prompt_style,
            alcuin_deadlock_cert=entry.alcuin_deadlock_cert,
        )
    except Exception as exc:
        return [f"prompt framing re-render failed: {exc}"]

    errors: list[str] = []
    if entry.record_format == "rlvr":
        turn_errors = _verify_turn_shape_exact(entry.prompt_turns, ("system", "user"))
        if turn_errors:
            return turn_errors
        turns = cast(list[dict[str, str]], entry.prompt_turns)
        if turns[0]["content"] != expected_system:
            errors.append("rlvr L3 system prompt mismatch")
        user_content = turns[1]["content"]
        if not user_content.startswith(expected_prefix):
            errors.append("rlvr L3 user instruction prefix mismatch")
        elif not user_content[len(expected_prefix) :].strip():
            errors.append("rlvr L3 user prompt has empty problem body")
    elif entry.record_format == "raw":
        if not isinstance(entry.prose_text, str) or not entry.prose_text.strip():
            errors.append("raw L3 prose is empty")
        elif (
            entry.raw_prompt_text is not None
            and entry.raw_prompt_text != expected_prefix + entry.prose_text
        ):
            errors.append("raw L3 prompt does not match expected prefix plus prose")

    if entry.unit_order is not None and entry.unit_order != framing_item.unit_order:
        errors.append("L3 unit_order mismatch against spec")
    if entry.unit_theories is not None and entry.unit_theories != framing_item.unit_theories:
        errors.append("L3 unit_theories mismatch against spec")
    return errors


def _build_synth_record(entry: _LoadedEntry) -> tuple[dict[str, Any] | None, list[str]]:
    """Build clean minimal record for prompt re-rendering without stored prose/maps."""
    if entry.spec is None:
        return None, ["missing spec for prompt verification"]
    is_macro = entry.kind == "macro_dag" or entry.spec.get("format") in (
        "macro_dag",
        "macro_dag_v1",
    )
    if is_macro:
        if entry.record_format in ("raw", "rlvr", "sft_chat"):
            if entry.kind != "macro_dag" or entry.theory != "macro_dag":
                return None, [
                    f"macro_dag {entry.record_format} record requires kind='macro_dag' and "
                    f"theory='macro_dag', got kind={entry.kind!r}, theory={entry.theory!r}"
                ]
            if entry.bridge_mode not in ("explicit", "latent"):
                return None, [
                    f"macro_dag {entry.record_format} record requires explicit bridge_mode "
                    f"in ('explicit', 'latent'), got {entry.bridge_mode!r}"
                ]
            bridge_mode = entry.bridge_mode
        else:
            bridge_mode = entry.bridge_mode if entry.bridge_mode is not None else "explicit"
            if bridge_mode not in ("explicit", "latent"):
                return None, [f"invalid macro_dag bridge_mode {bridge_mode!r}"]
    else:
        if entry.record_format in ("raw", "rlvr", "sft_chat") and entry.kind != "single_theory":
            return None, [
                f"non-macro_dag {entry.record_format} record requires kind='single_theory', "
                f"got {entry.kind!r}"
            ]
        if entry.bridge_mode is not None:
            return None, [f"single_theory record must have bridge_mode=None, got {entry.bridge_mode!r}"]
        bridge_mode = None

    synth: dict[str, Any] = {
        "item_id": entry.record_id,
        "kind": entry.kind,
        "theory": entry.theory,
        "level": entry.level,
        "theme": entry.theme,
        "spec": copy.deepcopy(entry.spec),
    }
    if is_macro:
        synth["bridge_mode"] = bridge_mode
    if entry.sat is not None:
        synth["sat"] = entry.sat
    return synth, []


def _check_enriched_raw_required_fields(entry: _LoadedEntry) -> list[str]:
    """Require prompt, prompt_style, and require_unsat_cert on enriched raw records."""
    if entry.record_format != "raw":
        return []
    requires_prompt = (
        entry.manifest_include_rlvr_fields is True or entry.oracle_response is not None
    )
    if not requires_prompt:
        return []
    errors: list[str] = []
    if not isinstance(entry.raw_prompt_text, str) or not entry.raw_prompt_text.strip():
        errors.append("enriched raw record requires non-empty string 'prompt'")
    if entry.prompt_style is None:
        errors.append("enriched raw record requires 'prompt_style'")
    if not entry.require_unsat_cert_present:
        errors.append("enriched raw record requires 'require_unsat_cert'")
    return errors


def _verify_deterministic_spec_prompt(entry: _LoadedEntry) -> tuple[str, list[str]]:
    """Verify prompt/prose integrity for one entry, returning (status, reasons)."""
    from verifiers.rlvr_reward import (
        PROMPT_STYLE_SYSTEM_PROMPTS,
        _record_to_eval_item,
        build_receiver_prompt,
    )

    if entry.record_format == "sft_chat":
        prompt_style, meta_errors = _validate_prompt_metadata_and_manifest(entry)
        if meta_errors or prompt_style is None:
            return "failed", meta_errors
        framing_errors = _verify_sft_chat_prompt_framing(entry, prompt_style)
        if framing_errors:
            return "failed", framing_errors
        return "skipped", []

    if (
        entry.record_format == "loose_spec"
        and not entry.level_invalid
        and not entry.metadata_consistency_errors
        and (entry.level is None or entry.level in (0, 1, 2, 3))
        and entry.prose_text is None
        and entry.raw_prompt_text is None
        and entry.prompt_turns is None
    ):
        return "skipped", []

    prompt_style, meta_errors = _validate_prompt_metadata_and_manifest(entry)
    meta_errors.extend(_check_enriched_raw_required_fields(entry))
    if meta_errors or prompt_style is None:
        return "failed", meta_errors

    if entry.record_format in ("raw", "rlvr"):
        if entry.level_invalid or entry.level not in (0, 1, 2, 3):
            return "failed", [f"invalid or missing level {entry.level!r} for prompt verification"]
    elif entry.level_invalid:
        return "failed", ["loose_spec 'level' must be an exact non-bool int in 0..3"]
    elif entry.level is None:
        return "skipped", []
    elif entry.level not in (0, 1, 2, 3):
        return "failed", [f"invalid level {entry.level!r} for prompt verification"]

    synth_record, synth_errors = _build_synth_record(entry)
    if synth_errors or synth_record is None:
        return "failed", synth_errors

    req_cert = _effective_require_unsat_cert(entry)
    if entry.level == 3:
        framing_errors = _verify_l3_prompt_framing(
            entry,
            synth_record,
            prompt_style=prompt_style,
            require_unsat_cert=req_cert,
        )
        if framing_errors:
            return "failed", framing_errors
        return "skipped", []

    try:
        expected_item = _record_to_eval_item(synth_record, need_prose=True)
        expected_system = PROMPT_STYLE_SYSTEM_PROMPTS[prompt_style]
        expected_user = build_receiver_prompt(
            expected_item,
            diagnostic_trace=entry.diagnostic_trace,
            require_unsat_cert=req_cert,
            prompt_style=prompt_style,
            alcuin_deadlock_cert=entry.alcuin_deadlock_cert,
        )
    except Exception as exc:
        return "failed", [f"prompt re-render failed: {exc}"]

    compare_errors = _compare_deterministic_rendered_fields(
        entry, expected_item, expected_system, expected_user
    )
    if compare_errors:
        return "failed", compare_errors
    return "verified", []


def _verify_oracles(
    entries: Sequence[_LoadedEntry],
    findings: list[dict[str, Any]],
    *,
    strict: bool = False,
) -> dict[str, Any]:
    """Verify every spec, deterministic prompt, and oracle_response across loaded entries."""
    from verifiers.rlvr_reward import score_completion

    specs_verified = 0
    specs_failed = 0
    oracles_verified = 0
    oracles_failed = 0
    oracles_skipped = 0
    prompts_verified = 0
    prompts_failed = 0
    prompts_skipped = 0
    unexpected_oracle_skips = 0

    for entry in entries:
        if entry.spec is not None:
            if _verify_single_spec_oracle(entry, entry.spec, findings):
                specs_verified += 1
            else:
                specs_failed += 1

        prompt_status, prompt_reasons = _verify_deterministic_spec_prompt(entry)
        if prompt_status == "verified":
            prompts_verified += 1
        elif prompt_status == "failed":
            prompts_failed += 1
            _add_finding(
                findings,
                "error" if strict else "warning",
                "prompt_integrity_mismatch",
                entry.source,
                (
                    f"Prompt integrity check failed for {entry.record_id!r}: "
                    f"{'; '.join(prompt_reasons)}"
                ),
                record_id=entry.record_id,
                reasons=prompt_reasons,
            )
        else:
            prompts_skipped += 1

        if entry.oracle_response is not None and entry.oracle_target is not None:
            try:
                reward_res = score_completion(
                    entry.oracle_target,
                    entry.oracle_response,
                    require_unsat_cert=_effective_require_unsat_cert(entry),
                    alcuin_deadlock_cert=entry.alcuin_deadlock_cert,
                )
                if reward_res.passed is True and reward_res.reward == 1.0:
                    oracles_verified += 1
                else:
                    oracles_failed += 1
                    _add_finding(
                        findings,
                        "error",
                        "oracle_verification_failed",
                        entry.source,
                        (
                            f"Oracle completion failed grading for {entry.record_id!r}: "
                            f"passed={reward_res.passed}, reward={reward_res.reward}, "
                            f"reason={reward_res.reason}"
                        ),
                        record_id=entry.record_id,
                        reason=reward_res.reason,
                        reward=reward_res.reward,
                    )
            except Exception as exc:
                oracles_failed += 1
                _add_finding(
                    findings,
                    "error",
                    "oracle_verification_failed",
                    entry.source,
                    f"Oracle scoring raised on {entry.record_id!r}: {exc}",
                    record_id=entry.record_id,
                )
        else:
            oracles_skipped += 1
            # SFT exports intentionally omit the metadata needed for scoring.
            if entry.record_format != "sft_chat":
                unexpected_oracle_skips += 1

    if unexpected_oracle_skips > 0:
        _add_finding(
            findings,
            "warning",
            "oracle_response_missing",
            "<dataset>",
            f"{unexpected_oracle_skips} record(s) lacked oracle_response and were skipped during oracle scoring.",
            oracles_skipped=unexpected_oracle_skips,
        )

    return {
        "specs_verified": specs_verified,
        "specs_failed": specs_failed,
        "oracles_verified": oracles_verified,
        "oracles_failed": oracles_failed,
        "oracles_skipped": oracles_skipped,
        "prompts_verified": prompts_verified,
        "prompts_failed": prompts_failed,
        "prompts_skipped": prompts_skipped,
        "passed": (
            specs_failed == 0
            and oracles_failed == 0
            and (not strict or prompts_failed == 0)
        ),
    }


def audit_dataset(
    inputs: Sequence[str | Path],
    *,
    verify_oracles: bool = False,
    strict: bool = False,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Audit training batch directories, shards, or loose spec/catalog files."""
    resolved_root = repo_root if repo_root is not None else _REPO_ROOT
    findings: list[dict[str, Any]] = []

    entries, integrity = _load_all_inputs(inputs, findings)
    dedup_index = DedupIndex.from_repo_held_out(resolved_root)
    leakage = _check_leakage(entries, dedup_index, findings)
    telemetry = _compute_telemetry(entries, findings)
    oracle_verification = (
        _verify_oracles(entries, findings, strict=strict) if verify_oracles else None
    )

    error_count = sum(1 for f in findings if f["severity"] == "error")
    warning_count = sum(1 for f in findings if f["severity"] == "warning")
    ok = error_count == 0 and (not strict or warning_count == 0)

    report: dict[str, Any] = {
        "ok": ok,
        "status": "PASS" if ok else "FAIL",
        "error_code": None if ok else "AUDIT_FAILED",
        "strict": strict,
        "verify_oracles": verify_oracles,
        "inputs": [str(item) for item in inputs],
        "integrity": integrity,
        "leakage": leakage,
        "telemetry": telemetry,
        "oracle_verification": oracle_verification,
        "findings": findings,
    }
    if not ok:
        report["retryable"] = False
        report["message"] = (
            f"Dataset audit failed with {error_count} error(s) and "
            f"{warning_count} warning(s)."
        )
        report["hint"] = (
            "Inspect 'findings' for leakage, hash mismatch, schema, Gate 4 "
            "cliff, or prompt-integrity details."
        )
    return report


def _format_slice_table(title: str, counts: dict[str, int]) -> list[str]:
    if not counts:
        return [f"### {title}", "", "_None_", ""]
    lines = [f"### {title}", "", "| Value | Count |", "|---|---:|"]
    for key, count in counts.items():
        lines.append(f"| `{key}` | {count} |")
    lines.append("")
    return lines


def render_markdown_audit(report: dict[str, Any]) -> str:
    """Render a pure-ASCII Markdown audit report from an audit_dataset() dict."""
    integrity = report["integrity"]
    leakage = report["leakage"]
    telemetry = report["telemetry"]
    oracle = report["oracle_verification"]
    findings = report["findings"]

    lines: list[str] = [
        f"# Dataset Audit Report ({report['status']})",
        "",
        f"- **Status:** `{report['status']}` (`ok={report['ok']}`, `strict={report['strict']}`, `verify_oracles={report['verify_oracles']}`)",
        f"- **Inputs:** {', '.join(f'`{p}`' for p in report['inputs']) if report['inputs'] else '_none_'}",
        f"- **Findings:** {len(findings)} total ({sum(1 for f in findings if f['severity'] == 'error')} error(s), {sum(1 for f in findings if f['severity'] == 'warning')} warning(s))",
        "",
        "## Integrity",
        "",
        f"- **Passed:** `{integrity['passed']}` (`ascii_ok={integrity['ascii_ok']}`)",
        f"- **Manifests checked:** {integrity['manifests_checked']} | **Shards checked:** {integrity['shards_checked']} | **Files checked:** {integrity['files_checked']} | **Records loaded:** {integrity['records_loaded']}",
        f"- **Detected formats:** `{_json_dumps_strict(integrity['detected_formats'])}`",
        "",
        "## Leakage & Deduplication",
        "",
        f"- **Passed:** `{leakage['passed']}` (held-out pool size: {leakage['held_out_indexed']})",
        f"- **Records checked:** {leakage['records_checked']} | **Held-out leaks:** {leakage['held_out_leaks']} | **Intra-dataset duplicates:** {leakage['intra_dataset_duplicates']} | **Hash mismatches:** {leakage['hash_mismatches']}",
        "",
        "## Telemetry",
        "",
        f"- **Records:** {telemetry['total_records']} (`sat={telemetry['sat_count']}`, `unsat={telemetry['unsat_count']}`, `sat_ratio={telemetry['sat_ratio']}`)",
        f"- **Slack distribution:** `{_json_dumps_strict(telemetry['slack_distribution'])}`",
        f"- **Deficit distribution:** `{_json_dumps_strict(telemetry['deficit_distribution'])}`",
        f"- **Cliff margins (SAT):** `{_json_dumps_strict(telemetry['cliff_margins']['sat_margin_stats'])}`",
        f"- **Cliff margins (UNSAT):** `{_json_dumps_strict(telemetry['cliff_margins']['unsat_margin_stats'])}` | **Violations:** {telemetry['cliff_margins']['violation_count']}",
        f"- **Prose length (chars):** `{_json_dumps_strict(telemetry['prose_length']['chars'])}`",
        f"- **Prose length (words):** `{_json_dumps_strict(telemetry['prose_length']['words'])}`",
        "",
    ]

    for dim_label, dim_key in (
        ("By Kind", "kind"),
        ("By Theory", "theory"),
        ("By Motif", "motif"),
        ("By Level", "level"),
        ("By Theme", "theme"),
        ("By Bridge Mode", "bridge_mode"),
    ):
        lines.extend(_format_slice_table(dim_label, telemetry["counts_by_slice"][dim_key]))

    if oracle is not None:
        lines.extend(
            [
                "## Oracle Verification",
                "",
                f"- **Passed:** `{oracle['passed']}`",
                f"- **Specs verified:** {oracle['specs_verified']} | **Specs failed:** {oracle['specs_failed']}",
                f"- **Oracles verified:** {oracle['oracles_verified']} | **Oracles failed:** {oracle['oracles_failed']} | **Oracles skipped:** {oracle['oracles_skipped']}",
                f"- **Prompts verified:** {oracle['prompts_verified']} | **Prompts failed:** {oracle['prompts_failed']} | **Prompts skipped:** {oracle['prompts_skipped']}",
                "",
            ]
        )

    lines.extend(["## Findings", ""])
    if not findings:
        lines.append("No findings.")
    else:
        lines.append("| Severity | Code | Source | Message |")
        lines.append("|---|---|---|---|")
        for finding in findings:
            msg = str(finding["message"]).replace("|", "\\|").replace("\n", " ")
            src = str(finding["source"]).replace("|", "\\|")
            lines.append(f"| `{finding['severity']}` | `{finding['code']}` | `{src}` | {msg} |")
    lines.append("")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for the dataset and catalog auditor."""
    parser = argparse.ArgumentParser(
        description=(
            "Audit training batch directories, shards, or loose spec/catalog files "
            "for integrity, held-out leakage, telemetry, Gate 4 cliffs, and oracle validity."
        )
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="Training batch dir(s) with manifest.json, loose .json/.jsonl files, or spec directories.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional path to write full pure-ASCII JSON audit report.",
    )
    parser.add_argument(
        "--markdown-output",
        default=None,
        help="Optional path to write Markdown audit report.",
    )
    parser.add_argument(
        "--verify-oracles",
        action="store_true",
        default=False,
        help=(
            "Re-verify every spec, deterministically verify L0-L2 prompts "
            "(and L3/sft_chat framing), and score every present oracle_response."
        ),
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        default=False,
        help=(
            "Treat warnings (unlisted shards, SAT/UNSAT imbalance, skipped oracles, "
            "prompt-integrity mismatches) as failures."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Print pure-ASCII JSON audit report to stdout.",
    )
    return parser


def _write_text_file(path_str: str, content: str) -> None:
    path = Path(path_str)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for cspgen audit-dataset."""
    args, _, code = parse_args_json_aware(
        build_parser(),
        list(argv) if argv is not None else None,
    )
    if args is None:
        return code
    report = audit_dataset(
        args.inputs,
        verify_oracles=args.verify_oracles,
        strict=args.strict,
    )

    if args.output:
        _write_text_file(args.output, _json_dumps_strict(report, indent=2) + "\n")
    if args.markdown_output:
        _write_text_file(args.markdown_output, render_markdown_audit(report))

    if args.json:
        print(_json_dumps_strict(report, indent=2))
    else:
        tel = report["telemetry"]
        leak = report["leakage"]
        errors = sum(1 for f in report["findings"] if f["severity"] == "error")
        warnings = sum(1 for f in report["findings"] if f["severity"] == "warning")
        print(
            f"[{report['status']}] records={tel['total_records']} "
            f"(sat={tel['sat_count']}, unsat={tel['unsat_count']}) "
            f"leaks={leak['held_out_leaks']} dups={leak['intra_dataset_duplicates']} "
            f"cliffs={tel['cliff_margins']['violation_count']} "
            f"errors={errors} warnings={warnings}"
        )
        for finding in report["findings"]:
            print(
                f"  - [{finding['severity']}] {finding['code']} "
                f"({finding['source']}): {finding['message']}"
            )

    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
