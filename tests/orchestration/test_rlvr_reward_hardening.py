"""Regression tests for hardened RLVR JSON parsing and contradiction checks."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest

import verifiers.rlvr_reward as rlvr_reward_mod
from scripts.eval.run_receiver_pilot import load_canonical_suite, load_eval_item
from verifiers.rlvr_reward import EvalItem, build_oracle_response, score_completion

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MACRO_DAG_DIR = _REPO_ROOT / "generated" / "macro_dag"


@pytest.fixture(scope="module")
def single_sat_item() -> EvalItem:
    suite = load_canonical_suite(level=0, include_macro_dag=False, per_theory_pairs=1)
    return next(it for it in suite if it.theory == "step_precedence" and it.expected_sat)


@pytest.fixture(scope="module")
def single_unsat_item() -> EvalItem:
    suite = load_canonical_suite(level=0, include_macro_dag=False, per_theory_pairs=1)
    return next(
        it for it in suite if it.theory == "step_precedence" and not it.expected_sat
    )


@pytest.fixture(scope="module")
def macro_sat_item() -> EvalItem:
    return load_eval_item(_MACRO_DAG_DIR / "fan_in_t11_t21_t22a_sat.json", level=0)


@pytest.fixture(scope="module")
def macro_unsat_item() -> EvalItem:
    return load_eval_item(_MACRO_DAG_DIR / "fan_in_t11_t21_t22a_unsat.json", level=0)


def _nested_object(depth: int) -> str:
    return '{"a":' * depth + "1" + "}" * depth


def _nested_array(depth: int) -> str:
    return "[" * depth + "1" + "]" * depth


@pytest.mark.parametrize(
    ("payload", "allowed_reasons"),
    [
        # CPython 3.12 decodes depth 1500 without RecursionError (yields
        # invalid_sat_flag); earlier CPython versions raise RecursionError.
        (_nested_object(1500), ("parse_error", "invalid_sat_flag")),
        (_nested_object(10_000), ("parse_error",)),
        (_nested_array(10_000), ("parse_error",)),
        ("Thinking... " + _nested_object(10_000), ("parse_error",)),
        ("```json\n" + _nested_object(10_000) + "\n```", ("parse_error",)),
    ],
    ids=[
        "obj_1500",
        "obj_10000",
        "arr_10000",
        "prefixed_obj_10000",
        "fenced_obj_10000",
    ],
)
@pytest.mark.parametrize("item_fixture", ["single_sat_item", "macro_sat_item"])
@pytest.mark.parametrize("shaped", [False, True])
def test_recursion_error_returns_parse_error_fast(
    request: pytest.FixtureRequest,
    item_fixture: str,
    payload: str,
    allowed_reasons: tuple[str, ...],
    shaped: bool,
) -> None:
    item: EvalItem = request.getfixturevalue(item_fixture)
    start = time.monotonic()
    res = score_completion(
        item,
        payload,
        require_unsat_cert=False,
        shaped=shaped,
    )
    elapsed = time.monotonic() - start
    assert elapsed < 2.0, f"deeply nested parse took {elapsed:.3f}s"
    assert res.passed is False
    assert res.reward == 0.0
    assert res.reason in allowed_reasons


@pytest.mark.parametrize("require_unsat_cert", [False, True])
@pytest.mark.parametrize("shaped", [False, True])
def test_single_theory_sat_rejects_non_null_unsat_certificate(
    single_sat_item: EvalItem,
    require_unsat_cert: bool,
    shaped: bool,
) -> None:
    payload: dict[str, Any] = json.loads(
        build_oracle_response(single_sat_item, require_unsat_cert=require_unsat_cert)
    )
    payload["unsat_certificate"] = {"kind": "bogus"}
    res = score_completion(
        single_sat_item,
        json.dumps(payload),
        require_unsat_cert=require_unsat_cert,
        shaped=shaped,
    )
    assert res.passed is False
    assert res.reason == "unexpected_unsat_certificate"
    if shaped:
        assert res.reward <= 0.30
    else:
        assert res.reward == 0.0


@pytest.mark.parametrize("require_unsat_cert", [False, True])
@pytest.mark.parametrize("shaped", [False, True])
def test_single_theory_unsat_rejects_non_null_witness(
    single_unsat_item: EvalItem,
    require_unsat_cert: bool,
    shaped: bool,
) -> None:
    payload: dict[str, Any] = json.loads(
        build_oracle_response(single_unsat_item, require_unsat_cert=require_unsat_cert)
    )
    payload["witness"] = {"order": ["t1"]}
    res = score_completion(
        single_unsat_item,
        json.dumps(payload),
        require_unsat_cert=require_unsat_cert,
        shaped=shaped,
    )
    assert res.passed is False
    assert res.reason == "unexpected_witness"
    if shaped:
        assert res.reward <= 0.30
    else:
        assert res.reward == 0.0


@pytest.mark.parametrize(
    ("field_name", "field_value", "expected_reason"),
    [
        ("unsat_unit", "u1", "unexpected_unsat_unit"),
        ("unsat_certificate", {"kind": "bogus"}, "unexpected_unsat_certificate"),
    ],
)
@pytest.mark.parametrize("shaped", [False, True])
def test_macro_dag_sat_rejects_contradictory_unsat_fields(
    macro_sat_item: EvalItem,
    field_name: str,
    field_value: Any,
    expected_reason: str,
    shaped: bool,
) -> None:
    payload: dict[str, Any] = json.loads(
        build_oracle_response(macro_sat_item, require_unsat_cert=True)
    )
    payload[field_name] = field_value
    res = score_completion(
        macro_sat_item,
        json.dumps(payload),
        require_unsat_cert=True,
        shaped=shaped,
    )
    assert res.passed is False
    assert res.reason == expected_reason
    assert res.unit_pass_fraction == 0.0
    if shaped:
        assert res.reward <= 0.30
    else:
        assert res.reward == 0.0


@pytest.mark.parametrize("shaped", [False, True])
def test_macro_dag_unsat_without_cert_rejects_non_null_unit_witnesses(
    macro_unsat_item: EvalItem,
    shaped: bool,
) -> None:
    payload = {"sat": False, "unit_witnesses": {"u1": {"order": []}}}
    res = score_completion(
        macro_unsat_item,
        json.dumps(payload),
        require_unsat_cert=False,
        shaped=shaped,
    )
    assert res.passed is False
    assert res.reason == "unexpected_unit_witnesses"
    assert res.unit_pass_fraction == 0.0
    if shaped:
        assert res.reward <= 0.30
    else:
        assert res.reward == 0.0


def test_valid_oracles_with_explicit_null_contradictory_fields_pass(
    single_sat_item: EvalItem,
    single_unsat_item: EvalItem,
    macro_sat_item: EvalItem,
    macro_unsat_item: EvalItem,
) -> None:
    sat_payload = json.loads(
        build_oracle_response(single_sat_item, require_unsat_cert=False)
    )
    sat_payload["unsat_certificate"] = None
    assert (
        score_completion(
            single_sat_item, json.dumps(sat_payload), require_unsat_cert=False
        ).reward
        == 1.0
    )

    unsat_payload = json.loads(
        build_oracle_response(single_unsat_item, require_unsat_cert=True)
    )
    unsat_payload["witness"] = None
    assert (
        score_completion(
            single_unsat_item, json.dumps(unsat_payload), require_unsat_cert=True
        ).reward
        == 1.0
    )

    macro_sat_payload = json.loads(
        build_oracle_response(macro_sat_item, require_unsat_cert=True)
    )
    macro_sat_payload["unsat_unit"] = None
    macro_sat_payload["unsat_certificate"] = None
    assert (
        score_completion(
            macro_sat_item, json.dumps(macro_sat_payload), require_unsat_cert=True
        ).reward
        == 1.0
    )

    macro_unsat_payload = {"sat": False, "unit_witnesses": None}
    assert (
        score_completion(
            macro_unsat_item,
            json.dumps(macro_unsat_payload),
            require_unsat_cert=False,
        ).reward
        == 1.0
    )


def test_multi_fence_and_trailing_text_hardening(single_sat_item: EvalItem) -> None:
    oracle = build_oracle_response(single_sat_item, require_unsat_cert=False)

    # Valid json fence followed by malformed json fence -> parse_error
    bad_second_json = f"```json\n{oracle}\n```\n```json\n{{bad}}\n```"
    res = score_completion(single_sat_item, bad_second_json, require_unsat_cert=False)
    assert res.reward == 0.0 and res.reason == "parse_error"

    # Valid json fence followed by generic fence contradicting verdict -> sat_mismatch
    generic_unsat = f'```json\n{oracle}\n```\n```\n{{"sat": false}}\n```'
    res = score_completion(single_sat_item, generic_unsat, require_unsat_cert=False)
    assert res.reward == 0.0 and res.reason == "sat_mismatch"

    # Valid json fence followed by malformed generic fence -> parse_error
    generic_bad = f"```json\n{oracle}\n```\n```\n{{bad}}\n```"
    res = score_completion(single_sat_item, generic_bad, require_unsat_cert=False)
    assert res.reward == 0.0 and res.reason == "parse_error"

    # Valid json fence followed by trailing prose -> parse_error
    trailing_prose = f"```json\n{oracle}\n```\nActually never mind."
    res = score_completion(single_sat_item, trailing_prose, require_unsat_cert=False)
    assert res.reward == 0.0 and res.reason == "parse_error"

    # Valid json fence followed by unclosed fence -> parse_error
    trailing_unclosed = f"```json\n{oracle}\n```\n```json\n{{bad}}"
    res = score_completion(single_sat_item, trailing_unclosed, require_unsat_cert=False)
    assert res.reward == 0.0 and res.reason == "parse_error"

    # Single unclosed fence -> parse_error
    single_unclosed = f"```json\n{oracle}"
    res = score_completion(single_sat_item, single_unclosed, require_unsat_cert=False)
    assert res.reward == 0.0 and res.reason == "parse_error"

    # Final fence containing non-dict JSON -> parse_error
    non_dict_fence = f"```json\n{oracle}\n```\n```json\n[1, 2]\n```"
    res = score_completion(single_sat_item, non_dict_fence, require_unsat_cert=False)
    assert res.reward == 0.0 and res.reason == "parse_error"

    # Valid draft fence followed by valid final fence with trailing whitespace -> 1.0
    valid_two_fences = f'Draft:\n```json\n{{"sat": false}}\n```\nFinal:\n```json\n{oracle}\n```\n  \t'
    assert (
        score_completion(single_sat_item, valid_two_fences, require_unsat_cert=False).reward
        == 1.0
    )

    # Unfenced trailing text -> parse_error
    unfenced_trailing = f"I reject this: {oracle} -- actually it is UNSAT!"
    res = score_completion(single_sat_item, unfenced_trailing, require_unsat_cert=False)
    assert res.reward == 0.0 and res.reason == "parse_error"

    # Unfenced stray trailing closing brace -> parse_error
    stray_brace = f"Result: {oracle} }}"
    res = score_completion(single_sat_item, stray_brace, require_unsat_cert=False)
    assert res.reward == 0.0 and res.reason == "parse_error"

    # Unfenced valid oracle followed by malformed object -> parse_error
    trailing_bad_obj = f"{oracle} {{bad}}"
    res = score_completion(single_sat_item, trailing_bad_obj, require_unsat_cert=False)
    assert res.reward == 0.0 and res.reason == "parse_error"

    # Unclosed outer JSON object smuggling -> parse_error
    smuggled = '{"sat": false, "x": ' + oracle
    res = score_completion(single_sat_item, smuggled, require_unsat_cert=False)
    assert res.reward == 0.0 and res.reason == "parse_error"

    # Unclosed outer JSON object with escaped quote in key -> parse_error
    escaped_key_smuggled = '{"sat": false, "a\\"b": ' + oracle
    res = score_completion(
        single_sat_item, escaped_key_smuggled, require_unsat_cert=False
    )
    assert res.reward == 0.0 and res.reason == "parse_error"

    # Direct non-dict valid JSON values -> parse_error
    for non_obj in ("[1, 2]", '"foo"'):
        res = score_completion(single_sat_item, non_obj, require_unsat_cert=False)
        assert res.reward == 0.0 and res.reason == "parse_error"


def test_strict_json_rejects_duplicate_keys_and_non_standard_constants(
    single_sat_item: EvalItem,
) -> None:
    oracle_dict: dict[str, Any] = json.loads(
        build_oracle_response(single_sat_item, require_unsat_cert=False)
    )
    witness_json = json.dumps(oracle_dict["witness"])
    order_json = json.dumps(oracle_dict["witness"]["order"])

    dup_top = f'{{"sat": false, "sat": true, "witness": {witness_json}}}'
    res = score_completion(single_sat_item, dup_top, require_unsat_cert=False)
    assert res.reward == 0.0 and res.reason == "parse_error"

    dup_nested = f'{{"sat": true, "witness": {{"order": [], "order": {order_json}}}}}'
    res = score_completion(single_sat_item, dup_nested, require_unsat_cert=False)
    assert res.reward == 0.0 and res.reason == "parse_error"

    for constant in ("NaN", "Infinity", "-Infinity"):
        unfenced = f'{{"sat": true, "witness": {witness_json}, "extra": {constant}}}'
        res_u = score_completion(single_sat_item, unfenced, require_unsat_cert=False)
        assert res_u.reward == 0.0 and res_u.reason == "parse_error"

        fenced = f"```json\n{unfenced}\n```"
        res_f = score_completion(single_sat_item, fenced, require_unsat_cert=False)
        assert res_f.reward == 0.0 and res_f.reason == "parse_error"

    unicode_dup = f'{{"s\\u0061t": false, "sat": true, "witness": {witness_json}}}'
    res_uni = score_completion(single_sat_item, unicode_dup, require_unsat_cert=False)
    assert res_uni.reward == 0.0 and res_uni.reason == "parse_error"


@pytest.mark.parametrize(
    "payload",
    [
        "```" + "a" * 20_000,
        "```json" + " " * 20_000,
        "```a" * 5_000 + "```" + "b" * 10_000,
    ],
    ids=["unclosed_tag_20k", "unclosed_spaces_20k", "many_short_fences"],
)
def test_unclosed_fence_redos_is_linear(
    single_sat_item: EvalItem,
    payload: str,
) -> None:
    start = time.monotonic()
    res = score_completion(single_sat_item, payload, require_unsat_cert=False)
    elapsed = time.monotonic() - start
    assert elapsed < 0.5, f"fence scan took {elapsed:.3f}s"
    assert res.passed is False
    assert res.reward == 0.0
    assert res.reason == "parse_error"


def test_stage3_smuggling_and_prefix_boundaries(single_sat_item: EvalItem) -> None:
    oracle = build_oracle_response(single_sat_item, require_unsat_cert=False)

    smuggling_cases = [
        '[{"sat": false}, ' + oracle,
        '{"sat": false, "items": [' + oracle,
        '{"sat": false, "note": "' + oracle,
        '{"sat": false} ' + oracle,
        oracle + " " + oracle,
        '{"sat": false}, ' + oracle,
        "{" * 20_000 + "}",
    ]
    for case in smuggling_cases:
        res = score_completion(single_sat_item, case, require_unsat_cert=False)
        assert res.passed is False
        assert res.reward == 0.0
        assert res.reason == "parse_error"

    unbalanced_big = ('{"k": [' * 100) + ("1," * 25_000) + "}"
    start = time.monotonic()
    res_big = score_completion(single_sat_item, unbalanced_big, require_unsat_cert=False)
    elapsed = time.monotonic() - start
    assert elapsed < 0.5, f"stage 3 backward scan took {elapsed:.3f}s"
    assert res_big.passed is False
    assert res_big.reward == 0.0
    assert res_big.reason == "parse_error"

    legitimate_prefixes = [
        'Answer "result": ' + oracle,
        "Therefore, " + oracle,
        'First I considered {"sat": false}. Final answer: ' + oracle,
    ]
    for case in legitimate_prefixes:
        res = score_completion(single_sat_item, case, require_unsat_cert=False)
        assert res.passed is True
        assert res.reward == 1.0


@pytest.mark.parametrize("falsy_value", ["", False, 0, [], {}])
def test_falsy_non_null_contradictory_fields_rejected(
    single_sat_item: EvalItem,
    single_unsat_item: EvalItem,
    macro_sat_item: EvalItem,
    macro_unsat_item: EvalItem,
    falsy_value: Any,
) -> None:
    sat_payload: dict[str, Any] = json.loads(
        build_oracle_response(single_sat_item, require_unsat_cert=False)
    )
    sat_payload["unsat_certificate"] = falsy_value
    res_sat = score_completion(
        single_sat_item, json.dumps(sat_payload), require_unsat_cert=False
    )
    assert res_sat.passed is False and res_sat.reason == "unexpected_unsat_certificate"

    unsat_payload: dict[str, Any] = {"sat": False, "witness": falsy_value}
    res_unsat = score_completion(
        single_unsat_item, json.dumps(unsat_payload), require_unsat_cert=False
    )
    assert res_unsat.passed is False and res_unsat.reason == "unexpected_witness"

    unsat_cert_payload: dict[str, Any] = {
        "sat": False,
        "witness": None,
        "unsat_certificate": falsy_value,
    }
    res_unsat_cert = score_completion(
        single_unsat_item, json.dumps(unsat_cert_payload), require_unsat_cert=False
    )
    assert (
        res_unsat_cert.passed is False
        and res_unsat_cert.reason == "unexpected_unsat_certificate"
    )

    macro_sat_base: dict[str, Any] = json.loads(
        build_oracle_response(macro_sat_item, require_unsat_cert=True)
    )
    for field_name, expected_reason in (
        ("unsat_unit", "unexpected_unsat_unit"),
        ("unsat_certificate", "unexpected_unsat_certificate"),
    ):
        payload = dict(macro_sat_base)
        payload[field_name] = falsy_value
        res_ms = score_completion(
            macro_sat_item, json.dumps(payload), require_unsat_cert=True
        )
        assert res_ms.passed is False and res_ms.reason == expected_reason

    for field_name, expected_reason in (
        ("unit_witnesses", "unexpected_unit_witnesses"),
        ("unsat_unit", "unexpected_unsat_unit"),
        ("unsat_certificate", "unexpected_unsat_certificate"),
    ):
        mu_payload: dict[str, Any] = {"sat": False, field_name: falsy_value}
        res_mu = score_completion(
            macro_unsat_item, json.dumps(mu_payload), require_unsat_cert=False
        )
        assert res_mu.passed is False and res_mu.reason == expected_reason


@pytest.mark.parametrize("shaped", [False, True])
def test_unsat_without_cert_rejects_unsat_fields_and_allows_null(
    single_unsat_item: EvalItem,
    macro_unsat_item: EvalItem,
    shaped: bool,
) -> None:
    single_bad = {"sat": False, "witness": None, "unsat_certificate": {"kind": "x"}}
    res_sb = score_completion(
        single_unsat_item,
        json.dumps(single_bad),
        require_unsat_cert=False,
        shaped=shaped,
    )
    assert res_sb.passed is False
    assert res_sb.reason == "unexpected_unsat_certificate"
    assert res_sb.reward <= (0.30 if shaped else 0.0)

    single_null = {"sat": False, "witness": None, "unsat_certificate": None}
    assert (
        score_completion(
            single_unsat_item,
            json.dumps(single_null),
            require_unsat_cert=False,
            shaped=shaped,
        ).reward
        == 1.0
    )

    for field_name, field_value, expected_reason in (
        ("unsat_unit", "u1", "unexpected_unsat_unit"),
        ("unsat_certificate", {"kind": "x"}, "unexpected_unsat_certificate"),
    ):
        macro_bad = {"sat": False, "unit_witnesses": None, field_name: field_value}
        res_mb = score_completion(
            macro_unsat_item,
            json.dumps(macro_bad),
            require_unsat_cert=False,
            shaped=shaped,
        )
        assert res_mb.passed is False
        assert res_mb.reason == expected_reason
        assert res_mb.unit_pass_fraction == 0.0
        assert res_mb.reward <= (0.30 if shaped else 0.0)

    macro_null = {
        "sat": False,
        "unit_witnesses": None,
        "unsat_unit": None,
        "unsat_certificate": None,
    }
    assert (
        score_completion(
            macro_unsat_item,
            json.dumps(macro_null),
            require_unsat_cert=False,
            shaped=shaped,
        ).reward
        == 1.0
    )


@pytest.mark.parametrize("item_fixture", ["single_sat_item", "macro_sat_item"])
def test_score_completion_parses_only_once(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    item_fixture: str,
) -> None:
    item: EvalItem = request.getfixturevalue(item_fixture)
    oracle = build_oracle_response(item, require_unsat_cert=True)
    calls = 0
    real_parse = rlvr_reward_mod._parse_json_object

    def _counting_parse(raw: str) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return real_parse(raw)

    monkeypatch.setattr(rlvr_reward_mod, "_parse_json_object", _counting_parse)

    res_ok = score_completion(item, oracle, require_unsat_cert=True)
    assert res_ok.passed is True and res_ok.reward == 1.0
    assert calls == 1

    calls = 0
    res_bad = score_completion(item, "{bad json", require_unsat_cert=True)
    assert res_bad.passed is False and res_bad.reason == "parse_error"
    assert calls == 1


@pytest.mark.parametrize(
    "raw_payload",
    [
        # Stray trailing '}' with and without reasoning prefix
        'Result: {"sat": true, "witness": {"a": 1}} }',
        '{"sat": true, "witness": {"a": 1}}}',
        '{"a": "}"} }',
        'Note {foo: {"sat": true, "witness": {"a": 1}} }',
        # Non-standard JSON constants across Stage 1 (direct), Stage 2 (fenced), Stage 3 (prefixed)
        '{"sat": true, "x": NaN}',
        '{"sat": true, "x": Infinity}',
        '{"sat": true, "x": -Infinity}',
        '```json\n{"sat": true, "x": NaN}\n```',
        '```json\n{"sat": true, "x": Infinity}\n```',
        '```json\n{"sat": true, "x": -Infinity}\n```',
        'Result: {"sat": true, "x": NaN}',
        'Result: {"sat": true, "x": Infinity}',
        'Result: {"sat": true, "x": -Infinity}',
        # Duplicate JSON keys across Stage 1 (direct), Stage 2 (fenced), Stage 3 (prefixed)
        '{"sat": false, "sat": true}',
        '{"sat": true, "witness": {"order": [], "order": ["A"]}}',
        '```json\n{"sat": false, "sat": true}\n```',
        'Result: {"sat": false, "sat": true}',
        'Result: {"sat": true, "witness": {"order": [], "order": ["A"]}}',
    ],
    ids=[
        "prefixed_stray_brace",
        "direct_stray_brace",
        "quoted_brace_then_stray_brace",
        "prefix_open_brace_and_stray_brace",
        "direct_nan",
        "direct_infinity",
        "direct_neg_infinity",
        "fenced_nan",
        "fenced_infinity",
        "fenced_neg_infinity",
        "stage3_nan",
        "stage3_infinity",
        "stage3_neg_infinity",
        "direct_dup_top_key",
        "direct_dup_nested_key",
        "fenced_dup_top_key",
        "stage3_dup_top_key",
        "stage3_dup_nested_key",
    ],
)
def test_parse_json_object_rejects_stray_brace_constants_and_duplicate_keys(
    raw_payload: str,
) -> None:
    with pytest.raises(ValueError):
        rlvr_reward_mod._parse_json_object(raw_payload)


