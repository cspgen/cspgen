"""
extract a structured puzzle spec from a prose narrative.

Inputs:  prose string produced by spec_to_prose.wrap(), theory name
Output:  a dict matching the theory's spec schema

Theory dispatch: theory.extractor_schema() provides the Pydantic model for
structured output; the extractor prompt lives at
prose/prompts/{theory_name}/extractor.txt.

Design decisions:
  response_format=<theory schema> (Pydantic model): for OpenAI-compatible providers
  this uses the structured outputs API, which enforces field names and types at token
  generation time -- not just JSON validity.

  Fallback chain: providers that ignore response_format (e.g. some Ollama builds)
  still return fenced JSON blocks. The fallback regex handles those cases so the
  same module works across providers without configuration.

  max_tokens=2048: extraction output is compact JSON (~300-400 tokens for n=8).
"""

import json
import os
import re
from typing import Any

from prose._optional_llm import LazyLiteLLM
from prose.llm_endpoint import endpoint_kwargs
from theories.base import load_theory

litellm: Any = LazyLiteLLM("prose extraction")


class TokenBudgetExhaustedError(RuntimeError):
    pass


_SYSTEM = (
    "You are a constraint extractor. Given a puzzle description, "
    "identify all constraints and output ONLY a valid JSON spec. No explanation."
)

_PROMPTS_DIR = os.path.join(os.path.dirname(__file__), "prompts")


def _load_prompt_template(theory_name: str) -> str:
    path = os.path.join(_PROMPTS_DIR, theory_name, "extractor.txt")
    with open(path, encoding="utf-8") as f:
        return f.read()


def _parse(raw: str) -> dict:
    """
    Parse a JSON object from raw LLM output using multi-stage fallback heuristics.
    Guarantees the returned value is a dict.
    """
    # 1. Direct JSON parse
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            return data
    except (json.JSONDecodeError, ValueError):
        pass

    # 2. Markdown fenced code blocks (last to first)
    for pattern in (r"```json\s*(.*?)```", r"```\w*\s*(.*?)```"):
        blocks = re.findall(pattern, raw, re.DOTALL)
        for block in reversed(blocks):
            try:
                data = json.loads(block.strip())
                if isinstance(data, dict):
                    return data
            except (json.JSONDecodeError, ValueError):
                continue

    # 3. Outer brace candidate search
    matches = list(re.finditer(r"\{", raw))
    for m in reversed(matches):
        candidate = raw[m.start():]
        try:
            closing_idx = candidate.rindex("}")
            data = json.loads(candidate[:closing_idx + 1])
            if isinstance(data, dict):
                return data
        except (ValueError, json.JSONDecodeError):
            continue

    raise ValueError("No valid JSON object found in extractor response")


def extract(
    prose: str,
    model: str,
    theory_name: str = "pair_exclusion",
    max_tokens: int = 4096,
) -> dict:
    """
    Extract a puzzle spec dict from a prose narrative.

    theory_name selects the theory-specific Pydantic schema (via theory.extractor_schema())
    and the extractor prompt (prose/prompts/{theory_name}/extractor.txt).
    Defaults to "pair_exclusion" for backward compatibility with callers that predate
    multi-theory support.

    Uses .replace() not .format() because extractor.txt contains bare { } in the
    JSON schema example -- str.format() would KeyError on those characters.

    At L3 the prose may use thematic names. The returned dict will contain whatever
    names the model read from the prose. equivalence_gate.check() handles mismatches
    via the theory's equivalence_check() / diagnose() methods.
    """
    theory = load_theory(theory_name)
    schema = theory.extractor_schema()

    template = _load_prompt_template(theory_name)
    user_message = template.replace("{prose}", prose)

    def _call(use_schema: bool) -> str:
        kw = {}
        if use_schema:
            kw["response_format"] = schema
        resp = litellm.completion(
            model=model,
            temperature=0.0,
            max_tokens=max_tokens,
            messages=[
                {"role": "system", "content": _SYSTEM},
                {"role": "user", "content": user_message},
            ],
            num_retries=3,
            **kw,
            **endpoint_kwargs(),
        )
        finish = getattr(resp.choices[0], "finish_reason", None) or ""
        if finish in ("length", "max_tokens", "MAX_TOKENS"):
            raise TokenBudgetExhaustedError(
                f"extract: finish_reason={finish!r} - token budget exhausted; "
                f"increase max_tokens or reduce input prose length"
            )
        return resp.choices[0].message.content or ""

    try:
        text = _call(use_schema=True)
    except litellm.BadRequestError:
        # OpenAI strict mode rejects dict[str, str] fields in the schema.
        text = _call(use_schema=False)
    if not text:
        raise ValueError("extract: model returned empty content")

    result = _parse(text)

    # Structured output mode can suppress positional inference (e.g. models return {}
    # for dict fields rather than inferring locations). If the active theory requires
    # start/goal and both are empty, retry without response_format so inference takes effect.
    if {"start", "goal"}.issubset(theory.required_fields()):
        if not result.get("start") and not result.get("goal"):
            # The first result is valid, so a failed retry must not discard it.
            # Only the retry's own parse and budget failures are caught here.
            try:
                text2 = _call(use_schema=False)
                result2 = _parse(text2) if text2 else {}
            except (ValueError, TokenBudgetExhaustedError):
                result2 = {}
            if result2.get("start") or result2.get("goal"):
                return result2

    return result
