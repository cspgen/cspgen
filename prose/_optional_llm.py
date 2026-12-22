"""Lazy helpers for optional LLM dependencies (`pip install "cspgen[llm]"`)."""

from __future__ import annotations

from typing import Any

LLM_INSTALL_HINT = 'Install optional LLM dependencies with: pip install "cspgen[llm]"'


def load_dotenv_if_available(*args: Any, **kwargs: Any) -> bool:
    """Call python-dotenv's load_dotenv() if installed; return False otherwise."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return False
    return bool(load_dotenv(*args, **kwargs))


class _MissingBadRequestError(Exception):
    """Sentinel exception type when litellm is not installed."""


class LazyLiteLLM:
    """Lazy proxy for litellm that keeps offline imports free of litellm."""

    def __init__(self, context: str) -> None:
        self._context = context
        self._mod: Any = None

    def _load(self) -> Any:
        if self._mod is None:
            try:
                import litellm as _litellm
            except ImportError as exc:
                raise ImportError(
                    f"litellm is required for {self._context}. {LLM_INSTALL_HINT}"
                ) from exc
            self._mod = _litellm
        return self._mod

    def completion(self, *args: Any, **kwargs: Any) -> Any:
        return self._load().completion(*args, **kwargs)

    def completion_cost(self, *args: Any, **kwargs: Any) -> float:
        try:
            return float(self._load().completion_cost(*args, **kwargs) or 0.0)
        except ImportError:
            return 0.0

    @property
    def BadRequestError(self) -> type[Exception]:  # noqa: N802  # Mirrors litellm.BadRequestError
        if self._mod is not None:
            return self._mod.BadRequestError
        try:
            return self._load().BadRequestError
        except ImportError:
            return _MissingBadRequestError
