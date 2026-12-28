"""
Structural state validity and operational semantics checks for temporal_clause_logic.

temporal_clause_logic has no positional state (no start/goal assignment).
A spec encodes a bounded temporal 2-SAT formula; there is no runtime state to validate.
valid_state exists to satisfy the TheoryBase interface and always returns True.
validate_semantics validates optional spec['semantics'] against canonical T3.2 rules.
"""

from __future__ import annotations

MAX_HORIZON: int = 256

_SEMANTICS_KEYS = frozenset({
    "horizon_steps_inclusive",
    "stepless_quantification",
    "implication_direction",
})


def validate_semantics(spec: dict) -> None:
    """Validate optional spec['semantics'] against canonical temporal_clause_logic rules."""
    if not isinstance(spec, dict):
        raise ValueError(f"spec must be a dict, got {type(spec).__name__}")
    if "semantics" not in spec:
        return
    semantics = spec["semantics"]
    if not isinstance(semantics, dict):
        raise ValueError(
            f"spec['semantics'] must be a dict, got {type(semantics).__name__}"
        )
    unknown = set(semantics.keys()) - _SEMANTICS_KEYS
    if unknown:
        raise ValueError(
            f"spec['semantics'] has unknown key(s): {sorted(unknown, key=str)}"
        )
    if "horizon_steps_inclusive" in semantics:
        if semantics["horizon_steps_inclusive"] is not True:
            raise ValueError(
                "spec['semantics']['horizon_steps_inclusive'] must be True "
                f"(unsupported semantics: {semantics['horizon_steps_inclusive']!r})"
            )
    if "stepless_quantification" in semantics:
        quant = semantics["stepless_quantification"]
        if not isinstance(quant, str) or quant != "forall_steps_0_to_horizon":
            raise ValueError(
                "spec['semantics']['stepless_quantification'] must be "
                f"'forall_steps_0_to_horizon' (unsupported semantics: {quant!r})"
            )
    if "implication_direction" in semantics:
        direction = semantics["implication_direction"]
        if not isinstance(direction, str) or direction != "ante_implies_cons":
            raise ValueError(
                "spec['semantics']['implication_direction'] must be "
                f"'ante_implies_cons' (unsupported semantics: {direction!r})"
            )


def valid_state(spec: dict, state: dict) -> bool:
    return True
