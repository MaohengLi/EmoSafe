"""Three-valued truth and Kleene logic for the CTOA runtime.

The frozen specification layer represents an unresolved proposition as
``None`` and resolves propositions with decisive short-circuit evaluation
(``emosafe/spec/semantics.py::evaluate``). The runtime makes the third
value explicit as :class:`TruthValue` and mirrors exactly the same
tables; the conversion helpers bridge to the frozen layer without
rewriting it.
"""
from __future__ import annotations

from enum import Enum
from typing import Iterable, Optional


class TruthValue(Enum):
    """TRUE / FALSE / UNKNOWN, mirroring ``bool`` / ``None`` in the spec layer."""

    TRUE = "TRUE"
    FALSE = "FALSE"
    UNKNOWN = "UNKNOWN"

    @classmethod
    def from_optional_bool(cls, value: Optional[bool]) -> "TruthValue":
        if value is None:
            return cls.UNKNOWN
        if isinstance(value, bool):
            return cls.TRUE if value else cls.FALSE
        raise TypeError(f"expected True, False or None; got {value!r}")

    def to_optional_bool(self) -> Optional[bool]:
        if self is TruthValue.TRUE:
            return True
        if self is TruthValue.FALSE:
            return False
        return None

    def is_decided(self) -> bool:
        return self is not TruthValue.UNKNOWN

    def and_(self, other: "TruthValue") -> "TruthValue":
        return t_and(self, other)

    def or_(self, other: "TruthValue") -> "TruthValue":
        return t_or(self, other)

    def negate(self) -> "TruthValue":
        return t_not(self)


def _require_truth(value: object) -> TruthValue:
    if not isinstance(value, TruthValue):
        raise TypeError(f"expected TruthValue; got {value!r}")
    return value


def t_not(value: TruthValue) -> TruthValue:
    """Kleene negation: NOT UNKNOWN = UNKNOWN."""
    value = _require_truth(value)
    if value is TruthValue.TRUE:
        return TruthValue.FALSE
    if value is TruthValue.FALSE:
        return TruthValue.TRUE
    return TruthValue.UNKNOWN


def t_and(*values: TruthValue) -> TruthValue:
    """Kleene conjunction; identity element for no arguments is TRUE."""
    result = TruthValue.TRUE
    for value in values:
        value = _require_truth(value)
        if value is TruthValue.FALSE:
            return TruthValue.FALSE
        if value is TruthValue.UNKNOWN:
            result = TruthValue.UNKNOWN
    return result


def t_or(*values: TruthValue) -> TruthValue:
    """Kleene disjunction; identity element for no arguments is FALSE."""
    result = TruthValue.FALSE
    for value in values:
        value = _require_truth(value)
        if value is TruthValue.TRUE:
            return TruthValue.TRUE
        if value is TruthValue.UNKNOWN:
            result = TruthValue.UNKNOWN
    return result


def t_all(values: Iterable[TruthValue]) -> TruthValue:
    return t_and(*tuple(values))


def t_any(values: Iterable[TruthValue]) -> TruthValue:
    return t_or(*tuple(values))
