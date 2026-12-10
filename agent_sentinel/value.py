"""Value authority: read the amount a guarded action moves from its arguments.

A self-contained copy of the platform's rules (dotted-path extraction and
amount parsing), so the SDK never depends on the platform. Amounts are
Decimal end to end and go on the wire as plain decimal strings.
"""
from __future__ import annotations

import inspect
import re
from collections.abc import Callable
from decimal import Decimal, InvalidOperation, localcontext
from typing import Any

_MAX_DECIMAL_PLACES = 4
_PLAIN_DECIMAL = re.compile(r"-?[0-9]+(\.[0-9]+)?", re.ASCII)
_INDEX = re.compile(r"[0-9]+", re.ASCII)
_CURRENCY = re.compile(r"[A-Z]{3}", re.ASCII)


def parse_amount(raw: object) -> Decimal:
    """Parse a non-negative amount with at most 4 decimal places, or raise ValueError."""
    if isinstance(raw, bool) or raw is None:
        raise ValueError("amount must be a number")
    if isinstance(raw, Decimal):
        amount = raw
    elif isinstance(raw, int):
        amount = Decimal(raw)
    elif isinstance(raw, str):
        if not _PLAIN_DECIMAL.fullmatch(raw):
            raise ValueError(f"amount is not plain decimal notation: {raw!r}")
        amount = Decimal(raw)
    elif isinstance(raw, float):
        try:
            amount = Decimal(str(raw))
        except InvalidOperation as exc:  # pragma: no cover - str(float) always parses
            raise ValueError(f"amount is not numeric: {raw!r}") from exc
    else:
        raise ValueError(f"amount must be a number, got {type(raw).__name__}")
    if not amount.is_finite():
        raise ValueError("amount must be finite")
    if amount < 0:
        raise ValueError("amount must not be negative")
    # Exact check on the digit tuple: Decimal.normalize() rounds to context precision.
    _, digits, exponent = amount.as_tuple()
    if isinstance(exponent, int) and exponent < -_MAX_DECIMAL_PLACES and any(digits):
        trailing_zeros = len(digits) - len("".join(map(str, digits)).rstrip("0"))
        if exponent + trailing_zeros < -_MAX_DECIMAL_PLACES:
            raise ValueError(f"amount has more than {_MAX_DECIMAL_PLACES} decimal places")
    return amount


def extract_value(arguments: dict[str, Any], value_field: str) -> Decimal:
    """The amount at `value_field` (a dotted path) in `arguments`.

    An all-digit segment indexes a list; any other segment is a dict key. The
    leaf goes through parse_amount. Raises ValueError for an empty path or
    segment, a missing key, an out-of-range index, a segment applied to the
    wrong kind of container (or a non-container), and any leaf parse_amount
    refuses.
    """
    current: Any = arguments
    for segment in value_field.split("."):
        if not segment:
            raise ValueError(f"value_field {value_field!r} has an empty segment")
        if _INDEX.fullmatch(segment):
            if not isinstance(current, list):
                raise ValueError(f"value_field segment {segment!r} needs a list")
            index = int(segment)
            if index >= len(current):
                raise ValueError(f"value_field index {segment!r} is out of range")
            current = current[index]
        else:
            if not isinstance(current, dict):
                raise ValueError(f"value_field segment {segment!r} needs an object")
            if segment not in current:
                raise ValueError(f"value_field key {segment!r} is missing")
            current = current[segment]
    return parse_amount(current)


def format_amount(value: Decimal) -> str:
    """Plain-notation decimal, trailing zeros stripped: 45.00 -> "45", 49.90 -> "49.9".

    Normalises with enough precision for every digit, so no amount is rounded.
    """
    if value.is_zero():
        return "0"
    with localcontext() as ctx:
        ctx.prec = max(ctx.prec, len(value.as_tuple().digits))
        return format(value.normalize(), "f")


def validate_value_declaration(value_field: str | None, currency: str | None) -> None:
    """Raise ValueError unless value_field and currency are both unset, or both valid."""
    if value_field is None and currency is None:
        return
    if value_field is None or currency is None:
        raise ValueError("value_field and currency must be set together")
    if not isinstance(value_field, str) or not value_field or any(
        not segment for segment in value_field.split(".")
    ):
        raise ValueError(f"value_field must be a dotted path with no empty segment, got {value_field!r}")
    if not isinstance(currency, str) or not _CURRENCY.fullmatch(currency):
        raise ValueError(f"currency must be an ISO 4217 code (three uppercase letters), got {currency!r}")


def call_value(
    func: Callable[..., Any],
    value_field: str,
    currency: str,
    args: tuple,
    kwargs: dict,
) -> tuple[dict[str, Any], bool]:
    """The gateway `value` claim for one call, and whether the amount was readable.

    Binds the call to `func`'s signature (defaults applied); the first path
    segment names a parameter and later segments walk into its value. An
    amount that cannot be read is sent as null so the platform records the
    value_unreadable deny.
    """
    try:
        bound = inspect.signature(func).bind(*args, **kwargs)
        bound.apply_defaults()
        amount = extract_value(dict(bound.arguments), value_field)
    except Exception:  # fail closed: anything unreadable is sent as null
        return {"amount": None, "currency": currency}, False
    return {"amount": format_amount(amount), "currency": currency}, True
