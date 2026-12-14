"""Reports lookup results and grounded arguments to the platform gateway (C6b).

Only active when a GatewayClient is configured. The platform enforces evidence
rules; this module just supplies the facts, best effort.
"""
from __future__ import annotations

import dataclasses
import hashlib
import inspect
import json
import logging
import math
from collections.abc import Callable
from decimal import Decimal
from typing import Any


logger = logging.getLogger("agent_sentinel")

KWARGS_PREFIX = "kwargs:"
MAX_FIELDS = 50
MAX_FIELD_BYTES = 1024


def bound_arguments(func: Callable[..., Any], args: tuple, kwargs: dict) -> dict[str, Any]:
    """The call's arguments by parameter name (defaults applied); kwargs on failure."""
    try:
        bound = inspect.signature(func).bind(*args, **kwargs)
        bound.apply_defaults()
        return dict(bound.arguments)
    except Exception:
        return dict(kwargs)


def result_sha256(result: Any) -> str:
    """sha256 of the result's canonical JSON (sorted keys, compact, default=str).

    A result that cannot be JSON-encoded falls back to sha256 of ``str(result)``.
    """
    try:
        canonical = json.dumps(result, sort_keys=True, separators=(",", ":"), default=str)
    except (TypeError, ValueError):
        canonical = str(result)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _resolve(data: Any, path: str) -> Any:
    """The value at a dotted path (dict keys, integer list indices), or None.

    Mirrors the platform's evidence_rules.resolve exactly.
    """
    current = data
    for segment in path.split("."):
        if isinstance(current, dict) and segment in current:
            current = current[segment]
        elif isinstance(current, list) and segment.isdigit() and int(segment) < len(current):
            current = current[int(segment)]
        else:
            return None
    return current


def _plain(value: Any) -> Any:
    """Pydantic models and dataclass instances as plain dicts, so paths resolve."""
    try:
        if hasattr(value, "model_dump") and not isinstance(value, type):
            return value.model_dump()
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            return dataclasses.asdict(value)
    except Exception:
        return value
    return value


def _scalar(value: Any) -> str | int | None:
    """A wire scalar: str/int kept, Decimal and float as plain-notation strings (as the platform stores them); else None."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (str, int)):
        return value
    if isinstance(value, Decimal):
        return format(value, "f") if value.is_finite() else None
    if isinstance(value, float):
        try:
            dec = Decimal(str(value))
        except Exception:
            return None
        return format(dec, "f") if dec.is_finite() else None
    return None


def evidence_fields(keys: list[str], result: Any, arguments: dict[str, Any]) -> dict[str, Any]:
    """The named fields, as scalars; unresolvable, non-scalar or oversized ones are left out."""
    fields: dict[str, Any] = {}
    result = _plain(result)
    for key in keys[:MAX_FIELDS]:
        if key.startswith(KWARGS_PREFIX):
            raw = _resolve(arguments, key[len(KWARGS_PREFIX):])
        else:
            raw = _resolve(result, key)
        value = _scalar(raw)
        if value is None or len(str(value).encode("utf-8")) > MAX_FIELD_BYTES:
            continue
        fields[key] = value
    return fields


def _claim(value: Any) -> str | int | float | None:
    """A grounded argument as the platform compares it: numbers as JSON numbers.

    The platform compares as Decimals only when the claim arrives as a JSON
    number. int and float are sent as numbers; a Decimal as a float when that
    is exact (Decimal(repr(float(d))) == d), otherwise as a plain string.
    """
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return value if not isinstance(value, float) or math.isfinite(value) else None
    if isinstance(value, Decimal):
        if not value.is_finite():
            return None
        as_float = float(value)
        if math.isfinite(as_float) and Decimal(repr(as_float)) == value:
            return as_float
        return format(value, "f")
    return _scalar(value)


def grounded_args(action_name: str, func: Callable[..., Any], args: tuple, kwargs: dict) -> dict[str, Any] | None:
    """The call's arguments the policy grounds for `action_name`, or None.

    Never raises: on any error it logs at debug and sends nothing (the
    platform then denies the ruled action).
    """
    try:
        from .policy import GatewayClient, PolicyEngine

        if not GatewayClient.is_configured():
            return None
        names = PolicyEngine.grounded_fields().get(action_name)
        if not names:
            return None
        arguments = bound_arguments(func, args, kwargs)
        out: dict[str, Any] = {}
        for name in names:
            value = _claim(arguments.get(name))
            if value is not None:
                out[name] = value
        return out or None
    except Exception as exc:
        logger.debug(f"Could not build grounded args for '{action_name}': {exc}")
        return None


MAX_JUDGMENT_INPUTS = 10
MAX_JUDGMENT_INPUT_BYTES = 8192


def judgment_inputs(action_name: str, func: Callable[..., Any], args: tuple, kwargs: dict) -> dict[str, str] | None:
    """The text of the call's arguments a judgment rule asks a model about, or None.

    Keys are the argument paths; values come from the real call arguments.
    Non-strings are JSON-encoded. A value over 8 KB is left out (the platform
    then holds the call, fail-closed). Never raises.
    """
    try:
        from .policy import GatewayClient, PolicyEngine

        if not GatewayClient.is_configured():
            return None
        paths = PolicyEngine.judged_arguments().get(action_name)
        if not paths:
            return None
        arguments = bound_arguments(func, args, kwargs)
        plain = {k: _plain(v) for k, v in arguments.items()}
        out: dict[str, str] = {}
        for path in paths[:MAX_JUDGMENT_INPUTS]:
            value = _resolve(plain, path)
            if value is None:
                continue
            try:
                # Same text as the platform's judgment.input_text; NaN/infinity are omitted (held).
                text = value if isinstance(value, str) else json.dumps(
                    value, sort_keys=True, default=str, allow_nan=False
                )
            except (TypeError, ValueError):
                logger.debug(f"Judgment input '{path}' for '{action_name}' is not JSON-encodable; omitted")
                continue
            if len(text.encode("utf-8")) > MAX_JUDGMENT_INPUT_BYTES:
                logger.debug(f"Judgment input '{path}' for '{action_name}' is over {MAX_JUDGMENT_INPUT_BYTES} bytes; omitted")
                continue
            out[path] = text
        return out or None
    except Exception as exc:
        logger.debug(f"Could not build judgment inputs for '{action_name}': {exc}")
        return None


def _prepare(action_name: str, func: Callable[..., Any], args: tuple, kwargs: dict, result: Any):
    from .context import ExecutionContext
    from .policy import GatewayClient, PolicyEngine

    if not GatewayClient.is_configured():
        return None
    keys = PolicyEngine.evidence_sources().get(action_name)
    if keys is None:
        return None
    run_id = ExecutionContext.get_run_id()
    return {
        "action_name": action_name,
        "result_sha256": result_sha256(result),
        "fields": evidence_fields(keys, result, bound_arguments(func, args, kwargs)),
        "run_id": run_id,
    }


def report_evidence_sync(
    action_name: str, func: Callable[..., Any], args: tuple, kwargs: dict, result: Any,
    agent_id: str | None = None,
) -> None:
    """Report a successful lookup before the caller sees its result.

    Never raises an Exception; CancelledError (BaseException) propagates
    deliberately so cancellation is not swallowed.
    """
    try:
        from .policy import GatewayClient

        payload = _prepare(action_name, func, args, kwargs, result)
        if payload is not None:
            GatewayClient.record_evidence(agent_id=agent_id, **payload)
    except Exception as exc:
        logger.warning(f"Evidence reporting for '{action_name}' failed: {exc}")


async def report_evidence_async(
    action_name: str, func: Callable[..., Any], args: tuple, kwargs: dict, result: Any,
    agent_id: str | None = None,
) -> None:
    """Awaited counterpart of report_evidence_sync. Never raises."""
    try:
        from .policy import GatewayClient

        payload = _prepare(action_name, func, args, kwargs, result)
        if payload is not None:
            await GatewayClient.record_evidence_async(agent_id=agent_id, **payload)
    except Exception as exc:
        logger.warning(f"Evidence reporting for '{action_name}' failed: {exc}")
