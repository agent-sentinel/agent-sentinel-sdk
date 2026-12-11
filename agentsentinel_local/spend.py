"""Per-day spend totals (``spend/<local date>.json``) so the cap check reads one small file."""
from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

from . import paths, pricing
from .locking import locked
from .state import atomic_write


def _day_path(now: datetime) -> Path:
    return paths.state_dir() / "spend" / (now.astimezone().strftime("%Y-%m-%d") + ".json")


def _blank() -> dict:
    return {"total_usd": 0.0, "by_harness": {}, "estimated_usd": 0.0, "events": 0}


class SpendStateError(ValueError):
    """The per-day spend file exists but is not valid; the cap cannot be trusted.

    The file is never moved or overwritten; the user deletes it to reset the day.
    """

    def __init__(self, path: Path, detail: str = "") -> None:
        self.path = path
        self.detail = detail
        super().__init__(f"spend file {path} is unreadable; delete it to reset today's spend")


def _num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0


def _validate(raw: Any, path: Path) -> dict:
    if not isinstance(raw, dict):
        raise SpendStateError(path, "spend file is not an object")
    for key in ("total_usd", "estimated_usd", "events", "by_harness"):
        if key not in raw:
            raise SpendStateError(path, f"spend file missing {key!r}")
    if not _num(raw["total_usd"]) or not _num(raw["estimated_usd"]):
        raise SpendStateError(path, "spend totals must be finite non-negative numbers")
    ev = raw["events"]
    if isinstance(ev, bool) or not isinstance(ev, int) or ev < 0:
        raise SpendStateError(path, "spend events must be a non-negative int")
    by = raw["by_harness"]
    if not isinstance(by, dict) or not all(_num(v) for v in by.values()):
        raise SpendStateError(path, "by_harness must map names to finite non-negative numbers")
    return raw


def _load(path: Path) -> dict:
    """Read a day file. Missing -> blank; invalid -> SpendStateError; I/O error -> OSError."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return _blank()
    try:
        raw = json.loads(text)
    except ValueError as exc:
        raise SpendStateError(path, f"not valid JSON: {exc}") from exc
    return _validate(raw, path)


def _read(now: datetime) -> dict:
    return _load(_day_path(now))


def _check(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and non-negative")
    return float(value)


def _max_price_cost(input_tokens: int, output_tokens: int) -> float:
    best = max(
        (p for table in pricing.ALL_PRICING.values() for p in table.values()),
        key=lambda p: p.input_price_per_1m + p.output_price_per_1m,
    )
    return best.calculate_cost(input_tokens, output_tokens)


def record(
    model: str | None,
    input_tokens: int,
    output_tokens: int,
    cost_usd: float | None,
    now: datetime,
    *,
    harness: str,
) -> float:
    """Add one usage event to today's file under the lock; return today's total.

    ``cost_usd=None`` prices the tokens; an unknown or missing model is priced at
    the most expensive known model and counted in ``estimated_usd``.
    """
    in_tok = int(_check("input_tokens", input_tokens))
    out_tok = int(_check("output_tokens", output_tokens))
    estimated = False
    if cost_usd is None:
        known = False
        cost = 0.0
        if model:
            cost, known = pricing.calculate_token_cost(model, in_tok, out_tok)
        if not known:
            cost = _max_price_cost(in_tok, out_tok)
            estimated = True
    else:
        cost = _check("cost_usd", cost_usd)
    path = _day_path(now)
    paths.ensure_private_dir(path.parent)
    with locked(path):
        data = _load(path)  # SpendStateError leaves a corrupt file untouched
        data["total_usd"] = float(data["total_usd"]) + cost
        by = data["by_harness"]
        by[harness] = float(by.get(harness, 0.0)) + cost
        if estimated:
            data["estimated_usd"] = float(data["estimated_usd"]) + cost
        data["events"] = int(data["events"]) + 1
        atomic_write(path, json.dumps(data, sort_keys=True) + "\n")
        return data["total_usd"]


def today(now: datetime) -> float:
    return float(_read(now)["total_usd"])


def harnesses_today(now: datetime) -> set[str]:
    by = _read(now)["by_harness"]
    return {k for k, v in by.items() if isinstance(v, (int, float)) and v > 0}
