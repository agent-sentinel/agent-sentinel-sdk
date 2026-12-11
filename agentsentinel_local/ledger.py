"""Append-only JSONL ledger of local tool decisions, written under a file lock."""
from __future__ import annotations

import json
import os
import re
import uuid
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import allow_once, paths
from .locking import locked

_DIGEST_RE = re.compile(r"[0-9a-f]{64}")
_INPUT_KEYS = frozenset({"tool", "args_digest"})


def ledger_path() -> Path:
    return paths.state_dir() / "ledger.jsonl"


args_digest = allow_once.args_digest  # one digest implementation, shared with allow-once tokens


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f") + "Z"  # noqa: UP017


def _fill(entry: dict) -> dict:
    out = dict(entry)
    out.setdefault("id", uuid.uuid4().hex)
    out.setdefault("timestamp", _utc_now_iso())
    out.setdefault("action", "")
    out.setdefault("inputs", {})
    inputs = out["inputs"]
    if not isinstance(inputs, dict) or set(inputs) != _INPUT_KEYS:
        raise ValueError("ledger inputs must be exactly 'tool' and 'args_digest'; raw arguments are never stored")
    if not isinstance(inputs["tool"], str):
        raise ValueError("ledger inputs 'tool' must be a string")
    if not (isinstance(inputs["args_digest"], str) and _DIGEST_RE.fullmatch(inputs["args_digest"])):
        raise ValueError("ledger inputs 'args_digest' must be a sha256 hex digest")
    out.setdefault("outputs", None)
    out.setdefault("cost_usd", 0.0)
    out.setdefault("duration_ms", 0.0)
    out.setdefault("outcome", "success")
    out.setdefault("tags", [])
    # The SDK writer nests inputs/outputs under "payload"; always rebuilt from validated values.
    out["payload"] = {"inputs": out["inputs"], "outputs": out["outputs"]}
    return out


def append(entry: dict) -> None:
    """Append one JSON line under the lock. Raises ``OSError`` (incl. ``LockTimeout``) on failure."""
    path = ledger_path()
    paths.ensure_private_dir(path.parent)
    line = (json.dumps(_fill(entry), default=str) + "\n").encode("utf-8")
    with locked(path):
        fd = os.open(str(path), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            view = memoryview(line)
            while view:
                view = view[os.write(fd, view):]
        finally:
            os.close(fd)


def _parse_ts(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        dt = datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith("Z") else value)
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)  # noqa: UP017


def iter_entries(since: datetime | None = None) -> Iterator[dict]:
    """Yield ledger entries (optionally at/after ``since``), skipping corrupt lines."""
    if since is not None and since.tzinfo is None:
        since = since.astimezone()  # naive means local time
    try:
        fh = open(ledger_path(), encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return
    with fh:
        for raw in fh:
            raw = raw.strip()
            if not raw:
                continue
            try:
                entry = json.loads(raw)
            except ValueError:
                continue
            if not isinstance(entry, dict):
                continue
            if since is not None:
                ts = _parse_ts(entry.get("timestamp"))
                if ts is None or ts < since:
                    continue
            yield entry
