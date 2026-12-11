"""Agent processes that recently had a call checked, for the ancestry gate (R28/R61).

``allow-once`` refuses to run under the agent process that asked for the approval. ``logout``
and ``telemetry on|off`` have no pending approval to name that process, so every check notes
its requester here (the harness process: the nearest non-shell ancestor of a hook, or the
agent process itself for an in-process plugin) and those commands refuse to run under any
process noted in the last day.

Best effort against an agent running them by mistake, not a boundary: a process that
daemonizes escapes any ancestry check. Never raises on the check path.
"""
from __future__ import annotations

import json
import os
import time

from . import paths

TTL = 24 * 3600.0
REFRESH = 60.0  # a pid already noted this recently is not written again
MAX_ENTRIES = 64
_HAS_PROCFS = os.path.exists("/proc/self/stat")


def _file():
    return paths.state_dir() / "agents.json"


def _load() -> dict:
    try:
        raw = json.loads(_file().read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return {}
    if not isinstance(raw, dict):
        return {}
    return {k: v for k, v in raw.items() if isinstance(k, str) and k.isascii() and k.isdigit() and isinstance(v, (int, float)) and not isinstance(v, bool)}


def note(pid: int | None, now: float | None = None) -> None:
    """Record ``pid`` as an agent process. Never raises."""
    try:
        if not pid or pid <= 1:
            return
        now = time.time() if now is None else now
        data = _load()
        seen = data.get(str(pid))
        if seen is not None and now - seen < REFRESH:
            return
        data[str(pid)] = now
        live = sorted(((k, v) for k, v in data.items() if now - v < TTL), key=lambda kv: kv[1])[-MAX_ENTRIES:]
        from .state import atomic_write

        atomic_write(_file(), json.dumps(dict(live)) + "\n")
    except Exception:  # noqa: BLE001 - the check path never fails on this
        pass


def note_hook_requester(find_requester) -> None:
    """From a ``check`` hook: note the harness process. ``find_requester`` walks the parents.

    Without procfs, finding the requester spawns ``ps``; there it is done at most once a
    minute (any harness), so a second agent started within that minute may go unnoted.
    """
    try:
        if not _HAS_PROCFS:
            try:
                if time.time() - _file().stat().st_mtime < REFRESH:
                    return
            except OSError:
                pass
        note(find_requester(os.getpid()))
    except Exception:  # noqa: BLE001
        pass


def recent(now: float | None = None) -> set:
    """Pids noted in the last day; an empty set when the file cannot be read. Never raises."""
    try:
        now = time.time() if now is None else now
        return {int(k) for k, v in _load().items() if now - v < TTL}
    except Exception:  # noqa: BLE001 - a corrupt file must not break logout or telemetry
        return set()
