"""One-shot allow tokens for harnesses that cannot ask the user to approve a call.

A token is granted only after a human ``approve``s it (the ``allow-once <id>``
command run in a terminal); ``issue`` alone never grants. ``issue`` stores a short id with the tool name and the sha256 digest of the
arguments (never the arguments); the next identical call ``consume``s it.
The file only ever grants, so an unreadable file is treated as empty: the worst
case is the agent asks again.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from . import paths
from .locking import locked
from .state import atomic_write

TTL_SECONDS = 600
MAX_REASON = 300


def sanitize(text: str) -> str:
    """Replace every control or format character (ESC, CR, BEL, bidi overrides, ...) with '?'.

    The tool name is agent-controlled and is shown to the human at the approval prompt.
    """
    import unicodedata

    return "".join("?" if unicodedata.category(ch) in ("Cc", "Cf") else ch for ch in str(text))


def args_digest(args: dict) -> str:
    """sha256 hex of the canonical JSON of ``args``; the raw arguments are never stored."""
    import hashlib

    canon = json.dumps(args, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def _path() -> Path:
    return paths.state_dir() / "allow_once.json"


def _valid(entry: Any) -> bool:
    return (
        isinstance(entry, dict)
        and isinstance(entry.get("tool"), str)
        and isinstance(entry.get("digest"), str)
        and isinstance(entry.get("expires"), (int, float))
        and not isinstance(entry.get("expires"), bool)
        and (
            entry.get("requester_pid") is None
            or (isinstance(entry["requester_pid"], int) and not isinstance(entry["requester_pid"], bool))
        )
        and (entry.get("display") is None or isinstance(entry["display"], str))
        and (entry.get("reason") is None or (isinstance(entry["reason"], str) and len(entry["reason"]) <= MAX_REASON))
    )


def _load(path: Path) -> dict:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    tokens = raw.get("tokens") if isinstance(raw, dict) else None
    if not isinstance(tokens, dict):
        return {}
    return {k: v for k, v in tokens.items() if _valid(v)}


def _live(tokens: dict, now: datetime) -> dict:
    stamp = now.timestamp()
    return {k: v for k, v in tokens.items() if v["expires"] > stamp}


def _save(path: Path, tokens: dict) -> None:
    atomic_write(path, json.dumps({"tokens": tokens}, sort_keys=True) + "\n")


def issue(
    tool: str, digest: str, now: datetime, requester_pid: int | None = None, reason: str | None = None
) -> str:
    """Store a 10-minute token for ``tool`` + ``digest`` and return its 6-char id."""
    import secrets

    if reason is not None:
        reason = sanitize(reason)[:MAX_REASON]
    path = _path()
    paths.ensure_private_dir(path.parent)
    with locked(path):
        tokens = _live(_load(path), now)
        for existing_id, entry in tokens.items():
            if entry["tool"] == tool and entry["digest"] == digest:
                if requester_pid is not None or reason is not None:
                    if requester_pid is not None:
                        entry["requester_pid"] = requester_pid
                    if reason is not None:
                        entry["reason"] = reason
                    _save(path, tokens)
                return existing_id
        token_id = secrets.token_hex(3)
        while token_id in tokens:
            token_id = secrets.token_hex(3)
        tokens[token_id] = {"tool": tool, "display": sanitize(tool), "digest": digest, "expires": now.timestamp() + TTL_SECONDS, "approved": False}
        if requester_pid is not None:
            tokens[token_id]["requester_pid"] = requester_pid
        if reason is not None:
            tokens[token_id]["reason"] = reason
        _save(path, tokens)
    return token_id


def approve(token_id: str, now: datetime) -> str | None:
    """Mark an unexpired pending token approved by a human; return its tool name, else None."""
    path = _path()
    if not path.exists():
        return None
    with locked(path):
        tokens = _live(_load(path), now)
        entry = tokens.get(token_id)
        if entry is None:
            return None
        entry["approved"] = True
        _save(path, tokens)
        return entry.get("display") or sanitize(entry["tool"])


def consume(tool: str, digest: str, now: datetime) -> bool:
    """True once for an unexpired token matching ``tool`` + ``digest``; the token is removed."""
    path = _path()
    if not path.exists():
        return False
    with locked(path):
        tokens = _live(_load(path), now)
        match = next((k for k, v in tokens.items() if v.get("approved") is True and v["tool"] == tool and v["digest"] == digest), None)
        if match is None:
            return False
        del tokens[match]
        _save(path, tokens)
        return True


def pending_tool(token_id: str, now: datetime) -> str | None:
    """Sanitized display name of an unexpired token (approved or not), else None. Read-only; never grants.

    The raw tool name stays the match key in ``consume``; this value is for printing only.
    """
    path = _path()
    entry = _live(_load(path), now).get(token_id)
    return (entry.get("display") or sanitize(entry["tool"])) if entry is not None else None


def requester_pid(token_id: str, now: datetime) -> int | None:
    """The harness pid recorded when the token was issued, if any."""
    entry = _live(_load(_path()), now).get(token_id)
    return entry.get("requester_pid") if entry is not None else None


def reason(token_id: str, now: datetime) -> str | None:
    """The decision message recorded when the token was issued, if any."""
    entry = _live(_load(_path()), now).get(token_id)
    return entry.get("reason") if entry is not None else None
