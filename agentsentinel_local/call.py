"""The normalised tool call every harness adapter hands to the detectors."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ToolCall:
    """One tool invocation. ``kind`` is shell|file_write|file_read|web|mcp|other."""

    harness: str
    tool: str
    kind: str
    args: dict[str, Any] = field(default_factory=dict)
    session_id: str | None = None
    cwd: str | None = None
    attended: bool | None = None
    # Hook event the call came from; Cursor needs it to know whether ``ask`` is enforced.
    event: str | None = None
