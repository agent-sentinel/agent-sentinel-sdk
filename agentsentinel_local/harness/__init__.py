"""Per-harness hook I/O: normalise the stdin payload to a ToolCall, render the Decision back."""
from __future__ import annotations

import importlib

from ._common import HarnessIO, UsageEvent

__all__ = ["HarnessIO", "UsageEvent", "get", "names"]

_MODULES = {
    "claude-code": "claude_code",
    "codex": "codex",
    "cursor": "cursor",
    "grok-build": "grok_build",
    "hermes": "hermes",
    "openclaw": "openclaw",
    "generic": "generic",
}


def names() -> list:
    return sorted(_MODULES)


def get(name: str) -> HarnessIO:
    module = _MODULES.get(name)
    if module is None:
        raise ValueError(f"unknown harness {name!r}; expected one of {', '.join(names())}")
    return importlib.import_module(f"{__name__}.{module}").ADAPTER
