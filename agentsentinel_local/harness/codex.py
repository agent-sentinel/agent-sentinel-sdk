"""Codex CLI ``PreToolUse`` hook. Codex has no ``ask``: approve becomes an allow-once deny."""
from __future__ import annotations

from types import MappingProxyType

from ..call import ToolCall
from ._common import (
    CLAUDE_TOOL_KINDS,
    PermissionDecisionAdapter,
    UsageEvent,
    as_args,
    as_str,
    require_dict,
    tool_name,
    usage_event,
)


class Codex(PermissionDecisionAdapter):
    name = "codex"
    usage_supported = True
    can_ask = False
    tool_kinds = MappingProxyType({**CLAUDE_TOOL_KINDS, "apply_patch": "file_write"})

    def parse(self, raw: dict) -> ToolCall:
        raw = require_dict(raw)
        tool = tool_name(raw, "tool_name")
        return ToolCall(
            self.name,
            tool,
            self.kind_for(tool, as_args(raw.get("tool_input"))),
            as_args(raw.get("tool_input")),
            as_str(raw.get("session_id")),
            as_str(raw.get("cwd")),
            None,
            as_str(raw.get("hook_event_name")),
        )

    def parse_usage(self, raw: dict) -> UsageEvent | None:
        if not isinstance(raw, dict):
            return None
        return usage_event(self.name, raw.get("model"), raw.get("token_usage"))


ADAPTER = Codex()
