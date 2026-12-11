"""Claude Code ``PreToolUse`` command hook."""
from __future__ import annotations

from ..call import ToolCall
from ._common import PermissionDecisionAdapter, as_args, as_str, require_dict, tool_name


class ClaudeCode(PermissionDecisionAdapter):
    name = "claude-code"
    can_ask = True

    def parse(self, raw: dict) -> ToolCall:
        raw = require_dict(raw)
        tool = tool_name(raw, "tool_name")
        attended = False if raw.get("permission_mode") == "bypassPermissions" else None
        return ToolCall(
            self.name,
            tool,
            self.kind_for(tool, as_args(raw.get("tool_input"))),
            as_args(raw.get("tool_input")),
            as_str(raw.get("session_id")),
            as_str(raw.get("cwd")),
            attended,
            as_str(raw.get("hook_event_name")),
        )


ADAPTER = ClaudeCode()
