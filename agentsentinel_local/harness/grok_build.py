"""Grok Build ``PreToolUse`` hook (camelCase input; snake_case accepted). No ask format."""
from __future__ import annotations

import json

from ..call import ToolCall
from ..engine import Decision
from ._common import (
    Adapter,
    as_args,
    as_str,
    classify_output,
    first,
    require_dict,
    tool_name,
)


class GrokBuild(Adapter):
    name = "grok-build"
    can_ask = False

    def parse(self, raw: dict) -> ToolCall:
        raw = require_dict(raw)
        tool = tool_name(raw, "toolName", "tool_name")
        return ToolCall(
            self.name,
            tool,
            self.kind_for(tool, as_args(first(raw, "toolInput", "tool_input"))),
            as_args(first(raw, "toolInput", "tool_input")),
            as_str(first(raw, "sessionId", "session_id")),
            as_str(raw.get("cwd")),
            None,
            as_str(first(raw, "hookEventName", "hook_event_name")),
        )

    def example(self, tool: str, args: dict, *, kind_hint: str | None = None) -> dict:
        return {"hookEventName": "PreToolUse", "sessionId": "doctor", "toolName": tool, "toolInput": args}

    def classify(self, stdout: str, exit_code: int) -> str:
        return classify_output(stdout, exit_code, lambda body: "deny" if body.get("decision") == "deny" else None)

    def render_allow(self, decision: Decision) -> tuple[str, int]:
        return "", 0

    def render_deny(self, reason: str) -> tuple[str, int]:
        return json.dumps({"decision": "deny", "reason": reason}), 2

    def render_ask(self, decision: Decision) -> tuple[str, int]:  # pragma: no cover - never asks
        raise ValueError("Grok Build cannot ask")


ADAPTER = GrokBuild()
