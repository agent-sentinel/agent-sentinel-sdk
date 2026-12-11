"""The runtime's own format: ``{harness, tool, args, session_id, cwd}`` in, Decision JSON out."""
from __future__ import annotations

from ..call import ToolCall
from ._common import as_args, as_str, require_dict, tool_name
from ._json_decision import JsonDecisionAdapter


class Generic(JsonDecisionAdapter):
    name = "generic"

    def example(self, tool: str, args: dict, *, kind_hint: str | None = None) -> dict:
        return {"harness": self.name, "tool": tool, "args": args, "session_id": "doctor"}

    def parse(self, raw: dict) -> ToolCall:
        raw = require_dict(raw)
        tool = tool_name(raw, "tool")
        return ToolCall(
            as_str(raw.get("harness")) or self.name,
            tool,
            self.kind_for(tool, as_args(raw.get("args"))),
            as_args(raw.get("args")),
            as_str(raw.get("session_id")),
            as_str(raw.get("cwd")),
        )


ADAPTER = Generic()
