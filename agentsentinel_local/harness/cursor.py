"""Cursor hooks. ``user_email`` is never read."""
from __future__ import annotations

import json
from dataclasses import replace
from types import MappingProxyType

from ..call import ToolCall
from ..engine import Decision
from ._common import (
    CLAUDE_TOOL_KINDS,
    Adapter,
    as_args,
    as_str,
    classify_output,
    first,
    require_dict,
    tool_name,
    visible_reason,
)

_MCP_EVENT = "beforeMCPExecution"


class Cursor(Adapter):
    name = "cursor"
    # ``ask`` is enforced only on beforeMCPExecution, so render() needs the call to emit it.
    can_ask = False
    tool_kinds = MappingProxyType({**CLAUDE_TOOL_KINDS, "Shell": "shell"})

    def render(
        self, decision: Decision, *, allow_once_id: str | None = None, call: ToolCall | None = None
    ) -> tuple[str, int]:
        if (
            decision.decision == "approve"
            and allow_once_id is None
            and call is not None
            and call.event == _MCP_EVENT
        ):
            return self.render_ask(replace(decision, message=visible_reason(decision)))
        return super().render(decision, allow_once_id=allow_once_id, call=call)

    def supports_ask(self, call: ToolCall) -> bool:
        return call.event == _MCP_EVENT

    def _first_root(self, raw: dict) -> str | None:
        roots = raw.get("workspace_roots")
        if isinstance(roots, list) and roots:
            return as_str(roots[0])
        return None

    def parse(self, raw: dict) -> ToolCall:
        raw = require_dict(raw)
        event = as_str(raw.get("hook_event_name"))
        session = as_str(raw.get("conversation_id"))
        if event == "beforeShellExecution":
            command = as_str(raw.get("command"))
            if command is None:
                raise ValueError("hook payload is missing the shell command")
            cwd = as_str(raw.get("cwd")) or self._first_root(raw)
            return ToolCall(self.name, "Bash", "shell", {"command": command}, session, cwd, None, event)
        if event == _MCP_EVENT:
            tool = tool_name(raw, "tool_name")
            server = as_str(raw.get("mcp_server_name"))
            if not tool.startswith("mcp__"):
                if server is None:
                    raise ValueError("hook payload is missing the MCP server name")
                tool = f"mcp__{server}__{tool}"
            return ToolCall(
                self.name, tool, "mcp", as_args(raw.get("tool_input")), session, self._first_root(raw), None, event
            )
        if event == "preToolUse":
            tool = tool_name(raw, "tool_name")
            return ToolCall(
                self.name,
                tool,
                self.kind_for(tool, as_args(first(raw, "tool_input"))),
                as_args(first(raw, "tool_input")),
                session,
                as_str(raw.get("cwd")) or self._first_root(raw),
                None,
                event,
            )
        raise ValueError("unsupported Cursor hook event")

    def example(self, tool: str, args: dict, *, kind_hint: str | None = None) -> dict:
        base = {"conversation_id": "doctor", "workspace_roots": []}
        if tool.startswith("mcp__") or kind_hint == "mcp":
            _prefix, _sep, rest = tool.partition("mcp__")
            server, sep, bare = rest.partition("__")
            if not sep:
                server, bare = "doctor", tool
            return {**base, "hook_event_name": _MCP_EVENT, "tool_name": bare, "tool_input": args, "mcp_server_name": server}
        command = args.get("command")
        if tool == "Bash" and set(args) == {"command"} and isinstance(command, str) and kind_hint in (None, "shell"):
            return {**base, "hook_event_name": "beforeShellExecution", "command": command}
        return {**base, "hook_event_name": "preToolUse", "tool_name": tool, "tool_input": args}

    def classify(self, stdout: str, exit_code: int) -> str:
        # The plugin's hooks set failClosed, so Cursor blocks on empty output; an object with
        # no ``permission`` is valid and means no opinion.
        return classify_output(stdout, exit_code, lambda body: body.get("permission", "allow"), empty="deny")

    def _out(self, permission: str, message: str | None) -> tuple[str, int]:
        body: dict = {"permission": permission}
        if message is not None:
            body["user_message"] = message
            body["agent_message"] = message
        return json.dumps(body), 0

    def render_allow(self, decision: Decision) -> tuple[str, int]:
        # No opinion: Cursor's own permission flow still runs. Not empty output, which a
        # failClosed hook treats as a failure (block); ``{}`` passes Cursor's response schema.
        return "{}", 0

    def render_deny(self, reason: str) -> tuple[str, int]:
        return self._out("deny", reason)

    def render_ask(self, decision: Decision) -> tuple[str, int]:
        return self._out("ask", decision.message)


ADAPTER = Cursor()
