"""OpenClaw ``before_tool_call`` via the TypeScript wrapper, which maps the Decision JSON."""
from __future__ import annotations

from dataclasses import replace
from types import MappingProxyType

from ..call import ToolCall
from ._common import UsageEvent, as_args, as_str, require_dict, tool_name, usage_event
from ._json_decision import JsonDecisionAdapter


def _count(value) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


class OpenClaw(JsonDecisionAdapter):
    name = "openclaw"
    # The plugin offers the CLI as `openclaw agentsentinel ...`; hints in its runs name that.
    program = "openclaw agentsentinel"
    # OpenClaw gives ``llm_output`` to a non-bundled plugin only when the user grants it
    # conversation access, so the cap is off unless they opt in (the wrapper forwards usage then).
    usage_supported = False
    tool_kinds = MappingProxyType(
        {"exec": "shell", "apply_patch": "file_write", "read": "file_read", "web_fetch": "web"}
    )

    def example(self, tool: str, args: dict, *, kind_hint: str | None = None) -> dict:
        return {"toolName": tool, "params": args, "sessionId": "doctor"}

    def parse(self, raw: dict) -> ToolCall:
        raw = require_dict(raw)
        tool = tool_name(raw, "toolName")
        # The wrapper sends ``attended: false`` for runs no person started (OpenClaw's
        # ``ctx.trigger`` is set and is not "user": cron, heartbeat, memory flushes).
        attended = False if raw.get("attended") is False else None
        return ToolCall(
            self.name,
            tool,
            self.kind_for(tool, as_args(raw.get("params"))),
            as_args(raw.get("params")),
            as_str(raw.get("sessionId")),
            as_str(raw.get("cwd")),
            attended,
        )

    def parse_usage(self, raw: dict) -> UsageEvent | None:
        """``llm_output`` usage: the common spellings, or OpenClaw's own ``NormalizedUsage``.

        OpenClaw reports ``{input, output, cacheRead, cacheWrite, total}``, where ``input``
        excludes cache reads and writes (its ``normalizeUsage``). Both are added at the full
        input rate, as for Hermes: that overcounts cached tokens, which only makes the cap stricter.
        """
        if not isinstance(raw, dict):
            return None
        usage = raw.get("usage")
        event = usage_event(self.name, raw.get("model"), usage)
        if event is not None or not isinstance(usage, dict):
            return event
        tokens_in, tokens_out = _count(usage.get("input")), _count(usage.get("output"))
        if tokens_in is None or tokens_out is None:
            return None
        cached = sum(_count(usage.get(k)) or 0 for k in ("cacheRead", "cacheWrite"))
        event = usage_event(self.name, raw.get("model"), {"input_tokens": tokens_in, "output_tokens": tokens_out})
        return replace(event, input_tokens=tokens_in + cached) if event is not None else None


ADAPTER = OpenClaw()
