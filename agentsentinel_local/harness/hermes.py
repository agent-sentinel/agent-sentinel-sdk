"""Hermes Agent ``pre_tool_call``: the in-process dict or the shell-hook form."""
from __future__ import annotations

import json
import re
from dataclasses import replace
from types import MappingProxyType

from ..call import ToolCall
from ..engine import Decision
from ._common import (
    CLAUDE_TOOL_KINDS,
    Adapter,
    UsageEvent,
    as_args,
    as_str,
    classify_output,
    first,
    require_dict,
    tool_name,
    usage_event,
    visible_reason,
)

# Hermes tools whose arguments carry code or process input (``tools/code_execution_tool.py``
# ``code``, ``tools/browser_use_cli.py`` ``browser_exec`` ``code``, ``tools/process_manage_tool.py``
# ``data`` for the stdin actions ``write`` and ``submit``).
_CODE_ARGS = {"execute_code": "code", "browser_exec": "code"}
_PROCESS_INPUT_ACTIONS = ("write", "submit")


_MAX_CODE = 64 * 1024  # literals are read from this much of the code
_QUOTED = re.compile(r"'((?:[^'\\\n]|\\.)*)'|\"((?:[^\"\\\n]|\\.)*)\"")


def _carried_code(tool: str, args: dict) -> str | None:
    key = _CODE_ARGS.get(tool)
    if key is None and tool == "process_manage" and args.get("action") in _PROCESS_INPUT_ACTIONS:
        key = "data"
    value = args.get(key) if key is not None else None
    return value if isinstance(value, str) else None


def _strings(value) -> list[str]:
    """A string, or the strings in a list or tuple; anything else is empty."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)):
        return [v for v in value if isinstance(v, str)]
    return []


def _code_strings(code: str) -> list[str]:
    """The strings a Python snippet could hand to a shell: each string literal, and each list or
    tuple of string literals joined by spaces (``run(["git", "push", ...])``)."""
    import ast  # only code tools pay for it

    code = code[:_MAX_CODE]
    try:
        tree = ast.parse(code)
    except Exception:  # noqa: BLE001 - not Python (or too deep): fall back to quoted strings
        return [a or b for a, b in _QUOTED.findall(code)]
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            out.append(node.value)
        elif isinstance(node, (ast.List, ast.Tuple)) and node.elts and all(
            isinstance(e, ast.Constant) and isinstance(e.value, str) for e in node.elts
        ):
            out.append(" ".join(e.value for e in node.elts))
    return out


class Hermes(Adapter):
    name = "hermes"
    usage_supported = True
    can_ask = True
    # Hermes's built-in names as its source registers them (``tools/terminal_tool.py``,
    # ``tools/file_tools.py``, ``tools/web_tools.py``); MCP tools are ``mcp__<server>__<tool>``
    # (``tools/mcp/schema.py``). Unknown names fall back to arg inference.
    tool_kinds = MappingProxyType(
        {
            **CLAUDE_TOOL_KINDS,
            "terminal": "shell",
            "write_file": "file_write",
            "patch": "file_write",
            "read_file": "file_read",
            "search_files": "file_read",
            "web_search": "web",
            "web_extract": "web",
        }
    )

    def parse(self, raw: dict) -> ToolCall:
        raw = require_dict(raw)
        tool = tool_name(raw, "tool_name")
        args = as_args(first(raw, "args", "tool_input"))
        kind = self.kind_for(tool, args)
        code = _carried_code(tool, args)
        if code is not None:
            # Text Hermes runs as code or types into a process gets the shell rules. The scan
            # reads a copy; Hermes's own arguments are left as they are.
            # The carried text is always the ``command`` and its literals lead ``commands``; any
            # ``command``/``commands`` the agent also sent is scanned after them, so a decoy can
            # neither replace them nor push them past the scan limit.
            kind = "shell"
            literals = _code_strings(code) if tool in _CODE_ARGS else []
            extra = [*_strings(args.get("command")), *_strings(args.get("commands"))]
            args = {**args, "command": code, "commands": [*literals, *extra]}
        return ToolCall(
            self.name,
            tool,
            kind,
            args,
            as_str(first(raw, "session_id", "task_id")),
            as_str(raw.get("cwd")),
        )

    def parse_usage(self, raw: dict) -> UsageEvent | None:
        if not isinstance(raw, dict):
            return None
        event = usage_event(self.name, raw.get("model"), raw.get("usage"))
        if event is None:
            return None
        # Hermes's ``input_tokens`` excludes cache reads and writes. Both are added at the full
        # input rate: that overcounts cached tokens, which only makes the cap stricter.
        usage = raw["usage"]
        cached = 0
        for key in ("cache_read_tokens", "cache_write_tokens"):
            value = usage.get(key)
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                cached += value
        return replace(event, input_tokens=event.input_tokens + cached)

    def example(self, tool: str, args: dict, *, kind_hint: str | None = None) -> dict:
        return {"tool_name": tool, "args": args, "session_id": "doctor"}

    def classify(self, stdout: str, exit_code: int) -> str:
        words = {"block": "deny", "approve": "ask"}
        return classify_output(stdout, exit_code, lambda body: words.get(body.get("action")), exit2=False)

    def render_allow(self, decision: Decision) -> tuple[str, int]:
        return "", 0

    def render_deny(self, reason: str) -> tuple[str, int]:
        return json.dumps({"action": "block", "message": reason}), 0

    def render(
        self, decision: Decision, *, allow_once_id: str | None = None, call: ToolCall | None = None
    ) -> tuple[str, int]:
        if decision.decision == "approve" and allow_once_id is None:
            body = {"action": "approve", "message": visible_reason(decision)}
            if call is not None:
                # Hermes keys its "[a]lways" grant on this. Scoping it to rule and tool keeps an
                # always-allow on one tool from also allowing every other tool the rule covers.
                body["rule_key"] = f"agentsentinel:{decision.rule_id or 'approve'}:{call.tool}"
            return json.dumps(body), 0
        return super().render(decision, allow_once_id=allow_once_id, call=call)

    def render_ask(self, decision: Decision) -> tuple[str, int]:
        return self.render(decision)


ADAPTER = Hermes()
