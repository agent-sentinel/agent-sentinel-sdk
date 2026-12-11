"""Shared helpers and the ``HarnessIO`` contract for the per-harness adapters."""
from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, Protocol

from .. import naming
from ..call import ToolCall
from ..engine import Decision

# Built-in tool name -> kind. Claude Code's names are the common vocabulary; the
# other harnesses extend a copy with the names the hooks brief documents.
CLAUDE_TOOL_KINDS = {
    "Bash": "shell",
    "Write": "file_write",
    "Edit": "file_write",
    "MultiEdit": "file_write",
    "NotebookEdit": "file_write",
    "Read": "file_read",
    "Grep": "file_read",
    "Glob": "file_read",
    "WebFetch": "web",
    "WebSearch": "web",
}


@dataclass(frozen=True)
class UsageEvent:
    harness: str
    model: str | None
    input_tokens: int
    output_tokens: int


class HarnessIO(Protocol):
    name: str
    usage_supported: bool
    tool_kinds: Mapping

    def parse(self, raw: dict) -> ToolCall: ...

    def render(
        self, decision: Decision, *, allow_once_id: str | None = None, call: ToolCall | None = None
    ) -> tuple[str, int]: ...

    def supports_ask(self, call: ToolCall) -> bool: ...

    def parse_usage(self, raw: dict) -> UsageEvent | None: ...

    def example(self, tool: str, args: dict, *, kind_hint: str | None = None) -> dict: ...

    def classify(self, stdout: str, exit_code: int) -> str: ...


def first(raw: dict, *keys: str) -> Any:
    """The first key present with a non-None value."""
    for key in keys:
        value = raw.get(key)
        if value is not None:
            return value
    return None


def as_str(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def as_args(value: Any) -> dict:
    """Tool arguments as a dict; a JSON-object string is decoded, any other scalar is kept under ``value``."""
    if isinstance(value, dict):
        return value
    if value is None:
        return {}
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except ValueError:
            return {"value": value}
        return decoded if isinstance(decoded, dict) else {"value": value}
    return {"value": value}


def require_dict(raw: Any) -> dict:
    if not isinstance(raw, dict):
        raise ValueError("hook payload is not a JSON object")
    return raw


def tool_name(raw: dict, *keys: str) -> str:
    name = as_str(first(raw, *keys))
    if name is None:
        raise ValueError("hook payload is missing the tool name")
    return name


def visible_reason(decision: Decision) -> str:
    """The text a person or agent sees: the message, then the next step when there is one."""
    return f"{decision.message} {decision.next_step}" if decision.next_step else decision.message


def allow_once_reason(message: str, allow_once_id: str) -> str:
    message = message.rstrip()
    if not message.endswith((".", "!", "?")):
        message += "."
    return (
        f"Needs approval: {message} To allow this exact call once, "
        f"ask the user to run: {naming.command('allow-once')} {allow_once_id}"
    )


def classify_output(
    stdout: str, exit_code: int, pick: Callable[[dict], Any], *, empty: str | None = "allow", exit2: bool = True
) -> str:
    """Shared body of ``classify``: the harness's own answer as ``allow``, ``deny`` or ``ask``.

    ``pick`` maps the decoded JSON object to a verdict word. ``empty`` is the verdict for no
    output (``None`` when the harness always prints one); ``exit2`` says exit 2 is a block.
    Anything unrecognised raises ``ValueError`` rather than guess.
    """
    if exit2 and exit_code == 2:
        return "deny"
    if exit_code != 0:
        raise ValueError(f"unexpected exit code {exit_code}")
    text = stdout.strip()
    if not text:
        if empty is None:
            raise ValueError("empty output")
        return empty
    try:
        body = json.loads(text)
    except ValueError:
        raise ValueError("output is not JSON") from None
    verdict = pick(body) if isinstance(body, dict) else None
    if verdict not in ("allow", "deny", "ask"):
        raise ValueError("output has no recognised decision")
    return verdict


def usage_event(harness: str, model: Any, usage: Any) -> UsageEvent | None:
    """Build a UsageEvent from a token-count dict, or None when the counts are not there.

    The hooks brief does not name the usage fields for any harness, so the common
    spellings are accepted; anything else yields None rather than a guess.
    """
    if not isinstance(usage, dict):
        return None
    in_tok = first(usage, "input_tokens", "prompt_tokens")
    out_tok = first(usage, "output_tokens", "completion_tokens")
    for value in (in_tok, out_tok):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            return None
    return UsageEvent(harness, as_str(model), in_tok, out_tok)


# Argument names that make an unknown tool a shell call (shared with the OpenClaw fail-rule fixture).
SHELL_ARGS = ("command", "cmd")
_PATH_ARGS = ("file_path", "path", "filename", "target")
_CONTENT_ARGS = ("content", "contents", "patch", "new_string", "text")


def _infer_kind(args: dict) -> str:
    for key in SHELL_ARGS:
        if isinstance(args.get(key), str):
            return "shell"
    if any(k in args for k in _PATH_ARGS) and any(k in args for k in _CONTENT_ARGS):
        return "file_write"
    return "other"


class Adapter:
    """Base adapter: kind lookup, MCP normalisation, and the approve/ask rendering rule."""

    name = ""
    usage_supported = False
    tool_kinds: Mapping = MappingProxyType(dict(CLAUDE_TOOL_KINDS))
    # True when the harness has an "ask" response (so approve renders as ask without an id).
    can_ask = False

    def kind_for(self, tool: str, args: dict | None = None) -> str:
        """Known names first; an unknown name is classified from its arguments, else ``other``."""
        if tool.startswith("mcp__"):
            return "mcp"
        kind = self.tool_kinds.get(tool)
        if kind is None:
            lowered = tool.lower()
            kind = next((v for k, v in self.tool_kinds.items() if k.lower() == lowered), None)
        return kind or _infer_kind(args or {})

    def supports_ask(self, call: ToolCall) -> bool:
        return self.can_ask

    def parse_usage(self, raw: dict) -> UsageEvent | None:
        return None

    def parse(self, raw: dict) -> ToolCall:  # pragma: no cover - overridden
        raise NotImplementedError

    def example(self, tool: str, args: dict, *, kind_hint: str | None = None) -> dict:  # pragma: no cover
        """A raw hook payload in this harness's own format that ``parse`` maps back to ``tool``/``args``."""
        raise NotImplementedError

    def classify(self, stdout: str, exit_code: int) -> str:  # pragma: no cover - overridden
        """``allow``, ``deny`` or ``ask`` read from this harness's own answer (inverse of ``render``)."""
        raise NotImplementedError

    def render(
        self, decision: Decision, *, allow_once_id: str | None = None, call: ToolCall | None = None
    ) -> tuple[str, int]:
        if decision.decision == "approve":
            if allow_once_id is not None:
                return self.render_deny(allow_once_reason(visible_reason(decision), allow_once_id))
            if not self.can_ask:
                raise ValueError("approve on a harness that cannot ask needs an allow_once_id")
            return self.render_ask(replace(decision, message=visible_reason(decision)))
        if decision.decision == "allow":
            return self.render_allow(decision)
        return self.render_deny(visible_reason(decision))

    def render_allow(self, decision: Decision) -> tuple[str, int]:  # pragma: no cover
        raise NotImplementedError

    def render_deny(self, reason: str) -> tuple[str, int]:  # pragma: no cover
        raise NotImplementedError

    def render_ask(self, decision: Decision) -> tuple[str, int]:  # pragma: no cover
        raise NotImplementedError


def _permission_decision(body: dict) -> Any:
    out = body.get("hookSpecificOutput")
    return out.get("permissionDecision") if isinstance(out, dict) else None


class PermissionDecisionAdapter(Adapter):
    """Claude Code / Codex style ``hookSpecificOutput.permissionDecision`` output."""

    def _out(self, decision: str, reason: str) -> tuple[str, int]:
        body = {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": decision,
                "permissionDecisionReason": reason,
            }
        }
        return json.dumps(body), 0

    def example(self, tool: str, args: dict, *, kind_hint: str | None = None) -> dict:
        return {
            "session_id": "doctor",
            "hook_event_name": "PreToolUse",
            "permission_mode": "default",
            "tool_name": tool,
            "tool_input": args,
        }

    def classify(self, stdout: str, exit_code: int) -> str:
        return classify_output(stdout, exit_code, _permission_decision)

    def render_allow(self, decision: Decision) -> tuple[str, int]:
        # No opinion: the harness's own permission flow still runs. (The hooks brief
        # documents no systemMessage field, so warnings are not emitted here.)
        return "", 0

    def render_deny(self, reason: str) -> tuple[str, int]:
        return self._out("deny", reason)

    def render_ask(self, decision: Decision) -> tuple[str, int]:
        return self._out("ask", decision.message)
