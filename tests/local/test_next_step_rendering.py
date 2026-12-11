"""A deny/ask reason shows ``<message> <next_step>`` on every harness; allow stays silent."""
from __future__ import annotations

import json

import pytest

from agentsentinel_local import harness
from agentsentinel_local.call import ToolCall
from agentsentinel_local.engine import Decision

NEXT = "Approve on your phone or Slack, then retry"
DENY = Decision("deny", "approval_pending", "Approval requested for Bash.", next_step=NEXT)
PLAIN = Decision("deny", "destructive_action", "Blocked: Bash.")
ASK = Decision("approve", "needs_approval", "Approval needed: Bash.", next_step="See the console")
ALLOW = Decision("allow", "ok", "Allowed: Bash.", next_step="x")
MCP_CALL = ToolCall("cursor", "mcp__a__b", "mcp", {}, None, None, None, "beforeMCPExecution")


def _text(name: str, decision: Decision, call=None) -> str:
    out, _ = harness.get(name).render(decision, call=call)
    return out


@pytest.mark.parametrize("name", ["claude-code", "codex"])
def test_permission_decision_reason(name):
    body = json.loads(_text(name, DENY))["hookSpecificOutput"]
    assert body["permissionDecisionReason"] == f"{DENY.message} {NEXT}"
    assert json.loads(_text(name, PLAIN))["hookSpecificOutput"]["permissionDecisionReason"] == PLAIN.message


def test_claude_code_ask_carries_next_step():
    body = json.loads(_text("claude-code", ASK))["hookSpecificOutput"]
    assert body["permissionDecision"] == "ask"
    assert body["permissionDecisionReason"].endswith("See the console")


def test_cursor_user_and_agent_message():
    body = json.loads(_text("cursor", DENY))
    assert body["user_message"] == body["agent_message"] == f"{DENY.message} {NEXT}"
    ask = json.loads(_text("cursor", ASK, MCP_CALL))
    assert ask["permission"] == "ask" and ask["user_message"].endswith("See the console")


def test_grok_reason():
    assert json.loads(_text("grok-build", DENY))["reason"] == f"{DENY.message} {NEXT}"


def test_hermes_message():
    assert json.loads(_text("hermes", DENY))["message"] == f"{DENY.message} {NEXT}"
    ask = json.loads(_text("hermes", ASK))
    assert ask["message"].endswith("See the console")


@pytest.mark.parametrize("name", ["claude-code", "codex", "cursor", "grok-build", "hermes"])
def test_allow_has_no_opinion(name):
    # Cursor: an empty object, because its failClosed hooks block on empty output.
    assert _text(name, ALLOW) == ("{}" if name == "cursor" else "")


@pytest.mark.parametrize("name", ["generic", "openclaw"])
def test_json_harnesses_keep_next_step_field(name):
    assert json.loads(_text(name, DENY))["next_step"] == NEXT
