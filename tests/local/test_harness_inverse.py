"""``example`` / ``classify``: the inverses of ``parse`` / ``render`` used by doctor and plugin tests."""
from __future__ import annotations

import json

import pytest

from agentsentinel_local import harness
from agentsentinel_local.engine import Decision

NAMES = ["claude-code", "codex", "cursor", "grok-build", "hermes", "openclaw", "generic"]
ALLOW = Decision("allow", "ok", "Allowed.")
DENY = Decision("deny", "destructive_action", "Blocked: it drops a table (sql-drop).", rule_id="sql-drop")
APPROVE = Decision("approve", "needs_approval", "Approval needed: deploy (deploy).", rule_id="deploy")
CASES = [
    ("Bash", {"command": "ls -la"}),
    ("Read", {"file_path": "/tmp/a.txt"}),
    ("mcp__stripe__create_refund", {"amount": 7500}),
]


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize(("tool", "args"), CASES)
def test_example_round_trips_through_parse(name: str, tool: str, args: dict) -> None:
    io = harness.get(name)
    raw = io.example(tool, args)
    json.dumps(raw)  # a raw hook payload is plain JSON
    call = io.parse(raw)
    assert call.tool == tool
    assert call.args == args


def test_cursor_example_uses_native_forms() -> None:
    io = harness.get("cursor")
    shell = io.example("Bash", {"command": "ls"})
    assert shell["hook_event_name"] == "beforeShellExecution"
    mcp = io.example("mcp__stripe__create_refund", {"amount": 1})
    assert mcp["hook_event_name"] == "beforeMCPExecution"
    assert io.parse(mcp).kind == "mcp"
    other = io.example("Read", {"file_path": "/x"})
    assert other["hook_event_name"] == "preToolUse"
    hinted = io.example("Bash", {"command": "ls"}, kind_hint="shell")
    assert hinted["hook_event_name"] == "beforeShellExecution"


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize(("tool", "args"), CASES)
def test_render_classify_round_trip(name: str, tool: str, args: dict) -> None:
    io = harness.get(name)
    call = io.parse(io.example(tool, args))
    assert io.classify(*io.render(ALLOW, call=call)) == "allow"
    assert io.classify(*io.render(DENY, call=call)) == "deny"
    if io.supports_ask(call):
        assert io.classify(*io.render(APPROVE, call=call)) == "ask"
    else:
        assert io.classify(*io.render(APPROVE, allow_once_id="abc123", call=call)) == "deny"


@pytest.mark.parametrize("name", NAMES)
def test_classify_empty_output_is_no_opinion(name: str) -> None:
    io = harness.get(name)
    if name in ("generic", "openclaw"):
        with pytest.raises(ValueError):
            io.classify("", 0)  # these always print a Decision JSON
    elif name == "cursor":
        assert io.classify("", 0) == "deny"  # the plugin's failClosed hooks block on no output
        assert io.classify("{}", 0) == "allow"  # no permission field: no opinion
    else:
        assert io.classify("", 0) == "allow"


@pytest.mark.parametrize("name", NAMES)
def test_classify_rejects_garbage(name: str) -> None:
    with pytest.raises(ValueError):
        harness.get(name).classify("not json at all", 0)


@pytest.mark.parametrize("name", ["claude-code", "codex", "grok-build", "cursor"])
def test_exit_two_is_a_deny(name: str) -> None:
    assert harness.get(name).classify("", 2) == "deny"
    assert harness.get(name).classify("blocked on stderr", 2) == "deny"
