"""Per-harness hook parsing and rendering, driven by fixtures under fixtures/hooks/."""
from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from agentsentinel_local import allow_once, harness
from agentsentinel_local.call import ToolCall
from agentsentinel_local.engine import Decision

FIX = Path(__file__).parent / "fixtures" / "hooks"
NOW = datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)  # noqa: UP017

ALLOW = Decision("allow", "ok", "Allowed.")
DENY = Decision("deny", "destructive_action", "Blocked: Bash would drop a table (sql-drop).", rule_id="sql-drop")
APPROVE = Decision("approve", "needs_approval", "Deploy needs a human.", rule_id="deploy")


def fx(harness_name: str, name: str) -> dict:
    return json.loads((FIX / harness_name / f"{name}.json").read_text())


def io(name: str):
    return harness.get(name)


def test_get_unknown_harness() -> None:
    with pytest.raises(ValueError):
        harness.get("nope")


@pytest.mark.parametrize("name", ["claude-code", "codex", "cursor", "grok-build", "hermes", "openclaw", "generic"])
def test_protocol_surface(name: str) -> None:
    h = io(name)
    assert h.name == name
    assert isinstance(h.usage_supported, bool)
    assert isinstance(h.tool_kinds, Mapping)
    with pytest.raises(TypeError):
        h.tool_kinds["Evil"] = "shell"  # type: ignore[index]


def test_usage_supported_flags() -> None:
    assert {n: io(n).usage_supported for n in ("claude-code", "codex", "cursor", "grok-build", "hermes", "openclaw")} == {
        "claude-code": False,
        "codex": True,
        "cursor": False,
        "grok-build": False,
        "hermes": True,
        "openclaw": False,
    }


# ---- parse ----------------------------------------------------------------


def test_claude_parse_bash() -> None:
    assert io("claude-code").parse(fx("claude-code", "bash")) == ToolCall(
        "claude-code", "Bash", "shell", {"command": "ls -la"}, "sess-1", "/work/proj", None, "PreToolUse"
    )


def test_claude_bypass_is_unattended() -> None:
    call = io("claude-code").parse(fx("claude-code", "bypass_write"))
    assert call.kind == "file_write"
    assert call.attended is False


def test_claude_mcp_kind() -> None:
    call = io("claude-code").parse(fx("claude-code", "mcp"))
    assert (call.tool, call.kind) == ("mcp__stripe__create_charge", "mcp")


def test_claude_tool_kinds() -> None:
    kinds = io("claude-code").tool_kinds
    assert kinds["Bash"] == "shell"
    assert kinds["Write"] == kinds["Edit"] == "file_write"
    assert kinds["Read"] == kinds["Grep"] == kinds["Glob"] == "file_read"
    assert kinds["WebFetch"] == "web"


def test_missing_tool_name_raises_without_content() -> None:
    with pytest.raises(ValueError) as exc:
        io("claude-code").parse(fx("claude-code", "no_tool"))
    assert "tool" in str(exc.value)
    for name in ("codex", "cursor", "grok-build", "hermes", "openclaw", "generic"):
        with pytest.raises(ValueError):
            io(name).parse({"session_id": "s", "cwd": "/x"})
    with pytest.raises(ValueError):
        io("generic").parse([])  # type: ignore[arg-type]


def test_codex_parse() -> None:
    call = io("codex").parse(fx("codex", "shell"))
    assert call == ToolCall("codex", "Bash", "shell", {"command": "git status"}, "cx-1", "/work/proj", None, "PreToolUse")
    patch = io("codex").parse(fx("codex", "apply_patch"))
    assert patch.kind == "file_write"
    assert patch.attended is None  # only Claude Code sets attended


def test_cursor_shell() -> None:
    call = io("cursor").parse(fx("cursor", "before_shell"))
    assert call.kind == "shell"
    assert call.args == {"command": "rm -rf build"}
    assert call.cwd == "/work/proj"
    assert call.session_id == "conv-1"
    assert call.event == "beforeShellExecution"


def test_cursor_mcp_name_normalized() -> None:
    call = io("cursor").parse(fx("cursor", "before_mcp"))
    assert (call.tool, call.kind) == ("mcp__stripe__create_charge", "mcp")
    assert call.args == {"amount": 500}
    assert call.cwd == "/work/proj"


def test_cursor_pre_tool_use_by_name() -> None:
    call = io("cursor").parse(fx("cursor", "pre_tool_use"))
    assert (call.tool, call.kind) == ("Write", "file_write")


def test_cursor_never_reads_user_email() -> None:
    payload = fx("cursor", "before_shell")

    class Trap(dict):
        def __getitem__(self, k):  # pragma: no cover - failure path
            assert k != "user_email"
            return super().__getitem__(k)

        def get(self, k, default=None):
            assert k != "user_email"
            return super().get(k, default)

    io("cursor").parse(Trap(payload))
    call = io("cursor").parse(payload)
    assert "someone@example.com" not in repr(call)


def test_cursor_mcp_without_server_raises() -> None:
    payload = fx("cursor", "before_mcp")
    del payload["mcp_server_name"]
    with pytest.raises(ValueError):
        io("cursor").parse(payload)


def test_cursor_unknown_event_raises() -> None:
    with pytest.raises(ValueError):
        io("cursor").parse({"hook_event_name": "afterFileEdit", "conversation_id": "c"})


def test_grok_camel_and_snake() -> None:
    camel = io("grok-build").parse(fx("grok-build", "camel_bash"))
    assert camel == ToolCall("grok-build", "Bash", "shell", {"command": "npm test"}, "gk-1", "/work/proj", None, "PreToolUse")
    snake = io("grok-build").parse(fx("grok-build", "snake_edit"))
    assert (snake.tool, snake.kind, snake.session_id) == ("Edit", "file_write", "gk-2")


def test_hermes_in_process_and_shell_forms() -> None:
    a = io("hermes").parse(fx("hermes", "in_process"))
    assert (a.tool, a.kind, a.args, a.session_id, a.cwd) == ("Bash", "shell", {"command": "ls"}, "hm-1", None)
    assert io("hermes").parse(fx("hermes", "in_process_task_only")).session_id == "task-9"
    b = io("hermes").parse(fx("hermes", "shell"))
    assert (b.kind, b.args, b.session_id, b.cwd) == ("file_write", {"file_path": "/work/proj/a"}, "hm-2", "/work/proj")


def test_openclaw_parse() -> None:
    assert io("openclaw").parse(fx("openclaw", "exec")) == ToolCall(
        "openclaw", "exec", "shell", {"command": "ls"}, "oc-1", "/work/proj"
    )
    assert io("openclaw").parse(fx("openclaw", "web_fetch")).kind == "web"


def test_generic_parse() -> None:
    assert io("generic").parse(fx("generic", "call")) == ToolCall(
        "mytool", "Bash", "shell", {"command": "ls"}, "g-1", "/work/proj"
    )
    assert io("generic").parse({"tool": "x"}).harness == "generic"


def test_mcp_names_normalized_everywhere() -> None:
    for name, payload in (
        ("codex", {"tool_name": "mcp__github__create_issue", "tool_input": {}}),
        ("grok-build", {"toolName": "mcp__github__create_issue", "toolInput": {}}),
        ("hermes", {"tool_name": "mcp__github__create_issue", "args": {}}),
        ("openclaw", {"toolName": "mcp__github__create_issue", "params": {}}),
        ("generic", {"tool": "mcp__github__create_issue", "args": {}}),
    ):
        call = io(name).parse(payload)
        assert (call.tool, call.kind) == ("mcp__github__create_issue", "mcp"), name


# ---- usage ----------------------------------------------------------------


def test_codex_usage() -> None:
    ev = io("codex").parse_usage(fx("codex", "usage"))
    assert (ev.model, ev.input_tokens, ev.output_tokens) == ("gpt-5-codex", 1200, 340)
    assert io("codex").parse_usage(fx("codex", "usage_null")) is None
    assert io("codex").parse_usage({}) is None


def test_hermes_and_openclaw_usage() -> None:
    ev = io("hermes").parse_usage(fx("hermes", "usage"))
    assert (ev.model, ev.input_tokens, ev.output_tokens) == ("hermes-3", 900, 120)
    ev = io("openclaw").parse_usage(fx("openclaw", "usage"))
    assert (ev.input_tokens, ev.output_tokens) == (700, 80)
    assert io("hermes").parse_usage({"usage": None}) is None
    assert io("hermes").parse_usage({"usage": {"input_tokens": "x"}}) is None


# Hermes's post_api_request ``usage``: ``asdict(CanonicalUsage)`` without ``raw_usage``, plus
# ``prompt_tokens``/``total_tokens`` (``agent/api_request_hooks.py``). Its ``input_tokens``
# excludes cache reads and writes (``agent/usage_pricing.py``).
HERMES_SUMMARY = {
    "input_tokens": 1200,
    "output_tokens": 300,
    "cache_read_tokens": 50000,
    "cache_write_tokens": 4000,
    "reasoning_tokens": 120,
    "request_count": 1,
    "cache_write_by_ttl": (("5m", 4000),),
    "prompt_tokens": 55200,
    "total_tokens": 55500,
}


def test_hermes_usage_counts_cache_tokens_at_the_input_rate() -> None:
    ev = io("hermes").parse_usage({"model": "claude-sonnet-4-6", "usage": HERMES_SUMMARY})
    assert (ev.input_tokens, ev.output_tokens) == (1200 + 50000 + 4000, 300)


def test_hermes_usage_ignores_bad_cache_counts() -> None:
    usage = dict(HERMES_SUMMARY, cache_read_tokens="x", cache_write_tokens=-5, prompt_tokens=None)
    ev = io("hermes").parse_usage({"usage": usage})
    assert (ev.input_tokens, ev.output_tokens) == (1200, 300)


def test_no_usage_for_other_harnesses() -> None:
    for name in ("claude-code", "cursor", "grok-build", "generic"):
        assert io(name).parse_usage({"usage": {"input_tokens": 1, "output_tokens": 1}}) is None


# ---- render ---------------------------------------------------------------

def _approve_text(msg: str = APPROVE.message) -> str:
    return (
        f"Needs approval: {msg} To allow this exact call once, "
        "ask the user to run: agentsentinel-runtime allow-once abc123"
    )


@pytest.mark.parametrize("name", ["claude-code", "codex"])
def test_claude_codex_render(name: str) -> None:
    h = io(name)
    # Allow is "no opinion": the harness's own permission flow still runs.
    assert h.render(ALLOW) == ("", 0)
    assert h.render(dataclasses.replace(ALLOW, warnings=["w1", "w2"])) == ("", 0)
    out, code = h.render(DENY)
    assert code == 0
    spec = json.loads(out)["hookSpecificOutput"]
    assert (spec["permissionDecision"], spec["permissionDecisionReason"]) == ("deny", DENY.message)


def test_claude_ask_and_codex_allow_once() -> None:
    out, code = io("claude-code").render(APPROVE)
    assert code == 0
    spec = json.loads(out)["hookSpecificOutput"]
    assert (spec["permissionDecision"], spec["permissionDecisionReason"]) == ("ask", APPROVE.message)
    with pytest.raises(ValueError):
        io("codex").render(APPROVE)
    out, code = io("codex").render(APPROVE, allow_once_id="abc123")
    spec = json.loads(out)["hookSpecificOutput"]
    assert code == 0
    assert spec["permissionDecision"] == "deny"
    assert spec["permissionDecisionReason"] == _approve_text()


def test_cursor_render() -> None:
    h = io("cursor")
    # failClosed Cursor hooks treat empty output as a failure: "no opinion" is an empty object.
    assert h.render(ALLOW) == ("{}", 0)
    out, code = h.render(DENY)
    body = json.loads(out)
    assert (code, body["permission"], body["user_message"], body["agent_message"]) == (0, "deny", DENY.message, DENY.message)
    mcp = h.parse(fx("cursor", "before_mcp"))
    shell = h.parse(fx("cursor", "before_shell"))
    assert json.loads(h.render(APPROVE, call=mcp)[0])["permission"] == "ask"
    for bad in (None, shell, h.parse(fx("cursor", "pre_tool_use"))):
        with pytest.raises(ValueError):
            h.render(APPROVE, call=bad)
    body = json.loads(h.render(APPROVE, allow_once_id="abc123", call=shell)[0])
    assert body["permission"] == "deny"
    assert body["agent_message"] == _approve_text()


def test_grok_render() -> None:
    h = io("grok-build")
    assert h.render(ALLOW) == ("", 0)
    out, code = h.render(DENY)
    assert (json.loads(out), code) == ({"decision": "deny", "reason": DENY.message}, 2)
    with pytest.raises(ValueError):
        h.render(APPROVE)
    out, code = h.render(APPROVE, allow_once_id="abc123")
    assert (json.loads(out), code) == ({"decision": "deny", "reason": _approve_text()}, 2)


def test_hermes_render() -> None:
    h = io("hermes")
    assert h.render(ALLOW) == ("", 0)
    assert (json.loads(h.render(DENY)[0]), h.render(DENY)[1]) == ({"action": "block", "message": DENY.message}, 0)
    call = ToolCall("hermes", "terminal", "shell", {"command": "deploy"}, None, None)
    assert json.loads(h.render(APPROVE, call=call)[0]) == {
        "action": "approve",
        "message": APPROVE.message,
        "rule_key": "agentsentinel:deploy:terminal",
    }
    # Without the call the tool is unknown: no rule_key, so Hermes scopes "always" to the tool itself.
    assert json.loads(h.render(APPROVE)[0]) == {"action": "approve", "message": APPROVE.message}


@pytest.mark.parametrize("name", ["openclaw", "generic"])
def test_openclaw_generic_render(name: str) -> None:
    h = io(name)
    for d in (ALLOW, DENY, APPROVE):
        out, code = h.render(d)
        assert code == 0
        body = json.loads(out)
        assert body == d.to_json()
        assert set(body) == {"decision", "reason_code", "message", "rule_id", "limit", "remaining", "next_step", "warnings"}


def test_supports_ask() -> None:
    def call(name: str, **kw) -> ToolCall:
        return ToolCall(name, "x", kw.pop("kind", "shell"), **kw)

    assert io("claude-code").supports_ask(call("claude-code"))
    assert io("hermes").supports_ask(call("hermes"))
    assert io("openclaw").supports_ask(call("openclaw"))
    assert io("generic").supports_ask(call("generic"))
    assert not io("codex").supports_ask(call("codex"))
    assert not io("grok-build").supports_ask(call("grok-build"))
    cursor = io("cursor")
    assert cursor.supports_ask(cursor.parse(fx("cursor", "before_mcp")))
    assert not cursor.supports_ask(cursor.parse(fx("cursor", "before_shell")))
    assert not cursor.supports_ask(cursor.parse(fx("cursor", "pre_tool_use")))


def test_render_never_leaks_args_or_email() -> None:
    call = io("cursor").parse(fx("cursor", "before_shell"))
    out = io("cursor").render(DENY)[0]
    assert "rm -rf" not in out and call.args["command"] not in out


# ---- allow-once -----------------------------------------------------------


@pytest.fixture
def state(monkeypatch, tmp_path):
    monkeypatch.setenv("AGENTSENTINEL_STATE_DIR", str(tmp_path / "state"))
    return tmp_path / "state"


def test_args_digest_is_canonical() -> None:
    d = allow_once.args_digest({"b": 1, "a": "é"})
    assert d == allow_once.args_digest({"a": "é", "b": 1})
    assert len(d) == 64 and d == d.lower()
    assert d != allow_once.args_digest({"a": "é", "b": 2})


def test_allow_once_consumed_once(state) -> None:
    digest = allow_once.args_digest({"command": "deploy prod"})
    token = allow_once.issue("Bash", digest, NOW)
    assert len(token) == 6
    assert allow_once.approve(token, NOW) == "Bash"
    assert allow_once.consume("Bash", digest, NOW + timedelta(seconds=5)) is True
    assert allow_once.consume("Bash", digest, NOW + timedelta(seconds=6)) is False


def test_allow_once_expires_after_ten_minutes(state) -> None:
    digest = allow_once.args_digest({"x": 1})
    token = allow_once.issue("Bash", digest, NOW)
    assert allow_once.approve(token, NOW) == "Bash"
    assert allow_once.consume("Bash", digest, NOW + timedelta(minutes=10, seconds=1)) is False
    token = allow_once.issue("Bash", digest, NOW)
    allow_once.approve(token, NOW)
    assert allow_once.consume("Bash", digest, NOW + timedelta(minutes=9, seconds=59)) is True


def test_allow_once_wrong_digest_or_tool(state) -> None:
    digest = allow_once.args_digest({"x": 1})
    allow_once.approve(allow_once.issue("Bash", digest, NOW), NOW)
    assert allow_once.consume("Bash", allow_once.args_digest({"x": 2}), NOW) is False
    assert allow_once.consume("Write", digest, NOW) is False
    assert allow_once.consume("Bash", digest, NOW) is True


def test_allow_once_prunes_and_stores_no_args(state) -> None:
    allow_once.issue("Bash", allow_once.args_digest({"secret": "hunter2"}), NOW)
    allow_once.issue("Bash", allow_once.args_digest({"y": 1}), NOW + timedelta(minutes=11))
    text = (state / "allow_once.json").read_text()
    assert "hunter2" not in text
    assert len(json.loads(text)["tokens"]) == 1
    assert oct((state / "allow_once.json").stat().st_mode & 0o777) == "0o600"


def test_allow_once_unreadable_file_is_empty(state) -> None:
    state.mkdir(parents=True)
    (state / "allow_once.json").write_text("{not json")
    digest = allow_once.args_digest({"x": 1})
    assert allow_once.consume("Bash", digest, NOW) is False
    allow_once.approve(allow_once.issue("Bash", digest, NOW), NOW)
    assert allow_once.consume("Bash", digest, NOW) is True


def test_allow_once_missing_file(state) -> None:
    assert allow_once.consume("Bash", "0" * 64, NOW) is False


def test_unapproved_token_is_never_granted(state) -> None:
    digest = allow_once.args_digest({"x": 1})
    allow_once.issue("Bash", digest, NOW)
    assert allow_once.consume("Bash", digest, NOW) is False
    assert allow_once.consume("Bash", digest, NOW) is False


def test_approve_unknown_or_expired_is_none(state) -> None:
    digest = allow_once.args_digest({"x": 1})
    assert allow_once.approve("zzzzzz", NOW) is None
    token = allow_once.issue("Bash", digest, NOW)
    assert allow_once.approve("zzzzzz", NOW) is None
    assert allow_once.approve(token, NOW + timedelta(minutes=11)) is None
    assert allow_once.consume("Bash", digest, NOW) is False


def test_ledger_and_allow_once_share_one_digest() -> None:
    from agentsentinel_local import ledger

    args = {"text": "héllo \u2603", "n": 1}
    assert ledger.args_digest(args) == allow_once.args_digest(args)
    assert ledger.args_digest is allow_once.args_digest


# ---- kind inference (R26) -------------------------------------------------


def test_unknown_tools_infer_kind_from_args() -> None:
    claude = io("claude-code")
    assert claude.parse({"tool_name": "RunIt", "tool_input": {"command": "ls"}}).kind == "shell"
    assert claude.parse({"tool_name": "RunIt", "tool_input": {"cmd": "ls"}}).kind == "shell"
    assert claude.parse({"tool_name": "Save", "tool_input": {"path": "/a", "content": "x"}}).kind == "file_write"
    assert claude.parse({"tool_name": "Save", "tool_input": {"filename": "a", "patch": "x"}}).kind == "file_write"
    assert claude.parse({"tool_name": "Save", "tool_input": {"target": "a", "text": "x"}}).kind == "file_write"
    assert claude.parse({"tool_name": "Look", "tool_input": {"path": "/a"}}).kind == "other"
    assert claude.parse({"tool_name": "Look", "tool_input": {}}).kind == "other"
    # known names are not overridden by inference
    assert claude.parse({"tool_name": "Read", "tool_input": {"command": "x"}}).kind == "file_read"


def test_hermes_and_cursor_builtin_names() -> None:
    kinds = io("hermes").tool_kinds
    assert (kinds["terminal"], kinds["write_file"], kinds["patch"]) == ("shell", "file_write", "file_write")
    assert (kinds["read_file"], kinds["search_files"]) == ("file_read", "file_read")
    assert io("cursor").parse({"hook_event_name": "preToolUse", "tool_name": "Shell", "tool_input": {}}).kind == "shell"


# ---- issue reuse ----------------------------------------------------------


def test_issue_reuses_live_pending_token(state) -> None:
    digest = allow_once.args_digest({"x": 1})
    first = allow_once.issue("Bash", digest, NOW)
    assert allow_once.issue("Bash", digest, NOW + timedelta(minutes=1)) == first
    assert len(json.loads((state / "allow_once.json").read_text())["tokens"]) == 1
    other = allow_once.issue("Bash", allow_once.args_digest({"x": 2}), NOW)
    assert other != first
    expired = allow_once.issue("Bash", digest, NOW + timedelta(minutes=11))
    assert allow_once.approve(first, NOW + timedelta(minutes=11)) is None
    assert allow_once.approve(expired, NOW + timedelta(minutes=11)) == "Bash"


def test_allow_once_reason_has_no_doubled_period() -> None:
    from agentsentinel_local.harness._common import allow_once_reason

    assert ".." not in allow_once_reason("Approval needed: Bash would deploy (deploy).", "abc123")
    assert allow_once_reason("Needs a human", "abc123").startswith("Needs approval: Needs a human. To allow")
