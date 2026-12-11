"""Fail rule (engine.fail_decision): the sign-in key stays unreadable, and its hint runs the local doctor."""
from __future__ import annotations

import io
import json
import sys
from datetime import datetime

import pytest

from agentsentinel_local import cli, naming, requesters
from agentsentinel_local.call import ToolCall
from agentsentinel_local.engine import fail_decision


@pytest.fixture(autouse=True)
def dirs(monkeypatch, tmp_path):
    monkeypatch.setenv("AGENTSENTINEL_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("AGENTSENTINEL_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("AGENTSENTINEL_PLATFORM_URL", "http://127.0.0.1:9")
    return tmp_path


def _read(path, tool="Read", kind="file_read", key="file_path", cwd=None):
    return ToolCall("claude-code", tool, kind, {key: path}, cwd=cwd)


@pytest.mark.parametrize(
    "spelling",
    [
        "{cfg}/key",
        "{cfg}//key",
        "{cfg}/./key",
        "{cfg}/sub/../key",
        "{cfg}",
        "{cfg}/",
        "{cfg}/*",
        "~/.config/agentsentinel/key",
        "/home/someone/.config/agentsentinel/key",
        "/HOME/U/.CONFIG/AGENTSENTINEL/KEY",
        "C:\\Users\\u\\AppData\\Roaming\\agentsentinel\\key",
    ],
)
def test_broken_policy_read_of_key_denied(dirs, spelling):
    cfg = str(dirs / "cfg")
    d = fail_decision(_read(spelling.format(cfg=cfg)), "policy unreadable")
    assert d.decision == "deny" and d.reason_code == "evaluation_failed"


def test_broken_policy_web_and_nested_key_reference_denied(dirs):
    key = str(dirs / "cfg" / "key")
    assert fail_decision(_read("file://" + key, "WebFetch", "web", "url"), "E").decision == "deny"
    nested = ToolCall("claude-code", "Read", "file_read", {"paths": [{"p": key}]})
    assert fail_decision(nested, "E").decision == "deny"


def test_broken_policy_search_rooted_in_config_dir_denied(dirs):
    call = ToolCall("claude-code", "Glob", "file_read", {"pattern": "*", "path": str(dirs / "cfg")})
    assert fail_decision(call, "E").decision == "deny"
    assert fail_decision(_read("key", key="pattern", tool="Glob", cwd=str(dirs / "cfg")), "E").decision == "deny"


def test_broken_policy_plain_reads_still_allowed(dirs):
    for path in ("/etc/hosts", str(dirs / "cfg" / "policy.yaml"), "/repo/keys/key.txt", "/repo/agentsentinel/keyring"):
        d = fail_decision(_read(path), "E")
        assert d.decision == "allow" and d.warnings, path


def test_secret_read_matcher_crash_falls_back_to_a_crude_match(monkeypatch):
    from agentsentinel_local import detectors

    def boom(*_a, **_k):
        raise RuntimeError("x")

    monkeypatch.setattr(detectors, "secret_read", boom)
    assert fail_decision(_read("/h/.config/agentsentinel/key"), "E").decision == "deny"
    assert fail_decision(_read("/etc/hosts"), "E").decision == "allow"


def test_broken_policy_key_read_denied_through_check(dirs):
    (dirs / "cfg").mkdir()
    (dirs / "cfg" / "policy.yaml").write_text("deny: [oops\n")
    now = datetime.now().astimezone()
    key = {"tool_name": "Read", "tool_input": {"file_path": str(dirs / "cfg" / "key")}}
    out, _code = cli.check("claude-code", io.StringIO(json.dumps(key)), now)
    assert json.loads(out)["hookSpecificOutput"]["permissionDecision"] == "deny"
    plain = {"tool_name": "Read", "tool_input": {"file_path": "/etc/hosts"}}
    out, _code = cli.check("claude-code", io.StringIO(json.dumps(plain)), now)
    assert "permissionDecision" not in out  # allowed (with a warning)


# ---- doctor hint ---------------------------------------------------------------------------


def test_fail_hint_names_the_local_doctor_with_harness():
    d = fail_decision(ToolCall("codex", "Bash", "shell", {"command": "ls"}), "E")
    assert d.message.endswith("Run: agentsentinel-runtime doctor --local --harness codex")
    assert fail_decision(None, "E").message.endswith("Run: agentsentinel-runtime doctor --local")


def test_fail_hint_under_a_harness_command_is_plain_doctor():
    previous = naming.use("openclaw agentsentinel")
    try:
        d = fail_decision(ToolCall("openclaw", "exec", "shell", {"command": "ls"}), "E")
    finally:
        naming.use(previous)
    assert d.message.endswith("Run: openclaw agentsentinel doctor")


def test_doctor_command_drops_an_odd_harness_name():
    assert naming.doctor_command("x; rm -rf /") == "agentsentinel-runtime doctor --local"


# ---- the requester note after the answer -----------------------------------------------------


def _ls_stdin(monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({"tool": "Bash", "args": {"command": "ls"}})))


def test_requester_import_failure_prints_one_answer(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "agentsentinel_local.requesters", None)  # the import raises
    monkeypatch.delattr(sys.modules["agentsentinel_local"], "requesters", raising=False)
    _ls_stdin(monkeypatch)
    assert cli._hook("check", ["--harness", "generic"]) == 0
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == 1 and json.loads(out[0])["decision"] == "allow"


def test_requester_note_raising_prints_one_answer(monkeypatch, capsys):
    def boom(_find):
        raise RuntimeError("x")

    monkeypatch.setattr(requesters, "note_hook_requester", boom)
    _ls_stdin(monkeypatch)
    assert cli._hook("check", ["--harness", "generic"]) == 0
    assert len(capsys.readouterr().out.strip().splitlines()) == 1


# ---- requesters file robustness -------------------------------------------------------------


def _write_agents(dirs, text):
    (dirs / "state").mkdir(exist_ok=True)
    (dirs / "state" / "agents.json").write_text(text, encoding="utf-8")


def test_requesters_ignore_non_ascii_digit_keys(dirs):
    now = 1_000_000.0
    _write_agents(dirs, json.dumps({"²": now, "\u0661\u0662": now, "42": now}))
    assert requesters.recent(now) == {42}


def test_requesters_deep_nesting_is_empty(dirs):
    _write_agents(dirs, "[" * 100000 + "]" * 100000)
    assert requesters.recent() == set()
    requesters.note(4242)  # never raises


def test_requesters_recent_never_raises(monkeypatch):
    monkeypatch.setattr(requesters, "_load", lambda: {"x": "y"})
    assert requesters.recent() == set()
