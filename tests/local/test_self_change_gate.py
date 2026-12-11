"""R61: logout and telemetry on|off need a person at an interactive terminal, not under an agent."""
from __future__ import annotations

import io
import json
import os
import sys

import pytest

from agentsentinel_local import cli, requesters
from agentsentinel_local.state import LocalState, load_state, save_state


@pytest.fixture(autouse=True)
def dirs(monkeypatch, tmp_path):
    monkeypatch.setenv("AGENTSENTINEL_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("AGENTSENTINEL_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.delenv("AGENTSENTINEL_HARNESS", raising=False)
    return tmp_path


SELF_CHANGES = [["logout"], ["telemetry", "on"], ["telemetry", "off"]]


@pytest.mark.parametrize("argv", SELF_CHANGES)
def test_non_interactive_is_refused(argv, capsys):
    save_state(LocalState(install_id="i", telemetry="unasked"))
    assert cli.main(argv) == 1
    assert capsys.readouterr().err.strip() == f"{' '.join(argv)} must be run by you in an interactive terminal."
    assert load_state().telemetry == "unasked"


@pytest.mark.parametrize("argv", [["telemetry", "status"], ["status"]])
def test_reading_needs_no_terminal(argv):
    assert cli.main(argv) == 0


@pytest.mark.parametrize("argv", SELF_CHANGES)
def test_refused_under_an_agent_that_had_a_call_checked(argv, monkeypatch, capsys):
    requesters.note(4242)
    monkeypatch.setattr(cli, "_is_interactive", lambda: True)
    monkeypatch.setattr(cli, "_ancestors", lambda pid: {4242, 1})
    assert cli.main(argv) == 1
    assert "interactive terminal" in capsys.readouterr().err


@pytest.mark.parametrize("argv", SELF_CHANGES)
def test_allowed_at_a_terminal_outside_any_agent(argv, monkeypatch, at_terminal):
    requesters.note(4242)
    monkeypatch.setattr(cli, "_ancestors", lambda pid: {77, 1})
    monkeypatch.setattr("agentsentinel_local.telemetry._spawn", lambda event: None)
    assert cli.main(argv) == 0


def test_unreadable_chain_falls_back_to_the_terminal_check(monkeypatch):
    requesters.note(4242)
    monkeypatch.setattr(cli, "_is_interactive", lambda: True)
    monkeypatch.setattr(cli, "_ancestors", lambda pid: None)
    assert cli.main(["telemetry", "off"]) == 0


def test_a_check_notes_its_requester(monkeypatch):
    monkeypatch.setattr(cli, "_requester_pid", lambda pid: 31337)
    payload = {"hook_event_name": "PreToolUse", "tool_name": "Read", "tool_input": {"file_path": "x"}}
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload)))
    monkeypatch.setattr(sys, "stdout", io.StringIO())
    assert cli.main(["check", "--harness", "claude-code"]) == 0
    assert 31337 in requesters.recent()


def test_note_refresh_ttl_and_cap(tmp_path):
    requesters.note(10, now=1000.0)
    path = tmp_path / "state" / "agents.json"
    first = path.stat().st_mtime_ns
    requesters.note(10, now=1000.0 + requesters.REFRESH / 2)  # recently noted: no write
    assert path.stat().st_mtime_ns == first
    assert requesters.recent(now=1000.0 + requesters.TTL - 1) == {10}
    assert requesters.recent(now=1000.0 + requesters.TTL + 1) == set()
    for pid in range(100, 100 + requesters.MAX_ENTRIES + 10):
        requesters.note(pid, now=2000.0 + pid)
    assert len(requesters.recent(now=2000.0 + 500)) == requesters.MAX_ENTRIES


@pytest.mark.parametrize("content", ["", "nonsense", "[]", '{"x": 1, "5": "a", "6": true, "7": 1.0}'])
def test_a_damaged_record_is_ignored(tmp_path, content):
    path = tmp_path / "state" / "agents.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    assert requesters.recent(now=1.0) <= {7}
    requesters.note(9, now=2.0)
    assert 9 in requesters.recent(now=3.0)


def test_note_never_raises(monkeypatch):
    monkeypatch.setenv("AGENTSENTINEL_STATE_DIR", "/proc/nonexistent/forbidden")
    requesters.note(5)
    requesters.note_hook_requester(lambda pid: 5)
    assert requesters.recent() == set()


def test_real_process_chain_includes_the_parent():
    chain = cli._ancestors(os.getpid())
    assert chain is None or os.getppid() in chain
