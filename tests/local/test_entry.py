from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from agentsentinel_local import entry

SCRIPT = str(Path(sys.executable).parent / "agentsentinel-runtime")


def _boom(argv):
    raise RuntimeError("install broken")


def test_fast_set():
    assert entry.FAST == {"check", "usage", "init", "ledger", "telemetry", "login", "logout", "status", "allow-once"}


def test_existing_commands_still_routed():
    p = subprocess.run([SCRIPT, "doctor", "--help"], capture_output=True, text=True, timeout=30)
    assert p.returncode == 0 and "doctor" in p.stdout.lower()


def test_help_lists_new_commands():
    p = subprocess.run([SCRIPT, "--help"], capture_output=True, text=True, timeout=30)
    assert p.returncode == 0
    for name in ("check", "usage", "init", "allow-once"):
        assert name in p.stdout


def test_main_crash_in_check_fails_closed(monkeypatch, capsys):
    import agentsentinel_local.cli as cli

    monkeypatch.setattr(cli, "main", _boom)
    assert entry.main(["check", "--harness", "generic"]) == 0
    assert json.loads(capsys.readouterr().out)["decision"] == "deny"


def test_main_crash_unknown_harness_exit_2(monkeypatch):
    import agentsentinel_local.cli as cli

    monkeypatch.setattr(cli, "main", _boom)
    assert entry.main(["check", "--harness", "nope"]) == 2


def test_main_crash_other_command_exit_1(monkeypatch):
    import agentsentinel_local.cli as cli

    monkeypatch.setattr(cli, "main", _boom)
    assert entry.main(["status"]) == 1


def _bad_harness():
    class Bad:
        name = "bad"

        def parse(self, raw):
            raise ValueError("x")

        def supports_ask(self, call):
            return True

        def render(self, decision, *, allow_once_id=None, call=None):
            raise RuntimeError("render is broken")

    return Bad()


def test_last_resort_render_failure_exits_2_without_traceback(monkeypatch, capsys):
    from agentsentinel_local import harness

    monkeypatch.setattr(harness, "get", lambda n: _bad_harness())
    assert entry.main(["check", "--harness", "generic"]) == 2
    cap = capsys.readouterr()
    assert cap.out == ""
    assert "AgentSentinel could not evaluate this action and blocked it." in cap.err
    assert "Traceback" not in cap.err


def test_usage_crash_is_silent_exit_0(monkeypatch, capsys):
    import agentsentinel_local.cli as cli

    monkeypatch.setattr(cli, "main", _boom)
    assert entry.main(["usage", "--harness", "generic"]) == 0
    cap = capsys.readouterr()
    assert cap.out == "" and cap.err == ""
