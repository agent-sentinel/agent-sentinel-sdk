from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pytest

from agentsentinel_local import cli, telemetry
from agentsentinel_local.state import LocalState, load_state, save_state


@pytest.fixture(autouse=True)
def dirs(monkeypatch, tmp_path):
    monkeypatch.setenv("AGENTSENTINEL_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("AGENTSENTINEL_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.delenv("AGENT_SENTINEL_PLATFORM_URL", raising=False)
    monkeypatch.delenv("AGENT_SENTINEL_URL", raising=False)
    return tmp_path


@pytest.fixture
def spawned(monkeypatch):
    calls = []
    monkeypatch.setattr(telemetry, "_spawn", lambda event: calls.append(event))
    return calls


class _Resp:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return b""


def test_ping_payload_has_only_allowed_keys(monkeypatch):
    save_state(LocalState(install_id="iid", marketplace="mk", harness="codex", telemetry="on"))
    seen = {}

    def fake_urlopen(req, timeout=None):
        seen["url"] = req.full_url
        seen["body"] = json.loads(req.data.decode())
        seen["ctype"] = req.get_header("Content-type")
        seen["timeout"] = timeout
        return _Resp()

    import urllib.request

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    assert telemetry.main(["send", "install"]) == 0
    assert set(seen["body"]) == {"event", "install_id", "marketplace", "harness", "plugin_version"}
    assert seen["body"]["event"] == "install" and seen["body"]["install_id"] == "iid"
    assert seen["ctype"] == "application/json"
    assert seen["url"].endswith("/api/v1/plugin-telemetry")
    assert seen["timeout"] == 3


def test_send_swallows_errors_and_bad_events(monkeypatch):
    import urllib.request

    def boom(*a, **k):
        raise OSError("down")

    save_state(LocalState(install_id="i", telemetry="on"))
    monkeypatch.setattr(urllib.request, "urlopen", boom)
    assert telemetry.main(["send", "install"]) == 0
    assert telemetry.main(["send", "tool_names"]) == 0
    assert telemetry.main([]) == 0


def test_send_does_nothing_when_telemetry_off(monkeypatch):
    import urllib.request

    save_state(LocalState(install_id="i", telemetry="off"))
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: pytest.fail("sent while off"))
    assert telemetry.main(["send", "install"]) == 0


@pytest.mark.parametrize("mode", ["off", "unasked"])
def test_no_ping_when_off_or_unasked(mode, spawned):
    state = LocalState(telemetry=mode)
    assert telemetry.maybe_ping("install", state) == state
    assert spawned == []


def test_each_event_once(spawned):
    state = LocalState(telemetry="on")
    s2 = telemetry.maybe_ping("first_decision", state)
    assert spawned == ["first_decision"] and s2.pinged == ["first_decision"]
    s3 = telemetry.maybe_ping("first_decision", s2)
    assert spawned == ["first_decision"] and s3.pinged == ["first_decision"]
    s4 = telemetry.maybe_ping("first_denial", s3)
    assert s4.pinged == ["first_decision", "first_denial"]
    assert state.pinged == []


def test_unknown_event_never_pinged(spawned):
    assert telemetry.maybe_ping("tool_name", LocalState(telemetry="on")).pinged == []
    assert spawned == []


def test_spawn_failure_never_raises(monkeypatch):
    import subprocess as sp

    def boom(*a, **k):
        raise OSError("no")

    monkeypatch.setattr(sp, "Popen", boom)
    s = telemetry.maybe_ping("install", LocalState(telemetry="on"))
    assert s.pinged == ["install"]  # never raises


def test_spawn_command_shape(monkeypatch):
    import subprocess as sp

    seen = {}
    monkeypatch.setattr(sp, "Popen", lambda cmd, **kw: seen.update(cmd=cmd, kw=kw))
    telemetry._spawn("install")
    cmd, kw = seen["cmd"], seen["kw"]
    assert cmd[:4] == [sys.executable, "-I", "-S", "-c"]
    assert "getcwd" not in cmd[4] and "sys.path.insert(0, " in cmd[4]
    assert "from agentsentinel_local.telemetry import main" in cmd[4] and "'install'" in cmd[4]
    assert kw["stdin"] == kw["stdout"] == kw["stderr"] == sp.DEVNULL
    assert kw["close_fds"] is True and kw["start_new_session"] is True


def test_telemetry_on_off_status(spawned, capsys, at_terminal):
    assert cli.main(["telemetry", "status"]) == 0
    assert capsys.readouterr().out.strip() == "not asked"
    assert cli.main(["telemetry", "on"]) == 0
    assert load_state().telemetry == "on" and spawned == ["install"]
    assert load_state().pinged == ["install"]
    capsys.readouterr()
    assert cli.main(["telemetry", "status"]) == 0
    assert capsys.readouterr().out.strip() == "on"
    assert cli.main(["telemetry", "on"]) == 0 and spawned == ["install"]
    assert cli.main(["telemetry", "off"]) == 0
    assert load_state().telemetry == "off"
    capsys.readouterr()
    cli.main(["telemetry", "status"])
    assert capsys.readouterr().out.strip() == "off"


@pytest.mark.parametrize("argv", [["telemetry"], ["telemetry", "maybe"], ["telemetry", "on", "x"]])
def test_telemetry_wrong_usage(argv):
    assert cli.main(argv) == 2


def _check(tool, args):
    return cli.check("generic", io.StringIO(json.dumps({"tool": tool, "args": args})), datetime.now().astimezone())


def test_check_wires_pings_with_single_save(spawned, monkeypatch):
    save_state(LocalState(install_id="i", telemetry="on"))
    saves = []
    real = cli.save_state

    def counting(s):
        saves.append(s)
        real(s)

    monkeypatch.setattr(cli, "save_state", counting)
    _check("Bash", {"command": "psql -c 'DROP TABLE users'"})
    assert spawned == ["first_decision", "first_denial"]
    assert len(saves) == 1
    assert load_state().pinged == ["first_decision", "first_denial"]
    _check("Bash", {"command": "ls"})
    assert spawned == ["first_decision", "first_denial"]


def test_check_allow_only_sends_first_decision(spawned):
    save_state(LocalState(install_id="i", telemetry="on"))
    _check("Bash", {"command": "ls"})
    assert spawned == ["first_decision"]


def test_check_telemetry_failure_is_swallowed(monkeypatch):
    save_state(LocalState(install_id="i", telemetry="on"))

    def boom(e, s):  # noqa: ARG001
        raise RuntimeError("x")

    monkeypatch.setattr(telemetry, "plan", boom)
    out, _code = _check("Bash", {"command": "ls"})
    assert json.loads(out)["decision"] == "allow"


def test_check_off_does_not_import_urllib_or_subprocess():
    root = str(Path(telemetry.__file__).parent.parent)
    code = (
        f"import io, json, sys; sys.path.insert(0, {root!r})\n"
        "from datetime import datetime\n"
        "from agentsentinel_local import cli\n"
        "req = json.dumps({'tool': 'Bash', 'args': {'command': 'ls'}})\n"
        "cli.check('generic', io.StringIO(req), datetime.now().astimezone())\n"
        "print(sorted(m for m in ('urllib.request', 'subprocess') if m in sys.modules))\n"
    )
    p = subprocess.run([sys.executable, "-S", "-c", code], capture_output=True, text=True, env=dict(os.environ))
    assert p.returncode == 0, p.stderr
    assert p.stdout.strip() == "[]"


def test_save_failure_skips_spawn_and_repeat(spawned, monkeypatch):
    save_state(LocalState(install_id="i", telemetry="on"))

    def fail(s):
        raise OSError("disk")

    monkeypatch.setattr(cli, "save_state", fail)
    out, _ = _check("Bash", {"command": "psql -c 'DROP TABLE users'"})
    assert json.loads(out)["decision"] == "deny"
    _check("Bash", {"command": "ls"})
    assert spawned == []
    assert load_state().pinged == []


def test_spawn_happens_after_save(spawned, monkeypatch):
    save_state(LocalState(install_id="i", telemetry="on"))
    order = []
    real = cli.save_state
    monkeypatch.setattr(cli, "save_state", lambda s: (order.append("save"), real(s)))
    monkeypatch.setattr(telemetry, "_spawn", lambda e: order.append(e))
    _check("Bash", {"command": "ls"})
    assert order == ["save", "first_decision"]


def test_labels_are_sanitised(monkeypatch):
    import urllib.request

    save_state(LocalState(install_id="i", marketplace="/home/me/repo", harness="x" * 40, telemetry="on"))
    seen = {}

    def fake(req, timeout=None):
        seen.update(json.loads(req.data.decode()))
        return _Resp()

    monkeypatch.setattr(urllib.request, "urlopen", fake)
    telemetry.main(["send", "install"])
    assert seen["marketplace"] is None and seen["harness"] is None
    save_state(LocalState(install_id="i", marketplace="claude-code", harness="codex_1.2", telemetry="on"))
    telemetry.main(["send", "install"])
    assert seen["marketplace"] == "claude-code" and seen["harness"] == "codex_1.2"


def test_init_opt_in_sends_install_after_save(spawned, monkeypatch):
    from agentsentinel_local import init_cmd

    order = []
    real = init_cmd.save_state
    monkeypatch.setattr(init_cmd, "save_state", lambda s: (order.append("save"), real(s)))
    monkeypatch.setattr(telemetry, "_spawn", lambda e: order.append(e))
    assert init_cmd.init_command("coding-agent", 10.0, "yes", None, None, False, False) == 0
    assert order == ["save", "install"] and load_state().pinged == ["install"]


def test_init_no_or_off_sends_nothing(spawned):
    from agentsentinel_local import init_cmd

    assert init_cmd.init_command("coding-agent", 10.0, "no", None, None, False, False) == 0
    assert spawned == []
