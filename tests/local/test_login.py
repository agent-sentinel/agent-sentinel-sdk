from __future__ import annotations

import os
import stat

import pytest
from fakeplatform import FakePlatform

from agentsentinel_local import cli, paths
from agentsentinel_local.state import LocalState, load_state, save_state

DEVICE = "/api/v1/cli/device"
TOKEN = "/api/v1/cli/device/token"
CODE = {
    "device_code": "DEVICE-CODE-SECRET",
    "user_code": "ABCD-EFGH",
    "verification_uri": "https://console.example/cli",
    "verification_uri_complete": "https://console.example/cli?code=ABCD-EFGH",
    "interval": 5,
    "expires_in": 600,
}
KEY = "as_live_super_secret_key"


@pytest.fixture(autouse=True)
def dirs(monkeypatch, tmp_path):
    monkeypatch.setenv("AGENTSENTINEL_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("AGENTSENTINEL_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.delenv("AGENT_SENTINEL_URL", raising=False)
    return tmp_path


@pytest.fixture
def platform(monkeypatch):
    from agentsentinel_local import hosted

    fake = FakePlatform().start()
    monkeypatch.setenv("AGENT_SENTINEL_PLATFORM_URL", fake.url)
    hosted.sleeps = []
    monkeypatch.setattr(hosted, "_sleep", lambda s: hosted.sleeps.append(s))
    yield fake
    fake.stop()


def _opened(monkeypatch):
    urls = []
    import webbrowser

    monkeypatch.setattr(webbrowser, "open", lambda url, *a, **k: urls.append(url) or True)
    return urls


def test_login_happy_path_writes_key_600_and_prints_no_key(platform, capsys, monkeypatch):
    urls = _opened(monkeypatch)
    save_state(LocalState(install_id="inst-1", telemetry="off", marketplace="mkt-a", harness="codex"))
    platform.on("POST", DEVICE, (200, CODE))
    platform.on("POST", TOKEN, (428, {"detail": "authorization_pending"}), (200, {"api_key": KEY, "org_name": "Acme"}))
    assert cli.main(["login"]) == 0
    out = capsys.readouterr()
    assert "Signed in to Acme. Approvals now go to AgentSentinel." in out.out
    assert "ABCD-EFGH" in out.out
    assert KEY not in out.out + out.err
    assert "DEVICE-CODE-SECRET" not in out.out + out.err
    key_path = paths.config_dir() / "key"
    import json as _json

    assert _json.loads(key_path.read_text()) == {"key": KEY, "origin": platform.url}
    if os.name == "posix":
        assert stat.S_IMODE(key_path.stat().st_mode) == 0o600
    state = load_state()
    assert state.signed_in is True and state.org_name == "Acme"
    assert urls == [CODE["verification_uri_complete"]]
    body = platform.requests[0]["body"]
    assert body["install_id"] == "inst-1" and body["harness"] == "codex" and body["marketplace"] == "mkt-a"
    import re

    assert re.fullmatch(r"[A-Za-z0-9._ -]{1,64}", body["hostname"])
    assert platform.requests[0]["headers"]["User-Agent"].startswith("agentsentinel-plugin/")
    assert platform.requests[1]["body"] == {"device_code": "DEVICE-CODE-SECRET"}


def test_no_browser_flag(platform, capsys, monkeypatch):
    urls = _opened(monkeypatch)
    platform.on("POST", DEVICE, (200, CODE))
    platform.on("POST", TOKEN, (200, {"api_key": KEY, "org_name": "Acme"}))
    assert cli.main(["login", "--no-browser"]) == 0
    assert urls == []
    assert "https://console.example/cli" in capsys.readouterr().out


def test_hostname_is_sanitised(platform, monkeypatch):
    import socket

    from agentsentinel_local import hosted

    monkeypatch.setattr(socket, "gethostname", lambda: "bob's laptop/é" + "x" * 100)
    _opened(monkeypatch)
    platform.on("POST", DEVICE, (200, CODE))
    platform.on("POST", TOKEN, (200, {"api_key": KEY, "org_name": "Acme"}))
    cli.main(["login", "--no-browser"])
    name = platform.requests[0]["body"]["hostname"]
    import re

    assert re.fullmatch(r"[A-Za-z0-9._ -]{1,64}", name) and len(name) == 64
    assert hosted.hostname() == name


def test_invalid_state_labels_become_null(platform, monkeypatch):
    _opened(monkeypatch)
    save_state(LocalState(install_id="i", telemetry="off", marketplace="bad value!", harness="x" * 40))
    platform.on("POST", DEVICE, (200, CODE))
    platform.on("POST", TOKEN, (200, {"api_key": KEY, "org_name": "Acme"}))
    cli.main(["login", "--no-browser"])
    body = platform.requests[0]["body"]
    assert body["marketplace"] is None and body["harness"] is None


def test_429_adds_five_seconds(platform):
    from agentsentinel_local import hosted

    platform.on("POST", DEVICE, (200, CODE))
    platform.on(
        "POST",
        TOKEN,
        (428, {"detail": "authorization_pending"}),
        (429, {"detail": "anything"}),
        (428, {"detail": "authorization_pending"}),
        (200, {"api_key": KEY, "org_name": "Acme"}),
    )
    assert cli.main(["login", "--no-browser"]) == 0
    assert hosted.sleeps == [5, 5, 10, 10]


@pytest.mark.parametrize("status,word", [(410, "expired"), (403, "denied")])
def test_terminal_errors_exit_1(platform, capsys, status, word):
    platform.on("POST", DEVICE, (200, CODE))
    platform.on("POST", TOKEN, (status, {"detail": "x"}))
    assert cli.main(["login", "--no-browser"]) == 1
    err = capsys.readouterr().err.lower()
    assert word in err
    assert not (paths.config_dir() / "key").exists()
    assert load_state().signed_in is False
    assert "DEVICE-CODE-SECRET".lower() not in err


def test_gives_up_at_expires_in(platform, monkeypatch, capsys):
    from agentsentinel_local import hosted

    clock = [0.0]
    monkeypatch.setattr(hosted, "_monotonic", lambda: clock[0])
    monkeypatch.setattr(hosted, "_sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    platform.on("POST", DEVICE, (200, dict(CODE, expires_in=20)))
    platform.on("POST", TOKEN, (428, {"detail": "authorization_pending"}))
    assert cli.main(["login", "--no-browser"]) == 1
    assert "expired" in capsys.readouterr().err.lower()


def test_ctrl_c_exits_130_without_traceback(platform, monkeypatch, capsys):
    from agentsentinel_local import hosted

    def interrupt(seconds):
        raise KeyboardInterrupt

    monkeypatch.setattr(hosted, "_sleep", interrupt)
    platform.on("POST", DEVICE, (200, CODE))
    assert cli.main(["login", "--no-browser"]) == 130
    assert "Traceback" not in capsys.readouterr().err


def test_unreachable_platform_exits_1(monkeypatch, capsys):
    monkeypatch.setenv("AGENT_SENTINEL_PLATFORM_URL", "http://127.0.0.1:9")
    assert cli.main(["login", "--no-browser"]) == 1
    assert "could not reach" in capsys.readouterr().err.lower()


def test_logout_removes_key_and_state(capsys, at_terminal):
    cfg = paths.config_dir()
    cfg.mkdir(parents=True)
    (cfg / "key").write_text("secret\n")
    save_state(LocalState(install_id="i", telemetry="off", signed_in=True, org_name="Acme"))
    assert cli.main(["logout"]) == 0
    assert capsys.readouterr().out.strip() == "Signed out."
    assert not (cfg / "key").exists()
    state = load_state()
    assert state.signed_in is False and state.org_name is None
    # idempotent: a missing key file is fine
    assert cli.main(["logout"]) == 0


def test_login_refuses_a_non_https_remote_platform(monkeypatch, capsys):
    monkeypatch.setenv("AGENT_SENTINEL_PLATFORM_URL", "http://evil.example")
    assert cli.main(["login", "--no-browser"]) == 1
    assert "not https" in capsys.readouterr().err
    assert not (paths.config_dir() / "key").exists()


def test_login_saves_only_the_origin(platform, monkeypatch):
    import json as _json

    monkeypatch.setenv("AGENT_SENTINEL_PLATFORM_URL", platform.url + "/ignored/path/")
    platform.on("POST", "/ignored/path" + DEVICE, (200, CODE))
    platform.on("POST", "/ignored/path" + TOKEN, (200, {"api_key": KEY, "org_name": "Acme"}))
    assert cli.main(["login", "--no-browser"]) == 0
    assert _json.loads((paths.config_dir() / "key").read_text())["origin"] == platform.url


def test_login_removes_the_key_when_state_cannot_be_saved(platform, monkeypatch, capsys):
    from agentsentinel_local import hosted

    def boom(state):
        raise OSError("disk full")

    monkeypatch.setattr(hosted, "save_state", boom)
    platform.on("POST", DEVICE, (200, CODE))
    platform.on("POST", TOKEN, (200, {"api_key": KEY, "org_name": "Acme"}))
    assert cli.main(["login", "--no-browser"]) == 1
    assert not (paths.config_dir() / "key").exists()
    assert "Traceback" not in capsys.readouterr().err


def test_logout_survives_a_state_write_failure(monkeypatch, capsys, at_terminal):
    from agentsentinel_local import hosted

    cfg = paths.config_dir()
    cfg.mkdir(parents=True)
    (cfg / "key").write_text("x\n")

    def boom(state):
        raise OSError("read-only")

    monkeypatch.setattr(hosted, "save_state", boom)
    assert cli.main(["logout"]) == 1
    assert "Traceback" not in capsys.readouterr().err
    assert not (cfg / "key").exists()
