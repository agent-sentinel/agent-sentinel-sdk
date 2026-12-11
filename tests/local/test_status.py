from __future__ import annotations

from datetime import datetime

import pytest

from agentsentinel_local import cli, presets, spend
from agentsentinel_local.state import LocalState, load_state, save_state


@pytest.fixture(autouse=True)
def dirs(monkeypatch, tmp_path):
    monkeypatch.setenv("AGENTSENTINEL_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("AGENTSENTINEL_STATE_DIR", str(tmp_path / "state"))
    return tmp_path


def _out(capsys, argv=("status",)):
    assert cli.main(list(argv)) == 0
    return capsys.readouterr().out.splitlines()


def test_status_defaults(capsys, tmp_path):
    lines = _out(capsys)
    pol = tmp_path / "cfg" / "policy.yaml"
    assert lines[0] == f"Policy: {pol} (missing — using coding-agent defaults)"
    assert lines[1] == "Preset: coding-agent"
    assert lines[2].startswith("Rules: ") and lines[2].endswith(" warn")
    assert lines[3] == "Spend today: US$0.00 of US$10.00"
    assert lines[4] == "Account: not signed in"
    assert lines[5] == "Telemetry: not asked"
    assert len(lines) == 6


def test_status_with_policy_signed_in(capsys, tmp_path):
    cfg = tmp_path / "cfg"
    cfg.mkdir(exist_ok=True)
    (cfg / "policy.yaml").write_text(presets.render("personal-agent", daily_cap_usd=5), encoding="utf-8")
    save_state(LocalState(install_id="i", telemetry="on", signed_in=True, org_name="Acme"))
    spend.record("x", 0, 0, 1.5, datetime.now().astimezone(), harness="codex")
    lines = _out(capsys)
    assert lines[0] == f"Policy: {cfg / 'policy.yaml'}"
    assert lines[1] == "Preset: personal-agent"
    assert "Spend today: US$1.50 of US$5.00" in lines
    assert "Account: signed in (Acme)" in lines
    assert lines[-1] == "Telemetry: on"


def test_status_disabled_builtins_listed(capsys, tmp_path):
    cfg = tmp_path / "cfg"
    cfg.mkdir(exist_ok=True)
    (cfg / "policy.yaml").write_text("preset: coding-agent\ndeny:\n  builtin: [sql-drop]\n", encoding="utf-8")
    lines = _out(capsys)
    rules = next(x for x in lines if x.startswith("Rules:"))
    assert "Disabled: " in rules
    disabled = rules.split("Disabled: ")[1]
    assert "sql-truncate" in disabled and "sql-drop" not in disabled.split(", ")


def test_status_shows_spend_disabled_reason(capsys, tmp_path):
    cfg = tmp_path / "cfg"
    cfg.mkdir(exist_ok=True)
    (cfg / "policy.yaml").write_text(presets.render("coding-agent", spend_enabled=False), encoding="utf-8")
    assert "Spend cap: off (turned off in policy)" in _out(capsys)
    (cfg / "policy.yaml").write_text(presets.render("coding-agent"), encoding="utf-8")
    off = "Spend cap: off (openclaw does not report token usage to plugins)"
    assert off in _out(capsys, ("status", "--harness", "openclaw"))
    save_state(LocalState(install_id="i", harness="openclaw"))
    assert off in _out(capsys)
    assert any(x.startswith("Spend today:") for x in _out(capsys, ("status", "--harness", "codex")))


def test_status_corrupt_spend_and_invalid_policy(capsys, tmp_path):
    day = spend._day_path(datetime.now().astimezone())
    day.parent.mkdir(parents=True)
    day.write_text("garbage", encoding="utf-8")
    assert f"Spend today: unreadable — delete {day} to reset today's spend" in _out(capsys)
    cfg = tmp_path / "cfg"
    cfg.mkdir(exist_ok=True)
    (cfg / "policy.yaml").write_text("preset: nope\n", encoding="utf-8")
    lines = _out(capsys)
    assert lines[0].startswith(f"Policy: {cfg / 'policy.yaml'} (invalid: ") and "nope" in lines[0]
    assert any(x.startswith("Account:") for x in lines)


FIRST = (
    "AgentSentinel is on ({} rules). Anonymous install counts are off; to help, run: "
    "agentsentinel-runtime telemetry on"
)


def test_first_run_prints_once_and_sets_off(capsys):
    assert _out(capsys, ("status", "--first-run")) == [FIRST.format("coding-agent")]
    assert load_state().telemetry == "off"
    assert _out(capsys, ("status", "--first-run")) == []


@pytest.mark.parametrize("name", ["claude-code", "codex", "grok-build"])
def test_first_run_is_a_user_visible_system_message_on_hook_harnesses(capsys, name):
    """Claude Code, Codex and Grok Build show a SessionStart ``systemMessage`` to the user."""
    import json

    lines = _out(capsys, ("status", "--first-run", "--harness", name))
    assert len(lines) == 1
    assert json.loads(lines[0]) == {"systemMessage": FIRST.format("coding-agent")}
    assert _out(capsys, ("status", "--first-run", "--harness", name)) == []


@pytest.mark.parametrize("name", ["hermes", "openclaw", "generic", "cursor"])
def test_first_run_stays_text_elsewhere(capsys, name):
    expected = FIRST.format("coding-agent")
    if name == "openclaw":  # the plugin offers the CLI as `openclaw agentsentinel`
        expected = expected.replace("agentsentinel-runtime", "openclaw agentsentinel")
    assert _out(capsys, ("status", "--first-run", "--harness", name)) == [expected]


def test_first_run_unknown_harness_is_a_usage_error(capsys):
    assert cli.main(["status", "--first-run", "--harness", "nope"]) == 2


def test_first_run_silent_when_asked(capsys):
    save_state(LocalState(install_id="i", telemetry="on"))
    assert _out(capsys, ("status", "--first-run")) == []
    assert load_state().telemetry == "on"


def test_first_run_never_raises(monkeypatch):
    def boom():
        raise RuntimeError("x")

    monkeypatch.setattr(cli, "load_state", boom)
    assert cli.main(["status", "--first-run"]) == 0


def test_first_run_save_failure_prints_nothing(capsys, monkeypatch):
    def fail(s):
        raise OSError("disk")

    monkeypatch.setattr(cli, "save_state", fail)
    assert cli.main(["status", "--first-run"]) == 0
    assert capsys.readouterr().out == ""
