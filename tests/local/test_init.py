from __future__ import annotations

import json
import os
import stat

import pytest

from agentsentinel_local import init_cmd, paths
from agentsentinel_local.init_cmd import init_command
from agentsentinel_local.policy import load_policy
from agentsentinel_local.state import LocalState, load_state, save_state


@pytest.fixture(autouse=True)
def cfg(monkeypatch, tmp_path):
    d = tmp_path / "cfg"
    monkeypatch.setenv("AGENTSENTINEL_CONFIG_DIR", str(d))
    return d


def _init(**kw):
    args = {
        "preset": "coding-agent",
        "daily_cap": 10.0,
        "telemetry": None,
        "marketplace": None,
        "harness": None,
        "force": False,
        "stdin_isatty": False,
    }
    args.update(kw)
    return init_command(**args)


posix = pytest.mark.skipif(os.name != "posix", reason="POSIX modes")


def test_init_writes_policy_and_state(cfg, capsys) -> None:
    assert _init(marketplace="claude-code", harness="claude-code", daily_cap=7) == 0
    policy_file = cfg / "policy.yaml"
    assert policy_file.exists()
    assert load_policy(policy_file).daily_cap_usd == 7.0
    state = json.loads((cfg / "local.json").read_text())
    assert state["marketplace"] == "claude-code" and state["harness"] == "claude-code"
    out = capsys.readouterr().out
    assert str(policy_file) in out
    if os.name == "posix":
        assert stat.S_IMODE(policy_file.stat().st_mode) == 0o600
        assert stat.S_IMODE((cfg / "local.json").stat().st_mode) == 0o600
        assert stat.S_IMODE(cfg.stat().st_mode) == 0o700


def test_init_refuses_overwrite_without_force(cfg, capsys) -> None:
    assert _init() == 0
    path = cfg / "policy.yaml"
    path.write_text("# mine\n", encoding="utf-8")
    assert _init() == 1
    assert path.read_text() == "# mine\n"
    assert f"{path} exists; use --force to replace it" in capsys.readouterr().err
    assert _init(force=True) == 0
    assert path.read_text() != "# mine\n"


def test_init_bad_arguments(cfg) -> None:
    assert _init(preset="nope") == 2
    assert _init(daily_cap=-1) == 2
    assert _init(daily_cap=float("nan")) == 2
    assert _init(telemetry="maybe") == 2
    assert not (cfg / "policy.yaml").exists()


def test_init_personal_preset(cfg) -> None:
    assert _init(preset="personal-agent") == 0
    assert load_policy(cfg / "policy.yaml").preset == "personal-agent"


def test_init_tty_asks_telemetry_once(cfg, monkeypatch) -> None:
    prompts = []

    def fake_input(prompt=""):
        prompts.append(prompt)
        return "n"

    monkeypatch.setattr("builtins.input", fake_input)
    assert _init(stdin_isatty=True) == 0
    assert load_state().telemetry == "off"
    assert _init(stdin_isatty=True, force=True) == 0
    assert len(prompts) == 1
    assert prompts[0] == (
        "Send anonymous install counts (marketplace, agent, plugin version; "
        "never tool names, arguments or paths)? [y/N] "
    )


@pytest.mark.parametrize("answer,expected", [("y", "on"), ("YES", "on"), ("", "off"), ("sure", "off")])
def test_init_tty_answers(monkeypatch, answer, expected) -> None:
    monkeypatch.setattr("builtins.input", lambda prompt="": answer)
    assert _init(stdin_isatty=True) == 0
    assert load_state().telemetry == expected


def test_init_non_tty_leaves_unasked(monkeypatch) -> None:
    monkeypatch.setattr("builtins.input", lambda prompt="": pytest.fail("must not ask"))
    assert _init(stdin_isatty=False) == 0
    assert load_state().telemetry == "unasked"


def test_init_telemetry_flag(monkeypatch) -> None:
    monkeypatch.setattr("builtins.input", lambda prompt="": pytest.fail("must not ask"))
    assert _init(telemetry="yes", stdin_isatty=True) == 0
    assert load_state().telemetry == "on"
    assert _init(telemetry="no", force=True) == 0
    assert load_state().telemetry == "off"


def test_install_id_stable_across_loads(cfg) -> None:
    first = load_state()
    assert first.install_id
    assert load_state().install_id == first.install_id
    assert (cfg / "local.json").exists()


def test_state_roundtrip_and_corrupt(cfg) -> None:
    state = LocalState(install_id="abc", telemetry="on", pinged=["x"], signed_in=True, org_name="Acme")
    save_state(state)
    assert load_state() == state
    (cfg / "local.json").write_text("{not json", encoding="utf-8")
    fresh = load_state()
    assert fresh.install_id and fresh.telemetry == "unasked"


def test_state_ignores_unknown_and_bad_telemetry(cfg) -> None:
    cfg.mkdir(parents=True)
    (cfg / "local.json").write_text(
        json.dumps({"install_id": "i", "telemetry": "maybe", "extra": 1}), encoding="utf-8"
    )
    state = load_state()
    assert state.install_id == "i" and state.telemetry == "unasked"


def test_atomic_write_leaves_no_temp(cfg) -> None:
    save_state(LocalState(install_id="i"))
    assert sorted(p.name for p in cfg.iterdir()) == ["local.json"]


def test_module_paths_reference() -> None:
    assert init_cmd.paths is paths
