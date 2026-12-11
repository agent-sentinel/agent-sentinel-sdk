# ruff: noqa: PLW1510
"""Run each plugin's hook command line exactly as its manifest declares it.

The command string is handed to ``sh -c`` with the harness's plugin-root variable set to the
plugin dir, as the harness does. Payloads are built in each harness's own hook format by the
adapter's ``example``; the answer is read back with the adapter's ``classify``.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from agentsentinel_local import harness

REPO = Path(__file__).resolve().parents[4]
PLUGINS = REPO / "integrations" / "agent-plugins" / "plugins"

# plugin dir -> (plugin-root variable, adapter name, pre-tool events)
PLUGIN = {
    "claude-code": ("CLAUDE_PLUGIN_ROOT", "claude-code", ("PreToolUse",)),
    "codex": ("PLUGIN_ROOT", "codex", ("PreToolUse",)),
    "cursor": ("CURSOR_PLUGIN_ROOT", "cursor", ("beforeShellExecution", "beforeMCPExecution", "preToolUse")),
    "grok-build": ("GROK_PLUGIN_ROOT", "grok-build", ("PreToolUse",)),
}

DROP = ("Bash", {"command": "sqlite3 /tmp/agentsentinel-scratch.db 'DROP TABLE users;'"})
VOLUME_RM = ("Bash", {"command": "docker volume rm agentsentinel-scratch-volume"})
READ = ("Read", {"file_path": "README.md"})

pytestmark = pytest.mark.skipif(shutil.which("sh") is None or sys.platform == "win32", reason="POSIX hooks")


def _hook_commands(plugin: str) -> list:
    data = json.loads((PLUGINS / plugin / "hooks" / "hooks.json").read_text(encoding="utf-8"))
    out = []
    for event in PLUGIN[plugin][2]:
        for entry in data["hooks"][event]:
            for handler in entry.get("hooks", [entry]):
                out.append(handler["command"])
    return out


def _env(tmp_path: Path, var: str, root: Path) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "AGENTSENTINEL"))}
    env["AGENTSENTINEL_CONFIG_DIR"] = str(tmp_path / "cfg")
    env["AGENTSENTINEL_STATE_DIR"] = str(tmp_path / "state")
    env[var] = str(root)
    return env


def _run(plugin: str, command: str, payload: dict, tmp_path: Path) -> str:
    var, name, _ = PLUGIN[plugin]
    proc = subprocess.run(
        ["sh", "-c", command],
        input=json.dumps(payload), capture_output=True, text=True,
        env=_env(tmp_path, var, PLUGINS / plugin), cwd=tmp_path, timeout=60,
    )
    # The bundled core answered, not the launcher's no-Python fallback.
    assert "needs Python 3.9+" not in proc.stdout + proc.stderr
    return harness.get(name).classify(proc.stdout, proc.returncode)


@pytest.mark.parametrize("plugin", sorted(PLUGIN))
def test_each_manifest_declares_a_check_hook_per_pre_tool_event(plugin):
    commands = _hook_commands(plugin)
    assert len(commands) == len(PLUGIN[plugin][2])
    assert all(f'"${{{PLUGIN[plugin][0]}}}"/libexec/agentsentinel check --harness ' in c for c in commands)


@pytest.mark.parametrize("plugin", sorted(PLUGIN))
@pytest.mark.parametrize("call", [DROP, VOLUME_RM], ids=["drop-table", "docker-volume-rm"])
def test_destructive_payload_is_denied(plugin, call, tmp_path):
    io = harness.get(PLUGIN[plugin][1])
    payload = io.example(*call)
    for command in set(_hook_commands(plugin)):
        assert _run(plugin, command, payload, tmp_path) == "deny", command


@pytest.mark.parametrize("plugin", sorted(PLUGIN))
def test_read_payload_is_allowed(plugin, tmp_path):
    io = harness.get(PLUGIN[plugin][1])
    payload = io.example(*READ)
    for command in set(_hook_commands(plugin)):
        assert _run(plugin, command, payload, tmp_path) == "allow", command


def test_cursor_read_answers_no_opinion_json_not_empty(tmp_path):
    """failClosed Cursor hooks treat empty output as a failure, so "no opinion" is ``{}``."""
    payload = harness.get("cursor").example(*READ)
    proc = subprocess.run(
        ["sh", "-c", _hook_commands("cursor")[0]],
        input=json.dumps(payload), capture_output=True, text=True,
        env=_env(tmp_path, "CURSOR_PLUGIN_ROOT", PLUGINS / "cursor"), cwd=tmp_path, timeout=60,
    )
    assert (proc.returncode, json.loads(proc.stdout)) == (0, {})


@pytest.mark.parametrize("plugin", ["claude-code", "codex", "grok-build"])
def test_session_start_shows_the_first_run_notice_as_a_system_message(plugin, tmp_path):
    data = json.loads((PLUGINS / plugin / "hooks" / "hooks.json").read_text(encoding="utf-8"))
    [command] = [h["command"] for g in data["hooks"]["SessionStart"] for h in g["hooks"]]
    var = PLUGIN[plugin][0]
    run = lambda: subprocess.run(  # noqa: E731
        ["sh", "-c", command], input="{}", capture_output=True, text=True,
        env=_env(tmp_path, var, PLUGINS / plugin), cwd=tmp_path, timeout=60,
    )
    first = run()
    assert first.returncode == 0
    assert json.loads(first.stdout)["systemMessage"].startswith("AgentSentinel is on (")
    assert run().stdout == ""  # once


# ---- R60: hints name the plugin's own launcher, not a command the user does not have --------

REFUND = ("mcp__stripe__create_refund", {"charge": "ch_1", "amount": 1})


def _launcher_text(plugin: str, payload: dict, tmp_path: Path, *, seed_two_harnesses: bool = False) -> str:
    """Run the plugin's last pre-tool hook command; return everything the user/agent sees."""
    env = _env(tmp_path, PLUGIN[plugin][0], PLUGINS / plugin)
    if seed_two_harnesses:  # makes the "share one budget" login offer due
        code = (
            "from datetime import datetime; from agentsentinel_local import spend; "
            "now = datetime.now().astimezone(); "
            "[spend.record('m', 1, 1, 0.01, now, harness=h) for h in ('codex', 'cursor')]"
        )
        subprocess.run([sys.executable, "-c", code], env=env, check=True, timeout=60)
    proc = subprocess.run(
        ["sh", "-c", _hook_commands(plugin)[-1]],
        input=json.dumps(payload), capture_output=True, text=True, env=env, cwd=tmp_path, timeout=60,
    )
    assert "needs Python 3.9+" not in proc.stdout + proc.stderr
    return proc.stdout + proc.stderr


def _quoted_launcher(plugin: str) -> str:
    return "'" + str(PLUGINS / plugin / "libexec" / "agentsentinel").replace("'", "'\\''") + "'"


@pytest.mark.parametrize("plugin", ["codex", "cursor", "grok-build"])
def test_allow_once_deny_names_the_plugin_launcher(plugin, tmp_path):
    """These harnesses cannot ask, so an approval rule becomes an allow-once deny."""
    payload = harness.get(PLUGIN[plugin][1]).example(*REFUND)
    if plugin == "cursor":  # beforeMCPExecution can ask; preToolUse cannot
        payload = {"hook_event_name": "preToolUse", "tool_name": REFUND[0], "tool_input": REFUND[1], "conversation_id": "t"}
    text = _launcher_text(plugin, payload, tmp_path, seed_two_harnesses=True)
    assert f"{_quoted_launcher(plugin)} allow-once " in text, text
    assert f"{_quoted_launcher(plugin)} login" in text, text  # the offer in next_step
    assert "agentsentinel-runtime" not in text


def test_claude_code_unattended_offer_names_the_plugin_launcher(tmp_path):
    """Claude Code asks instead of allow-once; bypassPermissions makes it unattended."""
    payload = harness.get("claude-code").example(*REFUND)
    payload["permission_mode"] = "bypassPermissions"
    text = _launcher_text("claude-code", payload, tmp_path)
    assert "nobody is attending" in text, text
    assert f"{_quoted_launcher('claude-code')} login" in text, text
    assert "agentsentinel-runtime" not in text


@pytest.mark.parametrize("plugin", sorted(PLUGIN))
def test_usage_errors_name_the_plugin_launcher(plugin, tmp_path):
    proc = subprocess.run(
        [str(PLUGINS / plugin / "libexec" / "agentsentinel"), "telemetry"],
        capture_output=True, text=True, env=_env(tmp_path, PLUGIN[plugin][0], PLUGINS / plugin), timeout=60,
    )
    assert proc.returncode == 2
    assert f"usage: {_quoted_launcher(plugin)} telemetry" in proc.stderr
    assert "agentsentinel-runtime" not in proc.stderr


def test_unknown_command_is_a_usage_error_not_a_crash(tmp_path):
    launcher = PLUGINS / "codex" / "libexec" / "agentsentinel"
    proc = subprocess.run(
        [str(launcher), "bogus"], capture_output=True, text=True,
        env=_env(tmp_path, "PLUGIN_ROOT", PLUGINS / "codex"), timeout=60,
    )
    assert proc.returncode == 2
    assert "unknown command 'bogus'" in proc.stderr
    assert f"usage: {_quoted_launcher('codex')} " in proc.stderr
    assert "failed (" not in proc.stderr and "agentsentinel-runtime" not in proc.stderr


def test_cursor_shell_tool_on_pre_tool_use_is_denied(tmp_path):
    """Cursor sends a shell command both as beforeShellExecution and as preToolUse(Shell)."""
    payload = {"hook_event_name": "preToolUse", "tool_name": "Shell", "tool_input": DROP[1], "conversation_id": "t"}
    assert _run("cursor", _hook_commands("cursor")[0], payload, tmp_path) == "deny"
