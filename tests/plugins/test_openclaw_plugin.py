# ruff: noqa: PLW1510
"""OpenClaw plugin package: its bundled core copy, fail-rule fixture, manifest and adapter.

The plugin's own TypeScript tests run with ``pnpm --filter agentsentinel-openclaw test``.
Run these with the SDK suite: ``cd packages/agent-sentinel-sdk && uv run pytest tests/plugins -q``.
"""
from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

from agentsentinel_local import cli
from agentsentinel_local.harness.openclaw import ADAPTER

REPO = Path(__file__).resolve().parents[4]
PACKAGE = REPO / "integrations" / "openclaw-plugin"
PLUGINS = REPO / "integrations" / "agent-plugins"
BUILD = REPO / "scripts" / "build-plugin-bundles.py"
CHECK = REPO / "scripts" / "check-plugin-bundles.py"
TABLE = REPO / "scripts" / "gen-openclaw-fail-table.py"
DESC = "Caps what your agent can spend and blocks destructive actions. Free, local, no account."


def _py(script, *args):
    return subprocess.run([sys.executable, str(script), *args], capture_output=True, text=True)


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


# ---- bundled core copy and fail-rule fixture ----------------------------------------------------


def test_committed_openclaw_copy_matches_source():
    res = _py(CHECK)
    assert res.returncode == 0, res.stdout + res.stderr
    assert "openclaw-plugin/libexec+vendor" in res.stdout


def test_fail_table_fixture_matches_the_python_rule():
    res = _py(TABLE, "--check")
    assert res.returncode == 0, res.stderr


@pytest.fixture()
def built(tmp_path):
    root = tmp_path / "plugins"
    shutil.copytree(PLUGINS, root, ignore=shutil.ignore_patterns("vendor", "libexec", "__pycache__"))
    package = tmp_path / "openclaw"
    package.mkdir()
    return root, package


def test_a_custom_root_leaves_the_openclaw_package_alone(built):
    root, package = built
    assert _py(BUILD, "--out", str(root)).returncode == 0
    assert list(package.iterdir()) == []
    assert _py(CHECK, "--root", str(root)).returncode == 0


def test_builder_gives_the_openclaw_package_its_own_launcher_and_core(built):
    root, package = built
    assert _py(BUILD, "--out", str(root), "--openclaw", str(package)).returncode == 0
    assert (package / "libexec" / "agentsentinel").read_bytes() == (root / "bin" / "agentsentinel").read_bytes()
    assert os.access(package / "libexec" / "agentsentinel", os.X_OK)
    assert load(package / "vendor" / "BUNDLE.json")["files"] == load(root / "vendor" / "BUNDLE.json")["files"]
    assert _py(CHECK, "--root", str(root), "--openclaw", str(package)).returncode == 0


def test_checker_names_drift_in_the_openclaw_package(built):
    root, package = built
    assert _py(BUILD, "--out", str(root), "--openclaw", str(package)).returncode == 0
    (package / "vendor" / "agentsentinel_local" / "engine.py").write_text("# tampered\n")
    (package / "libexec" / "agentsentinel").write_text("#!/bin/sh\nexit 0\n")
    (package / "bin").mkdir()
    res = _py(CHECK, "--root", str(root), "--openclaw", str(package))
    assert res.returncode == 1
    assert "drift: openclaw-plugin/vendor/agentsentinel_local/engine.py" in res.stdout
    assert "drift: openclaw-plugin/libexec/agentsentinel differs" in res.stdout
    assert "extra: openclaw-plugin/bin" in res.stdout


def test_checker_names_a_missing_openclaw_copy(built):
    root, package = built
    assert _py(BUILD, "--out", str(root)).returncode == 0
    res = _py(CHECK, "--root", str(root), "--openclaw", str(package))
    assert res.returncode == 1
    assert "missing: openclaw-plugin/vendor" in res.stdout
    assert "missing: openclaw-plugin/libexec" in res.stdout


# ---- manifest and package.json ------------------------------------------------------------------


def test_plugin_manifest():
    manifest = load(PACKAGE / "openclaw.plugin.json")
    assert manifest["id"] == "agentsentinel"
    assert manifest["description"] == DESC
    assert manifest["contracts"]["trustedToolPolicies"] == ["agentsentinel"]
    assert manifest["configSchema"] == {"type": "object", "additionalProperties": False, "properties": {}}
    assert manifest["activation"] == {"onCapabilities": ["hook"]}


def test_package_json():
    pkg = load(PACKAGE / "package.json")
    assert pkg["name"] == "agentsentinel-openclaw"
    assert pkg["description"] == DESC
    assert pkg["type"] == "module"
    claw = pkg["openclaw"]
    assert claw["extensions"] == ["./src/index.ts"]
    assert claw["runtimeExtensions"] == ["./dist/index.js"]
    assert claw["compat"]["pluginApi"].startswith(">=")
    assert claw["build"]["openclawVersion"]
    assert not pkg.get("dependencies"), "the plugin installs nothing at install time"
    assert "postinstall" not in pkg.get("scripts", {}) and "install" not in pkg.get("scripts", {})
    for path in ("dist/", "libexec/agentsentinel", "vendor/", "openclaw.plugin.json", "README.md"):
        assert path in pkg["files"]
    assert "libexec/" not in pkg["files"], "ship only the POSIX launcher, not the Windows shims"
    assert set(pkg["os"]) == {"darwin", "linux"}


# ---- adapter ------------------------------------------------------------------------------------


@pytest.mark.parametrize(("value", "expected"), [(False, False), (True, None), (None, None), ("false", None), (0, None)])
def test_attended_is_false_only_for_an_explicit_false(value, expected):
    raw = {"toolName": "exec", "params": {"command": "ls"}, "attended": value}
    assert ADAPTER.parse(raw).attended is expected
    assert ADAPTER.parse({"toolName": "exec", "params": {}}).attended is None


def test_usage_in_openclaw_shape_counts_cache_tokens_as_input():
    ev = ADAPTER.parse_usage({"model": "claw-1", "usage": {"input": 100, "output": 20, "cacheRead": 50, "cacheWrite": 5, "total": 175}})
    assert (ev.model, ev.input_tokens, ev.output_tokens) == ("claw-1", 155, 20)
    ev = ADAPTER.parse_usage({"model": "claw-1", "usage": {"input": 100, "output": 20}})
    assert (ev.input_tokens, ev.output_tokens) == (100, 20)


@pytest.mark.parametrize(
    "usage",
    [None, {}, {"input": "1", "output": 2}, {"input": 1}, {"input": -1, "output": 2}, {"input": True, "output": 2}],
)
def test_unreadable_usage_is_none(usage):
    assert ADAPTER.parse_usage({"model": "m", "usage": usage}) is None


def test_bad_cache_counts_are_ignored():
    ev = ADAPTER.parse_usage({"model": "m", "usage": {"input": 10, "output": 1, "cacheRead": "x", "cacheWrite": -4}})
    assert ev.input_tokens == 10


def _check(payload: dict, monkeypatch, tmp_path) -> dict:
    monkeypatch.setenv("AGENTSENTINEL_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("AGENTSENTINEL_STATE_DIR", str(tmp_path / "state"))
    out, code = cli.check("openclaw", io.StringIO(json.dumps(payload)), datetime.now(timezone.utc))
    assert code == 0
    return json.loads(out)


def test_unattended_approve_is_blocked_by_the_core(monkeypatch, tmp_path):
    call = {"toolName": "stripe_refund", "params": {"charge": "ch_1"}, "sessionId": "s"}
    assert _check(call, monkeypatch, tmp_path)["decision"] == "approve"
    got = _check({**call, "attended": False}, monkeypatch, tmp_path)
    assert (got["decision"], got["reason_code"], got["rule_id"]) == ("deny", "approval_unattended", "payment")


# ---- the command OpenClaw users type: `openclaw agentsentinel ...` ----------------------------

from agentsentinel_local import naming  # noqa: E402
from agentsentinel_local.engine import fail_decision  # noqa: E402
from agentsentinel_local.harness import _common  # noqa: E402

OPENCLAW_PROGRAM = "openclaw agentsentinel"


@pytest.fixture(autouse=True)
def _standalone_name():
    naming.use(naming.STANDALONE)
    yield
    naming.use(naming.STANDALONE)


def test_the_openclaw_adapter_names_its_command():
    assert ADAPTER.program == OPENCLAW_PROGRAM


def test_an_openclaw_check_names_the_openclaw_command(monkeypatch, tmp_path):
    monkeypatch.setenv("AGENTSENTINEL_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("AGENTSENTINEL_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.delenv("AGENTSENTINEL_HARNESS", raising=False)
    payload = {"toolName": "stripe_refund", "params": {"charge": "ch_1"}, "sessionId": "s", "attended": False}
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload)))
    out = io.StringIO()
    monkeypatch.setattr(sys, "stdout", out)
    assert cli.main(["check", "--harness", "openclaw"]) == 0
    got = json.loads(out.getvalue())
    text = " ".join([got["message"], got.get("next_step") or "", *got["warnings"]])
    assert f"{OPENCLAW_PROGRAM} login" in text
    assert "agentsentinel-runtime" not in text
    assert naming.program() == naming.STANDALONE  # scoped to that one command
    # the other hints go through the same name
    naming.use(OPENCLAW_PROGRAM)
    assert f"{OPENCLAW_PROGRAM} doctor" in fail_decision(None, "x").message
    assert f"{OPENCLAW_PROGRAM} allow-once abc" in _common.allow_once_reason("Refund", "abc")


@pytest.mark.parametrize(
    "argv",
    [
        ["login", "--bogus"],
        ["logout", "x"],
        ["telemetry"],
        ["status", "--bogus"],
        ["allow-once"],
        ["doctor", "--local", "--bogus"],
    ],
)
def test_openclaw_usage_lines_name_the_openclaw_command(argv, monkeypatch, capsys):
    monkeypatch.setenv("AGENTSENTINEL_HARNESS", "openclaw")
    assert cli.main(argv) == 2
    err = capsys.readouterr().err
    assert OPENCLAW_PROGRAM in err and "agentsentinel-runtime" not in err


def test_the_harness_flag_names_the_command_too(monkeypatch, capsys):
    monkeypatch.delenv("AGENTSENTINEL_HARNESS", raising=False)
    assert cli.main(["doctor", "--local", "--harness", "openclaw", "--bogus"]) == 2
    assert OPENCLAW_PROGRAM in capsys.readouterr().err


@pytest.mark.parametrize("value", ["", "nope", "generic", "claude-code", "hermes"])
def test_other_or_unknown_harnesses_keep_the_standalone_name(value, monkeypatch, capsys):
    monkeypatch.setenv("AGENTSENTINEL_HARNESS", value)
    assert cli.main(["logout", "x"]) == 2
    assert "agentsentinel-runtime logout" in capsys.readouterr().err


@pytest.mark.parametrize("sub", ["login", "logout", "allow-once abc", "init"])
def test_agent_running_the_openclaw_command_is_self_tamper(sub, monkeypatch, tmp_path):
    got = _check({"toolName": "exec", "params": {"command": f"openclaw agentsentinel {sub}"}}, monkeypatch, tmp_path)
    assert (got["decision"], got["rule_id"]) == ("deny", "self-tamper")


# Files that may still spell the standalone command: the default name itself, the self-tamper
# detector (it must recognise every spelling), the crash fallback in the entry point, and the
# doctor's self-test payload, which is a command line the tamper rule must block.
_NAMES_THE_STANDALONE_CLI = {"naming.py", "detectors.py", "entry.py"}


def test_no_openclaw_path_string_names_the_standalone_command():
    vendor = PACKAGE / "vendor" / "agentsentinel_local"
    offenders = [
        f"{path.relative_to(vendor)}:{n}"
        for path in sorted(vendor.rglob("*.py"))
        if path.name not in _NAMES_THE_STANDALONE_CLI
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if "agentsentinel-runtime" in line
        and not line.startswith('"""')  # module docstrings
        and '_shell("agentsentinel-runtime allow-once' not in line  # doctor's tamper self-test payload
    ]
    assert offenders == []


def test_shell_arg_names_are_shared_with_the_fixture():
    assert _common.SHELL_ARGS == ("command", "cmd")
    assert load(PACKAGE / "test" / "fixtures" / "fail-table.json")["shell_args"] == list(_common.SHELL_ARGS)
    assert '"command", "cmd"' not in TABLE.read_text(encoding="utf-8")
