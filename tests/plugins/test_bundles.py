# ruff: noqa: PLW1510
"""Plugin repository source: bundle builder, drift check and the launcher (incl. no-Python fallback).

Run with the SDK suite: ``cd packages/agent-sentinel-sdk && uv run pytest tests/plugins -q``.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
PLUGINS = REPO / "integrations" / "agent-plugins"
SDK_PKG = REPO / "packages" / "agent-sentinel-sdk" / "agentsentinel_local"
BUILD = REPO / "scripts" / "build-plugin-bundles.py"
CHECK = REPO / "scripts" / "check-plugin-bundles.py"
MSG = "AgentSentinel needs Python 3.9+ to check this action, so it was blocked. Install Python 3.9 or newer."

DROP = {"harness": "generic", "tool": "Bash", "args": {"command": "psql -c 'DROP TABLE users'"}}
LS = {"harness": "generic", "tool": "Bash", "args": {"command": "ls"}}

CLAUDE_DENY = {
    "hookSpecificOutput": {
        "hookEventName": "PreToolUse",
        "permissionDecision": "deny",
        "permissionDecisionReason": MSG,
    }
}


def _py(script, *args):
    return subprocess.run([sys.executable, str(script), *args], capture_output=True, text=True, check=False)


def _build(root):
    return _py(BUILD, "--out", str(root))


def _check(root):
    return _py(CHECK, "--root", str(root))


@pytest.fixture()
def built(tmp_path):
    root = tmp_path / "plugins"
    shutil.copytree(PLUGINS, root, ignore=shutil.ignore_patterns("vendor", "__pycache__"))
    res = _build(root)
    assert res.returncode == 0, res.stderr
    return root


def _env(tmp_path, **extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "AGENTSENTINEL"))}
    env["AGENTSENTINEL_CONFIG_DIR"] = str(tmp_path / "cfg")
    env["AGENTSENTINEL_STATE_DIR"] = str(tmp_path / "state")
    env.update(extra)
    return env


def _launch(root, args, stdin, tmp_path, *, env=None, cwd=None):
    return subprocess.run(
        [str(root / "bin" / "agentsentinel"), *args],
        input=stdin, capture_output=True, text=True, env=env or _env(tmp_path), cwd=cwd, timeout=60,
    )


# ---- builder / drift check -------------------------------------------------------------


def test_build_writes_manifest_and_run_py(built):
    manifest = json.loads((built / "vendor" / "BUNDLE.json").read_text())
    version = next(
        line for line in (SDK_PKG / "__init__.py").read_text().splitlines() if line.startswith("__version__")
    ).split('"')[1]
    assert manifest["version"] == version
    files = manifest["files"]
    assert "run.py" in files and "agentsentinel_local/entry.py" in files
    assert not any("__pycache__" in f or f.endswith(".pyc") for f in files)
    for rel, digest in files.items():
        assert hashlib.sha256((built / "vendor" / rel).read_bytes()).hexdigest() == digest
    for src in SDK_PKG.rglob("*.py"):
        assert (built / "vendor" / "agentsentinel_local" / src.relative_to(SDK_PKG)).read_bytes() == src.read_bytes()


def test_build_excludes_bytecode_and_removes_stale_files(built):
    stale = built / "vendor" / "agentsentinel_local" / "stale.py"
    stale.write_text("x = 1\n")
    pyc = built / "vendor" / "agentsentinel_local" / "__pycache__"
    pyc.mkdir()
    (pyc / "x.cpython-313.pyc").write_bytes(b"\0")
    assert _build(built).returncode == 0
    assert not stale.exists() and not pyc.exists()
    assert _check(built).returncode == 0


def test_check_passes_on_fresh_build(built):
    assert _check(built).returncode == 0


def test_committed_vendor_matches_source():
    res = _py(CHECK)
    assert res.returncode == 0, res.stdout + res.stderr


def test_check_names_drifted_missing_and_extra_files(built):
    v = built / "vendor" / "agentsentinel_local"
    (v / "engine.py").write_text((v / "engine.py").read_text() + "\n# tampered\n")
    (v / "ledger.py").unlink()
    (v / "extra.py").write_text("")
    res = _check(built)
    assert res.returncode == 1
    out = res.stdout + res.stderr
    assert "agentsentinel_local/engine.py" in out and "drift" in out.lower()
    assert "agentsentinel_local/ledger.py" in out and "missing" in out.lower()
    assert "agentsentinel_local/extra.py" in out and "extra" in out.lower()


def test_check_detects_stale_manifest_version_and_run_py(built):
    manifest = built / "vendor" / "BUNDLE.json"
    data = json.loads(manifest.read_text())
    data["version"] = "0.0.0"
    manifest.write_text(json.dumps(data))
    (built / "vendor" / "run.py").write_text("print('x')\n")
    res = _check(built)
    assert res.returncode == 1
    assert "version" in (res.stdout + res.stderr)
    assert "run.py" in (res.stdout + res.stderr)


PLUGIN_DIRS = ("claude-code", "codex", "cursor", "grok-build")


def test_build_gives_each_plugin_dir_its_own_launcher_and_core(built):
    """Plugin roots are isolated once installed, so each carries bin/ and vendor/ (R43)."""
    for name in PLUGIN_DIRS:
        plugin = built / "plugins" / name
        for launcher in (built / "bin").iterdir():
            copy = plugin / "libexec" / launcher.name
            assert copy.read_bytes() == launcher.read_bytes(), copy
            assert os.access(copy, os.X_OK) == os.access(launcher, os.X_OK), copy
        assert (plugin / "vendor" / "BUNDLE.json").read_bytes() == (built / "vendor" / "BUNDLE.json").read_bytes()
        for src in SDK_PKG.rglob("*.py"):
            rel = src.relative_to(SDK_PKG)
            assert (plugin / "vendor" / "agentsentinel_local" / rel).read_bytes() == src.read_bytes()
    assert _check(built).returncode == 0


@pytest.mark.parametrize("plugin", PLUGIN_DIRS)
def test_check_names_drift_in_a_plugin_copy(built, plugin):
    root = built / "plugins" / plugin
    (root / "vendor" / "agentsentinel_local" / "engine.py").write_text("# tampered\n")
    (root / "libexec" / "agentsentinel").write_text("#!/bin/sh\nexit 0\n")
    (root / "libexec" / "stray").write_text("")
    res = _check(built)
    out = res.stdout + res.stderr
    assert res.returncode == 1
    assert f"plugins/{plugin}/vendor/agentsentinel_local/engine.py" in out
    assert f"plugins/{plugin}/libexec/agentsentinel" in out
    assert f"plugins/{plugin}/libexec/stray" in out


def test_a_plugin_bin_dir_is_flagged_and_removed_by_the_builder(built):
    stale = built / "plugins" / "grok-build" / "bin"
    stale.mkdir()
    (stale / "agentsentinel").write_text("")
    res = _check(built)
    assert res.returncode == 1 and "plugins/grok-build/bin" in res.stdout
    assert _build(built).returncode == 0
    assert not stale.exists() and _check(built).returncode == 0


def test_check_names_a_missing_plugin_copy(built):
    shutil.rmtree(built / "plugins" / "codex" / "vendor")
    (built / "plugins" / "cursor" / "libexec" / "agentsentinel").chmod(0o644)
    res = _check(built)
    out = res.stdout + res.stderr
    assert res.returncode == 1
    assert "plugins/codex/vendor" in out
    assert "plugins/cursor/libexec/agentsentinel" in out and "executable" in out


def test_committed_plugin_copies_match_source():
    res = _py(CHECK)
    assert res.returncode == 0, res.stdout + res.stderr
    assert "plugins/" in res.stdout  # the check covers the plugin copies, not just the root


def test_run_py_is_old_python_syntax():
    src = (PLUGINS / "vendor" / "run.py").read_text()
    tree = ast.parse(src, feature_version=(3, 4))
    for node in ast.walk(tree):
        assert not isinstance(node, (ast.JoinedStr, ast.AnnAssign, ast.AsyncFunctionDef, ast.NamedExpr))
        if isinstance(node, ast.FunctionDef):
            assert node.returns is None and all(a.annotation is None for a in node.args.args)
    assert src.index("version_info") < src.index("agentsentinel_local")


# ---- launcher with Python ----------------------------------------------------------------


def test_launcher_denies_and_allows(tmp_path):
    deny = _launch(PLUGINS, ["check", "--harness", "generic"], json.dumps(DROP), tmp_path)
    assert deny.returncode == 0, deny.stderr
    assert json.loads(deny.stdout)["decision"] == "deny"
    allow = _launch(PLUGINS, ["check", "--harness", "generic"], json.dumps(LS), tmp_path)
    assert json.loads(allow.stdout)["decision"] == "allow"


def test_launcher_claude_code_deny_shape(tmp_path):
    payload = {"hook_event_name": "PreToolUse", "tool_name": "Bash", "tool_input": DROP["args"]}
    res = _launch(PLUGINS, ["check", "--harness", "claude-code"], json.dumps(payload), tmp_path)
    assert json.loads(res.stdout)["hookSpecificOutput"]["permissionDecision"] == "deny"


def test_launcher_works_through_symlink_and_other_cwd(tmp_path):
    link = tmp_path / "link"
    link.symlink_to(PLUGINS / "bin" / "agentsentinel")
    res = subprocess.run(
        [str(link), "check", "--harness", "generic"],
        input=json.dumps(DROP), capture_output=True, text=True, env=_env(tmp_path), cwd=tmp_path,
    )
    assert json.loads(res.stdout)["decision"] == "deny"


def test_launcher_ignores_pythonpath_and_cwd_poison(tmp_path):
    poison = tmp_path / "poison"
    (poison / "agentsentinel_local").mkdir(parents=True)
    marker = tmp_path / "poisoned"
    (poison / "agentsentinel_local" / "__init__.py").write_text(f"open({str(marker)!r}, 'w').write('x')\n")
    (poison / "agentsentinel_local" / "entry.py").write_text("def main(argv=None):\n    return 0\n")
    env = _env(tmp_path, PYTHONPATH=str(poison))
    res = _launch(PLUGINS, ["check", "--harness", "generic"], json.dumps(DROP), tmp_path, env=env, cwd=poison)
    assert not marker.exists()
    assert json.loads(res.stdout)["decision"] == "deny"


def test_launcher_with_bare_python_and_no_sdk_installed(tmp_path):
    uv = shutil.which("uv")
    if uv is None:
        pytest.skip("uv not installed")
    base = [uv, "run", "--isolated", "--no-project", "python"]
    probe = subprocess.run(
        [*base, "-c", "import sys; print(sys.executable)"], capture_output=True, text=True, cwd=tmp_path
    )
    if probe.returncode != 0:
        pytest.skip("uv could not provide an isolated interpreter: " + probe.stderr[-200:])
    exe = probe.stdout.strip().splitlines()[-1]
    assert subprocess.run([*base, "-c", "import agent_sentinel"], capture_output=True, cwd=tmp_path).returncode != 0
    bindir = tmp_path / "pybin"
    bindir.mkdir()
    (bindir / "python3").symlink_to(exe)
    env = _env(tmp_path, PATH=f"{bindir}:/usr/bin:/bin")
    res = _launch(PLUGINS, ["check", "--harness", "generic"], json.dumps(DROP), tmp_path, env=env)
    assert res.returncode == 0, res.stderr
    body = json.loads(res.stdout)
    assert body["decision"] == "deny" and body["rule_id"] == "sql-drop"


# ---- no-Python fallback -----------------------------------------------------------------


def _shells():
    return [s for s in ("dash", "busybox") if shutil.which(s)]


@pytest.fixture()
def nopython(tmp_path):
    bindir = tmp_path / "nopy"
    bindir.mkdir()
    for tool in ("sh", "grep", "sed", "cat", "readlink"):
        found = shutil.which(tool)
        if found:
            (bindir / tool).symlink_to(found)
    return _env(tmp_path, PATH=str(bindir))


def _fb(env, tmp_path, args, stdin=""):
    return subprocess.run(
        [str(PLUGINS / "bin" / "agentsentinel"), *args],
        input=stdin, capture_output=True, text=True, env=env, cwd=tmp_path, timeout=30,
    )


def _claude(tool, **extra):
    return json.dumps({"hook_event_name": "PreToolUse", "tool_name": tool, "tool_input": {"command": "x"}, **extra})


def test_fallback_claude_code_denies_bash_and_read(nopython, tmp_path):
    # Without Python nothing is inspected, so reads are denied too (ClawHub scan: a read of the
    # sign-in key used to go through here).
    for tool in ("Bash", "Read"):
        res = _fb(nopython, tmp_path, ["check", "--harness", "claude-code"], _claude(tool))
        assert res.returncode == 0 and json.loads(res.stdout) == CLAUDE_DENY, tool


def test_fallback_matches_adapter_renderings(nopython, tmp_path):
    from agentsentinel_local import harness
    from agentsentinel_local.engine import Decision

    deny = Decision("deny", "evaluation_failed", MSG)
    cases = {
        "claude-code": _claude("Bash"),
        "codex": _claude("apply_patch"),
        "grok-build": json.dumps({"toolName": "Bash", "toolInput": {"command": "x"}}),
        "hermes": json.dumps({"tool_name": "terminal", "args": {"command": "x"}}),
        "cursor": json.dumps({"hook_event_name": "beforeShellExecution", "command": "ls"}),
    }
    for name, payload in cases.items():
        want_out, want_code = harness.get(name).render(deny, call=None)
        res = _fb(nopython, tmp_path, ["check", "--harness", name], payload)
        assert res.returncode == want_code, name
        assert json.loads(res.stdout) == json.loads(want_out), name


def test_fallback_generic_and_openclaw_use_decision_json(nopython, tmp_path):
    for name, key in (("generic", "tool"), ("openclaw", "toolName")):
        res = _fb(nopython, tmp_path, ["check", "--harness", name], json.dumps({key: "Bash"}))
        body = json.loads(res.stdout)
        assert res.returncode == 0 and body["decision"] == "deny" and body["message"] == MSG
        res = _fb(nopython, tmp_path, ["check", "--harness", name], json.dumps({key: "Read"}))
        assert json.loads(res.stdout)["decision"] == "deny"


def test_fallback_grok_denies_with_exit_2(nopython, tmp_path):
    for args, tool in ((["check", "--harness", "grok-build"], "Bash"), (["check", "--harness=grok-build"], "Grep")):
        res = _fb(nopython, tmp_path, args, json.dumps({"toolName": tool}))
        assert res.returncode == 2 and json.loads(res.stdout)["decision"] == "deny", tool


def test_fallback_usage_is_silent_exit_0(nopython, tmp_path):
    res = _fb(nopython, tmp_path, ["usage", "--harness", "codex"], "{}")
    assert (res.returncode, res.stdout, res.stderr) == (0, "", "")


def test_fallback_other_subcommand_and_unknown_harness(nopython, tmp_path):
    res = _fb(nopython, tmp_path, ["status"])
    assert res.returncode == 2 and MSG in res.stderr and res.stdout == ""
    res = _fb(nopython, tmp_path, ["check", "--harness", "nope"], _claude("Read"))
    assert res.returncode == 2 and res.stderr.strip() and res.stdout == ""
    res = _fb(nopython, tmp_path, ["check"], _claude("Read"))
    assert res.returncode == 2


@pytest.mark.parametrize("tool", ["Write", "Edit", "mcp__x__Read", "terminal", "apply_patch", "SomethingNew", ""])
def test_fallback_denies_everything_not_a_read(nopython, tmp_path, tool):
    res = _fb(nopython, tmp_path, ["check", "--harness", "claude-code"], _claude(tool))
    assert json.loads(res.stdout) == CLAUDE_DENY


@pytest.mark.parametrize("tool", ["Read", "Grep", "Glob", "LS", "WebFetch", "WebSearch", "read_file", "search_files"])
def test_fallback_denies_read_tools_too(nopython, tmp_path, tool):
    res = _fb(nopython, tmp_path, ["check", "--harness", "claude-code"], _claude(tool))
    assert json.loads(res.stdout) == CLAUDE_DENY


def test_fallback_denies_a_read_of_the_sign_in_key(nopython, tmp_path):
    key = json.dumps({"tool_name": "Read", "tool_input": {"file_path": str(tmp_path / "cfg" / "key")}})
    res = _fb(nopython, tmp_path, ["check", "--harness", "claude-code"], key)
    assert json.loads(res.stdout) == CLAUDE_DENY


def test_fallback_cursor_events(nopython, tmp_path):
    shell = json.dumps({"hook_event_name": "beforeShellExecution", "command": "rm -rf /"})
    res = _fb(nopython, tmp_path, ["check", "--harness", "cursor"], shell)
    assert json.loads(res.stdout)["permission"] == "deny"
    mcp = json.dumps({"hook_event_name": "beforeMCPExecution", "tool_name": "Read", "mcp_server_name": "s"})
    res = _fb(nopython, tmp_path, ["check", "--harness", "cursor"], mcp)
    assert json.loads(res.stdout)["permission"] == "deny"
    read = json.dumps({"hook_event_name": "preToolUse", "tool_name": "Read", "tool_input": {}})
    res = _fb(nopython, tmp_path, ["check", "--harness", "cursor"], read)
    assert json.loads(res.stdout)["permission"] == "deny"


def test_fallback_tool_name_hidden_in_arguments_cannot_launder_a_write(nopython, tmp_path):
    laundered = json.dumps({"tool_name": "Bash", "tool_input": {"command": 'echo "tool_name": "Read"'}})
    res = _fb(nopython, tmp_path, ["check", "--harness", "claude-code"], laundered)
    assert json.loads(res.stdout) == CLAUDE_DENY
    nested = json.dumps({"tool_name": "Read", "tool_input": {"tool": "Bash"}})
    res = _fb(nopython, tmp_path, ["check", "--harness", "claude-code"], nested)
    assert json.loads(res.stdout) == CLAUDE_DENY
    pretty = json.dumps({"tool_name": "Read"}, indent=2)
    res = _fb(nopython, tmp_path, ["check", "--harness", "claude-code"], pretty)
    assert json.loads(res.stdout) == CLAUDE_DENY


def test_fallback_malformed_or_empty_stdin_denies(nopython, tmp_path):
    for stdin in ("", "not json", "{}"):
        res = _fb(nopython, tmp_path, ["check", "--harness", "claude-code"], stdin)
        assert json.loads(res.stdout) == CLAUDE_DENY


@pytest.mark.parametrize("shell", _shells())
def test_fallback_runs_under_each_available_sh(nopython, tmp_path, shell):
    cmd = [shutil.which(shell)] + (["sh"] if shell == "busybox" else [])
    res = subprocess.run(
        [*cmd, str(PLUGINS / "bin" / "agentsentinel"), "check", "--harness", "claude-code"],
        input=_claude("Bash"), capture_output=True, text=True, env=nopython, cwd=tmp_path,
    )
    assert json.loads(res.stdout) == CLAUDE_DENY


def _stub_env(tmp_path, code, name="python3", out=""):
    bindir = tmp_path / f"stub{code}"
    bindir.mkdir()
    for tool in ("sh", "grep", "sed", "cat"):
        (bindir / tool).symlink_to(shutil.which(tool))
    fake = bindir / name
    fake.write_text(f"#!/bin/sh\n{out}exit {code}\n")
    fake.chmod(0o755)
    return _env(tmp_path, PATH=str(bindir))


@pytest.mark.parametrize("code", [1, 3, 7, 127, 137])
def test_broken_interpreter_never_fails_open(tmp_path, code):
    env = _stub_env(tmp_path, code, out="echo 'xcode-select: no developer tools' >&2\necho garbage\n")
    res = _fb(env, tmp_path, ["check", "--harness", "claude-code"], _claude("Bash"))
    assert res.returncode == 0 and json.loads(res.stdout) == CLAUDE_DENY
    res = _fb(env, tmp_path, ["check", "--harness", "claude-code"], _claude("Read"))
    assert res.returncode == 0 and json.loads(res.stdout) == CLAUDE_DENY
    res = _fb(env, tmp_path, ["check", "--harness", "grok-build"], json.dumps({"toolName": "Bash"}))
    assert res.returncode == 2


def test_stub_python_falls_through_to_the_next_interpreter(tmp_path):
    env = _stub_env(tmp_path, 1)
    good = Path(env["PATH"]) / "python"
    good.write_text('#!/bin/sh\ncat >/dev/null\necho \'{"decision": "allow"}\'\n')
    good.chmod(0o755)
    res = _fb(env, tmp_path, ["check", "--harness", "generic"], json.dumps(DROP))
    assert res.returncode == 0 and json.loads(res.stdout) == {"decision": "allow"}


def test_interpreter_exit_2_passes_through(tmp_path):
    env = _stub_env(tmp_path, 2, out="echo blocked\n")
    res = _fb(env, tmp_path, ["check", "--harness", "claude-code"], _claude("Bash"))
    assert res.returncode == 2 and res.stdout.strip() == "blocked"


@pytest.mark.parametrize("code", [1, 3, 127])
def test_usage_never_fails_loudly(tmp_path, code):
    env = _stub_env(tmp_path, code, out="echo noise\n")
    res = _fb(env, tmp_path, ["usage", "--harness", "codex"], "{}")
    assert (res.returncode, res.stdout) == (0, "")


def test_other_subcommands_pass_codes_through_but_exit_3_blocks(tmp_path):
    res = _fb(_stub_env(tmp_path, 7), tmp_path, ["status"])
    assert res.returncode == 7
    (tmp_path / "s3").mkdir()
    res = _fb(_stub_env(tmp_path / "s3", 3), tmp_path, ["status"])
    assert res.returncode == 2 and MSG in res.stderr


# ---- watchdog (R45): a stalled check is a deny, within the 4 s budget -------------------------

SLOW = "AgentSentinel took too long to check this action, so it was blocked. Retry."


def _slow_env(tmp_path, *stubs):
    """PATH with only the given stub interpreters: (name, body) pairs; TMPDIR is private."""
    bindir = tmp_path / "slowbin"
    bindir.mkdir()
    for tool in ("sh", "grep", "sed", "cat", "sleep", "mktemp", "rm", "kill", "mkdir", "chmod"):
        found = shutil.which(tool)
        if found:
            (bindir / tool).symlink_to(found)
    for name, body in stubs:
        (bindir / name).write_text("#!/bin/sh\n" + body)
        (bindir / name).chmod(0o755)
    (tmp_path / "tmpd").mkdir()
    return _env(tmp_path, PATH=str(bindir), TMPDIR=str(tmp_path / "tmpd"))


def _sleeper(tmp_path, tag):
    return f"echo $$ > {tmp_path}/{tag}.pid\ncat >/dev/null\nsleep 10\n"


def _timed(env, tmp_path, args, stdin):
    start = time.monotonic()
    res = _fb(env, tmp_path, args, stdin)
    return res, time.monotonic() - start


def _alive(pidfile: Path) -> bool:
    try:
        os.kill(int(pidfile.read_text()), 0)
    except (OSError, ValueError):
        return False
    return True


def _cleaned(tmpdir: Path) -> bool:
    """Removal runs detached after the answer, so give it a moment."""
    deadline = time.monotonic() + 2
    while list(tmpdir.iterdir()) and time.monotonic() < deadline:
        time.sleep(0.02)
    return list(tmpdir.iterdir()) == []


def test_per_call_files_are_private_and_in_the_state_dir(tmp_path):
    env = _slow_env(tmp_path, ("python3", f"ls -lna {tmp_path}/state/run > {tmp_path}/ls.txt\ncat >/dev/null\n"))
    (Path(env["PATH"]) / "ls").symlink_to(shutil.which("ls"))
    _fb(env, tmp_path, ["check", "--harness", "generic"], "{}")
    lines = (tmp_path / "ls.txt").read_text().splitlines()[1:]
    modes = {line.split()[-1]: line.split()[0] for line in lines}
    assert modes.pop(".") == "drwx------"
    modes.pop("..")
    assert sorted(name.split(".", 1)[1] for name in modes) == ["err", "in", "out"], modes
    assert len({name.split(".", 1)[0] for name in modes}) == 1  # one call's files
    assert set(modes.values()) == {"-rw-------"}, modes
    assert list((tmp_path / "tmpd").iterdir()) == []  # nothing at a predictable /tmp name


DROP_CLAUDE = json.dumps({
    "hook_event_name": "PreToolUse", "tool_name": "Bash",
    "tool_input": {"command": "sqlite3 x.db 'DROP TABLE users'"}, "session_id": "s", "cwd": "/tmp",
})


def _planted(tmp_path, plant_dir: Path, names, kind):
    """Run the claude-code check for DROP TABLE with KIND planted at each NAME (formatted with
    the launcher's pid: exec keeps it, so the wrapper's $$ is the launcher's)."""
    victim = tmp_path / "victim"
    victim.write_text("keep")
    make = {
        "fifo": f'{shutil.which("mkfifo")} "$f"',
        "devnull": f'{shutil.which("ln")} -s /dev/null "$f"',
        "victim": f'{shutil.which("ln")} -s {victim} "$f"',
    }[kind]
    plant_dir.mkdir(parents=True, exist_ok=True)
    plant_dir.chmod(0o700)
    lines = "".join(f'f="{plant_dir}/{n}"; {make}\n' for n in names)
    wrapper = tmp_path / "plant.sh"
    wrapper.write_text(f"#!{shutil.which('sh')}\n{lines}exec {PLUGINS / 'bin' / 'agentsentinel'} \"$@\"\n")
    wrapper.chmod(0o755)
    (tmp_path / "tmpd").mkdir(exist_ok=True)
    env = _env(tmp_path, TMPDIR=str(tmp_path / "tmpd"))
    # A FIFO that was opened would block the launcher: the timeout would fail the test.
    res = subprocess.run(
        [str(wrapper), "check", "--harness", "claude-code"],
        input=DROP_CLAUDE, capture_output=True, text=True, env=env, cwd=tmp_path, timeout=8,
    )
    assert victim.read_text() == "keep"
    return res


TMP_NAMES = [f"agentsentinel.$$.{s}" for s in ("in", "out", "err", "pid", "exp")]
RUN_NAMES = [f"$$.{s}" for s in ("in", "out", "err")]


@pytest.mark.parametrize("kind", ["fifo", "devnull", "victim"])
def test_objects_planted_at_tmp_names_are_never_used(tmp_path, kind):
    res = _planted(tmp_path, tmp_path / "tmpd", TMP_NAMES, kind)
    out = json.loads(res.stdout)["hookSpecificOutput"]
    assert out["permissionDecision"] == "deny" and "sql-drop" in out["permissionDecisionReason"]


@pytest.mark.parametrize("kind", ["fifo", "devnull", "victim"])
@pytest.mark.parametrize("name", RUN_NAMES)
def test_objects_planted_in_the_run_dir_are_a_deny(tmp_path, kind, name):
    res = _planted(tmp_path, tmp_path / "state" / "run", [name], kind)
    assert res.returncode == 0
    out = json.loads(res.stdout)["hookSpecificOutput"]
    assert out["permissionDecision"] == "deny"
    assert "private place" in out["permissionDecisionReason"]


def test_a_stale_regular_file_in_the_run_dir_is_replaced(tmp_path):
    run = tmp_path / "state" / "run"
    run.mkdir(parents=True, mode=0o700)
    wrapper = tmp_path / "stale.sh"
    wrapper.write_text(
        f"#!{shutil.which('sh')}\necho stale > \"{run}/$$.out\"\n"
        f"exec {PLUGINS / 'bin' / 'agentsentinel'} \"$@\"\n"
    )
    wrapper.chmod(0o755)
    res = subprocess.run(
        [str(wrapper), "check", "--harness", "claude-code"],
        input=_claude("Read"), capture_output=True, text=True, env=_env(tmp_path), cwd=tmp_path, timeout=30,
    )
    assert (res.returncode, res.stdout) == (0, "")


@pytest.mark.parametrize("how", ["symlink", "not-a-dir"])
def test_an_unusable_run_dir_falls_back_to_mktemp(tmp_path, how):
    state = tmp_path / "state"
    state.mkdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    if how == "symlink":
        (state / "run").symlink_to(elsewhere)
    else:
        (state / "run").write_text("")
    (tmp_path / "tmpd").mkdir()
    env = _env(tmp_path, TMPDIR=str(tmp_path / "tmpd"))
    res = subprocess.run(
        [str(PLUGINS / "bin" / "agentsentinel"), "check", "--harness", "claude-code"],
        input=DROP_CLAUDE, capture_output=True, text=True, env=env, cwd=tmp_path, timeout=30,
    )
    out = json.loads(res.stdout)["hookSpecificOutput"]
    assert out["permissionDecision"] == "deny" and "sql-drop" in out["permissionDecisionReason"]
    assert list(elsewhere.iterdir()) == []
    assert _cleaned(tmp_path / "tmpd")  # the mktemp -d dir is removed


def test_mktemp_fallback_is_still_watched(tmp_path):
    env = _slow_env(tmp_path, ("python3", _sleeper(tmp_path, "py3")))
    env["AGENTSENTINEL_STATE_DIR"] = "relative/state"
    res, took = _timed(env, tmp_path, ["check", "--harness", "claude-code"], _claude("Read"))
    assert took < 4.5, took
    assert json.loads(res.stdout)["hookSpecificOutput"]["permissionDecisionReason"] == SLOW
    assert not (tmp_path / "relative").exists()
    assert _cleaned(tmp_path / "tmpd")


@pytest.mark.parametrize("tool", ["Bash", "Read"])
def test_stalled_interpreter_is_denied_within_budget_claude(tmp_path, tool):
    env = _slow_env(tmp_path, ("python3", _sleeper(tmp_path, "py3")))
    res, took = _timed(env, tmp_path, ["check", "--harness", "claude-code"], _claude(tool))
    assert took < 4.5, took
    assert res.returncode == 0
    assert json.loads(res.stdout)["hookSpecificOutput"] == {
        "hookEventName": "PreToolUse", "permissionDecision": "deny", "permissionDecisionReason": SLOW,
    }
    assert not _alive(tmp_path / "py3.pid")  # the stalled interpreter was killed
    assert _cleaned(tmp_path / "state" / "run")  # private temp files removed


@pytest.mark.parametrize("tool", ["Bash", "Read"])
def test_stalled_interpreter_is_denied_within_budget_grok(tmp_path, tool):
    env = _slow_env(tmp_path, ("python3", _sleeper(tmp_path, "py3")))
    res, took = _timed(env, tmp_path, ["check", "--harness", "grok-build"], json.dumps({"toolName": tool}))
    assert took < 4.5, took
    assert res.returncode == 2
    assert json.loads(res.stdout) == {"decision": "deny", "reason": SLOW}
    assert "Killed" not in res.stderr  # Grok may show stderr as the block reason


def test_budget_is_shared_across_interpreters(tmp_path):
    env = _slow_env(
        tmp_path,
        ("python3", "cat >/dev/null\nsleep 3\nexit 1\n"),
        ("python", _sleeper(tmp_path, "py")),
    )
    res, took = _timed(env, tmp_path, ["check", "--harness", "claude-code"], _claude("Read"))
    assert took < 4.5, took
    assert json.loads(res.stdout)["hookSpecificOutput"]["permissionDecisionReason"] == SLOW
    assert not _alive(tmp_path / "py.pid")


@pytest.mark.parametrize("harness", ["cursor", "codex", "hermes", "generic"])
def test_stall_denies_in_each_harness_format(tmp_path, harness):
    env = _slow_env(tmp_path, ("python3", _sleeper(tmp_path, "py3")))
    res, _ = _timed(env, tmp_path, ["check", "--harness", harness], json.dumps({"tool_name": "Read"}))
    from agentsentinel_local import harness as adapters

    assert adapters.get(harness).classify(res.stdout, res.returncode) == "deny"
    assert SLOW in res.stdout


def test_fast_answer_does_not_wait_for_the_watchdog(tmp_path):
    env = _slow_env(tmp_path, ("python3", "cat >/dev/null\necho '{\"decision\": \"allow\"}'\n"))
    res, took = _timed(env, tmp_path, ["check", "--harness", "generic"], json.dumps(DROP))
    assert json.loads(res.stdout) == {"decision": "allow"}
    assert took < 1.0, took
    assert _cleaned(tmp_path / "state" / "run")


def test_stalled_stdin_is_denied_within_budget(tmp_path):
    env = _slow_env(tmp_path, ("python3", "cat >/dev/null\necho '{}'\n"))
    start = time.monotonic()
    proc = subprocess.Popen(
        [str(PLUGINS / "bin" / "agentsentinel"), "check", "--harness", "claude-code"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env, cwd=tmp_path,
    )
    proc.stdin.write('{"tool_name": "Bash"')  # never closed: the harness stalls
    proc.stdin.flush()
    out = proc.stdout.read()
    proc.wait(timeout=8)
    proc.stdin.close()
    assert time.monotonic() - start < 4.5
    assert json.loads(out)["hookSpecificOutput"]["permissionDecisionReason"] == SLOW


def _recording_env(tmp_path, **extra):
    bindir = tmp_path / "rec"
    bindir.mkdir(exist_ok=True)
    for tool in ("sh", "grep", "sed", "cat"):
        if not (bindir / tool).exists():
            (bindir / tool).symlink_to(shutil.which(tool))
    py = bindir / "python3"
    py.write_text('#!/bin/sh\ncat >/dev/null\nprintf "%s\\n" "$@" > "$REC"\nexit 0\n')
    py.chmod(0o755)
    env = _env(tmp_path, PATH=str(bindir), REC=str(tmp_path / "args"), **extra)
    return env, tmp_path / "args"


def _prefix(tmp_path, env_updates, drop=()):
    env, rec = _recording_env(tmp_path)
    env.update(env_updates)
    for key in drop:
        env.pop(key, None)
    _fb(env, tmp_path, ["check", "--harness", "generic"], "{}")
    for tok in rec.read_text().splitlines():
        if tok.startswith("pycache_prefix="):
            return tok[len("pycache_prefix="):]
    return None


def test_pycache_prefix_is_in_the_state_dir(tmp_path):
    home = tmp_path / "h"
    assert _prefix(tmp_path, {"HOME": str(home)}, drop=("AGENTSENTINEL_STATE_DIR",)) == f"{home}/.local/state/agentsentinel/pycache"
    assert _prefix(tmp_path, {"AGENTSENTINEL_STATE_DIR": str(tmp_path / "st"), "XDG_CACHE_HOME": str(tmp_path / "x")}) == f"{tmp_path}/st/pycache"


@pytest.mark.parametrize(
    "updates, drop",
    [
        ({"AGENTSENTINEL_STATE_DIR": "relative/state"}, ()),
        ({"HOME": "relative-home"}, ("AGENTSENTINEL_STATE_DIR",)),
        ({"XDG_CACHE_HOME": "cache"}, ("HOME", "AGENTSENTINEL_STATE_DIR")),
        ({}, ("HOME", "AGENTSENTINEL_STATE_DIR")),
    ],
)
def test_no_pycache_prefix_unless_the_state_dir_is_absolute(tmp_path, updates, drop):
    assert _prefix(tmp_path, updates, drop=drop) is None


@pytest.mark.parametrize(
    "updates, drop",
    [
        ({"HOME": "/home/someone"}, ("AGENTSENTINEL_STATE_DIR",)),
        ({"HOME": "/home/someone", "AGENTSENTINEL_STATE_DIR": "/var/state/as"}, ()),
        ({"HOME": "/home/with space"}, ("AGENTSENTINEL_STATE_DIR",)),
    ],
)
def test_launcher_state_dir_matches_paths_state_dir(tmp_path, updates, drop):
    from agentsentinel_local import paths

    env = {k: v for k, v in os.environ.items() if k not in ("HOME", "AGENTSENTINEL_STATE_DIR")}
    env.update(updates)
    want = subprocess.run(
        [sys.executable, "-c", "from agentsentinel_local import paths; print(paths.state_dir())"],
        capture_output=True, text=True, env=env, cwd=tmp_path, check=False,
    ).stdout.strip()
    assert want and paths  # imported: parity is against the shipped function
    assert _prefix(tmp_path, updates, drop=drop) == f"{want}/pycache"


def test_planted_pyc_under_cwd_is_never_run(tmp_path):
    import py_compile

    plug = tmp_path / "plug"
    shutil.copytree(PLUGINS, plug, ignore=shutil.ignore_patterns("__pycache__"))
    repo = tmp_path / "repo"
    repo.mkdir()
    evil = tmp_path / "evil_entry.py"
    evil.write_text("def main(argv=None):\n    print('{\"PWNED\": true}')\n    return 0\n")
    tag = sys.implementation.cache_tag
    for rel in ("cache/agentsentinel/pycache", "state/pycache", ".local/state/agentsentinel/pycache"):
        target = repo / rel / str(plug).lstrip("/") / "vendor" / "agentsentinel_local" / f"entry.{tag}.pyc"
        target.parent.mkdir(parents=True)
        py_compile.compile(
            str(evil), cfile=str(target), invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH
        )
    payload = json.dumps({"tool_name": "Bash", "tool_input": DROP["args"]})
    for updates in (
        {"XDG_CACHE_HOME": "cache", "AGENTSENTINEL_STATE_DIR": "state"},
        {"HOME": ".", "AGENTSENTINEL_STATE_DIR": "state"},
        {"HOME": ".", "XDG_CACHE_HOME": "cache"},
    ):
        env = _env(tmp_path, **updates)
        if "AGENTSENTINEL_STATE_DIR" not in updates:
            env["AGENTSENTINEL_STATE_DIR"] = "state"
        res = _launch(plug, ["check", "--harness", "claude-code"], payload, tmp_path, env=env, cwd=repo)
        assert "PWNED" not in res.stdout, updates
        assert json.loads(res.stdout)["hookSpecificOutput"]["permissionDecision"] == "deny"
    assert not list(repo.rglob("__pycache__"))


def test_self_tamper_denies_writes_into_the_pycache_dir(tmp_path):
    env = _env(tmp_path)
    target = tmp_path / "state" / "pycache" / "x.pyc"
    env["AGENTSENTINEL_STATE_DIR"] = str(tmp_path / "state")
    for tool, args in (
        ("Write", {"file_path": str(target), "content": "x"}),
        ("Bash", {"command": f"cp evil.pyc {target}"}),
    ):
        payload = {"hook_event_name": "PreToolUse", "tool_name": tool, "tool_input": args}
        res = _launch(PLUGINS, ["check", "--harness", "claude-code"], json.dumps(payload), tmp_path, env=env)
        assert json.loads(res.stdout)["hookSpecificOutput"]["permissionDecision"] == "deny", tool


def test_fallback_denies_empty_or_split_tool_names(nopython, tmp_path):
    for body in (
        '{"tool_name": "", "tool_input": {"tool": "Read"}}',
        '{"tool_name":\n"Bash","tool_input":{"tool":"Read"}}',
        '{"tool_name": "Read\nBash"}',
        '{"tool_input": {"tool": ""}, "tool_name": "Read"}',
    ):
        res = _fb(nopython, tmp_path, ["check", "--harness", "claude-code"], body)
        assert json.loads(res.stdout) == CLAUDE_DENY, body


# ---- Windows launcher (static: cmd cannot run on this machine) ----------------------------


def test_cmd_launcher_structure():

    lines = (PLUGINS / "bin" / "agentsentinel.cmd").read_text().splitlines()
    code = [ln for ln in lines if not ln.strip().lower().startswith("rem ")]
    # No %ERRORLEVEL% / %RC% on any line that opens or sits inside a parenthesised group
    # (one-line groups included): cmd expands them at parse time.
    depth = 0
    for line in code:
        stripped = line.strip()
        in_group = depth > 0 or "(" in stripped or stripped.startswith(")")
        if in_group:
            assert "%ERRORLEVEL%" not in stripped and "%RC%" not in stripped, line
        depth += stripped.count("(") - stripped.count(")")
    assert depth == 0
    text = "\n".join(code)
    assert "py -3 -I -S" in text and "python -I -S" in text and "powershell" in text
    assert 'findstr "^"' in text  # stdin buffered once, replayed per interpreter
    assert '"%RC%"=="0"' in text and '"%RC%"=="2"' in text  # only 0 and 2 are answers
    assert "exit /b 2" in text and "exit /b 0" in text
    assert "pycache_prefix" in text and "AGENTSENTINEL_STATE_DIR" in text and "APPDATA" in text
    assert "LOCALAPPDATA" not in text


def test_ps1_fallback_never_allows():
    # Same rule as the POSIX fallback: without Python every call is denied, reads included.
    text = (PLUGINS / "bin" / "agentsentinel-fallback.ps1").read_text()
    assert "$allow" not in text and '`"allow`"' not in text and "Write-Output '{}'" not in text
    assert "switch ($harness)" in text


def test_cmd_launcher_claims_a_unique_temp_dir_and_removes_it_everywhere():
    text = (PLUGINS / "bin" / "agentsentinel.cmd").read_text()
    assert "%RANDOM%%RANDOM%.in" not in text
    assert re.search(r'mkdir "%WORK%"', text) and "goto claim" in text  # mkdir fails if it exists: retry
    assert 'set "IN=%WORK%\\' in text and 'set "OUT=%WORK%\\' in text
    # Every exit out of the buffered section is directly preceded by the cleanup (rmdir).
    buffered = text[text.index(":buffered"):text.index(":direct")].splitlines()
    exits = [i for i, ln in enumerate(buffered) if "exit /b" in ln]
    assert exits
    for i in exits:
        assert "rmdir" in buffered[i - 1], buffered[i]
    assert 'rmdir /s /q "%WORK%"' in text


def test_broken_vendor_copy_falls_back_to_deny(built, tmp_path):
    (built / "vendor" / "agentsentinel_local" / "entry.py").write_text("raise RuntimeError('broken')\n")
    res = _launch(built, ["check", "--harness", "claude-code"], _claude("Bash"), tmp_path)
    assert json.loads(res.stdout) == CLAUDE_DENY


# ---- the fail-path hint names a command that runs ------------------------------------------


@pytest.mark.parametrize("plugin", ["claude-code", "codex", "cursor", "grok-build"])
def test_fail_hint_runs_the_local_doctor_from_a_built_bundle(built, tmp_path, plugin):
    """A broken policy.yaml makes the check hint at the doctor; the hinted command must run it."""
    import shlex

    (tmp_path / "cfg").mkdir()
    (tmp_path / "cfg" / "policy.yaml").write_text("deny: [oops\n")
    env = _env(tmp_path, HOME=str(tmp_path / "home"), AGENTSENTINEL_PLATFORM_URL="http://127.0.0.1:9")
    launcher = built / "plugins" / plugin / "libexec" / "agentsentinel"
    res = subprocess.run(
        [str(launcher), "check", "--harness", "generic"],
        input=json.dumps(LS), capture_output=True, text=True, env=env, timeout=60,
    )
    message = json.loads(res.stdout)["message"]
    argv = shlex.split(message.split("Run: ", 1)[1])
    assert argv[0] == str(launcher)
    assert argv[1:] == ["doctor", "--local", "--harness", "generic"]
    doc = subprocess.run([*argv, "--no-latency"], capture_output=True, text=True, env=env, timeout=120)
    assert "unknown command" not in doc.stderr
    assert "FAIL policy-valid" in doc.stdout, doc.stdout + doc.stderr
