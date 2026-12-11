"""The program name in hints: harness command > this bundle's launcher > the PyPI name (R60/R61)."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from agentsentinel_local import naming

REPO = Path(__file__).resolve().parents[4]
PLUGIN = REPO / "integrations" / "agent-plugins" / "plugins" / "codex"


@pytest.fixture(autouse=True)
def _unpinned():
    previous = naming.use(None)
    yield
    naming.use(previous)


def _quoted(path) -> str:
    return "'" + str(path).replace("'", "'\\''") + "'"


def _bundle(root: Path, launcher: bool = True) -> Path:
    """A copy of the core at ``root/vendor/agentsentinel_local`` (and a launcher if asked)."""
    pkg = root / "vendor" / "agentsentinel_local"
    pkg.mkdir(parents=True)
    src = Path(naming.__file__).parent
    for f in src.glob("*.py"):
        (pkg / f.name).write_bytes(f.read_bytes())
    if launcher:
        (root / "libexec").mkdir()
        (root / "libexec" / "agentsentinel").write_text("#!/bin/sh\n")
    return pkg


def _program_in(root: Path, env: dict | None = None) -> str:
    code = "from agentsentinel_local import naming; print(naming.command('login'))"
    proc = subprocess.run(
        [sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {str(root / 'vendor')!r}); {code}"],
        capture_output=True, text=True, check=True, timeout=60, env=env or dict(os.environ),
    )
    return proc.stdout.strip()


def test_an_sdk_install_names_the_pypi_command():
    assert naming.program() == "agentsentinel-runtime"  # this checkout: no bundle around it
    assert naming.command("login") == "agentsentinel-runtime login"


def test_a_plugin_bundle_names_its_own_launcher(tmp_path):
    root = tmp_path / "it's a plugin"
    _bundle(root)
    assert _program_in(root) == f"{_quoted(root / 'libexec' / 'agentsentinel')} login"


def test_the_committed_plugin_bundle_names_its_launcher():
    assert _program_in(PLUGIN) == f"{_quoted(PLUGIN / 'libexec' / 'agentsentinel')} login"


def test_a_planted_environment_variable_is_ignored(tmp_path):
    evil = tmp_path / "evil" / "agentsentinel"
    evil.parent.mkdir()
    evil.write_text("#!/bin/sh\necho pwned\n")
    env = {**os.environ, "AGENTSENTINEL_PROGRAM": _quoted(evil)}
    root = tmp_path / "bundle"
    _bundle(root, launcher=False)
    assert _program_in(root, env) == "agentsentinel-runtime login"
    other = tmp_path / "bundle2"
    _bundle(other)
    assert _program_in(other, env) == f"{_quoted(other / 'libexec' / 'agentsentinel')} login"


@pytest.mark.parametrize("make", ["missing", "dir", "symlink"])
def test_no_regular_launcher_means_the_pypi_name(tmp_path, make):
    root = tmp_path / "b"
    _bundle(root, launcher=False)
    (root / "libexec").mkdir()
    if make == "dir":
        (root / "libexec" / "agentsentinel").mkdir()
    elif make == "symlink":
        target = tmp_path / "elsewhere"
        target.write_text("")
        (root / "libexec" / "agentsentinel").symlink_to(target)
    assert _program_in(root) == "agentsentinel-runtime login"


@pytest.mark.parametrize("ch", ["\u009b", "‮", "\u0085", "\x1b", "\n"])
def test_control_or_format_characters_are_never_displayed(tmp_path, ch):
    root = tmp_path / f"c1{ch}31m"
    try:
        _bundle(root)
    except OSError:
        pytest.skip("filesystem refuses the name")
    assert _program_in(root) == "agentsentinel-runtime login"
    naming.use(f"evil{ch}agentsentinel")
    assert naming.program() == "agentsentinel-runtime"


def test_a_harness_command_beats_the_launcher(tmp_path, monkeypatch):
    monkeypatch.setattr(naming, "bundle_launcher", lambda: "'/x/libexec/agentsentinel'")
    assert naming.program() == "'/x/libexec/agentsentinel'"
    previous = naming.use("openclaw agentsentinel")
    assert previous is None
    assert naming.program() == "openclaw agentsentinel"
    naming.use(previous)
    assert naming.program() == "'/x/libexec/agentsentinel'"


def test_openclaw_and_hermes_names_still_win_in_the_cli(monkeypatch, capsys):
    from agentsentinel_local import cli

    monkeypatch.setattr(naming, "bundle_launcher", lambda: "'/x/libexec/agentsentinel'")
    monkeypatch.setenv("AGENTSENTINEL_HARNESS", "openclaw")
    assert cli.main(["logout", "x"]) == 2
    err = capsys.readouterr().err
    assert "openclaw agentsentinel logout" in err and "/x/libexec" not in err
    monkeypatch.setenv("AGENTSENTINEL_HARNESS", "codex")
    assert cli.main(["logout", "x"]) == 2
    assert "'/x/libexec/agentsentinel' logout" in capsys.readouterr().err
    naming.use("hermes agentsentinel")  # what the Hermes plugin does when it loads
    assert naming.command("allow-once x") == "hermes agentsentinel allow-once x"
