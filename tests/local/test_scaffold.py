"""Scaffold tests for the stdlib-only ``agentsentinel_local`` package."""
from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import agentsentinel_local

PKG_DIR = Path(agentsentinel_local.__file__).parent


def test_stdlib_only() -> None:
    files = sorted(PKG_DIR.rglob("*.py"))
    assert files
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"), feature_version=(3, 9))
        for node in tree.body:
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                names = [(node.module or "").split(".")[0]]
            for name in names:
                assert name in sys.stdlib_module_names or name == "agentsentinel_local", (
                    f"{path.name}: non-stdlib top-level import {name!r}"
                )


def test_import_is_fast() -> None:
    code = (
        "import agentsentinel_local, agentsentinel_local.paths, "
        "agentsentinel_local.constraints, agentsentinel_local.pricing, "
        "agentsentinel_local.yaml_lite, agentsentinel_local.call, "
        "agentsentinel_local.shell, agentsentinel_local.detectors, "
        "agentsentinel_local.presets, agentsentinel_local.policy, "
        "agentsentinel_local.state, agentsentinel_local.init_cmd, "
        "agentsentinel_local.locking, agentsentinel_local.ledger, agentsentinel_local.spend, "
        "agentsentinel_local.engine, agentsentinel_local.offers, "
        "agentsentinel_local.allow_once, agentsentinel_local.harness, "
        "agentsentinel_local.harness.claude_code, agentsentinel_local.harness.codex, "
        "agentsentinel_local.harness.cursor, agentsentinel_local.harness.grok_build, "
        "agentsentinel_local.harness.hermes, agentsentinel_local.harness.openclaw, "
        "agentsentinel_local.harness.generic, "
        "agentsentinel_local.telemetry, agentsentinel_local.hosted, agentsentinel_local.doctor_local, agentsentinel_local.cli, agentsentinel_local.entry"
    )
    proc = subprocess.run(
        [sys.executable, "-X", "importtime", "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    modules = {line.split("|")[-1].strip().split(".")[0] for line in proc.stderr.splitlines()}
    assert "agentsentinel_local" in modules
    for forbidden in ("agent_sentinel", "yaml", "pydantic", "httpx"):
        assert forbidden not in modules


def test_sdk_reexports() -> None:
    import agent_sentinel._defaults as sdk_defaults
    import agent_sentinel.constraints as sdk_constraints
    import agent_sentinel.integrations.pricing as sdk_pricing
    import agentsentinel_local._defaults as local_defaults
    import agentsentinel_local.constraints as local_constraints
    import agentsentinel_local.pricing as local_pricing

    assert sdk_constraints.validate_constraints is local_constraints.validate_constraints
    assert sdk_pricing.calculate_token_cost is local_pricing.calculate_token_cost
    assert sdk_defaults.DEFAULT_PLATFORM_URL == local_defaults.DEFAULT_PLATFORM_URL


def test_version() -> None:
    assert agentsentinel_local.__version__ == "0.1.0"


def test_paths_env_overrides(monkeypatch, tmp_path) -> None:
    from agentsentinel_local import paths

    monkeypatch.setenv("AGENTSENTINEL_CONFIG_DIR", "/x")
    monkeypatch.setenv("AGENTSENTINEL_STATE_DIR", str(tmp_path))
    assert paths.config_dir() == Path("/x")
    assert paths.policy_path() == Path("/x/policy.yaml")
    assert paths.local_state_path() == Path("/x/local.json")
    assert paths.state_dir() == tmp_path


def test_paths_defaults(monkeypatch) -> None:
    from agentsentinel_local import paths

    monkeypatch.delenv("AGENTSENTINEL_CONFIG_DIR", raising=False)
    monkeypatch.delenv("AGENTSENTINEL_STATE_DIR", raising=False)
    monkeypatch.setattr(paths.sys, "platform", "linux")
    monkeypatch.setenv("HOME", "/home/u")
    assert paths.policy_path() == Path("/home/u/.config/agentsentinel/policy.yaml")
    assert paths.state_dir() == Path("/home/u/.local/state/agentsentinel")


def test_paths_windows(monkeypatch) -> None:
    from agentsentinel_local import paths

    monkeypatch.delenv("AGENTSENTINEL_CONFIG_DIR", raising=False)
    monkeypatch.delenv("AGENTSENTINEL_STATE_DIR", raising=False)
    monkeypatch.setattr(paths.sys, "platform", "win32")
    monkeypatch.setenv("APPDATA", "/appdata")
    assert paths.config_dir() == Path("/appdata/agentsentinel")
    assert paths.state_dir() == Path("/appdata/agentsentinel")


def test_platform_url_precedence(monkeypatch) -> None:
    from agentsentinel_local import _defaults, paths

    monkeypatch.delenv("AGENT_SENTINEL_PLATFORM_URL", raising=False)
    monkeypatch.delenv("AGENT_SENTINEL_URL", raising=False)
    assert paths.platform_url() == _defaults.DEFAULT_PLATFORM_URL
    monkeypatch.setenv("AGENT_SENTINEL_URL", "https://b.example/")
    assert paths.platform_url() == "https://b.example"
    monkeypatch.setenv("AGENT_SENTINEL_PLATFORM_URL", " https://a.example ")
    assert paths.platform_url() == "https://a.example"
