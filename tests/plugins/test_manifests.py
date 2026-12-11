"""Plugin manifests for Claude Code, Codex, Cursor and Grok Build.

Every field checked here is one the harness hook brief lists or one the installed tool was
seen to accept (see the Task 14 report). Run with the SDK suite.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
ROOT = REPO / "integrations" / "agent-plugins"
PLUGINS = ROOT / "plugins"
NAME = "agentsentinel"
DESC = "Caps what your agent can spend and blocks destructive actions. Free, local, no account."
LAUNCHER = "libexec/agentsentinel"

# plugin dir -> (manifest path inside it, plugin-root variable, --harness value)
HARNESSES = {
    "claude-code": (".claude-plugin/plugin.json", "CLAUDE_PLUGIN_ROOT", "claude-code"),
    "codex": ("plugin.json", "PLUGIN_ROOT", "codex"),
    "cursor": (".cursor-plugin/plugin.json", "CURSOR_PLUGIN_ROOT", "cursor"),
    "grok-build": (".claude-plugin/plugin.json", "GROK_PLUGIN_ROOT", "grok-build"),
}


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def cmd(plugin: str, *args: str) -> str:
    var = HARNESSES[plugin][1]
    return f'"${{{var}}}"/{LAUNCHER} ' + " ".join(args)


def check_cmd(plugin: str) -> str:
    return cmd(plugin, "check", "--harness", HARNESSES[plugin][2])


def hooks(plugin: str) -> dict:
    return load(PLUGINS / plugin / "hooks" / "hooks.json")


def handlers(plugin: str, event: str) -> list:
    """Every handler under ``event``, flattened (Claude-style matcher groups or Cursor's flat list)."""
    out = []
    for entry in hooks(plugin)["hooks"].get(event, []):
        out.extend(entry.get("hooks", [entry]))
    return out


# ---- plugin manifests -------------------------------------------------------------------------


@pytest.mark.parametrize("plugin", sorted(HARNESSES))
def test_plugin_manifest_name_and_verbatim_description(plugin):
    manifest = load(PLUGINS / plugin / HARNESSES[plugin][0])
    assert manifest["name"] == NAME
    assert manifest["description"] == DESC
    version = load(ROOT / "vendor" / "BUNDLE.json")["version"]
    assert manifest["version"] == version


def test_codex_manifest_declares_agent_plugins_schema():
    manifest = load(PLUGINS / "codex" / "plugin.json")
    assert manifest["$schema"] == "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json"


@pytest.mark.parametrize("plugin", sorted(HARNESSES))
def test_no_mcp_server_ships(plugin):
    assert not list((PLUGINS / plugin).rglob(".mcp.json"))
    assert not list((PLUGINS / plugin).rglob("mcp.json"))
    manifest = load(PLUGINS / plugin / HARNESSES[plugin][0])
    assert "mcpServers" not in manifest


@pytest.mark.parametrize("plugin", sorted(HARNESSES))
def test_plugin_dir_carries_its_own_launcher_and_core(plugin):
    # libexec/, not bin/: Claude Code exposes a plugin's bin/ as commands and the plugin
    # directory refuses plugins with files in bin/ (R47).
    assert not (PLUGINS / plugin / "bin").exists()
    assert (PLUGINS / plugin / LAUNCHER).is_file()
    assert (PLUGINS / plugin / "vendor" / "run.py").is_file()
    assert (PLUGINS / plugin / "vendor" / "agentsentinel_local" / "entry.py").is_file()


# ---- hooks ------------------------------------------------------------------------------------


def test_claude_code_hooks():
    pre = hooks("claude-code")["hooks"]["PreToolUse"]
    assert [g["matcher"] for g in pre] == ["*"]
    assert handlers("claude-code", "PreToolUse") == [
        {"type": "command", "command": check_cmd("claude-code"), "timeout": 5, "onFailure": "block"}
    ]
    assert handlers("claude-code", "SessionStart") == [
        {"type": "command", "command": cmd("claude-code", "status", "--first-run", "--harness", "claude-code"), "timeout": 5}
    ]
    assert set(hooks("claude-code")["hooks"]) == {"PreToolUse", "SessionStart"}


def test_codex_hooks():
    pre = hooks("codex")["hooks"]["PreToolUse"]
    assert [g["matcher"] for g in pre] == ["*"]
    # Codex has no fail-closed field: the launcher never exits with a code Codex reads as allow.
    assert handlers("codex", "PreToolUse") == [{"type": "command", "command": check_cmd("codex"), "timeout": 5}]
    assert handlers("codex", "PostModelRequest") == [
        {"type": "command", "command": cmd("codex", "usage", "--harness", "codex"), "timeout": 5}
    ]
    assert handlers("codex", "SessionStart") == [
        {"type": "command", "command": cmd("codex", "status", "--first-run", "--harness", "codex"), "timeout": 5}
    ]
    assert set(hooks("codex")["hooks"]) == {"PreToolUse", "PostModelRequest", "SessionStart"}


def test_cursor_hooks():
    data = hooks("cursor")
    assert data["version"] == 1
    events = {"beforeShellExecution", "beforeMCPExecution", "preToolUse"}
    assert set(data["hooks"]) == events
    for event in events:
        assert data["hooks"][event] == [{"command": check_cmd("cursor"), "timeout": 5, "failClosed": True}], event


def test_grok_build_hooks():
    pre = hooks("grok-build")["hooks"]["PreToolUse"]
    assert [g["matcher"] for g in pre] == ["*"]
    assert handlers("grok-build", "PreToolUse") == [
        {"type": "command", "command": check_cmd("grok-build"), "timeout": 5, "failClosed": True}
    ]
    assert handlers("grok-build", "SessionStart") == [
        {"type": "command", "command": cmd("grok-build", "status", "--first-run", "--harness", "grok-build"), "timeout": 5}
    ]
    assert set(hooks("grok-build")["hooks"]) == {"PreToolUse", "SessionStart"}


@pytest.mark.parametrize("plugin", sorted(HARNESSES))
def test_every_check_hook_has_a_five_second_timeout(plugin):
    events = hooks(plugin)["hooks"]
    found = [h for e in events for h in handlers(plugin, e) if " check " in h["command"]]
    assert found and all(h["timeout"] == 5 for h in found)


# ---- marketplaces -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("index", "plugin"),
    [
        (".claude-plugin/marketplace.json", "claude-code"),
        (".grok-plugin/marketplace.json", "grok-build"),
        (".cursor-plugin/marketplace.json", "cursor"),
    ],
)
def test_claude_style_marketplaces(index, plugin):
    data = load(ROOT / index)
    assert data["name"] == NAME
    assert data["owner"]["name"]
    assert data["plugins"] == [
        {"name": NAME, "source": f"./plugins/{plugin}", "description": DESC, "version": data["plugins"][0]["version"]}
    ]
    assert data["plugins"][0]["version"] == load(ROOT / "vendor" / "BUNDLE.json")["version"]


def test_codex_marketplace():
    data = load(ROOT / ".agents" / "plugins" / "marketplace.json")
    assert data["name"] == NAME
    assert data["plugins"] == [
        {
            "name": NAME,
            "source": {"source": "local", "path": "./plugins/codex"},
            # Codex 0.174 accepts only ON_INSTALL or ON_USE; nothing ever asks for auth (no account).
            "policy": {"installation": "AVAILABLE", "authentication": "ON_USE"},
            "category": "security",
        }
    ]


def test_listings_say_macos_and_linux_only():
    """R46/R49: the platform note is on the marketplace level and in the README; the plugin
    tagline itself stays verbatim (checked per manifest and marketplace entry above)."""
    for index in (".claude-plugin", ".grok-plugin", ".cursor-plugin"):
        data = load(ROOT / index / "marketplace.json")
        assert data["description"] == "AgentSentinel plugins for coding agents. macOS and Linux; Windows not supported yet."
        assert [p["description"] for p in data["plugins"]] == [DESC]
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "macOS and Linux" in readme and "Windows is not supported yet" in readme
    assert "py -3" not in readme and ".cmd" not in readme


def test_readme_self_change_wording_is_honest():
    """R61: no claim that the agent cannot run the self-change commands."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "cannot run the commands" not in readme and "whichever name it uses" not in readme
    assert "not a boundary against an agent that works around it" in readme
    assert "need you at an interactive terminal" in readme
    assert '"AgentSentinel is on" message' in readme
    assert "or turn on anonymous install counts" in readme


def test_marketplace_sources_exist():
    for index in (".claude-plugin", ".grok-plugin", ".cursor-plugin"):
        for entry in load(ROOT / index / "marketplace.json")["plugins"]:
            assert (ROOT / entry["source"]).is_dir()
    for entry in load(ROOT / ".agents" / "plugins" / "marketplace.json")["plugins"]:
        assert (ROOT / entry["source"]["path"]).is_dir()


# ---- public text ------------------------------------------------------------------------------

_FORBIDDEN = [
    re.compile(r"api\.agentsentinel\.dev|platform\.agentsentinel\.dev"),
    re.compile(r"nexel|brightnode|squasher", re.IGNORECASE),
    re.compile(r"\bASE-\d+\b"),
    re.compile(r"(?<![\w/])(apps|packages)/[a-z-]+/|(?<![\w/.-])scripts/\w|\bwiki/"),
]


def _public_files():
    for path in ROOT.rglob("*"):
        if "vendor" in path.relative_to(ROOT).parts or not path.is_file():
            continue
        if path.suffix in (".json", ".md"):
            yield path


def test_public_text_names_no_host_codename_ticket_or_repo_path():
    files = list(_public_files())
    assert len(files) >= 12
    for path in files:
        text = path.read_text(encoding="utf-8")
        for pattern in _FORBIDDEN:
            assert not pattern.search(text), f"{path.relative_to(ROOT)}: {pattern.pattern}"
