"""The cross-agent install skill (skills/agentsentinel/SKILL.md).

It only tells a reader how to install the plugin; every install command must be the one the
plugin READMEs give, and it must not overclaim.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
SKILL = REPO / "skills" / "agentsentinel" / "SKILL.md"
OLD_SKILL = REPO / "skills" / "agent-sentinel" / "SKILL.md"
PLUGINS_README = REPO / "integrations" / "agent-plugins" / "README.md"
OPENCLAW_README = REPO / "integrations" / "openclaw-plugin" / "README.md"
DESC = "Caps what your agent can spend and blocks destructive actions. Free, local, no account."
SENTENCE = "This skill does not enforce anything; the agentsentinel plugin does."

# Install commands per harness, as the READMEs give them.
INSTALL = {
    "claude-code": [
        "claude plugin marketplace add agent-sentinel/agent-plugins",
        "claude plugin install agentsentinel@agentsentinel",
    ],
    "codex": [
        "codex plugin marketplace add agent-sentinel/agent-plugins",
        "codex plugin add agentsentinel@agentsentinel",
    ],
    "grok-build": [
        "grok plugin marketplace add agent-sentinel/agent-plugins",
        "grok plugin install agentsentinel --trust",
    ],
    "hermes": ["hermes plugins install agent-sentinel/agent-plugins/plugins/hermes --enable"],
    "openclaw": ["openclaw plugins install agentsentinel-openclaw --accept-capabilities"],
}


def split(text: str) -> tuple[dict[str, str], str]:
    m = re.match(r"---\n(.*?)\n---\n(.*)", text, re.S)
    assert m, "missing frontmatter"
    fields = {}
    for line in m.group(1).splitlines():
        k, _, v = line.partition(":")
        fields[k.strip()] = v.strip()
    return fields, m.group(2)


@pytest.fixture(scope="module")
def text() -> str:
    return SKILL.read_text()


def test_frontmatter(text):
    fields, _ = split(text)
    assert fields["name"] == "agentsentinel" == SKILL.parent.name
    assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", fields["name"]) and len(fields["name"]) <= 64
    assert fields["description"].startswith(DESC)
    assert 0 < len(fields["description"]) <= 1024
    assert "license" in fields


@pytest.mark.parametrize("harness", sorted(INSTALL))
def test_install_commands_present_and_match_readmes(text, harness):
    source = OPENCLAW_README.read_text() if harness == "openclaw" else PLUGINS_README.read_text()
    for cmd in INSTALL[harness]:
        assert cmd in source, f"{cmd!r} not in the plugin README"
        assert cmd in text, f"{cmd!r} not in the skill"


def test_cursor_is_ui_install(text):
    assert "Cursor" in text
    assert "cursor plugin" not in text.lower()


def test_verbatim_sentence_and_threat_model(text):
    assert SENTENCE in text
    low = text.lower()
    assert "careless" in low
    assert "turn it off" in low or "turn them off" in low
    assert "macos and linux" in low and "windows is not supported" in low


def test_no_overclaims_or_private_names(text):
    assert not re.search(r"(?<!not )(?<!n.t )stops? (a )?(malicious|adversarial)", text, re.I)
    assert not re.search(r"https?://[^\s)]*(railway|api\.agentsentinel)", text, re.I)
    assert "agent-sentinel/agent-sentinel" not in text and "integrations/" not in text
    assert not re.search(r"[A-Z]{2,5}-\d+", text)


def test_runtime_command_only_where_installed(text):
    # No plugin installs agentsentinel-runtime; it appears only as an optional SDK tool.
    for line in text.splitlines():
        if "agentsentinel-runtime" in line:
            assert "SDK" in line
    assert "hermes agentsentinel" in text and "openclaw agentsentinel" in text


def test_plugin_commands_are_named_by_the_launcher_path(text):
    """R60: the four hook plugins put nothing on PATH; their messages print the launcher path."""
    assert "'<path>/libexec/agentsentinel' doctor --local --harness <your agent>" in text
    assert "pipx install agentsentinel-sdk" in text  # the PyPI package name
    assert "pipx install agent-sentinel " not in text and "on PyPI" not in text
    assert "no command on your PATH" in text
    assert '"AgentSentinel is on" message' in text  # where <path> comes from


def test_self_change_wording_is_honest(text):
    """R61: blocking the agent from these commands is best effort, not a boundary."""
    assert "unless you sign in or turn on telemetry" in text
    assert "not against an agent that works around it" in text
    assert "interactive terminal" in text
    assert not re.search(r"agent cannot run|whichever name it uses", text, re.I)


def test_old_skill_points_to_plugin():
    body = OLD_SKILL.read_text().split("---", 2)[2]
    assert "plugins install agentsentinel-openclaw" in body
