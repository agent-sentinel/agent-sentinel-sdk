"""``doctor --local``: one PASS/FAIL/SKIP line per check, each default rule proven live."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pytest

from agentsentinel_local import doctor_local, entry, harness, presets

ALL = ["claude-code", "codex", "cursor", "grok-build", "hermes", "openclaw", "generic"]
LINE = re.compile(r"^(PASS|FAIL|SKIP) [a-z][a-z0-9:-]* \S.*$")
HOOK = "agentsentinel-runtime check --harness {}"


@pytest.fixture(autouse=True)
def dirs(monkeypatch, tmp_path):
    monkeypatch.setenv("AGENTSENTINEL_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("AGENTSENTINEL_STATE_DIR", str(tmp_path / "state"))
    for var in ("CLAUDE_CONFIG_DIR", "CODEX_HOME", "GROK_HOME", "HERMES_HOME"):
        monkeypatch.delenv(var, raising=False)
    (tmp_path / "home").mkdir()
    (tmp_path / "proj").mkdir()
    return tmp_path


def run(name="claude-code", tmp=None, **kw):
    kw.setdefault("latency", False)
    kw.setdefault("home", tmp / "home" if tmp else None)
    kw.setdefault("project", tmp / "proj" if tmp else None)
    return doctor_local.run(name, **kw)


def by_id(results):
    return {cid: (status, msg) for status, cid, msg in results}


def policy(tmp, text):
    (tmp / "cfg").mkdir(exist_ok=True)
    (tmp / "cfg" / "policy.yaml").write_text(text, encoding="utf-8")


# policy-valid ---------------------------------------------------------------------------------


def test_policy_valid_without_file(dirs):
    status, msg = by_id(run(tmp=dirs))["policy-valid"]
    assert (status, msg) == ("PASS", "using coding-agent defaults (no policy file)")


def test_policy_valid_with_file(dirs):
    policy(dirs, presets.render("personal-agent"))
    status, msg = by_id(run(tmp=dirs))["policy-valid"]
    assert status == "PASS"
    assert "personal-agent" in msg


def test_policy_invalid_names_the_error(dirs):
    policy(dirs, "preset: nonsense\n")
    results = run(tmp=dirs)
    status, msg = by_id(results)["policy-valid"]
    assert status == "FAIL"
    assert "unknown preset" in msg
    assert by_id(results)["rule-live"][0] == "SKIP"  # nothing to prove without a policy


# state-writable -------------------------------------------------------------------------------


def test_state_writable_and_leaves_nothing_behind(dirs):
    status, msg = by_id(run(tmp=dirs))["state-writable"]
    assert status == "PASS"
    assert str(dirs / "state") in msg
    assert list((dirs / "state").iterdir()) == []


def test_state_not_writable(dirs):
    (dirs / "state").write_text("a file, not a directory")
    status, msg = by_id(run(tmp=dirs))["state-writable"]
    assert status == "FAIL"
    assert str(dirs / "state") in msg


# spend-file -----------------------------------------------------------------------------------


def test_spend_file_ok(dirs):
    assert by_id(run(tmp=dirs))["spend-file"][0] == "PASS"


def test_spend_file_corrupt_fails(dirs):
    spend_dir = dirs / "state" / "spend"
    spend_dir.mkdir(parents=True)
    path = spend_dir / (datetime.now().astimezone().strftime("%Y-%m-%d") + ".json")
    path.write_text("{ not json")
    status, msg = by_id(run(tmp=dirs))["spend-file"]
    assert status == "FAIL"
    assert msg == f"{path} is unreadable; delete it to reset today's spend"
    assert path.read_text() == "{ not json"  # never touched


# hook-installed -------------------------------------------------------------------------------


def _json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _hook_config(command: str) -> dict:
    return {"hooks": {"PreToolUse": [{"matcher": "*", "hooks": [{"type": "command", "command": command}]}]}}


def test_hook_missing_fails_naming_paths(dirs):
    status, msg = by_id(run("claude-code", dirs))["hook-installed"]
    assert status == "FAIL"
    assert msg.startswith("no AgentSentinel hook found in ")
    assert str(dirs / "proj" / ".claude" / "settings.json") in msg
    assert str(dirs / "home" / ".claude" / "settings.json") in msg


@pytest.mark.parametrize(
    ("name", "rel", "root"),
    [
        ("claude-code", ".claude/settings.json", "proj"),
        ("claude-code", ".claude/settings.json", "home"),
        ("grok-build", ".grok/hooks/agentsentinel.json", "home"),
        ("grok-build", ".grok/hooks/agentsentinel.json", "proj"),
        ("cursor", ".cursor/hooks.json", "proj"),
        ("cursor", ".cursor/hooks.json", "home"),
    ],
)
def test_hook_found(dirs, name, rel, root):
    _json(dirs / root / rel, _hook_config(f'"${{CLAUDE_PLUGIN_ROOT}}"/bin/{HOOK.format(name)}'))
    status, msg = by_id(run(name, dirs))["hook-installed"]
    assert status == "PASS", msg
    assert str(dirs / root / rel) in msg


def test_hook_must_be_a_check_command(dirs):
    _json(dirs / "proj" / ".claude" / "settings.json", _hook_config("agentsentinel-runtime usage --harness codex"))
    _json(dirs / "home" / ".claude" / "settings.json", _hook_config("other-tool check"))
    assert by_id(run("claude-code", dirs))["hook-installed"][0] == "FAIL"


def test_hook_ignores_unreadable_json(dirs):
    path = dirs / "proj" / ".claude" / "settings.json"
    path.parent.mkdir(parents=True)
    path.write_text("{ nope")
    assert by_id(run("claude-code", dirs))["hook-installed"][0] == "FAIL"


def test_hook_hermes_plugin_dir(dirs):
    assert by_id(run("hermes", dirs))["hook-installed"][0] == "FAIL"
    plugin = dirs / "home" / ".hermes" / "plugins" / "agentsentinel"
    plugin.mkdir(parents=True)
    (plugin / "__init__.py").write_text("def register(ctx): pass\n")
    assert by_id(run("hermes", dirs))["hook-installed"][0] == "SKIP"  # no config: enable state unknown


def _hermes_plugin(hermes_home: Path) -> Path:
    plugin = hermes_home / "plugins" / "agentsentinel"
    plugin.mkdir(parents=True)
    (plugin / "__init__.py").write_text("def register(ctx): pass\n")
    (plugin / "plugin.yaml").write_text('name: agentsentinel\nversion: "0.1.0"\n')
    return plugin


# The plugins block as Hermes writes it to config.yaml (``hermes plugins enable``).
_HERMES_CONFIG = """_config_version: 57
model:
  default: some/model
plugins:
  enabled:
{enabled}
  disabled: {disabled}
approvals:
  mode: manual
"""


def _hermes_config(hermes_home: Path, enabled=("google",), disabled="[]") -> None:
    items = "\n".join(f"    - {name}" for name in enabled) or "    []"
    (hermes_home / "config.yaml").write_text(_HERMES_CONFIG.format(enabled=items, disabled=disabled))


def test_hook_hermes_enabled_plugin_passes(dirs):
    home = dirs / "home" / ".hermes"
    _hermes_plugin(home)
    _hermes_config(home, enabled=("google", "agentsentinel"))
    status, msg = by_id(run("hermes", dirs))["hook-installed"]
    assert status == "PASS" and "enabled" in msg


def test_hook_hermes_disabled_plugin_fails_even_when_enabled(dirs):
    home = dirs / "home" / ".hermes"
    _hermes_plugin(home)
    _hermes_config(home, enabled=("agentsentinel",), disabled="[agentsentinel]")
    status, msg = by_id(run("hermes", dirs))["hook-installed"]
    assert status == "FAIL"
    assert "hermes plugins enable agentsentinel" in msg


def test_hook_hermes_plugin_missing_from_the_enabled_list_fails(dirs):
    home = dirs / "home" / ".hermes"
    _hermes_plugin(home)
    _hermes_config(home, enabled=("google",))
    assert by_id(run("hermes", dirs))["hook-installed"][0] == "FAIL"


def test_hook_hermes_without_an_enabled_list_is_unknown_not_pass(dirs):
    home = dirs / "home" / ".hermes"
    plugin = _hermes_plugin(home)
    (home / "config.yaml").write_text("_config_version: 57\nmodel:\n  default: x\n")
    status, msg = by_id(run("hermes", dirs))["hook-installed"]
    assert status == "SKIP"
    assert str(plugin) in msg and "hermes plugins list" in msg


def test_hook_hermes_honours_hermes_home(dirs, monkeypatch):
    custom = dirs / "elsewhere"
    _hermes_plugin(custom)
    _hermes_config(custom, enabled=("agentsentinel",))
    assert by_id(run("hermes", dirs))["hook-installed"][0] == "FAIL"  # not under ~/.hermes
    monkeypatch.setenv("HERMES_HOME", str(custom))
    status, msg = by_id(run("hermes", dirs))["hook-installed"]
    assert status == "PASS" and str(custom) in msg


def test_hook_install_location_not_documented(dirs):
    assert by_id(run("openclaw", dirs))["hook-installed"] == (
        "SKIP",
        "install location not documented; check your agent's plugin list",
    )


# hook-installed: plugins installed from a marketplace -----------------------------------------
# Layouts below are the ones each tool wrote in an isolated real install (Task 14 report).

PLUGIN_ID = "agentsentinel@agentsentinel"


def _plugin_hooks(root: Path, plugin: str, *, cursor: bool = False) -> Path:
    var = {"claude-code": "CLAUDE_PLUGIN_ROOT", "codex": "PLUGIN_ROOT", "grok-build": "GROK_PLUGIN_ROOT"}.get(
        plugin, "CURSOR_PLUGIN_ROOT"
    )
    command = f'"${{{var}}}"/libexec/agentsentinel check --harness {plugin}'
    path = root / "hooks" / "hooks.json"
    if cursor:
        _json(path, {"version": 1, "hooks": {"preToolUse": [{"command": command, "timeout": 5, "failClosed": True}]}})
    else:
        _json(path, _hook_config(command))
    return path


def _claude_install(claude_dir: Path, *, enabled=True, settings: Path | None = None) -> Path:
    root = claude_dir / "plugins" / "cache" / "agentsentinel" / "agentsentinel" / "0.1.0"
    hooks = _plugin_hooks(root, "claude-code")
    _json(
        claude_dir / "plugins" / "installed_plugins.json",
        {"version": 2, "plugins": {PLUGIN_ID: [{"scope": "user", "installPath": str(root), "version": "0.1.0"}]}},
    )
    if enabled is not None:
        _json(settings or claude_dir / "settings.json", {"enabledPlugins": {PLUGIN_ID: enabled}})
    return hooks


def test_claude_plugin_enabled_passes(dirs):
    hooks = _claude_install(dirs / "home" / ".claude")
    status, msg = by_id(run("claude-code", dirs))["hook-installed"]
    assert status == "PASS", msg
    assert str(hooks) in msg and PLUGIN_ID in msg


@pytest.mark.parametrize("enabled", [False, None])
def test_claude_plugin_disabled_or_never_enabled_fails(dirs, enabled):
    _claude_install(dirs / "home" / ".claude", enabled=enabled)
    status, msg = by_id(run("claude-code", dirs))["hook-installed"]
    assert status == "FAIL", msg
    assert PLUGIN_ID in msg and "not enabled" in msg
    assert f"claude plugin enable {PLUGIN_ID}" in msg


def test_claude_project_settings_override_user_enable(dirs):
    _claude_install(dirs / "home" / ".claude")
    _json(dirs / "proj" / ".claude" / "settings.local.json", {"enabledPlugins": {PLUGIN_ID: False}})
    assert by_id(run("claude-code", dirs))["hook-installed"][0] == "FAIL"
    _json(dirs / "proj" / ".claude" / "settings.json", {"enabledPlugins": {PLUGIN_ID: False}})
    _json(dirs / "proj" / ".claude" / "settings.local.json", {"enabledPlugins": {PLUGIN_ID: True}})
    assert by_id(run("claude-code", dirs))["hook-installed"][0] == "PASS"


def test_claude_config_dir_env_is_honoured(dirs, monkeypatch):
    alt = dirs / "alt-claude"
    _claude_install(alt)
    assert by_id(run("claude-code", dirs))["hook-installed"][0] == "FAIL"
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(alt))
    assert by_id(run("claude-code", dirs))["hook-installed"][0] == "PASS"


def test_claude_plugin_hooks_inlined_in_plugin_json(dirs):
    claude = dirs / "home" / ".claude"
    _claude_install(claude)
    root = claude / "plugins" / "cache" / "agentsentinel" / "agentsentinel" / "0.1.0"
    (root / "hooks" / "hooks.json").unlink()
    manifest = root / ".claude-plugin" / "plugin.json"
    _json(manifest, {"name": "agentsentinel", **_hook_config('"${CLAUDE_PLUGIN_ROOT}"/libexec/agentsentinel check --harness claude-code')})
    status, msg = by_id(run("claude-code", dirs))["hook-installed"]
    assert status == "PASS", msg
    assert str(manifest) in msg


def test_claude_plugin_hooks_path_in_plugin_json(dirs):
    claude = dirs / "home" / ".claude"
    _claude_install(claude)
    root = claude / "plugins" / "cache" / "agentsentinel" / "agentsentinel" / "0.1.0"
    (root / "hooks" / "hooks.json").rename(root / "guard.json")
    _json(root / ".claude-plugin" / "plugin.json", {"name": "agentsentinel", "hooks": "./guard.json"})
    assert by_id(run("claude-code", dirs))["hook-installed"][0] == "PASS"
    _json(root / ".claude-plugin" / "plugin.json", {"name": "agentsentinel", "hooks": "../../../../../outside.json"})
    _json(claude / "outside.json", _hook_config("agentsentinel check --harness claude-code"))
    assert by_id(run("claude-code", dirs))["hook-installed"][0] == "FAIL"  # a path outside the plugin is not read


def test_claude_cache_without_registry_uses_the_cache_path_as_the_id(dirs):
    claude = dirs / "home" / ".claude"
    _plugin_hooks(claude / "plugins" / "cache" / "mkt" / "agentsentinel" / "1", "claude-code")
    assert by_id(run("claude-code", dirs))["hook-installed"][0] == "FAIL"
    _json(claude / "settings.json", {"enabledPlugins": {"agentsentinel@mkt": True}})
    assert by_id(run("claude-code", dirs))["hook-installed"][0] == "PASS"


def _codex_install(codex_dir: Path, enabled: str | None = "true") -> Path:
    hooks = _plugin_hooks(codex_dir / "plugins" / "cache" / "agentsentinel" / "agentsentinel" / "0.1.0", "codex")
    toml = '[marketplaces.agentsentinel]\nsource_type = "local"\nsource = "/x"\n'
    if enabled is not None:
        toml += f'\n[plugins."{PLUGIN_ID}"]\nenabled = {enabled}\n'
    (codex_dir / "config.toml").write_text(toml, encoding="utf-8")
    return hooks


@pytest.mark.parametrize("tomllib_missing", [False, True])
def test_codex_plugin_enabled_passes_and_disabled_fails(dirs, monkeypatch, tomllib_missing):
    if tomllib_missing:  # Python 3.9/3.10 have no tomllib: the small fallback reader is used
        monkeypatch.setattr(doctor_local, "_tomllib", None)
    hooks = _codex_install(dirs / "home" / ".codex")
    status, msg = by_id(run("codex", dirs))["hook-installed"]
    assert status == "PASS", msg
    assert str(hooks) in msg
    # Codex keeps hook trust somewhere doctor cannot read, so the PASS says so.
    assert msg.endswith("Codex runs it only after you trust it in /hooks")
    _codex_install(dirs / "home" / ".codex", enabled="false")
    status, msg = by_id(run("codex", dirs))["hook-installed"]
    assert status == "FAIL" and "not enabled" in msg, msg
    _codex_install(dirs / "home" / ".codex", enabled=None)
    assert by_id(run("codex", dirs))["hook-installed"][0] == "FAIL"


def test_codex_missing_fails_naming_paths_and_home_env(dirs, monkeypatch):
    status, msg = by_id(run("codex", dirs))["hook-installed"]
    assert status == "FAIL"
    assert str(dirs / "home" / ".codex" / "plugins" / "cache") in msg
    alt = dirs / "alt-codex"
    alt.mkdir()
    _codex_install(alt)
    monkeypatch.setenv("CODEX_HOME", str(alt))
    assert by_id(run("codex", dirs))["hook-installed"][0] == "PASS"


def _grok_install(grok_dir: Path, plugins_toml: str) -> Path:
    root = grok_dir / "installed-plugins" / "grok-build-b8c081d6"
    hooks = _plugin_hooks(root, "grok-build")
    _json(root / ".claude-plugin" / "plugin.json", {"name": "agentsentinel"})
    (grok_dir / "config.toml").write_text(
        '[[marketplace.sources]]\nname = "agent-plugins"\npath = "/x"\n\n[plugins]\n' + plugins_toml, encoding="utf-8"
    )
    return hooks


@pytest.mark.parametrize("tomllib_missing", [False, True])
@pytest.mark.parametrize(
    ("plugins_toml", "want"),
    [
        ('enabled = ["agentsentinel"]\n', "PASS"),
        ('enabled = [\n  "user/a1b2c3d4/agentsentinel",\n]\n', "PASS"),
        ('enabled = []\ndisabled = ["agentsentinel"]\n', "FAIL"),
        ('enabled = ["agentsentinel"]\ndisabled = ["agentsentinel"]\n', "FAIL"),
        ("", "FAIL"),  # plugins are off until enabled
    ],
)
def test_grok_plugin_enable_state(dirs, monkeypatch, tomllib_missing, plugins_toml, want):
    if tomllib_missing:
        monkeypatch.setattr(doctor_local, "_tomllib", None)
    hooks = _grok_install(dirs / "home" / ".grok", plugins_toml)
    status, msg = by_id(run("grok-build", dirs))["hook-installed"]
    assert status == want, msg
    if want == "PASS":
        assert str(hooks) in msg
    else:
        assert "not enabled" in msg and "grok plugin enable agentsentinel" in msg


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs FIFOs")
def test_a_fifo_where_a_config_should_be_is_not_read(dirs):
    """Opening a FIFO for reading blocks until a writer appears: doctor must not hang."""
    path = dirs / "proj" / ".claude" / "settings.json"
    path.parent.mkdir(parents=True)
    os.mkfifo(path)
    code = (
        "import sys; from pathlib import Path; from agentsentinel_local import doctor_local; "
        f"print(doctor_local._read_text(Path({str(path)!r})))"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=10, check=False)
    assert proc.stdout.strip() == "None", proc.stderr


@pytest.mark.parametrize("tomllib_missing", [False, True])
def test_toml_header_with_quotes_and_a_trailing_comment(dirs, monkeypatch, tomllib_missing):
    if tomllib_missing:
        monkeypatch.setattr(doctor_local, "_tomllib", None)
    codex = dirs / "home" / ".codex"
    _codex_install(codex)
    (codex / "config.toml").write_text(
        f'[plugins."{PLUGIN_ID}"]   # added by codex plugin add\nenabled = true # on\n', encoding="utf-8"
    )
    assert by_id(run("codex", dirs))["hook-installed"][0] == "PASS"
    assert doctor_local._mini_toml(f'[plugins."{PLUGIN_ID}"] # c "q"\nenabled = false\n') == {
        "plugins": {PLUGIN_ID: {"enabled": False}}
    }


def test_grok_home_env_is_honoured(dirs, monkeypatch):
    alt = dirs / "alt-grok"
    _grok_install(alt, 'enabled = ["agentsentinel"]\n')
    assert by_id(run("grok-build", dirs))["hook-installed"][0] == "FAIL"
    monkeypatch.setenv("GROK_HOME", str(alt))
    assert by_id(run("grok-build", dirs))["hook-installed"][0] == "PASS"


@pytest.mark.parametrize("rel", ["plugins/cache/agentsentinel/agentsentinel/0a1b2c", "plugins/local/agentsentinel"])
def test_cursor_plugin_dirs(dirs, rel):
    hooks = _plugin_hooks(dirs / "home" / ".cursor" / rel, "cursor", cursor=True)
    status, msg = by_id(run("cursor", dirs))["hook-installed"]
    assert status == "PASS", msg
    assert str(hooks) in msg


def test_hook_generic_has_nothing_to_check(dirs):
    assert by_id(run("generic", dirs))["hook-installed"][0] == "SKIP"


# spend-cap ------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["claude-code", "cursor", "grok-build", "openclaw", "generic"])
def test_spend_cap_skipped_without_usage(dirs, name):
    assert by_id(run(name, dirs))["spend-cap"] == ("SKIP", f"{name} does not report token usage to plugins")


@pytest.mark.parametrize("name", ["codex", "hermes"])
def test_spend_cap_pass(dirs, name):
    assert by_id(run(name, dirs))["spend-cap"] == ("PASS", "US$10/day")


def test_spend_cap_fractional(dirs):
    policy(dirs, presets.render("coding-agent", daily_cap_usd=2.5))
    assert by_id(run("codex", dirs))["spend-cap"] == ("PASS", "US$2.50/day")


def test_spend_cap_turned_off(dirs):
    policy(dirs, presets.render("coding-agent", spend_enabled=False))
    assert by_id(run("codex", dirs))["spend-cap"] == ("SKIP", "turned off in policy")


# rule-live ------------------------------------------------------------------------------------

DEFAULT_RULES = {
    "sql-drop",
    "sql-truncate",
    "rm-rf-outside-workdir",
    "force-push-main",
    "delete-volume",
    "delete-database",
    "deploy",
    "payment",
    "unofficial-install",
    "input-too-large",
    "self-tamper",
    "secret-read",
    "value-ceiling",
}


@pytest.mark.parametrize("name", ALL)
def test_every_default_rule_is_live_on_every_harness(dirs, name):
    results = run(name, dirs)
    live = {cid.split(":", 1)[1]: (s, m) for s, cid, m in results if cid.startswith("rule-live:")}
    assert set(live) == DEFAULT_RULES
    for rule, (status, msg) in live.items():
        assert status == "PASS", f"{rule}: {msg}"
        assert msg.startswith(rule) and name in msg


def test_rule_messages_describe_the_effect(dirs):
    cc = by_id(run("claude-code", dirs))
    assert cc["rule-live:sql-drop"] == ("PASS", "sql-drop blocks on claude-code")
    assert cc["rule-live:deploy"] == ("PASS", "deploy asks for approval on claude-code")
    assert cc["rule-live:unofficial-install"] == ("PASS", "unofficial-install warns on claude-code")
    cx = by_id(run("codex", dirs))
    assert cx["rule-live:deploy"] == ("PASS", "deploy holds for allow-once on codex")
    cur = by_id(run("cursor", dirs))
    assert cur["rule-live:payment"] == ("PASS", "payment asks for approval on cursor")  # an MCP tool
    assert cur["rule-live:deploy"] == ("PASS", "deploy holds for allow-once on cursor")  # a shell command


def test_rules_follow_the_active_policy(dirs):
    policy(
        dirs,
        presets.render("coding-agent").replace("    - sql-drop\n", "", 1).replace(
            "    - unofficial-install\n", "", 1
        ).replace("warn:\n  builtin:\n", "warn:\n  builtin:\n    - sql-drop\n"),
    )
    live = {cid: (s, m) for s, cid, m in run("claude-code", dirs) if cid.startswith("rule-live:")}
    assert live["rule-live:sql-drop"] == ("PASS", "sql-drop warns on claude-code")
    assert "rule-live:unofficial-install" not in live  # disabled: not tested


def test_rule_without_a_payload_is_skipped(dirs):
    policy(dirs, presets.render("coding-agent").replace(
        'approve:\n  builtin:\n    - deploy\n    - payment\n  tools:\n    - "*refund*"\n    - "*payout*"\n    - "*transfer*"\n    - "*payment*"\n    - "*charge*"\n',
        "approve:\n  builtin:\n    - deploy\n    - payment\n  tools: []\n",
    ))
    assert by_id(run("claude-code", dirs))["rule-live:payment"] == ("SKIP", "no self-test payload")


def test_rule_fail_names_expected_and_got(dirs, monkeypatch):
    io = harness.get("claude-code")
    monkeypatch.setattr(type(io), "classify", lambda self, out, code: "allow")
    status, msg = by_id(run("claude-code", dirs))["rule-live:sql-drop"]
    assert status == "FAIL"
    assert "expected deny" in msg and "got allow" in msg


def test_rule_fail_when_detector_misses(dirs, monkeypatch):
    monkeypatch.setattr(doctor_local, "_PAYLOADS", {**doctor_local._PAYLOADS, "sql-drop": lambda policy: ("Bash", {"command": "ls"})})
    status, msg = by_id(run("claude-code", dirs))["rule-live:sql-drop"]
    assert status == "FAIL"
    assert "expected deny" in msg and "got allow" in msg


def test_doctor_writes_no_ledger_or_state(dirs):
    run("codex", dirs)
    assert list((dirs / "state").iterdir()) == []
    assert not (dirs / "cfg" / "local.json").exists()


def test_never_prints_the_key(dirs, capsys):
    (dirs / "cfg").mkdir()
    secret = "sk-SUPER-SECRET-VALUE-123456"
    (dirs / "cfg" / "key").write_text(json.dumps({"key": secret, "origin": "https://x"}))
    code = doctor_local.main(["--harness", "claude-code", "--no-latency"])
    out = capsys.readouterr().out
    assert secret not in out
    assert code in (0, 1)
    assert "rule-live:secret-read" in out


# latency --------------------------------------------------------------------------------------


def test_latency_pass(dirs, monkeypatch):
    monkeypatch.setattr(doctor_local, "_spawn_times", lambda n, tmp: [0.020] * n)
    results = run("claude-code", dirs, latency=True)
    assert by_id(results)["latency"] == ("PASS", "p95 20 ms")


def test_latency_fail_names_p95(dirs, monkeypatch):
    times = [0.020] * 17 + [0.080] * 3
    monkeypatch.setattr(doctor_local, "_spawn_times", lambda n, tmp: times)
    assert by_id(run("claude-code", dirs, latency=True))["latency"] == ("FAIL", "p95 80 ms (target 50 ms)")


def test_latency_p95_ignores_one_outlier(dirs, monkeypatch):
    times = [0.020] * 19 + [0.500]
    monkeypatch.setattr(doctor_local, "_spawn_times", lambda n, tmp: times)
    assert by_id(run("claude-code", dirs, latency=True))["latency"][0] == "PASS"


def test_latency_skipped_on_request(dirs):
    assert by_id(run("claude-code", dirs, latency=False))["latency"] == ("SKIP", "skipped by --no-latency")


def test_latency_real_spawns_do_not_touch_user_state(dirs):
    status, msg = by_id(run("generic", dirs, latency=True))["latency"]
    assert status in ("PASS", "FAIL")
    assert re.match(r"^p95 \d+ ms", msg), msg
    assert list((dirs / "state").iterdir()) == []
    assert not (dirs / "cfg" / "local.json").exists()


# main / routing -------------------------------------------------------------------------------


def test_main_output_contract_and_exit_code(dirs, capsys):
    code = doctor_local.main(["--harness", "claude-code", "--no-latency"])
    lines = capsys.readouterr().out.splitlines()
    assert all(LINE.match(line) for line in lines), lines
    assert any(line.startswith("FAIL hook-installed ") for line in lines)  # no hook in the temp HOME
    assert code == 1


def test_main_exit_zero_when_nothing_fails(dirs, capsys, monkeypatch):
    monkeypatch.setattr(doctor_local, "_hook_check", lambda *a, **k: ("PASS", "hook-installed", "found"))
    assert doctor_local.main(["--harness", "codex", "--no-latency"]) == 0
    assert "FAIL" not in capsys.readouterr().out


def test_main_unknown_harness_exits_two(dirs, capsys):
    assert doctor_local.main(["--harness", "nope"]) == 2
    captured = capsys.readouterr()
    assert "nope" in captured.err and captured.out == ""


def test_main_bad_usage_exits_two(dirs, capsys):
    assert doctor_local.main(["--bogus"]) == 2


def test_main_default_harness_comes_from_state(dirs, capsys):
    (dirs / "cfg").mkdir()
    (dirs / "cfg" / "local.json").write_text(json.dumps({"harness": "codex"}))
    doctor_local.main(["--no-latency"])
    assert "PASS spend-cap US$10/day" in capsys.readouterr().out  # codex reports usage


def test_main_default_harness_is_generic(dirs, capsys):
    doctor_local.main(["--no-latency"])
    assert "SKIP spend-cap generic does not report token usage to plugins" in capsys.readouterr().out


def test_entry_routes_doctor_local(dirs, capsys):
    assert entry.main(["doctor", "--local", "--harness", "generic", "--no-latency"]) in (0, 1)
    assert "rule-live:sql-drop" in capsys.readouterr().out


def test_doctor_local_does_not_import_agent_sentinel(dirs, monkeypatch):
    code = (
        "import sys; from agentsentinel_local import entry; "
        "entry.main(['doctor','--local','--harness','generic','--no-latency']); "
        "assert 'agent_sentinel' not in sys.modules and 'yaml' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=dict(os.environ))
    assert proc.returncode == 0, proc.stderr
