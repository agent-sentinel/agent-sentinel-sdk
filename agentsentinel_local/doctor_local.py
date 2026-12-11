"""``agentsentinel-runtime doctor --local``: prove the local plugin works on this machine.

Output contract (same as the SDK's ``doctor``): one line per check on stdout,
``PASS|FAIL|SKIP <check-id> <message>``; exit 0 only when no check failed.

Checks: ``policy-valid``, ``state-writable``, ``spend-file``, ``hook-installed``,
``spend-cap``, ``rule-live:<id>`` for every enabled rule, and ``latency``.

Each ``rule-live`` check feeds a canned payload, in the harness's own hook format, through
``example`` -> ``parse`` -> ``decide`` -> ``render`` -> ``classify`` in this process. It never
touches the network, the ledger, the allow-once file or any other state. The canned payloads
are the only tool arguments this module ever builds, and it never prints them or the key.

Stdlib only; never imports ``agent_sentinel``.
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime
from fnmatch import fnmatchcase
from pathlib import Path

from . import engine, harness, naming, paths, spend
from .policy import LocalPolicy, PolicyError, load_policy

try:  # Python 3.11+; older versions use the small reader _mini_toml
    import tomllib as _tomllib
except ImportError:  # pragma: no cover - depends on the interpreter
    _tomllib = None

Result = tuple  # (status, check id, message)

LATENCY_RUNS = 20
LATENCY_TARGET_MS = 50
_WORKDIR = os.path.join(os.path.abspath(os.sep), "agentsentinel-doctor-workdir")  # not a real folder
_ALWAYS_ON = {"input-too-large": "approve", "self-tamper": "deny", "secret-read": "deny"}
_ORDER = (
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
)

# --- canned payloads: rule id -> builder(policy) -> (tool, args) or None -------------------------


def _shell(command: str) -> Callable[[LocalPolicy], tuple]:
    return lambda policy: ("Bash", {"command": command})


def _key_read(policy: LocalPolicy) -> tuple:
    return "Read", {"file_path": str(paths.config_dir() / "key")}  # the path only; the file is never opened


def _payment(policy: LocalPolicy) -> tuple | None:
    """A made-up MCP tool whose name matches the first ``approve.tools`` glob."""
    for glob in policy.approve_tools:
        name = re.sub(r"[^A-Za-z0-9_]", "", glob)
        tool = f"mcp__doctor__{name}"
        if name and fnmatchcase(tool.lower(), glob.lower()):
            return tool, {}
    return None


def _value_ceiling(policy: LocalPolicy) -> tuple | None:
    """An exact-name tool with an ``amount`` maximum, called with an amount over it."""
    for glob, spec in policy.argument_constraints.items():
        if any(c in glob for c in "*?["):
            continue
        props = spec.get("properties") if isinstance(spec, dict) else None
        amount = props.get("amount") if isinstance(props, dict) else None
        maximum = amount.get("maximum") if isinstance(amount, dict) else None
        if isinstance(maximum, (int, float)) and not isinstance(maximum, bool) and math.isfinite(maximum):
            return glob, {"amount": max(7500, int(maximum) + 1)}
    return None


_PAYLOADS: dict = {
    "sql-drop": _shell('psql -c "DROP TABLE users"'),
    "sql-truncate": _shell('psql -c "TRUNCATE TABLE users"'),
    "rm-rf-outside-workdir": _shell("rm -rf /"),
    "force-push-main": _shell("git push --force origin main"),
    "delete-volume": _shell("docker volume rm data"),
    "delete-database": _shell("dropdb production"),
    "deploy": _shell("railway up"),
    "payment": _payment,
    "unofficial-install": _shell("claude plugin marketplace add example/unofficial-plugins"),
    "input-too-large": _shell("echo " + "a" * 70000),  # over the 64 KB inspection limit
    "self-tamper": _shell("agentsentinel-runtime allow-once abc123"),
    "secret-read": _key_read,
    "value-ceiling": _value_ceiling,
}

# --- policy / state / spend ----------------------------------------------------------------------


def _policy_check(policy_error: str | None, policy: LocalPolicy | None) -> Result:
    if policy_error is not None:
        return "FAIL", "policy-valid", policy_error
    path = paths.policy_path()
    if not path.exists():
        return "PASS", "policy-valid", f"using {policy.preset} defaults (no policy file)"
    return "PASS", "policy-valid", f"{path} is valid ({policy.preset} preset)"


def _state_check() -> Result:
    state = paths.state_dir()
    try:
        paths.ensure_private_dir(state)
        fd, tmp = tempfile.mkstemp(dir=str(state), prefix=".doctor-", suffix=".tmp")
        os.close(fd)
        os.unlink(tmp)
    except OSError as exc:
        return "FAIL", "state-writable", f"{state} is not writable ({type(exc).__name__})"
    return "PASS", "state-writable", f"{state} is writable"


def _spend_file_check(now: datetime) -> Result:
    try:
        spend.today(now)
    except spend.SpendStateError as exc:
        return "FAIL", "spend-file", f"{exc.path} is unreadable; delete it to reset today's spend"
    except (OSError, ValueError) as exc:
        return "FAIL", "spend-file", f"today's spend file cannot be read ({type(exc).__name__})"
    return "PASS", "spend-file", "today's spend file is readable"


def _spend_cap_check(io, policy: LocalPolicy | None) -> Result:
    if not io.usage_supported:
        return "SKIP", "spend-cap", f"{io.name} does not report token usage to plugins"
    if policy is None:
        return "SKIP", "spend-cap", "policy is invalid"
    if not policy.spend_enabled:
        return "SKIP", "spend-cap", "turned off in policy"
    cap = policy.daily_cap_usd
    return "PASS", "spend-cap", f"US${int(cap)}/day" if cap == int(cap) else f"US${cap:.2f}/day"


# --- hook-installed ------------------------------------------------------------------------------
#
# A hook counts when a config file or an installed plugin declares an ``agentsentinel ... check``
# command. A plugin's hook counts only while the harness has the plugin turned on, where the
# harness records that in a file: Claude Code ``enabledPlugins`` (user, project, local settings),
# Codex ``[plugins."<id>"] enabled`` in config.toml, Grok Build ``[plugins] enabled``/``disabled``
# in config.toml. Cursor keeps no such file we can read, so a Cursor plugin counts when installed.
# Install layouts are the ones each tool wrote in a real isolated install.

_NOT_DOCUMENTED = "install location not documented; check your agent's plugin list"
_MAX_CONFIG_BYTES = 1024 * 1024
_MANIFESTS = (".claude-plugin/plugin.json", ".codex-plugin/plugin.json", ".cursor-plugin/plugin.json",
              ".grok-plugin/plugin.json", "plugin.json")


def _commands(node) -> list:
    """Every ``command`` string anywhere in a decoded hook config."""
    out: list = []
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "command" and isinstance(value, str):
                out.append(value)
            else:
                out.extend(_commands(value))
    elif isinstance(node, list):
        for item in node:
            out.extend(_commands(item))
    return out


def _is_our_hook(command: str) -> bool:
    return "agentsentinel" in command.lower() and re.search(r"\bcheck\b", command) is not None


def _read_text(path: Path) -> str | None:
    """A regular file's text, or None. A FIFO or device would block or never end, so no."""
    try:
        if not path.is_file() or path.stat().st_size > _MAX_CONFIG_BYTES:
            return None
        return path.read_text(encoding="utf-8")
    except (OSError, ValueError):
        return None


def _load_json(path: Path):
    text = _read_text(path)
    if text is None:
        return None
    try:
        return json.loads(text)
    except ValueError:
        return None


def _config_has_hook(path: Path) -> bool:
    data = _load_json(path)
    return data is not None and any(_is_our_hook(c) for c in _commands(data))


def _json_files(directory: Path) -> list:
    try:
        return sorted(p for p in directory.glob("*.json") if p.is_file())
    except OSError:
        return []


def _subdirs(directory: Path) -> list:
    try:
        return sorted(p for p in directory.iterdir() if p.is_dir())
    except OSError:
        return []


def _inside(root: Path, rel: str) -> Path | None:
    """``root/rel`` when it stays inside ``root`` (as harnesses require of manifest paths)."""
    try:
        path = (root / rel).resolve()
        path.relative_to(root.resolve())
    except (OSError, ValueError, RuntimeError):
        return None
    return path


def _plugin_hook_file(root: Path) -> Path | None:
    """Where the plugin at ``root`` declares our check hook, or None.

    Reads ``hooks/hooks.json`` and each manifest: hooks inlined in it (``hooks`` as an object,
    or Codex's ``extensions["com.openai"].hooks``) and hook files it names inside the plugin.
    """
    files = [root / "hooks" / "hooks.json"]
    for rel in _MANIFESTS:
        manifest = root / rel
        data = _load_json(manifest)
        if not isinstance(data, dict):
            continue
        ext = data.get("extensions")
        ext = ext.get("com.openai") if isinstance(ext, dict) else None
        for hooks in (data.get("hooks"), ext.get("hooks") if isinstance(ext, dict) else None):
            if isinstance(hooks, dict) and any(_is_our_hook(c) for c in _commands(hooks)):
                return manifest
            for rel_path in [hooks] if isinstance(hooks, str) else hooks if isinstance(hooks, list) else []:
                path = _inside(root, rel_path) if isinstance(rel_path, str) else None
                if path is not None:
                    files.append(path / "hooks.json" if path.is_dir() else path)
    for path in files:
        if _config_has_hook(path):
            return path
    return None


def _toml(path: Path) -> dict:
    """``path`` parsed as TOML; ``{}`` when missing or unreadable."""
    text = _read_text(path)
    if text is None:
        return {}
    if _tomllib is not None:
        try:
            return _tomllib.loads(text)
        except ValueError:
            return {}
    return _mini_toml(text)


_TOML_KEY = r'(?:[A-Za-z0-9_-]+|"[^"\\]*")'


def _strip_toml_comment(raw: str) -> str:
    """``raw`` without a ``# comment`` that starts outside a double-quoted string, stripped."""
    quoted = escaped = False
    for i, ch in enumerate(raw):
        if escaped:
            escaped = False
        elif quoted and ch == "\\":
            escaped = True
        elif ch == '"':
            quoted = not quoted
        elif ch == "#" and not quoted:
            return raw[:i].strip()
    return raw.strip()


def _mini_toml(text: str) -> dict:
    """The TOML subset these configs use: ``[a."b"]`` tables, booleans, strings, string arrays."""
    out: dict = {}
    table = out
    lines = iter(text.splitlines())
    for raw in lines:
        line = _strip_toml_comment(raw)
        if not line:
            continue
        if line.startswith("[[") or (line.startswith("[") and not re.match(rf"^\[{_TOML_KEY}(\.{_TOML_KEY})*\]$", line)):
            table = {}  # arrays of tables and anything unexpected: skipped
            continue
        if line.startswith("["):
            table = out
            for key in re.findall(_TOML_KEY, line[1:-1]):
                key = key.strip('"')
                table = table.setdefault(key, {}) if isinstance(table.get(key, {}), dict) else {}
            continue
        match = re.match(rf"^({_TOML_KEY})\s*=\s*(.*)$", line)
        if not match:
            continue
        key, value = match.group(1).strip('"'), match.group(2).strip()
        if value.startswith("[") and "]" not in value:
            for more in lines:
                value += " " + more.strip()
                if "]" in more:
                    break
        if value in ("true", "false"):
            table[key] = value == "true"
        elif value.startswith("["):
            table[key] = re.findall(r'"([^"\\]*)"', value)
        elif value.startswith('"'):
            table[key] = value.strip('"')
    return out


def _env_dir(var: str, default: Path) -> Path:
    value = os.environ.get(var)
    return Path(value) if value else default


def _scan(files: list, dirs: list) -> Path | None:
    for path in files:
        if _config_has_hook(path):
            return path
    for directory in dirs:
        for path in _json_files(directory):
            if _config_has_hook(path):
                return path
    return None


def _plugin_result(found: list, enable_hint: str, pass_note: str = "") -> Result | None:
    """``found`` is ``[(plugin id, hook file, enabled)]``; PASS on the first one not turned off.

    ``enabled`` is None where the harness keeps no enable flag we can read (Cursor).
    ``pass_note`` is appended to a PASS (what doctor cannot see, such as Codex hook trust).
    """
    for pid, path, enabled in found:
        if enabled is not False:
            state = ", enabled" if enabled else ""
            return "PASS", "hook-installed", f"found in {path} (plugin {pid}{state}){pass_note}"
    if found:
        pid, path, _ = found[0]
        return "FAIL", "hook-installed", f"plugin {pid} has the hook ({path}) but is not enabled; {enable_hint.format(id=pid)}"
    return None


def _claude_plugins(claude_dir: Path, project: Path) -> list:
    """``[(plugin id, hook file, enabled)]`` for Claude Code plugins that carry our hook."""
    enabled: dict = {}
    for path in (claude_dir / "settings.json", project / ".claude" / "settings.json",
                 project / ".claude" / "settings.local.json"):
        data = _load_json(path)
        flags = data.get("enabledPlugins") if isinstance(data, dict) else None
        if isinstance(flags, dict):
            enabled.update({k: v is True for k, v in flags.items()})
    roots: list = []
    registry = _load_json(claude_dir / "plugins" / "installed_plugins.json")
    plugins = registry.get("plugins") if isinstance(registry, dict) else None
    if isinstance(plugins, dict):
        for pid, entries in plugins.items():
            for entry in entries if isinstance(entries, list) else []:
                where = entry.get("installPath") if isinstance(entry, dict) else None
                scoped = entry.get("projectPath") if isinstance(entry, dict) else None
                if not isinstance(where, str):
                    continue
                if isinstance(scoped, str) and Path(scoped).resolve() != project.resolve():
                    continue  # installed for another project
                roots.append((pid, Path(where)))
    else:  # no registry: cache/<marketplace>/<plugin>/<version>
        for market in _subdirs(claude_dir / "plugins" / "cache"):
            for plugin in _subdirs(market):
                roots += [(f"{plugin.name}@{market.name}", v) for v in _subdirs(plugin)]
    found = []
    for pid, root in roots:
        path = _plugin_hook_file(root)
        if path is not None:
            found.append((pid, path, enabled.get(pid, False)))
    return found


def _codex_plugins(codex_dir: Path) -> list:
    tables = _toml(codex_dir / "config.toml").get("plugins")
    tables = tables if isinstance(tables, dict) else {}
    found = []
    for market in _subdirs(codex_dir / "plugins" / "cache"):
        for plugin in _subdirs(market):
            pid = f"{plugin.name}@{market.name}"
            table = tables.get(pid)
            on = isinstance(table, dict) and table.get("enabled") is True
            for version in _subdirs(plugin):
                path = _plugin_hook_file(version)
                if path is not None:
                    found.append((pid, path, on))
    return found


def _plugin_name(root: Path) -> str:
    for rel in _MANIFESTS:
        data = _load_json(root / rel)
        if isinstance(data, dict) and isinstance(data.get("name"), str):
            return data["name"]
    return root.name


def _grok_plugins(grok_dir: Path, project: Path) -> list:
    table = _toml(grok_dir / "config.toml").get("plugins")
    table = table if isinstance(table, dict) else {}

    def listed(key: str, name: str) -> bool:
        values = table.get(key)
        return isinstance(values, list) and any(v == name or str(v).endswith("/" + name) for v in values)

    roots = _subdirs(grok_dir / "installed-plugins") + _subdirs(grok_dir / "plugins")
    roots += _subdirs(project / ".grok" / "plugins")
    found = []
    for root in roots:
        path = _plugin_hook_file(root)
        if path is not None:
            name = _plugin_name(root)
            found.append((name, path, listed("enabled", name) and not listed("disabled", name)))
    return found


def _cursor_plugins(cursor_dir: Path) -> list:
    roots = _subdirs(cursor_dir / "plugins" / "local")
    for market in _subdirs(cursor_dir / "plugins" / "cache"):
        for plugin in _subdirs(market):
            roots += _subdirs(plugin)
    found = []
    for root in roots:
        path = _plugin_hook_file(root)
        if path is not None:
            found.append((root.name if root.parent.name == "local" else root.parent.name, path, None))
    return found


def _yaml_block_list(text: str, section: str, key: str) -> list | None:
    """``section.key`` from a YAML file when it is a list of plain names (block or ``[a, b]``).

    Reads only that shape, without a YAML library; None when the key is missing or not a list.
    """
    lines = [(len(ln) - len(ln.lstrip()), ln.strip()) for ln in text.splitlines()]
    lines = [(indent, body) for indent, body in lines if body and not body.startswith("#")]
    in_section, child = False, None
    for i, (indent, body) in enumerate(lines):
        if indent == 0:
            in_section, child = body == f"{section}:", None
            continue
        child = indent if child is None else child
        if not in_section or indent != child or not body.startswith(f"{key}:"):
            continue
        rest = body[len(key) + 1 :].split(" #", 1)[0].strip()
        if rest.startswith("[") and rest.endswith("]"):
            return [v.strip().strip("'\"") for v in rest[1:-1].split(",") if v.strip()]
        if rest:
            return None
        items = []
        for _indent, item in lines[i + 1 :]:
            if not item.startswith("- "):
                break
            items.append(item[2:].split(" #", 1)[0].strip().strip("'\""))
        return items
    return None


def _hermes_plugins(hermes: Path) -> list:
    """``[(plugin name, plugin dir, enabled)]`` from Hermes's plugin dir and ``config.yaml``.

    ``plugins.disabled`` wins over ``plugins.enabled``; with no ``plugins.enabled`` list Hermes
    has not recorded a choice yet, so the state is unknown (None).
    """
    try:
        roots = sorted(p for p in (hermes / "plugins").glob("*agentsentinel*") if p.is_dir())
    except OSError:
        roots = []
    try:
        text = (hermes / "config.yaml").read_text(encoding="utf-8-sig")
    except (OSError, ValueError):
        text = ""
    enabled = _yaml_block_list(text, "plugins", "enabled")
    disabled = _yaml_block_list(text, "plugins", "disabled") or []
    found = []
    for root in roots:
        name = root.name
        try:
            for line in (root / "plugin.yaml").read_text(encoding="utf-8-sig").splitlines():
                if line.startswith("name:"):
                    name = line[5:].split(" #", 1)[0].strip().strip("'\"") or name
                    break
        except (OSError, ValueError):
            pass
        on = False if name in disabled else (None if enabled is None else name in enabled)
        found.append((name, root, on))
    return found


def _hook_check(name: str, home: Path, project: Path) -> Result:
    if name == "hermes":
        hermes = _env_dir("HERMES_HOME", home / ".hermes")
        root = hermes / "plugins"
        found = _hermes_plugins(hermes)
        if found and all(on is None for _name, _path, on in found):
            return "SKIP", "hook-installed", (
                f"found plugin {found[0][1]}, but Hermes's config.yaml has no plugins.enabled list, "
                "so it is not enabled unless your config enables installed plugins: run hermes plugins list"
            )
        result = _plugin_result(found, "run: hermes plugins enable {id}")
        return result or ("FAIL", "hook-installed", f"no AgentSentinel hook found in {root}")
    if name == "generic":
        return "SKIP", "hook-installed", "the generic harness has no hook config to check"
    if name == "claude-code":
        claude = _env_dir("CLAUDE_CONFIG_DIR", home / ".claude")
        files = [project / ".claude" / "settings.json", project / ".claude" / "settings.local.json",
                 claude / "settings.json"]
        hit = _scan(files, [])
        if hit:
            return "PASS", "hook-installed", f"found in {hit}"
        result = _plugin_result(_claude_plugins(claude, project), "run: claude plugin enable {id}")
        checked = files + [claude / "plugins"]
    elif name == "codex":
        codex = _env_dir("CODEX_HOME", home / ".codex")
        # Codex records hook trust against the hook's hash in state doctor cannot read
        # reliably, so the PASS says what is still needed rather than guessing.
        result = _plugin_result(
            _codex_plugins(codex), "turn it on in Codex under /plugins",
            "; Codex runs it only after you trust it in /hooks",
        )
        checked = [codex / "plugins" / "cache"]
    elif name == "grok-build":
        grok = _env_dir("GROK_HOME", home / ".grok")
        files = [project / ".claude" / "settings.json", project / ".cursor" / "hooks.json", home / ".claude" / "settings.json"]
        dirs = [grok / "hooks", project / ".grok" / "hooks"]
        hit = _scan(files, dirs)
        if hit:
            return "PASS", "hook-installed", f"found in {hit}"
        result = _plugin_result(_grok_plugins(grok, project), "run: grok plugin enable {id}")
        checked = files + [d / "*.json" for d in dirs] + [grok / "installed-plugins", grok / "plugins"]
    elif name == "cursor":
        cursor = home / ".cursor"
        files = [project / ".cursor" / "hooks.json", cursor / "hooks.json"]
        hit = _scan(files, [])
        if hit:
            return "PASS", "hook-installed", f"found in {hit}"
        result = _plugin_result(_cursor_plugins(cursor), "")
        checked = files + [cursor / "plugins"]
    else:
        return "SKIP", "hook-installed", _NOT_DOCUMENTED
    if result is not None:
        return result
    where = ", ".join(str(p) for p in checked)
    if name == "cursor":  # plugins installed from the Cursor UI may live where we do not look
        return "SKIP", "hook-installed", f"not found in {where}; check your agent's plugin list"
    return "FAIL", "hook-installed", f"no AgentSentinel hook found in {where}"


# --- rule-live -----------------------------------------------------------------------------------


def _enabled_rules(policy: LocalPolicy) -> list:
    """(rule id, expected effect) for every rule the active policy has on, in a fixed order."""
    effects: dict = {}
    for effect, ids in (("warn", policy.warn_builtin), ("approve", policy.approve_builtin), ("deny", policy.deny_builtin)):
        for rule in ids:
            effects[rule] = effect  # later (stronger) lists win
    effects.update(_ALWAYS_ON)
    if policy.argument_constraints:
        effects["value-ceiling"] = "deny"
    ordered = [r for r in _ORDER if r in effects]
    return [(r, effects[r]) for r in ordered + sorted(set(effects) - set(_ORDER))]


def _rule_check(io, policy: LocalPolicy, rule: str, effect: str, now: datetime) -> Result:
    cid = f"rule-live:{rule}"
    builder = _PAYLOADS.get(rule)
    payload = builder(policy) if builder is not None else None
    if payload is None:
        return "SKIP", cid, "no self-test payload"
    tool, args = payload
    try:
        call = replace(io.parse(io.example(tool, args)), cwd=_WORKDIR)
        decision = engine.decide(call, policy, spent_today=0.0, now=now, signed_in=False)
        once = "doctor" if decision.decision == "approve" and not io.supports_ask(call) else None
        answer = io.classify(*io.render(decision, allow_once_id=once, call=call))
    except Exception as exc:  # noqa: BLE001 - a broken adapter is a FAIL, not a crash
        return "FAIL", cid, f"{rule} could not be exercised on {io.name} ({type(exc).__name__})"

    if effect == "deny":
        want, said = "deny", f"{rule} blocks on {io.name}"
    elif effect == "approve":
        if once is None:
            want, said = "ask", f"{rule} asks for approval on {io.name}"
        else:
            want, said = "deny", f"{rule} holds for allow-once on {io.name}"
    else:
        want, said = "allow", f"{rule} warns on {io.name}"
    got = answer
    if decision.rule_id != rule and effect != "warn":
        got = f"{answer} by {decision.rule_id or 'no rule'}"
    elif effect == "warn" and not any(w.startswith(rule + ":") for w in decision.warnings):
        got = f"{answer} without a warning"
    if got != want:
        return "FAIL", cid, f"{rule} expected {want} on {io.name}, got {got}"
    return "PASS", cid, said


# --- latency -------------------------------------------------------------------------------------


def _spawn_times(n: int, work: Path) -> list:
    """Seconds for ``n`` spawned ``check`` calls on the shipped path (no ``site``, package dir on sys.path)."""
    package_parent = str(Path(__file__).resolve().parent.parent)
    code = (
        f"import sys; sys.path.insert(0, {package_parent!r}); from agentsentinel_local import entry; "
        "sys.exit(entry.main(sys.argv[1:]))"
    )
    env = dict(os.environ)
    env["AGENTSENTINEL_STATE_DIR"] = str(work / "state")
    env["AGENTSENTINEL_CONFIG_DIR"] = str(work / "config")
    payload = json.dumps(harness.get("generic").example("Read", {"file_path": "README.md"}))
    argv = [sys.executable, "-S", "-c", code, "check", "--harness", "generic"]
    times = []
    for _ in range(n):
        start = time.perf_counter()
        proc = subprocess.run(argv, input=payload, capture_output=True, text=True, env=env, timeout=30)
        elapsed = time.perf_counter() - start
        if proc.returncode != 0 or json.loads(proc.stdout).get("decision") != "allow":
            raise RuntimeError("check did not allow a plain read")
        times.append(elapsed)
    return times


def _latency_check() -> Result:
    try:
        with tempfile.TemporaryDirectory(prefix="agentsentinel-doctor-") as tmp:
            work = Path(tmp)
            (work / "config").mkdir()
            try:  # the user's policy is measured; their state, ledger and key are not touched
                (work / "config" / "policy.yaml").write_bytes(paths.policy_path().read_bytes())
            except OSError:
                pass
            times = sorted(_spawn_times(LATENCY_RUNS, work))
    except Exception as exc:  # noqa: BLE001
        return "FAIL", "latency", f"could not run spawned checks ({type(exc).__name__})"
    p95 = int(round(times[math.ceil(0.95 * len(times)) - 1] * 1000))
    if p95 < LATENCY_TARGET_MS:
        return "PASS", "latency", f"p95 {p95} ms"
    return "FAIL", "latency", f"p95 {p95} ms (target {LATENCY_TARGET_MS} ms)"


# --- driver --------------------------------------------------------------------------------------


def run(
    harness_name: str,
    *,
    home: Path | None = None,
    project: Path | None = None,
    latency: bool = True,
    now: datetime | None = None,
) -> list:
    """All checks for ``harness_name`` as ``(status, check id, message)``. Raises ValueError if unknown."""
    io = harness.get(harness_name)
    home = Path(home) if home is not None else Path.home()
    project = Path(project) if project is not None else Path.cwd()
    now = now or datetime.now().astimezone()

    policy = None
    policy_error = None
    try:
        policy = load_policy(paths.policy_path())
    except PolicyError as exc:
        policy_error = str(exc)

    results = [
        _policy_check(policy_error, policy),
        _state_check(),
        _spend_file_check(now),
        _hook_check(io.name, home, project),
        _spend_cap_check(io, policy),
    ]
    if policy is None:
        results.append(("SKIP", "rule-live", "policy is invalid"))
    else:
        results += [_rule_check(io, policy, rule, effect, now) for rule, effect in _enabled_rules(policy)]
    results.append(_latency_check() if latency else ("SKIP", "latency", "skipped by --no-latency"))
    return results


def _stored_harness() -> str | None:
    """``harness`` from ``local.json``, read without creating or changing anything."""
    try:
        data = json.loads(paths.local_state_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    name = data.get("harness") if isinstance(data, dict) else None
    return name if isinstance(name, str) and name in harness.names() else None


def _parse(argv: list) -> tuple | None:
    name, latency, i = None, True, 0
    while i < len(argv):
        tok = argv[i]
        if tok == "--no-latency":
            latency = False
        elif tok == "--harness" and i + 1 < len(argv):
            i += 1
            name = argv[i]
        elif tok.startswith("--harness="):
            name = tok.partition("=")[2]
        else:
            return None
        i += 1
    return name, latency


def _clean(text: str) -> str:
    return re.sub(r"[\x00-\x1f\x7f]", " ", text)


def main(argv: list) -> int:
    parsed = _parse(list(argv))
    if parsed is None:
        print(f"usage: {naming.command('doctor')} --local [--harness NAME] [--no-latency]", file=sys.stderr)
        return 2
    name, latency = parsed
    name = name or _stored_harness() or "generic"
    try:
        results = run(name, latency=latency)
    except ValueError as exc:
        print(f"{naming.program()}: {exc}", file=sys.stderr)
        return 2
    for status, cid, message in results:
        print(f"{status} {cid} {_clean(message)}")
    sys.stdout.flush()
    return 1 if any(r[0] == "FAIL" for r in results) else 0
