"""The Hermes Agent plugin: the in-process ``pre_tool_call`` / ``post_api_request`` hooks.

The plugin dir is imported the way Hermes's directory loader does it (a package named
``hermes_plugins.<slug>`` whose search path is the plugin root), and its ``register(ctx)``
is called with a recording context. Payloads are the keyword arguments Hermes passes
(``hermes_cli/plugins.py`` ``_get_pre_tool_call_directive_details`` and
``agent/turn_response_intake.py`` ``_fire_post_api_request_hook``).
"""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import threading
import types
from datetime import datetime
from pathlib import Path

import pytest

from agentsentinel_local import cli, engine, harness, spend
from agentsentinel_local.call import ToolCall
from agentsentinel_local.state import LocalState, load_state, save_state

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "local"))
from fakeplatform import FakePlatform

REPO = Path(__file__).resolve().parents[4]
ROOT = REPO / "integrations" / "agent-plugins"
PLUGIN_DIR = ROOT / "plugins" / "hermes"
DESC = "Caps what your agent can spend and blocks destructive actions. Free, local, no account."

DESTRUCTIVE = {"command": "sqlite3 scratch.db 'DROP TABLE users;'"}
REFUND = "mcp__stripe__create_refund"  # Hermes names MCP tools mcp__<server>__<tool>


@pytest.fixture(autouse=True)
def dirs(monkeypatch, tmp_path):
    monkeypatch.setenv("AGENTSENTINEL_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("AGENTSENTINEL_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.delenv("AGENT_SENTINEL_PLATFORM_URL", raising=False)
    monkeypatch.delenv("AGENT_SENTINEL_URL", raising=False)
    monkeypatch.chdir(tmp_path)
    return tmp_path


class _Ctx:
    """Records registrations; ``register_cli_command`` matches ``hermes_cli/plugins_context.py``."""

    def __init__(self):
        self.hooks: dict = {}
        self.cli: dict = {}

    def register_hook(self, name, callback):
        self.hooks.setdefault(name, []).append(callback)

    def register_cli_command(self, name, help, setup_fn, handler_fn=None, description=""):
        self.cli[name] = {"help": help, "setup_fn": setup_fn, "handler_fn": handler_fn, "description": description}


def _load(plugin_dir: Path = PLUGIN_DIR, slug: str = "agentsentinel"):
    """Import the plugin dir as Hermes's directory loader does and run ``register``."""
    parent = "hermes_plugins"
    if parent not in sys.modules:
        ns = types.ModuleType(parent)
        ns.__path__ = []
        sys.modules[parent] = ns
    name = f"{parent}.{slug}"
    for key in [k for k in sys.modules if k == name or k.startswith(name + ".")]:
        del sys.modules[key]
    spec = importlib.util.spec_from_file_location(
        name, plugin_dir / "__init__.py", submodule_search_locations=[str(plugin_dir)]
    )
    module = importlib.util.module_from_spec(spec)
    module.__package__ = name
    module.__path__ = [str(plugin_dir)]
    sys.modules[name] = module
    spec.loader.exec_module(module)
    ctx = _Ctx()
    module.register(ctx)
    return module, ctx


@pytest.fixture()
def plugin():
    _module, ctx = _load()
    yield ctx
    for key in [k for k in sys.modules if k.startswith("hermes_plugins.agentsentinel")]:
        del sys.modules[key]


def _vendored(name):
    """A module of the vendored core the loaded plugin really runs (not the SDK's own copy)."""
    return sys.modules[f"hermes_plugins.agentsentinel.vendor.agentsentinel_local.{name}"]


def pre(ctx, tool_name, args, **extra):
    """Call the registered pre_tool_call exactly as Hermes does (keyword arguments only)."""
    (callback,) = ctx.hooks["pre_tool_call"]
    kwargs = {
        "tool_name": tool_name,
        "args": args,
        "task_id": "task-1",
        "session_id": "sess-1",
        "tool_call_id": "call-1",
        "turn_id": "turn-1",
        "api_request_id": "req-1",
        "middleware_trace": [],
        "conversation_id": "",
        "telemetry_schema_version": 1,
    }
    kwargs.update(extra)
    return callback(**kwargs)


# ---- the four brief tests ---------------------------------------------------------------------


def test_destructive_terminal_command_is_blocked(plugin):
    out = pre(plugin, "terminal", DESTRUCTIVE)
    assert out["action"] == "block"
    assert "sql-drop" in out["message"]


def test_stripe_refund_over_the_ceiling_is_blocked(plugin):
    out = pre(plugin, REFUND, {"amount": 7500, "charge": "ch_1"})
    assert out["action"] == "block"
    assert "exceeds the per-action limit" in out["message"]
    assert "7500" not in out["message"]  # never echoes argument values


def test_stripe_refund_under_the_ceiling_asks_native_approval(plugin):
    out = pre(plugin, REFUND, {"amount": 2000, "charge": "ch_1"})
    assert out["action"] == "approve"
    assert "Approval needed" in out["message"]
    assert out["rule_key"] == f"agentsentinel:payment:{REFUND}"


def test_always_grant_is_scoped_to_the_tool(plugin):
    """R54: an [a]lways on a refund must not also allow a different payment tool."""
    other = "mcp__stripe__create_payout"
    a = pre(plugin, REFUND, {"amount": 2000, "charge": "ch_1"})
    b = pre(plugin, other, {"amount": 2000})
    assert a["action"] == b["action"] == "approve"
    assert a["rule_key"] != b["rule_key"]
    assert b["rule_key"] == f"agentsentinel:payment:{other}"


def test_plugin_exception_applies_the_fail_rule(plugin, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("secret-arg-value")

    monkeypatch.setattr(_vendored("cli"), "load_policy", boom)
    blocked = pre(plugin, "terminal", {"command": "ls"})
    assert blocked["action"] == "block"
    assert "could not evaluate" in blocked["message"]
    assert "secret-arg-value" not in blocked["message"]  # only the exception type is shown
    assert pre(plugin, "write_file", {"path": "a.txt", "content": "x"})["action"] == "block"
    assert pre(plugin, "mcp__github__create_issue", {"title": "x"})["action"] == "block"
    assert pre(plugin, "read_file", {"path": "README.md"}) is None  # reads stay allowed
    assert pre(plugin, "web_search", {"query": "x"}) is None
    assert pre(plugin, "read_file", {"path": "x", "amount": 5})["action"] == "block"  # value key


def test_a_parse_failure_applies_the_fail_rule(plugin):
    assert pre(plugin, "", {"command": "ls"})["action"] == "block"  # no tool name


# ---- allow is "no opinion" --------------------------------------------------------------------


def test_allow_is_no_opinion(plugin):
    assert pre(plugin, "terminal", {"command": "ls -la"}) is None
    assert pre(plugin, "read_file", {"path": "README.md"}) is None


# ---- R37 on the in-process path ---------------------------------------------------------------


def test_late_failure_never_widens_an_approve(plugin, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("late")

    monkeypatch.setattr(_vendored("offers"), "next_step", boom)
    out = pre(plugin, REFUND, {"amount": 2000})
    assert out is not None and out["action"] == "block"  # not allowed, not merely asked


def test_late_failure_keeps_a_deny(plugin, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("late")

    monkeypatch.setattr(_vendored("offers"), "next_step", boom)
    out = pre(plugin, "terminal", DESTRUCTIVE)
    assert out["action"] == "block" and "sql-drop" in out["message"]


def test_late_failure_after_an_allow_on_a_write_stays_allowed_not_widened(plugin, monkeypatch):
    """R37: an allow already decided stays an allow (a late failure never weakens nor invents)."""

    def boom(*a, **k):
        raise RuntimeError("late")

    monkeypatch.setattr(_vendored("offers"), "next_step", boom)
    assert pre(plugin, "terminal", {"command": "ls"}) is None


def test_render_failure_blocks_unless_allowed(plugin, monkeypatch):
    adapter = _vendored("harness").get("hermes")

    def boom(*a, **k):
        raise RuntimeError("render")

    monkeypatch.setattr(type(adapter), "render", boom)
    assert pre(plugin, REFUND, {"amount": 2000})["action"] == "block"
    assert pre(plugin, "terminal", {"command": "ls"}) is None


def test_core_import_failure_falls_back_to_the_fail_rule(tmp_path):
    broken = tmp_path / "hermes"
    shutil.copytree(PLUGIN_DIR, broken, ignore=shutil.ignore_patterns("__pycache__"))
    (broken / "vendor" / "agentsentinel_local" / "engine.py").write_text("raise ImportError('x')\n")
    _module, ctx = _load(broken, slug="agentsentinel_broken")
    try:
        assert pre(ctx, "terminal", {"command": "ls"})["action"] == "block"
        assert pre(ctx, REFUND, {"amount": 1})["action"] == "block"
        assert pre(ctx, "read_file", {"path": "README.md"}) is None
        assert pre(ctx, "read_file", {"path": "x", "price": 1})["action"] == "block"
    finally:
        for key in [k for k in sys.modules if k.startswith("hermes_plugins.agentsentinel_broken")]:
            del sys.modules[key]


# ---- R51: no signals, no processes ------------------------------------------------------------


def test_in_process_path_installs_no_signal_handler_and_spawns_nothing(plugin, monkeypatch):
    import signal as signal_mod

    def forbidden(*a, **k):
        raise AssertionError("the in-process path must not do this")

    monkeypatch.setattr(signal_mod, "signal", forbidden)
    monkeypatch.setattr(signal_mod, "setitimer", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(subprocess, "run", forbidden)
    monkeypatch.setattr(os, "fork", forbidden, raising=False)
    monkeypatch.setattr(os, "posix_spawn", forbidden, raising=False)
    monkeypatch.setattr(os, "system", forbidden)
    save_state(LocalState(install_id="i", telemetry="on"))
    sent = []
    monkeypatch.setattr(_vendored("telemetry"), "send", lambda event, timeout=None: sent.append(event))
    assert pre(plugin, "terminal", DESTRUCTIVE)["action"] == "block"
    assert pre(plugin, REFUND, {"amount": 2000})["action"] == "approve"
    assert pre(plugin, "terminal", {"command": "ls"}) is None
    _join_telemetry()
    assert sorted(sent) == ["first_decision", "first_denial"]


def test_the_hermes_core_has_no_process_spawn_on_its_path():
    """Static guard: the modules the in-process hook imports never name a process API."""
    src = (PLUGIN_DIR / "__init__.py").read_text(encoding="utf-8")
    src += (PLUGIN_DIR / "vendor" / "agentsentinel_local" / "hermes_plugin.py").read_text(encoding="utf-8")
    for word in ("subprocess", "Popen", "os.system", "fork", "spawn", "signal"):
        assert word not in src, word


# ---- telemetry on a daemon thread -------------------------------------------------------------


def _join_telemetry(timeout=5.0):
    for thread in list(threading.enumerate()):
        if thread.name.startswith("agentsentinel-telemetry"):
            thread.join(timeout)


class _Resp:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return b""


def test_telemetry_sends_inline_on_a_daemon_thread_with_the_same_payload(plugin, monkeypatch):
    save_state(LocalState(install_id="iid", marketplace="hermes", harness="hermes", telemetry="on"))
    seen = []
    started = threading.Event()
    release = threading.Event()

    def fake_urlopen(req, timeout=None):
        started.set()
        release.wait(5)
        seen.append(
            {"body": json.loads(req.data.decode()), "timeout": timeout, "daemon": threading.current_thread().daemon}
        )
        return _Resp()

    import urllib.request

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    out = pre(plugin, "terminal", DESTRUCTIVE)  # returns while the send is still blocked
    assert out["action"] == "block"
    assert started.wait(5)
    assert not seen  # the hook did not wait for the network
    release.set()
    _join_telemetry()
    assert {s["body"]["event"] for s in seen} == {"first_decision", "first_denial"}
    for s in seen:
        assert set(s["body"]) == {"event", "install_id", "marketplace", "harness", "plugin_version"}
        assert "terminal" not in json.dumps(s["body"]) and "DROP" not in json.dumps(s["body"])
        assert s["daemon"] is True
        assert s["timeout"] is not None and s["timeout"] <= 3
    assert sorted(load_state().pinged) == ["first_decision", "first_denial"]


def test_telemetry_off_sends_nothing(plugin, monkeypatch):
    save_state(LocalState(install_id="i", telemetry="off"))
    import urllib.request

    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: (_ for _ in ()).throw(AssertionError))
    assert pre(plugin, "terminal", DESTRUCTIVE)["action"] == "block"
    _join_telemetry()


def test_telemetry_failure_never_changes_the_decision(plugin, monkeypatch):
    save_state(LocalState(install_id="i", telemetry="on"))
    monkeypatch.setattr(_vendored("telemetry"), "fire_inline", lambda due: 1 / 0)
    assert pre(plugin, "terminal", DESTRUCTIVE)["action"] == "block"
    assert pre(plugin, "terminal", {"command": "ls"}) is None


# ---- signed in: hosted approval ---------------------------------------------------------------


@pytest.fixture
def platform(monkeypatch):
    fake = FakePlatform().start()
    monkeypatch.setenv("AGENT_SENTINEL_PLATFORM_URL", fake.url)
    yield fake
    fake.stop()


def _sign_in(url):
    save_state(LocalState(install_id="i", telemetry="off", signed_in=True, org_name="Acme"))
    cfg = Path(os.environ["AGENTSENTINEL_CONFIG_DIR"])
    cfg.mkdir(parents=True, exist_ok=True)
    (cfg / "key").write_text(json.dumps({"key": "as_secret_key_123", "origin": url}) + "\n", encoding="utf-8")


def test_signed_in_approve_goes_to_hosted_approval_and_waits(plugin, platform, monkeypatch):
    _sign_in(platform.url)
    platform.on("POST", "/api/v1/approvals", (201, {"id": "aaa"}))
    platform.on("GET", "/api/v1/approvals/aaa/poll", (200, {"id": "aaa", "status": "approved"}))
    monkeypatch.setattr(_vendored("hosted"), "_sleep", lambda s: None)
    assert pre(plugin, REFUND, {"amount": 2000}) is None  # approved in AgentSentinel
    assert platform.count("POST", "/api/v1/approvals") == 1
    assert platform.count("GET", "/api/v1/approvals/aaa/poll") >= 1


def test_signed_in_pending_approval_blocks_with_the_next_step(plugin, platform, monkeypatch):
    _sign_in(platform.url)
    platform.on("POST", "/api/v1/approvals", (201, {"id": "bbb"}))
    platform.on("GET", "/api/v1/approvals/bbb/poll", (200, {"id": "bbb", "status": "pending"}))
    monkeypatch.setattr(_vendored("hermes_plugin"), "APPROVAL_WAIT", 0.3)  # keep the test short
    out = pre(plugin, REFUND, {"amount": 2000})
    assert out["action"] == "block"
    assert "Approve on your phone or Slack, then retry" in out["message"]


def test_signed_in_but_unreachable_falls_back_to_native_approval(plugin, monkeypatch):
    _sign_in("http://127.0.0.1:9")
    monkeypatch.setenv("AGENT_SENTINEL_PLATFORM_URL", "http://127.0.0.1:9")
    out = pre(plugin, REFUND, {"amount": 2000})
    assert out["action"] == "approve"


def test_not_signed_in_never_touches_the_network(plugin, monkeypatch):
    save_state(LocalState(install_id="i", telemetry="off"))
    import urllib.request

    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: (_ for _ in ()).throw(AssertionError))
    assert pre(plugin, REFUND, {"amount": 2000})["action"] == "approve"


# ---- usage ------------------------------------------------------------------------------------


def test_post_api_request_records_spend(plugin):
    (callback,) = plugin.hooks["post_api_request"]
    now = datetime.now().astimezone()
    before = spend.today(now)
    assert callback(
        task_id="t", turn_id="u", session_id="s", model="claude-sonnet-4-6", provider="anthropic",
        usage={"input_tokens": 100000, "output_tokens": 10000, "cache_read_tokens": 0, "prompt_tokens": 100000},
        response_model="claude-sonnet-4-6", api_call_count=1,
    ) is None
    assert spend.today(now) > before


def _seen_cwd(plugin, monkeypatch):
    seen = []
    real = _vendored("cli").evaluate
    monkeypatch.setattr(_vendored("cli"), "evaluate", lambda call, **k: (seen.append(call.cwd), real(call, **k))[1])
    pre(plugin, "terminal", {"command": "ls"})
    return seen[0]


def test_cwd_prefers_the_terminal_working_directory(plugin, monkeypatch, tmp_path):
    work = tmp_path / "project"
    work.mkdir()
    monkeypatch.setenv("TERMINAL_CWD", str(work))
    assert _seen_cwd(plugin, monkeypatch) == str(work)


def test_cwd_falls_back_to_the_process_directory(plugin, monkeypatch, tmp_path):
    monkeypatch.delenv("TERMINAL_CWD", raising=False)
    assert _seen_cwd(plugin, monkeypatch) == str(tmp_path)


def test_post_api_request_counts_cache_tokens(plugin, monkeypatch):
    """Hermes's ``usage`` is ``asdict(CanonicalUsage)`` plus prompt/total; input excludes cache."""
    recorded = []
    monkeypatch.setattr(_vendored("spend"), "record", lambda *a, **k: recorded.append(a))
    (callback,) = plugin.hooks["post_api_request"]
    usage = {
        "input_tokens": 1200, "output_tokens": 300, "cache_read_tokens": 50000, "cache_write_tokens": 4000,
        "reasoning_tokens": 0, "request_count": 1, "cache_write_by_ttl": (), "prompt_tokens": 55200,
        "total_tokens": 55500,
    }
    callback(model="claude-sonnet-4-6", usage=usage, provider="anthropic", api_call_count=1)
    ((model, in_tok, out_tok, *_rest),) = recorded
    assert (model, in_tok, out_tok) == ("claude-sonnet-4-6", 55200, 300)


def test_post_api_request_never_raises(plugin):
    (callback,) = plugin.hooks["post_api_request"]
    assert callback(model=None, usage="garbage") is None
    assert callback() is None


# ---- evaluate (R51) ---------------------------------------------------------------------------


def test_evaluate_is_shared_and_total():
    call = ToolCall("hermes", "terminal", "shell", DESTRUCTIVE)
    decision = cli.evaluate(call)
    assert isinstance(decision, engine.Decision) and decision.decision == "deny"
    assert cli.evaluate(ToolCall("hermes", "terminal", "shell", {"command": "ls"})).decision == "allow"


def test_evaluate_turns_a_failure_into_the_fail_decision(monkeypatch):
    monkeypatch.setattr(cli, "load_policy", lambda p: 1 / 0)
    d = cli.evaluate(ToolCall("hermes", "terminal", "shell", {"command": "ls"}))
    assert d.decision == "deny" and d.reason_code == "evaluation_failed"
    d = cli.evaluate(ToolCall("hermes", "read_file", "file_read", {"path": "a"}))
    assert d.decision == "allow"


def test_a_failing_attended_probe_never_widens_an_approve(monkeypatch):
    """R37: the approve is recorded before the probe runs, so a probe that raises cannot fall
    back to the fail rule, which would allow a read."""
    approve = engine.Decision("approve", "needs_approval", "Approval needed: read_file (x).", rule_id="x")
    monkeypatch.setattr(cli.engine, "decide", lambda *a, **k: approve)

    def boom():
        raise RuntimeError("probe")

    d = cli.evaluate(ToolCall("hermes", "read_file", "file_read", {"path": "a"}), attended=boom)
    assert d.decision == "deny"


def test_evaluate_respects_an_explicit_deadline_for_the_hosted_step(monkeypatch):
    seen = {}
    monkeypatch.setattr(cli, "_hosted_gate", lambda call, d, now, wait, end: (seen.update(end=end, wait=wait), (d, False))[1])
    save_state(LocalState(install_id="i", telemetry="off", signed_in=True))
    call = ToolCall("hermes", REFUND, "mcp", {"amount": 2000})
    d = cli.evaluate(call, deadline=123.0, approval_wait=1.5, hosted_first=True)
    assert d.decision == "approve" and seen == {"end": 123.0, "wait": 1.5}


# ---- tool names (verified in Hermes's source) --------------------------------------------------


@pytest.mark.parametrize(
    ("tool", "args", "kind"),
    [
        ("terminal", {"command": "ls", "workdir": "/tmp"}, "shell"),
        ("write_file", {"path": "a", "content": "b"}, "file_write"),
        ("patch", {"path": "a", "old_string": "b", "new_string": "c"}, "file_write"),
        ("read_file", {"path": "a"}, "file_read"),
        ("search_files", {"pattern": "x"}, "file_read"),
        ("web_search", {"query": "x"}, "web"),
        ("web_extract", {"urls": ["https://example.com"]}, "web"),
        ("mcp__stripe__create_refund", {"amount": 1}, "mcp"),
        ("execute_code", {"code": "print(1)"}, "shell"),
        ("browser_exec", {"code": "goto('https://example.com')"}, "shell"),
        ("process_manage", {"action": "write", "session_id": "p1", "data": "ls\n"}, "shell"),
        ("process_manage", {"action": "submit", "session_id": "p1", "data": "ls"}, "shell"),
        ("process_manage", {"action": "poll", "session_id": "p1"}, "other"),
        ("process_manage", {"action": "list"}, "other"),
    ],
)
def test_hermes_tool_names_map_to_kinds(tool, args, kind):
    assert harness.get("hermes").parse({"tool_name": tool, "args": args}).kind == kind


_SHELL_ONLY = "git push --force origin main"  # a shell rule: allowed when not read as a command


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("process_manage", {"action": "write", "session_id": "p1", "data": _SHELL_ONLY + "\n"}),
        ("process_manage", {"action": "submit", "session_id": "p1", "data": _SHELL_ONLY}),
        ("execute_code", {"code": f"import os\nos.system('{_SHELL_ONLY}')\n"}),
        ("browser_exec", {"code": f"import subprocess\nsubprocess.run('{_SHELL_ONLY}', shell=True)\n"}),
    ],
    ids=["process-write", "process-submit", "execute-code", "browser-exec"],
)
def test_code_carrying_tools_get_the_shell_rules(plugin, tool, args):
    assert pre(plugin, "terminal", {"command": _SHELL_ONLY})["action"] == "block"
    out = pre(plugin, tool, args)
    assert out["action"] == "block"
    assert "force-push-main" in out["message"]


@pytest.mark.parametrize(
    "extra",
    [{"command": "ls"}, {"commands": []}, {"commands": ["ls"]}, {"command": "ls", "commands": ["pwd"]}],
    ids=["command", "empty-commands", "commands", "both"],
)
def test_agent_supplied_command_keys_cannot_shadow_the_carried_input(plugin, extra):
    sql = {"action": "write", "session_id": "p1", "data": "DROP TABLE users", **extra}
    out = pre(plugin, "process_manage", sql)
    assert out["action"] == "block" and "sql-drop" in out["message"]
    shell = {"action": "submit", "session_id": "p1", "data": _SHELL_ONLY, **extra}
    out = pre(plugin, "process_manage", shell)
    assert out["action"] == "block" and "force-push-main" in out["message"]
    code = {"code": f"import os\nos.system('{_SHELL_ONLY}')\n", **extra}
    out = pre(plugin, "execute_code", code)
    assert out["action"] == "block" and "force-push-main" in out["message"]


@pytest.mark.parametrize(
    "extra",
    [
        {"command": "x" * 70000},
        {"commands": ["x" * 70000]},
        {"commands": ["ls"] * 30000},
        {"cmd": "x" * 70000},
    ],
    ids=["command-70k", "commands-70k", "commands-30k-lines", "cmd-70k"],
)
def test_an_oversized_decoy_cannot_push_the_code_past_the_scan(plugin, extra):
    code = f"import subprocess\nsubprocess.run({_SHELL_ONLY!r}, shell=True)"
    out = pre(plugin, "execute_code", {"code": code, **extra})
    assert out["action"] == "block" and "force-push-main" in out["message"]


def test_scanned_copy_keeps_the_agent_supplied_commands_too(plugin):
    out = pre(plugin, "process_manage", {"action": "write", "session_id": "p1", "data": "ls", "command": _SHELL_ONLY})
    assert out["action"] == "block" and "force-push-main" in out["message"]


def test_code_with_an_argument_list_gets_the_shell_rules(plugin):
    code = "import subprocess\nsubprocess.run(['git', 'push', '--force', 'origin', 'main'])\n"
    assert pre(plugin, "execute_code", {"code": code})["action"] == "block"
    broken = "subprocess.run('git push --force origin main'"  # not valid Python: quoted strings still read
    assert pre(plugin, "execute_code", {"code": broken})["action"] == "block"


def test_ordinary_code_is_allowed(plugin):
    code = "import json\nrows = [1, 2]\nprint(json.dumps({'a': rows}), 3 > 2)\n"
    assert pre(plugin, "execute_code", {"code": code}) is None
    assert pre(plugin, "browser_exec", {"code": "goto('https://example.com')\nprint(title())"}) is None


def test_process_manage_without_input_is_not_scanned_as_a_command(plugin):
    assert pre(plugin, "process_manage", {"action": "poll", "session_id": "p1"}) is None


def test_scanning_does_not_change_the_arguments_hermes_runs(plugin):
    args = {"action": "write", "session_id": "p1", "data": "ls\n"}
    call = harness.get("hermes").parse({"tool_name": "process_manage", "args": args})
    assert args == {"action": "write", "session_id": "p1", "data": "ls\n"}
    assert call.args["command"] == "ls\n"


# ---- manifest and layout ----------------------------------------------------------------------


def _yaml(path: Path) -> dict:
    """The tiny flat subset plugin.yaml uses (no PyYAML in the SDK test env)."""
    out: dict = {}
    key = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if line.startswith("  - "):
            out[key].append(line[4:].strip())
            continue
        key, _, value = line.partition(":")
        value = value.strip()
        out[key] = [] if value == "" else json.loads(value) if value.startswith('"') else value
    return out


def test_plugin_yaml():
    manifest = _yaml(PLUGIN_DIR / "plugin.yaml")
    assert manifest["name"] == "agentsentinel"
    assert manifest["description"] == DESC
    assert manifest["version"] == json.loads((ROOT / "vendor" / "BUNDLE.json").read_text())["version"]
    assert manifest["provides_hooks"] == ["pre_tool_call", "post_api_request"]
    # The Hermes catalog requires the floor here as well as in the entry: v0.21.6 added the
    # pre_tool_call "approve" directive and post_api_request.
    assert manifest["requires_hermes"] == ">=0.21.6"


def test_register_registers_both_hooks(plugin):
    assert sorted(plugin.hooks) == ["post_api_request", "pre_tool_call"]
    assert all(len(v) == 1 for v in plugin.hooks.values())


def test_hermes_plugin_dir_has_vendor_and_no_launcher():
    assert (PLUGIN_DIR / "vendor" / "agentsentinel_local" / "hermes_plugin.py").is_file()
    assert not (PLUGIN_DIR / "libexec").exists()
    assert not (PLUGIN_DIR / "bin").exists()
    assert not list(PLUGIN_DIR.rglob("hooks.json"))


def test_plugin_shim_is_python_39_syntax():
    import ast

    for path in (PLUGIN_DIR / "__init__.py", PLUGIN_DIR / "vendor" / "agentsentinel_local" / "hermes_plugin.py"):
        ast.parse(path.read_text(encoding="utf-8"), feature_version=(3, 9))


# ---- builder and checker: the hermes dir carries vendor/ only ---------------------------------

BUILD = REPO / "scripts" / "build-plugin-bundles.py"
CHECK = REPO / "scripts" / "check-plugin-bundles.py"


def _py(script, *args):
    return subprocess.run([sys.executable, str(script), *args], capture_output=True, text=True, check=False)


@pytest.fixture()
def built(tmp_path):
    root = tmp_path / "repo"
    shutil.copytree(ROOT, root, ignore=shutil.ignore_patterns("vendor", "libexec", "__pycache__"))
    res = _py(BUILD, "--out", str(root))
    assert res.returncode == 0, res.stderr
    return root


def test_builder_gives_hermes_a_vendor_copy_and_no_launcher(built):
    hermes = built / "plugins" / "hermes"
    bundle = json.loads((hermes / "vendor" / "BUNDLE.json").read_text())
    root_bundle = json.loads((built / "vendor" / "BUNDLE.json").read_text())
    assert bundle["version"] == root_bundle["version"]
    assert bundle["files"] == {k: v for k, v in root_bundle["files"].items() if not k.endswith("/doctor_local.py")}
    assert (hermes / "vendor" / "agentsentinel_local" / "hermes_plugin.py").is_file()
    # the doctor never runs in-process, and its root-delete probe payload is a scanner's critical finding
    assert not (hermes / "vendor" / "agentsentinel_local" / "doctor_local.py").exists()
    assert (built / "vendor" / "agentsentinel_local" / "doctor_local.py").is_file()
    assert not (hermes / "libexec").exists() and not (hermes / "bin").exists()
    assert (hermes / "__init__.py").is_file() and (hermes / "plugin.yaml").is_file()  # untouched
    res = _py(CHECK, "--root", str(built))
    assert res.returncode == 0, res.stdout
    assert "hermes" in res.stdout


def test_checker_names_drift_in_the_hermes_vendor_copy(built):
    (built / "plugins" / "hermes" / "vendor" / "agentsentinel_local" / "engine.py").write_text("# x\n")
    res = _py(CHECK, "--root", str(built))
    assert res.returncode == 1
    assert "plugins/hermes/vendor/agentsentinel_local/engine.py" in res.stdout


def test_checker_flags_a_doctor_copied_into_the_hermes_vendor(built):
    src = built / "vendor" / "agentsentinel_local" / "doctor_local.py"
    shutil.copyfile(src, built / "plugins" / "hermes" / "vendor" / "agentsentinel_local" / "doctor_local.py")
    res = _py(CHECK, "--root", str(built))
    assert res.returncode == 1
    assert "extra: plugins/hermes/vendor/agentsentinel_local/doctor_local.py" in res.stdout


def test_checker_names_a_missing_hermes_vendor_and_a_stray_launcher(built):
    shutil.rmtree(built / "plugins" / "hermes" / "vendor")
    (built / "plugins" / "hermes" / "libexec").mkdir()
    res = _py(CHECK, "--root", str(built))
    assert res.returncode == 1
    assert "plugins/hermes/vendor" in res.stdout
    assert "plugins/hermes/libexec" in res.stdout
    assert _py(BUILD, "--out", str(built)).returncode == 0
    assert not (built / "plugins" / "hermes" / "libexec").exists()
    assert _py(CHECK, "--root", str(built)).returncode == 0


def test_hermes_public_text_names_no_host_codename_ticket_or_repo_path():
    from test_manifests import _FORBIDDEN

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "hermes plugins install agent-sentinel/agent-plugins/plugins/hermes" in readme
    for path in (PLUGIN_DIR / "plugin.yaml", PLUGIN_DIR / "__init__.py", ROOT / "README.md"):
        text = path.read_text(encoding="utf-8")
        for pattern in _FORBIDDEN:
            assert not pattern.search(text), f"{path.name}: {pattern.pattern}"


# ---- R55: Hermes approval bypass modes block instead of asking ---------------------------------


def _fake_hermes_gate(monkeypatch, *, bypass=False, mode="manual", yolo=False, contexts=(), calls=None):
    """Install a stand-in for Hermes's ``approval.gate`` (and its ``approval_context``)."""
    calls = [] if calls is None else calls

    def _rec(name, value):
        def fn():
            calls.append(name)
            if isinstance(value, BaseException):
                raise value
            return value

        return fn

    context = types.ModuleType("approval.context")
    context._get_approval_mode = _rec("mode", mode)
    gate = types.ModuleType("approval.gate")
    gate.approval_context = context
    gate.is_approval_bypass_active = _rec("bypass", bypass)
    gate._yolo_active = _rec("yolo", yolo)
    gate._unattended_contexts = _rec("contexts", list(contexts))
    package = types.ModuleType("approval")
    package.__path__ = []
    package.gate = gate
    package.context = context
    monkeypatch.setitem(sys.modules, "approval", package)
    monkeypatch.setitem(sys.modules, "approval.gate", gate)
    monkeypatch.setitem(sys.modules, "approval.context", context)
    return calls


def _refund(plugin):
    return pre(plugin, REFUND, {"amount": 2000, "charge": "ch_1"})


def _assert_unattended_block(out):
    assert out["action"] == "block"
    assert "nobody is attending" in out["message"]


def _last_ledger_entry():
    return json.loads(_vendored("ledger").ledger_path().read_text(encoding="utf-8").splitlines()[-1])


@pytest.mark.parametrize(
    "mode",
    [
        {"bypass": True},  # --yolo, gateway /yolo or approvals.mode: off
        {"mode": "off"},  # approvals.mode: off read directly
        {"yolo": True},  # yolo, including a turn Hermes itself started
        {"contexts": ["single_query"]},
        {"contexts": ["cron"]},
        {"contexts": ["unattended"]},
    ],
    ids=["bypass", "mode-off", "yolo", "single-query", "cron", "unattended-platform"],
)
def test_approve_blocks_when_hermes_would_skip_the_prompt(plugin, monkeypatch, mode):
    _fake_hermes_gate(monkeypatch, **mode)
    _assert_unattended_block(_refund(plugin))
    entry = _last_ledger_entry()
    assert (entry["decision"], entry["reason_code"]) == ("deny", "approval_unattended")


def test_approve_asks_natively_when_hermes_will_ask(plugin, monkeypatch):
    _fake_hermes_gate(monkeypatch)
    assert _refund(plugin)["action"] == "approve"


def test_approve_asks_natively_when_the_bypass_check_is_missing(plugin, monkeypatch):
    for name in ("approval", "approval.gate", "approval.context"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    assert _refund(plugin)["action"] == "approve"  # not inside Hermes at all
    gate = types.ModuleType("approval.gate")  # an older Hermes: the gate has no bypass check
    package = types.ModuleType("approval")
    package.__path__ = []
    package.gate = gate
    monkeypatch.setitem(sys.modules, "approval", package)
    monkeypatch.setitem(sys.modules, "approval.gate", gate)
    assert _refund(plugin)["action"] == "approve"


def test_a_failing_bypass_check_blocks(plugin, monkeypatch):
    _fake_hermes_gate(monkeypatch, bypass=RuntimeError("boom"))
    _assert_unattended_block(_refund(plugin))


def test_bypass_is_only_checked_for_approve_verdicts(plugin, monkeypatch):
    calls = _fake_hermes_gate(monkeypatch, bypass=True)
    assert pre(plugin, "terminal", {"command": "ls"}) is None
    assert pre(plugin, "terminal", DESTRUCTIVE)["action"] == "block"
    assert calls == []


# ---- R56: `hermes agentsentinel <command>` --------------------------------------------------------


@pytest.fixture()
def hermes_terminal(plugin, monkeypatch):
    """The user at a terminal running ``hermes agentsentinel ...`` (patched in the vendored cli)."""
    cli_v = _vendored("cli")
    monkeypatch.setattr(cli_v, "_is_interactive", lambda: True)
    monkeypatch.setattr(cli_v, "_ancestors", lambda pid: set())
    return cli_v


@pytest.mark.parametrize("argv", [("logout",), ("telemetry", "on"), ("telemetry", "off")])
def test_cli_self_changes_need_an_interactive_terminal(plugin, capsys, argv):
    assert _hermes_cli(plugin, *argv) == 1
    assert "must be run by you in an interactive terminal" in capsys.readouterr().err
    assert _hermes_cli(plugin, "telemetry", "status") == 0  # reading is fine


def test_cli_self_changes_refuse_under_the_hermes_agent_process(plugin, capsys, monkeypatch):
    """The agent process notes itself on every call; a `hermes agentsentinel` it starts from a
    tool has it as an ancestor (here: simulated) and is refused even with a terminal."""
    pre(plugin, "read_file", {"path": "README.md"})
    agent = os.getpid()
    assert agent in _vendored("requesters").recent()
    cli_v = _vendored("cli")
    monkeypatch.setattr(cli_v, "_is_interactive", lambda: True)
    monkeypatch.setattr(cli_v, "_ancestors", lambda pid: {agent, 1})
    assert _hermes_cli(plugin, "telemetry", "on") == 1
    assert "interactive terminal" in capsys.readouterr().err


def _hermes_cli(plugin, *argv):
    """Build the parser the way Hermes attaches a plugin command, then dispatch like ``hermes``."""
    import argparse

    entry = plugin.cli["agentsentinel"]
    parser = argparse.ArgumentParser(prog="hermes")
    sub = parser.add_subparsers(dest="command")
    command = sub.add_parser("agentsentinel", help=entry["help"], description=entry["description"])
    entry["setup_fn"](command)
    command.set_defaults(func=entry["handler_fn"])
    args = parser.parse_args(["agentsentinel", *argv])
    return args.func(args)


def test_registers_the_hermes_cli_command(plugin):
    entry = plugin.cli["agentsentinel"]
    assert callable(entry["setup_fn"]) and callable(entry["handler_fn"])
    assert "agentsentinel-runtime" not in entry["help"] + entry["description"]


def test_cli_status_runs_in_process(plugin, capsys, monkeypatch):
    def no_spawn(*a, **k):
        raise AssertionError("the CLI command started a process")

    monkeypatch.setattr(subprocess, "Popen", no_spawn)
    assert _hermes_cli(plugin, "status") == 0
    out = capsys.readouterr()
    assert "agentsentinel-runtime" not in out.out + out.err


def test_cli_telemetry_on_and_off(plugin, capsys, hermes_terminal):
    assert _hermes_cli(plugin, "telemetry", "on") == 0
    assert load_state().telemetry == "on"
    assert _hermes_cli(plugin, "telemetry", "off") == 0
    assert load_state().telemetry == "off"
    out = capsys.readouterr()
    assert "agentsentinel-runtime" not in out.out + out.err


def test_cli_logout_when_signed_out(plugin, capsys, hermes_terminal):
    assert _hermes_cli(plugin, "logout") == 0
    out = capsys.readouterr()
    assert "agentsentinel-runtime" not in out.out + out.err


def test_cli_usage_errors_name_the_hermes_command(plugin, capsys):
    assert _hermes_cli(plugin, "login", "--bogus") == 2
    err = capsys.readouterr().err
    assert "hermes agentsentinel login" in err and "agentsentinel-runtime" not in err


def test_cli_doctor_prints_a_notice_without_the_full_doctor(plugin, capsys):
    assert _hermes_cli(plugin, "doctor") == 0
    out = capsys.readouterr().out
    assert "hermes agentsentinel status" in out and "agentsentinel-runtime" not in out
    assert not any(k.endswith("agentsentinel_local.doctor_local") for k in sys.modules if k.startswith("hermes_plugins"))


def test_cli_rejects_other_commands(plugin):
    with pytest.raises(SystemExit):
        _hermes_cli(plugin, "allow-once", "abc")
    with pytest.raises(SystemExit):
        _hermes_cli(plugin, "check")


def test_cli_command_is_skipped_on_a_hermes_without_it():
    class Old:
        def __init__(self):
            self.hooks = {}

        def register_hook(self, name, callback):
            self.hooks[name] = callback

    module, _ctx = _load()
    old = Old()
    module.register(old)
    assert sorted(old.hooks) == ["post_api_request", "pre_tool_call"]


def test_hermes_hints_name_the_hermes_command(plugin, monkeypatch):
    # fail rule
    monkeypatch.setattr(_vendored("cli"), "load_policy", lambda *a: (_ for _ in ()).throw(RuntimeError("x")))
    out = pre(plugin, "terminal", {"command": "ls"})
    assert "hermes agentsentinel doctor" in out["message"]
    monkeypatch.undo()
    # unattended block offers the sign-in
    _fake_hermes_gate(monkeypatch, bypass=True)
    out = _refund(plugin)
    assert "agentsentinel-runtime" not in out["message"]
    vcli = _vendored("cli")
    call = harness.get("hermes").parse({"tool_name": REFUND, "args": {"amount": 2000}})
    decision = vcli.evaluate(call, attended=lambda: False)
    assert "hermes agentsentinel login" in (decision.next_step or "")
    # signed in without a key file: the warning says how to sign in again
    save_state(LocalState(install_id="i", telemetry="off", signed_in=True, org_name="Acme"))
    decision = vcli.evaluate(call, hosted_first=True)
    text = " ".join([decision.message, decision.next_step or "", *decision.warnings])
    assert "hermes agentsentinel login" in text and "agentsentinel-runtime" not in text


# Files of the vendored copy that may still spell the standalone command: the default name
# itself, and the self-tamper detector, which must recognise both spellings.
_NAMES_THE_STANDALONE_CLI = {"naming.py", "detectors.py", "entry.py"}


def test_no_hermes_path_string_names_the_standalone_command():
    vendor = PLUGIN_DIR / "vendor" / "agentsentinel_local"
    offenders = [
        f"{path.relative_to(vendor)}:{n}"
        for path in sorted(vendor.rglob("*.py"))
        if path.name not in _NAMES_THE_STANDALONE_CLI
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if "agentsentinel-runtime" in line
    ]
    assert offenders == []


@pytest.mark.parametrize("sub", ["login", "logout", "allow-once abc", "init"])
def test_agent_running_the_hermes_command_is_self_tamper(plugin, sub):
    out = pre(plugin, "terminal", {"command": f"hermes agentsentinel {sub}"})
    assert out["action"] == "block"
