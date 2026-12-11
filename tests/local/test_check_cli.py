from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import pytest

from agentsentinel_local import allow_once, cli, harness, ledger, paths, presets, spend

SCRIPT = str(Path(sys.executable).parent / "agentsentinel-runtime")


@pytest.fixture(autouse=True)
def dirs(monkeypatch, tmp_path):
    monkeypatch.setenv("AGENTSENTINEL_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("AGENTSENTINEL_STATE_DIR", str(tmp_path / "state"))
    return tmp_path


def _env(tmp_path):
    return dict(os.environ, AGENTSENTINEL_CONFIG_DIR=str(tmp_path / "cfg"), AGENTSENTINEL_STATE_DIR=str(tmp_path / "state"))


def _run(args, stdin, tmp_path):
    return subprocess.run([SCRIPT, *args], input=stdin, capture_output=True, text=True, env=_env(tmp_path), timeout=30)


def _generic(tool, args):
    return json.dumps({"tool": tool, "args": args})


def _check(tool, args, harness_name="generic", now=None):
    return cli.check(harness_name, io.StringIO(_generic(tool, args)), now or datetime.now().astimezone())


def test_drop_table_denied(tmp_path):
    p = _run(["check", "--harness", "generic"], _generic("Bash", {"command": "psql -c 'DROP TABLE users'"}), tmp_path)
    assert p.returncode == 0
    assert json.loads(p.stdout)["decision"] == "deny"


def test_stripe_refund_7500_denied(tmp_path):
    p = _run(["check", "--harness", "generic"], _generic("mcp__stripe__create_refund", {"amount": 7500}), tmp_path)
    assert json.loads(p.stdout)["decision"] == "deny"


def test_ls_allowed(tmp_path):
    p = _run(["check", "--harness", "generic"], _generic("Bash", {"command": "ls"}), tmp_path)
    d = json.loads(p.stdout)
    assert d["decision"] == "allow"
    assert set(d) == {"decision", "reason_code", "message", "rule_id", "limit", "remaining", "next_step", "warnings"}


def test_garbage_stdin_fails_closed_for_shell(tmp_path):
    p = _run(["check", "--harness", "generic"], "not json {{", tmp_path)
    assert p.returncode == 0
    d = json.loads(p.stdout)
    assert d["decision"] == "deny" and d["reason_code"] == "evaluation_failed"


def test_unknown_harness_exit_2(tmp_path):
    p = _run(["check", "--harness", "nope"], "{}", tmp_path)
    assert p.returncode == 2


def test_check_does_not_import_agent_sentinel(tmp_path):
    p = subprocess.run(
        [sys.executable, "-X", "importtime", SCRIPT, "check", "--harness", "generic"],
        input=_generic("Bash", {"command": "ls"}),
        capture_output=True,
        text=True,
        env=_env(tmp_path),
        timeout=30,
    )
    mods = [line.split("|")[-1].strip() for line in p.stderr.splitlines() if "|" in line]
    assert mods and not [m for m in mods if m.split(".")[0] == "agent_sentinel"]


def test_ledger_written_without_raw_args():
    _check("Bash", {"command": "echo SECRET-VALUE-1"})
    text = ledger.ledger_path().read_text()
    assert "SECRET-VALUE-1" not in text
    line = json.loads(text.splitlines()[0])
    assert set(line["inputs"]) == {"tool", "args_digest"} and line["decision"] == "allow"


def test_ledger_failure_adds_warning_not_change(monkeypatch):
    def boom(entry):
        raise OSError("disk full")

    monkeypatch.setattr(ledger, "append", boom)
    d = json.loads(_check("Bash", {"command": "ls"})[0])
    assert d["decision"] == "allow" and any("ledger" in w.lower() for w in d["warnings"])


def test_corrupt_policy_fails_closed():
    cfg = paths.config_dir()
    cfg.mkdir(parents=True)
    (cfg / "policy.yaml").write_text("::: not [valid")
    d = json.loads(_check("Bash", {"command": "ls"})[0])
    assert d["decision"] == "deny" and d["reason_code"] == "evaluation_failed"


def test_corrupt_spend_file_fails_closed_with_warning():
    spend.record("claude-sonnet-4", 10, 10, 0.01, datetime.now().astimezone(), harness="generic")
    day = next((paths.state_dir() / "spend").glob("*.json"))
    day.write_text("garbage")
    d = json.loads(_check("Bash", {"command": "make build"})[0])
    assert d["decision"] == "deny" and d["reason_code"] == "evaluation_failed"
    assert any("delete it to reset today's spend" in w and day.name in w for w in d["warnings"])
    assert day.read_text() == "garbage"


def test_spend_not_read_when_disabled(monkeypatch):
    cfg = paths.config_dir()
    cfg.mkdir(parents=True)
    (cfg / "policy.yaml").write_text(presets.render("coding-agent"))
    from agentsentinel_local.policy import load_policy

    policy = load_policy(cfg / "policy.yaml")
    called = []
    monkeypatch.setattr(spend, "today", lambda now: called.append(1) or 0.0)
    monkeypatch.setattr(cli, "load_policy", lambda p: __import__("dataclasses").replace(policy, spend_enabled=False))
    _check("Bash", {"command": "ls"})
    assert not called


def test_timeout_fails_closed(monkeypatch):
    from agentsentinel_local import engine

    monkeypatch.setattr(cli, "DEADLINE_SECONDS", 0.2)
    monkeypatch.setattr(engine, "decide", lambda *a, **k: time.sleep(5))
    start = time.monotonic()
    d = json.loads(_check("Bash", {"command": "ls"})[0])
    assert time.monotonic() - start < 3
    assert d["decision"] == "deny" and d["reason_code"] == "evaluation_failed"


def test_allow_once_in_process(monkeypatch):
    class NoAsk:
        def __init__(self, inner):
            self.inner = inner

        def __getattr__(self, n):
            return getattr(self.inner, n)

        def supports_ask(self, call):
            return False

        def render(self, decision, *, allow_once_id=None, call=None):
            assert call is not None
            return json.dumps({**decision.to_json(), "id": allow_once_id}), 0

    inner = harness.get("generic")
    monkeypatch.setattr(harness, "get", lambda n: NoAsk(inner))
    now = datetime.now().astimezone()
    cmd = {"command": "git push --force origin main"}  # placeholder, replaced below if not approve
    # find a command needing approval under the default policy
    probe = None
    for candidate in ("terraform apply", "vercel deploy --prod", "kubectl apply -f x.yaml", "git push origin main"):
        out = json.loads(_check("Bash", {"command": candidate}, now=now)[0])
        if out["decision"] == "approve":
            probe = candidate
            break
    assert probe is not None, "no command needing approval found"
    cmd = {"command": probe}
    out1 = json.loads(_check("Bash", cmd, now=now)[0])
    tid = out1["id"]
    assert tid
    assert json.loads(_check("Bash", cmd, now=now)[0])["decision"] == "approve"  # not yet approved by a human
    assert allow_once.approve(tid, now) == "Bash"
    out3 = json.loads(_check("Bash", cmd, now=now)[0])
    assert out3["decision"] == "allow" and out3["reason_code"] == "allowed_once"
    assert out3["message"] == "Allowed once by the user: Bash."
    assert json.loads(_check("Bash", cmd, now=now)[0])["decision"] == "approve"  # consumed


def test_usage_records_and_prints_nothing(capsys):
    payload = json.dumps({"model": "claude-sonnet-4", "input_tokens": 1000, "output_tokens": 500})
    assert cli.usage("generic", io.StringIO(payload), datetime.now().astimezone()) == 0
    assert capsys.readouterr().out == ""


def test_usage_records_when_supported(monkeypatch):
    from agentsentinel_local.harness import UsageEvent

    class Fake:
        def parse_usage(self, raw):
            return UsageEvent("claude-code", "claude-sonnet-4", 1000, 500)

    monkeypatch.setattr(harness, "get", lambda n: Fake())
    assert cli.usage("claude-code", io.StringIO("{}"), datetime.now().astimezone()) == 0
    assert spend.today(datetime.now().astimezone()) > 0


def test_usage_never_raises(capsys):
    assert cli.usage("generic", io.StringIO("garbage"), datetime.now().astimezone()) == 0
    assert cli.usage("nope", io.StringIO("{}"), datetime.now().astimezone()) == 0
    assert capsys.readouterr().out == ""


def test_allow_once_command_refuses_without_tty(monkeypatch, capsys):
    monkeypatch.setattr(cli, "_is_interactive", lambda: False)
    assert cli.main(["allow-once", "abc123"]) == 2
    assert "allow-once must be run by you in an interactive terminal." in capsys.readouterr().err


class _KeepOpen(io.StringIO):
    def close(self):
        pass


def _tty(monkeypatch, answer):
    monkeypatch.setattr(cli, "_is_interactive", lambda: True)
    out = _KeepOpen()
    monkeypatch.setattr(cli, "_open_tty", lambda: (io.StringIO(answer + "\n"), out))
    return out


def test_allow_once_command_approves(monkeypatch, capsys):
    digest = allow_once.args_digest({"a": 1})
    tid = allow_once.issue("Bash", digest, datetime.now().astimezone())
    out = _tty(monkeypatch, "y")
    assert cli.main(["allow-once", tid]) == 0
    assert "Allow Bash once in the next 10 minutes? [y/N] " in out.getvalue()
    assert "Approved. Retry the action in your agent." in capsys.readouterr().out
    assert allow_once.consume("Bash", digest, datetime.now().astimezone())


def test_allow_once_command_declined(monkeypatch):
    digest = allow_once.args_digest({"a": 1})
    tid = allow_once.issue("Bash", digest, datetime.now().astimezone())
    _tty(monkeypatch, "n")
    assert cli.main(["allow-once", tid]) == 1
    assert not allow_once.consume("Bash", digest, datetime.now().astimezone())


def test_allow_once_unknown_id(monkeypatch, capsys):
    _tty(monkeypatch, "y")
    assert cli.main(["allow-once", "zzzzzz"]) == 1
    assert "No pending approval with id zzzzzz (it may have expired)." in capsys.readouterr().err


@pytest.mark.parametrize("argv", [["login", "--bogus"], ["logout", "now"]])
def test_login_logout_reject_bad_arguments(argv, capsys):
    assert cli.main(argv) == 2
    assert "usage: agentsentinel-runtime" in capsys.readouterr().err


def test_ancestors_includes_parent():
    chain = cli._ancestors(os.getpid())
    assert chain is None or os.getppid() in chain


def test_requester_pid_stored():
    now = datetime.now().astimezone()
    tid = allow_once.issue("Bash", allow_once.args_digest({"a": 1}), now, requester_pid=4242)
    assert allow_once.requester_pid(tid, now) == 4242


def test_allow_once_refused_from_requesters_process_tree(monkeypatch, capsys):
    now = datetime.now().astimezone()
    tid = allow_once.issue("Bash", allow_once.args_digest({"a": 1}), now, requester_pid=222)
    monkeypatch.setattr(cli, "_ancestors", lambda pid: {111, 222, 1})
    out = _tty(monkeypatch, "y")
    assert cli.main(["allow-once", tid]) == 2
    assert "allow-once must be run by you in an interactive terminal." in capsys.readouterr().err
    assert out.getvalue() == ""
    assert not allow_once.consume("Bash", allow_once.args_digest({"a": 1}), now)


def test_allow_once_unrelated_requester_proceeds(monkeypatch):
    now = datetime.now().astimezone()
    tid = allow_once.issue("Bash", allow_once.args_digest({"a": 1}), now, requester_pid=999)
    monkeypatch.setattr(cli, "_ancestors", lambda pid: {111, 222, 1})
    out = _tty(monkeypatch, "y")
    assert cli.main(["allow-once", tid]) == 0
    assert "Allow Bash once" in out.getvalue()


def test_allow_once_unreadable_chain_proceeds(monkeypatch):
    now = datetime.now().astimezone()
    tid = allow_once.issue("Bash", allow_once.args_digest({"a": 1}), now, requester_pid=222)
    monkeypatch.setattr(cli, "_ancestors", lambda pid: None)
    _tty(monkeypatch, "y")
    assert cli.main(["allow-once", tid]) == 0


# --- review fixes -----------------------------------------------------------


def test_usage_bad_harness_and_bare_usage_silent_exit_0(tmp_path):
    for argv in (["usage", "--harness", "nope"], ["usage"], ["usage", "--bogus"]):
        p = _run(argv, "garbage", tmp_path)
        assert p.returncode == 0 and p.stdout == "" and p.stderr == "", argv


def test_ledger_and_state_failures_of_any_type_only_warn(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("weird")

    monkeypatch.setattr(ledger, "append", boom)
    monkeypatch.setattr(cli, "save_state", boom)
    from agentsentinel_local import offers

    monkeypatch.setattr(
        offers, "next_step", lambda d, c, s, n: ("x", __import__("dataclasses").replace(s, signed_in=not s.signed_in))
    )
    d = json.loads(_check("Bash", {"command": "ls"})[0])
    assert d["decision"] == "allow"
    assert len(d["warnings"]) == 2


_TABLE = {
    100: (90, "agentsentinel-runtime"),
    90: (80, "sh"),
    80: (70, "node"),
    70: (1, "zsh"),
}


def test_requester_pid_skips_shells(monkeypatch):
    monkeypatch.setattr(cli, "_proc_info", lambda pid: _TABLE.get(pid))
    assert cli._requester_pid(100) == 80


def test_requester_pid_skips_the_plugin_launcher(monkeypatch):
    """python <- agentsentinel (the shebang launcher, new each call) <- sh -c <- the harness."""
    table = {200: (190, "python3"), 190: (180, "agentsentinel"), 180: (170, "sh"), 170: (1, "claude")}
    monkeypatch.setattr(cli, "_proc_info", lambda pid: table.get(pid))
    assert cli._requester_pid(200) == 170


def test_requester_pid_falls_back_to_getppid(monkeypatch):
    monkeypatch.setattr(cli, "_proc_info", lambda pid: None)
    assert cli._requester_pid(100) == os.getppid()


def test_requester_pid_caps_hops(monkeypatch):
    monkeypatch.setattr(cli, "_proc_info", lambda pid: (pid + 1, "sh"))
    assert cli._requester_pid(100) == os.getppid()


def test_reissue_refreshes_requester_and_reason():
    now = datetime.now().astimezone()
    digest = allow_once.args_digest({"a": 1})
    tid = allow_once.issue("Bash", digest, now, requester_pid=1, reason="old")
    assert allow_once.issue("Bash", digest, now, requester_pid=2, reason="new") == tid
    assert allow_once.requester_pid(tid, now) == 2
    assert allow_once.reason(tid, now) == "new"


def test_reason_validated_and_capped():
    now = datetime.now().astimezone()
    tid = allow_once.issue("Bash", allow_once.args_digest({}), now, reason="x" * 1000)
    assert len(allow_once.reason(tid, now)) <= 300


def test_prompt_shows_reason(monkeypatch):
    now = datetime.now().astimezone()
    tid = allow_once.issue("Bash", allow_once.args_digest({"a": 1}), now, reason="Approval needed: Bash would deploy (deploy).")
    out = _tty(monkeypatch, "n")
    cli.main(["allow-once", tid])
    assert "Approval needed: Bash would deploy (deploy).\nAllow this once in the next 10 minutes? [y/N] " in out.getvalue()


def test_check_issue_records_reason_and_requester(monkeypatch):
    class NoAsk:
        def __init__(self, inner):
            self.inner = inner

        def __getattr__(self, n):
            return getattr(self.inner, n)

        def supports_ask(self, call):
            return False

        def render(self, decision, *, allow_once_id=None, call=None):
            return json.dumps({"id": allow_once_id}), 0

    monkeypatch.setattr(cli, "_proc_info", lambda pid: _TABLE.get(pid))
    monkeypatch.setattr(cli, "_requester_pid", lambda pid=None: 4321)
    inner = harness.get("generic")
    monkeypatch.setattr(harness, "get", lambda n: NoAsk(inner))
    now = datetime.now().astimezone()
    for candidate in ("terraform apply", "vercel deploy --prod", "kubectl apply -f x.yaml", "git push origin main"):
        out = json.loads(_check("Bash", {"command": candidate}, now=now)[0])
        if out["id"]:
            assert allow_once.requester_pid(out["id"], now) == 4321
            assert "Approval needed" in allow_once.reason(out["id"], now)
            return
    raise AssertionError("no approval command found")


def test_sanitize_replaces_control_and_bidi():
    s = allow_once.sanitize("Bash\x1b[2Jx\r\x07\u202e\u2066y")
    assert s == "Bash?[2Jx????y"
    assert allow_once.sanitize("plain text") == "plain text"


def test_prompt_has_no_escapes_for_hostile_tool_name(monkeypatch):
    now = datetime.now().astimezone()
    tool = "Bash\x1b[2Jx\u202e"
    tid = allow_once.issue(tool, allow_once.args_digest({"a": 1}), now, reason="bad \x1b[31m reason\u2067")
    out = _tty(monkeypatch, "n")
    cli.main(["allow-once", tid])
    text = out.getvalue()
    assert "\x1b" not in text and "\u202e" not in text and "\u2067" not in text
    assert "reason" in text


def test_prompt_sanitizes_tool_without_reason(monkeypatch):
    now = datetime.now().astimezone()
    tid = allow_once.issue("Bash\x1b[2Jx", allow_once.args_digest({"a": 1}), now)
    out = _tty(monkeypatch, "n")
    cli.main(["allow-once", tid])
    assert "\x1b" not in out.getvalue()


def test_hostile_tool_name_still_consumable():
    now = datetime.now().astimezone()
    digest = allow_once.args_digest({"a": 1})
    tid = allow_once.issue("Bash\x1b[2Jx", digest, now)
    allow_once.approve(tid, now)
    assert allow_once.consume("Bash\x1b[2Jx", digest, now)


def test_requester_pid_skips_login_shell_dash(monkeypatch):
    table = {100: (90, "agentsentinel-runtime"), 90: (80, "-zsh"), 80: (1, "node")}
    monkeypatch.setattr(cli, "_proc_info", lambda pid: table.get(pid))
    assert cli._requester_pid(100) == 80


def test_token_binds_exact_tool_name():
    now = datetime.now().astimezone()
    digest = allow_once.args_digest({"a": 1})
    a = allow_once.issue("Bash\x1b", digest, now)
    b = allow_once.issue("Bash?", digest, now)
    assert a != b
    allow_once.approve(a, now)
    assert not allow_once.consume("Bash?", digest, now)
    assert allow_once.consume("Bash\x1b", digest, now)
    allow_once.approve(b, now)
    assert not allow_once.consume("Bash\x1b", digest, now)
    assert allow_once.consume("Bash?", digest, now)


def test_display_is_sanitized_pending_tool():
    now = datetime.now().astimezone()
    tid = allow_once.issue("Bash\x1b[2J", allow_once.args_digest({}), now)
    assert allow_once.pending_tool(tid, now) == "Bash?[2J"
    assert allow_once.approve(tid, now) == "Bash?[2J"


def test_requester_pid_basename_of_comm(monkeypatch):
    table = {100: (90, "agentsentinel-runtime"), 90: (80, "-/bin/zsh"), 80: (70, "/bin/bash"), 70: (60, "node")}
    monkeypatch.setattr(cli, "_proc_info", lambda pid: table.get(pid))
    assert cli._requester_pid(100) == 70
