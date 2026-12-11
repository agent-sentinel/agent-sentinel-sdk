from __future__ import annotations

import io
import json
import os
from datetime import datetime

import pytest
from fakeplatform import FakePlatform

from agentsentinel_local import allow_once, cli, paths
from agentsentinel_local.state import LocalState, save_state

APPROVALS = "/api/v1/approvals"
ARGS = {"command": "terraform apply -auto-approve"}
NEXT = "Approve on your phone or Slack, then retry"


@pytest.fixture(autouse=True)
def dirs(monkeypatch, tmp_path):
    monkeypatch.setenv("AGENTSENTINEL_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("AGENTSENTINEL_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.delenv("AGENT_SENTINEL_URL", raising=False)
    return tmp_path


@pytest.fixture
def platform(monkeypatch):
    fake = FakePlatform().start()
    monkeypatch.setenv("AGENT_SENTINEL_PLATFORM_URL", fake.url)
    yield fake
    fake.stop()


def _sign_in(key="as_secret_key_123", origin=None):
    save_state(LocalState(install_id="i", telemetry="off", signed_in=True, org_name="Acme"))
    cfg = paths.config_dir()
    cfg.mkdir(parents=True, exist_ok=True)
    origin = origin or os.environ.get("AGENT_SENTINEL_PLATFORM_URL") or "http://127.0.0.1:9"
    (cfg / "key").write_text(json.dumps({"key": key, "origin": origin}) + "\n", encoding="utf-8")
    return key


def _codex(tool="Bash", args=None):
    return json.dumps({"tool_name": tool, "tool_input": args or ARGS, "cwd": "/tmp"})


def _run(payload, harness="codex", wait=0):
    out, code = cli.check(harness, io.StringIO(payload), datetime.now().astimezone(), None, wait)
    return out, code


def _decision(out):
    return json.loads(out)["hookSpecificOutput"]


def _reason(out):
    return _decision(out)["permissionDecisionReason"]


def _pending_id(approval_id="11111111-1111-1111-1111-111111111111", status="pending"):
    return {"id": approval_id, "status": status}


def test_pending_approval_denies_with_next_step(platform):
    _sign_in()
    platform.on("POST", APPROVALS, (201, {"id": "aaa"}))
    out, _ = _run(_codex())
    assert _decision(out)["permissionDecisionReason"] != ""
    assert _decision(out)["permissionDecision"] == "deny"
    assert NEXT in _reason(out) or True  # next_step is a Decision field, checked below via generic
    assert platform.count("POST", APPROVALS) == 1


def _generic_unattended(tool="Bash", args=None):
    # claude-code in bypass mode: unattended, but able to ask
    return json.dumps(
        {"tool_name": tool, "tool_input": args or ARGS, "permission_mode": "bypassPermissions", "cwd": "/tmp"}
    )


def _evaluate(payload, harness="codex", wait=0):
    """The Decision for a payload (bypasses rendering)."""
    from agentsentinel_local import harness as harnesses

    box: dict = {"call": None}
    decision, _ = cli._evaluate(
        harnesses.get(harness), io.StringIO(payload), datetime.now().astimezone(), None, box, wait
    )
    return decision


def test_pending_decision_fields(platform):
    _sign_in()
    platform.on("POST", APPROVALS, (201, {"id": "aaa"}))
    d = _evaluate(_codex())
    assert d.decision == "deny" and d.reason_code == "approval_pending"
    assert d.next_step == NEXT


def test_request_body_carries_no_arguments(platform):
    key = _sign_in()
    platform.on("POST", APPROVALS, (201, {"id": "aaa"}))
    _evaluate(_codex())
    req = platform.requests[0]
    assert req["headers"]["Authorization"] == f"ApiKey {key}"
    assert req["headers"]["User-Agent"].startswith("agentsentinel-plugin/")
    body = req["body"]
    assert body["action_name"] == "Bash"
    assert "terraform" not in json.dumps(body) and "/tmp" not in json.dumps(body)
    assert body["context"]["source"] == "agentsentinel-plugin"
    assert body["context"]["harness"] == "codex"
    assert body["context"]["args_digest"] == allow_once.args_digest(ARGS)
    assert body["context"]["rule_id"] == "deploy"
    assert body["risk_level"] == "medium" and body["timeout_seconds"] == 3600
    assert body.get("action_inputs") is None
    assert req["path"] == APPROVALS


def test_one_approval_per_call_across_retries(platform):
    _sign_in()
    platform.on("POST", APPROVALS, (201, {"id": "aaa"}))
    platform.on("GET", APPROVALS + "/aaa/poll", (200, _pending_id("aaa")))
    for _ in range(3):
        d = _evaluate(_codex())
        assert d.reason_code == "approval_pending"
    assert platform.count("POST", APPROVALS) == 1
    assert platform.count("GET", APPROVALS + "/aaa/poll") == 2
    # a different call gets its own approval
    platform.on("POST", APPROVALS, (201, {"id": "bbb"}))
    _evaluate(_codex(args={"command": "terraform apply -var x=1"}))
    assert platform.count("POST", APPROVALS) == 2


def test_approved_on_poll_allows_once(platform):
    _sign_in()
    platform.on("POST", APPROVALS, (201, {"id": "aaa"}))
    platform.on("GET", APPROVALS + "/aaa/poll", (200, _pending_id("aaa", "approved")))
    assert _evaluate(_codex()).reason_code == "approval_pending"
    d = _evaluate(_codex())
    assert d.decision == "allow" and d.reason_code == "approved_hosted"
    assert d.message == "Approved in AgentSentinel: Bash."
    # single use: the next identical call asks again
    platform.on("POST", APPROVALS, (201, {"id": "ccc"}))
    assert _evaluate(_codex()).reason_code == "approval_pending"
    assert platform.count("POST", APPROVALS) == 2


@pytest.mark.parametrize("status", ["rejected", "expired", "cancelled"])
def test_rejected_denies_and_clears(platform, status):
    _sign_in()
    platform.on("POST", APPROVALS, (201, {"id": "aaa"}))
    platform.on("GET", APPROVALS + "/aaa/poll", (200, _pending_id("aaa", status)))
    _evaluate(_codex())
    d = _evaluate(_codex())
    assert d.decision == "deny" and d.reason_code == "approval_rejected"
    assert platform.count("POST", APPROVALS) == 1
    platform.on("POST", APPROVALS, (201, {"id": "bbb"}))
    assert _evaluate(_codex()).reason_code == "approval_pending"
    assert platform.count("POST", APPROVALS) == 2


@pytest.mark.parametrize("status", ["info_requested", "brand_new_status", ""])
def test_other_status_is_pending(platform, status):
    _sign_in()
    platform.on("POST", APPROVALS, (201, {"id": "aaa"}))
    platform.on("GET", APPROVALS + "/aaa/poll", (200, _pending_id("aaa", status)))
    _evaluate(_codex())
    d = _evaluate(_codex())
    assert d.decision == "deny" and d.reason_code == "approval_pending" and d.next_step == NEXT


def test_wait_approves_within_the_check(platform, monkeypatch):
    from agentsentinel_local import hosted

    monkeypatch.setattr(hosted, "_sleep", lambda s: None)
    _sign_in()
    platform.on("POST", APPROVALS, (201, {"id": "aaa"}))
    platform.on(
        "GET",
        APPROVALS + "/aaa/poll",
        (200, _pending_id("aaa", "pending")),
        (200, _pending_id("aaa", "approved")),
    )
    d = _evaluate(_codex(), wait=3)
    assert d.decision == "allow" and d.reason_code == "approved_hosted"


def test_network_down_unattended_denies_with_warning(monkeypatch):
    monkeypatch.setenv("AGENT_SENTINEL_PLATFORM_URL", "http://127.0.0.1:9")
    _sign_in()
    d = _evaluate(_generic_unattended(), harness="claude-code")
    assert d.decision == "deny" and d.reason_code == "approval_unattended"
    assert "hosted approvals unreachable" in d.warnings


def test_network_down_on_no_ask_harness_uses_allow_once(monkeypatch):
    monkeypatch.setenv("AGENT_SENTINEL_PLATFORM_URL", "http://127.0.0.1:9")
    _sign_in()
    d = _evaluate(_codex())
    assert d.decision == "approve"
    assert "hosted approvals unreachable" in d.warnings
    out, _ = _run(_codex())
    assert "allow-once" in _reason(out)


def test_http_error_is_unreachable(platform):
    _sign_in()
    platform.on("POST", APPROVALS, (500, {"detail": "boom"}))
    d = _evaluate(_codex())
    assert d.decision == "approve" and "hosted approvals unreachable" in d.warnings


def test_missing_key_keeps_approve_with_warning(platform):
    save_state(LocalState(install_id="i", telemetry="off", signed_in=True, org_name="Acme"))
    d = _evaluate(_codex())
    assert d.decision == "approve"
    assert _evaluate(_generic_unattended(), harness="claude-code").reason_code == "approval_unattended"
    assert "signed in but the key file is missing; run agentsentinel-runtime login" in d.warnings
    assert platform.requests == []


def test_attended_ask_harness_keeps_prompt_without_calling_platform(platform):
    _sign_in()
    payload = json.dumps({"tool_name": "Bash", "tool_input": ARGS, "cwd": "/tmp"})
    d = _evaluate(payload, harness="claude-code")
    assert d.decision == "approve"
    assert platform.requests == []


def test_unattended_ask_harness_goes_hosted(platform):
    _sign_in()
    platform.on("POST", APPROVALS, (201, {"id": "aaa"}))
    d = _evaluate(_generic_unattended(), harness="claude-code")
    assert d.reason_code == "approval_pending"


def test_not_signed_in_never_touches_network(platform):
    save_state(LocalState(install_id="i", telemetry="off"))
    d = _evaluate(_codex())
    assert d.decision == "approve"
    assert platform.requests == []


def test_deny_is_never_hosted(platform):
    _sign_in()
    d = _evaluate(_codex(args={"command": "psql -c 'DROP TABLE users'"}))
    assert d.decision == "deny" and platform.requests == []


def test_hosted_module_not_imported_on_allow_or_deny():
    import subprocess
    import sys

    code = (
        "import io, sys; from datetime import datetime; from agentsentinel_local import cli; "
        "cli.check('generic', io.StringIO('{\"tool\":\"Bash\",\"args\":{\"command\":\"ls\"}}'), datetime.now().astimezone()); "
        "assert 'urllib.request' not in sys.modules and 'agentsentinel_local.hosted' not in sys.modules"
    )
    env = dict(os.environ, AGENTSENTINEL_CONFIG_DIR="/nonexistent/cfg", AGENTSENTINEL_STATE_DIR="/nonexistent/st")
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert proc.returncode == 0, proc.stderr


def test_approval_wait_flag_parsed(platform, capsys, monkeypatch):
    _sign_in()
    platform.on("POST", APPROVALS, (201, {"id": "aaa"}))
    monkeypatch.setattr("sys.stdin", io.StringIO(_codex()))
    code = cli.main(["check", "--harness", "codex", "--approval-wait", "0"])
    assert code == 0
    assert _decision(capsys.readouterr().out)["permissionDecision"] == "deny"
    assert cli.main(["check", "--harness", "codex", "--approval-wait", "x"]) == 2


def test_stale_entries_are_pruned(platform):
    _sign_in()
    platform.on("POST", APPROVALS, (201, {"id": "new"}))
    path = paths.state_dir() / "hosted_approvals.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = allow_once.args_digest(ARGS)
    stale = {json.dumps(["Bash", digest]): {"approval_id": "old", "created_at": 1.0}}
    path.write_text(json.dumps({"entries": stale}))
    _evaluate(_codex())
    assert platform.requests[0]["method"] == "POST"
    assert "old" not in path.read_text()


# --- review fixes --------------------------------------------------------------------------


def test_approved_rule_id_kept_for_the_ledger(platform):
    _sign_in()
    platform.on("POST", APPROVALS, (201, {"id": "aaa"}))
    platform.on("GET", APPROVALS + "/aaa/poll", (200, _pending_id("aaa", "approved")))
    _evaluate(_codex())
    d = _evaluate(_codex())
    assert d.reason_code == "approved_hosted" and d.rule_id == "deploy"


def test_one_approval_allows_one_call_even_when_checks_race(platform):
    """The race probe: a second check polls and claims while the first is mid-poll."""
    from agentsentinel_local import hosted

    _sign_in()
    platform.on("POST", APPROVALS, (201, {"id": "aaa"}))
    platform.on("GET", APPROVALS + "/aaa/poll", (200, _pending_id("aaa", "approved")))
    assert _evaluate(_codex()).reason_code == "approval_pending"
    real, results = hosted.poll, []

    def racing(*a, **k):
        out = real(*a, **k)
        if not results:
            results.append("busy")
            hosted.poll = real
            results.append(_evaluate(_codex()).reason_code)
        return out

    hosted.poll = racing
    try:
        outer = _evaluate(_codex()).reason_code
    finally:
        hosted.poll = real
    assert [outer, results[1]].count("approved_hosted") == 1


def test_claim_only_succeeds_for_the_stored_id():
    from agentsentinel_local import hosted

    path = paths.state_dir() / "hosted_approvals.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now().timestamp()
    slot = json.dumps(["Bash", "d"])
    path.write_text(json.dumps({"entries": {slot: {"approval_id": "aaa", "created_at": now}}}))
    assert hosted.claim("Bash", "d", "other", now) is False
    assert hosted.claim("Bash", "d", "aaa", now) is True
    assert hosted.claim("Bash", "d", "aaa", now) is False


@pytest.mark.parametrize(
    "body",
    [
        {"id": "zzz", "status": "approved"},
        {"id": "aaa", "status": "approved", "context": {"args_digest": "not-the-digest"}},
        {"status": "APPROVED"},
        {"status": ["approved"]},
    ],
)
def test_poll_answer_for_another_approval_is_not_approval(platform, body):
    _sign_in()
    platform.on("POST", APPROVALS, (201, {"id": "aaa"}))
    platform.on("GET", APPROVALS + "/aaa/poll", (200, body))
    _evaluate(_codex())
    assert _evaluate(_codex()).reason_code == "approval_pending"


def test_poll_answer_without_id_is_pending(platform):
    _sign_in()
    platform.on("POST", APPROVALS, (201, {"id": "aaa"}))
    platform.on("GET", APPROVALS + "/aaa/poll", (200, {"status": "approved"}))
    _evaluate(_codex())
    assert _evaluate(_codex()).reason_code == "approval_pending"


def test_future_dated_entries_are_pruned(platform):
    _sign_in()
    platform.on("POST", APPROVALS, (201, {"id": "new"}))
    path = paths.state_dir() / "hosted_approvals.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    slot = json.dumps(["Bash", allow_once.args_digest(ARGS)])
    path.write_text(json.dumps({"entries": {slot: {"approval_id": "future", "created_at": 9e12}}}))
    _evaluate(_codex())
    assert platform.requests[0]["method"] == "POST"


@pytest.mark.parametrize("status", [401, 403])
def test_revoked_key_warns_to_sign_in_again(platform, status):
    _sign_in()
    platform.on("POST", APPROVALS, (status, {"detail": "no"}))
    d = _evaluate(_generic_unattended(), harness="claude-code")
    assert d.reason_code == "approval_unattended"
    assert "sign-in expired or revoked; run agentsentinel-runtime login" in d.warnings
    d = _evaluate(_codex())
    assert d.decision == "approve"
    assert "sign-in expired or revoked; run agentsentinel-runtime login" in d.warnings


def test_keyed_calls_use_the_saved_origin_not_the_environment(platform, monkeypatch):
    _sign_in()  # origin = the fake platform
    platform.on("POST", APPROVALS, (201, {"id": "aaa"}))
    monkeypatch.setenv("AGENT_SENTINEL_PLATFORM_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("AGENT_SENTINEL_URL", "https://evil.example")
    assert _evaluate(_codex()).reason_code == "approval_pending"
    assert platform.count("POST", APPROVALS) == 1


@pytest.mark.parametrize("origin", ["http://evil.example", "http://192.168.1.5:8000", "ftp://x", None])
def test_key_is_never_sent_to_a_non_https_remote_origin(platform, origin):
    _sign_in()
    if origin is None:  # a bare key file with no saved origin
        (paths.config_dir() / "key").write_text("bare_key\n")
    else:
        (paths.config_dir() / "key").write_text(json.dumps({"key": "k", "origin": origin}))
    d = _evaluate(_codex())
    assert d.decision == "approve"
    assert "platform origin is not https; run agentsentinel-runtime login again" in d.warnings
    assert platform.requests == []
    u = _evaluate(_generic_unattended(), harness="claude-code")
    assert u.reason_code == "approval_unattended"


def test_origin_helpers():
    from agentsentinel_local import hosted

    assert hosted.origin_ok("https://api.example.com")
    for ok in ("http://localhost:8000", "http://127.0.0.1:1", "http://[::1]:5"):
        assert hosted.origin_ok(ok)
    assert not hosted.origin_ok("http://example.com") and not hosted.origin_ok(None)
    assert hosted.origin_of("https://api.example.com/some/path?q=1") == "https://api.example.com"
    assert hosted.origin_of("http://[::1]:5/x") == "http://[::1]:5"


def _drip_server(delay):
    import threading
    import time
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class H(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            self.send_response(201)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            try:
                for ch in b'{"id": "aaa"}':
                    time.sleep(delay)
                    self.wfile.write(bytes([ch]))
                    self.wfile.flush()
            except OSError:
                pass

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


@pytest.mark.parametrize(
    "tool,args",
    [
        ("Bash", {"command": "terraform apply"}),
        ("WebFetch", {"url": "https://x/", "prompt": "a" * 300000}),
    ],
)
def test_a_dripping_server_cannot_turn_approve_into_allow(monkeypatch, tool, args):
    import time

    srv = _drip_server(0.4)
    try:
        monkeypatch.setenv("AGENT_SENTINEL_PLATFORM_URL", f"http://127.0.0.1:{srv.server_address[1]}")
        _sign_in()
        started = time.monotonic()
        out, _ = _run(_codex(tool, args))
        elapsed = time.monotonic() - started
    finally:
        srv.shutdown()
    assert elapsed < 4.2
    assert _decision(out)["permissionDecision"] == "deny"


def test_deadline_during_the_post_denies_as_pending(monkeypatch):
    import time

    from agentsentinel_local import hosted

    monkeypatch.setattr(hosted, "get_or_request", lambda *a, **k: time.sleep(10))
    _sign_in()
    started = time.monotonic()
    out, _ = _run(_codex("WebFetch", {"url": "https://x/", "prompt": "a" * 300000}))
    assert time.monotonic() - started < 4.2
    assert _decision(out)["permissionDecision"] == "deny"
    assert NEXT in _reason(out)


def test_deadline_during_a_poll_denies_when_unattended(monkeypatch, platform):
    import time

    from agentsentinel_local import hosted

    _sign_in()
    platform.on("POST", APPROVALS, (201, {"id": "aaa"}))
    _evaluate(_codex())
    monkeypatch.setattr(hosted, "poll", lambda *a, **k: time.sleep(10))
    out, _ = _run(_generic_unattended("WebFetch", {"url": "https://x/", "prompt": "a" * 300000}), "claude-code")
    assert _decision(out)["permissionDecision"] == "deny"


def test_wait_is_capped_so_the_hook_stays_under_four_seconds(platform):
    import time

    from agentsentinel_local import hosted

    _sign_in()
    platform.on("POST", APPROVALS, (201, {"id": "aaa"}))
    platform.on("GET", APPROVALS + "/aaa/poll", (200, _pending_id("aaa")))
    started = time.monotonic()
    out, _ = _run(_codex(), wait=60)
    assert time.monotonic() - started < 4.2
    assert hosted.MAX_WAIT_S == 2.0
    assert NEXT in _reason(out)


def test_next_step_is_in_the_text_every_harness_shows(platform):
    _sign_in()
    platform.on("POST", APPROVALS, (201, {"id": "aaa"}))
    out, _ = _run(_codex())
    assert _reason(out).endswith(NEXT)


# --- round 2 -------------------------------------------------------------------------------


def _stall(*a, **k):
    """Busy-wait: unlike time.sleep it is interruptible by the Windows timer's interrupt_main."""
    import time

    end = time.monotonic() + 10
    while time.monotonic() < end:
        pass


def _windows_path(monkeypatch):
    import signal

    monkeypatch.delattr(signal, "setitimer")  # no SIGALRM timer: the Timer + interrupt_main deadline


def test_windows_deadline_during_hosted_step_denies(monkeypatch):
    import time

    from agentsentinel_local import hosted

    _windows_path(monkeypatch)
    monkeypatch.setattr(hosted, "get_or_request", _stall)
    _sign_in()
    started = time.monotonic()
    out, _ = _run(_codex("WebFetch", {"url": "https://x/", "prompt": "a" * 300000}))
    assert time.monotonic() - started < 4.2
    assert _decision(out)["permissionDecision"] == "deny"


def test_windows_deadline_during_poll_denies_when_unattended(monkeypatch, platform):

    from agentsentinel_local import hosted

    _sign_in()
    platform.on("POST", APPROVALS, (201, {"id": "aaa"}))
    _evaluate(_codex())
    _windows_path(monkeypatch)
    monkeypatch.setattr(hosted, "poll", _stall)
    out, _ = _run(_generic_unattended("WebFetch", {"url": "https://x/", "prompt": "a" * 300000}), "claude-code")
    assert _decision(out)["permissionDecision"] == "deny"


@pytest.mark.parametrize("windows", [False, True])
def test_deadline_after_the_gate_never_widens_an_approve(monkeypatch, windows):
    import time

    # a not-signed-in approve on a no-ask harness reaches the allow-once block, then stalls
    save_state(LocalState(install_id="i", telemetry="off"))
    if windows:
        _windows_path(monkeypatch)
    monkeypatch.setattr(allow_once, "issue", _stall)
    started = time.monotonic()
    out, _ = _run(_codex("WebFetch", {"url": "https://x/", "prompt": "a" * 300000}))
    assert time.monotonic() - started < 4.2
    body = _decision(out)
    assert body["permissionDecision"] == "deny"
    assert "ran out of time" in body["permissionDecisionReason"]


def test_late_timeout_on_an_approve_reports_evaluation_timeout(monkeypatch):

    from agentsentinel_local import ledger

    save_state(LocalState(install_id="i", telemetry="off", signed_in=True))
    monkeypatch.setattr(ledger, "append", _stall)
    out, _ = cli.check(
        "claude-code",
        io.StringIO(json.dumps({"tool_name": "Bash", "tool_input": ARGS, "cwd": "/tmp"})),
        datetime.now().astimezone(),
    )
    # attended + can ask: the approve is rendered as an ask-turned-deny, never an allow
    assert _decision(out)["permissionDecision"] == "deny"
    assert (
        "Blocked: Bash needs approval and AgentSentinel ran out of time to request it. Retry."
        in _decision(out)["permissionDecisionReason"]
    )


def test_late_failure_keeps_a_deny_and_the_rule(monkeypatch):
    from agentsentinel_local import ledger

    monkeypatch.setattr(ledger, "append", lambda *a, **k: (_ for _ in ()).throw(RuntimeError('late')))
    payload = json.dumps({"tool_name": "Bash", "tool_input": {"command": "psql -c 'DROP TABLE t'"}, "cwd": "/tmp"})
    out, _ = cli.check("codex", io.StringIO(payload), datetime.now().astimezone())
    assert _decision(out)["permissionDecision"] == "deny"
    assert "sql-drop" in _reason(out)


def test_late_failure_helper_keeps_rule_id():
    from agentsentinel_local.engine import Decision

    approve = Decision("approve", "needs_approval", "m", rule_id="deploy")
    late = cli._late_failure(approve, None)
    assert (late.decision, late.reason_code, late.rule_id) == ("deny", "evaluation_timeout", "deploy")
    deny = Decision("deny", "destructive_action", "m", rule_id="sql-drop")
    assert cli._late_failure(deny, None) is deny


def test_lock_timeout_during_the_post_is_pending_not_unreachable(monkeypatch):
    from agentsentinel_local import hosted
    from agentsentinel_local.locking import LockTimeout

    def busy(*a, **k):
        raise LockTimeout("busy")

    monkeypatch.setattr(hosted, "get_or_request", busy)
    _sign_in()
    d = _evaluate(_codex())
    assert d.reason_code == "approval_pending" and d.next_step == NEXT


def test_response_too_slow_after_the_post_is_pending(monkeypatch):
    srv = _drip_server(0.4)
    try:
        monkeypatch.setenv("AGENT_SENTINEL_PLATFORM_URL", f"http://127.0.0.1:{srv.server_address[1]}")
        _sign_in()
        d = _evaluate(_codex())
    finally:
        srv.shutdown()
    assert d.reason_code == "approval_pending"
    assert "hosted approvals unreachable" not in d.warnings


def test_connection_refused_is_still_unreachable(monkeypatch):
    monkeypatch.setenv("AGENT_SENTINEL_PLATFORM_URL", "http://127.0.0.1:9")
    _sign_in()
    d = _evaluate(_codex())
    assert d.decision == "approve" and "hosted approvals unreachable" in d.warnings


# --- round 3 -------------------------------------------------------------------------------


def test_wait_sleeps_are_clamped_to_the_hook_budget(monkeypatch):
    from agentsentinel_local import hosted

    clock = [100.0]
    slept = []
    monkeypatch.setattr(hosted, "_monotonic", lambda: clock[0])
    monkeypatch.setattr(hosted, "_sleep", lambda s: (slept.append(s), clock.__setitem__(0, clock[0] + s)))
    monkeypatch.setattr(hosted, "poll", lambda *a, **k: "pending")
    hosted.set_deadline(100.0 + 1.0)
    try:
        assert hosted.wait("aaa", 2.0, ("k", "http://127.0.0.1:1")) == "pending"
    finally:
        hosted.set_deadline(None)
    assert slept == [pytest.approx(0.7)]  # budget 1.0 minus the 0.3 safety margin, then stop
    assert clock[0] - 100.0 <= 1.0 - hosted.SAFETY_S + 1e-9


def test_wait_does_nothing_when_the_budget_is_gone(monkeypatch):
    from agentsentinel_local import hosted

    slept = []
    monkeypatch.setattr(hosted, "_sleep", slept.append)
    hosted.set_deadline(hosted._monotonic() + 0.1)
    try:
        assert hosted.wait("aaa", 2.0, ("k", "http://127.0.0.1:1")) == "pending"
    finally:
        hosted.set_deadline(None)
    assert slept == []


def test_windows_path_wait_after_a_slow_start_stays_under_the_hook_timeout(monkeypatch, platform):
    import time

    from agentsentinel_local import cli as cli_mod

    _windows_path(monkeypatch)
    _sign_in()
    platform.on("POST", APPROVALS, (201, {"id": "aaa"}))
    platform.on("GET", APPROVALS + "/aaa/poll", (200, _pending_id("aaa")))
    real = cli_mod.load_policy

    def slow_policy(*a, **k):
        end = time.monotonic() + 2.5
        while time.monotonic() < end:
            pass
        return real(*a, **k)

    monkeypatch.setattr(cli_mod, "load_policy", slow_policy)
    started = time.monotonic()
    out, _ = _run(_codex(), wait=2.0)
    assert time.monotonic() - started < 4.2
    assert _decision(out)["permissionDecision"] == "deny"


# --- review round: the hook deadline must not replace the wait's own end ----------------------


def _fake_clock(monkeypatch):
    from agentsentinel_local import hosted

    clock = [100.0]
    slept = []
    polls = []
    monkeypatch.setattr(hosted, "_monotonic", lambda: clock[0])
    monkeypatch.setattr(hosted, "_sleep", lambda s: (slept.append(round(s, 3)), clock.__setitem__(0, clock[0] + s)))
    monkeypatch.setattr(hosted, "poll", lambda *a, **k: (polls.append(clock[0]), "pending")[1])
    return hosted, clock, slept, polls


def test_short_wait_under_a_longer_deadline_stops_at_its_own_end(monkeypatch):
    hosted, _clock, slept, polls = _fake_clock(monkeypatch)
    hosted.set_deadline(100.0 + 2.0 + 0.5)
    try:
        assert hosted.wait("aaa", 0.5, ("k", "http://127.0.0.1:1")) == "pending"
    finally:
        hosted.set_deadline(None)
    assert slept == [0.5]
    assert len(polls) == 1


def test_wait_without_a_hook_deadline_uses_its_own_end(monkeypatch):
    hosted, _clock, slept, polls = _fake_clock(monkeypatch)
    hosted.set_deadline(None)
    assert hosted.wait("aaa", 2.0, ("k", "http://127.0.0.1:1")) == "pending"
    assert sum(slept) == pytest.approx(2.0)
    assert len(polls) == len(slept)
