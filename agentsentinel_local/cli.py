"""Fast local subcommands: ``check`` (the pre-tool hook), ``usage``, ``init``, ``allow-once``, ``doctor --local``.

Stdlib only and never imports ``agent_sentinel``; a hook spawn must stay cheap.
"""
from __future__ import annotations

import json
import os
import signal
import sys
import time
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime
from typing import TextIO

from . import allow_once, engine, harness, ledger, naming, offers, paths, spend
from .call import ToolCall
from .engine import Decision, fail_decision
from .policy import PolicyError, load_policy
from .state import load_state, save_state

DEADLINE_SECONDS = 2.0
_OUTCOMES = {"allow": "allowed", "deny": "denied", "approve": "needs_approval"}
_PENDING_STEP = "Approve on your phone or Slack, then retry"
_MAX_CHECK_WAIT = 2.0  # deadline + wait stays within 4 s


class _Timeout(BaseException):
    """Internal deadline reached. A BaseException so no ``except OSError/Exception`` swallows it."""


@contextmanager
def _deadline(seconds: float):
    if hasattr(signal, "setitimer") and hasattr(signal, "SIGALRM"):
        def fire(signum, frame):
            raise _Timeout()

        try:
            old = signal.signal(signal.SIGALRM, fire)
        except ValueError:  # not the main thread: no deadline available
            yield
            return
        signal.setitimer(signal.ITIMER_REAL, seconds)
        try:
            yield
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old)
        return
    # Windows limit: interrupt_main cannot interrupt a blocking console/pipe read, so a stdin
    # that never closes can outlive the deadline there (POSIX uses SIGALRM, which does).
    import _thread
    import threading

    fired = []

    def trip():
        fired.append(True)
        _thread.interrupt_main()

    timer = threading.Timer(seconds, trip)
    timer.daemon = True
    timer.start()
    try:
        yield
    except KeyboardInterrupt:
        if fired:
            raise _Timeout() from None
        raise
    finally:
        timer.cancel()


def _telemetry_seam(state, call: ToolCall, decision: Decision) -> tuple:
    """(state with due pings marked, events to spawn once the state is saved). Never raises."""
    if state.telemetry != "on":
        return state, []
    try:
        from . import telemetry

        events = ("first_decision", "first_denial") if decision.decision == "deny" else ("first_decision",)
        return telemetry.plan(events, state)
    except Exception:  # noqa: BLE001 - telemetry never changes the decision
        return state, []


def _fire(events: list) -> None:
    if events:
        try:
            from . import telemetry

            telemetry.fire(events)
        except Exception:  # noqa: BLE001
            pass


def _error_text(exc: BaseException) -> str:
    if isinstance(exc, _Timeout):
        return "timed out"
    if isinstance(exc, (PolicyError, spend.SpendStateError)):
        return str(exc)
    return type(exc).__name__


def _warn(decision: Decision, text: str) -> Decision:
    return replace(decision, warnings=[*decision.warnings, text])


def _unresolved(call: ToolCall, decision: Decision, warning: str) -> tuple[Decision, bool]:
    """Hosted approval could not be used. Unattended: deny (an ``ask`` may be ignored there)."""
    decision = _warn(decision, warning)
    if call.attended is False:
        return replace(
            decision,
            decision="deny",
            reason_code="approval_unattended",
            message=f"Blocked: {call.tool} needs approval ({decision.rule_id}) but nobody is attending.",
            next_step=f"Check your AgentSentinel sign-in: {naming.command('login')}",
        ), True
    return decision, False


def _pending(call: ToolCall, decision: Decision) -> Decision:
    return replace(
        decision,
        decision="deny",
        reason_code="approval_pending",
        message=f"Approval requested in AgentSentinel for {call.tool} ({decision.rule_id}); waiting for a decision.",
        next_step=_PENDING_STEP,
    )


def _hosted_gate(
    call: ToolCall, decision: Decision, now: datetime, wait: float, end: float
) -> tuple[Decision, bool]:
    """Send an ``approve`` to the signed-in user's hosted inbox.

    Returns (decision, resolved). ``resolved`` False means hosted approval could not be used and
    the decision is the ``approve`` plus a warning (the caller applies the local fallbacks).
    Never raises, spends no more than the time left before ``end``, and the only path to
    ``allow`` is this process claiming an ``approved`` answer.
    """
    posting = False
    try:
        from . import hosted

        hosted.set_deadline(end)
        creds = hosted.read_credentials()
        if creds is None:
            return _unresolved(call, decision, f"signed in but the key file is missing; run {naming.command('login')}")
        if not hosted.origin_ok(creds[1]):
            return _unresolved(call, decision, f"platform origin is not https; run {naming.command('login')} again")
        digest = allow_once.args_digest(call.args)
        stamp = now.timestamp()
        known = hosted.pending_id(call.tool, digest, stamp)
        if known is not None:
            outcome = hosted.poll(known, creds, digest)
        else:
            posting = True
            known = hosted.get_or_request(call, decision, creds, digest, stamp)
            posting = False
            outcome = hosted.wait(known, wait, creds, digest) if wait > 0 else "pending"
        if outcome != "pending":
            if not hosted.claim(call.tool, digest, known, stamp) and outcome == "approved":
                outcome = "pending"  # another check already used this approval
    except (_Timeout, KeyboardInterrupt):  # KeyboardInterrupt: the Windows timer's interrupt_main
        if posting:  # the request may have gone out: do not fall back to a second prompt path
            return _pending(call, decision), True
        return _unresolved(call, decision, "hosted approvals unreachable")
    except Exception as exc:  # noqa: BLE001 - network, HTTP, lock or file trouble: never allow
        if posting and (getattr(exc, "sent", False) or type(exc).__name__ == "LockTimeout"):
            # the request may be in flight (or another check is making it): do not ask twice
            return _pending(call, decision), True
        if getattr(exc, "status", None) in (401, 403):
            return _unresolved(call, decision, f"sign-in expired or revoked; run {naming.command('login')}")
        return _unresolved(call, decision, "hosted approvals unreachable")
    if outcome == "approved":
        return replace(
            decision,
            decision="allow",
            reason_code="approved_hosted",
            message=f"Approved in AgentSentinel: {call.tool}.",
        ), True
    if outcome == "rejected":
        return replace(
            decision,
            decision="deny",
            reason_code="approval_rejected",
            message=f"Blocked: {call.tool} was not approved in AgentSentinel ({decision.rule_id}).",
        ), True
    return _pending(call, decision), True


def _evaluate(
    io, stdin: TextIO, now: datetime, cwd: str | None, box: dict, approval_wait: float = 0.0
) -> tuple[Decision, str | None]:
    call = io.parse(json.loads(stdin.read()))
    if cwd and call.cwd is None:
        call = replace(call, cwd=cwd)
    box["call"] = call
    decision = evaluate(call, now=now, deadline=box.get("end"), approval_wait=approval_wait, io=io, box=box)
    return decision, box.get("allow_once_id")


def evaluate(
    call: ToolCall,
    *,
    now: datetime | None = None,
    deadline: float | None = None,
    approval_wait: float = 0.0,
    io=None,
    box: dict | None = None,
    hosted_first: bool = False,
    fire=None,
    attended=None,
) -> Decision:
    """The verdict for one parsed call, shared by the ``check`` hook and in-process plugins.

    ``deadline`` is the ``time.monotonic()`` by which the hook must be done; the hosted step
    budgets its requests against it (no signal is used here). ``hosted_first`` sends an
    ``approve`` to the signed-in user's hosted inbox even where the harness can ask (an
    in-process plugin, where hosted approval is the signed-in path). ``fire`` replaces the
    telemetry sender (in-process plugins send on a thread instead of spawning). ``box``
    receives ``decision`` (the verdict reached so far) and ``allow_once_id``. ``attended`` is
    called only when the verdict is ``approve``; ``False`` means the harness would approve the
    call without asking anyone, so the call is decided as unattended.

    Never raises ``Exception``: a failure before a verdict is ``fail_decision``, a failure
    after one keeps or tightens it (R37). The ``check`` deadline (a ``BaseException``)
    propagates to ``check``, which applies the same rule.
    """
    box = {} if box is None else box
    box["call"] = call
    try:
        return _evaluate_call(call, now, deadline, approval_wait, io, box, hosted_first, fire, attended)
    except Exception as exc:  # noqa: BLE001
        reached = box.get("decision")
        return _late_failure(reached, call) if reached is not None else fail_decision(call, _error_text(exc))


def _evaluate_call(
    call: ToolCall, now, deadline, approval_wait: float, io, box: dict, hosted_first: bool, fire, attended=None
) -> Decision:
    if now is None:
        now = datetime.now().astimezone()
    if io is None:
        io = harness.get(call.harness)
    policy = load_policy(paths.policy_path())
    state = load_state()

    spent = 0.0
    if policy.spend_enabled:
        try:
            spent = spend.today(now)
        except spend.SpendStateError as exc:
            failed = fail_decision(call, "today's spend file is unreadable")
            return replace(failed, warnings=[*failed.warnings, str(exc)])
    decision = engine.decide(call, policy, spent_today=spent, now=now, signed_in=state.signed_in)
    box["decision"] = decision  # before the attended probe: if it raises, the approve still stands
    if decision.decision == "approve" and attended is not None and call.attended is not False and attended() is False:
        call = replace(call, attended=False)
        box["call"] = call
        decision = engine.decide(call, policy, spent_today=spent, now=now, signed_in=state.signed_in)
    box["decision"] = decision  # from here on a late failure may only keep or tighten this verdict

    resolved = False
    if decision.decision == "approve" and state.signed_in and (
        hosted_first or call.attended is False or not io.supports_ask(call)
    ):
        decision, resolved = _hosted_gate(
            call, decision, now, approval_wait, deadline or time.monotonic() + DEADLINE_SECONDS + approval_wait
        )
        box["decision"] = decision
    if decision.decision == "approve" and not resolved and not io.supports_ask(call):
        digest = allow_once.args_digest(call.args)
        if allow_once.consume(call.tool, digest, now):
            decision = replace(
                decision,
                decision="allow",
                reason_code="allowed_once",
                message=f"Allowed once by the user: {call.tool}.",
                rule_id=None,
            )
        else:
            box["allow_once_id"] = allow_once.issue(
                call.tool, digest, now, requester_pid=_requester_pid(os.getpid()), reason=decision.message
            )

    warnings = list(decision.warnings)
    if decision.next_step is not None:  # hosted approval already said what to do next
        step, new_state = decision.next_step, replace(state)
    else:
        step, new_state = offers.next_step(decision, call, state, now)
    decision = replace(decision, next_step=step)
    new_state, due = _telemetry_seam(new_state, call, decision)
    if new_state != state:
        try:
            save_state(new_state)
        except Exception:  # noqa: BLE001 - never changes the decision
            warnings.append("AgentSentinel could not save its state file.")
            due = []  # not recorded as sent: do not spawn, or every check would re-ping
    (fire or _fire)(due)

    try:
        ledger.append(
            {
                "action": call.tool,
                "inputs": {"tool": call.tool, "args_digest": ledger.args_digest(call.args)},
                "outcome": _OUTCOMES.get(decision.decision, decision.decision),
                "harness": call.harness,
                "session_id": call.session_id,
                "decision": decision.decision,
                "reason_code": decision.reason_code,
                "rule_id": decision.rule_id,
            }
        )
    except Exception:  # noqa: BLE001 - never changes the decision
        warnings.append("AgentSentinel could not write its ledger entry.")
    return replace(decision, warnings=warnings)


def _late_failure(reached: Decision, call: ToolCall | None) -> Decision:
    """A failure after ``decide`` produced a verdict never weakens it: approve becomes a deny."""
    if reached.decision != "approve":
        return reached
    name = call.tool if call is not None else "this call"
    return replace(
        reached,
        decision="deny",
        reason_code="evaluation_timeout",
        message=f"Blocked: {name} needs approval and AgentSentinel ran out of time to request it. Retry.",
        next_step=None,
    )


def check(
    harness_name: str, stdin: TextIO, now: datetime, cwd: str | None = None, approval_wait: float = 0.0
) -> tuple[str, int]:
    """Evaluate one hook payload and return the harness-rendered (stdout, exit code).

    Raises ``ValueError`` only for an unknown harness. Every other failure, including
    the 2.0 s deadline, becomes ``fail_decision``.
    """
    io = harness.get(harness_name)
    wait = min(max(approval_wait, 0.0), _MAX_CHECK_WAIT)
    box: dict = {"call": None, "end": time.monotonic() + DEADLINE_SECONDS + wait}
    allow_once_id = None
    try:
        with _deadline(DEADLINE_SECONDS + wait):  # a wait for a hosted approval extends the budget
            decision, allow_once_id = _evaluate(io, stdin, now, cwd, box, wait)
            return io.render(decision, allow_once_id=allow_once_id, call=box["call"])
    except (Exception, _Timeout) as exc:  # noqa: BLE001
        reached = box.get("decision")
        decision = _late_failure(reached, box["call"]) if reached is not None else fail_decision(
            box["call"], _error_text(exc)
        )
    return io.render(decision, call=box["call"])


def usage(harness_name: str, stdin: TextIO, now: datetime) -> int:
    """Record token spend from a usage hook. Never prints, never fails."""
    try:
        with _deadline(DEADLINE_SECONDS):
            event = harness.get(harness_name).parse_usage(json.loads(stdin.read()))
            if event is not None:
                spend.record(
                    event.model, event.input_tokens, event.output_tokens, None, now, harness=event.harness
                )
    except (Exception, _Timeout):  # noqa: BLE001 - a usage hook must never block the agent
        pass
    return 0


def _is_interactive() -> bool:
    return bool(sys.stdin and sys.stdout and sys.stdin.isatty() and sys.stdout.isatty())


def _open_tty():
    """Open the controlling terminal for the prompt, so an agent cannot answer through stdin."""
    device = "CON" if os.name == "nt" else "/dev/tty"
    return open(device, encoding="utf-8"), open(device, "w", encoding="utf-8")  # noqa: SIM115


_SHELLS = frozenset(
    {"sh", "bash", "zsh", "dash", "fish", "ksh", "tcsh", "csh", "cmd", "cmd.exe", "powershell", "pwsh"}
)
# Transient processes between a hook's Python and the harness: shells, and the plugin launcher
# itself (a shebang script shows as ``agentsentinel``, a new pid on every call).
_PASS_THROUGH = _SHELLS | {"agentsentinel"}


def _proc_info(pid: int):
    """(parent pid, command name) of ``pid``, or None when it cannot be read (or on Windows)."""
    if os.name == "nt":
        return None
    try:
        if os.path.exists("/proc/self/stat"):  # procfs present: read the stat file directly
            with open(f"/proc/{pid}/stat", encoding="utf-8") as fh:
                data = fh.read()
            comm = data[data.index("(") + 1:data.rindex(")")]
            return int(data[data.rindex(")") + 2:].split()[1]), comm
        import subprocess

        res = subprocess.run(["ps", "-o", "ppid=,comm=", "-p", str(pid)], capture_output=True, text=True, timeout=1)
        ppid, _, comm = res.stdout.strip().partition(" ")
        return int(ppid), os.path.basename(comm.strip())
    except Exception:  # noqa: BLE001 - unreadable: callers fall back
        return None


def _requester_pid(pid: int) -> int:
    """Nearest ancestor of ``pid`` that is not a shell (the harness, not a transient ``sh -c``)."""
    cur = pid
    for _ in range(64):
        info = _proc_info(cur)
        if info is None:
            break
        parent, _comm = info
        if parent <= 1:
            break
        pinfo = _proc_info(parent)
        if pinfo is None:
            break
        if os.path.basename(pinfo[1].lstrip("-")).lower() not in _PASS_THROUGH:
            return parent
        cur = parent
    return os.getppid()


def _ancestors(pid: int):
    """Set of ancestor pids of ``pid`` (POSIX), or None when the chain cannot be read.

    Known limit: a process that daemonizes (``setsid -f``) is reparented and escapes this.
    """
    if os.name == "nt":
        return None
    chain: set = set()
    cur = pid
    for _ in range(64):
        info = _proc_info(cur)
        if info is None:
            return None
        parent = info[0]
        chain.add(parent)
        if parent <= 1:
            break
        cur = parent
    return chain


def _owner_at_terminal(what: str) -> bool:
    """``what`` changes AgentSentinel itself: only a person at an interactive terminal, and
    not from under an agent process that had a call checked (the allow-once ancestry rule,
    R28/R61). An unreadable process chain (Windows, no ps) leaves the terminal check alone.
    Best effort against an agent running it by mistake, not a boundary."""
    if _is_interactive():
        from . import requesters

        chain = _ancestors(os.getpid())
        if chain is None or not (chain & requesters.recent()):
            return True
    print(f"{what} must be run by you in an interactive terminal.", file=sys.stderr)
    return False


def _allow_once(token_id: str) -> int:
    if not _is_interactive():
        print("allow-once must be run by you in an interactive terminal.", file=sys.stderr)
        return 2
    now = datetime.now().astimezone()
    missing = f"No pending approval with id {token_id} (it may have expired)."
    tool = allow_once.pending_tool(token_id, now)
    if tool is None:
        print(missing, file=sys.stderr)
        return 1
    requester = allow_once.requester_pid(token_id, now)
    if requester is not None:
        chain = _ancestors(os.getpid())
        if chain is not None and requester in chain:
            print("allow-once must be run by you in an interactive terminal.", file=sys.stderr)
            return 2
    reader, writer = _open_tty()
    try:
        reason = allow_once.reason(token_id, now)
        tool = allow_once.sanitize(tool)
        if reason:
            reason = allow_once.sanitize(reason)
            writer.write(f"{reason}\nAllow this once in the next 10 minutes? [y/N] ")
        else:
            writer.write(f"Allow {tool} once in the next 10 minutes? [y/N] ")
        writer.flush()
        answer = reader.readline().strip().lower()
    finally:
        reader.close()
        writer.close()
    if answer not in ("y", "yes"):
        print("Not approved.", file=sys.stderr)
        return 1
    if allow_once.approve(token_id, datetime.now().astimezone()) is None:
        print(missing, file=sys.stderr)
        return 1
    print("Approved. Retry the action in your agent.")
    return 0


def _flags(argv: list, names: tuple) -> dict | None:
    """Parse ``--name value`` pairs; None on anything unrecognised."""
    out: dict = {}
    i = 0
    while i < len(argv):
        tok = argv[i]
        name, eq, value = tok.partition("=")
        if name not in names:
            return None
        if not eq:
            i += 1
            if i >= len(argv):
                return None
            value = argv[i]
        out[name] = value
        i += 1
    return out


def _init(argv: list) -> int:
    import argparse

    from . import init_cmd

    parser = argparse.ArgumentParser(prog=naming.command("init"))
    parser.add_argument("--preset", default="coding-agent")
    parser.add_argument("--daily-cap", type=float, default=10.0)
    parser.add_argument("--telemetry", choices=("yes", "no"))
    parser.add_argument("--marketplace")
    parser.add_argument("--harness")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    return init_cmd.init_command(
        args.preset,
        args.daily_cap,
        args.telemetry,
        args.marketplace,
        args.harness,
        args.force,
        bool(sys.stdin and sys.stdin.isatty()),
    )


def _hook(cmd: str, argv: list) -> int:
    if cmd == "usage":  # a usage hook never blocks, prints or fails, whatever it is given
        flags = _flags(argv, ("--harness",)) or {}
        return usage(flags.get("--harness", ""), sys.stdin, datetime.now().astimezone())
    flags = _flags(argv, ("--harness", "--cwd", "--approval-wait") if cmd == "check" else ("--harness",))
    wait = 0.0
    if flags is not None and "--approval-wait" in flags:
        try:
            wait = float(flags["--approval-wait"])
        except ValueError:
            flags = None
        else:
            if not 0 <= wait < float("inf"):
                flags = None
    if flags is None or "--harness" not in flags:
        extra = " [--cwd PATH] [--approval-wait SECONDS]" if cmd == "check" else ""
        print(f"usage: {naming.command(cmd)} --harness NAME{extra}", file=sys.stderr)
        return 2
    name = flags["--harness"]
    try:
        harness.get(name)
    except ValueError as exc:
        print(f"{naming.program()}: {exc}", file=sys.stderr)
        return 2
    now = datetime.now().astimezone()
    out, code = check(name, sys.stdin, now, flags.get("--cwd"), wait)
    if out:
        sys.stdout.write(out + "\n")
        sys.stdout.flush()
    try:  # after the answer: nothing here may fail the hook or print a second answer
        from . import requesters

        requesters.note_hook_requester(_requester_pid)
    except Exception:  # noqa: BLE001
        pass
    return code


def _receipt_offer() -> str:
    return f"Want receipts anyone can verify? Signed receipts come with an account: {naming.command('login')}"


_CSV_COLUMNS = ("ts", "harness", "tool", "decision", "reason_code", "rule_id", "args_digest")


def _cell(value) -> str:
    text = "" if value is None else str(value)
    return "'" + text if text[:1] in ("=", "+", "-", "@", "\t", "\r") else text  # spreadsheet formulas


def _csv_row(entry: dict) -> list:
    inputs = entry.get("inputs") if isinstance(entry.get("inputs"), dict) else {}
    return [
        _cell(entry.get("timestamp")),
        _cell(entry.get("harness")),
        _cell(inputs.get("tool", entry.get("action"))),
        _cell(entry.get("decision")),
        _cell(entry.get("reason_code")),
        _cell(entry.get("rule_id")),
        _cell(inputs.get("args_digest")),
    ]


def _write_export(fh, entries, fmt: str) -> None:
    if fmt == "csv":
        import csv

        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(_CSV_COLUMNS)
        for entry in entries:
            writer.writerow(_csv_row(entry))
    else:
        for entry in entries:
            fh.write(json.dumps(entry) + "\n")


def _ledger(argv: list) -> int:
    usage_line = f"usage: {naming.command('ledger export')} [--since YYYY-MM-DD] [--format jsonl|csv] [--out PATH]"
    flags = _flags(argv[1:], ("--since", "--format", "--out")) if argv[:1] == ["export"] else None
    if flags is None:
        print(usage_line, file=sys.stderr)
        return 2
    fmt = flags.get("--format", "jsonl")
    since = None
    if fmt not in ("jsonl", "csv"):
        print(usage_line, file=sys.stderr)
        return 2
    if "--since" in flags:
        try:
            since = datetime.strptime(flags["--since"], "%Y-%m-%d")  # naive: local midnight
        except ValueError:
            print("--since must be a date like 2026-12-01", file=sys.stderr)
            return 2
    entries = ledger.iter_entries(since)
    try:
        if "--out" in flags:
            with open(flags["--out"], "w", encoding="utf-8", newline="") as fh:
                _write_export(fh, entries, fmt)
        else:
            _write_export(sys.stdout, entries, fmt)
            sys.stdout.flush()
    except OSError as exc:
        print(f"{naming.program()}: could not write the export: {exc}", file=sys.stderr)
        return 1
    print(_receipt_offer(), file=sys.stderr)
    return 0


def _telemetry(argv: list, fire=None) -> int:
    if len(argv) != 1 or argv[0] not in ("on", "off", "status"):
        print(f"usage: {naming.command('telemetry')} on|off|status", file=sys.stderr)
        return 2
    state = load_state()
    if argv[0] == "status":
        print({"unasked": "not asked"}.get(state.telemetry, state.telemetry))
        return 0
    if not _owner_at_terminal(f"telemetry {argv[0]}"):
        return 1
    if argv[0] == "off":
        save_state(replace(state, telemetry="off"))
        print("Anonymous install counts are off.")
        return 0
    from . import telemetry

    state, due = telemetry.plan(("install",), replace(state, telemetry="on"))
    save_state(state)
    (fire or telemetry.fire)(due)
    print("Anonymous install counts are on.")
    return 0


def _count(policy) -> tuple:
    deny = len(policy.deny_builtin) + len(policy.deny_tools) + len(policy.deny_patterns)
    approve = len(policy.approve_builtin) + len(policy.approve_tools)
    return deny, approve, len(policy.warn_builtin)


def _status_policy(path) -> tuple:
    """(policy or None, the ``Policy:`` line)."""
    try:
        policy = load_policy(path)
    except PolicyError as exc:
        message = str(exc)
        prefix = f"{path}: "
        if message.startswith(prefix):
            message = message[len(prefix):]
        return None, f"Policy: {path} (invalid: {message})"
    if not os.path.exists(path):
        return policy, f"Policy: {path} (missing \u2014 using {policy.preset} defaults)"
    return policy, f"Policy: {path}"


def _status(argv: list) -> int:
    flags = _flags([a for a in argv if a != "--first-run"], ("--harness",))
    if flags is None:
        print(f"usage: {naming.command('status')} [--first-run] [--harness NAME]", file=sys.stderr)
        return 2
    if "--first-run" in argv:
        name = flags.get("--harness")
        if name is not None and name not in harness.names():
            print(f"unknown harness {name!r}; expected one of {', '.join(harness.names())}", file=sys.stderr)
            return 2
        return _first_run(name)
    state = load_state()
    path = paths.policy_path()
    policy, line = _status_policy(path)
    print(line)
    if policy is None:
        print(f"Account: {_account(state)}")
        print(f"Telemetry: {_telemetry_word(state)}")
        return 0
    print(f"Preset: {policy.preset}")
    deny, approve, warn = _count(policy)
    rules = f"Rules: {deny} deny, {approve} approve, {warn} warn"
    from .detectors import BUILTIN_IDS

    enabled = set(policy.deny_builtin) | set(policy.approve_builtin) | set(policy.warn_builtin)
    off = sorted(BUILTIN_IDS - enabled - {"self-tamper", "secret-read"})  # always on
    if off:
        rules += f". Disabled: {', '.join(off)}"
    print(rules)
    harness_name = flags.get("--harness") or state.harness
    supported = True
    if harness_name:
        try:
            supported = harness.get(harness_name).usage_supported
        except ValueError:
            pass
    if not policy.spend_enabled:
        print("Spend cap: off (turned off in policy)")
    elif not supported:
        print(f"Spend cap: off ({harness_name} does not report token usage to plugins)")
    else:
        try:
            spent = spend.today(datetime.now().astimezone())
            print(f"Spend today: US${spent:.2f} of US${policy.daily_cap_usd:.2f}")
        except spend.SpendStateError as exc:
            print(f"Spend today: unreadable \u2014 delete {exc.path} to reset today's spend")
        except (OSError, ValueError):
            print("Spend today: unreadable")
    print(f"Account: {_account(state)}")
    print(f"Telemetry: {_telemetry_word(state)}")
    return 0


def _account(state) -> str:
    return f"signed in ({state.org_name})" if state.signed_in and state.org_name else (
        "signed in" if state.signed_in else "not signed in"
    )


def _telemetry_word(state) -> str:
    return "not asked" if state.telemetry == "unasked" else state.telemetry


# Harnesses whose session-start hook shows a top-level JSON ``systemMessage`` to the user
# (plain stdout there only reaches the model). Elsewhere the line stays plain text.
_SYSTEM_MESSAGE_HARNESSES = frozenset({"claude-code", "codex", "grok-build"})


def _first_run(harness_name: str | None = None) -> int:
    """One line for a plugin's session-start hook, once. Never raises."""
    try:
        state = load_state()
        if state.telemetry != "unasked":
            return 0
        try:
            preset = load_policy(paths.policy_path()).preset
        except PolicyError:
            preset = "coding-agent"
        save_state(replace(state, telemetry="off"))  # only tell the user once it is recorded
        line = (
            f"AgentSentinel is on ({preset} rules). Anonymous install counts are off; "
            f"to help, run: {naming.command('telemetry on')}"
        )
        print(json.dumps({"systemMessage": line}) if harness_name in _SYSTEM_MESSAGE_HARNESSES else line)
    except Exception:  # noqa: BLE001 - a session-start hook must never fail
        pass
    return 0


def _harness_named(argv: list) -> str:
    """The harness this command runs for: its ``--harness`` value, else ``AGENTSENTINEL_HARNESS``."""
    for i, tok in enumerate(argv):
        if tok == "--harness" and i + 1 < len(argv):
            return argv[i + 1]
        if tok.startswith("--harness="):
            return tok[len("--harness="):]
    return os.environ.get("AGENTSENTINEL_HARNESS", "")


def _harness_program(argv: list) -> str | None:
    """The harness's own command when it offers one (``openclaw agentsentinel``), else None."""
    name = _harness_named(argv).strip()
    if not name:
        return None
    try:
        program = getattr(harness.get(name), "program", None)
    except ValueError:
        return None
    return program if isinstance(program, str) and program else None


def main(argv: list, fire=None) -> int:
    """Run one command. ``fire`` replaces the telemetry sender (in-process plugins)."""
    program = _harness_program(list(argv[1:]))
    if program is None:
        return _main(argv, fire)
    previous = naming.use(program)  # hints in this command name the harness's command
    try:
        return _main(argv, fire)
    finally:
        naming.use(previous)


def _main(argv: list, fire=None) -> int:
    cmd, rest = argv[0], list(argv[1:])
    if cmd in ("check", "usage"):
        return _hook(cmd, rest)
    if cmd == "init":
        return _init(rest)
    if cmd == "ledger":
        return _ledger(rest)
    if cmd == "telemetry":
        return _telemetry(rest, fire)
    if cmd == "status":
        return _status(rest)
    if cmd == "allow-once":
        if len(rest) != 1:
            print(f"usage: {naming.command('allow-once')} ID", file=sys.stderr)
            return 2
        return _allow_once(rest[0])
    if cmd == "doctor":
        from . import doctor_local

        return doctor_local.main([a for a in rest if a != "--local"])
    if cmd == "login":
        if rest not in ([], ["--no-browser"]):
            print(f"usage: {naming.command('login')} [--no-browser]", file=sys.stderr)
            return 2
        from . import hosted

        return hosted.login(open_browser=not rest)
    if cmd == "logout":
        if rest:
            print(f"usage: {naming.command('logout')}", file=sys.stderr)
            return 2
        if not _owner_at_terminal("logout"):
            return 1
        from . import hosted

        return hosted.logout()
    print(f"{naming.program()}: unknown command {cmd!r}", file=sys.stderr)
    return 2
