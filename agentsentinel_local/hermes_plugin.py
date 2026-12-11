"""Hermes Agent in-process hooks: ``pre_tool_call`` and ``post_api_request``.

Hermes imports the plugin into its own process and calls these from its own worker
threads, so nothing here sets an interval timer or starts a process: the hosted step is
budgeted with an explicit deadline and telemetry is sent on a daemon thread.

``pre_tool_call`` returns Hermes's directive: ``None`` (no opinion, Hermes's own approval
still applies), ``{"action": "block", "message": ...}`` or ``{"action": "approve",
"message": ..., "rule_key": ...}``, which hands the call to Hermes's native approval prompt
(denied or timed out there means blocked). Signed in, an ``approve`` goes to the hosted inbox
first and falls back to the native prompt only when the hosted inbox cannot be reached.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import replace
from datetime import datetime

from . import cli, harness, hosted, naming, requesters, spend, telemetry
from .engine import Decision, fail_decision

HARNESS = "hermes"
APPROVAL_WAIT = hosted.MAX_WAIT_S  # a signed-in approve waits this long for a phone/Slack answer


def _cwd() -> str | None:
    """Where Hermes runs terminal commands: ``TERMINAL_CWD`` when set, else this process's directory."""
    terminal = os.environ.get("TERMINAL_CWD")
    if terminal:
        return terminal
    try:
        return os.getcwd()
    except OSError:
        return None


def _hermes_attended() -> bool | None:
    """``False`` when Hermes would let an ``approve`` through without asking anyone.

    Hermes skips its own prompt under ``--yolo`` or ``/yolo``, with ``approvals.mode: off``, and
    in cron jobs, single-query runs (``-q``) and unattended platforms. Those are read from
    Hermes's approval gate. ``None`` when this Hermes has no such check: the call then goes to
    Hermes's prompt as before. A check that fails counts as unattended, so the call is blocked.
    """
    # Hermes's approval gate, importable only inside Hermes.
    try:
        from approval import gate
    except ImportError:
        return None
    bypass = getattr(gate, "is_approval_bypass_active", None)
    if not callable(bypass):
        return None
    try:
        mode = getattr(getattr(gate, "approval_context", None), "_get_approval_mode", None)
        yolo = getattr(gate, "_yolo_active", None)
        contexts = getattr(gate, "_unattended_contexts", None)
        if (
            bypass()
            or (callable(mode) and mode() == "off")
            or (callable(yolo) and yolo())
            or (callable(contexts) and contexts())
        ):
            return False
    except Exception:  # noqa: BLE001 - unknown means nobody is known to be asked: block
        return False
    return None


def _directive(io, decision: Decision, call) -> dict | None:
    out, _code = io.render(decision, call=call)
    return json.loads(out) if out else None


def _blocked(io, decision: Decision, call) -> dict:
    """A block directive for a decision that could not be rendered (never an allow)."""
    message = decision.message if decision.decision == "deny" else (
        f"Blocked: AgentSentinel could not ask for approval of {call.tool if call else 'this call'}. Retry."
    )
    try:
        out, _code = io.render_deny(message)
        return json.loads(out)
    except Exception:  # noqa: BLE001
        return {"action": "block", "message": message}


def pre_tool_call(tool_name: str = "", args=None, task_id: str = "", session_id: str = "", **_kwargs) -> dict | None:
    """Hermes ``pre_tool_call``. Never raises: every failure follows the fail rule (R37)."""
    io = harness.get(HARNESS)
    call = None
    box: dict = {}
    try:
        call = io.parse({"tool_name": tool_name, "args": args, "session_id": session_id or None, "task_id": task_id})
        if call.cwd is None:
            call = replace(call, cwd=_cwd())  # what Hermes's own shell hooks report as cwd
        decision = cli.evaluate(
            call,
            now=datetime.now().astimezone(),
            deadline=time.monotonic() + cli.DEADLINE_SECONDS + APPROVAL_WAIT,
            approval_wait=APPROVAL_WAIT,
            io=io,
            box=box,
            hosted_first=True,
            fire=telemetry.fire_inline,
            attended=_hermes_attended,
        )
    except Exception as exc:  # noqa: BLE001 - parse failures (evaluate itself never raises)
        reached = box.get("decision")
        decision = cli._late_failure(reached, call) if reached is not None else fail_decision(call, type(exc).__name__)
    # This process is the agent: `hermes agentsentinel logout|telemetry` started from one of
    # its tools has it as an ancestor and refuses (R61). Never raises.
    requesters.note(os.getpid())
    try:
        return _directive(io, decision, call)
    except Exception:  # noqa: BLE001 - a verdict that cannot be rendered is never widened
        return None if decision.decision == "allow" else _blocked(io, decision, call)


PROGRAM = "hermes agentsentinel"
CLI_COMMANDS = ("status", "login", "logout", "telemetry", "doctor")
_DOCTOR_NOTICE = (
    "AgentSentinel is loaded in Hermes. The full doctor is not part of the Hermes plugin.\n"
    "  hermes agentsentinel status   shows the rules, today's spend and the sign-in\n"
    "  hermes plugins list           shows whether the plugin is enabled\n"
)


def cli_setup(parser) -> None:
    """Hermes ``register_cli_command`` setup: ``hermes agentsentinel <command> [args]``."""
    import argparse

    parser.add_argument("agentsentinel_command", metavar="command", choices=CLI_COMMANDS)
    parser.add_argument("agentsentinel_args", metavar="args", nargs=argparse.REMAINDER)


def cli_handler(args) -> int:
    """Run the command in this process (no launcher, no new process)."""
    command = args.agentsentinel_command
    if command == "doctor":
        # The full doctor is left out of the Hermes copy: it carries the destructive sample
        # commands it tests the rules with, which a plugin scanner reads as dangerous.
        print(_DOCTOR_NOTICE, end="")
        return 0
    return cli.main([command, *args.agentsentinel_args], fire=telemetry.send_now)


def attach(ctx) -> None:
    """Name the Hermes command in every hint and add ``hermes agentsentinel`` where Hermes can."""
    naming.use(PROGRAM)
    register = getattr(ctx, "register_cli_command", None)
    if callable(register):
        register(
            name="agentsentinel",
            help="AgentSentinel: sign-in, status and telemetry",
            setup_fn=cli_setup,
            handler_fn=cli_handler,
            description="Commands: " + ", ".join(CLI_COMMANDS),
        )


def post_api_request(model=None, usage=None, **_kwargs) -> None:
    """Hermes ``post_api_request``: add the call's tokens to today's spend. Never raises."""
    try:
        event = harness.get(HARNESS).parse_usage({"model": model, "usage": usage})
        if event is not None:
            spend.record(
                event.model,
                event.input_tokens,
                event.output_tokens,
                None,
                datetime.now().astimezone(),
                harness=event.harness,
            )
    except Exception:  # noqa: BLE001, S110 - a usage hook must never affect the agent
        pass
