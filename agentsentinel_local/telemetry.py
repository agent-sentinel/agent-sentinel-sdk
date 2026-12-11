"""Opt-in install counts: three one-shot pings and nothing else.

Only ``install``, ``first_decision`` and ``first_denial`` are ever sent, carrying
``marketplace``, ``harness``, ``plugin_version`` and ``install_id``. Never a tool
name, an argument or a path. ``urllib`` and ``subprocess`` are imported only when a
ping is actually due, so ``check`` stays fast and never touches the network itself.
"""
from __future__ import annotations

import os
import re
import sys
from dataclasses import replace

from . import __version__, paths
from .state import LocalState, load_state

EVENTS = ("install", "first_decision", "first_denial")
_LABEL = re.compile(r"[A-Za-z0-9._-]{1,32}")
_TIMEOUT_SECONDS = 3
_INLINE_TIMEOUT_SECONDS = 2  # in-process plugins: the sender thread gives up sooner


def _spawn(event: str) -> None:
    """Start the detached sender. Works with ``-S`` and an inserted (not installed) package dir."""
    import subprocess

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    code = (
        f"import sys; sys.path.insert(0, {root!r}); "
        "from agentsentinel_local.telemetry import main; "
        f"sys.exit(main(['send', {event!r}]))"
    )
    kwargs: dict = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
    }
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True
    subprocess.Popen([sys.executable, "-I", "-S", "-c", code], **kwargs)  # noqa: S603


def plan(events: tuple, state: LocalState) -> tuple:
    """(state with the due events marked pinged, the due events). Spawns nothing."""
    if state.telemetry != "on":
        return state, []
    due: list = []
    for event in events:
        if event in EVENTS and event not in state.pinged and event not in due:
            due.append(event)
    if not due:
        return state, []
    return replace(state, pinged=[*state.pinged, *due]), due


def fire(due: list) -> None:
    """Spawn the sender for each event. Call only after the pinged state was saved; never raises."""
    for event in due:
        try:
            _spawn(event)
        except Exception:  # noqa: BLE001 - telemetry must never affect the agent
            pass


def fire_inline(due: list) -> None:
    """In-process plugins (R52): send each event on a daemon thread instead of spawning a process.

    Same events, payload and labels as the spawned sender; the hook never waits for it. Call only
    after the pinged state was saved; never raises.
    """
    if not due:
        return
    try:
        import threading

        thread = threading.Thread(
            target=_send_quietly, args=(list(due),), name="agentsentinel-telemetry", daemon=True
        )
        thread.start()
    except Exception:  # noqa: BLE001, S110 - telemetry must never affect the agent
        pass


def send_now(due: list) -> None:
    """Send each event on this thread with the short timeout: for an in-process CLI command,
    which exits as soon as it returns (a daemon thread would be cut off). Never raises."""
    _send_quietly(list(due))


def _send_quietly(due: list) -> None:
    for event in due:
        try:
            send(event, timeout=_INLINE_TIMEOUT_SECONDS)
        except BaseException:  # noqa: BLE001, S110 - a thread with nothing to report to
            pass


def maybe_ping(event: str, state: LocalState) -> LocalState:
    """Plan and immediately fire one event (callers that need save-then-spawn use plan/fire)."""
    new, due = plan((event,), state)
    fire(due)
    return new


def _label(value):
    return value if isinstance(value, str) and _LABEL.fullmatch(value) else None


def send(event: str, timeout: float = _TIMEOUT_SECONDS) -> None:
    """POST one ping. Re-reads state for the identifiers; ignores every error."""
    if event not in EVENTS:
        return
    state = load_state()
    if state.telemetry != "on":
        return
    import json
    import urllib.request

    payload = {
        "event": event,
        "install_id": state.install_id,
        "marketplace": _label(state.marketplace),
        "harness": _label(state.harness),
        "plugin_version": __version__,
    }
    req = urllib.request.Request(
        paths.platform_url() + "/api/v1/plugin-telemetry",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        resp.read()


def main(argv: list) -> int:
    """Sender entry point (``send EVENT``). Always exits 0."""
    try:
        if len(argv) == 2 and argv[0] == "send":
            send(argv[1])
    except BaseException:  # noqa: BLE001
        pass
    return 0
