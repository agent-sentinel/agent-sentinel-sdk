"""The ``init`` command: write the policy preset and machine state."""
from __future__ import annotations

import math
import sys

from . import paths, presets
from .policy import parse_policy
from .state import atomic_write, load_state, save_state

TELEMETRY_PROMPT = (
    "Send anonymous install counts (marketplace, agent, plugin version; "
    "never tool names, arguments or paths)? [y/N] "
)


def init_command(
    preset: str,
    daily_cap: float,
    telemetry: str | None,
    marketplace: str | None,
    harness: str | None,
    force: bool,
    stdin_isatty: bool,
) -> int:
    """Exit codes: 0 ok, 1 refused overwrite, 2 bad arguments."""
    if preset not in presets.NAMES:
        print(f"unknown preset {preset!r}; choose one of {', '.join(presets.NAMES)}", file=sys.stderr)
        return 2
    if (
        isinstance(daily_cap, bool)
        or not isinstance(daily_cap, (int, float))
        or not math.isfinite(daily_cap)
        or daily_cap < 0
    ):
        print("--daily-cap must be a non-negative number", file=sys.stderr)
        return 2
    if telemetry is not None and telemetry not in ("yes", "no"):
        print("--telemetry must be yes or no", file=sys.stderr)
        return 2

    target = paths.policy_path()
    if target.exists() and not force:
        print(f"{target} exists; use --force to replace it", file=sys.stderr)
        return 1

    text = presets.render(preset, daily_cap_usd=float(daily_cap))
    parse_policy(text)  # never write a preset we could not load back
    atomic_write(target, text)

    state = load_state()
    if marketplace is not None:
        state.marketplace = marketplace
    if harness is not None:
        state.harness = harness
    if telemetry is not None:
        state.telemetry = "on" if telemetry == "yes" else "off"
    elif state.telemetry == "unasked" and stdin_isatty:
        try:
            answer = input(TELEMETRY_PROMPT)
        except EOFError:
            answer = ""
        state.telemetry = "on" if answer.strip().lower() in ("y", "yes") else "off"
    due: list = []
    if state.telemetry == "on":
        from . import telemetry as ping

        state, due = ping.plan(("install",), state)
    save_state(state)
    if due:
        ping.fire(due)

    print(target)
    print(
        f"{preset}: daily model-spend cap US${daily_cap:g}, US$50 per-action ceiling on "
        "known payment tools, destructive actions denied, deploys and payments need approval."
    )
    return 0
