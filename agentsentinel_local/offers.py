"""One-line upgrade offers shown with a decision (the sign-up path)."""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime

from . import naming, paths, spend
from .call import ToolCall
from .engine import Decision
from .state import LocalState


def next_step(
    decision: Decision, call: ToolCall, state: LocalState, now: datetime
) -> tuple[str | None, LocalState]:
    """Return (offer or None, updated state copy). At most one offer per decision."""
    today = now.astimezone().date().isoformat()
    if decision.reason_code == "approval_unattended":
        return f"Approve from your phone or Slack instead: run `{naming.command('login')}`", replace(state)
    if decision.decision == "deny" and state.last_denial_nudge != today:
        text = f"See why and adjust limits: {paths.console_url()}/policies"
        return text, replace(state, last_denial_nudge=today)
    if not state.signed_in and state.last_shared_budget_nudge != today:
        try:
            many = len(spend.harnesses_today(now)) >= 2
        except (OSError, ValueError):
            many = False
        if many:
            return (
                f"Share one budget across your agents: run `{naming.command('login')}`",
                replace(state, last_shared_budget_nudge=today),
            )
    return None, replace(state)
