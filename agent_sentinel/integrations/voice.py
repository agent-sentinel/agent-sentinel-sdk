"""
Shared behaviour for the voice-agent adapters (LiveKit Agents, Pipecat).

A voice agent must answer at once, so these adapters run their tools with
``wait_for_approval=False``: a call that needs human approval creates the
request and returns immediately instead of polling for up to the approval
timeout. What the agent then speaks depends on the kind of block:

- approval requested and not yet decided (``ApprovalPendingError``) returns
  ``HOLD_MESSAGE``, a sentence the agent can say while a colleague decides;
- every other block returns the remediation text, so the model can explain or
  choose another route. That includes approval timeouts, expiries, rejections,
  redeem failures, approval misconfiguration and plain denials.

The decision is made on the exception type, never on message text.

``HOLD_MESSAGE`` must match the platform's spoken hold text word for word.
"""
from __future__ import annotations

from .tool_executor import ToolResult

HOLD_MESSAGE = "I need to confirm that with a colleague. I'll get back to you shortly."


def is_held(result: ToolResult) -> bool:
    """True only when approval was requested and is still pending."""
    return result.approval_pending


def spoken_result(result: ToolResult) -> str:
    """What the voice agent receives for a blocked call."""
    return HOLD_MESSAGE if is_held(result) else result.model_text()
