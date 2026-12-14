"""
Shared contract for AgentSentinel framework adapters.

Every adapter, however its framework shapes tool calls, has to give the same
four guarantees. ``AdapterContract`` states them once; ``test_adapter_contract``
subclasses it with one ``AdapterHarness`` per adapter.

A harness knows how to (a) build the adapter around plain Python tool
functions under a local policy and (b) drive one tool call through the
framework-shaped entry point, then report what happened in framework-neutral
terms (``InvokeResult``).

Normalisation rules every harness follows:

- ``ran``: the tool body executed (observed through the tool's own call log).
- ``blocked``: AgentSentinel stopped the call. It is reported whether the
  adapter returned a remediation message to the model or the framework turned
  a raised policy error into one.
- ``remediation``: the text the model sees when blocked, else ``None``.
- A tool body that raises an ordinary exception is not a policy decision: the
  harness returns it as ``result`` with ``ran=True, blocked=False``.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from agent_sentinel.policy import PolicyEngine

# Tool names used by the contract. Each harness's policy config denies
# ``wire_money``, holds ``send_email`` for approval and leaves the rest alone.
ALLOWED = "lookup_order"
DENIED = "wire_money"
APPROVAL = "send_email"
FAILING = "explode"

POLICY_CONFIG: dict[str, Any] = {
    "denied_actions": [DENIED],
    "approval_actions": [APPROVAL],
}


@dataclass
class InvokeResult:
    ran: bool
    blocked: bool
    remediation: str | None
    result: Any


class AdapterHarness(Protocol):
    name: str

    def build(self, tools: dict[str, Callable], policy_config: dict) -> Any:
        """Wrap ``tools`` in the adapter under ``policy_config``."""

    def invoke(self, built: Any, tool_name: str, kwargs: dict) -> InvokeResult:
        """Run one tool call through the adapter's framework entry point."""


def apply_policy(policy_config: dict) -> None:
    """Install a local (no network) policy: deny list plus approval holds.

    Approval has no ``PolicyEngine.configure`` argument because it normally
    arrives in a platform policy; the contract sets the same config fields.
    With no ApprovalClient configured, an action that needs approval holds.
    """
    PolicyEngine.configure(
        denied_actions=policy_config.get("denied_actions"),
        strict_mode=True,
    )
    approval_actions = policy_config.get("approval_actions")
    if approval_actions:
        config = PolicyEngine.get_config()
        config.require_approval = True
        config.approval_actions = list(approval_actions)


class _Tools:
    """Plain tool functions that log every body execution."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def as_dict(self) -> dict[str, Callable]:
        calls = self.calls

        def lookup_order(order_id: str) -> str:
            """Look up an order."""
            calls.append(ALLOWED)
            return f"order {order_id} found"

        def wire_money(amount: str) -> str:
            """Wire money out."""
            calls.append(DENIED)
            return f"wired {amount}"

        def send_email(to: str) -> str:
            """Send an email."""
            calls.append(APPROVAL)
            return f"emailed {to}"

        def explode(reason: str) -> str:
            """Always fails."""
            calls.append(FAILING)
            raise RuntimeError(f"tool failed: {reason}")

        return {
            ALLOWED: lookup_order,
            DENIED: wire_money,
            APPROVAL: send_email,
            FAILING: explode,
        }


ARGS: dict[str, dict] = {
    ALLOWED: {"order_id": "A-1"},
    DENIED: {"amount": "9000"},
    APPROVAL: {"to": "ceo@example.com"},
    FAILING: {"reason": "boom"},
}


class AdapterContract:
    """Contract tests. Subclass and provide a ``harness`` fixture."""

    def _run(self, harness: AdapterHarness, tool_name: str):
        tools = _Tools()
        built = harness.build(tools.as_dict(), POLICY_CONFIG)
        outcome = harness.invoke(built, tool_name, ARGS[tool_name])
        return tools, outcome

    def test_allowed_tool_runs(self, harness: AdapterHarness):
        tools, outcome = self._run(harness, ALLOWED)
        assert outcome.ran is True
        assert outcome.blocked is False
        assert outcome.remediation is None
        assert tools.calls == [ALLOWED]
        assert "A-1" in str(outcome.result)

    def test_denied_tool_does_not_run_and_returns_remediation(
        self, harness: AdapterHarness
    ):
        tools, outcome = self._run(harness, DENIED)
        assert tools.calls == []
        assert outcome.ran is False
        assert outcome.blocked is True
        assert isinstance(outcome.remediation, str) and outcome.remediation.strip()
        assert DENIED in outcome.remediation

    def test_approval_tool_holds_without_running(self, harness: AdapterHarness):
        tools, outcome = self._run(harness, APPROVAL)
        assert tools.calls == []
        assert outcome.ran is False
        assert outcome.blocked is True
        assert isinstance(outcome.remediation, str) and outcome.remediation.strip()
        assert APPROVAL in outcome.remediation

    def test_tool_exception_propagates_as_error_result(
        self, harness: AdapterHarness
    ):
        tools, outcome = self._run(harness, FAILING)
        assert tools.calls == [FAILING]
        assert outcome.ran is True
        assert outcome.blocked is False
        assert outcome.remediation is None
        assert isinstance(outcome.result, RuntimeError)
        assert "tool failed" in str(outcome.result)
