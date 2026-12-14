"""
Non-blocking approval (``wait_for_approval=False``) and how voice adapters
speak each kind of block. Hold text only for an approval that is requested and
pending; every other block is spoken as a denial.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from adapter_contract import APPROVAL, ARGS, POLICY_CONFIG, _Tools, apply_policy
from agent_sentinel.approval import ApprovalClient
from agent_sentinel.errors import ApprovalPendingError, PolicyViolationError
from agent_sentinel.evidence import EvidenceTracker
from agent_sentinel.guard import guarded_action
from agent_sentinel.integrations.pipecat import SentinelPipecatTools
from agent_sentinel.integrations.tool_executor import (
    SentinelToolExecutor,
    ToolResult,
    _remediation_of,
)
from agent_sentinel.integrations.voice import HOLD_MESSAGE, spoken_result
from agent_sentinel.policy import GatewayClient

APPROVAL_ID = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"


@pytest.fixture(autouse=True)
def _state():
    EvidenceTracker.reset_session()
    yield
    EvidenceTracker.reset_session()
    GatewayClient.reset()


@pytest.fixture
def gateway():
    GatewayClient.configure(platform_url="https://api.test.com", api_token="tok", enabled=True)
    return GatewayClient


def _gateway_hold():
    held = Mock(
        status_code=200,
        json=lambda: {
            "decision": "require_approval",
            "reason_code": "approval_required",
            "approval_request_id": APPROVAL_ID,
        },
    )
    return patch.object(GatewayClient, "_post_json", return_value=held)


def _executor(wait: bool) -> SentinelToolExecutor:
    return SentinelToolExecutor(
        {APPROVAL: (_Tools().as_dict()[APPROVAL], {})}, wait_for_approval=wait
    )


def test_gateway_hold_returns_pending_without_polling_or_sleeping(gateway):
    with _gateway_hold(), patch.object(ApprovalClient, "poll_status") as poll, patch(
        "agent_sentinel.policy.time.sleep"
    ) as sleep:
        result = _executor(False).execute_tool(APPROVAL, ARGS[APPROVAL])
    poll.assert_not_called()
    sleep.assert_not_called()
    assert result.blocked and result.approval_pending
    assert result.remediation["details"]["approval_request_id"] == APPROVAL_ID
    assert spoken_result(result) == HOLD_MESSAGE


def test_guarded_action_raises_pending_error_with_request_id(gateway):
    @guarded_action(name="refund", wait_for_approval=False)
    def refund():
        raise AssertionError("must not run")

    with _gateway_hold(), patch.object(ApprovalClient, "poll_status") as poll:
        with pytest.raises(ApprovalPendingError) as exc:
            refund()
    poll.assert_not_called()
    assert exc.value.approval_request_id == APPROVAL_ID


def test_default_still_polls_for_a_decision(gateway):
    from agent_sentinel.approval import ApprovalStatus

    @guarded_action(name="refund", fail_closed=False)
    def refund():
        return "ok"

    approved = Mock(status=ApprovalStatus.APPROVED)
    allow = Mock(
        status_code=200,
        json=lambda: {"decision": "allow", "reason_code": "POLICY_ALLOW"},
    )

    def post(url, headers, payload=None):
        return allow if url.endswith("/redeem") else Mock(
            status_code=200,
            json=lambda: {
                "decision": "require_approval",
                "reason_code": "approval_required",
                "approval_request_id": APPROVAL_ID,
            },
        )

    with patch.object(GatewayClient, "_post_json", side_effect=post), patch.object(
        ApprovalClient, "poll_status", return_value=approved
    ) as poll:
        assert refund() == "ok"
    poll.assert_called_once()


def test_platform_approval_client_hold_returns_pending_without_polling():
    apply_policy(POLICY_CONFIG)
    ApprovalClient.configure(platform_url="https://api.test.com", api_token="tok")
    with patch.object(ApprovalClient, "submit_request", return_value="apr-1") as submit, patch.object(
        ApprovalClient, "poll_status"
    ) as poll:
        result = _executor(False).execute_tool(APPROVAL, ARGS[APPROVAL])
    submit.assert_called_once()
    poll.assert_not_called()
    assert result.approval_pending
    assert result.remediation["details"]["approval_request_id"] == "apr-1"
    assert spoken_result(result) == HOLD_MESSAGE


def test_approval_client_not_configured_is_spoken_as_denied():
    apply_policy(POLICY_CONFIG)
    result = _executor(False).execute_tool(APPROVAL, ARGS[APPROVAL])
    assert result.blocked and not result.approval_pending
    assert spoken_result(result) != HOLD_MESSAGE
    assert APPROVAL in spoken_result(result)


@pytest.mark.parametrize(
    "message,reason",
    [
        ("Gateway approval timed out after 3600s for 'send_email'", "APPROVAL_TIMEOUT"),
        ("Gateway approval expired for 'send_email'", "APPROVAL_REJECTED"),
        (
            "Gateway approval redemption failed (409) for 'send_email'",
            "APPROVAL_REDEEM_FAILED",
        ),
        ("Gateway approval rejected for 'send_email'", "APPROVAL_REJECTED"),
    ],
)
def test_terminal_approval_states_are_spoken_as_denied(message, reason):
    error = PolicyViolationError(
        message, policy_rule="gateway_approval", action_name="send_email", reason_code=reason
    )
    result = ToolResult(
        "tc", "send_email", blocked=True, error=str(error), remediation=_remediation_of(error)
    )
    assert not result.approval_pending
    assert spoken_result(result) != HOLD_MESSAGE
    assert reason in spoken_result(result)


def test_denied_action_named_request_approval_is_spoken_as_denied():
    PolicyEngine = __import__("agent_sentinel.policy", fromlist=["PolicyEngine"]).PolicyEngine
    PolicyEngine.configure(denied_actions=["request_approval"], strict_mode=True)
    executor = SentinelToolExecutor(
        {"request_approval": (lambda: "ran", {})}, wait_for_approval=False
    )
    result = executor.execute_tool("request_approval", {})
    assert result.blocked and not result.approval_pending
    assert spoken_result(result) != HOLD_MESSAGE


def test_pipecat_pending_speaks_hold_message(gateway):
    handlers: dict = {}

    class LLM:
        def register_function(self, name, handler, **kw):
            handlers[name] = handler

    SentinelPipecatTools({APPROVAL: (_Tools().as_dict()[APPROVAL], {})}).register_on(LLM())
    out: list = []

    async def cb(result, **_):
        out.append(result)

    params = SimpleNamespace(
        function_name=APPROVAL, tool_call_id="tc", arguments=ARGS[APPROVAL], result_callback=cb
    )
    with _gateway_hold(), patch.object(ApprovalClient, "poll_status") as poll:
        asyncio.run(handlers[APPROVAL](params))
    poll.assert_not_called()
    assert out == [HOLD_MESSAGE]


def test_legacy_human_approval_path_is_spoken_as_denied_not_held():
    # No approval request exists on this path, so there is nothing to hold on.
    PolicyEngineCls = __import__("agent_sentinel.policy", fromlist=["PolicyEngine"]).PolicyEngine
    PolicyEngineCls.configure(strict_mode=True)
    executor = SentinelToolExecutor(
        {"wire": (lambda: "ran", {"requires_human_approval": True, "impact": "low"})},
        wait_for_approval=False,
    )
    result = executor.execute_tool("wire", {})
    assert result.blocked and not result.approval_pending
    assert spoken_result(result) != HOLD_MESSAGE
    assert "APPROVAL_NOT_AWAITABLE" in spoken_result(result)


def test_pending_error_without_request_id_is_never_pending():
    error = ApprovalPendingError("waiting", action_name="x")
    result = ToolResult(
        "tc", "x", blocked=True, error=str(error), remediation=_remediation_of(error)
    )
    assert not result.approval_pending
    assert spoken_result(result) != HOLD_MESSAGE
