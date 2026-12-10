"""Value authority: value_field / currency on @guarded_action and @sentinel_tool.

The gateway HTTP layer is mocked with ``patch.object(GatewayClient,
"_post_json")``, the same way the existing gateway tests do. The conftest
fixture pins enforcement to "fail_open" for every test, which is exactly the
mode the value path must ignore: a value-declared action fails closed.
"""
from __future__ import annotations

import json
from decimal import Decimal
from unittest.mock import Mock, patch

import pytest

import agent_sentinel
from agent_sentinel.errors import PolicyViolationError, ValueDeniedError
from agent_sentinel.guard import guarded_action
from agent_sentinel.integrations.tools import sentinel_tool
from agent_sentinel.ledger import Ledger
from agent_sentinel.policy import GatewayClient
from agent_sentinel.value import extract_value, format_amount, parse_amount

COST_RES = "11111111-2222-3333-4444-555555555555"
VALUE_RES = "66666666-7777-8888-9999-000000000000"


def _resp(body: dict, status_code: int = 200) -> Mock:
    return Mock(status_code=status_code, json=lambda: body)


def _allow(**extra) -> Mock:
    body = {
        "decision": "allow",
        "reason_code": "POLICY_ALLOW",
        "reservation_id": COST_RES,
        "value_reservation_id": VALUE_RES,
        "decision_token": "tok.sig",
        "amount": "45",
        "currency": "AUD",
        "headroom": "455",
    }
    body.update(extra)
    return _resp(body)


@pytest.fixture
def ledger_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("AGENT_SENTINEL_HOME", raising=False)
    Ledger.reset()
    yield tmp_path
    Ledger.reset()


@pytest.fixture
def gateway():
    GatewayClient.configure(platform_url="https://api.test.com", api_token="tok", enabled=True)
    yield GatewayClient
    GatewayClient.reset()


def _ledger_entries() -> list[dict]:
    path = Ledger.get_log_path()
    assert path is not None and path.exists()
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _authorize_payloads(post: Mock) -> list[dict]:
    return [
        c.kwargs["payload"]
        for c in post.call_args_list
        if c.args[0].endswith("/api/v1/gateway/authorize")
    ]


# --- wire format ------------------------------------------------------------


def test_value_sent_from_bound_args(gateway, ledger_dir):
    ran = []

    @guarded_action(name="pay", value_field="amount", currency="AUD")
    def pay(to: str, amount: Decimal) -> str:
        ran.append(amount)
        return "paid"

    with patch.object(GatewayClient, "_post_json", return_value=_allow()) as post:
        assert pay("bob", Decimal("45.00")) == "paid"
        assert pay(to="bob", amount=Decimal("45.00")) == "paid"
        assert pay("bob", amount="45.00") == "paid"

    payloads = _authorize_payloads(post)
    assert len(payloads) == 3
    for payload in payloads:
        assert payload["value"] == {"amount": "45", "currency": "AUD"}
        assert isinstance(payload["value"]["amount"], str)
    assert len(ran) == 3


def test_value_uses_default_argument(gateway, ledger_dir):
    @guarded_action(name="pay_default", value_field="amount", currency="USD")
    def pay(to: str, amount: int = 7) -> str:
        return "ok"

    with patch.object(GatewayClient, "_post_json", return_value=_allow()) as post:
        pay("bob")
    assert _authorize_payloads(post)[0]["value"] == {"amount": "7", "currency": "USD"}


def test_nested_path(gateway, ledger_dir):
    @guarded_action(name="order", value_field="order.lines.1.total", currency="AUD")
    def order(order: dict) -> str:
        return "ok"

    with patch.object(GatewayClient, "_post_json", return_value=_allow()) as post:
        order({"lines": [{"total": 1}, {"total": "49.90"}]})
    assert _authorize_payloads(post)[0]["value"] == {"amount": "49.9", "currency": "AUD"}


def test_no_value_key_when_not_declared(gateway, ledger_dir):
    @guarded_action(name="plain")
    def plain(amount: int) -> int:
        return amount

    with patch.object(GatewayClient, "_post_json", return_value=_allow()) as post:
        plain(5)
    assert "value" not in _authorize_payloads(post)[0]


@pytest.mark.parametrize(
    "arg",
    [
        None,
        "abc",
        "1e3",
        "+5",
        " 5",
        "1_000",
        "-1",
        "1.23456",
        True,
        float("nan"),
        float("inf"),
        [1],
        {"x": 1},
    ],
)
def test_unreadable_sends_null_amount(gateway, ledger_dir, arg):
    ran = []

    @guarded_action(name="pay_bad", value_field="amount", currency="AUD")
    def pay(amount) -> str:
        ran.append(amount)
        return "paid"

    deny = _resp({"decision": "deny", "reason_code": "value_unreadable", "currency": "AUD"})
    with patch.object(GatewayClient, "_post_json", return_value=deny) as post:
        with pytest.raises(ValueDeniedError) as excinfo:
            pay(arg)
    assert _authorize_payloads(post)[0]["value"] == {"amount": None, "currency": "AUD"}
    assert excinfo.value.reason_code == "value_unreadable"
    assert ran == []


def test_missing_parameter_sends_null_amount(gateway, ledger_dir):
    @guarded_action(name="pay_missing", value_field="total", currency="AUD")
    def pay(amount) -> str:
        return "paid"

    deny = _resp({"decision": "deny", "reason_code": "value_unreadable"})
    with patch.object(GatewayClient, "_post_json", return_value=deny) as post:
        with pytest.raises(ValueDeniedError):
            pay(5)
    assert _authorize_payloads(post)[0]["value"] == {"amount": None, "currency": "AUD"}


def test_unreadable_never_runs_even_if_gateway_allows(gateway, ledger_dir):
    """A platform that ignores the value (older build) must not let it through."""
    ran = []

    @guarded_action(name="pay_old_platform", value_field="amount", currency="AUD")
    def pay(amount) -> str:
        ran.append(amount)
        return "paid"

    with patch.object(GatewayClient, "_post_json", return_value=_allow()):
        with pytest.raises(ValueDeniedError) as excinfo:
            pay("not-a-number")
    assert excinfo.value.reason_code == "value_unreadable"
    assert ran == []


# --- fail-closed --------------------------------------------------------------


def test_unconfigured_value_action_fails_closed(ledger_dir):
    from agent_sentinel.policy import PolicyEngine

    assert PolicyEngine.get_enforcement_mode() == "fail_open"
    assert not GatewayClient.is_configured()
    ran = []

    @guarded_action(name="pay_offline", value_field="amount", currency="AUD", impact="read")
    def pay(amount) -> str:
        ran.append(amount)
        return "paid"

    with pytest.raises(ValueDeniedError) as excinfo:
        pay(Decimal("10"))
    assert excinfo.value.reason_code == "value_unreadable"
    assert ran == []
    assert _ledger_entries()[-1]["outcome"] == "blocked"


async def test_unconfigured_value_action_fails_closed_async(ledger_dir):
    ran = []

    @guarded_action(name="pay_offline_async", value_field="amount", currency="AUD")
    async def pay(amount) -> str:
        ran.append(amount)
        return "paid"

    with pytest.raises(ValueDeniedError):
        await pay(Decimal("10"))
    assert ran == []


def test_unconfigured_explicit_fail_open_still_fails_closed(ledger_dir):
    @guarded_action(name="pay_fo", value_field="amount", currency="AUD", fail_closed=False)
    def pay(amount) -> str:
        return "paid"

    with pytest.raises(ValueDeniedError):
        pay(1)


def test_httpx_unavailable_fails_closed(gateway, ledger_dir, monkeypatch):
    import agent_sentinel.policy as policy_mod

    monkeypatch.setattr(policy_mod, "HTTPX_AVAILABLE", False)
    ran = []

    @guarded_action(name="pay_nohttpx", value_field="amount", currency="AUD")
    def pay(amount) -> str:
        ran.append(amount)
        return "paid"

    with pytest.raises(ValueDeniedError) as excinfo:
        pay(1)
    assert excinfo.value.reason_code == "value_unreadable"
    assert ran == []


@pytest.mark.parametrize(
    "side_effect",
    [
        ConnectionError("boom"),
        TimeoutError("slow"),
    ],
)
def test_transport_error_fails_closed(gateway, ledger_dir, side_effect):
    ran = []

    @guarded_action(name="pay_err", value_field="amount", currency="AUD", impact="read")
    def pay(amount) -> str:
        ran.append(amount)
        return "paid"

    with patch.object(GatewayClient, "_post_json", side_effect=side_effect):
        with pytest.raises(PolicyViolationError):
            pay(1)
    assert ran == []


def test_transport_error_without_value_stays_fail_open(gateway, ledger_dir):
    """Control: the existing fail_open behaviour for undeclared actions is unchanged."""

    @guarded_action(name="plain_err", impact="read")
    def plain() -> str:
        return "ran"

    with patch.object(GatewayClient, "_post_json", side_effect=ConnectionError("boom")):
        with pytest.raises(ConnectionError):
            plain()


@pytest.mark.parametrize("status", [500, 503, 404])
def test_non_200_fails_closed(gateway, ledger_dir, status):
    ran = []

    @guarded_action(name="pay_5xx", value_field="amount", currency="AUD", impact="read")
    def pay(amount) -> str:
        ran.append(amount)
        return "paid"

    with patch.object(GatewayClient, "_post_json", return_value=_resp({}, status)):
        with pytest.raises(PolicyViolationError):
            pay(1)
    assert ran == []


def test_unparseable_response_fails_closed(gateway, ledger_dir):
    ran = []

    def bad_json():
        raise ValueError("not json")

    @guarded_action(name="pay_badjson", value_field="amount", currency="AUD", impact="read")
    def pay(amount) -> str:
        ran.append(amount)
        return "paid"

    with patch.object(GatewayClient, "_post_json", return_value=Mock(status_code=200, json=bad_json)):
        with pytest.raises(PolicyViolationError):
            pay(1)
    assert ran == []


@pytest.mark.parametrize("body", [[], {"decision": "maybe", "reason_code": "x"}, {"decision": "require_approval", "reason_code": "value_requires_approval"}])
def test_unexpected_decision_fails_closed(gateway, ledger_dir, body):
    ran = []

    @guarded_action(name="pay_weird", value_field="amount", currency="AUD", impact="read")
    def pay(amount) -> str:
        ran.append(amount)
        return "paid"

    with patch.object(GatewayClient, "_post_json", return_value=_resp(body)):
        with pytest.raises(PolicyViolationError):
            pay(1)
    assert ran == []


# --- denies -------------------------------------------------------------------


def test_deny_raises_value_denied_with_next_step(gateway, ledger_dir):
    ran = []

    @guarded_action(name="pay_big", value_field="amount", currency="AUD")
    def pay(amount) -> str:
        ran.append(amount)
        return "paid"

    deny = _resp(
        {
            "decision": "deny",
            "reason_code": "value_agent_daily_exceeded",
            "amount": "600",
            "currency": "AUD",
            "limit": "500",
            "headroom": "20.5",
            "next_step": "Ask an admin to raise the agent's daily limit.",
        }
    )
    with patch.object(GatewayClient, "_post_json", return_value=deny):
        with pytest.raises(ValueDeniedError) as excinfo:
            pay(600)

    err = excinfo.value
    assert isinstance(err, PolicyViolationError)
    assert err.reason_code == "value_agent_daily_exceeded"
    assert err.limit == Decimal("500")
    assert err.headroom == Decimal("20.5")
    assert err.amount == Decimal("600")
    assert err.currency == "AUD"
    assert err.next_step == "Ask an admin to raise the agent's daily limit."
    assert "Ask an admin to raise the agent's daily limit." in str(err)
    assert err.remediation.reason_code == "value_agent_daily_exceeded"
    assert ran == []
    assert _ledger_entries()[-1]["outcome"] == "blocked"


def test_non_value_deny_stays_policy_violation(gateway, ledger_dir):
    @guarded_action(name="pay_denied", value_field="amount", currency="AUD")
    def pay(amount) -> str:
        return "paid"

    deny = _resp({"decision": "deny", "reason_code": "DENIED_ACTION"})
    with patch.object(GatewayClient, "_post_json", return_value=deny):
        with pytest.raises(PolicyViolationError) as excinfo:
            pay(1)
    assert not isinstance(excinfo.value, ValueDeniedError)


def test_value_denied_error_exported():
    assert agent_sentinel.ValueDeniedError is ValueDeniedError
    assert "ValueDeniedError" in agent_sentinel.__all__


def test_value_denied_error_message_without_next_step():
    err = ValueDeniedError(reason_code="value_over_action_max", action_name="pay")
    assert err.next_step is None
    assert err.limit is None and err.headroom is None and err.amount is None
    assert "value_over_action_max" in str(err)


# --- held band (approval -> redeem) --------------------------------------------


def _approval_patches(redeem_body: dict):
    from agent_sentinel.approval import ApprovalClient, ApprovalStatus

    held = _resp(
        {
            "decision": "require_approval",
            "reason_code": "value_requires_approval",
            "approval_request_id": "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
            "amount": "300",
            "currency": "AUD",
        }
    )
    redeem = _resp(redeem_body)

    def post(url, headers, payload=None):
        return redeem if url.endswith("/redeem") else held

    poll = Mock(status=ApprovalStatus.APPROVED)
    return (
        patch.object(GatewayClient, "_post_json", side_effect=post),
        patch.object(ApprovalClient, "poll_status", return_value=poll),
    )


def test_held_band_redeem_allow_runs_and_records_value_hold(gateway, ledger_dir):
    p_post, p_poll = _approval_patches(
        {
            "decision": "allow",
            "reason_code": "POLICY_ALLOW",
            "reservation_id": COST_RES,
            "value_reservation_id": VALUE_RES,
            "decision_token": "t",
        }
    )

    @guarded_action(name="pay_held", value_field="amount", currency="AUD")
    def pay(amount) -> str:
        return "paid"

    with p_post, p_poll:
        assert pay(300) == "paid"
    entry = _ledger_entries()[-1]
    assert entry["outcome"] == "success"
    assert entry["value_reservation_id"] == VALUE_RES
    assert entry["reservation_id"] == COST_RES


def test_held_band_redeem_value_deny_raises_value_denied(gateway, ledger_dir):
    p_post, p_poll = _approval_patches(
        {
            "decision": "deny",
            "reason_code": "value_org_daily_exceeded",
            "limit": "1000",
            "headroom": "0",
            "next_step": "Wait until tomorrow.",
        }
    )
    ran = []

    @guarded_action(name="pay_held_deny", value_field="amount", currency="AUD")
    def pay(amount) -> str:
        ran.append(amount)
        return "paid"

    with p_post, p_poll:
        with pytest.raises(ValueDeniedError) as excinfo:
            pay(300)
    assert excinfo.value.reason_code == "value_org_daily_exceeded"
    assert excinfo.value.headroom == Decimal("0")
    assert "Wait until tomorrow." in str(excinfo.value)
    assert ran == []


# --- R1: value_reservation_id reaches the ledger --------------------------------


def test_success_ledger_entry_carries_value_reservation_id(gateway, ledger_dir):
    @guarded_action(name="pay_ok", value_field="amount", currency="AUD")
    def pay(amount) -> str:
        return "paid"

    with patch.object(GatewayClient, "_post_json", return_value=_allow()):
        pay(45)
    entry = _ledger_entries()[-1]
    assert entry["outcome"] == "success"
    assert entry["value_reservation_id"] == VALUE_RES
    assert entry["reservation_id"] == COST_RES


def test_error_ledger_entry_carries_value_reservation_id(gateway, ledger_dir):
    @guarded_action(name="pay_raises", value_field="amount", currency="AUD")
    def pay(amount) -> str:
        raise RuntimeError("card declined")

    with patch.object(GatewayClient, "_post_json", return_value=_allow()):
        with pytest.raises(RuntimeError):
            pay(45)
    entry = _ledger_entries()[-1]
    assert entry["outcome"] == "error"
    assert entry["value_reservation_id"] == VALUE_RES
    # The function ran and may have moved money before raising: keep counted.
    assert entry["value_settle"] == "reconcile"


def test_success_ledger_entry_keeps_the_value_hold(gateway, ledger_dir):
    @guarded_action(name="pay_ok2", value_field="amount", currency="AUD")
    def pay(amount) -> str:
        return "paid"

    with patch.object(GatewayClient, "_post_json", return_value=_allow()):
        pay(45)
    assert _ledger_entries()[-1]["value_settle"] == "reconcile"


class _CardCheckFailed(agent_sentinel.ActionNotExecuted):
    pass


@pytest.mark.parametrize("exc_type", [agent_sentinel.ActionNotExecuted, _CardCheckFailed])
def test_action_not_executed_releases_the_value_hold(gateway, ledger_dir, exc_type):
    @guarded_action(name="pay_not_run", value_field="amount", currency="AUD")
    def pay(amount) -> str:
        raise exc_type("validation failed before the payment call")

    with patch.object(GatewayClient, "_post_json", return_value=_allow()):
        with pytest.raises(exc_type) as excinfo:
            pay(45)
    assert type(excinfo.value) is exc_type  # re-raised unchanged
    entry = _ledger_entries()[-1]
    assert entry["outcome"] == "error"
    assert entry["value_reservation_id"] == VALUE_RES
    assert entry["value_settle"] == "release"


async def test_async_exception_keeps_and_action_not_executed_releases(gateway, ledger_dir):
    @guarded_action(name="pay_async_raises", value_field="amount", currency="AUD")
    async def raises(amount) -> str:
        raise RuntimeError("timeout after send")

    @guarded_action(name="pay_async_not_run", value_field="amount", currency="AUD")
    async def not_run(amount) -> str:
        raise agent_sentinel.ActionNotExecuted("never sent")

    with patch.object(GatewayClient, "_post_json", return_value=_allow()):
        with pytest.raises(RuntimeError):
            await raises(45)
        assert _ledger_entries()[-1]["value_settle"] == "reconcile"
        with pytest.raises(agent_sentinel.ActionNotExecuted):
            await not_run(45)
        assert _ledger_entries()[-1]["value_settle"] == "release"


def test_local_block_after_value_hold_releases_it(gateway, ledger_dir):
    """A decorator-level block after the gateway allow logs the hold as blocked, so ingest releases it."""
    ran = []

    @guarded_action(name="pay_needs_lookup", value_field="amount", currency="AUD", requires=["lookup"])
    def pay(amount) -> str:
        ran.append(amount)
        return "paid"

    with patch.object(GatewayClient, "_post_json", return_value=_allow()):
        with pytest.raises(PolicyViolationError):
            pay(45)
    entry = _ledger_entries()[-1]
    assert entry["outcome"] == "blocked"
    assert entry["value_reservation_id"] == VALUE_RES
    assert entry["value_settle"] == "release"
    assert entry["reservation_id"] == COST_RES
    assert ran == []


async def test_async_ledger_entry_carries_value_reservation_id(gateway, ledger_dir):
    @guarded_action(name="pay_async", value_field="amount", currency="AUD")
    async def pay(amount) -> str:
        return "paid"

    with patch.object(GatewayClient, "_post_json", return_value=_allow()) as post:
        assert await pay(Decimal("45.00")) == "paid"
    assert _authorize_payloads(post)[0]["value"] == {"amount": "45", "currency": "AUD"}
    assert _ledger_entries()[-1]["value_reservation_id"] == VALUE_RES


def test_gateway_decision_exposes_value_fields(gateway):
    with patch.object(GatewayClient, "_post_json", return_value=_allow(limit="500", next_step="n")):
        gw = GatewayClient.authorize_sync(
            action_name="x", value={"amount": "45", "currency": "AUD"}
        )
    assert gw.value_reservation_id == VALUE_RES
    assert gw.amount == "45"
    assert gw.currency == "AUD"
    assert gw.limit == "500"
    assert gw.headroom == "455"
    assert gw.next_step == "n"


# --- decoration ---------------------------------------------------------------


def test_sentinel_tool_passes_value_field(gateway, ledger_dir):
    @sentinel_tool(name="refund", value_field="amount", currency="EUR")
    def refund(order_id: str, amount: str) -> str:
        return "ok"

    assert refund._sentinel_tool_config["value_field"] == "amount"
    assert refund._sentinel_tool_config["currency"] == "EUR"
    assert refund._sentinel_config["value_field"] == "amount"
    assert refund._sentinel_config["currency"] == "EUR"

    with patch.object(GatewayClient, "_post_json", return_value=_allow()) as post:
        refund("o1", "12.50")
    assert _authorize_payloads(post)[0]["value"] == {"amount": "12.5", "currency": "EUR"}


def test_sentinel_tool_validates_value_fields():
    with pytest.raises(ValueError):
        sentinel_tool(value_field="amount")(lambda amount: amount)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"value_field": "amount"},
        {"currency": "AUD"},
        {"value_field": "amount", "currency": "aud"},
        {"value_field": "amount", "currency": "AUDD"},
        {"value_field": "amount", "currency": "A1D"},
        {"value_field": "amount", "currency": "ÀUD"},
        {"value_field": "", "currency": "AUD"},
        {"value_field": "a..b", "currency": "AUD"},
    ],
)
def test_decorator_requires_both_fields(kwargs):
    with pytest.raises(ValueError):
        guarded_action(name="x", **kwargs)


# --- SDK-local extraction rules -------------------------------------------------


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("45.00", Decimal("45.00")),
        ("0", Decimal("0")),
        (12, Decimal("12")),
        (Decimal("1.2340"), Decimal("1.2340")),
        (Decimal("1.23450000"), Decimal("1.23450000")),
        (0.1, Decimal("0.1")),
        ("1.2345", Decimal("1.2345")),
    ],
)
def test_parse_amount_accepts(raw, expected):
    assert parse_amount(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [None, True, False, "", "1e3", "+1", " 1", "1 ", "1_0", "-1", "1.23456", "١٢", "1.", ".5",
     Decimal("NaN"), Decimal("Infinity"), float("inf"), float("nan"), -0.5, 1e-5, [1], object()],
)
def test_parse_amount_rejects(raw):
    with pytest.raises(ValueError):
        parse_amount(raw)


def test_extract_value_rules():
    args = {"a": {"b": [{"c": "1"}, {"c": "2.5"}]}}
    assert extract_value(args, "a.b.1.c") == Decimal("2.5")
    for path in ["a.b.2.c", "a.x", "a.b.c", "a.b.0.c.d", "a..b", "", "a.b"]:
        with pytest.raises(ValueError):
            extract_value(args, path)
    with pytest.raises(ValueError):
        extract_value({"a": ["1"]}, "a.-1")


@pytest.mark.parametrize(
    "value, wire",
    [
        (Decimal("45.00"), "45"),
        (Decimal("49.90"), "49.9"),
        (Decimal("0"), "0"),
        (Decimal("0.000"), "0"),
        (Decimal("500"), "500"),
        (Decimal("1E+3"), "1000"),
        (Decimal("1234567890123456789012345678901234.5"), "1234567890123456789012345678901234.5"),
    ],
)
def test_format_amount(value, wire):
    assert format_amount(value) == wire


# --- every exit after the gateway allow reaches the ledger (hold settlement) -----


@pytest.fixture
def no_approval_handler(monkeypatch):
    from agent_sentinel.compliance import HumanApprovalHandler

    monkeypatch.setattr(HumanApprovalHandler, "_approval_callback", None)
    monkeypatch.setattr(HumanApprovalHandler, "_sync_approval_callback", None)


def _assert_single_blocked_with_holds(ran):
    entries = _ledger_entries()
    assert len(entries) == 1
    assert entries[0]["outcome"] == "blocked"
    assert entries[0]["value_reservation_id"] == VALUE_RES
    assert entries[0]["value_settle"] == "release"
    assert entries[0]["reservation_id"] == COST_RES
    assert ran == []


def test_requires_approval_without_handler_logs_holds_sync(gateway, ledger_dir, no_approval_handler):
    ran = []

    @guarded_action(name="pay_noh", value_field="amount", currency="AUD", requires_human_approval=True)
    def pay(amount) -> str:
        ran.append(amount)
        return "paid"

    with patch.object(GatewayClient, "_post_json", return_value=_allow()):
        with pytest.raises(PolicyViolationError):
            pay(45)
    _assert_single_blocked_with_holds(ran)


async def test_requires_approval_without_handler_logs_holds_async(gateway, ledger_dir, no_approval_handler):
    ran = []

    @guarded_action(name="pay_noh_async", value_field="amount", currency="AUD", requires_human_approval=True)
    async def pay(amount) -> str:
        ran.append(amount)
        return "paid"

    with patch.object(GatewayClient, "_post_json", return_value=_allow()):
        with pytest.raises(PolicyViolationError):
            await pay(45)
    _assert_single_blocked_with_holds(ran)


class _HandlerBroke(Exception):
    pass


def test_approval_handler_non_runtime_error_logs_holds_sync(gateway, ledger_dir):
    from agent_sentinel.compliance import HumanApprovalHandler

    ran = []

    @guarded_action(name="pay_hb", value_field="amount", currency="AUD", requires_human_approval=True)
    def pay(amount) -> str:
        ran.append(amount)
        return "paid"

    with patch.object(GatewayClient, "_post_json", return_value=_allow()), patch.object(
        HumanApprovalHandler, "_class_request_approval_sync", side_effect=_HandlerBroke("x")
    ):
        with pytest.raises(_HandlerBroke):
            pay(45)
    _assert_single_blocked_with_holds(ran)
    assert "_HandlerBroke" in _ledger_entries()[0]["payload"]["outputs"]


async def test_approval_handler_non_runtime_error_logs_holds_async(gateway, ledger_dir):
    from agent_sentinel.compliance import HumanApprovalHandler

    ran = []

    @guarded_action(name="pay_hb_async", value_field="amount", currency="AUD", requires_human_approval=True)
    async def pay(amount) -> str:
        ran.append(amount)
        return "paid"

    with patch.object(GatewayClient, "_post_json", return_value=_allow()), patch.object(
        HumanApprovalHandler, "_class_request_approval_async", side_effect=_HandlerBroke("x")
    ):
        with pytest.raises(_HandlerBroke):
            await pay(45)
    _assert_single_blocked_with_holds(ran)


def test_unexpected_evidence_error_logs_holds_sync(gateway, ledger_dir):
    from agent_sentinel.evidence import EvidenceTracker

    ran = []

    @guarded_action(name="pay_ev", value_field="amount", currency="AUD", requires=["lookup"])
    def pay(amount) -> str:
        ran.append(amount)
        return "paid"

    with patch.object(GatewayClient, "_post_json", return_value=_allow()), patch.object(
        EvidenceTracker, "check_requirements", side_effect=KeyError("boom")
    ):
        with pytest.raises(KeyError):
            pay(45)
    _assert_single_blocked_with_holds(ran)


def test_ledger_failure_never_masks_original_error(gateway, ledger_dir, no_approval_handler):
    import agent_sentinel.guard as guard_mod

    @guarded_action(name="pay_lf", value_field="amount", currency="AUD", requires_human_approval=True)
    def pay(amount) -> str:
        return "paid"

    with patch.object(GatewayClient, "_post_json", return_value=_allow()), patch.object(
        guard_mod, "_safe_log", side_effect=OSError("disk full")
    ):
        with pytest.raises(PolicyViolationError):
            pay(45)


def test_constraint_block_logs_once_sync(gateway, ledger_dir):
    ran = []

    @guarded_action(
        name="pay_cons", value_field="amount", currency="AUD",
        argument_constraints={"properties": {"amount": {"type": "number", "maximum": 10}}},
    )
    def pay(amount) -> str:
        ran.append(amount)
        return "paid"

    with patch.object(GatewayClient, "_post_json", return_value=_allow()):
        with pytest.raises(PolicyViolationError):
            pay(amount=45)
    _assert_single_blocked_with_holds(ran)


async def test_constraint_block_logs_once_async(gateway, ledger_dir):
    ran = []

    @guarded_action(
        name="pay_cons_async", value_field="amount", currency="AUD",
        argument_constraints={"properties": {"amount": {"type": "number", "maximum": 10}}},
    )
    async def pay(amount) -> str:
        ran.append(amount)
        return "paid"

    with patch.object(GatewayClient, "_post_json", return_value=_allow()):
        with pytest.raises(PolicyViolationError):
            await pay(amount=45)
    _assert_single_blocked_with_holds(ran)


# --- local policy mode: value-ruled actions are gateway-only (I2) ---------------


def _sync_value_rule(*actions: str) -> None:
    from agent_sentinel.policy import PolicyEngine

    PolicyEngine._apply_remote_policies([
        {"id": "p1", "enabled": True, "denied_actions": [], "value_ruled_actions": list(actions)},
    ])


def test_local_engine_denies_a_value_ruled_action(ledger_dir):
    ran = []

    @guarded_action(name="issue_refund")
    def issue_refund(order_id, amount) -> str:
        ran.append(amount)
        return "refunded"

    _sync_value_rule("issue_refund")
    with pytest.raises(ValueDeniedError) as excinfo:
        issue_refund("o-1", "10000")
    assert excinfo.value.reason_code == "value_unreadable"
    assert "value_field" in excinfo.value.next_step
    assert ran == []
    assert _ledger_entries()[-1]["outcome"] == "blocked"


def test_local_engine_wildcard_denies_every_action(ledger_dir):
    from agent_sentinel.policy import PolicyEngine

    _sync_value_rule("*")
    with pytest.raises(ValueDeniedError):
        PolicyEngine.check_action("anything", 0.0)
    with pytest.raises(ValueDeniedError):
        PolicyEngine.check_and_reserve("anything", 0.0)


def test_local_engine_allows_actions_no_value_rule_names(ledger_dir):
    @guarded_action(name="lookup_order", impact="read")
    def lookup_order(order_id) -> str:
        return "found"

    _sync_value_rule("issue_refund")
    assert lookup_order("o-1") == "found"


def test_value_declared_action_still_goes_to_the_gateway(gateway, ledger_dir):
    """A decorator that declares a value bypasses the local engine entirely."""
    _sync_value_rule("issue_refund")

    @guarded_action(name="issue_refund", value_field="amount", currency="AUD")
    def issue_refund(amount) -> str:
        return "refunded"

    with patch.object(GatewayClient, "_post_json", return_value=_allow()) as post:
        assert issue_refund(45) == "refunded"
    assert _authorize_payloads(post)[0]["value"] == {"amount": "45", "currency": "AUD"}
