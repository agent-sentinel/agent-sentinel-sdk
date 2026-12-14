"""C6b: the SDK reports lookup evidence and grounded arguments to the gateway."""
from __future__ import annotations

import asyncio
import hashlib
import json
from decimal import Decimal
from unittest.mock import Mock, patch

import pytest

from agent_sentinel.guard import guarded_action
from agent_sentinel.ledger import Ledger
from agent_sentinel.policy import GatewayClient, PolicyEngine

ALLOW = {"decision": "allow", "reason_code": "POLICY_ALLOW", "decision_token": "t.s"}


def _resp(body, status=200):
    return Mock(status_code=status, json=lambda: body, text=json.dumps(body))


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("AGENT_SENTINEL_HOME", raising=False)
    Ledger.reset()
    GatewayClient.configure(platform_url="https://api.test.com", api_token="tok", enabled=True)
    PolicyEngine.configure(
        evidence_requirements={"issue_refund": ["lookup_order"]},
        grounding_rules={
            "issue_refund": {
                "order_id": {"source_action": "lookup_order", "source_field": "order.id"},
                "amount": {"source_action": "lookup_order", "source_field": "total", "op": "lte"},
                "customer": {
                    "source_action": "lookup_order", "source_field": "customer", "source_from": "kwargs",
                },
            }
        },
    )
    yield
    GatewayClient.reset()
    Ledger.reset()


def test_policy_derives_sources_and_grounded_fields():
    assert PolicyEngine.evidence_sources() == {
        "lookup_order": ["order.id", "total", "kwargs:customer"]
    }
    assert PolicyEngine.grounded_fields() == {"issue_refund": ["order_id", "amount", "customer"]}


def test_lookup_result_reported_with_only_named_fields():
    calls = []

    def post(url, headers, payload=None, timeout=None):
        calls.append((url, payload))
        return _resp({"evidence_id": "e1"}) if url.endswith("/evidence") else _resp(ALLOW)

    @guarded_action("lookup_order", impact="low")
    def lookup_order(customer):
        return {"order": {"id": "o-1", "secret": "x"}, "total": Decimal("12.50"), "pii": "no"}

    with patch.object(GatewayClient, "_post_json", side_effect=post):
        result = lookup_order(customer="c-9")

    assert result["pii"] == "no"
    ev = [p for u, p in calls if u.endswith("/gateway/evidence")]
    assert len(ev) == 1
    body = ev[0]
    assert body["action_name"] == "lookup_order"
    canon = json.dumps(result, sort_keys=True, separators=(",", ":"), default=str)
    assert body["result_sha256"] == hashlib.sha256(canon.encode()).hexdigest()
    assert body["fields"] == {"order.id": "o-1", "total": "12.50", "kwargs:customer": "c-9"}


def test_evidence_reported_before_lookup_returns():
    order = []

    def post(url, headers, payload=None, timeout=None):
        order.append(url.rsplit("/", 1)[-1])
        return _resp({"evidence_id": "e1"}) if url.endswith("/evidence") else _resp(ALLOW)

    @guarded_action("lookup_order", impact="low")
    def lookup_order(customer):
        order.append("ran")
        return {"order": {"id": "o-1"}, "total": 1}

    with patch.object(GatewayClient, "_post_json", side_effect=post):
        lookup_order(customer="c")
        order.append("returned")
    assert order.index("evidence") < order.index("returned")
    assert order.index("ran") < order.index("evidence")


def test_async_evidence_reported_before_return():
    order = []

    def post(url, headers, payload=None, timeout=None):
        order.append(url.rsplit("/", 1)[-1])
        return _resp({"evidence_id": "e1"}) if url.endswith("/evidence") else _resp(ALLOW)

    @guarded_action("lookup_order", impact="low")
    async def lookup_order(customer):
        return {"order": {"id": "o-1"}}

    async def go():
        await lookup_order(customer="c")
        order.append("returned")

    with patch.object(GatewayClient, "_post_json", side_effect=post):
        asyncio.run(go())
    assert order.index("evidence") < order.index("returned")


def test_grounded_args_sent_on_authorize():
    calls = []

    def post(url, headers, payload=None, timeout=None):
        calls.append((url, payload))
        return _resp(ALLOW)

    @guarded_action("issue_refund", impact="low")
    def issue_refund(order_id, amount, customer, note="n"):
        return "ok"

    with patch.object(GatewayClient, "_post_json", side_effect=post):
        issue_refund("o-1", Decimal("10.5"), customer="c-9")

    payload = next(p for u, p in calls if u.endswith("/gateway/authorize"))
    assert payload["grounded_args"] == {"order_id": "o-1", "amount": 10.5, "customer": "c-9"}
    assert isinstance(payload["grounded_args"]["amount"], float)
    json.dumps(payload)  # serialisable, no float anywhere


def test_int_grounded_arg_stays_int():
    calls = []

    @guarded_action("issue_refund", impact="low")
    def issue_refund(order_id, amount, customer):
        return "ok"

    def post(url, headers, payload=None, timeout=None):
        calls.append(payload)
        return _resp(ALLOW)

    with patch.object(GatewayClient, "_post_json", side_effect=post):
        issue_refund(order_id=7, amount=3, customer="c")
    assert calls[0]["grounded_args"]["amount"] == 3
    assert calls[0]["grounded_args"]["order_id"] == 7


def test_evidence_post_failure_does_not_break_lookup(caplog):
    def post(url, headers, payload=None, timeout=None):
        if url.endswith("/evidence"):
            raise RuntimeError("boom")
        return _resp(ALLOW)

    @guarded_action("lookup_order", impact="low")
    def lookup_order(customer):
        return {"order": {"id": "o-1"}}

    with patch.object(GatewayClient, "_post_json", side_effect=post):
        assert lookup_order(customer="c") == {"order": {"id": "o-1"}}


def test_governed_tool_refusal_is_not_a_warning(caplog):
    import logging

    def post(url, headers, payload=None, timeout=None):
        if url.endswith("/evidence"):
            return _resp({"detail": {"reason_code": "governed_tool_evidence"}}, 403)
        return _resp(ALLOW)

    @guarded_action("lookup_order", impact="low")
    def lookup_order(customer):
        return {"order": {"id": "o-1"}}

    with caplog.at_level(logging.DEBUG, logger="agent_sentinel"):
        with patch.object(GatewayClient, "_post_json", side_effect=post):
            lookup_order(customer="c")
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING and "evidence" in r.getMessage().lower()]


def test_failed_lookup_reports_nothing():
    urls = []

    def post(url, headers, payload=None, timeout=None):
        urls.append(url)
        return _resp(ALLOW)

    @guarded_action("lookup_order", impact="low")
    def lookup_order(customer):
        raise ValueError("no such order")

    with patch.object(GatewayClient, "_post_json", side_effect=post):
        with pytest.raises(ValueError):
            lookup_order(customer="c")
    assert not [u for u in urls if u.endswith("/evidence")]


def test_local_mode_reports_nothing():
    GatewayClient.reset()

    @guarded_action("lookup_order", impact="low")
    def lookup_order(customer):
        return {"order": {"id": "o-1"}}

    with patch.object(GatewayClient, "_post_json") as post:
        lookup_order(customer="c")
    post.assert_not_called()


def _authorize_payload(amount):
    calls = []

    @guarded_action("issue_refund", impact="low")
    def issue_refund(order_id, amount, customer):
        return "ok"

    def post(url, headers, payload=None, timeout=None):
        calls.append(payload)
        return _resp(ALLOW)

    with patch.object(GatewayClient, "_post_json", side_effect=post):
        issue_refund("o", amount, "c")
    return calls[0]["grounded_args"]["amount"]


def test_float_and_exact_decimal_sent_as_numbers():
    assert _authorize_payload(12.5) == 12.5
    v = _authorize_payload(Decimal("12.50"))
    assert isinstance(v, float) and v == 12.5


def test_inexact_decimal_sent_as_string():
    d = Decimal("0.1234567890123456789")
    assert _authorize_payload(d) == "0.1234567890123456789"


def test_list_index_paths_resolve():
    from agent_sentinel.evidence_reporting import evidence_fields

    out = evidence_fields(["items.0.price", "items.5.price"], {"items": [{"price": 4}]}, {})
    assert out == {"items.0.price": 4}


def test_pydantic_and_dataclass_results_resolve():
    import dataclasses
    from pydantic import BaseModel
    from agent_sentinel.evidence_reporting import evidence_fields

    class M(BaseModel):
        order: dict

    @dataclasses.dataclass
    class D:
        total: str

    assert evidence_fields(["order.id"], M(order={"id": "o"}), {}) == {"order.id": "o"}
    assert evidence_fields(["total"], D(total="9"), {}) == {"total": "9"}


def test_grounding_rules_merge_per_field_across_policies():
    PolicyEngine.reset()
    PolicyEngine._config = None
    PolicyEngine.configure()
    PolicyEngine._apply_remote_policies([
        {"id": "p1", "grounding_rules": {"issue_refund": {"order_id": {"source_action": "lookup_order", "source_field": "order.id"}}}},
        {"id": "p2", "grounding_rules": {"issue_refund": {"amount": {"source_action": "lookup_order", "source_field": "total", "op": "lte"}}}},
    ])
    assert PolicyEngine.grounded_fields()["issue_refund"] == ["order_id", "amount"]


def test_grounded_args_never_raises():
    from agent_sentinel import evidence_reporting

    with patch.object(PolicyEngine, "grounded_fields", side_effect=RuntimeError("x")):
        assert evidence_reporting.grounded_args("issue_refund", lambda **k: 0, (), {}) is None


def test_evidence_post_uses_short_timeout():
    seen = {}

    def post(url, headers, payload=None, timeout=None):
        seen[url.rsplit("/", 1)[-1]] = timeout
        return _resp({"evidence_id": "e"} if url.endswith("/evidence") else ALLOW)

    @guarded_action("lookup_order", impact="low")
    def lookup_order(customer):
        return {"order": {"id": "o"}}

    with patch.object(GatewayClient, "_post_json", side_effect=post):
        lookup_order(customer="c")
    assert seen["evidence"] == 3.0
