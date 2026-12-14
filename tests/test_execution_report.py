"""C2: the guard reports whether the provider was called on every executed entry."""
from __future__ import annotations

import json
from unittest.mock import Mock, patch

import pytest

import agent_sentinel
from agent_sentinel.guard import guarded_action
from agent_sentinel.ledger import Ledger
from agent_sentinel.policy import GatewayClient, GatewayDecision

DECISION_ID = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"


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


def _allow() -> Mock:
    body = {
        "decision": "allow", "reason_code": "POLICY_ALLOW", "decision_token": "tok.sig",
        "decision_id": DECISION_ID,
    }
    return Mock(status_code=200, json=lambda: body)


def _last_entry() -> dict:
    path = Ledger.get_log_path()
    assert path is not None and path.exists()
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()][-1]


def _report(called, status, decision_id=None) -> dict:
    return {
        "provider_called": called,
        "execution_status": status,
        "provider_result_ref": None,
        "source": "caller",
        "decision_id": decision_id,
    }


def test_guard_reports_execution_on_return_raise_and_not_executed(ledger_dir):
    @guarded_action(name="exec_ok")
    def ok() -> str:
        return "done"

    @guarded_action(name="exec_raises")
    def raises() -> str:
        raise RuntimeError("timeout after send")

    @guarded_action(name="exec_not_run")
    def not_run() -> str:
        raise agent_sentinel.ActionNotExecuted("validation failed before the call")

    ok()
    assert _last_entry()["execution"] == _report(True, "succeeded")
    with pytest.raises(RuntimeError):
        raises()
    assert _last_entry()["execution"] == _report(None, "unknown")
    with pytest.raises(agent_sentinel.ActionNotExecuted):
        not_run()
    assert _last_entry()["execution"] == _report(False, "not_executed")


async def test_async_guard_reports_execution(ledger_dir):
    @guarded_action(name="exec_async_ok")
    async def ok() -> str:
        return "done"

    @guarded_action(name="exec_async_raises")
    async def raises() -> str:
        raise RuntimeError("reset")

    @guarded_action(name="exec_async_not_run")
    async def not_run() -> str:
        raise agent_sentinel.ActionNotExecuted("never sent")

    await ok()
    assert _last_entry()["execution"] == _report(True, "succeeded")
    with pytest.raises(RuntimeError):
        await raises()
    assert _last_entry()["execution"] == _report(None, "unknown")
    with pytest.raises(agent_sentinel.ActionNotExecuted):
        await not_run()
    assert _last_entry()["execution"] == _report(False, "not_executed")


def test_gateway_decision_id_is_reported(gateway, ledger_dir):
    @guarded_action(name="exec_gw")
    def ok() -> str:
        return "done"

    with patch.object(GatewayClient, "_post_json", return_value=_allow()):
        ok()
    assert _last_entry()["execution"] == _report(True, "succeeded", DECISION_ID)


def test_gateway_decision_parses_decision_id():
    assert GatewayDecision.from_response({"decision": "allow", "decision_id": DECISION_ID}).decision_id == DECISION_ID
    assert GatewayDecision.from_response({"decision": "allow"}).decision_id is None


def test_ledger_record_omits_execution_when_none(ledger_dir):
    Ledger.record(action="a", inputs={}, outputs=None, cost_usd=0.0, duration_ms=0.0, outcome="success", tags=[])
    assert "execution" not in _last_entry()
