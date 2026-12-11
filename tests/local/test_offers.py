from __future__ import annotations

from datetime import UTC, datetime

import pytest

from agentsentinel_local import offers, paths, spend
from agentsentinel_local.call import ToolCall
from agentsentinel_local.engine import Decision
from agentsentinel_local.state import LocalState

NOW = datetime(2026, 12, 10, 12, 0, 0, tzinfo=UTC)
TODAY = NOW.astimezone().date().isoformat()
CALL = ToolCall("claude-code", "Bash", "shell", {})
DENY = Decision("deny", "destructive_action", "m", rule_id="sql-drop")
ALLOW = Decision("allow", "ok", "m")


@pytest.fixture(autouse=True)
def env(monkeypatch, tmp_path):
    monkeypatch.setenv("AGENTSENTINEL_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.delenv("AGENTSENTINEL_CONSOLE_URL", raising=False)


def test_console_url(monkeypatch) -> None:
    assert paths.console_url() == "https://console.agentsentinel.dev"
    monkeypatch.setenv("AGENTSENTINEL_CONSOLE_URL", "http://localhost:3000/")
    assert paths.console_url() == "http://localhost:3000"


def test_denial_nudge_once_per_day() -> None:
    state = LocalState()
    text, s2 = offers.next_step(DENY, CALL, state, NOW)
    assert text == "See why and adjust limits: https://console.agentsentinel.dev/policies"
    assert s2.last_denial_nudge == TODAY and state.last_denial_nudge is None
    text2, s3 = offers.next_step(DENY, CALL, s2, NOW)
    assert text2 is None and s3.last_denial_nudge == TODAY


def test_unattended_offer_takes_priority() -> None:
    d = Decision("deny", "approval_unattended", "m")
    text, s = offers.next_step(d, CALL, LocalState(), NOW)
    assert text == "Approve from your phone or Slack instead: run `agentsentinel-runtime login`"
    assert s.last_denial_nudge is None


def test_shared_budget_offer_once_per_day() -> None:
    spend.record("claude-sonnet-4", 1, 1, 0.01, NOW, harness="a")
    spend.record("claude-sonnet-4", 1, 1, 0.01, NOW, harness="b")
    text, s = offers.next_step(ALLOW, CALL, LocalState(), NOW)
    assert text == "Share one budget across your agents: run `agentsentinel-runtime login`"
    assert s.last_shared_budget_nudge == TODAY
    assert offers.next_step(ALLOW, CALL, s, NOW)[0] is None
    assert offers.next_step(ALLOW, CALL, LocalState(signed_in=True), NOW)[0] is None


def test_denial_nudge_beats_shared_budget() -> None:
    spend.record("claude-sonnet-4", 1, 1, 0.01, NOW, harness="a")
    spend.record("claude-sonnet-4", 1, 1, 0.01, NOW, harness="b")
    text, s = offers.next_step(DENY, CALL, LocalState(), NOW)
    assert text.startswith("See why")
    assert s.last_shared_budget_nudge is None


def test_single_harness_no_offer() -> None:
    spend.record("claude-sonnet-4", 1, 1, 0.01, NOW, harness="a")
    assert offers.next_step(ALLOW, CALL, LocalState(), NOW)[0] is None


def test_spend_error_skips_offer(monkeypatch) -> None:
    def boom(now):
        raise ValueError("corrupt")

    monkeypatch.setattr(spend, "harnesses_today", boom)
    assert offers.next_step(ALLOW, CALL, LocalState(), NOW) == (None, LocalState())
