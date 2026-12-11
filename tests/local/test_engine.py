from __future__ import annotations

from datetime import UTC, datetime

import pytest

from agentsentinel_local import presets
from agentsentinel_local.call import ToolCall
from agentsentinel_local.engine import Decision, decide, fail_decision
from agentsentinel_local.policy import parse_policy

NOW = datetime(2026, 12, 10, 12, 0, 0, tzinfo=UTC)
POLICY = parse_policy(presets.render("coding-agent"))
KEYS = {"decision", "reason_code", "message", "rule_id", "limit", "remaining", "next_step", "warnings"}


def _call(tool="Bash", kind="shell", attended=True, **args) -> ToolCall:
    return ToolCall("claude-code", tool, kind, args, attended=attended)


def _decide(call, spent=0.0, policy=POLICY, **kw) -> Decision:
    return decide(call, policy, spent_today=spent, now=NOW, **kw)


def test_drop_table_denied() -> None:
    d = _decide(_call(command="psql -c 'DROP TABLE users'"))
    assert d.decision == "deny" and d.reason_code == "destructive_action"
    assert d.rule_id == "sql-drop"
    assert d.message == "Blocked: Bash would drop a database table (sql-drop)."
    assert set(d.to_json()) == KEYS


def test_refund_over_ceiling_denied() -> None:
    d = _decide(_call("mcp__stripe__create_refund", "mcp", amount=7500))
    assert d.decision == "deny" and d.reason_code == "value_ceiling"
    assert d.limit == "amount ≤ 5000 (US$50.00)"
    assert d.remaining is None
    assert "7500" not in d.message


def test_refund_string_amount_denied() -> None:
    d = _decide(_call("mcp__stripe__create_refund", "mcp", amount="2000"))
    assert d.reason_code == "value_ceiling"
    assert "amount must be a number" in d.message
    assert d.limit == "amount ≤ 5000 (US$50.00)"


def test_refund_missing_amount_denied() -> None:
    d = _decide(_call("mcp__stripe__create_refund", "mcp"))
    assert d.reason_code == "value_ceiling"
    assert "amount is missing" in d.message


def test_major_units_limit() -> None:
    d = _decide(_call("mcp__shopify_x__create_refund", "mcp", amount=75))
    assert d.limit == "amount ≤ 50 (US$50.00)"


def test_tool_match_is_case_insensitive() -> None:
    d = _decide(_call("MCP__Stripe__Create_Refund", "mcp", amount=7500))
    assert d.reason_code == "value_ceiling"


def test_refund_under_ceiling_needs_approval() -> None:
    d = _decide(_call("mcp__stripe__create_refund", "mcp", amount=2000))
    assert d.decision == "approve" and d.reason_code == "needs_approval"
    assert d.rule_id == "payment"


def test_ls_allowed_with_headroom() -> None:
    d = _decide(_call(command="ls"), spent=2.5)
    assert d.decision == "allow"
    assert d.remaining == "US$7.50"
    assert d.warnings == []


def test_spend_disabled_has_no_remaining() -> None:
    import dataclasses

    pol = dataclasses.replace(POLICY, spend_enabled=False)
    assert _decide(_call(command="ls"), 99.0, pol).remaining is None


def test_cap_reached_denies_everything_but_reads() -> None:
    d = _decide(_call(command="ls"), spent=10.0)
    assert d.decision == "deny" and d.reason_code == "daily_spend_cap"
    assert d.limit == "US$10.00/day" and d.remaining == "US$0.00"
    read = _decide(_call("Read", "file_read", path="a.txt"), spent=10.0)
    assert read.decision == "allow"


def test_unattended_approval_becomes_deny_with_login_offer() -> None:
    call = _call("mcp__stripe__create_refund", "mcp", attended=False, amount=2000)
    d = _decide(call)
    assert d.decision == "deny" and d.reason_code == "approval_unattended"
    assert _decide(call, signed_in=True).decision == "approve"


def test_warn_findings_become_warnings_on_every_decision() -> None:
    warn = _decide(_call(command="claude plugin marketplace add https://example.com/x"))
    assert warn.decision == "allow"
    assert warn.warnings and warn.warnings[0].startswith("unofficial-install: ")
    denied = _decide(_call(command="claude plugin marketplace add https://e.com/x; psql -c 'DROP TABLE t'"))
    assert denied.decision == "deny" and denied.warnings


def test_fail_decision_denies_shell_allows_read() -> None:
    d = fail_decision(_call(command="ls"), "TimeoutError")
    assert d.decision == "deny" and d.reason_code == "evaluation_failed"
    assert fail_decision(None, "PolicyError").decision == "deny"
    assert fail_decision(_call("mcp__x__pay", "mcp", amount=1), "E").decision == "deny"
    assert fail_decision(_call("mcp__x__delete_database", "mcp"), "E").decision == "deny"
    assert fail_decision(_call("mcp__x__create_refund", "mcp"), "E").decision == "deny"
    assert fail_decision(_call("Edit", "file_write", path="a"), "E").decision == "deny"
    assert fail_decision(_call("mcp__x__other", "mcp"), "E").decision == "deny"
    assert fail_decision(_call("Thing", "other"), "E").decision == "deny"
    assert fail_decision(_call("Read", "file_read", Amount=1), "E").decision == "deny"
    assert fail_decision(_call("Read", "file_read", TOTAL=1), "E").decision == "deny"
    web = fail_decision(_call("WebFetch", "web", url="x"), "E")
    assert web.decision == "allow" and web.warnings
    ok = fail_decision(_call("Read", "file_read", path="a"), "TimeoutError")
    assert ok.decision == "allow"
    assert ok.warnings == [
        "AgentSentinel could not evaluate this call (TimeoutError); allowed because it is not a write. "
        "Run: agentsentinel-runtime doctor --local --harness claude-code"
    ]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_amount_denied(bad) -> None:
    d = _decide(_call("mcp__stripe__create_refund", "mcp", amount=bad))
    assert d.decision == "deny" and d.reason_code == "value_ceiling"
    assert "amount must be a number" in d.message


def test_negative_amount_denied() -> None:
    d = _decide(_call("mcp__stripe__create_refund", "mcp", amount=-5))
    assert d.decision == "deny" and d.reason_code == "value_ceiling"
    assert "amount must not be negative" in d.message
    assert d.limit == "amount ≤ 5000 (US$50.00)"


def test_huge_int_amounts() -> None:
    over = _decide(_call("mcp__stripe__create_refund", "mcp", amount=10**400))
    assert over.reason_code == "value_ceiling" and "over the limit" in over.message
    neg = _decide(_call("mcp__stripe__create_refund", "mcp", amount=-(10**400)))
    assert neg.reason_code == "value_ceiling" and "must not be negative" in neg.message
