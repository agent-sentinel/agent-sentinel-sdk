"""SentinelCallbackHandler sets raise_error so blocks reach the caller; its
tracking callbacks must still never break an allowed chain or tool."""
from __future__ import annotations

import pytest

pytest.importorskip("langchain_core")

from langchain_core.runnables import RunnableLambda
from langchain_core.tools import StructuredTool

from agent_sentinel.errors import PolicyViolationError
from agent_sentinel.integrations.langchain import SentinelCallbackHandler
from agent_sentinel.policy import PolicyEngine


def test_runnable_lambda_chain_with_none_serialized_is_not_broken():
    handler = SentinelCallbackHandler(run_name="regression")
    chain = RunnableLambda(lambda x: x + 1)
    assert chain.invoke(3, config={"callbacks": [handler]}) == 4


def test_non_string_tool_output_under_allowing_policy():
    PolicyEngine.configure(denied_actions=["something_else"])
    handler = SentinelCallbackHandler(run_name="regression")

    def count(n: int) -> int:
        """Return an int."""
        return n * 2

    tool = StructuredTool.from_function(count, name="count", description="count")
    assert tool.invoke({"n": 4}, config={"callbacks": [handler]}) == 8


def test_tracking_failure_is_swallowed_but_enforcement_still_raises(monkeypatch):
    from agent_sentinel.integrations import langchain as lc

    def broken_log(*a, **k):
        raise RuntimeError("ledger down")

    monkeypatch.setattr(lc.Ledger, "log", broken_log)
    handler = SentinelCallbackHandler(run_name="regression")

    def ok() -> str:
        """ok"""
        return "fine"

    tool = StructuredTool.from_function(ok, name="ok", description="ok")
    assert tool.invoke({}, config={"callbacks": [handler]}) == "fine"

    PolicyEngine.configure(denied_actions=["nope"])
    denied = StructuredTool.from_function(
        lambda: "x", name="nope", description="nope"
    )
    with pytest.raises(PolicyViolationError):
        denied.invoke({}, config={"callbacks": [handler]})
