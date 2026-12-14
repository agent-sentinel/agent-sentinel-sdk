"""
Voice adapters: held vs denied calls, and the exact spoken hold text.

The Pipecat handler is duck-typed (it reads ``function_name``, ``arguments``,
``tool_call_id`` and ``result_callback`` from the params object), so these
tests drive it with a stand-in params object and need no Pipecat install. They
check the adapter's own behaviour; they say nothing about Pipecat itself.
"""
from __future__ import annotations

import asyncio
import sys
from types import SimpleNamespace

import pytest

from adapter_contract import APPROVAL, ARGS, DENIED, POLICY_CONFIG, _Tools, apply_policy
from agent_sentinel.evidence import EvidenceTracker
from agent_sentinel.integrations.voice import HOLD_MESSAGE


@pytest.fixture(autouse=True)
def _state():
    EvidenceTracker.reset_session()
    yield
    EvidenceTracker.reset_session()


def _handlers():
    from agent_sentinel.integrations.pipecat import SentinelPipecatTools

    apply_policy(POLICY_CONFIG)
    tools = _Tools()
    handlers: dict = {}

    class LLM:
        def register_function(self, name, handler, **kwargs):
            handlers[name] = handler

    SentinelPipecatTools({n: (f, {}) for n, f in tools.as_dict().items()}).register_on(LLM())
    return tools, handlers


def _call(handler, name):
    out: list = []

    async def cb(result, **_):
        out.append(result)

    params = SimpleNamespace(
        function_name=name, tool_call_id="tc_1", arguments=ARGS[name], result_callback=cb
    )
    asyncio.run(handler(params))
    return out


def test_hold_message_is_the_agreed_text():
    assert HOLD_MESSAGE == (
        "I need to confirm that with a colleague. I'll get back to you shortly."
    )


def test_pipecat_unconfigured_approval_is_spoken_as_denied_not_held():
    # With no approver reachable the call is a misconfiguration, not a hold.
    tools, handlers = _handlers()
    (text,) = _call(handlers[APPROVAL], APPROVAL)
    assert text != HOLD_MESSAGE
    assert APPROVAL in text
    assert tools.calls == []


def test_pipecat_denied_call_returns_remediation_not_hold_message():
    tools, handlers = _handlers()
    (text,) = _call(handlers[DENIED], DENIED)
    assert text != HOLD_MESSAGE
    assert DENIED in text
    assert tools.calls == []


def test_pipecat_registers_every_tool():
    _, handlers = _handlers()
    assert set(handlers) == set(_Tools().as_dict())


def test_importing_integrations_does_not_load_voice_frameworks():
    import subprocess

    code = (
        "import sys, agent_sentinel.integrations; "
        "print(sorted({m.split('.')[0] for m in sys.modules} & {'livekit', 'pipecat'}))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip().splitlines()[-1] == "[]"


def test_livekit_run_context_reaches_the_tool_but_is_never_recorded(monkeypatch):
    """LiveKit injects a RunContext (session, user data) into tools that ask for one.
    The tool still gets it; the ledger, judgment and grounding inputs never see it."""
    import importlib
    import types
    from typing import Generic, TypeVar

    from agent_sentinel import guard

    T = TypeVar("T")

    class RunContext(Generic[T]):
        def __init__(self, secret: str) -> None:
            self.secret = secret

    stub = types.ModuleType("livekit.agents")
    stub.RunContext = RunContext
    stub.function_tool = lambda f, name=None, description=None: f
    monkeypatch.setitem(sys.modules, "livekit", types.ModuleType("livekit"))
    monkeypatch.setitem(sys.modules, "livekit.agents", stub)
    monkeypatch.delitem(sys.modules, "agent_sentinel.integrations.livekit_agents", raising=False)
    livekit_agents = importlib.import_module("agent_sentinel.integrations.livekit_agents")
    monkeypatch.delitem(sys.modules, "agent_sentinel.integrations.livekit_agents")

    recorded: list[dict] = []
    real_log = guard._safe_log
    monkeypatch.setattr(guard, "_safe_log", lambda action, args, kwargs, *a, **k: (
        recorded.append({"args": args, "kwargs": kwargs}), real_log(action, args, kwargs, *a, **k))[1])
    apply_policy({})
    seen: list = []

    async def lookup_order(context: RunContext[dict], order_id: str) -> str:
        """Look an order up."""
        seen.append(context.secret)
        return f"order {order_id}"

    def lookup_sync(ctx: "RunContext[dict]", order_id: str) -> str:
        seen.append(ctx.secret)
        return f"sync {order_id}"

    tools = livekit_agents.SentinelLiveKitTools({"lookup_order": (lookup_order, {}), "lookup_sync": (lookup_sync, {})})
    guarded = tools.tool("lookup_order")
    import inspect
    assert list(inspect.signature(guarded).parameters) == ["context", "order_id"]  # LiveKit still injects it

    assert asyncio.run(guarded(RunContext("s3cret"), order_id="o-1")) == "order o-1"
    assert tools.tool("lookup_sync")(RunContext("s3cret-2"), "o-2") == "sync o-2"
    assert seen == ["s3cret", "s3cret-2"]
    assert recorded and all("s3cret" not in repr(entry) and "RunContext" not in repr(entry) for entry in recorded)
    assert {"kwargs": {"order_id": "o-1"}, "args": ()} in recorded
