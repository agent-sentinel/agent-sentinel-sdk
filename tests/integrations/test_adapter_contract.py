"""
Run the shared adapter contract against every framework integration.

Harnesses for adapters whose framework is not installed skip rather than
fail; the adapter itself is written against the framework's documented API.
"""
from __future__ import annotations

import functools
import json
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest

from adapter_contract import (
    AdapterContract,
    AdapterHarness,
    InvokeResult,
    apply_policy,
)
from agent_sentinel.errors import AgentSentinelError
from agent_sentinel.integrations.tool_executor import ToolResult


@pytest.fixture(autouse=True)
def _local_policy_state():
    from agent_sentinel.evidence import EvidenceTracker
    from agent_sentinel.intervention import InterventionTracker

    EvidenceTracker.reset_session()
    InterventionTracker.clear()
    yield
    EvidenceTracker.reset_session()
    InterventionTracker.clear()


class Built:
    """What a harness's ``build`` returns: the adapter plus a body-run log."""

    def __init__(self, adapter: Any, ran: set[str]):
        self.adapter = adapter
        self.ran = ran


def _recording(tools: dict[str, Callable]) -> tuple[dict[str, Callable], set[str]]:
    """Wrap each tool so the harness can observe whether its body ran."""
    ran: set[str] = set()

    def wrap(name: str, fn: Callable) -> Callable:
        @functools.wraps(fn)
        def inner(*args, **kwargs):
            ran.add(name)
            return fn(*args, **kwargs)

        return inner

    return {name: wrap(name, fn) for name, fn in tools.items()}, ran


def _blocked_text(result: ToolResult) -> str:
    return json.dumps(
        {"error": result.error, "blocked": True, "remediation": result.remediation},
        default=str,
    )


def _from_tool_result(built: Built, tool_name: str, result: ToolResult) -> InvokeResult:
    if result.blocked:
        return InvokeResult(False, True, _blocked_text(result), result)
    return InvokeResult(tool_name in built.ran, False, None, result.output)


def _from_executor(
    built: Built, tool_name: str, call: Callable[[], ToolResult]
) -> InvokeResult:
    """For adapters built on SentinelToolExecutor (returns ToolResult)."""
    try:
        result = call()
    except Exception as exc:  # the tool body failed; not a policy decision
        return InvokeResult(tool_name in built.ran, False, None, exc)
    return _from_tool_result(built, tool_name, result)


def _from_message_text(built: Built, tool_name: str, content: Any) -> InvokeResult:
    """Interpret tool-message text the adapter hands the model."""
    text = content if isinstance(content, str) else str(content)
    try:
        payload = json.loads(text)
    except ValueError:
        payload = None
    if isinstance(payload, dict) and payload.get("blocked") is True:
        return InvokeResult(tool_name in built.ran, True, text, payload)
    return InvokeResult(tool_name in built.ran, False, None, text)


def _run_catching(built: Built, tool_name: str, call: Callable[[], Any]) -> InvokeResult:
    """For adapters where policy errors and body errors both surface as raises."""
    try:
        value = call()
    except AgentSentinelError as exc:
        return InvokeResult(False, True, f"{exc} {getattr(exc, 'remediation', '')}", exc)
    except Exception as exc:  # the tool body failed; not a policy decision
        return InvokeResult(tool_name in built.ran, False, None, exc)
    return InvokeResult(tool_name in built.ran, False, None, value)


# ---------------------------------------------------------------------------
# Existing six
# ---------------------------------------------------------------------------


class OpenAIHarness:
    name = "openai"

    def build(self, tools, policy_config):
        from agent_sentinel.integrations.openai import OpenAISentinelTools

        apply_policy(policy_config)
        wrapped, ran = _recording(tools)
        return Built(OpenAISentinelTools({n: (f, {}) for n, f in wrapped.items()}), ran)

    def invoke(self, built, tool_name, kwargs):
        call = SimpleNamespace(
            id="tc_1",
            function=SimpleNamespace(name=tool_name, arguments=json.dumps(kwargs)),
        )
        return _from_executor(built, tool_name, lambda: built.adapter.execute(call))


class AnthropicHarness:
    name = "anthropic"

    def build(self, tools, policy_config):
        from agent_sentinel.integrations.anthropic_tools import AnthropicSentinelTools

        apply_policy(policy_config)
        wrapped, ran = _recording(tools)
        return Built(
            AnthropicSentinelTools({n: (f, {}) for n, f in wrapped.items()}), ran
        )

    def invoke(self, built, tool_name, kwargs):
        block = SimpleNamespace(id="tu_1", type="tool_use", name=tool_name, input=kwargs)
        return _from_executor(built, tool_name, lambda: built.adapter.execute(block))


class LangGraphHarness:
    name = "langgraph"

    def build(self, tools, policy_config):
        from agent_sentinel.integrations.langgraph import SentinelToolNode

        apply_policy(policy_config)
        wrapped, ran = _recording(tools)
        return Built(SentinelToolNode({n: (f, {}) for n, f in wrapped.items()}), ran)

    def invoke(self, built, tool_name, kwargs):
        state = {
            "messages": [
                {"tool_calls": [{"name": tool_name, "args": kwargs, "id": "tc_1"}]}
            ]
        }

        def call():
            message = built.adapter(state)["messages"][0]
            return message.content if hasattr(message, "content") else message["content"]

        try:
            content = call()
        except Exception as exc:
            return InvokeResult(tool_name in built.ran, False, None, exc)
        return _from_message_text(built, tool_name, content)


class LangChainHarness:
    """SentinelCallbackHandler gating a real LangChain StructuredTool."""

    name = "langchain"

    def build(self, tools, policy_config):
        pytest.importorskip("langchain_core")
        from langchain_core.tools import StructuredTool

        from agent_sentinel.integrations.langchain import SentinelCallbackHandler

        apply_policy(policy_config)
        wrapped, ran = _recording(tools)
        lc_tools = {
            n: StructuredTool.from_function(f, name=n, description=f.__doc__ or n)
            for n, f in wrapped.items()
        }
        return Built((SentinelCallbackHandler(run_name="contract"), lc_tools), ran)

    def invoke(self, built, tool_name, kwargs):
        handler, lc_tools = built.adapter
        return _run_catching(
            built, tool_name,
            lambda: lc_tools[tool_name].invoke(kwargs, config={"callbacks": [handler]}),
        )


class CrewAIHarness:
    """SentinelCrew securing the tools of a (stubbed-Crew) agent."""

    name = "crewai"

    def build(self, tools, policy_config):
        pytest.importorskip("crewai")
        from unittest import mock

        from agent_sentinel.integrations import crewai as sentinel_crewai

        # tests/test_crewai_evidence.py puts a mock "crewai" in sys.modules at
        # collection, so importorskip passes; skip unless the SDK itself
        # found a real CrewAI.
        if not sentinel_crewai._CREWAI_AVAILABLE:
            pytest.skip("CrewAI is not installed")

        apply_policy(policy_config)
        wrapped, ran = _recording(tools)

        class StubTool:
            def __init__(self, name, fn):
                self.name = name
                self._fn = fn

            def _run(self, **kwargs):
                return self._fn(**kwargs)

        class StubAgent:
            role = "contract_agent"
            name = "contract_agent"
            llm = None
            step_callback = None

            def __init__(self, tool_list):
                self.tools = tool_list

        class StubCrew:
            def __init__(self, agents, tasks, **kwargs):
                self.agents = agents

        stub_tools = {n: StubTool(n, f) for n, f in wrapped.items()}
        agent = StubAgent(list(stub_tools.values()))
        with mock.patch.object(sentinel_crewai, "Crew", StubCrew):
            crew = sentinel_crewai.SentinelCrew(agents=[agent], tasks=[], auto_log=False)
        return Built((crew, stub_tools), ran)

    def invoke(self, built, tool_name, kwargs):
        _, stub_tools = built.adapter
        return _run_catching(built, tool_name, lambda: stub_tools[tool_name]._run(**kwargs))


class AutoGenHarness:
    """SentinelInspector gates agent replies, not tool calls.

    It exposes no tool-call entry point to run the contract through, so this
    harness is a declared gap rather than an invented mapping.
    """

    name = "autogen"

    def build(self, tools, policy_config):
        pytest.skip(
            "SentinelInspector authorises agent replies (agent_reply:<name>), "
            "not tool calls; the contract's tool semantics do not apply"
        )

    def invoke(self, built, tool_name, kwargs):  # pragma: no cover
        raise AssertionError("unreachable")



# ---------------------------------------------------------------------------
# New adapters
# ---------------------------------------------------------------------------


class PydanticAIHarness:
    """SentinelPydanticAITools driven by a real Agent on a scripted model."""

    name = "pydantic_ai"

    def build(self, tools, policy_config):
        pytest.importorskip("pydantic_ai")
        from agent_sentinel.integrations.pydantic_ai import SentinelPydanticAITools

        apply_policy(policy_config)
        wrapped, ran = _recording(tools)
        return Built(SentinelPydanticAITools({n: (f, {}) for n, f in wrapped.items()}), ran)

    def invoke(self, built, tool_name, kwargs):
        from pydantic_ai import Agent
        from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, ToolReturnPart
        from pydantic_ai.models.function import FunctionModel

        def script(messages, info):
            if any(
                isinstance(part, ToolReturnPart)
                for message in messages
                for part in getattr(message, "parts", [])
            ):
                return ModelResponse(parts=[TextPart("done")])
            return ModelResponse(parts=[ToolCallPart(tool_name, kwargs)])

        agent = Agent(FunctionModel(script), tools=built.adapter.tools())

        def call():
            run = agent.run_sync("go")
            returns = [
                part
                for message in run.all_messages()
                for part in getattr(message, "parts", [])
                if isinstance(part, ToolReturnPart)
            ]
            return returns[0].content

        try:
            content = call()
        except Exception as exc:
            return InvokeResult(tool_name in built.ran, False, None, exc)
        return _from_message_text(built, tool_name, content)


class LlamaIndexHarness:
    """SentinelLlamaIndexTools driven through FunctionTool.call."""

    name = "llama_index"

    def build(self, tools, policy_config):
        pytest.importorskip("llama_index.core")
        from agent_sentinel.integrations.llama_index import SentinelLlamaIndexTools

        apply_policy(policy_config)
        wrapped, ran = _recording(tools)
        return Built(SentinelLlamaIndexTools({n: (f, {}) for n, f in wrapped.items()}), ran)

    def invoke(self, built, tool_name, kwargs):
        tool = built.adapter.tool(tool_name)
        try:
            output = tool.call(**kwargs)
        except Exception as exc:
            return InvokeResult(tool_name in built.ran, False, None, exc)
        return _from_message_text(built, tool_name, output.content)


class GoogleADKHarness:
    """SentinelGoogleADKTools driven through FunctionTool.run_async."""

    name = "google_adk"

    def build(self, tools, policy_config):
        pytest.importorskip("google.adk")
        from agent_sentinel.integrations.google_adk import SentinelGoogleADKTools

        apply_policy(policy_config)
        wrapped, ran = _recording(tools)
        return Built(SentinelGoogleADKTools({n: (f, {}) for n, f in wrapped.items()}), ran)

    def invoke(self, built, tool_name, kwargs):
        import asyncio

        tool = built.adapter.tool(tool_name)
        try:
            output = asyncio.run(tool.run_async(args=kwargs, tool_context=None))
        except Exception as exc:
            return InvokeResult(tool_name in built.ran, False, None, exc)
        if isinstance(output, dict) and output.get("blocked") is True:
            return InvokeResult(
                tool_name in built.ran, True, json.dumps(output, default=str), output
            )
        return InvokeResult(tool_name in built.ran, False, None, output)


class LiveKitAgentsHarness:
    """SentinelLiveKitTools driven through the framework's FunctionTool."""

    name = "livekit_agents"

    def build(self, tools, policy_config):
        pytest.importorskip("livekit.agents")
        from agent_sentinel.integrations.livekit_agents import SentinelLiveKitTools

        apply_policy(policy_config)
        wrapped, ran = _recording(tools)
        return Built(SentinelLiveKitTools({n: (f, {}) for n, f in wrapped.items()}), ran)

    def invoke(self, built, tool_name, kwargs):
        import asyncio
        import inspect

        tool = built.adapter.tool(tool_name)

        async def call():
            value = tool(**kwargs)
            return await value if inspect.isawaitable(value) else value

        try:
            output = asyncio.run(call())
        except Exception as exc:
            return InvokeResult(tool_name in built.ran, False, None, exc)
        return _voice_outcome(built, tool_name, output)


class PipecatHarness:
    """SentinelPipecatTools registered on an LLM service, called as Pipecat does."""

    name = "pipecat"

    def build(self, tools, policy_config):
        pytest.importorskip("pipecat")
        from agent_sentinel.integrations.pipecat import SentinelPipecatTools

        apply_policy(policy_config)
        wrapped, ran = _recording(tools)
        handlers: dict[str, Callable] = {}

        class LLMService:
            def register_function(self, function_name, handler, **kwargs):
                handlers[function_name] = handler

        SentinelPipecatTools({n: (f, {}) for n, f in wrapped.items()}).register_on(
            LLMService()
        )
        return Built(handlers, ran)

    def invoke(self, built, tool_name, kwargs):
        import asyncio

        delivered: list[Any] = []

        async def result_callback(result, **_):
            delivered.append(result)

        params = SimpleNamespace(
            function_name=tool_name,
            tool_call_id="tc_1",
            arguments=kwargs,
            result_callback=result_callback,
        )
        try:
            asyncio.run(built.adapter[tool_name](params))
        except Exception as exc:
            return InvokeResult(tool_name in built.ran, False, None, exc)
        return _voice_outcome(built, tool_name, delivered[0])


def _voice_outcome(built: Built, tool_name: str, output: Any) -> InvokeResult:
    """Interpret what a voice adapter hands the voice agent.

    A call held for a pending approval is the spoken HOLD_MESSAGE (it never
    names the tool, so the harness adds the tool name to the remediation text
    for the contract); every other block is the JSON remediation text. The
    contract's approval case has no approver configured, so it arrives as the
    JSON text; real holds are covered in test_voice_approval.py.
    """
    from agent_sentinel.integrations.voice import HOLD_MESSAGE

    if output == HOLD_MESSAGE:
        return InvokeResult(
            tool_name in built.ran, True, f"{tool_name}: {output}", output
        )
    return _from_message_text(built, tool_name, output)


HARNESSES: list[AdapterHarness] = [
    OpenAIHarness(),
    AnthropicHarness(),
    LangGraphHarness(),
    LangChainHarness(),
    CrewAIHarness(),
    AutoGenHarness(),
    PydanticAIHarness(),
    LlamaIndexHarness(),
    GoogleADKHarness(),
    LiveKitAgentsHarness(),
    PipecatHarness(),
]


@pytest.fixture(params=HARNESSES, ids=lambda h: h.name)
def harness(request):
    return request.param


class TestAdapterContract(AdapterContract):
    pass
