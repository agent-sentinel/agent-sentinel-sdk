"""
Pipecat integration for AgentSentinel.

Provides SentinelPipecatTools, which wraps plain tool functions with policy
enforcement and registers them as Pipecat function-call handlers on an LLM
service. Each handler hands its outcome to Pipecat's ``result_callback``: the
tool's output, or for a blocked call the spoken hold message (waiting for
human approval) or the remediation text. A blocked call never raises into the
pipeline. An exception from the tool body propagates.

Pipecat calls a handler with a ``FunctionCallParams`` carrying
``function_name``, ``tool_call_id``, ``arguments`` and ``result_callback``. The
handler reads only those, so this module imports nothing from Pipecat.

Usage:
    from agent_sentinel.integrations.pipecat import SentinelPipecatTools

    sentinel = SentinelPipecatTools({
        "issue_refund": (issue_refund, {"is_commit": True}),
    })
    sentinel.register_on(llm)  # llm is a Pipecat LLM service
    # Declare the matching FunctionSchema entries in your ToolsSchema as usual.
"""
from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from .tool_executor import SentinelToolExecutor, ToolSpec
from .voice import spoken_result


class SentinelPipecatTools(SentinelToolExecutor):
    """Pipecat function-call handlers whose every call runs through AgentSentinel."""

    def __init__(self, tools: dict[str, ToolSpec] | None = None):
        # Voice agents answer at once: never block waiting for an approver.
        super().__init__(tools, wait_for_approval=False)

    def handler(self, name: str) -> Callable[[Any], Awaitable[None]]:
        """The guarded Pipecat handler for a registered tool."""

        async def handle(params: Any) -> None:
            result = await self.async_execute_tool(
                name, dict(params.arguments), tool_call_id=params.tool_call_id
            )
            await params.result_callback(
                spoken_result(result) if result.blocked else result.output
            )

        handle.__name__ = name
        return handle

    def register_on(self, llm: Any) -> None:
        """Register a guarded handler for every tool on a Pipecat LLM service."""
        for name in self.get_tool_names():
            llm.register_function(name, self.handler(name))
