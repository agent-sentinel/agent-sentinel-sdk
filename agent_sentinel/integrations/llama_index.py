"""
LlamaIndex integration for AgentSentinel.

Provides SentinelLlamaIndexTools, which wraps plain tool functions with
policy enforcement and exposes them as LlamaIndex ``FunctionTool`` objects. A
blocked call returns the remediation text as the tool's output; it never
raises into the agent loop. An exception from the tool body propagates.

Usage:
    from llama_index.core.agent.workflow import FunctionAgent
    from agent_sentinel.integrations.llama_index import SentinelLlamaIndexTools

    sentinel = SentinelLlamaIndexTools({
        "issue_refund": (issue_refund, {"is_commit": True}),
    })
    agent = FunctionAgent(tools=sentinel.tools(), llm=llm)
"""
from __future__ import annotations

import logging
from typing import Any

from .tool_executor import SentinelToolExecutor, ToolResult, ToolSpec

logger = logging.getLogger("agent_sentinel.integrations.llama_index")


try:
    from llama_index.core.tools import FunctionTool
except ImportError as exc:  # pragma: no cover - exercised only without the extra
    raise ImportError(
        "LlamaIndex is not installed. Install it with: "
        "pip install 'agentsentinel-sdk[llama-index]'"
    ) from exc


class SentinelLlamaIndexTools(SentinelToolExecutor):
    """LlamaIndex tool set whose every call runs through AgentSentinel."""

    def __init__(self, tools: dict[str, ToolSpec] | None = None):
        super().__init__(tools)

    def tool(self, name: str) -> FunctionTool:
        """The guarded ``FunctionTool`` for a registered tool."""
        guarded = self.as_callable(name)
        return FunctionTool.from_defaults(
            fn=None if _is_async(guarded) else guarded,
            async_fn=guarded if _is_async(guarded) else None,
            name=name,
            description=(self._originals[name].__doc__ or name).strip(),
            fn_schema=None,
        )

    def tools(self) -> list[FunctionTool]:
        """Guarded ``FunctionTool`` objects for every registered tool."""
        return [self.tool(name) for name in self.get_tool_names()]

    @staticmethod
    def blocked_output(result: ToolResult) -> Any:
        """What the model receives for a blocked call."""
        return result.model_text()


def _is_async(func: Any) -> bool:
    import inspect

    return inspect.iscoroutinefunction(func)
