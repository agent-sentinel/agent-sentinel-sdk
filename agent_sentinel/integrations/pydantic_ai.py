"""
PydanticAI integration for AgentSentinel.

Provides SentinelPydanticAITools, which wraps plain tool functions with
policy enforcement and hands them to PydanticAI as ``pydantic_ai.Tool``
objects. A blocked call returns the remediation text to the model as the
tool's output (so it can self-repair); it never raises into the agent run. An
exception from the tool body is not a policy decision and propagates.

Usage:
    from pydantic_ai import Agent
    from agent_sentinel.integrations.pydantic_ai import SentinelPydanticAITools

    sentinel = SentinelPydanticAITools({
        "lookup_order": (lookup_order, {"produces_evidence": True}),
        "issue_refund": (issue_refund, {"is_commit": True, "requires": ["lookup_order"]}),
    })
    agent = Agent("openai:gpt-5", tools=sentinel.tools())
"""
from __future__ import annotations

import logging
from typing import Any

from .tool_executor import SentinelToolExecutor, ToolResult, ToolSpec

logger = logging.getLogger("agent_sentinel.integrations.pydantic_ai")


try:
    from pydantic_ai import Tool
except ImportError as exc:  # pragma: no cover - exercised only without the extra
    raise ImportError(
        "PydanticAI is not installed. Install it with: "
        "pip install 'agentsentinel-sdk[pydantic-ai]'"
    ) from exc


class SentinelPydanticAITools(SentinelToolExecutor):
    """PydanticAI tool set whose every call runs through AgentSentinel."""

    def __init__(self, tools: dict[str, ToolSpec] | None = None):
        super().__init__(tools)

    def tool(self, name: str) -> Tool:
        """The guarded ``pydantic_ai.Tool`` for a registered tool."""
        return Tool(
            self.as_callable(name),
            takes_ctx=False,
            name=name,
        )

    def tools(self) -> list[Tool]:
        """Guarded ``pydantic_ai.Tool`` objects for every registered tool."""
        return [self.tool(name) for name in self.get_tool_names()]

    @staticmethod
    def blocked_output(result: ToolResult) -> Any:
        """What the model receives for a blocked call."""
        return result.model_text()
