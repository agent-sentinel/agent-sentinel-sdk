"""
Google ADK integration for AgentSentinel.

Provides SentinelGoogleADKTools, which wraps plain tool functions with
policy enforcement and exposes them as ADK ``FunctionTool`` objects. A blocked
call returns a ``{"error", "blocked", "remediation"}`` dict as the tool's
result (ADK feeds dict results back to the model); it never raises into the
agent loop. An exception from the tool body propagates.

Usage:
    from google.adk.agents import LlmAgent
    from agent_sentinel.integrations.google_adk import SentinelGoogleADKTools

    sentinel = SentinelGoogleADKTools({
        "issue_refund": (issue_refund, {"is_commit": True}),
    })
    agent = LlmAgent(name="support", model="gemini-2.5-flash", tools=sentinel.tools())
"""
from __future__ import annotations

import logging
from typing import Any

from .tool_executor import SentinelToolExecutor, ToolResult, ToolSpec

logger = logging.getLogger("agent_sentinel.integrations.google_adk")


try:
    from google.adk.tools import FunctionTool
except ImportError as exc:  # pragma: no cover - exercised only without the extra
    raise ImportError(
        "Google ADK is not installed. Install it with: "
        "pip install 'agentsentinel-sdk[google-adk]'"
    ) from exc


class SentinelGoogleADKTools(SentinelToolExecutor):
    """Google ADK tool set whose every call runs through AgentSentinel."""

    def __init__(self, tools: dict[str, ToolSpec] | None = None):
        super().__init__(tools)

    def tool(self, name: str) -> FunctionTool:
        """The guarded ADK ``FunctionTool`` for a registered tool."""
        return FunctionTool(self.as_callable(name, on_blocked=self.blocked_output))

    def tools(self) -> list[FunctionTool]:
        """Guarded ADK ``FunctionTool`` objects for every registered tool."""
        return [self.tool(name) for name in self.get_tool_names()]

    @staticmethod
    def blocked_output(result: ToolResult) -> dict[str, Any]:
        """What the model receives for a blocked call (ADK expects a dict)."""
        return result.model_payload()
