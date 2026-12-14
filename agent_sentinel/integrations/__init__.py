"""
AgentSentinel Framework Integrations.

This module provides out-of-the-box integrations for popular AI frameworks
and LLM providers, enabling automatic cost tracking and action monitoring.

Integrations:
- LangChain: Callback handler for tracing chains, agents, and tools
- CrewAI: Wrapper for crew actions and task execution
- AutoGen: Inspector for agent-to-agent communication monitoring
- PydanticAI, LlamaIndex, Google ADK, LiveKit Agents, Pipecat: guarded tool sets for each framework
- LLM Providers: Instrumentation for OpenAI, Anthropic, Grok, and Gemini

Usage:
    # LangChain
    from agent_sentinel.integrations.langchain import SentinelCallbackHandler
    
    # CrewAI
    from agent_sentinel.integrations.crewai import SentinelCrew
    
    # AutoGen
    from agent_sentinel.integrations.autogen import SentinelInspector
    
    # LLM Instrumentation
    from agent_sentinel.integrations.llm import instrument_openai, instrument_anthropic
"""
from __future__ import annotations

__all__ = []

# Optional imports - only available if dependencies are installed.
# We catch Exception (not just ImportError) because some frameworks
# crash at import time on unsupported Python versions (e.g. chromadb
# on Python 3.14 via pydantic v1 ConfigError).
try:
    from .tools import sentinel_tool
    __all__.append("sentinel_tool")
except Exception:
    sentinel_tool = None  # type: ignore

try:
    from .tool_executor import SentinelToolExecutor, ToolResult
    __all__.extend(["SentinelToolExecutor", "ToolResult"])
except Exception:
    SentinelToolExecutor = None  # type: ignore
    ToolResult = None  # type: ignore

try:
    from .openai import OpenAISentinelTools
    __all__.append("OpenAISentinelTools")
except Exception:
    OpenAISentinelTools = None  # type: ignore

try:
    from .anthropic_tools import AnthropicSentinelTools
    __all__.append("AnthropicSentinelTools")
except Exception:
    AnthropicSentinelTools = None  # type: ignore

try:
    from .langgraph import SentinelToolNode
    __all__.append("SentinelToolNode")
except Exception:
    SentinelToolNode = None  # type: ignore

# PydanticAI, LlamaIndex, Google ADK, LiveKit Agents and Pipecat are heavy to import (and noisy), so
# their adapters load on first attribute access rather than on every
# ``import agent_sentinel.integrations``. A missing framework gives None.
_LAZY_ADAPTERS = {
    "SentinelPydanticAITools": ".pydantic_ai",
    "SentinelLlamaIndexTools": ".llama_index",
    "SentinelGoogleADKTools": ".google_adk",
    "SentinelLiveKitTools": ".livekit_agents",
    "SentinelPipecatTools": ".pipecat",
}
__all__.extend(_LAZY_ADAPTERS)


def __getattr__(name: str):
    module_name = _LAZY_ADAPTERS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    try:
        value = getattr(importlib.import_module(module_name, __name__), name)
    except Exception:
        value = None
    globals()[name] = value
    return value

try:
    from .registry import auto_register_tools, discover_tools
    __all__.extend(["auto_register_tools", "discover_tools"])
except Exception:
    auto_register_tools = None  # type: ignore
    discover_tools = None  # type: ignore

try:
    from .langchain import SentinelCallbackHandler
    __all__.append("SentinelCallbackHandler")
except Exception:
    SentinelCallbackHandler = None  # type: ignore

try:
    from .crewai import SentinelCrew, wrap_crew_action
    __all__.extend(["SentinelCrew", "wrap_crew_action"])
except Exception:
    SentinelCrew = None  # type: ignore
    wrap_crew_action = None  # type: ignore

try:
    from .autogen import SentinelInspector, create_sentinel_agents
    __all__.extend(["SentinelInspector", "create_sentinel_agents"])
except Exception:
    SentinelInspector = None  # type: ignore
    create_sentinel_agents = None  # type: ignore

try:
    from .llm import (
        instrument_openai,
        instrument_anthropic,
        instrument_grok,
        instrument_gemini,
        get_token_costs,
    )
    __all__.extend([
        "instrument_openai",
        "instrument_anthropic",
        "instrument_grok",
        "instrument_gemini",
        "get_token_costs",
    ])
except Exception:
    instrument_openai = None  # type: ignore
    instrument_anthropic = None  # type: ignore
    instrument_grok = None  # type: ignore
    instrument_gemini = None  # type: ignore
    get_token_costs = None  # type: ignore


