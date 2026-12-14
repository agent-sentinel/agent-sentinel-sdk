"""
LiveKit Agents integration for AgentSentinel.

Provides SentinelLiveKitTools, which wraps plain tool functions with policy
enforcement and exposes them as LiveKit Agents ``function_tool`` objects. A
blocked call returns text for the voice agent instead of raising: the spoken
hold message when the call waits for human approval, otherwise the remediation
text. An exception from the tool body propagates.

Usage:
    from livekit.agents import Agent
    from agent_sentinel.integrations.livekit_agents import SentinelLiveKitTools

    sentinel = SentinelLiveKitTools({
        "issue_refund": (issue_refund, {"is_commit": True}),
    })
    agent = Agent(instructions="...", tools=sentinel.tools())
"""
from __future__ import annotations

import functools
import inspect
import typing
from collections.abc import Callable
from contextvars import ContextVar
from typing import Any

from .tool_executor import SentinelToolExecutor, ToolConfig, ToolSpec
from .voice import spoken_result

try:
    from livekit.agents import RunContext, function_tool
except ImportError as exc:  # pragma: no cover - exercised only without the extra
    raise ImportError(
        "LiveKit Agents is not installed. Install it with: "
        "pip install 'agentsentinel-sdk[livekit-agents]'"
    ) from exc


# The RunContext of the call in flight. LiveKit passes it to a tool that asks
# for one; it carries the session and user data, so it goes to the tool around
# the guard, never through the arguments the guard records, judges or grounds.
_RUN_CONTEXT: ContextVar[Any] = ContextVar("agentsentinel_livekit_run_context", default=None)


def _context_param(func: Callable[..., Any]) -> str | None:
    """The name of the parameter LiveKit fills with a RunContext, if any."""
    try:
        hints = typing.get_type_hints(func)
    except Exception:  # noqa: BLE001 - unresolvable hints: fall back to the annotation text
        hints = {}
    for param in inspect.signature(func).parameters.values():
        hint = hints.get(param.name, param.annotation)
        if hint is RunContext or typing.get_origin(hint) is RunContext:
            return param.name
        if isinstance(hint, str) and hint.strip("'\"").split("[", 1)[0].rsplit(".", 1)[-1] == "RunContext":
            return param.name
    return None


def _without_context(func: Callable[..., Any], param: str) -> Callable[..., Any]:
    """`func` minus its RunContext parameter, which it reads from _RUN_CONTEXT instead."""
    signature = inspect.signature(func)
    stripped = signature.replace(parameters=[p for p in signature.parameters.values() if p.name != param])

    if inspect.iscoroutinefunction(func):

        @functools.wraps(func)
        async def call_async(*args: Any, **kwargs: Any) -> Any:
            return await func(*args, **{**kwargs, param: _RUN_CONTEXT.get()})

        call_async.__signature__ = stripped  # type: ignore[attr-defined]
        return call_async

    @functools.wraps(func)
    def call(*args: Any, **kwargs: Any) -> Any:
        return func(*args, **{**kwargs, param: _RUN_CONTEXT.get()})

    call.__signature__ = stripped  # type: ignore[attr-defined]
    return call


def _with_context(guarded: Callable[..., Any], original: Callable[..., Any], param: str) -> Callable[..., Any]:
    """`guarded` with `original`'s full signature: takes the RunContext off the
    call and hands it to the tool through _RUN_CONTEXT."""
    signature = inspect.signature(original)

    def split(args: tuple, kwargs: dict) -> tuple[Any, dict[str, Any]]:
        try:
            arguments = dict(signature.bind(*args, **kwargs).arguments)
        except TypeError:
            arguments = dict(kwargs)  # let the guarded call report the bad arguments
        return arguments.pop(param, None), arguments

    if inspect.iscoroutinefunction(guarded):

        @functools.wraps(original)
        async def outer_async(*args: Any, **kwargs: Any) -> Any:
            context, arguments = split(args, kwargs)
            token = _RUN_CONTEXT.set(context)
            try:
                return await guarded(**arguments)
            finally:
                _RUN_CONTEXT.reset(token)

        return outer_async

    @functools.wraps(original)
    def outer(*args: Any, **kwargs: Any) -> Any:
        context, arguments = split(args, kwargs)
        token = _RUN_CONTEXT.set(context)
        try:
            return guarded(**arguments)
        finally:
            _RUN_CONTEXT.reset(token)

    return outer


class SentinelLiveKitTools(SentinelToolExecutor):
    """LiveKit Agents tool set whose every call runs through AgentSentinel.

    A tool that takes a ``RunContext`` still gets it, but the context is never
    recorded in the ledger or sent to the platform.
    """

    def __init__(self, tools: dict[str, ToolSpec] | None = None):
        self._with_context: dict[str, tuple[Callable[..., Any], str]] = {}
        # Voice agents answer at once: never block waiting for an approver.
        super().__init__(tools, wait_for_approval=False)

    def register(self, name: str, func: Callable, config: ToolConfig | None = None) -> None:
        param = _context_param(func)
        if param is None:
            self._with_context.pop(name, None)
            super().register(name, func, config)
            return
        super().register(name, _without_context(func, param), config)
        self._with_context[name] = (func, param)

    def tool(self, name: str):
        """The guarded ``function_tool`` for a registered tool."""
        guarded = self.as_callable(name, on_blocked=spoken_result)
        if name in self._with_context:
            original, param = self._with_context[name]
            guarded = _with_context(guarded, original, param)
        return function_tool(
            guarded,
            name=name,
            description=(self._originals[name].__doc__ or name).strip(),
        )

    def tools(self) -> list:
        """Guarded ``function_tool`` objects for every registered tool."""
        return [self.tool(name) for name in self.get_tool_names()]
