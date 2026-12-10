"""
Convenience top-level configure() and flush() functions.

configure() wires up background sync, the policy engine, and optional LLM
auto-instrumentation in a single call — the "platform-first" entry point.

flush() tears everything down cleanly (sync stops, policy refresh stops).
"""
from __future__ import annotations

import logging
import os

logger = logging.getLogger("agent_sentinel")


def configure(
    api_key: str,
    platform_url: str | None = None,
    agent_id: str | None = None,
    run_id: str | None = None,
    harness: str | None = None,
    principal: str | None = None,
    # Budget / policy shortcuts
    run_budget: float | None = None,
    session_budget: float | None = None,
    action_budgets: dict[str, float] | None = None,
    denied_actions: list[str] | None = None,
    rate_limits: dict | None = None,
    # Enforcement
    fail_closed: bool | None = None,
    enable_kill_switch: bool = False,
    gateway_mode: bool = False,
    # Auto-instrumentation
    auto_instrument: bool = False,
) -> None:
    """
    One-call SDK configuration (platform-first mode).

    Sets up:
    - Background ledger sync to the platform
    - PolicyEngine remote sync (approval rules, deny lists, budgets)
    - Optional local policy overrides (run/action budgets, deny lists)
    - Optional LLM auto-instrumentation (OpenAI / Anthropic)
    - Execution context for proper attribution

    Args:
        api_key: Platform API key (ApiKey <token> format accepted).
        platform_url: Base URL of the AgentSentinel platform. Optional:
            defaults to the hosted platform. AGENT_SENTINEL_PLATFORM_URL /
            AGENT_SENTINEL_URL override it (self-hosted or staging).
        agent_id: Stable identifier for this agent type.
        run_id: ID for this specific run (auto-generated if None).
        harness: Identifier for the agent harness/framework running this
            process (e.g. "langchain", "crewai"). Falls back to
            AGENT_SENTINEL_HARNESS if not passed.
        principal: Identifier for the human or service on whose behalf this
            agent is acting. Falls back to AGENT_SENTINEL_PRINCIPAL if not
            passed.
        run_budget: Max USD for the current run (local override).
        session_budget: Max USD for the current session (local override).
        action_budgets: Per-action spend caps {action_name: max_usd}.
        denied_actions: Action names to block locally (pre-platform check).
        rate_limits: Rate limit config forwarded to PolicyEngine.
        fail_closed: Pin the policy/kill-switch enforcement mode for this
            process. True pins "fail_closed" (block when unconfigured or
            unreachable); False pins "fail_open". None (default) leaves the
            mode governed by AGENT_SENTINEL_ENFORCEMENT / the library
            default. Passing this alone does not install a policy — combine
            it with run_budget/action_budgets/denied_actions, or with a
            policy that arrives via remote sync, to actually enforce
            something; otherwise every action is blocked until sync succeeds.
        auto_instrument: If True, attempt to auto-instrument LLM clients.
    """
    from .sync import enable_remote_sync
    from .policy import PolicyEngine
    from .context import ExecutionContext
    from ._defaults import resolve_platform_url

    platform_url = resolve_platform_url(platform_url)

    # 0. Pin enforcement mode before anything else touches the engine, so
    # remote sync and policy checks see it immediately.
    if fail_closed is not None:
        PolicyEngine.set_enforcement_mode(
            "fail_closed" if fail_closed else "fail_open", pin=True
        )

    # 1. Set up execution context with agent/run attribution
    # This ensures interventions are properly attributed
    if harness is None:
        harness = os.environ.get("AGENT_SENTINEL_HARNESS")
    if principal is None:
        principal = os.environ.get("AGENT_SENTINEL_PRINCIPAL")

    ExecutionContext(
        agent_id=agent_id,
        run_id=run_id,
        harness=harness,
        principal=principal,
    ).__enter__()

    # 2. Start background ledger sync
    enable_remote_sync(
        platform_url=platform_url,
        api_token=api_key,
        run_id=run_id,
        agent_id=agent_id,
    )

    # 3. Apply local policy overrides if provided
    if any(
        v is not None
        for v in (session_budget, run_budget, action_budgets, denied_actions, rate_limits)
    ):
        PolicyEngine.configure(
            session_budget=session_budget,
            run_budget=run_budget,
            action_budgets=action_budgets,
            denied_actions=denied_actions or [],
            rate_limits=rate_limits,
        )

    # 4. Enable remote policy sync (approval rules, deny lists from platform)
    PolicyEngine.enable_remote_sync(
        platform_url=platform_url,
        api_token=api_key,
        agent_id=agent_id,
        run_id=run_id,
    )

    # 4b. Configure ApprovalClient (and optional KillSwitchClient / GatewayClient)
    from .approval import ApprovalClient
    ApprovalClient.configure(
        platform_url=platform_url,
        api_token=api_key,
    )

    if enable_kill_switch:
        from .kill_switch import KillSwitchClient
        KillSwitchClient.configure(
            platform_url=platform_url,
            api_token=api_key,
        )

    if gateway_mode:
        from .policy import GatewayClient
        GatewayClient.configure(
            platform_url=platform_url,
            api_token=api_key,
            enabled=True,
        )

    # 5. Auto-instrument LLM clients if requested
    if auto_instrument:
        _try_auto_instrument()

    logger.info(
        "agent_sentinel configured: platform_url=%s agent_id=%s run_id=%s",
        platform_url,
        agent_id,
        run_id,
    )


def flush() -> None:
    """
    Flush pending telemetry and stop all background threads.

    Call at the end of a run (or rely on atexit — the sync module registers
    an atexit handler automatically).
    """
    from .sync import flush_and_stop
    from .policy import PolicyEngine

    flush_and_stop()

    try:
        PolicyEngine.stop_remote_sync()
    except Exception:
        pass


def _try_auto_instrument() -> None:
    """Best-effort LLM auto-instrumentation — never raises."""
    try:
        from .integrations.llm import instrument_openai
        instrument_openai()
        logger.debug("OpenAI auto-instrumentation enabled")
    except Exception:
        pass

    try:
        from .integrations.llm import instrument_anthropic
        instrument_anthropic()
        logger.debug("Anthropic auto-instrumentation enabled")
    except Exception:
        pass
