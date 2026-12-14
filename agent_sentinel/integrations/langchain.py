"""
Robust LangChain Integration for AgentSentinel.

This module provides a callback handler that automatically tracks LangChain
chains, agents, and tool usage with cost tracking and active policy enforcement.

Features:
- Active Policy Enforcement: Blocks tools/LLMs if budget exceeded or policy violated
- Intervention Recording: Tracks blocked/modified actions for dashboard visibility
- Async Support: Fully compatible with async LangChain agents
- Context Propagation: Maintains agent identity and budget across nested chains

Usage:
    from langchain.chat_models import ChatOpenAI
    from langchain.agents import initialize_agent, Tool
    from agent_sentinel.integrations.langchain import SentinelCallbackHandler
    
    # Create callback handler with policy enforcement
    sentinel_handler = SentinelCallbackHandler(
        run_name="my_agent_run",
        track_costs=True,
        enforce_policies=True  # Enable active blocking
    )
    
    # Use with LangChain
    llm = ChatOpenAI(temperature=0, callbacks=[sentinel_handler])
    
    # Or with agents
    agent = initialize_agent(
        tools=tools,
        llm=llm,
        agent="zero-shot-react-description",
        callbacks=[sentinel_handler]
    )
    
    result = agent.run("What's the weather in SF?")
"""
from __future__ import annotations

import asyncio
import functools
import logging
import time
from typing import Any
from collections.abc import Sequence
from uuid import UUID

from ..cost import CostTracker
from ..ledger import Ledger
from ..policy import PolicyEngine
from ..intervention import InterventionTracker, InterventionType, InterventionOutcome
from ..errors import AgentSentinelError, BudgetExceededError, PolicyViolationError, EvidenceViolationError

# Try new LangChain imports first (langchain-core), then fall back to old imports
try:
    from langchain_core.callbacks import BaseCallbackHandler
    from langchain_core.agents import AgentAction, AgentFinish
    from langchain_core.outputs import LLMResult
    _LANGCHAIN_AVAILABLE = True
except ImportError:
    try:
        from langchain.callbacks.base import BaseCallbackHandler
        from langchain.schema import AgentAction, AgentFinish, LLMResult
        _LANGCHAIN_AVAILABLE = True
    except ImportError:
        # Provide stub if LangChain not installed
        BaseCallbackHandler = object  # type: ignore
        _LANGCHAIN_AVAILABLE = False

try:
    from ..integrations.pricing import calculate_token_cost, normalize_model_name
except ImportError:
    # Fallback if pricing module not available
    def calculate_token_cost(*args, **kwargs):  # type: ignore
        return 0.0, False
    
    def normalize_model_name(model: str) -> str:  # type: ignore
        return model

logger = logging.getLogger("agent_sentinel.integrations.langchain")


def _remediation_payload_of(error) -> dict | None:
    """
    Structured guidance for a blocked action, or None if the error carries none.

    Mirrors guard.py so a deny-list, allowlist, rate-limit or budget block
    raised through this integration reaches the platform with a reason_code
    instead of a blank reason.
    """
    remediation = getattr(error, "remediation", None)
    return remediation.to_dict() if remediation is not None else None




def _enforcement_only(fn):
    """
    Let only policy-enforcement errors escape a callback.

    The handler sets ``raise_error = True`` so LangChain does not swallow a
    block. That makes every exception in a callback propagate, including ones
    from tracking code (odd ``serialized``/``output`` shapes, ledger writes).
    Those are telemetry and must never break the user's chain, so they are
    logged here and only AgentSentinelError (budget, policy, evidence) escapes.
    """

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except AgentSentinelError:
            raise
        except Exception:
            logger.exception("SentinelCallbackHandler.%s failed; ignored", fn.__name__)
            return None

    return wrapper


class SentinelCallbackHandler(BaseCallbackHandler):
    """
    Active Sentinel Handler for LangChain.
    
    Features:
    1. Authorization: Blocks tools/LLMs if budget exceeded or policy violated
    2. Accounting: Tracks token costs and logs to Ledger
    3. Audit: Records 'Interventions' when actions are blocked
    4. Async Support: Works with both sync and async LangChain agents (LangChain handles async automatically)
    
    Automatically tracks:
    - LLM calls with token usage and costs
    - Tool/action executions
    - Chain starts/ends
    - Agent actions
    - Errors and retries
    
    Args:
        run_name: Optional name for this run (for grouping in dashboard)
        track_costs: Whether to automatically track LLM costs (default True)
        track_tools: Whether to track tool/action calls (default True)
        auto_log: Whether to automatically log to ledger (default True)
        enforce_policies: Enable active blocking based on policies (default True)
        tags: Optional tags to apply to all tracked actions
    """
    
    # LangChain's callback manager logs and swallows an exception raised by a
    # handler unless the handler sets raise_error. Without it a blocked tool or
    # LLM call is reported and then runs anyway.
    raise_error = True

    def __init__(
        self,
        run_name: str | None = None,
        track_costs: bool = True,
        track_tools: bool = True,
        auto_log: bool = True,
        enforce_policies: bool = True,
        tags: list[str] | None = None,
    ):
        """Initialize the callback handler."""
        if not _LANGCHAIN_AVAILABLE:
            raise ImportError(
                "LangChain is not installed. "
                "Install it with: pip install langchain"
            )
        
        super().__init__()
        self.run_name = run_name or f"langchain_run_{int(time.time())}"
        self.track_costs = track_costs
        self.track_tools = track_tools
        self.auto_log = auto_log
        self.enforce_policies = enforce_policies
        self.tags = tags or ["langchain"]
        
        # Track call times, counts, and tool names
        self._call_times: dict[str, float] = {}
        self._call_counts: dict[str, int] = {}
        self._tool_names: dict[str, str] = {}  # run_id -> tool_name
        
        # Session tracking
        self._session_start = time.time()
        
        logger.info(
            f"SentinelCallbackHandler initialized for run: {self.run_name} "
            f"(policy enforcement: {self.enforce_policies})"
        )
    
    # =========================================================================
    # 1. Active Policy Enforcement (The "Visa Check")
    # =========================================================================
    
    def _enforce_policy(
        self,
        action_name: str,
        cost: float,
        metadata: dict[str, Any],
        hold_for_approval: bool = False,
    ) -> None:
        """
        Helper to check policy and record interventions if blocked.
        
        This is the "pre-authorization" step - like a credit card terminal
        checking funds before dispensing cash.
        
        For LLM calls where we don't know the exact cost yet, we check if we're
        already at or over the budget limit.
        
        Args:
            action_name: Name of the action to check
            cost: Estimated cost of the action (may be 0 for unknown costs)
            metadata: Additional context for the action
        
        Raises:
            BudgetExceededError: If budget would be exceeded
            PolicyViolationError: If action violates policy
        """
        if not self.enforce_policies:
            return
        
        try:
            # For LLM calls with unknown cost (cost=0), check if we're already over budget
            # This prevents starting an LLM call when we have no budget left
            if cost == 0.0 and action_name == "llm_call":
                config = PolicyEngine.get_config()
                if config and config.run_budget is not None:
                    current_run = CostTracker.get_run_total()
                    if current_run >= config.run_budget:
                        raise BudgetExceededError(
                            f"Run budget already exceeded: {current_run:.4f} >= {config.run_budget:.4f} USD. "
                            f"Cannot start new LLM call.",
                            spent=current_run,
                            limit=config.run_budget,
                            budget_type="run"
                        )
            
            # The Authorization Step - check if action is allowed
            PolicyEngine.check_action(action_name, cost)

            if hold_for_approval and PolicyEngine.requires_approval(action_name, cost):
                raise PolicyViolationError(
                    f"Action '{action_name}' requires human approval and was held "
                    "before running. This callback handler cannot wait for an "
                    "approval; route the tool through SentinelToolExecutor or "
                    "@guarded_action to request one.",
                    action_name=action_name,
                )

        except (BudgetExceededError, PolicyViolationError) as e:
            # The "Transaction Declined" Step
            logger.warning(f"Sentinel Blocked Action '{action_name}': {e}")

            # Determine intervention type based on error
            if isinstance(e, EvidenceViolationError):
                intervention_type = InterventionType.MISSING_EVIDENCE
                remediation_payload = e.remediation.to_dict()
            elif isinstance(e, BudgetExceededError):
                intervention_type = InterventionType.BUDGET_EXCEEDED
                remediation_payload = _remediation_payload_of(e)
            else:
                intervention_type = InterventionType.HARD_BLOCK
                remediation_payload = _remediation_payload_of(e)

            InterventionTracker.record(
                intervention_type=intervention_type,
                outcome=InterventionOutcome.BLOCKED,
                action_name=action_name,
                estimated_cost=cost,
                reason=str(e),
                original_inputs=metadata,
                risk_level="high",
                run_id=self.run_name,
                remediation_payload=remediation_payload,
            )

            # Stop LangChain Execution - re-raise the error
            raise e
    
    # =========================================================================
    # 2. Sync Handlers (For standard Agents)
    # =========================================================================
    
    @_enforcement_only
    def on_llm_start(
        self,
        serialized: dict[str, Any],
        prompts: list[str],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Run when LLM starts running. Enforces policy before execution."""
        self._call_times[str(run_id)] = time.perf_counter()
        
        model_name = (serialized or {}).get("name", "unknown_model")
        
        # AUTHORIZE: Check if LLM call is allowed before making the API call
        # We don't know exact cost yet, but we check if we're already over budget
        self._enforce_policy(
            action_name="llm_call", 
            cost=0.0,  # Actual cost will be tracked in on_llm_end
            metadata={
                "model": model_name,
                "run_id": str(run_id),
                "parent_run_id": str(parent_run_id) if parent_run_id else None,
                "prompt_count": len(prompts),
            }
        )
        
        logger.debug(f"LLM authorized and started: {model_name} (run_id: {run_id})")
    
    @_enforcement_only
    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        """Run when LLM ends running."""
        duration = 0.0
        if str(run_id) in self._call_times:
            start_time = self._call_times.pop(str(run_id))
            duration = time.perf_counter() - start_time
        
        if not self.track_costs:
            return
        
        # Extract token usage and calculate costs
        llm_output = response.llm_output or {}
        token_usage = llm_output.get("token_usage", {})
        
        if not token_usage:
            logger.debug(f"No token usage info for run_id: {run_id}")
            return
        
        prompt_tokens = token_usage.get("prompt_tokens", 0)
        completion_tokens = token_usage.get("completion_tokens", 0)
        total_tokens = token_usage.get("total_tokens", 0)
        
        # Get model name
        model_name = llm_output.get("model_name", "unknown")
        model_name = normalize_model_name(model_name)
        
        # Calculate cost based on token usage
        cost, pricing_found = calculate_token_cost(
            model=model_name,
            input_tokens=prompt_tokens,
            output_tokens=completion_tokens,
        )
        
        if not pricing_found:
            logger.warning(
                f"No pricing data found for model: {model_name}. "
                f"Cost tracking will be $0.00"
            )
        
        # Track in CostTracker
        action_name = f"llm_call:{model_name}"
        CostTracker.add_cost(action_name, cost)
        
        # Log to ledger if enabled
        if self.auto_log:
            combined_tags = list(self.tags) + (tags or [])
            combined_tags.append(f"model:{model_name}")
            
            Ledger.log(
                action=action_name,
                status="completed",
                cost_usd=cost,
                duration_ns=int(duration * 1e9),
                metadata={
                    "run_name": self.run_name,
                    "run_id": str(run_id),
                    "parent_run_id": str(parent_run_id) if parent_run_id else None,
                    "model": model_name,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": total_tokens,
                    "pricing_found": pricing_found,
                },
                tags=combined_tags,
            )
        
        logger.info(
            f"LLM call completed: {model_name} | "
            f"Tokens: {total_tokens} | Cost: ${cost:.6f} | "
            f"Duration: {duration:.2f}s"
        )
    
    @_enforcement_only
    def on_llm_error(
        self,
        error: Exception | KeyboardInterrupt,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        """Run when LLM errors."""
        duration = 0.0
        if str(run_id) in self._call_times:
            start_time = self._call_times.pop(str(run_id))
            duration = time.perf_counter() - start_time
        
        if self.auto_log:
            combined_tags = list(self.tags) + (tags or [])
            combined_tags.append("error")
            
            Ledger.log(
                action=f"llm_call:error",
                status="failed",
                cost_usd=0.0,
                duration_ns=int(duration * 1e9),
                metadata={
                    "run_name": self.run_name,
                    "run_id": str(run_id),
                    "parent_run_id": str(parent_run_id) if parent_run_id else None,
                    "error": str(error),
                    "error_type": type(error).__name__,
                },
                tags=combined_tags,
            )
        
        logger.error(f"LLM error (run_id: {run_id}): {error}")
    
    @_enforcement_only
    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Run when tool starts running. Enforces policy before execution."""
        if not self.track_tools:
            return
        
        self._call_times[str(run_id)] = time.perf_counter()
        
        tool_name = (serialized or {}).get("name", "unknown_tool")
        self._tool_names[str(run_id)] = tool_name

        # AUTHORIZE: Check if tool is allowed before running
        # Tools usually cost $0, but budget might check count or deny specific tools
        self._enforce_policy(
            action_name=tool_name, 
            cost=0.0,
            metadata={
                "input": str(input_str)[:200] if input_str else None,  # Truncate for safety
                "tool": tool_name,
                "run_id": str(run_id),
                "parent_run_id": str(parent_run_id) if parent_run_id else None,
            },
            hold_for_approval=True,
        )
        
        logger.debug(f"Tool authorized and started: {tool_name} (run_id: {run_id})")
    
    @_enforcement_only
    def on_tool_end(
        self,
        output: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        """Run when tool ends running."""
        if not self.track_tools:
            return

        duration = 0.0
        if str(run_id) in self._call_times:
            start_time = self._call_times.pop(str(run_id))
            duration = time.perf_counter() - start_time

        # Record evidence if this tool is configured as evidence-producing
        if self.enforce_policies:
            config = PolicyEngine.get_config()
            if config and config.evidence_actions:
                tool_name = self._tool_names.pop(str(run_id), "unknown_tool")
                if tool_name in config.evidence_actions:
                    from ..evidence import EvidenceTracker
                    EvidenceTracker.record_evidence(tool_name)

        if self.auto_log:
            combined_tags = list(self.tags) + (tags or [])
            combined_tags.append("tool")

            Ledger.log(
                action="tool_call",
                status="completed",
                cost_usd=0.0,  # Tools don't have inherent cost
                duration_ns=int(duration * 1e9),
                metadata={
                    "run_name": self.run_name,
                    "run_id": str(run_id),
                    "parent_run_id": str(parent_run_id) if parent_run_id else None,
                    "output_preview": str(output)[:200] if output else None,
                },
                tags=combined_tags,
            )

        logger.debug(f"Tool completed (run_id: {run_id}) in {duration:.2f}s")
    
    @_enforcement_only
    def on_tool_error(
        self,
        error: Exception | KeyboardInterrupt,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        """Run when tool errors."""
        if not self.track_tools:
            return
        
        duration = 0.0
        if str(run_id) in self._call_times:
            start_time = self._call_times.pop(str(run_id))
            duration = time.perf_counter() - start_time
        
        if self.auto_log:
            combined_tags = list(self.tags) + (tags or [])
            combined_tags.extend(["tool", "error"])
            
            Ledger.log(
                action="tool_call:error",
                status="failed",
                cost_usd=0.0,
                duration_ns=int(duration * 1e9),
                metadata={
                    "run_name": self.run_name,
                    "run_id": str(run_id),
                    "parent_run_id": str(parent_run_id) if parent_run_id else None,
                    "error": str(error),
                    "error_type": type(error).__name__,
                },
                tags=combined_tags,
            )
        
        logger.error(f"Tool error (run_id: {run_id}): {error}")
    
    @_enforcement_only
    def on_agent_action(
        self,
        action: AgentAction,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        """Run when agent takes an action."""
        if not self.track_tools:
            return
        
        logger.debug(
            f"Agent action: {action.tool} with input: {action.tool_input}"
        )
    
    @_enforcement_only
    def on_agent_finish(
        self,
        finish: AgentFinish,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        """Run when agent finishes."""
        logger.debug(f"Agent finished (run_id: {run_id})")
    
    @_enforcement_only
    def on_chain_start(
        self,
        serialized: dict[str, Any],
        inputs: dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Run when chain starts."""
        self._call_times[str(run_id)] = time.perf_counter()
        
        chain_type = (serialized or {}).get("name", "unknown_chain")
        logger.debug(f"Chain started: {chain_type} (run_id: {run_id})")
    
    @_enforcement_only
    def on_chain_end(
        self,
        outputs: dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        """Run when chain ends."""
        duration = 0.0
        if str(run_id) in self._call_times:
            start_time = self._call_times.pop(str(run_id))
            duration = time.perf_counter() - start_time
        
        logger.debug(f"Chain completed (run_id: {run_id}) in {duration:.2f}s")
    
    @_enforcement_only
    def on_chain_error(
        self,
        error: Exception | KeyboardInterrupt,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        """Run when chain errors."""
        duration = 0.0
        if str(run_id) in self._call_times:
            start_time = self._call_times.pop(str(run_id))
            duration = time.perf_counter() - start_time
        
        logger.error(f"Chain error (run_id: {run_id}): {error}")
    
    # =========================================================================
    # 3. Utility Methods
    # =========================================================================
    
    def get_run_summary(self) -> dict[str, Any]:
        """
        Get a summary of the current run.
        
        Returns:
            Dict with run statistics including costs and counts
        """
        session_duration = time.time() - self._session_start
        cost_snapshot = CostTracker.get_snapshot()
        
        return {
            "run_name": self.run_name,
            "session_duration_seconds": session_duration,
            "total_cost_usd": cost_snapshot["session_total"],
            "run_cost_usd": cost_snapshot["run_total"],
            "action_counts": cost_snapshot["action_counts"],
            "action_costs": cost_snapshot["action_costs"],
        }


# Convenience function for quick setup
def create_sentinel_handler(
    run_name: str | None = None,
    **kwargs: Any,
) -> SentinelCallbackHandler:
    """
    Create a SentinelCallbackHandler with sensible defaults.
    
    Args:
        run_name: Optional name for this run
        **kwargs: Additional arguments passed to SentinelCallbackHandler
    
    Returns:
        Configured SentinelCallbackHandler instance
    """
    return SentinelCallbackHandler(run_name=run_name, **kwargs)


