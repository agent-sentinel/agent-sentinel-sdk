"""
Guard Module: Decorator for wrapping agent actions with telemetry and cost tracking.

Phase 1 Implementation:
- Time tracking using time.perf_counter_ns() for high precision
- Try/except logic for proper error handling and fail-open behavior
- Local ledger writing without any network dependencies

Phase 2 Implementation:
- Cost tracking integration
- Policy engine checks before execution
- Budget enforcement with BudgetExceededError

Phase 4 Implementation:
- Replay mode support for mocking function execution
- Returns recorded outputs when in replay mode
- Detects input divergence during replay
"""
from __future__ import annotations

import functools
import inspect
import time
import logging
from datetime import datetime
from typing import Any, Literal
from collections.abc import Callable

from .ledger import Ledger
from .cost import CostTracker
from .policy import PolicyEngine
from .context import ExecutionContext
from .errors import ActionNotExecuted, ApprovalPendingError, BudgetExceededError, PolicyViolationError, EvidenceViolationError
from .approval import ApprovalClient, _WAIT_FOR_APPROVAL, waits_for_approval
from .value import call_value, validate_value_declaration
from .evidence_reporting import grounded_args, judgment_inputs, report_evidence_async, report_evidence_sync
from .redaction import redact_inputs, ledger_input_capture_enabled

logger = logging.getLogger("agent_sentinel")


class _PlatformApprovalAdapter:
    """Adapts approval.ApprovalResponse to the interface expected by _record_approval_intervention."""

    def __init__(self, platform_resp):
        from .compliance import ApprovalStatus as ComplianceApprovalStatus
        # Map status
        status_str = platform_resp.status.value if hasattr(platform_resp.status, "value") else str(platform_resp.status)
        try:
            self.status = ComplianceApprovalStatus(status_str)
        except ValueError:
            self.status = ComplianceApprovalStatus.PENDING
        self.approver_email = platform_resp.decided_by_email
        self.approver_id = platform_resp.decided_by_email
        self.approved_at = platform_resp.decided_at
        self.notes = platform_resp.decision_notes


def _reason_code_to_intervention() -> dict:
    """
    Map a RemediationPayload reason_code to an InterventionType.

    Built lazily so intervention.py stays imported inside the recording
    functions rather than becoming a load-time import cycle.
    """
    from .intervention import InterventionType

    return {
        "RATE_LIMITED": InterventionType.RATE_LIMITED,
        "BUDGET_EXCEEDED": InterventionType.BUDGET_EXCEEDED,
        "DENIED_ACTION": InterventionType.HARD_BLOCK,
        "NOT_IN_ALLOWLIST": InterventionType.HARD_BLOCK,
        "POLICY_NOT_CONFIGURED": InterventionType.HARD_BLOCK,
        "EVALUATION_ERROR": InterventionType.HARD_BLOCK,
        "MISSING_EVIDENCE": InterventionType.MISSING_EVIDENCE,
        "STALE_EVIDENCE": InterventionType.MISSING_EVIDENCE,
        "ARGUMENT_CONSTRAINT_VIOLATED": InterventionType.MISSING_EVIDENCE,
        "UNGROUNDED_ARGUMENT": InterventionType.MISSING_EVIDENCE,
        # Built-in guardrails.
        "PII_DETECTED": InterventionType.PII_BLOCKED,
        "CONTENT_MODERATED": InterventionType.CONTENT_BLOCKED,
        "LOOP_DETECTED": InterventionType.LOOP_DETECTED,
    }


def _reason_code_of(error) -> str | None:
    """
    Read the structured reason code wherever it lives.

    Guardrails put it at details["reason_code"]; policy errors also expose it
    on .remediation. Checking both keeps one dispatch path for all of them.
    """
    remediation = getattr(error, "remediation", None)
    code = getattr(remediation, "reason_code", None)
    if code:
        return code
    details = getattr(error, "details", None)
    return details.get("reason_code") if isinstance(details, dict) else None


def _record_policy_intervention(
    action_name: str,
    cost: float,
    error: Exception,
    args: tuple,
    kwargs: dict
) -> None:
    """
    Record an intervention when a policy blocks an action.
    
    This is the core value proposition - tracking where Sentinel said "no".
    """
    from .intervention import InterventionTracker, InterventionType, InterventionOutcome

    # Determine intervention type
    if isinstance(error, BudgetExceededError):
        intervention_type = InterventionType.BUDGET_EXCEEDED
        reason = str(error)
        blast_radius = {
            "funds_protected": error.limit,
            "cost_prevented": cost,
        }
    else:
        # PolicyViolationError - could be deny list, rate limit, PII/moderation/loop, etc.
        # Dispatch on the structured reason_code rather than sniffing the
        # human-readable message: rewording a message must not silently
        # reclassify every rate-limit block as a hard block.
        intervention_type = _reason_code_to_intervention().get(
            _reason_code_of(error), InterventionType.HARD_BLOCK
        )
        reason = str(error)
        blast_radius = {"funds_protected": cost}

    # Build structured context for guardrail-type-specific UI rendering.
    # Versioned payload so the console can dispatch to a typed detail panel
    # instead of rendering generic intervention text.
    context: dict[str, Any] | None = None
    if isinstance(error, PolicyViolationError) and isinstance(error.details, dict):
        details = error.details
        reason_code = details.get("reason_code")
        if reason_code == "PII_DETECTED":
            context = {
                "guardrail_schema_version": 1,
                "guardrail": "pii",
                "matches": details.get("matches", []),
                "categories": details.get("categories", []),
                "fields": details.get("fields", []),
            }
        elif reason_code == "CONTENT_MODERATED":
            context = {
                "guardrail_schema_version": 1,
                "guardrail": "moderation",
                "categories": details.get("categories", []),
                "fields": details.get("fields", []),
                "results": details.get("results", []),
            }
        elif reason_code == "LOOP_DETECTED":
            detection = details.get("detection", {}) or {}
            context = {
                "guardrail_schema_version": 1,
                "guardrail": "loop",
                "arg_hash": detection.get("arg_hash"),
                "occurrences": detection.get("count") or details.get("prior_attempts"),
                "window_seconds": detection.get("window_seconds"),
                "break_out_hint": detection.get("break_out_hint") or details.get("retry_guidance"),
            }

    # Get current context for attribution
    ctx = ExecutionContext.current()

    # Record the intervention
    InterventionTracker.record(
        intervention_type=intervention_type,
        outcome=InterventionOutcome.BLOCKED,
        action_name=action_name,
        estimated_cost=cost,
        reason=reason,
        blast_radius=blast_radius,
        original_inputs={"args": args, "kwargs": kwargs},
        agent_id=ctx.agent_id if ctx else None,
        run_id=ctx.run_id if ctx else None,
        task_id=ctx.task_id if ctx else None,
        mission_id=ctx.mission_id if ctx else None,
        risk_level="high" if cost > 1.0 else "medium",
        context=context,
        # Forward the structured payload so deny-list, allowlist, rate-limit
        # and budget blocks carry a reason_code and guidance into the platform,
        # the same way evidence blocks already do.
        remediation_payload=(
            error.remediation.to_dict()
            if getattr(error, "remediation", None) is not None
            else None
        ),
    )


def _record_approval_intervention(
    action_name: str,
    cost: float,
    approval_response: Any,
    args: tuple,
    kwargs: dict
) -> None:
    """
    Record an intervention when an action requires approval.
    
    This tracks escalations - where Sentinel paused and asked a human.
    """
    from .intervention import InterventionTracker, InterventionType, InterventionOutcome
    from .compliance import ApprovalStatus

    # Get current context for attribution
    ctx = ExecutionContext.current()

    # Determine outcome based on approval status
    if approval_response.status == ApprovalStatus.APPROVED:
        outcome = InterventionOutcome.APPROVED_AFTER_REVIEW
        actual_cost = cost  # Action was executed
        reason = f"Action required approval and was approved by {approval_response.approver_email or 'human reviewer'}"
    elif approval_response.status == ApprovalStatus.REJECTED:
        outcome = InterventionOutcome.REJECTED_AFTER_REVIEW
        actual_cost = 0.0
        reason = f"Action required approval and was rejected by {approval_response.approver_email or 'human reviewer'}"
    else:
        outcome = InterventionOutcome.ESCALATED
        actual_cost = 0.0
        reason = f"Action required approval, status: {approval_response.status}"

    # Calculate blast radius - cost prevented if rejected
    blast_radius = {"funds_protected": cost if outcome == InterventionOutcome.REJECTED_AFTER_REVIEW else 0.0}

    # Record the intervention
    InterventionTracker.record(
        intervention_type=InterventionType.APPROVAL_REQUIRED,
        outcome=outcome,
        action_name=action_name,
        estimated_cost=cost,
        actual_cost=actual_cost,
        reason=reason,
        blast_radius=blast_radius,
        original_inputs={"args": args, "kwargs": kwargs},
        agent_id=ctx.agent_id if ctx else None,
        run_id=ctx.run_id if ctx else None,
        task_id=ctx.task_id if ctx else None,
        mission_id=ctx.mission_id if ctx else None,
        risk_level="medium",
        context={
            "approver_email": approval_response.approver_email,
            "approved_at": str(approval_response.approved_at) if approval_response.approved_at else None,
            "notes": approval_response.notes,
        }
    )


def _record_evidence_intervention(
    action_name: str,
    cost: float,
    error: EvidenceViolationError,
    args: tuple,
    kwargs: dict,
) -> None:
    """Record an intervention when an action is blocked due to missing evidence."""
    from .intervention import InterventionTracker, InterventionType, InterventionOutcome

    ctx = ExecutionContext.current()

    InterventionTracker.record(
        intervention_type=InterventionType.MISSING_EVIDENCE,
        outcome=InterventionOutcome.BLOCKED,
        action_name=action_name,
        estimated_cost=cost,
        reason=str(error),
        blast_radius={"funds_protected": cost},
        original_inputs={"args": args, "kwargs": kwargs},
        agent_id=ctx.agent_id if ctx else None,
        run_id=ctx.run_id if ctx else None,
        task_id=ctx.task_id if ctx else None,
        mission_id=ctx.mission_id if ctx else None,
        risk_level="medium",
        remediation_payload=error.remediation.to_dict(),
    )


def _resolve_idempotency_key(
    key: Any,
    args: tuple,
    kwargs: dict,
) -> str | None:
    """
    Resolve an idempotency key argument on @guarded_action.

    Accepts:
      - None -> returns None (idempotency disabled)
      - str  -> returned as-is (static key)
      - callable(*args, **kwargs) -> invoked; returned value stringified

    Failures in the callable are swallowed (we never break user execution
    because of a bad key factory); None is returned in that case.
    """
    if key is None:
        return None
    if isinstance(key, str):
        return key or None
    if callable(key):
        try:
            resolved = key(*args, **kwargs)
        except Exception:
            return None
        return str(resolved) if resolved else None
    # Anything else: try to stringify.
    return str(key) or None


def _record_idempotency_intervention(
    action_name: str,
    key: str,
    cost: float,
    args: tuple,
    kwargs: dict,
    first_seen_at: datetime,
    ttl_seconds: float,
) -> None:
    """Record an intervention when a cached idempotency result is returned."""
    from .intervention import InterventionTracker, InterventionType, InterventionOutcome
    ctx = ExecutionContext.current()
    InterventionTracker.record(
        intervention_type=InterventionType.IDEMPOTENT_REPLAY,
        outcome=InterventionOutcome.MODIFIED,  # action was replaced with cached result
        action_name=action_name,
        estimated_cost=cost,
        actual_cost=0.0,
        reason=f"Idempotency key {key!r} was seen previously; returning cached result",
        blast_radius={"funds_protected": cost},
        original_inputs={"args": args, "kwargs": kwargs},
        agent_id=ctx.agent_id if ctx else None,
        run_id=ctx.run_id if ctx else None,
        task_id=ctx.task_id if ctx else None,
        mission_id=ctx.mission_id if ctx else None,
        risk_level="low",
        context={
            "guardrail_schema_version": 1,
            "guardrail": "idempotency",
            "key": key,
            "first_seen_at": first_seen_at.isoformat(),
            "ttl_seconds": ttl_seconds,
            "cost_saved_usd": cost,
        },
    )


def guarded_action(
    name: str | None = None,
    cost_usd: float = 0.0,
    tags: list[str] | None = None,
    requires_human_approval: bool = False,
    approval_description: str | None = None,
    agent_id: str | None = None,
    task_id: str | None = None,
    mission_id: str | None = None,
    produces_evidence: bool = False,
    is_commit: bool = False,
    requires: list[str] | None = None,
    argument_constraints: dict | None = None,
    evidence_max_age_seconds: int | None = None,
    grounding_rules: dict | None = None,
    risk_level: str | None = None,
    idempotency_key: Any | None = None,
    idempotency_ttl_seconds: float | None = None,
    fail_closed: bool | None = None,
    impact: Literal["read", "low", "medium", "high"] = "medium",
    value_field: str | None = None,
    currency: str | None = None,
    wait_for_approval: bool = True,
):
    """
    Decorator to wrap an agent action (tool call, API request) with
    telemetry, cost tracking, and policy enforcement.
    
    Phase 1: Local Loop
    - Records timing information (start/end using perf_counter_ns)
    - Captures exceptions and re-raises them (fail-open behavior)
    - Writes to local ledger file
    - Works completely offline (no internet required)
    
    Phase 5: EU Compliance Foundation
    - Human-in-the-loop approval workflow (requires_human_approval=True)
    - Compliance metadata tracking for EU AI Act Article 14
    - Enterprise Tier feature foundation
    
    Usage:
        @guarded_action(name="send_email", cost_usd=0.005, tags=["email"])
        def send_email(to, body):
            # Your implementation
            pass
            
        @guarded_action(name="search_api", cost_usd=0.02)
        async def search_api(query):
            # Your async implementation
            pass
        
        # EU Compliance: Require human approval (Enterprise Tier)
        @guarded_action(
            name="transfer_funds",
            cost_usd=0.10,
            requires_human_approval=True,
            approval_description="Transfer funds from user account"
        )
        def transfer_funds(from_account, to_account, amount):
            # This will pause and wait for human approval
            pass
    
    Args:
        name: Optional custom name for the action (defaults to function name)
        cost_usd: Cost in USD for this action (default 0.0)
        tags: Optional list of tags for categorization
        requires_human_approval: If True, pauses execution and requests human approval (Enterprise)
        approval_description: Human-readable description shown in approval request
        fail_closed: Per-action enforcement override, forwarded to the kill
            switch check and PolicyEngine.check_and_reserve(). True forces
            "fail_closed" for this action; False forces "fail_open"; None
            (default) defers to PolicyEngine.get_enforcement_mode()
            (set_enforcement_mode() / AGENT_SENTINEL_ENFORCEMENT / default,
            which is "fail_closed_writes" as of 0.4.0).
        impact: Declared impact of this action: "read", "low", "medium"
            (default), or "high". Sent to the platform in the ledger/ingest
            entry, and consulted locally by PolicyEngine whenever it cannot
            vouch for the action (unconfigured, unreachable with no cache,
            or an evaluation error) under the default "fail_closed_writes"
            mode: "medium"/"high" block with NoPolicyForWriteError,
            "read"/"low" proceed with a warning. Declare read-only actions
            with impact="read" or "low" so they keep working without a
            policy loaded.
        value_field: Dotted path to the amount this action moves, e.g.
            "amount" or "order.lines.0.total". The first segment names a
            parameter; an all-digit segment indexes a list, any other a dict
            key. Must be set together with ``currency``. The amount is sent to
            the gateway as a plain decimal string, and the action fails closed
            whatever the enforcement mode: an unreadable amount, an
            unconfigured or unreachable gateway, or a value deny raises
            ValueDeniedError (or PolicyViolationError for transport errors).
        currency: ISO 4217 code (three uppercase letters) of ``value_field``.
        wait_for_approval: When True (default), an action that needs human
            approval blocks until a decision or timeout. When False the
            approval request is still created, but the call does not wait:
            it raises ApprovalPendingError carrying the approval request id
            (or none when no request exists). Timeouts, rejections, expiries
            and redeem failures raise as before. For callers that must answer
            at once, such as voice agents.

    Raises:
        ValueError: at decoration time when only one of value_field and
            currency is set, or either is malformed.

    Returns:
        Decorated function that records telemetry to local ledger
    """
    validate_value_declaration(value_field, currency)

    def decorator(func: Callable[..., Any]):
        action_name = name or func.__name__
        description = approval_description or f"Execute {action_name}"
        
        # Detect if the user's function is async (coroutine) or sync
        is_async = inspect.iscoroutinefunction(func)

        @functools.wraps(func)
        async def async_wrapper(*args, **kwargs):
            token = None if wait_for_approval else _WAIT_FOR_APPROVAL.set(False)
            try:
                return await _execute_async(
                    func, action_name, cost_usd, tags,
                    requires_human_approval, description,
                    agent_id, task_id, mission_id,
                    produces_evidence, is_commit, requires,
                    argument_constraints, evidence_max_age_seconds,
                    grounding_rules, risk_level,
                    idempotency_key, idempotency_ttl_seconds,
                    fail_closed, impact,
                    value_field, currency,
                    *args, **kwargs
                )
            finally:
                if token is not None:
                    _WAIT_FOR_APPROVAL.reset(token)

        @functools.wraps(func)
        def sync_wrapper(*args, **kwargs):
            token = None if wait_for_approval else _WAIT_FOR_APPROVAL.set(False)
            try:
                return _execute_sync(
                    func, action_name, cost_usd, tags,
                    requires_human_approval, description,
                    agent_id, task_id, mission_id,
                    produces_evidence, is_commit, requires,
                    argument_constraints, evidence_max_age_seconds,
                    grounding_rules, risk_level,
                    idempotency_key, idempotency_ttl_seconds,
                    fail_closed, impact,
                    value_field, currency,
                    *args, **kwargs
                )
            finally:
                if token is not None:
                    _WAIT_FOR_APPROVAL.reset(token)

        wrapper = async_wrapper if is_async else sync_wrapper
        # Tag for discovery by sentinel_tool and auto_register_tools
        wrapper._sentinel_guarded = True  # type: ignore[attr-defined]
        wrapper._sentinel_config = {  # type: ignore[attr-defined]
            "name": action_name,
            "cost_usd": cost_usd,
            "tags": tags,
            "produces_evidence": produces_evidence,
            "is_commit": is_commit,
            "requires": requires,
            "argument_constraints": argument_constraints,
            "evidence_max_age_seconds": evidence_max_age_seconds,
            "grounding_rules": grounding_rules,
            "impact": impact,
            "value_field": value_field,
            "currency": currency,
        }
        return wrapper

    return decorator


async def _execute_async(
    func: Callable,
    action_name: str,
    cost: float,
    tags: list[str] | None,
    requires_approval: bool,
    approval_description: str,
    agent_id: str | None,
    task_id: str | None,
    mission_id: str | None,
    produces_evidence: bool,
    is_commit: bool,
    requires: list[str] | None,
    argument_constraints: dict | None,
    evidence_max_age_seconds: int | None,
    grounding_rules: dict | None,
    risk_level: str | None = None,
    idempotency_key: Any | None = None,
    idempotency_ttl_seconds: float | None = None,
    fail_closed: bool | None = None,
    impact: str = "medium",
    value_field: str | None = None,
    currency: str | None = None,
    *args,
    **kwargs
):
    """
    Execute an async function with timing and error tracking.

    This handles:
    1. Pre-execution: Human approval (if required) and policy checks
    2. Execution: Await the async function with timing (or use replay)
    3. Post-execution: Record cost and telemetry (even on failure)
    """
    # Resolve attribution from ExecutionContext if not set explicitly
    agent_id = agent_id or ExecutionContext.get_agent_id()
    task_id = task_id or ExecutionContext.get_task_id()
    mission_id = mission_id or ExecutionContext.get_mission_id()

    # Phase 4: Check if replay mode is active
    from .replay import ReplayMode
    
    if ReplayMode.is_active():
        # In replay mode, return recorded output instead of executing
        replay = ReplayMode.get_active()
        if replay is None:
            raise RuntimeError("Replay mode is active but no replay instance found")
        inputs = {"args": args, "kwargs": kwargs}

        try:
            recorded_output, _inputs_match = replay.get_next_output(action_name, inputs)
            
            # Record that we replayed this action
            _safe_log(
                action_name, args, kwargs, recorded_output, None,
                cost, 0.0, "replayed", tags or [], None, agent_id, task_id, mission_id,
                impact=impact,
            )
            
            return recorded_output
            
        except Exception as e:
            # If replay fails, log and re-raise
            logger.error(f"Replay failed for '{action_name}': {e}")
            raise

    # Phase 7 A3: Idempotency lookup before policy/approval checks.
    # If the caller supplied an idempotency_key and the cache has a live
    # entry, return the cached result — skipping approval, policy, budget,
    # and execution entirely (idempotency primitive).
    _idem_key = _resolve_idempotency_key(idempotency_key, args, kwargs)
    if _idem_key is not None:
        from .guardrails.idempotency import DEFAULT_IDEMPOTENCY_CACHE, IdempotencyHit
        ctx = ExecutionContext.current()
        run_id = ctx.run_id if ctx else None
        try:
            DEFAULT_IDEMPOTENCY_CACHE.lookup(run_id, _idem_key, action_name)
        except IdempotencyHit as hit:
            _record_idempotency_intervention(
                action_name,
                _idem_key,
                cost,
                args,
                kwargs,
                first_seen_at=hit.first_seen_at,
                ttl_seconds=hit.ttl_seconds,
            )
            _safe_log(
                action_name, args, kwargs, hit.value, None,
                cost, 0.0, "idempotent_replay", tags or [],
                None, agent_id, task_id, mission_id, impact=impact,
            )
            return hit.value

    # Phase 5: Human-in-the-loop approval (EU AI Act Article 14)
    from .compliance import (
        HumanApprovalHandler, 
        ComplianceMetadata, 
        ApprovalStatus,
        set_compliance_metadata,
        clear_compliance_metadata
    )
    from .policy import GatewayClient
    
    compliance_metadata = ComplianceMetadata()
    approval_response = None
    reservation_id: str | None = None
    value_reservation_id: str | None = None
    decision_id: str | None = None

    # Kill switch check (fail-open by default: only blocks when kill is
    # confirmed; fail_closed also blocks when the check itself cannot be
    # completed — see KillSwitchClient.is_killed).
    from .kill_switch import KillSwitchClient
    if KillSwitchClient.is_configured():
        await KillSwitchClient.check_or_raise_async(
            agent_id=agent_id, run_id=ExecutionContext.get_run_id(), mission_id=mission_id,
            fail_closed=PolicyEngine.resolve_enforcement_mode(fail_closed) == "fail_closed",
        )

    # Phase 2: Hard blocks FIRST — deny lists, budgets, evidence, constraints, groundedness.
    # These take priority over human approval (no point paging a human for a blocked action).
    try:
        value_claim = (
            call_value(func, value_field, currency, args, kwargs)[0]
            if value_field is not None and currency is not None
            else None
        )
        # A value-declared action always goes to the gateway: unconfigured,
        # it fails closed there rather than falling back to the local engine.
        if GatewayClient.is_configured() or value_claim is not None:
            gw_decision = await GatewayClient.authorize_async(
                action_name=action_name,
                cost_usd=cost,
                impact=impact,
                tags=tags,
                args=args,
                kwargs=kwargs,
                agent_id=agent_id,
                run_id=ExecutionContext.get_run_id(),
                fail_closed=fail_closed,
                value=value_claim,
                grounded_args=grounded_args(action_name, func, args, kwargs),
                judgment_inputs=judgment_inputs(action_name, func, args, kwargs),
            )
            if gw_decision is not None:
                reservation_id = gw_decision.reservation_id
                value_reservation_id = gw_decision.value_reservation_id
                decision_id = gw_decision.decision_id
        else:
            PolicyEngine.check_and_reserve(
                action_name, cost, kwargs=kwargs, fail_closed=fail_closed, impact=impact
            )
    except EvidenceViolationError as e:
        logger.warning(f"Evidence requirement blocked action '{action_name}': {e}")
        _record_evidence_intervention(action_name, cost, e, args, kwargs)
        _safe_log(
            action_name, args, kwargs, None, str(e),
            cost, 0.0, "blocked", tags,
            compliance_metadata.to_dict() if compliance_metadata else None,
            agent_id, task_id, mission_id, impact=impact, value_reservation_id=value_reservation_id, value_settle="release",
        )
        clear_compliance_metadata()
        raise
    except (BudgetExceededError, PolicyViolationError) as e:
        logger.warning(f"Policy blocked action '{action_name}': {e}")
        _record_policy_intervention(action_name, cost, e, args, kwargs)
        _safe_log(
            action_name, args, kwargs, None, str(e),
            cost, 0.0, "blocked", tags,
            compliance_metadata.to_dict() if compliance_metadata else None,
            agent_id, task_id, mission_id, impact=impact, value_reservation_id=value_reservation_id, value_settle="release",
        )
        clear_compliance_metadata()
        raise

    pre_exec_logged = False
    try:
        # Decorator-level evidence requirement check
        if requires:
            from .evidence import EvidenceTracker
            all_met, missing, stale = EvidenceTracker.check_requirements(requires, evidence_max_age_seconds)
            if not all_met:
                error = EvidenceViolationError(
                    message=f"Action '{action_name}' requires prior execution of: {missing + stale}",
                    action_name=action_name,
                    missing_requirements=missing,
                    required_prior_actions=requires,
                    stale_evidence=stale,
                )
                _record_evidence_intervention(action_name, cost, error, args, kwargs)
                _safe_log(
                    action_name, args, kwargs, None, str(error),
                    cost, 0.0, "blocked", tags,
                    compliance_metadata.to_dict() if compliance_metadata else None,
                    agent_id, task_id, mission_id, impact=impact, reservation_id=reservation_id, value_reservation_id=value_reservation_id, value_settle="release",
                )
                pre_exec_logged = True
                clear_compliance_metadata()
                raise error

        # Decorator-level groundedness check
        if grounding_rules and kwargs:
            from .evidence import EvidenceTracker
            grounded, ungrounded_details = EvidenceTracker.check_groundedness(
                action_kwargs=kwargs,
                grounding_rules=grounding_rules,
                max_age_seconds=evidence_max_age_seconds,
            )
            if not grounded:
                field_names = [d["field"] for d in ungrounded_details]
                error = EvidenceViolationError(
                    message=f"Action '{action_name}' arguments not grounded in evidence: {field_names}",
                    action_name=action_name,
                    argument_violations=[
                        f"'{d['field']}' value '{d['actual_value']}' not found in {d['expected_source']}"
                        for d in ungrounded_details
                    ],
                    retry_guidance=f"Ensure these arguments match prior evidence: {field_names}",
                )
                error.remediation.reason_code = "UNGROUNDED_ARGUMENT"
                _record_evidence_intervention(action_name, cost, error, args, kwargs)
                _safe_log(
                    action_name, args, kwargs, None, str(error),
                    cost, 0.0, "blocked", tags,
                    compliance_metadata.to_dict() if compliance_metadata else None,
                    agent_id, task_id, mission_id, impact=impact, reservation_id=reservation_id, value_reservation_id=value_reservation_id, value_settle="release",
                )
                pre_exec_logged = True
                clear_compliance_metadata()
                raise error

        # Decorator-level argument constraint check
        if argument_constraints and kwargs:
            from .constraints import validate_constraints
            violations = validate_constraints(kwargs, argument_constraints)
            if violations:
                error = EvidenceViolationError(
                    message=f"Action '{action_name}' argument constraints violated: {violations}",
                    action_name=action_name,
                    argument_violations=violations,
                    retry_guidance="Fix the argument values to satisfy constraints",
                )
                error.remediation.reason_code = "ARGUMENT_CONSTRAINT_VIOLATED"
                _record_evidence_intervention(action_name, cost, error, args, kwargs)
                _safe_log(
                    action_name, args, kwargs, None, str(error),
                    cost, 0.0, "blocked", tags,
                    compliance_metadata.to_dict() if compliance_metadata else None,
                    agent_id, task_id, mission_id, impact=impact, reservation_id=reservation_id, value_reservation_id=value_reservation_id, value_settle="release",
                )
                pre_exec_logged = True
                clear_compliance_metadata()
                raise error

        # Check decorator-level approval (legacy HumanApprovalHandler)
        if requires_approval:
            if not waits_for_approval():
                # This path asks a HumanApprovalHandler in-process and creates
                # no approval request an approver could see, so there is
                # nothing to hold on. Deny rather than imply a pending request.
                raise PolicyViolationError(
                    f"Human approval for '{action_name}' cannot be awaited in this mode",
                    policy_rule="requires_human_approval",
                    action_name=action_name,
                    reason_code="APPROVAL_NOT_AWAITABLE",
                )
            compliance_metadata.requires_human_approval = True
            compliance_metadata.approval_status = ApprovalStatus.PENDING

            try:
                approval_response = await HumanApprovalHandler._class_request_approval_async(
                    action_name=action_name,
                    action_description=approval_description,
                    inputs={"args": args, "kwargs": kwargs},
                    cost=cost
                )

                compliance_metadata.approval_status = approval_response.status
                compliance_metadata.human_in_the_loop_id = approval_response.approver_id
                compliance_metadata.human_in_the_loop_email = approval_response.approver_email
                compliance_metadata.approval_timestamp = approval_response.approved_at
                compliance_metadata.approval_notes = approval_response.notes
                _record_approval_intervention(action_name, cost, approval_response, args, kwargs)

                if approval_response.status != ApprovalStatus.APPROVED:
                    logger.warning(f"Action '{action_name}' not approved: {approval_response.status}")
                    status_str = approval_response.status.value if hasattr(approval_response.status, "value") else str(approval_response.status)
                    _safe_log(
                        action_name, args, kwargs, None,
                        f"Approval {status_str}: {approval_response.notes or approval_response.status}",
                        cost, 0.0, "rejected" if status_str == "rejected" else "blocked", tags,
                        compliance_metadata.to_dict() if compliance_metadata else None,
                        agent_id, task_id, mission_id, impact=impact, reservation_id=reservation_id, value_reservation_id=value_reservation_id, value_settle="release",
                    )
                    pre_exec_logged = True
                    clear_compliance_metadata()
                    raise PolicyViolationError(
                        f"Human approval required but status is: {approval_response.status}"
                    )

            except RuntimeError as e:
                logger.error(f"Human approval required but no handler configured for '{action_name}'")
                raise PolicyViolationError(str(e))

        # Check platform policy-based approval (ApprovalClient) when not already handled by GatewayClient
        elif not GatewayClient.is_configured() and PolicyEngine.requires_approval(action_name, cost=cost, tags=tags, risk_level=risk_level):
            compliance_metadata.requires_human_approval = True
            compliance_metadata.approval_status = ApprovalStatus.PENDING

            if not ApprovalClient.is_configured():
                raise PolicyViolationError(
                    f"Platform policy requires approval for '{action_name}' but ApprovalClient is not configured. "
                    "Call ApprovalClient.configure() with platform_url and api_token."
                )

            ctx = ExecutionContext.current()
            platform_resp = await ApprovalClient.request_approval_async(
                action_name=action_name,
                action_description=approval_description,
                agent_id=agent_id or (ctx.agent_id if ctx else None),
                run_id=getattr(ctx, "run_id", None) if ctx else None,
                task_id=task_id or (ctx.task_id if ctx else None),
                mission_id=mission_id or (ctx.mission_id if ctx else None),
                estimated_cost=cost,
                timeout_seconds=PolicyEngine.get_approval_timeout(),
                action_inputs={"args": [str(a) for a in args], "kwargs": {k: str(v) for k, v in kwargs.items()}},
                context={"tags": tags or [], "risk_level": risk_level},
            )

            status_str = platform_resp.status.value if hasattr(platform_resp.status, "value") else str(platform_resp.status)
            try:
                compliance_metadata.approval_status = ApprovalStatus(status_str)
            except ValueError:
                compliance_metadata.approval_status = ApprovalStatus.PENDING
            compliance_metadata.human_in_the_loop_email = platform_resp.decided_by_email
            compliance_metadata.approval_timestamp = platform_resp.decided_at
            compliance_metadata.approval_notes = platform_resp.decision_notes

            approval_response = _PlatformApprovalAdapter(platform_resp)
            _record_approval_intervention(action_name, cost, approval_response, args, kwargs)

            if status_str != "approved":
                logger.warning(f"Action '{action_name}' not approved by platform: {platform_resp.status}")
                outcome = "rejected" if status_str == "rejected" else "blocked"
                _safe_log(
                    action_name, args, kwargs, None,
                    f"Approval {status_str}: {platform_resp.decision_notes or platform_resp.status}",
                    cost, 0.0, outcome, tags,
                    compliance_metadata.to_dict() if compliance_metadata else None,
                    agent_id, task_id, mission_id, impact=impact, reservation_id=reservation_id, value_reservation_id=value_reservation_id, value_settle="release",
                )
                pre_exec_logged = True
                clear_compliance_metadata()
                raise PolicyViolationError(
                    f"Platform approval required but status is: {platform_resp.status}"
                )
    except BaseException as exc:
        # Every exit between the gateway allow and the tool running must reach
        # the ledger: ingest settles the cost and value holds from that entry,
        # and value holds never expire on the platform. Paths above that log
        # their own blocked entry set pre_exec_logged so nothing logs twice.
        if not pre_exec_logged:
            try:
                _safe_log(
                    action_name, args, kwargs, None, f"{type(exc).__name__}: {exc}",
                    cost, 0.0, "blocked", tags or [],
                    None, agent_id, task_id, mission_id, impact=impact,
                    reservation_id=reservation_id,
                    value_reservation_id=value_reservation_id,
                    value_settle="release",
                )
            except Exception as log_exc:  # telemetry is fail-open: never mask exc
                logger.error(f"Agent Sentinel Ledger Failed: {log_exc}")
        raise

    # Set compliance metadata for the action context
    set_compliance_metadata(compliance_metadata)

    start_ns = time.perf_counter_ns()
    outcome = "success"
    error_message = None
    result = None
    # The value hold stays counted once the function has started: it may have
    # moved money before it raised. Only ActionNotExecuted releases it.
    value_settle = "reconcile"
    # C2: unknown until the function returns (it may have reached the
    # provider before raising); only ActionNotExecuted says it never did.
    provider_called: bool | None = None
    execution_status = "unknown"

    try:
        # Execute the actual async function
        result = await func(*args, **kwargs)
        provider_called, execution_status = True, "succeeded"
        # C6b: report lookup evidence to the gateway before the caller sees the result.
        await report_evidence_async(action_name, func, args, kwargs, result, agent_id)
        # Phase 7 A3: Store successful result in idempotency cache for future replays.
        if _idem_key is not None:
            from .guardrails.idempotency import DEFAULT_IDEMPOTENCY_CACHE
            _ctx_store = ExecutionContext.current()
            DEFAULT_IDEMPOTENCY_CACHE.store(
                _ctx_store.run_id if _ctx_store else None,
                _idem_key,
                result,
                idempotency_ttl_seconds,
            )
        return result

    except Exception as e:
        # Capture the error details
        outcome = "error"
        error_message = f"{type(e).__name__}: {str(e)}"
        if isinstance(e, ActionNotExecuted):
            value_settle = "release"
            provider_called, execution_status = False, "not_executed"
        # Re-raise to preserve user's error handling
        raise

    finally:
        # Always record telemetry and cost, even if function failed
        duration_ms = (time.perf_counter_ns() - start_ns) / 1_000_000

        # Cost was already recorded by check_and_reserve above — reserving is
        # what makes the budget a real cap, and it records as it reserves.
        # Adding here too would double-count every spend.

        # Record evidence if this action produces it and succeeded
        if produces_evidence and outcome == "success":
            from .evidence import EvidenceTracker
            EvidenceTracker.record_evidence(action_name, kwargs=kwargs, result=result)

        # Phase 5: Include compliance metadata in logs if present
        from .compliance import get_compliance_metadata, clear_compliance_metadata
        compliance_meta = get_compliance_metadata()
        compliance_dict = compliance_meta.to_dict() if compliance_meta else None

        _safe_log(
            action_name, args, kwargs, result, error_message,
            cost,
            duration_ms,
            outcome,
            tags,
            compliance_dict,
            agent_id,
            task_id,
            mission_id,
            impact=impact,
            reservation_id=reservation_id,
            value_reservation_id=value_reservation_id,
            value_settle=value_settle,
            execution=_execution_report(provider_called, execution_status, decision_id),
        )

        # Clear compliance metadata after logging
        clear_compliance_metadata()


def _execute_sync(
    func: Callable,
    action_name: str,
    cost: float,
    tags: list[str] | None,
    requires_approval: bool,
    approval_description: str,
    agent_id: str | None,
    task_id: str | None,
    mission_id: str | None,
    produces_evidence: bool,
    is_commit: bool,
    requires: list[str] | None,
    argument_constraints: dict | None,
    evidence_max_age_seconds: int | None,
    grounding_rules: dict | None,
    risk_level: str | None = None,
    idempotency_key: Any | None = None,
    idempotency_ttl_seconds: float | None = None,
    fail_closed: bool | None = None,
    impact: str = "medium",
    value_field: str | None = None,
    currency: str | None = None,
    *args,
    **kwargs
):
    """
    Execute a sync function with timing and error tracking.

    This handles:
    1. Pre-execution: Human approval (if required) and policy checks
    2. Execution: Call the sync function with timing (or use replay)
    3. Post-execution: Record cost and telemetry (even on failure)
    """
    # Resolve attribution from ExecutionContext if not set explicitly
    agent_id = agent_id or ExecutionContext.get_agent_id()
    task_id = task_id or ExecutionContext.get_task_id()
    mission_id = mission_id or ExecutionContext.get_mission_id()

    # Phase 4: Check if replay mode is active
    from .replay import ReplayMode
    
    if ReplayMode.is_active():
        # In replay mode, return recorded output instead of executing
        replay = ReplayMode.get_active()
        if replay is None:
            raise RuntimeError("Replay mode is active but no replay instance found")
        inputs = {"args": args, "kwargs": kwargs}

        try:
            recorded_output, _inputs_match = replay.get_next_output(action_name, inputs)
            
            # Record that we replayed this action
            _safe_log(
                action_name, args, kwargs, recorded_output, None,
                cost, 0.0, "replayed", tags or [], None, agent_id, task_id, mission_id,
                impact=impact,
            )
            
            return recorded_output
            
        except Exception as e:
            # If replay fails, log and re-raise
            logger.error(f"Replay failed for '{action_name}': {e}")
            raise

    # Phase 7 A3: Idempotency lookup (sync path) — see _execute_async for docs.
    _idem_key = _resolve_idempotency_key(idempotency_key, args, kwargs)
    if _idem_key is not None:
        from .guardrails.idempotency import DEFAULT_IDEMPOTENCY_CACHE, IdempotencyHit
        ctx = ExecutionContext.current()
        run_id = ctx.run_id if ctx else None
        try:
            DEFAULT_IDEMPOTENCY_CACHE.lookup(run_id, _idem_key, action_name)
        except IdempotencyHit as hit:
            _record_idempotency_intervention(
                action_name,
                _idem_key,
                cost,
                args,
                kwargs,
                first_seen_at=hit.first_seen_at,
                ttl_seconds=hit.ttl_seconds,
            )
            _safe_log(
                action_name, args, kwargs, hit.value, None,
                cost, 0.0, "idempotent_replay", tags or [],
                None, agent_id, task_id, mission_id, impact=impact,
            )
            return hit.value

    from .compliance import (
        HumanApprovalHandler,
        ComplianceMetadata,
        ApprovalStatus,
        set_compliance_metadata,
        clear_compliance_metadata
    )
    from .policy import GatewayClient

    compliance_metadata = ComplianceMetadata()
    approval_response = None
    reservation_id: str | None = None
    value_reservation_id: str | None = None
    decision_id: str | None = None

    # Kill switch check (fail-open by default: only blocks when kill is
    # confirmed; fail_closed also blocks when the check itself cannot be
    # completed — see KillSwitchClient.is_killed).
    from .kill_switch import KillSwitchClient
    if KillSwitchClient.is_configured():
        KillSwitchClient.check_or_raise(
            agent_id=agent_id, run_id=ExecutionContext.get_run_id(), mission_id=mission_id,
            fail_closed=PolicyEngine.resolve_enforcement_mode(fail_closed) == "fail_closed",
        )

    # Hard blocks FIRST — deny lists, budgets, evidence, constraints, groundedness.
    # These take priority over approval (no point approving a blocked action).
    try:
        value_claim = (
            call_value(func, value_field, currency, args, kwargs)[0]
            if value_field is not None and currency is not None
            else None
        )
        # A value-declared action always goes to the gateway: unconfigured,
        # it fails closed there rather than falling back to the local engine.
        if GatewayClient.is_configured() or value_claim is not None:
            gw_decision = GatewayClient.authorize_sync(
                action_name=action_name,
                cost_usd=cost,
                impact=impact,
                tags=tags,
                args=args,
                kwargs=kwargs,
                agent_id=agent_id,
                run_id=ExecutionContext.get_run_id(),
                fail_closed=fail_closed,
                value=value_claim,
                grounded_args=grounded_args(action_name, func, args, kwargs),
                judgment_inputs=judgment_inputs(action_name, func, args, kwargs),
            )
            if gw_decision is not None:
                reservation_id = gw_decision.reservation_id
                value_reservation_id = gw_decision.value_reservation_id
                decision_id = gw_decision.decision_id
        else:
            PolicyEngine.check_and_reserve(
                action_name, cost, kwargs=kwargs, fail_closed=fail_closed, impact=impact
            )
    except EvidenceViolationError as e:
        logger.warning(f"Evidence requirement blocked action '{action_name}': {e}")
        _record_evidence_intervention(action_name, cost, e, args, kwargs)
        _safe_log(
            action_name, args, kwargs, None, str(e),
            cost, 0.0, "blocked", tags or [],
            None, agent_id, task_id, mission_id, impact=impact, value_reservation_id=value_reservation_id, value_settle="release",
        )
        raise
    except (BudgetExceededError, PolicyViolationError) as e:
        logger.warning(f"Policy blocked action '{action_name}': {e}")
        _record_policy_intervention(action_name, cost, e, args, kwargs)
        _safe_log(
            action_name, args, kwargs, None, str(e),
            cost, 0.0, "blocked", tags or [],
            None, agent_id, task_id, mission_id, impact=impact, value_reservation_id=value_reservation_id, value_settle="release",
        )
        raise

    pre_exec_logged = False
    try:
        # Decorator-level evidence requirement check
        if requires:
            from .evidence import EvidenceTracker
            all_met, missing, stale = EvidenceTracker.check_requirements(requires, evidence_max_age_seconds)
            if not all_met:
                error = EvidenceViolationError(
                    message=f"Action '{action_name}' requires prior execution of: {missing + stale}",
                    action_name=action_name,
                    missing_requirements=missing,
                    required_prior_actions=requires,
                    stale_evidence=stale,
                )
                _record_evidence_intervention(action_name, cost, error, args, kwargs)
                _safe_log(
                    action_name, args, kwargs, None, str(error),
                    cost, 0.0, "blocked", tags or [],
                    None, agent_id, task_id, mission_id, impact=impact, reservation_id=reservation_id, value_reservation_id=value_reservation_id, value_settle="release",
                )
                pre_exec_logged = True
                raise error

        # Decorator-level groundedness check
        if grounding_rules and kwargs:
            from .evidence import EvidenceTracker
            grounded, ungrounded_details = EvidenceTracker.check_groundedness(
                action_kwargs=kwargs,
                grounding_rules=grounding_rules,
                max_age_seconds=evidence_max_age_seconds,
            )
            if not grounded:
                field_names = [d["field"] for d in ungrounded_details]
                error = EvidenceViolationError(
                    message=f"Action '{action_name}' arguments not grounded in evidence: {field_names}",
                    action_name=action_name,
                    argument_violations=[
                        f"'{d['field']}' value '{d['actual_value']}' not found in {d['expected_source']}"
                        for d in ungrounded_details
                    ],
                    retry_guidance=f"Ensure these arguments match prior evidence: {field_names}",
                )
                error.remediation.reason_code = "UNGROUNDED_ARGUMENT"
                _record_evidence_intervention(action_name, cost, error, args, kwargs)
                _safe_log(
                    action_name, args, kwargs, None, str(error),
                    cost, 0.0, "blocked", tags or [],
                    None, agent_id, task_id, mission_id, impact=impact, reservation_id=reservation_id, value_reservation_id=value_reservation_id, value_settle="release",
                )
                pre_exec_logged = True
                raise error

        # Decorator-level argument constraint check
        if argument_constraints and kwargs:
            from .constraints import validate_constraints
            violations = validate_constraints(kwargs, argument_constraints)
            if violations:
                error = EvidenceViolationError(
                    message=f"Action '{action_name}' argument constraints violated: {violations}",
                    action_name=action_name,
                    argument_violations=violations,
                    retry_guidance="Fix the argument values to satisfy constraints",
                )
                error.remediation.reason_code = "ARGUMENT_CONSTRAINT_VIOLATED"
                _record_evidence_intervention(action_name, cost, error, args, kwargs)
                _safe_log(
                    action_name, args, kwargs, None, str(error),
                    cost, 0.0, "blocked", tags,
                    None, agent_id, task_id, mission_id, impact=impact, reservation_id=reservation_id, value_reservation_id=value_reservation_id, value_settle="release",
                )
                pre_exec_logged = True
                raise error

        # Approval check — only reached if all hard blocks passed
        if requires_approval:
            if not waits_for_approval():
                # This path asks a HumanApprovalHandler in-process and creates
                # no approval request an approver could see, so there is
                # nothing to hold on. Deny rather than imply a pending request.
                raise PolicyViolationError(
                    f"Human approval for '{action_name}' cannot be awaited in this mode",
                    policy_rule="requires_human_approval",
                    action_name=action_name,
                    reason_code="APPROVAL_NOT_AWAITABLE",
                )
            compliance_metadata.requires_human_approval = True
            compliance_metadata.approval_status = ApprovalStatus.PENDING

            try:
                approval_response = HumanApprovalHandler._class_request_approval_sync(
                    action_name=action_name,
                    action_description=approval_description,
                    inputs={"args": args, "kwargs": kwargs},
                    cost=cost
                )

                compliance_metadata.approval_status = approval_response.status
                compliance_metadata.human_in_the_loop_id = approval_response.approver_id
                compliance_metadata.human_in_the_loop_email = approval_response.approver_email
                compliance_metadata.approval_timestamp = approval_response.approved_at
                compliance_metadata.approval_notes = approval_response.notes
                _record_approval_intervention(action_name, cost, approval_response, args, kwargs)

                if approval_response.status != ApprovalStatus.APPROVED:
                    logger.warning(f"Action '{action_name}' not approved: {approval_response.status}")
                    status_str = approval_response.status.value if hasattr(approval_response.status, "value") else str(approval_response.status)
                    _safe_log(
                        action_name, args, kwargs, None,
                        f"Approval {status_str}: {approval_response.notes or approval_response.status}",
                        cost, 0.0, "rejected" if status_str == "rejected" else "blocked", tags,
                        compliance_metadata.to_dict() if compliance_metadata else None,
                        agent_id, task_id, mission_id, impact=impact, reservation_id=reservation_id, value_reservation_id=value_reservation_id, value_settle="release",
                    )
                    pre_exec_logged = True
                    clear_compliance_metadata()
                    raise PolicyViolationError(
                        f"Human approval required but status is: {approval_response.status}"
                    )

            except RuntimeError as e:
                logger.error(f"Human approval required but no handler configured for '{action_name}'")
                raise PolicyViolationError(str(e))

        elif not GatewayClient.is_configured() and PolicyEngine.requires_approval(action_name, cost=cost, tags=tags, risk_level=risk_level):
            compliance_metadata.requires_human_approval = True
            compliance_metadata.approval_status = ApprovalStatus.PENDING

            if not ApprovalClient.is_configured():
                raise PolicyViolationError(
                    f"Platform policy requires approval for '{action_name}' but ApprovalClient is not configured. "
                    "Call ApprovalClient.configure() with platform_url and api_token."
                )

            ctx = ExecutionContext.current()
            platform_resp = ApprovalClient.request_approval_sync(
                action_name=action_name,
                action_description=approval_description,
                agent_id=agent_id or (ctx.agent_id if ctx else None),
                run_id=getattr(ctx, "run_id", None) if ctx else None,
                task_id=task_id or (ctx.task_id if ctx else None),
                mission_id=mission_id or (ctx.mission_id if ctx else None),
                estimated_cost=cost,
                timeout_seconds=PolicyEngine.get_approval_timeout(),
                action_inputs={"args": [str(a) for a in args], "kwargs": {k: str(v) for k, v in kwargs.items()}},
                context={"tags": tags or [], "risk_level": risk_level},
            )

            status_str = platform_resp.status.value if hasattr(platform_resp.status, "value") else str(platform_resp.status)
            try:
                compliance_metadata.approval_status = ApprovalStatus(status_str)
            except ValueError:
                compliance_metadata.approval_status = ApprovalStatus.PENDING
            compliance_metadata.human_in_the_loop_email = platform_resp.decided_by_email
            compliance_metadata.approval_timestamp = platform_resp.decided_at
            compliance_metadata.approval_notes = platform_resp.decision_notes

            approval_response = _PlatformApprovalAdapter(platform_resp)
            _record_approval_intervention(action_name, cost, approval_response, args, kwargs)

            if status_str != "approved":
                logger.warning(f"Action '{action_name}' not approved by platform: {platform_resp.status}")
                outcome = "rejected" if status_str == "rejected" else "blocked"
                _safe_log(
                    action_name, args, kwargs, None,
                    f"Approval {status_str}: {platform_resp.decision_notes or platform_resp.status}",
                    cost, 0.0, outcome, tags,
                    compliance_metadata.to_dict() if compliance_metadata else None,
                    agent_id, task_id, mission_id, impact=impact, reservation_id=reservation_id, value_reservation_id=value_reservation_id, value_settle="release",
                )
                pre_exec_logged = True
                clear_compliance_metadata()
                raise PolicyViolationError(
                    f"Platform approval required but status is: {platform_resp.status}"
                )
    except BaseException as exc:
        # Every exit between the gateway allow and the tool running must reach
        # the ledger: ingest settles the cost and value holds from that entry,
        # and value holds never expire on the platform. Paths above that log
        # their own blocked entry set pre_exec_logged so nothing logs twice.
        if not pre_exec_logged:
            try:
                _safe_log(
                    action_name, args, kwargs, None, f"{type(exc).__name__}: {exc}",
                    cost, 0.0, "blocked", tags or [],
                    None, agent_id, task_id, mission_id, impact=impact,
                    reservation_id=reservation_id,
                    value_reservation_id=value_reservation_id,
                    value_settle="release",
                )
            except Exception as log_exc:  # telemetry is fail-open: never mask exc
                logger.error(f"Agent Sentinel Ledger Failed: {log_exc}")
        raise

    set_compliance_metadata(compliance_metadata)

    start_ns = time.perf_counter_ns()
    outcome = "success"
    error_message = None
    result = None
    # The value hold stays counted once the function has started: it may have
    # moved money before it raised. Only ActionNotExecuted releases it.
    value_settle = "reconcile"
    # C2: unknown until the function returns (it may have reached the
    # provider before raising); only ActionNotExecuted says it never did.
    provider_called: bool | None = None
    execution_status = "unknown"

    try:
        # Execute the actual sync function
        result = func(*args, **kwargs)
        provider_called, execution_status = True, "succeeded"
        # C6b: report lookup evidence to the gateway before the caller sees the result.
        report_evidence_sync(action_name, func, args, kwargs, result, agent_id)
        # Phase 7 A3: Store successful result in idempotency cache for future replays.
        if _idem_key is not None:
            from .guardrails.idempotency import DEFAULT_IDEMPOTENCY_CACHE
            _ctx_store = ExecutionContext.current()
            DEFAULT_IDEMPOTENCY_CACHE.store(
                _ctx_store.run_id if _ctx_store else None,
                _idem_key,
                result,
                idempotency_ttl_seconds,
            )
        return result

    except Exception as e:
        # Capture the error details
        outcome = "error"
        error_message = f"{type(e).__name__}: {str(e)}"
        if isinstance(e, ActionNotExecuted):
            value_settle = "release"
            provider_called, execution_status = False, "not_executed"
        # Re-raise to preserve user's error handling
        raise

    finally:
        # Always record telemetry and cost, even if function failed
        duration_ms = (time.perf_counter_ns() - start_ns) / 1_000_000

        # Cost was already recorded by check_and_reserve above — reserving is
        # what makes the budget a real cap, and it records as it reserves.
        # Adding here too would double-count every spend.

        # Record evidence if this action produces it and succeeded
        if produces_evidence and outcome == "success":
            from .evidence import EvidenceTracker
            EvidenceTracker.record_evidence(action_name, kwargs=kwargs, result=result)

        # Phase 5: Include compliance metadata in logs if present
        from .compliance import get_compliance_metadata, clear_compliance_metadata
        compliance_meta = get_compliance_metadata()
        compliance_dict = compliance_meta.to_dict() if compliance_meta else None

        _safe_log(
            action_name, args, kwargs, result, error_message,
            cost,
            duration_ms,
            outcome,
            tags,
            compliance_dict,
            agent_id,
            task_id,
            mission_id,
            impact=impact,
            reservation_id=reservation_id,
            value_reservation_id=value_reservation_id,
            value_settle=value_settle,
            execution=_execution_report(provider_called, execution_status, decision_id),
        )

        # Clear compliance metadata after logging
        clear_compliance_metadata()


def _execution_report(provider_called: bool | None, execution_status: str, decision_id: str | None) -> dict:
    """The entry's execution report (C2): whether the provider was called, as this caller saw it.

    The SDK cannot see the provider's response id, so provider_result_ref is
    None. The platform stores it with source "caller" whatever is sent.
    """
    return {
        "provider_called": provider_called,
        "execution_status": execution_status,
        "provider_result_ref": None,
        "source": "caller",
        "decision_id": decision_id,
    }


def _safe_log(
    action: str,
    args: tuple,
    kwargs: dict,
    result: Any,
    error: str | None,
    cost: float,
    duration: float,
    outcome: str,
    tags: list[str] | None,
    compliance_metadata: dict | None = None,
    agent_id: str | None = None,
    task_id: str | None = None,
    mission_id: str | None = None,
    run_id: str | None = None,
    impact: str = "medium",
    reservation_id: str | None = None,
    value_reservation_id: str | None = None,
    value_settle: str | None = None,
    execution: dict | None = None,
):
    """
    Isolate the logging logic to ensure fail-open behavior.

    This is the critical safety mechanism: if the ledger write fails,
    we log the error but NEVER crash the user's agent.
    """
    # Resolve run_id from ExecutionContext if not passed explicitly
    if run_id is None:
        ctx = ExecutionContext.current()
        if ctx:
            run_id = getattr(ctx, "run_id", None)

    try:
        if ledger_input_capture_enabled():
            redacted_args, redacted_kwargs, inputs_redacted = redact_inputs(args, kwargs)
            inputs = {"args": redacted_args, "kwargs": redacted_kwargs}
        else:
            inputs = {}
            inputs_redacted = False

        Ledger.record(
            action=action,
            inputs=inputs,
            outputs=result if outcome == "success" else error,
            cost_usd=cost,
            duration_ms=duration,
            outcome=outcome,
            tags=tags or [],
            compliance_metadata=compliance_metadata,
            agent_id=agent_id,
            task_id=task_id,
            mission_id=mission_id,
            run_id=run_id,
            inputs_redacted=inputs_redacted,
            impact=impact,
            reservation_id=reservation_id,
            value_reservation_id=value_reservation_id,
            value_settle=value_settle,
            execution=execution,
        )
    except Exception as e:
        # FAIL-OPEN: Log to stderr but never crash the agent
        logger.error(f"Agent Sentinel Ledger Failed: {e}")
        # In production, you might want to send this to a fallback monitoring service
