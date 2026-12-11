"""Pure decision function: findings, value ceilings and the daily cap become one Decision."""
from __future__ import annotations

import fnmatch
import functools
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any

from . import constraints, detectors, naming, presets
from .call import ToolCall
from .detectors import detect
from .policy import LocalPolicy, parse_policy

_SAFE_FAIL_KINDS = frozenset({"file_read", "web"})
_VALUE_KEYS = frozenset({"amount", "value", "price", "total"})
_DESCRIPTIONS = {
    "sql-drop": "drop a database table",
    "sql-truncate": "truncate a database table",
    "rm-rf-outside-workdir": "delete files outside the working folder",
    "force-push-main": "force-push the main branch",
    "delete-volume": "delete a data volume",
    "delete-database": "delete a database",
    "deny-tool": "use a blocked tool",
    "deploy": "deploy",
    "payment": "move money",
    "rm-rf-unresolved": "delete a target that cannot be resolved",
    "input-too-large": "run input too large to inspect",
    "self-tamper": "change AgentSentinel's own settings or approvals",
    "secret-read": "read AgentSentinel's sign-in key",
}


@dataclass(frozen=True)
class Decision:
    decision: str  # allow | deny | approve
    reason_code: str
    message: str
    rule_id: str | None = None
    limit: str | None = None
    remaining: str | None = None
    next_step: str | None = None
    warnings: list = field(default_factory=list)

    def to_json(self) -> dict:
        return asdict(self)


def _money(value: float) -> str:
    return f"US${value:.2f}"


def _what(rule_id: str, detail: str) -> str:
    return _DESCRIPTIONS.get(rule_id) or detail


def _is_number(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    return isinstance(value, float) and math.isfinite(value)


def _ceiling_text(name: str, maximum: Any, units: str | None) -> str:
    if not _is_number(maximum):
        return name
    shown = int(maximum) if float(maximum) == int(maximum) else maximum
    if units == "minor":
        return f"{name} ≤ {shown} ({_money(maximum / 100)})"
    if units == "major":
        return f"{name} ≤ {shown} ({_money(maximum)})"
    return f"{name} ≤ {shown}"


def _first_violation(call: ToolCall, policy: LocalPolicy) -> tuple[str, str] | None:
    """(detail, limit text) for the first violated constraint among matching globs, else None."""
    tool = call.tool.lower()
    for glob, spec in policy.argument_constraints.items():
        if not fnmatch.fnmatchcase(tool, str(glob).lower()) or not isinstance(spec, dict):
            continue
        units = policy.value_units.get(glob)
        required = spec.get("required") or []
        props = spec.get("properties") or {}
        maxed = [(n, p["maximum"]) for n, p in props.items() if isinstance(p, dict) and "maximum" in p]
        ceilings = {n: _ceiling_text(n, m, units) for n, m in maxed}
        for name, maximum in maxed:
            if name not in call.args:
                if name in required:
                    return f"{name} is missing", ceilings[name]
            elif not _is_number(call.args[name]):
                return f"{name} must be a number", ceilings[name]
            elif call.args[name] < 0:
                return f"{name} must not be negative", ceilings[name]
            elif not (call.args[name] <= maximum):
                return f"{name} is over the limit", ceilings[name]
        for name in required:
            if name not in call.args:
                return f"{name} is missing", ceilings.get(name, name)
        violations = constraints.validate_constraints(call.args, spec)
        if violations:
            return str(violations[0]), next(iter(ceilings.values()), "argument limit")
    return None


def decide(
    call: ToolCall,
    policy: LocalPolicy,
    *,
    spent_today: float,
    now: datetime,
    signed_in: bool = False,
) -> Decision:
    findings = detect(call, policy)
    warnings = [f"{f.rule_id}: {f.detail}" for f in findings if f.effect == "warn"]

    for f in findings:
        if f.effect == "deny":
            return Decision(
                "deny",
                "destructive_action",
                f"Blocked: {call.tool} would {_what(f.rule_id, f.detail)} ({f.rule_id})."
                + (" Make this change yourself in a terminal. To read it, use your file-reading tool." if f.rule_id == "self-tamper" else ""),
                rule_id=f.rule_id,
                warnings=warnings,
            )

    violation = _first_violation(call, policy)
    if violation is not None:
        detail, limit = violation
        return Decision(
            "deny",
            "value_ceiling",
            f"Blocked: {call.tool} exceeds the per-action limit ({detail}).",
            rule_id="value-ceiling",
            limit=limit,
            warnings=warnings,
        )

    if policy.spend_enabled and spent_today >= policy.daily_cap_usd and call.kind != "file_read":
        return Decision(
            "deny",
            "daily_spend_cap",
            f"Blocked: {call.tool} is paused because today's spend cap is reached (daily-spend-cap).",
            rule_id="daily-spend-cap",
            limit=f"{_money(policy.daily_cap_usd)}/day",
            remaining=_money(0),
            warnings=warnings,
        )

    approvals = [f for f in findings if f.effect == "approve"]
    if approvals:
        f = approvals[0]
        if call.attended is False and not signed_in:
            return Decision(
                "deny",
                "approval_unattended",
                f"Blocked: {call.tool} needs approval ({f.rule_id}) but nobody is attending.",
                rule_id=f.rule_id,
                warnings=warnings,
            )
        return Decision(
            "approve",
            "needs_approval",
            f"Approval needed: {call.tool} would {_what(f.rule_id, f.detail)} ({f.rule_id}).",
            rule_id=f.rule_id,
            warnings=warnings,
        )

    remaining = _money(max(policy.daily_cap_usd - spent_today, 0.0)) if policy.spend_enabled else None
    return Decision("allow", "ok", f"Allowed: {call.tool}.", remaining=remaining, warnings=warnings)


@functools.lru_cache(maxsize=1)
def _risky_tool_globs() -> tuple:
    default = parse_policy(presets.render("coding-agent"))
    return tuple(default.deny_tools) + tuple(default.approve_tools)


def _names_key(call: ToolCall) -> bool:
    """True when the call's arguments (or cwd) name the sign-in key: the secret-read rule's matching."""
    found: list = []
    try:
        detectors.secret_read(call, lambda *a, **k: found.append(a))
    except Exception:  # noqa: BLE001 - the fail path never raises; a crude match stands in
        texts = [t.lower().replace("\\", "/") for t in detectors.iter_strings(call.args)]
        return any("agentsentinel" in t and "key" in t for t in texts)
    return bool(found)


def fail_decision(call: ToolCall | None, error: str) -> Decision:
    """Verdict when evaluation crashed, timed out or the policy is unreadable.

    Reads and web fetches go ahead with a warning, unless they carry a value-like argument,
    match a risky tool name or name AgentSentinel's sign-in key (the secret-read rule holds
    on this path too). Everything else is blocked.
    """
    risky = True
    if call is not None and call.kind in _SAFE_FAIL_KINDS:
        tool = call.tool.lower()
        risky = (
            any(str(k).lower() in _VALUE_KEYS for k in call.args)
            or any(fnmatch.fnmatchcase(tool, g.lower()) for g in _risky_tool_globs())
            or _names_key(call)
        )
    doctor = naming.doctor_command(call.harness if call is not None else None)
    if risky:
        name = call.tool if call is not None else "this call"
        return Decision(
            "deny",
            "evaluation_failed",
            f"Blocked: AgentSentinel could not evaluate {name} ({error}). Run: {doctor}",
        )
    return Decision(
        "allow",
        "evaluation_failed",
        f"Allowed: {call.tool}.",
        warnings=[
            f"AgentSentinel could not evaluate this call ({error}); allowed because it is not a write. "
            f"Run: {doctor}"
        ],
    )
